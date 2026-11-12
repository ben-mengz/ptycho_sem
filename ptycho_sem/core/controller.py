import contextlib
import logging
import os
import threading
import time
from typing import Optional, Union
import numpy as np

from .scan import ScanConfig, ScanModel
from .detector import BaseDetector, AnalogDetector, TPX3Detector, SimulatedTPX3Detector, DetectorResult
from .fourd import acquire_4d_stem_from_detector, detector_window, hits_to_4d, simulate_tpx3_hits
from .stream import BFPreviewStreamProcessor
from .simulator import SEMSimulator
from ..drivers.daq import (DAQDriver, run_raster_frame, set_fast_blanker, BeamPositioner,
                           fire_event_shot, count_channels, device_rate_limits, _NIDAQMX_AVAILABLE)
from ..drivers.zeiss import ZeissSEMAPI, SimulatedSEMAPI
from .. import hardware_setup

logger = logging.getLogger(__name__)

class SEMController:
    """
    Unified controller for SEM imaging (Analog) and 4D-STEM (Digital).
    Orchestrates ScanGenerator and Detectors.
    """
    # When False (default), hardware failures (TPX3 SDK missing, detector
    # prepare failing) raise instead of silently substituting simulated data.
    allow_simulator_fallback = False
    # Simulator-only mode (set_simulator_only): no hardware at all - simulated
    # SEM API and Timepix, and no NI-DAQ output (scan, blanker, triggers).
    simulator_only = False
    # Optional callable(str) the UI attaches to show hardware errors to the user.
    error_reporter = None

    def report_error(self, message: str) -> None:
        logger.error(message)
        reporter = self.error_reporter
        if reporter is not None:
            try:
                reporter(message)
            except Exception:
                logger.debug("error_reporter failed.", exc_info=True)

    # --- One owner of the beam raster at a time (official SEM scan device, BF
    # Preview camera); 4D-STEM and parked-beam shots refuse while one is active.
    _raster_owner = None
    _raster_owner_name = ""
    _raster_lock = threading.Lock()

    def claim_raster(self, owner, name: str) -> None:
        with self._raster_lock:
            if self._raster_owner is not None and self._raster_owner is not owner:
                raise RuntimeError(f"{self._raster_owner_name} is active - stop or exit it before starting {name}.")
            self._raster_owner = owner
            self._raster_owner_name = name

    def release_raster(self, owner) -> None:
        with self._raster_lock:
            if self._raster_owner is owner:
                self._raster_owner = None
                self._raster_owner_name = ""

    def _require_raster_free(self, action: str) -> None:
        if self._raster_owner is not None:
            raise RuntimeError(f"{self._raster_owner_name} is active - stop or exit it before {action} (same scan hardware).")

    notice_reporter = None

    def report_notice(self, message: str) -> None:
        """Something the user should know that is not an error."""
        logger.warning(message)
        reporter = self.notice_reporter
        if reporter is not None:
            try:
                reporter(message)
            except Exception:
                logger.debug("notice_reporter failed.", exc_info=True)

    # Optional callable(phase, info) for an acquisition progress display (the SEM
    # panel sets it during 4D-STEM): "preparing", "scanning" (info: duration_s,
    # points), "processing". Called from the acquisition thread; never raises.
    progress_listener = None

    def _notify_progress(self, phase, **info):
        listener = self.progress_listener
        if listener is None:
            return
        try:
            listener(phase, info)
        except Exception:
            logger.debug("Progress listener failed.", exc_info=True)

    def _scan_uses_analog_inputs(self, config) -> bool:
        """Can the NI card sample the SE analog inputs at this scan's pixel rate?
        The AI task runs on the pixel clock (one sample per pixel and channel);
        on a multiplexed card like the PCIe-6363 two channels share 1 MS/s, so
        dwell < 2 us gives "ADC conversion attempted before the prior conversion
        was complete". Then the frame runs without the analog inputs (BF/Timepix
        unaffected, SE images pause). A pixel rate the AO cannot output is refused."""
        limits = device_rate_limits(hardware_setup.NI_DEVICE)
        if limits is None:
            return True
        ai_per_channel, ao_rate, product = limits
        flyback_nx = max(int(config.flyback_nx), 1)
        pixel_period = min(float(config.flyback_duration) / flyback_nx, float(config.dwell_time))
        n_ao = count_channels(hardware_setup.AO_CHANNELS)
        ao_max = ao_rate(n_ao)
        if 1.0 / pixel_period > ao_max * 1.0001:
            raise ValueError(
                f"Dwell {config.dwell_time * 1e6:g} us is too short for the {product} beam outputs: "
                f"{n_ao} analog outputs update at most {ao_max / 1e6:.2f} MS/s, i.e. dwell >= "
                f"{1e6 / ao_max:.2f} us. Nothing was sent to the hardware.")
        n_ai = count_channels(hardware_setup.AI_CHANNELS)
        ai_max = ai_per_channel(n_ai)
        if 1.0 / pixel_period <= ai_max * 1.0001:
            self._ai_skip_notice_key = None
            return True
        key = (float(config.dwell_time), float(config.flyback_duration), flyback_nx)
        if getattr(self, "_ai_skip_notice_key", None) != key:
            self._ai_skip_notice_key = key
            self.report_notice(
                f"Dwell {config.dwell_time * 1e6:g} us is shorter than the {product} can sample the "
                f"{n_ai} SE analog inputs ({ai_max / 1e3:.0f} kS/s per channel, i.e. dwell >= "
                f"{1e6 / ai_max:.2f} us). Scanning without them: BF Preview / 4D-STEM run normally, "
                "the SE InLens / SE2 images pause until the dwell is long enough again.")
        return False

    def _no_simulator_fallback(self, reason: str) -> None:
        """Raise (after reporting) when simulator fallback is disabled."""
        message = f"{reason} Simulator fallback is disabled, so this is reported as an error."
        self.report_error(message)
        error = RuntimeError(message)
        error.reported = True  # callers need not report it again
        raise error

    def _strict_sem(self) -> bool:
        """Real-hardware mode: Zeiss SEM problems are errors, not silent defaults."""
        return not self.allow_simulator_fallback and not getattr(self, "is_simulator", False)

    def _sem_failure(self, message: str, *, cleanup: bool = False) -> None:
        """Handle a Zeiss SEM problem. Simulated mode: debug log only (old behavior).
        Real mode: report to the UI and raise, except in cleanup code, where it
        is reported but not raised so the rest of the cleanup still runs."""
        if not self._strict_sem():
            logger.debug(message)
            return
        if cleanup:
            self.report_error(f"{message} (cleanup continues)")
            return
        error = RuntimeError(f"{message} Real-hardware mode (simulator fallback off) reports this as an error.")
        self.report_error(str(error))
        error.reported = True
        raise error

    def _require_sem(self, action: str) -> bool:
        if self.sem_api is None or not getattr(self.sem_api, "api", None):
            self._sem_failure(f"{action}: Zeiss SEM is not connected - click 'Connect SEM' "
                              "(SEM panel, Hardware State) first.")
            return False
        return True

    def __init__(self, daq_driver: DAQDriver = None, detector: BaseDetector = None):
        self.daq = daq_driver or DAQDriver(hardware_setup.NI_DEVICE)
        self.is_simulator = detector is None
        self.detector = detector or SimulatedTPX3Detector()
        self.is_running = False
        self.is_acquiring = False
        self.instrument_id = "ptycho_sem_controller"
        self._preview_thread = None
        self._preview_stop = threading.Event()
        self._stream_processor = None
        self._fallback_stream_detector = SimulatedTPX3Detector()
        self._last_scan_config = ScanConfig()
        self.device = None
        self.boardIds = []
        self.acq_ch = None
        self.dataFunc = None
        self.save_raw_data = True
        self.bf_preview_processor = None
        self.acquisition_metadata = {}
        self._raw_epix_hits = []
        self._hits_dtype = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
        self.sem_api: Optional[ZeissSEMAPI] = None
        self._external_scan_active = False
        self._epix_callback_lock = threading.Lock()
        self._epix_callbacks_idle = threading.Event()
        self._epix_callbacks_idle.set()
        self._epix_active_callbacks = 0
        self._epix_last_callback_time = time.monotonic()
        self._epix_callback_seen = False
        self._epix_stopping = False
        defaults = self._default_hw_params()
        self.hardware_params = {
            'SEM_ext_Vy0_scale': defaults['ext_vy_scale'],
            'SEM_ext_Vx0_scale': defaults['ext_vx_scale'],
            'SEM_ext_Vy0_offset': defaults['ext_vy_offset'],
            'SEM_ext_Vx0_offset': defaults['ext_vx_offset'],
            'SEM_ext_maxVolt_x': defaults['ext_max_v_x'],
            'SEM_ext_maxVolt_y': defaults['ext_max_v_y'],
            'SEM_defaultNumPixel_x': defaults['def_pix_x'],
            'SEM_defaultNumPixel_y': defaults['def_pix_y'],
        }
        
        # Metadata storage for UI (Pixel size etc)
        self.scan_state = {
            'scan_sem_pixel_size_x': 1e-9,
            'scan_sem_pixel_size_y': 1e-9
        }

    def _reset_epix_callback_tracking(self):
        with self._epix_callback_lock:
            self._epix_active_callbacks = 0
            self._epix_last_callback_time = time.monotonic()
            self._epix_callback_seen = False
            self._epix_stopping = False
            self._epix_callbacks_idle.set()

    def _wait_for_epix_callbacks(self, flush_timeout: float = 1.0, idle_window: float = 0.1) -> bool:
        flush_start = time.monotonic()
        deadline = time.monotonic() + max(0.0, float(flush_timeout))
        idle_window = max(0.0, float(idle_window))

        while time.monotonic() < deadline:
            remaining = max(0.0, deadline - time.monotonic())
            self._epix_callbacks_idle.wait(timeout=min(0.01, remaining))
            with self._epix_callback_lock:
                callbacks_done = self._epix_active_callbacks == 0
                last_activity_time = max(flush_start, self._epix_last_callback_time)
            if callbacks_done and (time.monotonic() - last_activity_time) >= idle_window:
                return True
            time.sleep(0.01)

        logger.warning("Timed out waiting for trailing legacy TPX3 callbacks to flush before processing 4D-STEM.")
        return False

    def _default_hw_params(self):
        # NI wiring and SEM calibration follow the working Simple_GUI setup.
        return hardware_setup.hw_params()

    def _normalize_tpx3_hits(self, hits):
        if hits is None:
            return np.zeros(0, dtype=self._hits_dtype)
        if isinstance(hits, (bytes, bytearray, memoryview)):
            return np.frombuffer(hits, dtype=self._hits_dtype)
        if isinstance(hits, np.ndarray):
            arr = hits
        else:
            try:
                arr = np.asarray(hits)
            except Exception:
                arr = None
        if arr is not None and getattr(arr.dtype, "names", None):
            names = {name.lower(): name for name in arr.dtype.names}
            if "address" in names and "toa" in names:
                normalized = np.zeros(arr.shape, dtype=self._hits_dtype)
                normalized["address"] = arr[names["address"]]
                if "tot" in names:
                    normalized["tot"] = arr[names["tot"]]
                normalized["toa"] = arr[names["toa"]]
                return normalized
        try:
            hit_count = len(hits)
        except Exception:
            hit_count = 0
        normalized = np.zeros(hit_count, dtype=self._hits_dtype)
        for i, hit in enumerate(hits):
            if isinstance(hit, dict):
                normalized["address"][i] = hit.get("address", 0)
                normalized["tot"][i] = hit.get("tot", 0)
                normalized["toa"][i] = hit.get("toa", 0)
            else:
                normalized["address"][i] = getattr(hit, "address", 0)
                normalized["tot"][i] = getattr(hit, "tot", 0)
                normalized["toa"][i] = getattr(hit, "toa", 0)
        return normalized

    _SEM_MISSING = object()

    def _get_sem_param(self, name, default=None, *, cleanup=False):
        if not self.sem_api:
            self._sem_failure(f"Reading {name} failed: Zeiss SEM is not connected (SmartSEM remote API).", cleanup=cleanup)
            return default
        if hasattr(self.sem_api, "get"):
            value = self.sem_api.get(name, self._SEM_MISSING)
            if value is not self._SEM_MISSING:
                return value
        elif getattr(self.sem_api, "api", None):
            try:
                ret = self.sem_api.api.Get(name)
                if ret[0] == 0:
                    return ret[1]
            except Exception:
                logger.debug("Direct SmartSEM Get failed for %s.", name, exc_info=True)
        self._sem_failure(f"Zeiss SEM read of {name} failed.", cleanup=cleanup)
        return default

    def _set_sem_param(self, name, value, *, cleanup=False):
        if not self.sem_api:
            self._sem_failure(f"Setting {name} failed: Zeiss SEM is not connected (SmartSEM remote API).", cleanup=cleanup)
            return False
        ok = False
        if hasattr(self.sem_api, "set"):
            if name == "AP_WD":
                value = float(value) * 1000.0
            ok = self.sem_api.set(name, value)
        elif getattr(self.sem_api, "api", None):
            try:
                if name == "AP_WD":
                    value = str(float(value) * 1000.0)
                ret = self.sem_api.api.Set(name, str(value))
                if isinstance(ret, tuple):
                    ok = ret[0] == 0
                elif isinstance(ret, int):
                    ok = ret == 0
                else:
                    ok = bool(ret) if ret is not None else True
            except Exception:
                logger.debug("Direct SmartSEM Set failed for %s.", name, exc_info=True)
        if not ok:
            self._sem_failure(f"Zeiss SEM write {name}={value} failed.", cleanup=cleanup)
        return ok

    def _apply_sem_defocus(self, defocus: float) -> float | None:
        """Apply a temporary defocus by shifting WD and return the original WD for later restore."""
        if not self.sem_api:
            logger.warning("SEM defocus was requested, but no live sem_api is attached to the controller.")
            self._sem_failure("SEM defocus was requested, but the Zeiss SEM is not connected (SmartSEM remote API).")
            return None
        original_wd = self._get_sem_param("AP_WD",0.01)
        target_wd = float(original_wd) + float(defocus)
        ok = self._set_sem_param("AP_WD", target_wd)
        applied_wd = self._get_sem_param("AP_WD", target_wd)
        logger.info(
            "SEM WD defocus request: original=%.6e m, defocus=%.6e m, target=%.6e m, readback=%.6e m, ok=%s",
            float(original_wd), float(defocus), target_wd, float(applied_wd), ok,
        )
        return float(original_wd)

    def _restore_sem_wd(self, original_wd: float | None) -> None:
        """Restore the SEM WD after a temporary defocus scan."""
        if original_wd is None or not self.sem_api:
            return
        try:
            ok = self._set_sem_param("AP_WD", original_wd, cleanup=True)
            restored_wd = self._get_sem_param("AP_WD", original_wd, cleanup=True)
            logger.info(
                "SEM WD restore request: target=%.6e m, readback=%.6e m, ok=%s",
                float(original_wd), float(restored_wd), ok,
            )
        except Exception:
            logger.exception("Failed to restore SEM working distance after acquisition.")

    def _execute_sem_command(self, command, *, cleanup=False):
        if not self.sem_api:
            self._sem_failure(f"SEM command {command} failed: Zeiss SEM is not connected (SmartSEM remote API).", cleanup=cleanup)
            return
        if hasattr(self.sem_api, "execute"):
            if self.sem_api.execute(command):
                return
        elif getattr(self.sem_api, "api", None):
            try:
                self.sem_api.api.Execute(command)
                return
            except Exception:
                logger.debug("Direct SmartSEM Execute failed for %s.", command, exc_info=True)
        self._sem_failure(f"Zeiss SEM command {command} failed.", cleanup=cleanup)

    def _update_shutter_start(self, shutter_start):
        self.scan_state['shutterStart'] = float(shutter_start)

    def setup_scan(self, ny=100, nx=100, flyback_nx=3, flyback_strength=50, start_x=None, start_y=None, step_x=1, step_y=1, use_epix=False, **kwargs):
        """Configure legacy scan geometry and voltage lists."""
        self._last_scan_config = ScanConfig(
            ny=ny,
            nx=nx,
            step_y=step_y,
            step_x=step_x,
            start_y=0 if start_y is None else start_y,
            start_x=0 if start_x is None else start_x,
            flyback_nx=flyback_nx,
            flyback_strength=flyback_strength,
            dwell_time=kwargs.get("dwell_time", self._last_scan_config.dwell_time),
            flyback_duration=kwargs.get("flyback_dur", self._last_scan_config.flyback_duration),
            pulse_width=kwargs.get("pulse_width", self._last_scan_config.pulse_width),
        )

        hp = self.hardware_params
        scan_Nx_start_pos = 0 if start_x is None else start_x
        scan_Ny_start_pos = 0 if start_y is None else start_y

        total_scan_nx = nx + flyback_nx
        total_scan_n = total_scan_nx * ny

        flyback_x_arr = np.linspace(-1, 0, flyback_nx + 1)[0:-1] * flyback_strength
        flyback_x_mat = np.tile(flyback_x_arr, (ny, 1))

        scan_mx_arr = np.arange(0, nx) * step_x
        scan_my_arr = np.arange(0, ny) * step_y
        scan_mx_mat, scan_my_mat = np.meshgrid(scan_mx_arr, scan_my_arr)

        x_pos = np.append(flyback_x_mat, scan_mx_mat, axis=1)
        yy_first_col = scan_my_mat[:, [0]]
        yy_flyback = np.tile(yy_first_col, (1, flyback_nx))
        y_pos = np.hstack((yy_flyback, scan_my_mat))

        x_vpp = (2 * hp['SEM_ext_maxVolt_x']) / hp['SEM_defaultNumPixel_x']
        y_vpp = (2 * hp['SEM_ext_maxVolt_y']) / hp['SEM_defaultNumPixel_y']

        yy_v = 0.8 * hp['SEM_ext_Vy0_scale'] * ((y_pos + scan_Ny_start_pos + hp['SEM_ext_Vy0_offset']) * y_vpp - hp['SEM_ext_maxVolt_y'])
        xx_v = 0.8 * hp['SEM_ext_Vx0_scale'] * ((x_pos + scan_Nx_start_pos + hp['SEM_ext_Vx0_offset']) * x_vpp - hp['SEM_ext_maxVolt_x'])

        scan_params = self.get_scanning_params(step_x=step_x, step_y=step_y)
        px_x = scan_params['pixel_size_x'] if scan_params else 1e-9 * step_x
        px_y = scan_params['pixel_size_y'] if scan_params else 1e-9 * step_y

        state = {
            'ny': ny,
            'nx': nx,
            'total_n': total_scan_n,
            'flyback_nx': flyback_nx,
            'pts_per_line': total_scan_nx,
            'scan_pos_volt': np.vstack((yy_v.flatten(), xx_v.flatten())),
            'scan_sem_pixel_size_x': px_x,
            'scan_sem_pixel_size_y': px_y,
            'scan_sem_Nx_start_pos': scan_Nx_start_pos,
            'scan_Ny_start_pos': scan_Ny_start_pos,
            'sem_nx': nx,
            'sem_ny': ny,
            'step_sem_x': step_x,
            'step_sem_y': step_y,
            'scan_Ny': ny,
            'scan_Nx': nx,
            'scan_step_y': step_y,
            'scan_step_x': step_x,
            'scan_flyback_nx': flyback_nx,
        }
        if use_epix:
            state.update({
                'scan_4d_pixel_size_x': px_x,
                'scan_4d_pixel_size_y': px_y,
                'scan_4d_Nx_start_pos': scan_Nx_start_pos,
                'scan_4d_Ny_start_pos': scan_Ny_start_pos,
                '4d_nx': nx,
                '4d_ny': ny,
                'step_4d_x': step_x,
                'step_4d_y': step_y,
            })
        self.scan_state.update(state)
        return self.scan_state.copy()

    def generate_pulses(self, dwell_time=20e-6, flyback_dur=1e-05, pulse_width=1e-07):
        """Generate legacy pulse timing and acquisition duration."""
        if not self.scan_state:
            raise ValueError("Call setup_scan first.")

        nx = self.scan_state['nx']
        ny = self.scan_state['ny']
        flyback_nx = self.scan_state['flyback_nx']

        dwell_pulse = [pulse_width, dwell_time - pulse_width]
        if flyback_nx == 0:
            pulses = np.asarray(([dwell_pulse] * nx) * ny)
        else:
            flyback_pulse = [pulse_width, (flyback_dur / flyback_nx) - pulse_width]
            pulses = np.asarray(([flyback_pulse] * flyback_nx + [dwell_pulse] * nx) * ny)

        self.scan_state.update({
            'list_pulses': pulses,
            'dwell_time': dwell_time,
            'scan_dwell_time': dwell_time,
            'flyback_dur': flyback_dur,
            'pulse_width': pulse_width,
            'acq_dur': dwell_time * ny * nx + flyback_dur * ny,
        })
        return pulses

    def get_sem_state(self):
        """Return SEM state for the UI, preferring live SEM API values when available."""
        state = {
            "accelerate_voltage_kev": 30,
            # Fixed (hardware_setup.PROBE_CURRENT_PA): SmartSEM's AP_IPROBE is not accurate here.
            "probe_current": float(hardware_setup.PROBE_CURRENT_PA),
            "camera_threshold": 7.5,
            "convergence_angle": 10.0,
            "pixel_size_detector_mrad": 0.618812,
            "wd": 0.008,
            "defocus_A": None,
            "astigmatism_x": 0.0,
            "astigmatism_y":0.0
        }
        if not self.sem_api:
            # Real mode: never hand out the placeholder values above as if they were measured.
            self._sem_failure("Reading SEM state failed: Zeiss SEM is not connected (SmartSEM remote API).")
            return state

        state["pixel_size_detector_mrad"] = 0.618812
        strict = self._strict_sem()

        try:
            ht = self._get_sem_param("AP_ACTUALKV", None)
            if ht is not None:
                ht = float(ht)
                ht_kev = ht / 1000.0 if abs(ht) > 1000.0 else ht
                if ht_kev > 0.0:
                    state["accelerate_voltage_kev"] = ht_kev
                    state["camera_threshold"] = ht_kev / 2.0
        except Exception:
            if strict:
                raise

        try:
            wd = self._get_sem_param("AP_WD", None)
            if wd is not None:
                state["wd"] = float(wd)
        except Exception:
            if strict:
                raise

        # probe_current stays the fixed hardware_setup.PROBE_CURRENT_PA: AP_IPROBE is not read.

        # Refresh threshold from the current accelerating voltage when SEM state is requested.
        state["camera_threshold"] = float(state["accelerate_voltage_kev"]) / 2.0

        return state

    def get_scanning_params(self, step_x=1.0, step_y=1.0):
        """Return scan calibration parameters; prefer live SEM hardware values when connected."""
        step_x = float(step_x)
        step_y = float(step_y)

        def _as_float(value, default):
            try:
                return float(value)
            except Exception:
                return float(default)

        base_pixel_size = None
        width = 1024
        height = 768
        mag = None

        if not self.sem_api:
            self._sem_failure("Reading pixel size failed: Zeiss SEM is not connected (SmartSEM remote API).")
            return None

        wd = self.get_sem_state().get("wd")

        hw_px = self._get_sem_param("AP_PIXEL_SIZE", None)
        try:
            base_pixel_size = float(hw_px)
        except Exception:
            self._sem_failure(f"Zeiss SEM returned an invalid pixel size (AP_PIXEL_SIZE={hw_px!r}).")
            return None

        width = int(_as_float(self._get_sem_param("AP_WIDTH", width), width))
        height = int(_as_float(self._get_sem_param("AP_HEIGHT", height), height))
        mag_val = self._get_sem_param("AP_MAG", None)
        mag = _as_float(mag_val, mag_val) if mag_val is not None else None
        wd = _as_float(self._get_sem_param("AP_WD", wd), wd if wd is not None else 0.0)
        source = "hardware"
        pixel_size_x = base_pixel_size * step_x
        pixel_size_y = base_pixel_size * step_y
        # Persist the effective scan calibration that the UI and preview use after BF step scaling.
        self.scan_state['scan_sem_pixel_size_x'] = pixel_size_x
        self.scan_state['scan_sem_pixel_size_y'] = pixel_size_y
        self.scan_state['scan_sem_base_pixel_size_x'] = base_pixel_size
        self.scan_state['scan_sem_base_pixel_size_y'] = base_pixel_size
        return {
            "pixel_size": (pixel_size_x + pixel_size_y) / 2.0,
            "pixel_size_x": pixel_size_x,
            "pixel_size_y": pixel_size_y,
            "width": width,
            "height": height,
            "mag": mag,
            "wd": wd,
            "source": source,
            "base_pixel_size": base_pixel_size,
            "step_x": step_x,
            "step_y": step_y,
        }

    def set_simulator_only(self, enabled: bool) -> str:
        """Simulator-only mode on / off. On: the SEM API and the Timepix are
        replaced by simulators and is_simulator is set, so nothing below touches
        the Zeiss SEM, the NI-DAQ (scan, fast blanker, triggers) or the Timepix.
        Refused while real hardware is connected or a scan is running, so the
        instrument is never left armed behind the simulator."""
        enabled = bool(enabled)
        if enabled == self.simulator_only:
            return "Simulator mode is already " + ("on." if enabled else "off.")
        if self.is_running or self.is_acquiring or self._raster_owner is not None or self.live_diffraction_running:
            raise RuntimeError("Stop the preview / acquisition / live diffraction first.")
        if enabled:
            if self.sem_api is not None:
                raise RuntimeError("Disconnect the SEM first (Hardware Connections -> Disconnect SEM).")
            if getattr(getattr(self.detector, "driver", None), "device", None) is not None:
                raise RuntimeError("Disconnect the Timepix first (Hardware Connections -> Disconnect Timepix).")
            self._hardware_detector = self.detector
            self._hardware_is_simulator = self.is_simulator
            self.detector = self._fallback_stream_detector
            self.is_simulator = True
            self.simulator_only = True
            return ("Simulator mode ON: no hardware is used. The SEM, the NI-DAQ scan / fast blanker and the "
                    "Timepix are simulated; 'Connect SEM' connects a simulated SEM.")
        self.sem_api = None                 # only ever the simulated API in this mode
        self._external_scan_active = False
        self.detector = self._hardware_detector
        self.is_simulator = self._hardware_is_simulator
        self.simulator_only = False
        return "Simulator mode OFF: real hardware again. Click 'Connect SEM' to connect the Zeiss SEM."

    def connect_sem(self):
        """Connect to Zeiss SmartSEM API when available."""
        if self.sem_api and self.sem_api.api:
            return True
        if self.simulator_only:
            # No SmartSEM, no fast blanker, no external-scan arming.
            self.sem_api = SimulatedSEMAPI()
            self._external_scan_active = False
            logger.info("Simulated SEM connected (simulator-only mode).")
            return True
        sem = ZeissSEMAPI()
        if sem.connect():
            self.sem_api = sem
            logger.info("SEM Connected.")
            self._engage_external_control()
            return True
        if self._strict_sem():
            # Not raised: the controller (and stage, preview UI) must still come up.
            # Every SEM-dependent action will fail loudly until the SEM is connected.
            self.report_error("Zeiss SEM connection failed (SmartSEM remote API 'CZ.EMApiCtrl.1'). "
                              "SEM state, pixel size, WD/defocus and external scan will report errors.")
        else:
            logger.warning("SEM connection unavailable; running without Zeiss remote control.")
        return False

    def _engage_external_control(self):
        """Simple_GUI SEMController.connect after InitialiseRemoting: fast blanker
        engaged (PFI14 HIGH = blanked), then external scan armed."""
        try:
            set_fast_blanker(blanked=True)
        except Exception as e:
            message = f"Fast beam blanker ({hardware_setup.BLANKER_TERM}) could not be engaged: {e}"
            if self._strict_sem():
                self.report_error(message)
            else:
                logger.warning(message)
        self._external_scan_active = False
        try:
            self._prepare_external_scan()
        except Exception:
            logger.debug("External scan arming failed at connect (already reported).", exc_info=True)

    def disconnect_sem(self):
        """Simple_GUI SEMController.disconnect: disarm external scan, blank, then
        release the fast blanker (PFI14 LOW) and drop the API handle."""
        if self.simulator_only:
            self.sem_api = None
            self._external_scan_active = False
            logger.info("Simulated SEM disconnected.")
            return True
        self._close_beam_positioner()
        if self.sem_api:
            self._set_sem_param("DP_EXT_SCAN_CONTROL", "Off", cleanup=True)
            self._execute_sem_command("CMD_FREEZE_ALL", cleanup=True)
            self._set_sem_param("DP_BEAM_BLANKED", "Yes", cleanup=True)
        try:
            set_fast_blanker(blanked=False)
        except Exception:
            logger.debug("Releasing the fast blanker failed.", exc_info=True)
        self._external_scan_active = False
        if self.sem_api:
            self.sem_api.api = None
            self.sem_api = None
        logger.info("SEM Disconnected.")
        return True

    def _close_beam_positioner(self):
        positioner = getattr(self, "_beam_positioner", None)
        if positioner is not None:
            positioner.close()
            self._beam_positioner = None

    def _prepare_external_scan(self):
        """Match legacy Zeiss external-scan arming sequence when SEM API is available."""
        if not self.sem_api:
            # Without arming, the DAQ would scan but the SEM ignores the external scan input.
            self._sem_failure("External scan could not be armed: Zeiss SEM is not connected (SmartSEM remote API).")
            return
        if self._external_scan_active:
            return
        # Simple_GUI SEMController.connect sequence. The beam is unblanked only by
        # the NI fast blanker (PFI14) during each frame, never via DP_BEAM_BLANKED.
        # Marked active first so disconnect_sem restores the SEM even if arming
        # fails partway (real mode raises on a failed write).
        self._external_scan_active = True
        self._set_sem_param("DP_BEAM_BLANKED", "Yes")
        self._set_sem_param("DP_EXT_SCAN_CONTROL", "On")
        self._set_sem_param("DP_EXT_SCAN_SELECT", "Ext 1")
        self._execute_sem_command("CMD_UNFREEZE_ALL")

    def _finish_external_scan(self, keep_alive: bool = False):
        """No per-scan disarm: as in the Simple_GUI, external scan stays armed
        until disconnect_sem (the NI fast blanker blanks between frames)."""
        return

    def acquire_SE2(self, config: ScanConfig = None, hw_params: dict = None):
        """Alias for plugin compatibility."""
        # Use defaults if not provided (for simple calls)
        config = config or ScanConfig()
        hw_params = hw_params or self._default_hw_params()
        result = self.acquire_standard(config, hw_params)
        return result.data.get("inlens"), result.data.get("se2")

    def open_scan(self, config: ScanConfig):
        """Alias for plugin 'Snap' acquisition."""
        hw_params = self._default_hw_params()
        res = self.acquire_standard(config, hw_params)
        return res.data.get("inlens") # Return primary channel

    def start_preview(self, config, callback):
        """Start a simple live preview loop for Nion adapters."""
        if self._preview_thread and self._preview_thread.is_alive():
            return

        self._preview_stop.clear()

        def preview_loop():
            while not self._preview_stop.is_set():
                if isinstance(self.detector, AnalogDetector):
                    result = self.acquire_standard(config, self._default_hw_params())
                    callback(result.data)
                else:
                    image = self.acquire_ptycho_preview(
                        ny=config.ny,
                        nx=config.nx,
                        dwell_time=config.dwell_time,
                    )
                    callback({"inlens": image, "se2": image})
                time.sleep(0.05)

        self._preview_thread = threading.Thread(target=preview_loop, daemon=True)
        self._preview_thread.start()

    def stop_preview(self):
        self._preview_stop.set()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1.0)

    def acquire_standard(self, config: ScanConfig, hw_params: dict):
        """
        Runs a standard InLens/SE2 scan using AnalogDetector.
        """
        if self.is_simulator:
            result = SEMSimulator(config).acquire_standard(config, hw_params)
            return DetectorResult(result)

        if not isinstance(self.detector, AnalogDetector):
            raise ValueError("acquire_standard requires an AnalogDetector.")

        enable_ai = bool(hw_params.get("enable_ai", True))
            
        model = ScanModel(config)
        y_pos, x_pos = model.generate_coordinates()
        volts = model.map_to_voltages(y_pos, x_pos, hw_params)
        hardware_setup.check_scan_volts(volts, config.ny, config.nx, config.step_y, config.step_x)
        pulses = model.generate_pulses()

        # 1. Prepare Scanner (AO, CO)
        self.daq.create_ao_task(
            hw_params['ao_channels'],
            1.0 / config.dwell_time,
            volts,
            hw_params['co_term'],
            hw_params.get('ref_clk_src'),
            hw_params.get('ref_clk_rate'),
        )
        self.daq.create_co_task(
            hw_params['co_chan'],
            pulses,
            hw_params['co_term'],
            hw_params.get('ref_clk_src'),
            hw_params.get('ref_clk_rate'),
            hw_params.get('co_output_buf_size'),
        )
        
        # 2. Prepare Detector (AI) only when explicitly enabled.
        if enable_ai:
            det_config = {
                'num_samples': config.nx * config.ny + config.flyback_nx * config.ny,
                'ny': config.ny,
                'nx': config.nx,
                'clock_src': hw_params['co_term'],
                'ai_channels': hw_params.get('ai_channels', hardware_setup.AI_CHANNELS),
                'dwell_time': config.dwell_time,
                'flyback_duration': config.flyback_duration,
                'flyback_nx': config.flyback_nx,
                'ref_clk_src': hw_params.get('ref_clk_src'),
                'ref_clk_rate': hw_params.get('ref_clk_rate'),
            }
            self.detector.prepare(det_config)
        
        # 3. Fire!
        self.is_running = True
        try:
            self._prepare_external_scan()
            if enable_ai:
                self.detector.start()
            self.daq.start_all()
            
            self.daq.wait_until_done(timeout=config.ny * config.nx * config.dwell_time * 1.5 + 5.0)
            
            # 4. Collection
            if enable_ai:
                result = self.detector.get_result()
            else:
                result = DetectorResult(
                    data={
                        "inlens": np.zeros((config.ny, config.nx + config.flyback_nx), dtype=np.float64),
                        "se2": np.zeros((config.ny, config.nx + config.flyback_nx), dtype=np.float64),
                    },
                    params={"legacy_ao_co_only": True},
                )
        finally:
            self.daq.stop_all()
            self.daq.close_all()
            if enable_ai:
                self.detector.stop()
            self._finish_external_scan(keep_alive=False)
            self.is_running = False
        
        return result

    def acquire_ptycho_preview(self, ny=256, nx=256, mask=None, dwell_time=None, **kwargs):
        """Acquire or simulate a 2D BF preview image from TPX3-style hit data."""
        config_kwargs = {
            "ny": ny,
            "nx": nx,
            "dwell_time": dwell_time or kwargs.pop("dwell_time", self._last_scan_config.dwell_time),
        }
        config_kwargs.update(kwargs)
        config = ScanConfig(**config_kwargs)
        result = self.acquire_bf_preview(
            ny=config.ny,
            nx=config.nx,
            mask=mask,
            dwell_time=config.dwell_time,
            keep_alive=False,
            return_dict=True,
        )
        return result["bf_image"]

    def acquire_bf_preview(self, ny=500, nx=500, mask=None, step_x=1, step_y=1, dwell_time=20e-6, keep_alive=False, return_dict=True, **kwargs):
        """Compatibility wrapper for BF preview notebooks and scripts."""
        self.save_raw_data = False
        if self.is_simulator:
            config = ScanConfig(ny=ny, nx=nx, step_x=step_x, step_y=step_y, dwell_time=dwell_time, **kwargs)
            processor = BFPreviewStreamProcessor(
                config.ny,
                config.nx,
                config.flyback_nx,
                config.dwell_time,
                config.flyback_duration,
                mask=mask,
            )
            self._stream_processor = processor
            worker = threading.Thread(target=processor.run_worker, daemon=True)
            worker.start()
            try:
                hw_params = self._default_hw_params()
                hw_params.update({
                    'threshold': kwargs.get('threshold', kwargs.get('ThresholdVal', kwargs.get('thresholdVal', 3.5))),
                    'detector_y': kwargs.get('detector_y', kwargs.get('ky', 256)),
                    'detector_x': kwargs.get('detector_x', kwargs.get('kx', 256)),
                    'mean_hits_per_pattern': kwargs.get('mean_hits_per_pattern', 40),
                    'address_mode': kwargs.get('address_mode', "uniform"),
                    'max_hits': kwargs.get('max_hits', 20_000_000),
                })
                if "xml_path" in kwargs:
                    hw_params["xml_path"] = kwargs["xml_path"]
                self.acquire_streaming(config, hw_params, processor, keep_alive=keep_alive)
                frame_data = processor.get_frame_data()
            finally:
                processor.stop()
                worker.join(timeout=1.0)
            if not return_dict:
                return frame_data["bf_image"]
            frame_data["config"] = config
            return frame_data

        self.scan_state['detector_mask'] = mask
        self.is_acquiring = True

        if self.bf_preview_processor:
            self.bf_preview_processor.reset()

        try:
            self.acquire_data(
                defocus=0,
                ny=ny,
                nx=nx,
                step_y=step_y,
                step_x=step_x,
                start_x=kwargs.get('start_x'),
                start_y=kwargs.get('start_y'),
                use_epix=True,
                shutterStart=kwargs.get('shutterStart', 0),
                thresholdVal=kwargs.get('thresholdVal', kwargs.get('ThresholdVal', kwargs.get('threshold', 3.5))),
                dwell_time=dwell_time,
                keep_alive=keep_alive,
                xml_path=kwargs.get('xml_path'),
            )
        finally:
            if not keep_alive:
                self.stop_epix_streaming()
            elif self.device is not None and self.acq_ch is not None:
                try:
                    self.device.acq.abort(self.acq_ch)
                except Exception:
                    pass
                try:
                    self.device.acq.end(self.acq_ch)
                except Exception:
                    pass
            self.is_acquiring = False

        if self.bf_preview_processor:
            frame_data = self.bf_preview_processor.get_frame_data()
            if not return_dict:
                return frame_data["bf_image"]
            return frame_data

        image = np.zeros((ny, nx), dtype=np.float32)
        if not return_dict:
            return image
        return {"raw_data": None, "bf_image": image, "processed_hits": 0}

    def acquire_4d_stem(
        self,
        defocus=0.0,
        ny=64,
        nx=64,
        ky=256,
        kx=256,
        step_y=1.0,
        step_x=1.0,
        start_y=0.0,
        start_x=0.0,
        dwell_time=20e-6,
        **kwargs,
    ):
        """Acquire a 4D-STEM data cube through the detector-based TPX3 path."""
        self._notify_progress("preparing")
        self.ensure_stem_mode("4D-STEM")
        self._require_raster_free("4D-STEM")
        self.save_raw_data = True
        config = ScanConfig(
            ny=int(ny),
            nx=int(nx),
            step_y=float(step_y),
            step_x=float(step_x),
            start_y=float(start_y),
            start_x=float(start_x),
            dwell_time=float(dwell_time),
        )

        try:
            from ..drivers.tpx3 import _ADVS_AVAILABLE
        except Exception:
            _ADVS_AVAILABLE = False

        if getattr(self.detector, "produces_tpx3_hits", False):
            if isinstance(self.detector, TPX3Detector) and not _ADVS_AVAILABLE and not self.is_simulator:
                if not self.allow_simulator_fallback:
                    self._no_simulator_fallback("4D-STEM acquisition failed: TPX3 SDK (advaspec) is not available.")
                logger.warning("TPX3 SDK is unavailable; using simulated 4D-STEM acquisition fallback.")
                return self._simulate_4d_stem_fallback(
                    defocus=defocus,
                    ny=ny,
                    nx=nx,
                    ky=kwargs.get("detector_y", ky),
                    kx=kwargs.get("detector_x", kx),
                    step_y=step_y,
                    step_x=step_x,
                    start_y=start_y,
                    start_x=start_x,
                    dwell_time=dwell_time,
                    mean_hits_per_pattern=kwargs.get("mean_hits_per_pattern"),
                    max_hits=kwargs.get("max_hits", 2_000_000),
                    address_mode=kwargs.get("address_mode"),
                    seed=kwargs.get("seed"),
                    detector_size=kwargs.get("detector_size"),
                )
            # Refuse an out-of-field scan before the mask reconnect touches the Timepix.
            model = ScanModel(config)
            hardware_setup.check_scan_volts(model.map_to_voltages(*model.generate_coordinates(), self._default_hw_params()),
                                            config.ny, config.nx, config.step_y, config.step_x)
            with self._level_trigger("4D-STEM"), self._mask_lifted("4D-STEM"):
                return acquire_4d_stem_from_detector(
                    self,
                    config,
                    ky=int(kwargs.get("detector_y", ky)),
                    kx=int(kwargs.get("detector_x", kx)),
                    threshold=kwargs.get("threshold", kwargs.get("ThresholdVal", kwargs.get("thresholdVal", 10))),
                    defocus=float(defocus),
                    xml_path=kwargs.get("xml_path"),
                    detector_size=kwargs.get("detector_size"),
                )

        if not _ADVS_AVAILABLE:
            if not self.allow_simulator_fallback:
                self._no_simulator_fallback("4D-STEM acquisition failed: TPX3 SDK (advaspec) is not available.")
            logger.warning("TPX3 SDK is unavailable; using simulated 4D-STEM acquisition fallback.")
            return self._simulate_4d_stem_fallback(
                defocus=defocus,
                ny=ny,
                nx=nx,
                ky=kwargs.get("detector_y", ky),
                kx=kwargs.get("detector_x", kx),
                step_y=step_y,
                step_x=step_x,
                start_y=start_y,
                start_x=start_x,
                dwell_time=dwell_time,
                mean_hits_per_pattern=kwargs.get("mean_hits_per_pattern"),
                max_hits=kwargs.get("max_hits", 2_000_000),
                address_mode=kwargs.get("address_mode"),
                seed=kwargs.get("seed"),
                detector_size=kwargs.get("detector_size"),
            )

        with self._mask_lifted("4D-STEM"):
            try:
                self.acquire_data(
                    defocus=defocus,
                    ny=int(ny),
                    nx=int(nx),
                    step_y=step_y,
                    step_x=step_x,
                    start_x=start_x,
                    start_y=start_y,
                    use_epix=True,
                    dwell_time=dwell_time,
                    thresholdVal=kwargs.get("thresholdVal", kwargs.get("ThresholdVal", kwargs.get("threshold", 10))),
                    xml_path=kwargs.get("xml_path"),
                )
                data = self.process_4dstem()
                window = detector_window(kwargs.get("detector_size"), *np.shape(data)[-2:]) if data is not None else None
                if window is not None:      # legacy path: the full cube exists already, cut it
                    y0, x0, d = window
                    data = np.ascontiguousarray(data[..., y0:y0 + d, x0:x0 + d])
                return data
            finally:
                self.stop_epix_streaming(clear_raw_hits=False)

    def _simulate_4d_stem_fallback(
        self,
        *,
        defocus=0.0,
        ny=64,
        nx=64,
        ky=256,
        kx=256,
        step_y=1.0,
        step_x=1.0,
        start_y=0.0,
        start_x=0.0,
        dwell_time=20e-6,
        mean_hits_per_pattern=None,
        max_hits=2_000_000,
        address_mode=None,
        seed=None,
        detector_size=None,
    ):
        config = ScanConfig(
            ny=int(ny),
            nx=int(nx),
            step_y=float(step_y),
            step_x=float(step_x),
            start_y=float(start_y),
            start_x=float(start_x),
            dwell_time=float(dwell_time),
        )
        self._last_scan_config = config

        base_mean_hits = 4 if int(config.ny) * int(config.nx) > 65536 else 128
        mean_hits = int(mean_hits_per_pattern) if mean_hits_per_pattern is not None else base_mean_hits
        max_hits = int(max_hits)
        expected_hits = int(config.ny) * int(config.nx) * int(mean_hits)
        if expected_hits > max_hits:
            mean_hits = max(1, max_hits // max(1, int(config.ny) * int(config.nx)))

        if seed is None:
            seed = self._fallback_stream_detector._scan_index + 1
            self._fallback_stream_detector._scan_index += 1

        hits, metadata = simulate_tpx3_hits(
            config,
            ky=int(ky),
            kx=int(kx),
            defocus=float(defocus),
            mean_hits_per_pattern=mean_hits,
            seed=int(seed),
            address_mode=str(address_mode or ("uniform" if int(config.ny) * int(config.nx) > 65536 else "pattern")),
            max_hits=max_hits,
        )
        return hits_to_4d(
            hits,
            config,
            ky=int(ky),
            kx=int(kx),
            shutter_start_ticks=metadata["shutterStart"],
            detector_size=detector_size,
        )

    def acquire_4dstem(self, *args, **kwargs):
        """Legacy alias for older notebooks and plugin code."""
        return self.acquire_4d_stem(*args, **kwargs)

    def process_4dstem(self, data_path=None):
        """Legacy 4D-STEM reconstruction from raw TPX3 hits."""
        if self._raw_epix_hits:
            normalized_chunks = [self._normalize_tpx3_hits(chunk) for chunk in self._raw_epix_hits]
            normalized_chunks = [chunk for chunk in normalized_chunks if len(chunk) > 0]
            if normalized_chunks:
                arr = np.concatenate(normalized_chunks)
            else:
                arr = np.zeros(0, dtype=self._hits_dtype)
        elif data_path:
            file_stats = os.stat(data_path)
            n_hits = int((file_stats.st_size) * 8 / 128)
            with open(data_path, 'rb') as f_raw:
                data_raw = f_raw.read(16 * n_hits)
            arr = np.frombuffer(data_raw, dtype=self._hits_dtype)
        else:
            arr = np.zeros(0, dtype=self._hits_dtype)
        toa, address = arr['toa'], arr['address']

        indices = np.argsort(toa)
        toa_s, addr_s = toa[indices], address[indices]
        scan_Nx = self.scan_state['nx']
        scan_Ny = self.scan_state['ny']
        scan_Nx_all = scan_Nx + self.scan_state['flyback_nx']
        dt = 1.5625e-09
        t_pixel = self.scan_state['dwell_time']
        t_flyback = self.scan_state['flyback_dur']
        t_line = t_flyback + t_pixel * scan_Nx
        t_dstart = self.scan_state['shutterStart'] * dt

        scan_Nx_incl_flyb = scan_Nx + 1
        N_pixel_incl_flyb = scan_Ny * scan_Nx_incl_flyb
        scan_pixel_dt = np.zeros((scan_Ny, scan_Nx_incl_flyb, 2))
        dt_dstart = t_dstart / dt
        dt_pixel = t_pixel / dt
        dt_flyback = t_flyback / dt
        dt_line = t_line / dt

        for i_row in range(scan_Ny):
            for i_line in range(scan_Nx_incl_flyb):
                if i_line == 0:
                    dt_pstart = dt_dstart + i_row * dt_line
                else:
                    dt_pstart = dt_dstart + dt_flyback + i_row * dt_line + (i_line - 1) * dt_pixel
                scan_pixel_dt[i_row, i_line, 0] = dt_pstart

        dt_pixel_matrix = np.ones((scan_pixel_dt.shape[0], scan_pixel_dt.shape[1])) * dt_pixel
        dt_pixel_matrix[:, 0] = dt_flyback
        scan_pixel_dt[:, :, 1] = scan_pixel_dt[:, :, 0] + dt_pixel_matrix
        scan_pixel_dt_flat = scan_pixel_dt.reshape(N_pixel_incl_flyb, 2)

        pixel_indices = np.searchsorted(scan_pixel_dt_flat[:, 1], toa_s, side='right')
        valid = (pixel_indices >= 0) & (pixel_indices < N_pixel_incl_flyb)

        data4d_imgNy = 256
        data4d_imgNx = 256
        data4d = np.zeros((scan_Ny, scan_Nx_incl_flyb, data4d_imgNy, data4d_imgNx), dtype=np.float32)
        det_y, det_x = np.unravel_index(addr_s[valid], (data4d_imgNy, data4d_imgNx))
        scan_indices = pixel_indices[valid]
        scan_y, scan_x = np.unravel_index(scan_indices, (scan_Ny, scan_Nx_incl_flyb))
        np.add.at(data4d, (scan_y, scan_x, det_y, det_x), 1)
        return data4d[:, 1:, :, :]

    def stop_epix_streaming(self, clear_raw_hits=True):
        """Legacy name used by earlier BF preview scripts."""
        with self._epix_callback_lock:
            self._epix_stopping = True
        if self._stream_processor:
            self._stream_processor.stop()
        if self.bf_preview_processor:
            self.bf_preview_processor.stop()
        # External scan stays armed until disconnect_sem (Simple_GUI behavior);
        # between frames the NI fast blanker (PFI14) keeps the beam blanked.
        if self.device is not None:
            if self.acq_ch is not None:
                try:
                    if hasattr(self.device.acq, "setDataCallback"):
                        self.device.acq.setDataCallback(self.acq_ch, None)
                except Exception:
                    pass
                try:
                    self.device.acq.abort(self.acq_ch)
                except Exception:
                    pass
                try:
                    self.device.acq.end(self.acq_ch)
                except Exception:
                    pass
            self._wait_for_epix_callbacks(flush_timeout=2.0, idle_window=0.1)
            try:
                for boardId in reversed(self.boardIds):
                    self.device.board.powerOff(boardId)
            except Exception:
                pass
            try:
                self.device.close()
            except Exception:
                pass
            try:
                self.device.finalize()
            except Exception:
                pass
        if isinstance(self.detector, TPX3Detector):
            try:
                self.detector.stop()
            except Exception:
                pass
        try:
            self._fallback_stream_detector.stop()
        except Exception:
            pass
        if self._stream_processor:
            try:
                self._stream_processor.hit_queue.join()
            except Exception:
                pass
        if self.bf_preview_processor:
            try:
                self.bf_preview_processor.hit_queue.join()
            except Exception:
                pass
            self.bf_preview_processor = None
        self._stream_processor = None
        self.device = None
        self.boardIds = []
        self.acq_ch = None
        if clear_raw_hits:
            self._raw_epix_hits = []
        self.is_running = False
        self._reset_epix_callback_tracking()

    def request_stop_epix_streaming(self):
        """Abort the current TPX3 scan without tearing down shared controller state."""
        with self._epix_callback_lock:
            self._epix_stopping = True

        if self._stream_processor:
            try:
                self._stream_processor.quiesce()
            except Exception:
                pass
        if self.bf_preview_processor:
            try:
                self.bf_preview_processor.quiesce()
            except Exception:
                pass

        if self.device is not None and self.acq_ch is not None:
            try:
                if hasattr(self.device.acq, "setDataCallback"):
                    self.device.acq.setDataCallback(self.acq_ch, None)
            except Exception:
                pass
            try:
                self.device.acq.abort(self.acq_ch)
            except Exception:
                pass
            try:
                self.device.acq.end(self.acq_ch)
            except Exception:
                pass

        if isinstance(self.detector, TPX3Detector):
            try:
                self.detector.finish_acquisition(flush_timeout=0.5, idle_window=0.05)
            except Exception:
                pass

        try:
            self.daq.stop_all()
        except Exception:
            pass

    def acquire_data(self, defocus=0, ny=500, nx=500, step_y=1, step_x=1, start_x=None, start_y=None, dwell_time=20e-6, use_epix=False, shutterStart=0, thresholdVal=3.5, **kwargs):
        """Legacy hardware acquisition path used by the old BF preview flow."""
        original_wd = None
        if self._strict_sem():
            self._require_sem("Acquisition aborted before scanning")
        if self.device is None:
            if self.sem_api:
                self._set_sem_param("DP_BEAM_BLANKED", "Yes")
                self._set_sem_param("DP_EXT_SCAN_CONTROL", "On")
                self._set_sem_param("DP_EXT_SCAN_SELECT", "Ext 1")
                self._execute_sem_command("CMD_UNFREEZE_ALL")

            self.setup_scan(
                ny=ny,
                nx=nx,
                step_y=step_y,
                step_x=step_x,
                start_x=start_x,
                start_y=start_y,
                use_epix=use_epix,
                dwell_time=dwell_time,
            )
            self.generate_pulses(dwell_time=dwell_time)
            ss = self.scan_state

            if use_epix:
                self.set_up_epix(shutterStart, thresholdVal, xml_path=kwargs.get("xml_path"))
        else:
            ss = self.scan_state

        # Only a real defocus touches the WD (Simple_GUI: `if ... and defocus_nm`).
        if self.sem_api and float(defocus or 0.0) != 0.0:
            original_wd = self._apply_sem_defocus(float(defocus))
        try:
            try:
                import nidaqmx
                from nidaqmx.constants import AcquisitionType, Edge, Level
                from nidaqmx.types import CtrTime
            except ImportError:
                nidaqmx = None

            if nidaqmx is None:
                if use_epix and hasattr(self, 'dataFunc') and self.dataFunc:
                    dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
                    mock_hits = np.zeros(1000, dtype=dtype_hits)
                    mock_hits['address'] = np.random.randint(0, 256 * 256, 1000)
                    mock_hits['toa'] = (shutterStart + np.linspace(0, 1e7, 1000)).astype(np.uint64)
                    mock_hits['tot'] = np.random.randint(10, 100, 1000)
                    self.dataFunc(mock_hits, {'shutterStart': shutterStart})
                return None

            hp = self.hardware_params
            with nidaqmx.Task() as co_task, nidaqmx.Task() as ao_task:
                co_time_data = [CtrTime(pulse[0], pulse[1]) for pulse in ss['list_pulses']]

                co_channel = co_task.co_channels.add_co_pulse_chan_time(
                    hardware_setup.PIXEL_CLOCK_CTR,
                    name_to_assign_to_channel="CO_Channel",
                    idle_state=Level.HIGH,
                    initial_delay=0.05,
                )
                co_task.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=len(co_time_data))
                co_task.timing.ref_clk_src = hardware_setup.REF_CLK_SRC
                co_task.timing.ref_clk_rate = hardware_setup.REF_CLK_RATE
                co_channel.co_pulse_term = hardware_setup.PIXEL_CLOCK_TERM
                co_task.out_stream.output_buf_size = kwargs.get('co_output_buf_size', 1000000)
                co_task.write(co_time_data)

                ao_task.ao_channels.add_ao_voltage_chan(
                    hardware_setup.AO_CHANNELS,
                    name_to_assign_to_channel="AO_Channel",
                    min_val=-hp['SEM_ext_maxVolt_x'],
                    max_val=hp['SEM_ext_maxVolt_x'],
                )
                ao_task.timing.cfg_samp_clk_timing(
                    rate=1 / dwell_time,
                    source=hardware_setup.PIXEL_CLOCK_TERM,
                    active_edge=Edge.FALLING,
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=ss['total_n'],
                )
                ao_task.timing.ref_clk_src = hardware_setup.REF_CLK_SRC
                ao_task.timing.ref_clk_rate = hardware_setup.REF_CLK_RATE
                ao_task.write(ss['scan_pos_volt'])

                if self.sem_api:
                    self._set_sem_param("DP_BEAM_BLANKED", "No")
                if use_epix and self.device is not None and self.acq_ch is not None and self.dataFunc:
                    self._reset_epix_callback_tracking()
                    self.device.acq.setDataCallback(self.acq_ch, self.dataFunc)
                    self.device.acq.begin(self.acq_ch)

                ao_task.start()
                co_task.start()
                co_task.wait_until_done(timeout=ss['acq_dur'] + 3)
                co_task.stop()
                ao_task.stop()
                if use_epix and self.device is not None and self.acq_ch is not None:
                    try:
                        self.device.acq.end(self.acq_ch)
                    except Exception:
                        logger.exception("Failed to end legacy TPX3 acquisition cleanly after scan completion.")
                    self._wait_for_epix_callbacks()
                if not kwargs.get("keep_alive", False) and self.sem_api:
                    self._set_sem_param("DP_BEAM_BLANKED", "Yes", cleanup=True)
        finally:
            self._restore_sem_wd(original_wd)
        return None

    def set_up_epix(self, shutterStart, thresholdVal, xml_path=None):
        """Legacy TPX3 setup path used by the old BF preview flow."""
        from ..drivers.tpx3 import advs

        self.scan_state['shutterStart'] = shutterStart

        if self.device is not None:
            logger.info("Reusing existing detector handles for persistent streaming.")
        else:
            self.device = advs.Device()
            self.device.open('usb:ix:0')
            self.boardIds = self.device.board.getBoardIds()
            for boardId in self.boardIds:
                self.device.board.powerOn(boardId)

            self.device.chip.refresh()
            self.device.bias.setBias('0', 50)
            thresholds = self.device.chip.getThresholdIds()

            from ..drivers.tpx3 import TPX3Driver
            config_path = TPX3Driver()._resolve_config_xml_path(xml_path)
            if config_path is None:
                raise FileNotFoundError("TPX3 config XML (E10-W0128.xml) not found; set TPX3_XML_PATH or pass xml_path.")
            with open(config_path, "rb") as f:
                xml_string = f.read().decode("utf-8")

            self.device.config.load("xml", xml_string)
            self.device.chip.setThreshold(thresholds[0], thresholdVal)
            self.device.chip.getThreshold('0')
            self.device.chip.selectMode('0:tpx3-dd-toa-tot')
            self.device.trigger.selectMode('hardware-start-shutter-duration')
            self.device.trigger.setShutterDuration(self.scan_state['acq_dur'])

            self.acquisition_metadata = {}
            self._raw_epix_hits = []

            def dataFunc(acq_data, metadata):
                with self._epix_callback_lock:
                    if self._epix_stopping:
                        return
                    self._epix_active_callbacks += 1
                    self._epix_callback_seen = True
                    self._epix_callbacks_idle.clear()
                try:
                    if self._epix_stopping:
                        return
                    self.acquisition_metadata = metadata
                    normalized_hits = self._normalize_tpx3_hits(acq_data)
                    if self.bf_preview_processor and not self.save_raw_data and not self._epix_stopping:
                        self.bf_preview_processor.add_chunk(normalized_hits, metadata)
                    if self.save_raw_data and not self._epix_stopping:
                        self._raw_epix_hits.append(normalized_hits.copy())
                finally:
                    with self._epix_callback_lock:
                        self._epix_active_callbacks = max(0, self._epix_active_callbacks - 1)
                        self._epix_last_callback_time = time.monotonic()
                        if self._epix_active_callbacks == 0:
                            self._epix_callbacks_idle.set()

            self.dataFunc = dataFunc
            self.acq_ch = self.device.acq.getChannelIds()[0]

        params_match = (
            self.bf_preview_processor is not None and
            self.bf_preview_processor.nx == self.scan_state['nx'] and
            self.bf_preview_processor.ny == self.scan_state['ny'] and
            self.bf_preview_processor.dwell_time == self.scan_state['dwell_time']
        )

        if params_match:
            self.bf_preview_processor.reset()
        else:
            self.bf_preview_processor = BFPreviewStreamProcessor(
                ny=self.scan_state['ny'],
                nx=self.scan_state['nx'],
                flyback_nx=self.scan_state['flyback_nx'],
                dwell_time=self.scan_state['dwell_time'],
                flyback_dur=self.scan_state['flyback_dur'],
                mask=self.scan_state.get('detector_mask'),
                shutter_sync_callback=self._update_shutter_start,
            )
            self._stream_processor = self.bf_preview_processor
            worker = threading.Thread(target=self.bf_preview_processor.run_worker, daemon=True)
            worker.start()

    def acquire_streaming(self, config: ScanConfig, hw_params: dict, stream_processor, keep_alive=True):
        """
        Runs a 4D-STEM / BF Preview scan using TPX3Detector and StreamProcessor.
        """
        if not getattr(self.detector, "produces_tpx3_hits", False):
            raise ValueError("acquire_streaming requires a detector that produces TPX3-style hits.")
        self._require_stem_mode("Scan refused")
        if self._strict_sem():
            self._require_sem("BF preview / streaming scan aborted before scanning")
        original_wd = None

        print(
            "acquire_streaming: "
            f"nx={int(config.nx)}, ny={int(config.ny)}, "
            f"step_x={float(config.step_x)}, step_y={float(config.step_y)}, "
            f"dwell_us={float(config.dwell_time) * 1e6:.3f}, "
            f"threshold={float(hw_params.get('threshold', 3.5))}"
        )

        model = ScanModel(config)
        y_pos, x_pos = model.generate_coordinates()
        volts = model.map_to_voltages(y_pos, x_pos, hw_params)
        hardware_setup.check_scan_volts(volts, config.ny, config.nx, config.step_y, config.step_x)
        pulses = model.generate_pulses()
        with_ai = self._scan_uses_analog_inputs(config) if _NIDAQMX_AVAILABLE and not self.is_simulator else True

        # 1. Prepare TPX3 Detector
        det_config = {
            'threshold': hw_params.get('threshold', 3.5),
            'scan_config': config,
            'ky': hw_params.get('detector_y', hw_params.get('ky', 256)),
            'kx': hw_params.get('detector_x', hw_params.get('kx', 256)),
            'defocus': hw_params.get('defocus', 0.0),
        }
        for key in ("mean_hits_per_pattern", "seed", "address_mode", "max_hits", "xml_path"):
            if key in hw_params:
                det_config[key] = hw_params[key]
        active_detector = self.detector
        if not active_detector.prepare(det_config):
            if isinstance(active_detector, TPX3Detector) and not self.allow_simulator_fallback:
                reason = getattr(getattr(active_detector, "driver", None), "last_error", None)
                self._no_simulator_fallback(
                    f"BF preview failed: TPX3 detector could not be prepared ({reason or 'see log'}). "
                    "Check detector power/USB, the advssdk SDK and the config XML."
                )
            if isinstance(active_detector, TPX3Detector):
                logger.warning(
                    "TPX3 detector prepare failed; using SimulatedTPX3Detector for this streaming scan."
                )
                active_detector = self._fallback_stream_detector
                active_detector.prepare(det_config)
            else:
                raise RuntimeError("TPX3 detector prepare failed.")
        
        # 2+3. One raster frame with the Simple_GUI task set (pixel clock, fast
        # blanker window, Timepix trigger relay, AO, AI); see drivers.daq.run_raster_frame.
        self.is_running = True
        dur = config.ny * (config.dwell_time * config.nx + config.flyback_duration)
        total_scan_N = int(volts.shape[1])
        completed = False

        def start_detector():
            # Armed where the GUI arms the Timepix: after the output tasks are written.
            if not active_detector.start(dur, callback_func=stream_processor.add_chunk):
                raise RuntimeError("TPX3 detector start failed.")

        try:
            # Only a real defocus (4D-STEM) touches the WD; BF preview frames never
            # do (Simple_GUI: `if ... and defocus_nm`).
            if self.sem_api and float(hw_params.get("defocus") or 0.0) != 0.0:
                original_wd = self._apply_sem_defocus(float(hw_params["defocus"]))
            self._prepare_external_scan()
            self._close_beam_positioner()  # a parked-beam AO task would block the raster AO lines
            self._notify_progress("scanning", duration_s=float(dur), points=int(config.nx) * int(config.ny))
            if _NIDAQMX_AVAILABLE and not self.is_simulator:
                self.last_ai_data = run_raster_frame(
                    volts, pulses, total_scan_N, dur, float(config.dwell_time),
                    int(config.flyback_nx), float(config.flyback_duration),
                    start_detector=start_detector, with_ai=with_ai,
                    tpx_level_trigger=self._tpx_level_trigger_active(active_detector),
                )
                self._publish_se_images(self.last_ai_data, config)
            else:
                if not self.allow_simulator_fallback and not self.is_simulator:
                    self._no_simulator_fallback("Scan failed: nidaqmx (NI-DAQ) is not available.")
                # Simulated detector only; no beam is scanned. It streams its hits over
                # the frame time, so only wait out what is left of that time.
                started = time.monotonic()
                start_detector()
                remaining = dur - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
            completed = True
            self._notify_progress("processing")
        finally:
            # 4. Finalize (Timepix abort/end after the NI tasks, as in the GUI)
            try:
                if keep_alive and completed:
                    if isinstance(active_detector, TPX3Detector):
                        try:
                            active_detector.driver.end_acquisition()
                        except Exception:
                            logger.exception("Failed to end persistent TPX3 acquisition cleanly.")
                    else:
                        try:
                            active_detector.stop()
                        except Exception:
                            logger.exception("Failed to stop non-persistent detector cleanly.")
                    self._finish_external_scan(keep_alive=True)
                else:
                    active_detector.stop()
                    self._finish_external_scan(keep_alive=False)
            finally:
                self._restore_sem_wd(original_wd)
                self.is_running = False
        
        return True # Result is processed asynchronously in stream_processor

    # --- Timepix hardware mask (Simple_GUI on_apply_mask / on_remove_mask) ------

    def _tpx_driver(self):
        driver = getattr(self.detector, "driver", None)
        if not isinstance(self.detector, TPX3Detector) or driver is None:
            raise RuntimeError("The Timepix3 detector is not in use (simulated detector).")
        return driver

    # --- Timepix connect / disconnect (Simple_GUI Connections tab) ----------------

    def connect_detector(self, xml_path=None, threshold=None) -> str:
        """Simple_GUI 'Connect Timepix' (TimepixController.connect): STEM chip and
        trigger mode, the mask from Apply Mask (if any), bias, threshold. Scans
        reuse this connection; without it the first scan connects."""
        if self.simulator_only:
            return "Simulator mode: the Timepix is simulated (no detector is connected)."
        driver = self._tpx_driver()
        if driver.device is not None:
            return "Timepix already connected."
        if self.is_running:
            raise RuntimeError("Stop the scan first.")
        threshold = float(threshold if threshold is not None else (driver.threshold_val or hardware_setup.DEFAULT_THRESHOLD))
        if not driver.initialize(config_xml_path=xml_path or None, threshold_val=threshold):
            raise RuntimeError(f"Timepix connection failed: {driver.last_error}")
        mask = " with the circular mask" if driver.mask_enabled else ""
        return f"Timepix connected and configured (STEM mode{mask}, threshold {threshold:g}, {driver.xml_path})."

    def disconnect_detector(self) -> str:
        """Simple_GUI 'Disconnect Timepix': stop live diffraction, then close the
        detector (power off, close, finalize)."""
        if self.simulator_only:
            return "Simulator mode: the Timepix is simulated (nothing to disconnect)."
        driver = self._tpx_driver()
        if self.is_running:
            raise RuntimeError("Stop the scan first.")
        self.stop_live_diffraction()
        if self.diffraction_mode_active:
            # Diffraction mode needs the detector: leave it safely (beam blanked).
            try:
                set_fast_blanker(blanked=True)
            except Exception as e:
                self.report_error(f"Could not re-blank the beam: {e}")
            self.diffraction_beam_unblanked = False
            self._close_beam_positioner()
            self.release_raster(self._diffraction_owner)
        if driver.device is None:
            return "Timepix was not connected."
        driver.stop_acquisition()
        return "Timepix disconnected."

    def connection_status(self) -> dict:
        """What the Connections tab shows (no hardware access)."""
        sem = "connected" if getattr(self.sem_api, "api", None) else "disconnected"
        if sem == "connected" and getattr(self.sem_api, "is_simulated", False):
            sem = "connected (simulated)"
        driver = getattr(self.detector, "driver", None)
        if not isinstance(self.detector, TPX3Detector) or driver is None:
            tpx = "simulated detector"
        elif driver.device is None:
            tpx = "disconnected"
        else:
            tpx = f"connected ({driver.mode or 'stem'} mode)"
        return {"sem": sem, "timepix": tpx}

    def apply_detector_mask(self, enabled, radius=hardware_setup.DEFAULT_MASK_RADIUS,
                            center_y=None, center_x=None, invert=False, custom_mask=None):
        """Set the circular hardware pixel mask the Simple_GUI way: pushed right
        after config.load() through a full Timepix reconnect. If the Timepix is
        not connected yet, the settings are applied when it next connects.
        enabled=False restores the XML config's own mask. custom_mask: a drawn
        mask (2D, 1 = masked) pushed instead of the circle; without it the circle
        replaces any drawn mask."""
        if self.is_running:
            raise RuntimeError("Stop the live scan before changing the mask - changing it "
                               "mid-acquisition can corrupt the hit stream.")
        driver = self._tpx_driver()
        if custom_mask is not None:
            custom_mask = (np.asarray(custom_mask) > 0).astype(np.uint8)
            size = hardware_setup.DETECTOR_SIZE
            if custom_mask.shape != (size, size):
                raise ValueError(f"The drawn mask must be {size}x{size} px, got {custom_mask.shape}.")
        driver.mask_custom = custom_mask
        if driver.device is None or self.diffraction_mode_active:
            driver.mask_enabled = bool(enabled)
            driver.mask_radius = float(radius)
            driver.mask_center_y = center_y
            driver.mask_center_x = center_x
            driver.mask_invert = bool(invert)
            if self.diffraction_mode_active:
                return "stored (applied when the Timepix goes back to STEM mode)"
            return "stored (applied when the Timepix next connects)"
        driver.reinit_with_mask(enabled, radius, center_y, center_x, invert)
        return "detector reconnected with the mask applied" if enabled else \
            "detector reconnected with the original XML-config mask"

    @contextlib.contextmanager
    def _level_trigger(self, purpose):
        """Simple_GUI _fast4dstem_worker: 4D-STEM runs with the Timepix in the
        level trigger variant (STEM_LEVEL_TRIGGER_MODE, the NI trigger level
        opens and closes the shutter), entered before the mask is lifted and
        left (back to the duration variant) after it is restored. A no-op for a
        simulated Timepix."""
        driver = getattr(self.detector, "driver", None)
        if not isinstance(self.detector, TPX3Detector) or driver is None:
            yield
            return
        if self.is_running:
            raise RuntimeError(f"Stop BF Preview before {purpose} - the Timepix has to be reconnected "
                               "in the level trigger mode first.")
        entered_here = driver.stem_trigger_variant != "level"
        if entered_here:
            driver.set_stem_trigger_variant("level")
            logger.info("Timepix level trigger (%s) for %s.", hardware_setup.STEM_LEVEL_TRIGGER_MODE, purpose)
        try:
            yield
        finally:
            if entered_here:
                try:
                    driver.set_stem_trigger_variant("duration")
                    logger.info("Timepix back to the standard trigger (%s) after %s.",
                                hardware_setup.STEM_TRIGGER_MODE, purpose)
                except Exception as e:
                    self.report_error(f"Could not restore the standard Timepix trigger mode after {purpose}: {e}")

    def _tpx_level_trigger_active(self, detector):
        driver = getattr(detector, "driver", None)
        return isinstance(detector, TPX3Detector) and driver is not None and driver.stem_trigger_variant == "level"

    @contextlib.contextmanager
    def _mask_lifted(self, purpose):
        """Simple_GUI _fast4dstem_worker: 4D-STEM needs the full, unmasked
        detector, so the circular mask is removed (full reconnect) right before
        the scan and the user's mask is restored afterwards. A no-op when no
        mask is set or the Timepix is simulated."""
        driver = getattr(self.detector, "driver", None)
        if not isinstance(self.detector, TPX3Detector) or driver is None or not driver.mask_enabled:
            yield
            return
        if self.is_running:
            raise RuntimeError(f"Stop BF Preview before {purpose} - the detector mask has to be "
                               "removed first, which reconnects the Timepix.")
        settings = (driver.mask_radius, driver.mask_center_y, driver.mask_center_x, driver.mask_invert)
        if driver.device is not None:
            driver.reinit_with_mask(False, *settings)   # keeps the mask geometry for the restore
        else:
            driver.mask_enabled = False     # connects unmasked during the scan
        logger.info("Detector mask removed for %s.", purpose)
        try:
            yield
        finally:
            try:
                if driver.device is not None:
                    driver.reinit_with_mask(True, *settings)
                else:
                    # The scan closed the Timepix: re-applied when it next connects.
                    driver.mask_enabled = True
                    (driver.mask_radius, driver.mask_center_y, driver.mask_center_x,
                     driver.mask_invert) = settings
                logger.info("Detector mask restored after %s.", purpose)
            except Exception as e:
                self.report_error(f"Could not restore the detector mask after {purpose}: {e}")

    def detector_mask_preview(self):
        """(mask, source): read back from the device if connected, else built
        from the stored settings - as the GUI's 'Show Mask'. 1 = masked."""
        driver = self._tpx_driver()
        if driver.device is not None:
            return driver.get_mask(), "read back from the connected detector"
        size = hardware_setup.DETECTOR_SIZE
        if not driver.mask_enabled:
            return np.zeros((size, size), dtype=np.uint8), "no circular mask set (Timepix not connected)"
        if getattr(driver, "mask_custom", None) is not None:
            return np.asarray(driver.mask_custom, dtype=np.uint8), "drawn mask (Timepix not connected)"
        cy = size / 2 if driver.mask_center_y is None else driver.mask_center_y
        cx = size / 2 if driver.mask_center_x is None else driver.mask_center_x
        mask = hardware_setup.create_circular_mask(size, size, cy, cx, driver.mask_radius)
        if driver.mask_invert:
            mask = 1 - mask
        return mask, "local preview from the mask settings (Timepix not connected)"

    # --- SE images from the analog inputs read during each frame ---------------

    latest_se_images = {}       # {"inlens": 2D array, "se2": 2D array}
    se_frame_number = 0

    def _publish_se_images(self, ai_data, config):
        """Analog inputs -> SE images, as the GUI's source notebook does
        (Scan-generator_CO-AOV2_3_1.ipynb: AI_data[0] = InLens, AI_data[1] = SE2,
        reshaped to the scan incl. flyback). One sample per pixel-clock pulse, so
        each channel is (ny, flyback_nx + nx); the flyback columns are dropped."""
        if ai_data is None:
            return
        ny, nx, flyback_nx = int(config.ny), int(config.nx), int(config.flyback_nx)
        data = np.asarray(ai_data, dtype=np.float32)
        if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] != ny * (nx + flyback_nx):
            logger.warning("Analog input frame has shape %s, expected (2, %d); SE images not updated.",
                           data.shape, ny * (nx + flyback_nx))
            return
        frames = data[:2].reshape(2, ny, nx + flyback_nx)[:, :, flyback_nx:]
        self.latest_se_images = {"inlens": frames[0].copy(), "se2": frames[1].copy()}
        self.se_frame_number += 1

    # --- Diffraction pattern (live scan-summed, or parked beam) -----------------

    latest_diffraction = None
    latest_diffraction_source = ""

    def set_latest_diffraction(self, image, source):
        self.latest_diffraction = image
        self.latest_diffraction_source = source

    def acquire_parked_beam_diffraction(self, row, col, dwell_time, start_y, start_x, step_y, step_x):
        """ScanEngine.acquire_single_event_diffraction: park the beam at (row, col)
        of the scan image, unblank via the fast blanker, fire one Timepix shutter
        of ``dwell_time`` and bin the event addresses into a 256x256 pattern.
        Like the GUI's event-mode diffraction, the circular mask is lifted for the
        shot (full detector) and restored afterwards."""
        if self.is_running:
            raise RuntimeError("Stop the live scan first - parked-beam diffraction uses the same NI-DAQ hardware.")
        self.ensure_stem_mode("event-mode diffraction")
        self._require_raster_free("parked-beam diffraction")
        driver = self._tpx_driver()
        size = hardware_setup.DETECTOR_SIZE
        y_volt, x_volt = hardware_setup.scan_point_to_volts(row, col, start_y, start_x, step_y, step_x)

        if driver.device is None and not driver.initialize(threshold_val=driver.threshold_val or hardware_setup.DEFAULT_THRESHOLD):
            raise RuntimeError(f"Timepix could not be connected: {driver.last_error}")
        mask_settings = (driver.mask_radius, driver.mask_center_y, driver.mask_center_x, driver.mask_invert)
        lift_mask = driver.mask_enabled
        self.is_running = True
        chunks = []
        try:
            if lift_mask:
                driver.reinit_with_mask(False)
            positioner = getattr(self, "_beam_positioner", None) or BeamPositioner()
            self._beam_positioner = positioner
            positioner.set_position_volts(y_volt, x_volt)

            def collect(acq_data, metadata):
                if acq_data.size:
                    chunks.append(acq_data.copy())

            driver.device.acq.setDataCallback(driver.acq_ch, collect)
            driver.device.trigger.setShutterDuration(dwell_time)
            set_fast_blanker(blanked=False)
            try:
                fire_event_shot(dwell_time, lambda: driver.device.acq.begin(driver.acq_ch))
            finally:
                set_fast_blanker(blanked=True)
                try:
                    driver.device.acq.abort(driver.acq_ch)
                    driver.device.acq.end(driver.acq_ch)
                except Exception:
                    pass
        finally:
            try:
                if lift_mask:
                    driver.reinit_with_mask(True, *mask_settings)
            finally:
                self.is_running = False

        if chunks:
            address = np.concatenate(chunks)["address"].astype(np.int64)
            address = address[(address >= 0) & (address < size * size)]
            image = np.bincount(address, minlength=size * size).astype(np.uint32).reshape(size, size)
        else:
            image = np.zeros((size, size), dtype=np.uint32)  # no hits: empty pattern, not an error (GUI)
        self.set_latest_diffraction(
            image, f"parked beam at row {row}, col {col}, {dwell_time * 1e3:g} ms, {int(image.sum())} events")
        return image

    # --- Diffraction-pattern mode (Simple_GUI "Diffraction pattern" tab, frame-based) ---
    # Enter: Timepix reconnected in diffraction chip mode (frame readout, software
    # trigger, shutter = dwell, no mask). The beam sits at the park position via
    # the on-demand AO task; the user unblanks/blanks it (PFI14). Single pattern:
    # unblank for that shot only. Live: repeated patterns, blanking left to the
    # user's toggle. Exit: blank, back to STEM mode (mask/threshold restored).
    # While in diffraction mode every STEM scan is refused (raster claimed).

    _diffraction_owner = object()
    diffraction_beam_unblanked = False

    @property
    def diffraction_mode_active(self) -> bool:
        driver = getattr(self.detector, "driver", None)
        return isinstance(self.detector, TPX3Detector) and getattr(driver, "mode", None) == "diffraction"

    def _require_stem_mode(self, action: str) -> None:
        if self.diffraction_mode_active:
            raise RuntimeError(f"{action}: the Timepix is in diffraction mode - start BF Preview or the SEM "
                               "scan to switch back to STEM mode.")

    def _require_diffraction_mode(self) -> None:
        if not self.diffraction_mode_active:
            raise RuntimeError("Not in diffraction mode - start Live diffraction (it switches automatically).")

    def ensure_stem_mode(self, purpose: str) -> bool:
        """Leave diffraction mode automatically before a STEM scan (BF Preview,
        SEM scan, 4D-STEM, event-mode shot): live diffraction stops, the beam is
        blanked and the Timepix reconnects in STEM mode with the mask restored.
        True if it switched."""
        if not self.diffraction_mode_active:
            return False
        self.report_notice(f"Leaving diffraction mode for {purpose}: beam blanked, Timepix back in STEM mode.")
        self.exit_diffraction_mode()
        return True

    def ensure_diffraction_mode(self, dwell_time, threshold=hardware_setup.DEFAULT_DIFF_THRESHOLD) -> bool:
        """Enter diffraction mode automatically for live / single frame-based
        patterns. The live STEM image must be stopped first (same beam). True if
        it switched."""
        if self.diffraction_mode_active:
            return False
        self.enter_diffraction_mode(dwell_time, threshold)
        self.report_notice(f"Timepix switched to diffraction mode ({float(threshold):g} keV, "
                           f"{float(dwell_time) * 1e3:g} ms); beam blanked.")
        return True

    def enter_diffraction_mode(self, dwell_time, threshold=hardware_setup.DEFAULT_DIFF_THRESHOLD):
        if self.is_running:
            raise RuntimeError("Stop the live scan first.")
        if self.diffraction_mode_active:
            return
        driver = self._tpx_driver()
        self.claim_raster(self._diffraction_owner, "Diffraction mode")
        try:
            driver.reinit_mode("diffraction", shutter_duration=float(dwell_time), threshold_val=float(threshold))
        except Exception as e:
            self.release_raster(self._diffraction_owner)
            raise RuntimeError(f"Could not enter diffraction mode: {driver.last_error or e}") from e
        self.diffraction_beam_unblanked = False

    def exit_diffraction_mode(self):
        self.stop_live_diffraction()
        try:
            set_fast_blanker(blanked=True)
        except Exception as e:
            self.report_error(f"Could not re-blank the beam: {e}")
        self.diffraction_beam_unblanked = False
        self._close_beam_positioner()
        try:
            if self.diffraction_mode_active:
                self._tpx_driver().reinit_mode("stem")
        finally:
            self.release_raster(self._diffraction_owner)

    def move_beam(self, row, col, start_y, start_x, step_y, step_x):
        """Beam to (row, col) of a scan image with the on-demand AO task
        (GUI: clicking the scan image). Diffraction mode only - otherwise the
        position is just used by the next shot."""
        self._require_diffraction_mode()
        y_volt, x_volt = hardware_setup.scan_point_to_volts(row, col, start_y, start_x, step_y, step_x)
        positioner = getattr(self, "_beam_positioner", None) or BeamPositioner()
        self._beam_positioner = positioner
        positioner.set_position_volts(y_volt, x_volt)
        return y_volt, x_volt

    def set_diffraction_unblank(self, unblanked: bool) -> None:
        """The GUI's manual Unblank Beam / Blank Beam toggle (PFI14 only)."""
        self._require_diffraction_mode()
        set_fast_blanker(blanked=not unblanked)
        self.diffraction_beam_unblanked = bool(unblanked)

    def acquire_diffraction_pattern(self, dwell_time, *, unblank_for_shot=True):
        """One frame-based pattern. unblank_for_shot: the GUI's 'Acquire Single
        Pattern' (unblank for this shot only, always blanked afterwards); False
        for live frames, which leave blanking to the user's toggle."""
        self._require_diffraction_mode()
        driver = self._tpx_driver()
        did_unblank = False
        try:
            if unblank_for_shot:
                set_fast_blanker(blanked=False)
                did_unblank = True
            driver.device.trigger.setShutterDuration(float(dwell_time))
            image = driver.acquire_single_diffraction_frame(timeout=float(dwell_time) + 10.0)
        finally:
            if did_unblank:
                try:
                    set_fast_blanker(blanked=True)
                except Exception as e:
                    self.report_error(f"Could not re-blank the beam after the pattern: {e}")
                self.diffraction_beam_unblanked = False
        self.set_latest_diffraction(image, f"diffraction mode, {float(dwell_time) * 1e3:g} ms, {int(image.sum())} counts")
        return image

    _live_diffraction_thread = None
    _live_diffraction_stop = None

    def start_live_diffraction(self, dwell_getter):
        """GUI 'Start Live Diffraction': patterns until Stop; the beam is exposed
        only while the user has it unblanked."""
        self._require_diffraction_mode()
        if self._live_diffraction_thread is not None and self._live_diffraction_thread.is_alive():
            return
        stop = threading.Event()
        self._live_diffraction_stop = stop

        def loop():
            while not stop.is_set():
                try:
                    self.acquire_diffraction_pattern(float(dwell_getter()), unblank_for_shot=False)
                except Exception as e:
                    self.report_error(f"Diffraction acquisition error: {e}")
                    break

        self._live_diffraction_thread = threading.Thread(target=loop, name="live-diffraction", daemon=True)
        self._live_diffraction_thread.start()

    def stop_live_diffraction(self):
        if self._live_diffraction_stop is not None:
            self._live_diffraction_stop.set()
        thread = self._live_diffraction_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=15.0)
        self._live_diffraction_thread = None

    @property
    def live_diffraction_running(self) -> bool:
        thread = self._live_diffraction_thread
        return thread is not None and thread.is_alive()

    # --- Nion Swift instrument-controller stage hooks ---------------------------
    # Nion's camera panels call ``handle_shift_click`` on the instrument
    # controller when the user holds "S" and clicks a live camera image (here:
    # BF Preview); ``change_stage_position`` and the ``stage_position_m`` 2D
    # control follow the stem_controller conventions. The actual stage driver
    # lives in the UI layer, which attaches itself as ``stage_bridge``.

    stage_bridge = None
    # Registry.get_component("instrument_controller") picks the highest priority
    # (default 50); usim also registers one, so make cameras without an explicit
    # instrument id (BF Preview) resolve to this controller.
    priority = 60

    def TryGetVal(self, s: str):
        # Nion camera calibrators may query controls; this controller has none.
        return False, None

    def does_control_exist(self, control_name: str) -> bool:
        return False

    def handle_shift_click(self, *, mouse_position=None, data_shape=None, camera=None, logger=None, **kwargs) -> None:
        bridge = self.stage_bridge
        if bridge is None:
            if logger:
                logger.warning("No stage attached to the SEM controller; shift-click ignored.")
            return
        bridge.stage_shift_click(mouse_position, data_shape, logger)

    def change_stage_position(self, *, dy: Optional[float] = None, dx: Optional[float] = None) -> None:
        """Shift the stage so the feature at scan offset (dx, dy) meters moves to
        the center (Nion convention: stage moves opposite to the offset)."""
        bridge = self.stage_bridge
        if bridge is None:
            logger.warning("change_stage_position ignored: no stage attached to the SEM controller.")
            return
        bridge.stage_center_image_offset_m(dx or 0.0, dy or 0.0, source="change_stage_position")

    def GetVal2D(self, s: str, default_value=None, *, axis=None):
        from nion.utils import Geometry
        bridge = self.stage_bridge
        if s == "stage_position_m" and bridge is not None:
            position = bridge.stage_logical_position_m()
            if position is not None:
                return Geometry.FloatPoint(y=position[1], x=position[0])
        return default_value if default_value is not None else Geometry.FloatPoint()

    def SetVal2D(self, s: str, value, *, axis=None) -> bool:
        bridge = self.stage_bridge
        if s != "stage_position_m" or bridge is None:
            return False
        return bridge.stage_set_logical_position_m(value.x, value.y, source="stage_position_m")

    def SetVal2DAndConfirm(self, s: str, val, tolfactor: float, timeout_ms: int, *, axis=None) -> bool:
        if not self.SetVal2D(s, val, axis=axis):
            return False
        return self.stage_bridge.stage_wait_until_stopped(timeout_ms / 1000.0)
