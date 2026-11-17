import logging
import os
import threading
import time
from typing import Optional, Union
import numpy as np

from .scan import ScanConfig, ScanModel
from .detector import BaseDetector, AnalogDetector, TPX3Detector, SimulatedTPX3Detector, DetectorResult
from .fourd import acquire_4d_stem_from_detector, hits_to_4d, simulate_tpx3_hits
from .stream import BFPreviewStreamProcessor
from .simulator import SEMSimulator
from ..drivers.daq import DAQDriver
from ..drivers.zeiss import ZeissSEMAPI

logger = logging.getLogger(__name__)

class SEMController:
    """
    Unified controller for SEM imaging (Analog) and 4D-STEM (Digital).
    Orchestrates ScanGenerator and Detectors.
    """
    def __init__(self, daq_driver: DAQDriver = None, detector: BaseDetector = None):
        self.daq = daq_driver or DAQDriver("Dev2")
        self.is_simulator = detector is None
        self.simulator_pixel_size_m = 1e-9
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
        return {
            'ao_channels': "Dev2/ao0:1",
            'co_chan': "Dev2/ctr0",
            'co_term': "/Dev2/PFI12",
            'ref_clk_src': "/Dev2/PFI0",
            'ref_clk_rate': 20_000_000,
            'co_output_buf_size': 1_000_000,
            'ext_max_v_x': 10.0,
            'ext_max_v_y': 7.5,
            'def_pix_x': 1024,
            'def_pix_y': 768,
            'ext_vx_scale': 495.0 / 506.0,
            'ext_vy_scale': 166.0 / 172.0,
            'ext_vx_offset': 11.0,
            'ext_vy_offset': 12.0,
        }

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

    def _get_sem_param(self, name, default=None):
        if self.sem_api and hasattr(self.sem_api, "get"):
            return self.sem_api.get(name, default)
        if self.sem_api and getattr(self.sem_api, "api", None):
            try:
                ret = self.sem_api.api.Get(name)
                if ret[0] == 0:
                    return ret[1]
            except Exception:
                logger.debug("Direct SmartSEM Get failed for %s.", name, exc_info=True)
        return default

    def _set_sem_param(self, name, value):
        if self.sem_api and hasattr(self.sem_api, "set"):
            if name == "AP_WD":
                value = float(value) * 1000.0
            return self.sem_api.set(name, value)
        if self.sem_api and getattr(self.sem_api, "api", None):
            try:
                if name == "AP_WD":
                    value = str(float(value) * 1000.0)
                ret = self.sem_api.api.Set(name, str(value))
                if isinstance(ret, tuple):
                    return ret[0] == 0
                if isinstance(ret, int):
                    return ret == 0
                return bool(ret) if ret is not None else True
            except Exception:
                logger.debug("Direct SmartSEM Set failed for %s.", name, exc_info=True)
        return False

    def _apply_sem_defocus(self, defocus: float) -> float | None:
        """Apply a temporary defocus by shifting WD and return the original WD for later restore."""
        if not self.sem_api:
            logger.warning("SEM defocus was requested, but no live sem_api is attached to the controller.")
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
            ok = self._set_sem_param("AP_WD", original_wd)
            restored_wd = self._get_sem_param("AP_WD", original_wd)
            logger.info(
                "SEM WD restore request: target=%.6e m, readback=%.6e m, ok=%s",
                float(original_wd), float(restored_wd), ok,
            )
        except Exception:
            logger.exception("Failed to restore SEM working distance after acquisition.")

    def _execute_sem_command(self, command):
        if self.sem_api and hasattr(self.sem_api, "execute"):
            self.sem_api.execute(command)
            return
        if self.sem_api and getattr(self.sem_api, "api", None):
            try:
                self.sem_api.api.Execute(command)
                return
            except Exception:
                logger.debug("Direct SmartSEM Execute failed for %s.", command, exc_info=True)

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
            "probe_current": 60.0,
            "camera_threshold": 7.5,
            "convergence_angle": 10.0,
            "pixel_size_detector_mrad": 0.618812,
            "wd": 0.008,
            "defocus_A": None,
            "astigmatism_x": 0.0,
            "astigmatism_y":0.0
        }
        if not self.sem_api:
            return state

        state["pixel_size_detector_mrad"] = 0.618812

        try:
            ht = self.sem_api.get("AP_ACTUALKV", None)
            if ht is not None:
                ht = float(ht)
                ht_kev = ht / 1000.0 if abs(ht) > 1000.0 else ht
                if ht_kev > 0.0:
                    state["accelerate_voltage_kev"] = ht_kev
                    state["camera_threshold"] = ht_kev / 2.0
        except Exception:
            pass

        try:
            wd = self.sem_api.get("AP_WD", None)
            if wd is not None:
                state["wd"] = float(wd)
        except Exception:
            pass

        try:
            iprobe = self.sem_api.get("AP_IPROBE", None)
            if iprobe is not None:
                state["probe_current"] = float(iprobe) * 1e12
        except Exception:
            pass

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
        wd = self.get_sem_state().get("wd")

        if self.is_simulator:
            base_pixel_size = float(self.simulator_pixel_size_m)
            if not np.isfinite(base_pixel_size) or base_pixel_size <= 0:
                raise ValueError("Simulator pixel size must be finite and positive (meters).")
            source = "simulator"
        elif not self.sem_api:
            return None
        else:
            hw_px = self.sem_api.get("AP_PIXEL_SIZE", None)
            try:
                base_pixel_size = float(hw_px)
            except Exception:
                return None
            width = int(_as_float(self.sem_api.get("AP_WIDTH", width), width))
            height = int(_as_float(self.sem_api.get("AP_HEIGHT", height), height))
            mag_val = self.sem_api.get("AP_MAG", None)
            mag = _as_float(mag_val, mag_val) if mag_val is not None else None
            wd = _as_float(self.sem_api.get("AP_WD", wd), wd if wd is not None else 0.0)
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

    def connect_sem(self):
        """Connect to Zeiss SmartSEM API when available."""
        if self.sem_api and self.sem_api.api:
            return True
        sem = ZeissSEMAPI()
        if sem.connect():
            self.sem_api = sem
            logger.info("SEM Connected.")
            return True
        logger.warning("SEM connection unavailable; running without Zeiss remote control.")
        return False

    def disconnect_sem(self):
        """Disconnect SEM API handle for plugin compatibility."""
        if self.sem_api:
            self.sem_api.api = None
            self.sem_api = None
        logger.info("SEM Disconnected.")
        return True

    def _prepare_external_scan(self):
        """Match legacy Zeiss external-scan arming sequence when SEM API is available."""
        if not self.sem_api:
            return
        if self._external_scan_active:
            return
        self._set_sem_param("DP_BEAM_BLANKED", "Yes")
        self._set_sem_param("DP_EXT_SCAN_CONTROL", "On")
        self._set_sem_param("DP_EXT_SCAN_SELECT", "Ext 1")
        self._execute_sem_command("CMD_UNFREEZE_ALL")
        self._set_sem_param("DP_BEAM_BLANKED", "No")
        self._external_scan_active = True

    def _finish_external_scan(self, keep_alive: bool = False):
        """Match legacy Zeiss external-scan stop sequence when SEM API is available."""
        if not self.sem_api or keep_alive:
            return
        if not self._external_scan_active:
            return
        self._set_sem_param("DP_BEAM_BLANKED", "Yes")
        self._set_sem_param("DP_EXT_SCAN_CONTROL", "Off")
        self._execute_sem_command("CMD_FREEZE_ALL")
        self._external_scan_active = False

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
                'ai_channels': hw_params.get('ai_channels', "Dev2/ai0:1"),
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
                )
            return acquire_4d_stem_from_detector(
                self,
                config,
                ky=int(kwargs.get("detector_y", ky)),
                kx=int(kwargs.get("detector_x", kx)),
                threshold=kwargs.get("threshold", kwargs.get("ThresholdVal", kwargs.get("thresholdVal", 10))),
                defocus=float(defocus),
                xml_path=kwargs.get("xml_path"),
            )

        if not _ADVS_AVAILABLE:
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
            )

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
            return self.process_4dstem()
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
        if self.sem_api:
            self._set_sem_param("DP_BEAM_BLANKED", "Yes")
            self._set_sem_param("DP_EXT_SCAN_CONTROL", "Off")
            self._execute_sem_command("CMD_FREEZE_ALL")
            self._external_scan_active = False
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

        if self.sem_api:
            print(0)
            original_wd = self._apply_sem_defocus(float(defocus))
            print(1)
            print(defocus)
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
                    "Dev2/ctr0",
                    name_to_assign_to_channel="CO_Channel",
                    idle_state=Level.HIGH,
                    initial_delay=0.05,
                )
                co_task.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=len(co_time_data))
                co_task.timing.ref_clk_src = "/Dev2/PFI0"
                co_task.timing.ref_clk_rate = 20000000
                co_channel.co_pulse_term = "/Dev2/PFI12"
                co_task.out_stream.output_buf_size = kwargs.get('co_output_buf_size', 1000000)
                co_task.write(co_time_data)

                ao_task.ao_channels.add_ao_voltage_chan(
                    "Dev2/ao0:1",
                    name_to_assign_to_channel="AO_Channel",
                    min_val=-hp['SEM_ext_maxVolt_x'],
                    max_val=hp['SEM_ext_maxVolt_x'],
                )
                ao_task.timing.cfg_samp_clk_timing(
                    rate=1 / dwell_time,
                    source="/Dev2/PFI12",
                    active_edge=Edge.FALLING,
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=ss['total_n'],
                )
                ao_task.timing.ref_clk_src = "/Dev2/PFI0"
                ao_task.timing.ref_clk_rate = 20000000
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
                    self._set_sem_param("DP_BEAM_BLANKED", "Yes")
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

            config_path = xml_path or r"C:\Main\Software\Python\_Projects\2024_Timepix\E10-W0128.xml"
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
        pulses = model.generate_pulses()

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
            if isinstance(active_detector, TPX3Detector):
                logger.warning(
                    "TPX3 detector prepare failed; using SimulatedTPX3Detector for this streaming scan."
                )
                active_detector = self._fallback_stream_detector
                active_detector.prepare(det_config)
            else:
                raise RuntimeError("TPX3 detector prepare failed.")
        
        # 2. Prepare Scanner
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

        # 3. Fire!
        self.is_running = True
        # TPX3 needs a callback to feed the stream processor
        dur = config.ny * (config.dwell_time * config.nx + config.flyback_duration)
        completed = False
        try:
            if self.sem_api:
                original_wd = self._apply_sem_defocus(float(hw_params.get("defocus", 0)))
            self._prepare_external_scan()
            if not active_detector.start(dur, callback_func=stream_processor.add_chunk):
                raise RuntimeError("TPX3 detector start failed.")
            
            self.daq.start_all()
            self.daq.wait_until_done(timeout=dur + 5.0)
            completed = True
        finally:
            # 4. Finalize
            try:
                self.daq.stop_all()
                self.daq.close_all()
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
