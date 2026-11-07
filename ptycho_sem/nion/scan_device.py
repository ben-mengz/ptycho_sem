"""The SEM external scan as an official Nion Swift scan device.

Nion's Scan Control panel, Record, probe position, subscan, drift tracker and
Acquisition panel all work with a ``scan_base.ScanDevice`` registered through a
``scan_module`` component. This device drives the same hardware path as the BF
Preview camera (``SEMController.acquire_streaming``: Simple_GUI NI-DAQ task set,
Timepix hits binned by ``BFPreviewStreamProcessor``) and exposes three channels
of one raster:

    0  BF (Timepix)   Timepix hits per scan pixel (hardware chip mask applies)
    1  SE InLens      analog input ai0, read on the pixel clock
    2  SE2            analog input ai1

Geometry: Nion's ``fov_nm``/``center_nm``/subscan are physical; they are mapped to
external-scan SEM pixels with the Zeiss pixel size (field width / 1024) read at
the start of every frame. Scan rotation is not supported yet.

The probe position is only stored (no output) - nothing reaches the hardware
until a scan or a parked-beam shot is started by the user.
"""

from __future__ import annotations

import gettext
import logging
import math
import threading
import time
import typing

import numpy as np

from nion.instrumentation import scan_base
from nion.utils import Geometry

from .. import hardware_setup
from ..core.scan import ScanConfig
from ..core.stream import BFPreviewStreamProcessor

_ = gettext.gettext
logger = logging.getLogger(__name__)

SCAN_DEVICE_ID = "ptycho_sem_scan"
CHANNELS = (("bf", _("BF (Timepix)")), ("inlens", _("SE InLens")), ("se2", _("SE2")))
SIMULATOR_SEM_PIXEL_NM = 10.0       # only without a Zeiss pixel size in simulator mode


class ScanGeometry(typing.NamedTuple):
    """A frame in external-scan SEM pixels (what acquire_streaming takes)."""
    ny: int
    nx: int
    step_y: float
    step_x: float
    start_y: float
    start_x: float

    def point_sem_px(self, fy: float, fx: float) -> typing.Tuple[float, float]:
        """Fractional (y, x) inside this frame -> (row, col) in scan pixels."""
        return fy * self.ny, fx * self.nx


def frame_geometry(frame_parameters: scan_base.ScanFrameParameters, sem_pixel_nm: float) -> ScanGeometry:
    """Nion frame parameters (+ subscan) -> SEM-pixel scan geometry."""
    if abs(frame_parameters.rotation_rad) > 1e-9 or abs(frame_parameters.subscan_rotation or 0.0) > 1e-9:
        raise ValueError("Scan rotation is not supported by the SEM scan yet - set rotation to 0.")
    size = frame_parameters.scan_size
    fov = frame_parameters.fov_size_nm or Geometry.FloatSize(frame_parameters.fov_nm, frame_parameters.fov_nm)
    center = frame_parameters.center_nm
    if frame_parameters.subscan_pixel_size and frame_parameters.subscan_fractional_size:
        fraction = frame_parameters.subscan_fractional_size
        fc = frame_parameters.subscan_fractional_center or Geometry.FloatPoint(y=0.5, x=0.5)
        area_h, area_w = fraction.height * fov.height, fraction.width * fov.width
        center_y = center.y + (fc.y - 0.5) * fov.height
        center_x = center.x + (fc.x - 0.5) * fov.width
    else:
        area_h, area_w = fov.height, fov.width
        center_y, center_x = center.y, center.x
    ny, nx = int(size.height), int(size.width)
    if ny < 1 or nx < 1:
        raise ValueError(f"Invalid scan size {ny} x {nx}.")
    step_y = area_h / ny / sem_pixel_nm
    step_x = area_w / nx / sem_pixel_nm
    start_y, start_x = hardware_setup.centered_scan_start(
        ny, nx, step_y, step_x, center_y / sem_pixel_nm, center_x / sem_pixel_nm)
    return ScanGeometry(ny, nx, step_y, step_x, start_y, start_x)


class _Frame:
    def __init__(self, number: int, frame_parameters: scan_base.ScanFrameParameters,
                 channel_indexes: typing.Sequence[int], previous: typing.Mapping[int, np.ndarray]):
        self.number = number
        self.frame_parameters = frame_parameters
        self.channel_indexes = list(channel_indexes)
        size = frame_parameters.scan_size
        self.shape = (int(size.height), int(size.width))
        # Start from the previous frame (rolling display); valid rows say what is new.
        self.data = {}
        for index in self.channel_indexes:
            last = previous.get(index)
            self.data[index] = last.copy() if last is not None and last.shape == self.shape \
                else np.zeros(self.shape, np.float32)
        self.rows_done = 0
        self.done = False
        self.error: typing.Optional[BaseException] = None
        self.geometry: typing.Optional[ScanGeometry] = None


class SEMScanDevice(scan_base.ScanDevice):

    def __init__(self, controller: typing.Any) -> None:
        self.scan_device_id = SCAN_DEVICE_ID
        self.scan_device_name = _("SEM")     # Nion names the panel "SEM Scan Control"
        self.scan_device_is_secondary = False
        self.priority = 30          # above usim's scan (20)
        self.on_device_state_changed = None
        self.controller = controller
        self.__enabled = [True, True, True]
        self.__frame_parameters = scan_base.ScanFrameParameters()
        self.__lock = threading.RLock()
        self.__frames: typing.List[_Frame] = []     # not yet delivered through read_partial
        self.__frame_number = 0
        self.__thread: typing.Optional[threading.Thread] = None
        self.__scanning = False
        self.__continuous = False
        self.__stop = threading.Event()
        self.__cancel = threading.Event()
        self.__last_images: typing.Dict[int, np.ndarray] = {}
        self.__processor: typing.Optional[BFPreviewStreamProcessor] = None
        self.__processor_thread: typing.Optional[threading.Thread] = None
        self.__last_sem_pixel_nm: typing.Optional[float] = None
        # Probe position: fractional in the context scan (Nion), plus the context
        # frame's SEM-pixel geometry, so a parked-beam shot can go there.
        self.probe_position: typing.Optional[Geometry.FloatPoint] = None
        self.context_geometry: typing.Optional[ScanGeometry] = None
        # Set by the SEM panel: in diffraction mode the beam follows the probe.
        self.probe_moved_callback: typing.Optional[typing.Callable[[], None]] = None

    # --- channels / parameters ---------------------------------------------------

    def close(self) -> None:
        self.cancel()
        thread = self.__thread
        if thread is not None:
            thread.join(timeout=5.0)
        self.__stop_processor()

    @property
    def channel_count(self) -> int:
        return len(CHANNELS)

    @property
    def channels_enabled(self) -> typing.Tuple[bool, ...]:
        return tuple(self.__enabled)

    def get_channel_name(self, channel_index: int) -> str:
        return CHANNELS[channel_index][1]

    def set_channel_enabled(self, channel_index: int, enabled: bool) -> bool:
        self.__enabled[channel_index] = bool(enabled)
        if not any(self.__enabled):
            self.cancel()
        return True

    @property
    def current_frame_parameters(self) -> scan_base.ScanFrameParameters:
        return self.__frame_parameters

    def set_frame_parameters(self, frame_parameters: scan_base.ScanFrameParameters) -> None:
        # Takes effect from the next frame.
        self.__frame_parameters = scan_base.ScanFrameParameters(frame_parameters.as_dict())

    def save_frame_parameters(self) -> None:
        pass

    def calculate_flyback_pixels(self, frame_parameters: scan_base.ScanFrameParameters) -> int:
        return int(hardware_setup.DEFAULT_FLYBACK_NX)

    def calculate_max_field_of_view(self, frame_parameters: scan_base.ScanFrameParameters) -> float:
        """The SEM field width at the current magnification (Nion's FOV limit).
        Unknown (SEM not connected) -> no practical limit; every frame start
        still refuses a scan larger than the real field (check_scan_volts)."""
        sem_pixel_nm = self.__quiet_sem_pixel_nm() or self.__last_sem_pixel_nm
        if not sem_pixel_nm:
            return 1e7
        return hardware_setup.SEMParameters.default_num_pixel_x * sem_pixel_nm

    def __quiet_sem_pixel_nm(self) -> typing.Optional[float]:
        """Zeiss pixel size without error reports (a passive UI query)."""
        api = getattr(self.controller, "sem_api", None)
        if api is None or not hasattr(api, "get"):
            return None
        try:
            px = api.get("AP_PIXEL_SIZE", None)
            width = api.get("AP_WIDTH", hardware_setup.SEMParameters.default_num_pixel_x)
            value = float(px) * float(width) / hardware_setup.SEMParameters.default_num_pixel_x * 1e9
        except Exception:
            return None
        if value > 0:
            self.__last_sem_pixel_nm = value
            return value
        return None

    # --- probe position (stored only) ---------------------------------------------

    def set_scan_context_probe_position(self, scan_context: typing.Any, probe_position: typing.Optional[Geometry.FloatPoint]) -> None:
        self.probe_position = Geometry.FloatPoint.make(probe_position) if probe_position is not None else None
        callback = self.probe_moved_callback
        if callback is not None and self.probe_position is not None:
            try:
                callback()
            except Exception:
                logger.exception("probe_moved_callback failed.")

    def set_idle_position_by_percentage(self, x: float, y: float) -> None:
        if x < 0 or y < 0:
            self.probe_position = None
        else:
            self.probe_position = Geometry.FloatPoint(y=y, x=x)

    def probe_scan_point(self) -> typing.Optional[typing.Tuple[float, float, ScanGeometry]]:
        """(row, col, context geometry) of the Nion probe position, if both are known."""
        probe, geometry = self.probe_position, self.context_geometry
        if probe is None or geometry is None:
            return None
        row, col = geometry.point_sem_px(probe.y, probe.x)
        return row, col, geometry

    # --- scanning -----------------------------------------------------------------

    @property
    def is_scanning(self) -> bool:
        return self.__scanning

    def start_frame(self, is_continuous: bool) -> int:
        with self.__lock:
            if self.__scanning and not self.__cancel.is_set():
                self.__continuous = is_continuous
                return self.__frame_number
        # A cancelled scan may still be finishing its frame (NI tasks are finite).
        thread = self.__thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.__frame_seconds(self.__frame_parameters) + 5.0)
        # Diffraction mode ends by itself when the live STEM scan starts.
        try:
            self.controller.ensure_stem_mode("the SEM scan")
        except Exception as e:
            self.controller.report_error(f"SEM scan: could not switch back to STEM mode: {e}")
            raise
        with self.__lock:
            try:
                self.controller.claim_raster(self, "the SEM scan")
            except RuntimeError as e:
                self.controller.report_error(str(e))
                raise
            self.__stop.clear()
            self.__cancel.clear()
            self.__continuous = is_continuous
            self.__frames = []
            frame = self.__new_frame()
            self.__scanning = True
            self.__thread = threading.Thread(target=self.__run, args=(frame,), name="sem-scan", daemon=True)
            self.__thread.start()
            return frame.number

    def stop(self) -> None:
        """Finish the current frame, then stop."""
        self.__stop.set()

    def cancel(self) -> None:
        """Stop as soon as possible: the frame in progress (a finite NI task) still
        runs out, but nothing after it."""
        self.__cancel.set()
        self.__stop.set()

    def __new_frame(self) -> _Frame:
        self.__frame_number += 1
        indexes = [i for i, on in enumerate(self.__enabled) if on]
        frame = _Frame(self.__frame_number, scan_base.ScanFrameParameters(self.__frame_parameters.as_dict()),
                       indexes, self.__last_images)
        self.__frames.append(frame)
        # Live viewing: never keep more than one finished frame waiting.
        while len(self.__frames) > 2 and self.__frames[0].done:
            self.__frames.pop(0)
        return frame

    @staticmethod
    def __frame_seconds(frame_parameters: scan_base.ScanFrameParameters) -> float:
        size = frame_parameters.scan_size
        return size.height * (size.width * frame_parameters.pixel_time_us * 1e-6
                              + hardware_setup.DEFAULT_FLYBACK_DURATION)

    def __run(self, frame: _Frame) -> None:
        try:
            while True:
                self.__acquire(frame)
                if frame.error is not None or self.__stop.is_set() or not self.__continuous:
                    break
                with self.__lock:
                    frame = self.__new_frame()
        finally:
            with self.__lock:
                self.__scanning = False
            self.controller.release_raster(self)

    def __sem_pixel_nm(self) -> float:
        c = self.controller
        if getattr(c, "sem_api", None) is not None:
            px = c._get_sem_param("AP_PIXEL_SIZE", None)
            width = c._get_sem_param("AP_WIDTH", hardware_setup.SEMParameters.default_num_pixel_x)
            try:
                value = float(px) * float(width) / hardware_setup.SEMParameters.default_num_pixel_x * 1e9
            except (TypeError, ValueError):
                value = None
            if value and value > 0:
                self.__last_sem_pixel_nm = value
                return value
        if c._strict_sem():
            c._require_sem("SEM scan aborted before scanning")       # raises (reported)
            raise RuntimeError("Zeiss SEM returned no pixel size (AP_PIXEL_SIZE).")
        return self.__last_sem_pixel_nm or SIMULATOR_SEM_PIXEL_NM

    def __ensure_processor(self, ny: int, nx: int, dwell: float) -> BFPreviewStreamProcessor:
        p = self.__processor
        if (p is None or p.ny != ny or p.nx != nx or abs(float(p.dwell_time) - dwell) > 1e-15
                or self.__processor_thread is None or not self.__processor_thread.is_alive()):
            self.__stop_processor()
            p = BFPreviewStreamProcessor(
                ny, nx, flyback_nx=hardware_setup.DEFAULT_FLYBACK_NX, dwell_time=dwell,
                flyback_dur=hardware_setup.DEFAULT_FLYBACK_DURATION)
            self.__processor = p
            self.__processor_thread = threading.Thread(target=p.run_worker, name="sem-scan-hits", daemon=True)
            self.__processor_thread.start()
        return p

    def __stop_processor(self) -> None:
        if self.__processor is not None:
            self.__processor.stop()
        if self.__processor_thread is not None and self.__processor_thread.is_alive():
            self.__processor_thread.join(timeout=1.0)
        self.__processor = None
        self.__processor_thread = None

    def __acquire(self, frame: _Frame) -> None:
        c = self.controller
        try:
            fp = frame.frame_parameters
            geometry = frame_geometry(fp, self.__sem_pixel_nm())
            frame.geometry = geometry
            if not (fp.subscan_pixel_size and fp.subscan_fractional_size):
                self.context_geometry = geometry
            dwell = float(fp.pixel_time_us) * 1e-6
            processor = self.__ensure_processor(geometry.ny, geometry.nx, dwell)
            nxf = processor.scan_Nx_incl_flyb

            def on_partial(image: np.ndarray) -> None:
                if 0 in frame.data and image.shape == frame.shape:
                    frame.data[0][...] = image
                covered = processor.covered_flat
                rows = np.flatnonzero(covered[nxf - 1::nxf]) if covered.any() else ()
                frame.rows_done = max(frame.rows_done, int(rows[-1]) + 1 if len(rows) else 0)

            processor.frame_callback = on_partial
            state = getattr(c, "_bf_preview_shared_state", None) or {}
            hw_params = dict(hardware_setup.hw_params())
            hw_params.update({
                "threshold": float(state.get("threshold", hardware_setup.DEFAULT_THRESHOLD)),
                "detector_y": 256, "detector_x": 256,
                # simulated detector only
                "mean_hits_per_pattern": 40, "address_mode": "uniform", "max_hits": 20_000_000,
            })
            config = ScanConfig(
                ny=geometry.ny, nx=geometry.nx, step_y=geometry.step_y, step_x=geometry.step_x,
                start_y=geometry.start_y, start_x=geometry.start_x,
                flyback_nx=hardware_setup.DEFAULT_FLYBACK_NX,
                flyback_strength=hardware_setup.DEFAULT_FLYBACK_STRENGTH,
                flyback_duration=hardware_setup.DEFAULT_FLYBACK_DURATION,
                pulse_width=hardware_setup.DEFAULT_PULSE_WIDTH,
                dwell_time=dwell,
            )
            se_before = getattr(c, "se_frame_number", 0)
            processor.queue_frame_start(clear_image=False)
            c.acquire_streaming(config, hw_params, processor, keep_alive=True)
            processor.queue_frame_finish()
            processor.hit_queue.join()
            processor.frame_callback = None
            if 0 in frame.data:
                frame.data[0][...] = processor.get_preview()
            if getattr(c, "se_frame_number", 0) != se_before:
                for index, key in ((1, "inlens"), (2, "se2")):
                    image = c.latest_se_images.get(key)
                    if index in frame.data and image is not None and image.shape == frame.shape:
                        frame.data[index][...] = image
            if hasattr(c, "set_latest_diffraction"):
                c.set_latest_diffraction(processor.get_diffraction(), "live scan sum (SEM scan frame)")
            for index, data in frame.data.items():
                self.__last_images[index] = data
        except BaseException as e:
            frame.error = e
            if not getattr(e, "reported", False):
                c.report_error(f"SEM scan stopped: {e}")
            logger.exception("SEM scan frame failed.")
        finally:
            frame.rows_done = frame.shape[0]
            frame.done = True

    # --- reading ------------------------------------------------------------------

    def read_partial(self, frame_number: typing.Optional[int], pixels_to_skip: int) -> typing.Tuple[
            typing.Sequence[typing.Dict[str, typing.Any]], bool, bool,
            typing.Tuple[typing.Tuple[int, int], typing.Tuple[int, int]], typing.Optional[int], int]:
        start = time.perf_counter()
        frame = self.__pick(frame_number)
        # between two continuous frames the next one may not exist for a moment
        while frame is None and self.__scanning and time.perf_counter() - start < 1.0:
            time.sleep(0.005)
            frame = self.__pick(frame_number)
        deadline = time.perf_counter() + 0.05
        while frame is not None and not frame.done and time.perf_counter() < deadline:
            time.sleep(0.005)
            frame = self.__pick(frame_number)
        if frame is None:
            # Nothing running (cancelled before a frame began): report an empty, complete read.
            return [], True, False, ((0, 0), (0, 0)), frame_number, 0
        if frame.error is not None:
            with self.__lock:
                if frame in self.__frames:
                    self.__frames.remove(frame)
            error = RuntimeError(f"SEM scan failed: {frame.error}")
            setattr(error, "reported", True)
            raise error

        height, width = frame.shape
        data_elements = []
        for index in frame.channel_indexes:
            properties = frame.frame_parameters.as_dict()
            properties["center_x_nm"] = frame.frame_parameters.center_nm.x
            properties["center_y_nm"] = frame.frame_parameters.center_nm.y
            properties["rotation_deg"] = math.degrees(frame.frame_parameters.rotation_rad)
            properties["channel_id"] = index
            properties["flyback_pixels"] = int(hardware_setup.DEFAULT_FLYBACK_NX)
            if frame.geometry is not None:
                properties["sem_scan_geometry"] = frame.geometry._asdict()
            data_elements.append({"data": frame.data[index], "properties": properties})

        if frame.done:
            with self.__lock:
                if frame in self.__frames:
                    self.__frames.remove(frame)
            return data_elements, True, False, ((0, 0), (height, width)), frame.number, 0
        skip_rows = pixels_to_skip // width if width else 0
        rows = max(frame.rows_done, skip_rows)
        return (data_elements, False, False, ((skip_rows, 0), (rows - skip_rows, width)),
                frame.number, rows * width)

    def __pick(self, frame_number: typing.Optional[int]) -> typing.Optional[_Frame]:
        with self.__lock:
            if frame_number is not None:
                for frame in self.__frames:
                    if frame.number == frame_number:
                        return frame
            # a new read: the oldest frame not yet delivered
            return self.__frames[0] if self.__frames else None

    # --- synchronized acquisition / buffers (step 2: Timepix as synchronized camera) ---

    def prepare_synchronized_scan(self, scan_frame_parameters: scan_base.ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> None:
        raise NotImplementedError("Synchronized (camera) acquisition with the SEM scan is not available yet; "
                                  "use the 4D-STEM button in the SEM panel.")

    def calculate_synchronized_scan_partial_timeout(self, scan_frame_parameters: scan_base.ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> float:
        return 10.0

    def get_buffer_data(self, start: int, count: int) -> typing.List[typing.List[typing.Dict[str, typing.Any]]]:
        return []

    def set_sequence_buffer_size(self, buffer_size: int) -> None:
        return

    def get_sequence_buffer_count(self) -> int:
        return 0

    def pop_sequence_buffer_data(self) -> typing.List[typing.Dict[str, typing.Any]]:
        return []


class SEMScanModule:
    """The ``scan_module`` component Nion's scan_base turns into a hardware source."""

    def __init__(self, controller: typing.Any, stem_controller_id: str) -> None:
        self.stem_controller_id = stem_controller_id
        self.device = SEMScanDevice(controller)
        self.panel_type = None
        self.panel_delegate_type = None
        self.data_channel_delegate = None
        self.priority = 30
        fov_nm = 5000.0
        scan_modes = (
            scan_base.ScanSettingsMode(_("Fast"), "fast", scan_base.ScanFrameParameters(
                pixel_size=(256, 256), pixel_time_us=2.0, fov_nm=fov_nm)),
            scan_base.ScanSettingsMode(_("Slow"), "slow", scan_base.ScanFrameParameters(
                pixel_size=(512, 512), pixel_time_us=10.0, fov_nm=fov_nm)),
            scan_base.ScanSettingsMode(_("Record"), "record", scan_base.ScanFrameParameters(
                pixel_size=(1024, 1024), pixel_time_us=10.0, fov_nm=fov_nm)),
        )
        self.settings = scan_base.ScanSettings(SCAN_DEVICE_ID, scan_modes,
                                               lambda d: scan_base.ScanFrameParameters(d), 0, 2)
