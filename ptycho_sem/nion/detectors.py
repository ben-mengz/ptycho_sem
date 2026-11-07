import logging
import numpy as np
import typing
import threading
import copy
import time

from nion.instrumentation import camera_base
from nion.data import DataAndMetadata
from nion.data.Calibration import Calibration
from nion.utils import Geometry

from .. import hardware_setup
from ..core.controller import SEMController
from ..core.scan import ScanConfig
from ..core.stream import BFPreviewStreamProcessor

logger = logging.getLogger(__name__)

class SEMDetectorDevice(camera_base.CameraDevice3):
    """
    NionSwift adapter for Analog SEM detectors (InLens/SE2).
    Implements CameraDevice3 protocol for Live/Snap/Record.
    """
    def __init__(self, camera_id: str, name: str, controller: SEMController):
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram"
        self.controller = controller
        
        # Internal State
        self.__sensor_dimensions = Geometry.IntSize(height=768, width=1024)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, 768, 1024)
        self.__binning = 1
        self.__exposure_ms = 100.0
        self.__dwell_time: typing.Optional[float] = None
        self.__frame_number = 0
        self.__is_playing = False
        
        # Frame Buffer
        self._latest_frame: typing.Optional[np.ndarray] = None
        self.__frame_lock = threading.Lock()

    @property
    def configuration_properties(self) -> typing.Mapping[str, typing.Any]:
        return {}

    @property
    def calibration_controls(self) -> typing.Mapping[str, typing.Union[str, int, float]]:
        return {}

    @property
    def exposure_precision(self) -> int:
        return -6

    def get_camera_calibrator(self, instrument_controller: typing.Any) -> camera_base.CameraCalibrator:
        return camera_base.CalibrationControlsCalibrator(instrument_controller, self)

    def close(self) -> None:
        if self.__is_playing:
            self.stop_live()

    @property
    def sensor_dimensions(self) -> Geometry.IntSize: return self.__sensor_dimensions
    @property
    def readout_area(self) -> Geometry.IntRect: return self.__readout_area
    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect) -> None: self.__readout_area = value

    @property
    def binning_values(self) -> typing.List[int]: return [1, 2, 4, 8]

    def get_expected_dimensions(self, binning: int) -> typing.Tuple[int, int]:
        return (self.__readout_area.height // binning, self.__readout_area.width // binning)

    def get_expected_dimensions_for_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.Tuple[int, int]:
        return self.get_expected_dimensions(frame_parameters.binning)

    def get_expected_calibration(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.List[Calibration]:
        return [Calibration(), Calibration()]

    def set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__exposure_ms = frame_parameters.exposure_ms
        self.__binning = frame_parameters.binning
        frame_dict = frame_parameters.as_dict()
        dwell_time = frame_dict.get("dwell_time")
        self.__dwell_time = float(dwell_time) if dwell_time is not None else None

    def get_current_dwell_time(self) -> float:
        if self.__dwell_time is not None:
            return self.__dwell_time
        dims = self.get_expected_dimensions(self.__binning)
        return (self.__exposure_ms / 1000.0) / max(dims[0] * dims[1], 1)

    # --- Live Preview ---
    def start_live(self) -> None:
        if not self.__is_playing:
            dims = self.get_expected_dimensions(self.__binning)
            dwell = self.get_current_dwell_time()
            config = ScanConfig(ny=dims[0], nx=dims[1], dwell_time=dwell)
            
            def frame_callback(data_map):
                with self.__frame_lock:
                    # Select channel based on ID
                    self._latest_frame = data_map.get("inlens") if "inlens" in self.camera_id else data_map.get("se2")
            
            if hasattr(self.controller, "start_preview"):
                self.controller.start_preview(config, frame_callback)
                self.__is_playing = True

    def stop_live(self) -> None:
        if self.__is_playing:
            if hasattr(self.controller, "stop_preview"):
                self.controller.stop_preview()
            self.__is_playing = False

    def acquire_image(self) -> typing.Dict[str, typing.Any]:
        """Polled by NionSwift during live mode."""
        with self.__frame_lock:
            if self._latest_frame is not None:
                data = copy.deepcopy(self._latest_frame)
            else:
                dims = self.get_expected_dimensions(self.__binning)
                data = np.zeros(dims, dtype=np.float32)
        self.__frame_number += 1
        return {"data": data, "properties": {"frame_number": self.__frame_number, "exposure_ms": self.__exposure_ms}}

    # --- High Quality Acquisition (Snap/Record) ---
    def acquire_single_begin(self, frame_parameters: camera_base.CameraFrameParameters, **kwargs: typing.Any) -> camera_base.PartialData:
        was_playing = self.__is_playing
        if was_playing: self.stop_live()

        try:
            dims = self.get_expected_dimensions(frame_parameters.binning)
            frame_dict = frame_parameters.as_dict()
            dwell_time = frame_dict.get("dwell_time")
            if dwell_time is not None:
                dwell = float(dwell_time)
            else:
                dwell = (frame_parameters.exposure_ms / 1000.0) / max(dims[0] * dims[1], 1)
            config = ScanConfig(ny=dims[0], nx=dims[1], dwell_time=dwell)
            
            # Using compatibility alias or direct call
            if hasattr(self.controller, "open_scan"):
                data = self.controller.open_scan(config)
                xdata = DataAndMetadata.DataAndMetadata(data.astype(np.float32))
                return camera_base.PartialData(xdata, is_complete=True, is_canceled=False)
            else:
                return camera_base.PartialData(DataAndMetadata.DataAndMetadata(np.zeros(dims, dtype=np.float32)), is_complete=True)
        finally:
            if was_playing: self.start_live()

    def acquire_sequence_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> camera_base.PartialData:
        return self.acquire_single_begin(camera_frame_parameters)

class BFPreviewDetectorDevice(camera_base.CameraDevice3):
    """
    NionSwift adapter for BF/Masked preview via TPX3 digital streaming.
    Similar to SEMDetectorDevice but uses acquire_streaming.
    """
    _MAX_UNPROCESSED_HITS = 6_400_000

    # (Implementation details for streaming follow similar pattern)
    def __init__(self, camera_id: str, name: str, controller: SEMController):
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram"
        self.controller = controller
        self.__sensor_dimensions = Geometry.IntSize(height=500, width=500)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, 500, 500)
        self.__binning = 1
        self.__exposure_ms = 100.0
        self.__dwell_time: typing.Optional[float] = None
        self.__frame_number = 0
        self.stream_processor = None
        self._latest_frame: typing.Optional[np.ndarray] = None
        self.__frame_lock = threading.Lock()
        self.__is_playing = False
        self.__live_stop = threading.Event()
        self.__acq_thread: typing.Optional[threading.Thread] = None
        self.__worker_thread: typing.Optional[threading.Thread] = None
        shared_state = self._shared_preview_state
        self._refresh_geometry_from_state()
        self.step_x = shared_state["step_x"]
        self.step_y = shared_state["step_y"]
        self.dwell_time = shared_state["dwell_time"]
        self.threshold = shared_state["threshold"]
        self.mask_center = shared_state["mask_center"]
        self.mask_type = shared_state["mask_type"]
        self.mask_radius = shared_state["mask_radius"]
        self._mask_array = np.ones((256, 256), dtype=np.bool_)
        self._update_mask_array()

    @property
    def _shared_preview_state(self) -> typing.Dict[str, typing.Any]:
        state = getattr(self.controller, "_bf_preview_shared_state", None)
        if state is None:
            state = {
                "nx": 250,
                "ny": 175,
                "step_x": 4.0,
                "step_y": 4.0,
                "dwell_time": 1e-6,
                "threshold": 15.0,
                "mask_center": (128, 128),
                "mask_type": "Annular",
                "mask_radius": 128,
            }
            setattr(self.controller, "_bf_preview_shared_state", state)
        return state

    def _refresh_geometry_from_state(self) -> None:
        state = self._shared_preview_state
        nx = int(state["nx"])
        ny = int(state["ny"])
        self.__sensor_dimensions = Geometry.IntSize(height=ny, width=nx)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, ny, nx)

    @property
    def configuration_properties(self) -> typing.Mapping[str, typing.Any]:
        return {}

    @property
    def calibration_controls(self) -> typing.Mapping[str, typing.Union[str, int, float]]:
        return {}

    @property
    def exposure_precision(self) -> int:
        return -6

    @property
    def binning_values(self) -> typing.List[int]:
        return [1, 2, 4, 8]

    def get_camera_calibrator(self, instrument_controller: typing.Any) -> camera_base.CameraCalibrator:
        return camera_base.CalibrationControlsCalibrator(instrument_controller, self)

    @property
    def sensor_dimensions(self) -> Geometry.IntSize: return self.__sensor_dimensions
    @property
    def readout_area(self) -> Geometry.IntRect: return self.__readout_area
    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect) -> None: self.__readout_area = value

    def _update_mask_array(self) -> None:
        # Masking is done in hardware on the Timepix chip (Simple_GUI way, see
        # SEMController.apply_detector_mask); every event that arrives counts.
        self._mask_array = np.ones((256, 256), dtype=np.bool_)
        if self.stream_processor:
            self.stream_processor.set_mask(self._mask_array)

    @property
    def mask_radius(self) -> int:
        return int(self._shared_preview_state["mask_radius"])

    @mask_radius.setter
    def mask_radius(self, value: int) -> None:
        self._shared_preview_state["mask_radius"] = int(value)
        self._update_mask_array()

    @property
    def mask_type(self) -> str:
        return str(self._shared_preview_state["mask_type"])

    @mask_type.setter
    def mask_type(self, value: str) -> None:
        self._shared_preview_state["mask_type"] = str(value)
        self._update_mask_array()

    @property
    def mask_center(self) -> typing.Tuple[int, int]:
        center = self._shared_preview_state["mask_center"]
        return int(center[0]), int(center[1])

    @mask_center.setter
    def mask_center(self, value: typing.Tuple[int, int]) -> None:
        self._shared_preview_state["mask_center"] = (int(value[0]), int(value[1]))
        self._update_mask_array()

    @property
    def nx(self) -> int:
        self._refresh_geometry_from_state()
        return int(self._shared_preview_state["nx"])

    @nx.setter
    def nx(self, value: int) -> None:
        self._shared_preview_state["nx"] = int(value)
        self._refresh_geometry_from_state()

    @property
    def ny(self) -> int:
        self._refresh_geometry_from_state()
        return int(self._shared_preview_state["ny"])

    @ny.setter
    def ny(self, value: int) -> None:
        self._shared_preview_state["ny"] = int(value)
        self._refresh_geometry_from_state()

    @property
    def step_x(self) -> float:
        return float(self._shared_preview_state["step_x"])

    @step_x.setter
    def step_x(self, value: float) -> None:
        self._shared_preview_state["step_x"] = float(value)

    @property
    def step_y(self) -> float:
        return float(self._shared_preview_state["step_y"])

    @step_y.setter
    def step_y(self, value: float) -> None:
        self._shared_preview_state["step_y"] = float(value)

    @property
    def dwell_time(self) -> float:
        return float(self._shared_preview_state["dwell_time"])

    @dwell_time.setter
    def dwell_time(self, value: float) -> None:
        self._shared_preview_state["dwell_time"] = float(value)

    @property
    def threshold(self) -> float:
        return float(self._shared_preview_state["threshold"])

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._shared_preview_state["threshold"] = float(value)

    def get_expected_dimensions(self, binning: int) -> typing.Tuple[int, int]:
        return (self.__readout_area.height // binning, self.__readout_area.width // binning)

    def get_expected_dimensions_for_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.Tuple[int, int]:
        return self.get_expected_dimensions(frame_parameters.binning)

    def get_expected_calibration(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.List[Calibration]:
        scan_params = None
        if hasattr(self.controller, "get_scanning_params"):
            try:
                scan_params = self.controller.get_scanning_params(step_x=self.step_x, step_y=self.step_y)
            except Exception:
                scan_params = None

        if scan_params is not None:
            pixel_size_y_m = float(scan_params["pixel_size_y"])
            pixel_size_x_m = float(scan_params["pixel_size_x"])
        else:
            pixel_size_y_m = float(self.controller.scan_state.get("scan_sem_pixel_size_y", 1e-9)) * float(self.step_y)
            pixel_size_x_m = float(self.controller.scan_state.get("scan_sem_pixel_size_x", 1e-9)) * float(self.step_x)

        return [
            Calibration(scale=pixel_size_y_m * 1e10, units="A"),
            Calibration(scale=pixel_size_x_m * 1e10, units="A"),
        ]

    def set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__exposure_ms = frame_parameters.exposure_ms
        self.__binning = frame_parameters.binning
        frame_dict = frame_parameters.as_dict()
        dwell_time = frame_dict.get("dwell_time")
        self.__dwell_time = float(dwell_time) if dwell_time is not None else None

    def get_current_dwell_time(self) -> float:
        if getattr(self, "dwell_time", None) is not None:
            return float(self.dwell_time)
        if self.__dwell_time is not None:
            return self.__dwell_time
        dims = self.get_expected_dimensions(self.__binning)
        return (self.__exposure_ms / 1000.0) / max(dims[0] * dims[1], 1)

    def _ensure_stream_processor(self, ny: int, nx: int, dwell: float) -> None:
        needs_new = (
            self.stream_processor is None
            or self.stream_processor.ny != int(ny)
            or self.stream_processor.nx != int(nx)
            or abs(float(self.stream_processor.dwell_time) - float(dwell)) > 1e-15
            or self.__worker_thread is None
            or not self.__worker_thread.is_alive()
        )
        if not needs_new:
            self.stream_processor.shutter_sync_callback = self._sync_controller_shutter_start
            self.stream_processor.frame_callback = self._cache_latest_frame
            self.stream_processor.set_mask(self._mask_array)
            return

        if self.stream_processor:
            self.stream_processor.stop()
        if self.__worker_thread and self.__worker_thread.is_alive():
            self.__worker_thread.join(timeout=1.0)

        self.stream_processor = BFPreviewStreamProcessor(
            int(ny),
            int(nx),
            flyback_nx=hardware_setup.DEFAULT_FLYBACK_NX,
            dwell_time=float(dwell),
            flyback_dur=hardware_setup.DEFAULT_FLYBACK_DURATION,
            mask=self._mask_array,
            shutter_sync_callback=self._sync_controller_shutter_start,
            frame_callback=self._cache_latest_frame,
        )
        self.__worker_thread = threading.Thread(target=self.stream_processor.run_worker, daemon=True)
        self.__worker_thread.start()

    def _sync_controller_shutter_start(self, shutter_start: float) -> None:
        if hasattr(self.controller, "scan_state"):
            self.controller.scan_state["shutterStart"] = float(shutter_start)

    def _cache_latest_frame(self, frame: np.ndarray) -> None:
        with self.__frame_lock:
            self._latest_frame = np.array(frame, copy=True)
        processor = self.stream_processor
        if processor is not None and hasattr(self.controller, "set_latest_diffraction"):
            self.controller.set_latest_diffraction(processor.get_diffraction(), "live scan sum (BF Preview frame)")

    def _quiesce_preview_processor(self) -> None:
        if self.stream_processor:
            try:
                self.stream_processor.quiesce()
            except Exception:
                logger.exception("Failed to quiesce BF preview stream processor cleanly.")

    def start_live(self) -> None:
        if not self.__is_playing:
            # Diffraction mode (Timepix frame readout, parked beam) ends by itself
            # when the live STEM image starts.
            ensure_stem = getattr(self.controller, "ensure_stem_mode", None)
            if callable(ensure_stem):
                try:
                    ensure_stem("BF Preview")
                except Exception as e:
                    report_error = getattr(self.controller, "report_error", None)
                    if callable(report_error):
                        report_error(f"BF Preview: could not switch back to STEM mode: {e}")
                    raise
            # One owner of the beam raster: refuse while the official SEM scan runs.
            claim = getattr(self.controller, "claim_raster", None)
            if callable(claim):
                try:
                    claim(self, "BF Preview")
                except RuntimeError as e:
                    report_error = getattr(self.controller, "report_error", None)
                    if callable(report_error):
                        report_error(str(e))
                    raise
            self.__live_stop.clear()
            self._live_error = None

            def scan_loop() -> None:
                while not self.__live_stop.is_set():
                    try:
                        dims = (
                            int(getattr(self, "ny", self.get_expected_dimensions(self.__binning)[0])),
                            int(getattr(self, "nx", self.get_expected_dimensions(self.__binning)[1])),
                        )
                        print(
                            "BFPreviewDetectorDevice.start_live: "
                            f"device_id={id(self)}, nx={self.nx}, ny={self.ny}, "
                            f"step_x={self.step_x}, step_y={self.step_y}, "
                            f"dwell_us={self.get_current_dwell_time() * 1e6:.3f}, threshold={self.threshold}"
                        )
                        dwell = self.get_current_dwell_time()
                        self._ensure_stream_processor(int(dims[0]), int(dims[1]), float(dwell))
                        step_y = float(getattr(self, "step_y", 1))
                        step_x = float(getattr(self, "step_x", 1))
                        # Centred in the SEM field of view, as ScanEngine.prepare does.
                        start_y, start_x = hardware_setup.centered_scan_start(int(dims[0]), int(dims[1]), step_y, step_x)
                        self.scan_geometry = (start_y, start_x, step_y, step_x)
                        cfg = ScanConfig(
                            ny=int(dims[0]),
                            nx=int(dims[1]),
                            step_y=step_y,
                            step_x=step_x,
                            start_y=start_y,
                            start_x=start_x,
                            flyback_nx=hardware_setup.DEFAULT_FLYBACK_NX,
                            flyback_strength=hardware_setup.DEFAULT_FLYBACK_STRENGTH,
                            flyback_duration=hardware_setup.DEFAULT_FLYBACK_DURATION,
                            pulse_width=hardware_setup.DEFAULT_PULSE_WIDTH,
                            dwell_time=float(dwell),
                        )
                        hw_params = dict(hardware_setup.hw_params())
                        hw_params.update({
                            'threshold': float(getattr(self, "threshold", hardware_setup.DEFAULT_THRESHOLD)),
                            'detector_y': 256,
                            'detector_x': 256,
                            'mean_hits_per_pattern': 40,
                            'address_mode': "uniform",
                            'max_hits': 20_000_000,
                        })
                        if self.stream_processor:
                            self.stream_processor.queue_frame_start(clear_image=False)
                        self.controller.acquire_streaming(cfg, hw_params, self.stream_processor, keep_alive=True)
                        if self.stream_processor:
                            self.stream_processor.queue_frame_finish()
                            if self.stream_processor.get_pending_hits() > self._MAX_UNPROCESSED_HITS:
                                self.stream_processor.hit_queue.join()
                    except Exception as exc:
                        logger.exception("BF preview streaming scan failed.")
                        if not getattr(self.controller, "allow_simulator_fallback", True):
                            # Real-hardware mode: stop retrying and surface the error
                            # through acquire_image so Nion marks the camera as failed.
                            self._live_error = exc
                            report_error = getattr(self.controller, "report_error", None)
                            if callable(report_error) and not getattr(exc, "reported", False):
                                report_error(f"BF preview stopped: {exc}")
                            break
                        self.__live_stop.wait(0.5)
                        continue
                    self.__live_stop.wait(max(self.__exposure_ms / 1000.0, 0.01))

            self.__acq_thread = threading.Thread(target=scan_loop, daemon=True)
            self.__acq_thread.start()
            self.__is_playing = True

    def stop_live(self) -> None:
        if self.__is_playing:
            self.__live_stop.set()
            self._quiesce_preview_processor()
            with self.__frame_lock:
                self._latest_frame = None

            if hasattr(self.controller, "request_stop_epix_streaming"):
                self.controller.request_stop_epix_streaming()
            elif hasattr(self.controller, "stop_epix_streaming"):
                self.controller.stop_epix_streaming()
            else:
                if hasattr(self.controller, "detector"):
                    self.controller.detector.stop()
                if hasattr(self.controller, "daq"):
                    self.controller.daq.stop_all()
                    self.controller.daq.close_all()

            expected_scan_time = max(
                float(getattr(self, "_BFPreviewDetectorDevice__exposure_ms", 100.0)) / 1000.0,
                self.get_current_dwell_time() * float(getattr(self, "ny", 1)) * float(getattr(self, "nx", 1)) + 1.0,
            )
            deadline = time.time() + expected_scan_time + 5.0
            while self.__acq_thread and self.__acq_thread.is_alive() and time.time() < deadline:
                self.__acq_thread.join(timeout=0.2)

            if self.__acq_thread and self.__acq_thread.is_alive():
                self.__acq_thread.join(timeout=1.0)
            if hasattr(self.controller, "stop_epix_streaming"):
                self.controller.stop_epix_streaming()
            if self.stream_processor:
                self.stream_processor.stop()
            if self.__worker_thread and self.__worker_thread.is_alive():
                self.__worker_thread.join(timeout=1.0)
            self.stream_processor = None
            self.__worker_thread = None
            self.__is_playing = False
            release = getattr(self.controller, "release_raster", None)
            if callable(release):
                release(self)

    def acquire_image(self) -> typing.Dict[str, typing.Any]:
        live_error = getattr(self, "_live_error", None)
        if live_error is not None:
            raise RuntimeError(f"BF preview failed: {live_error}") from live_error
        with self.__frame_lock:
            img = np.array(self._latest_frame, copy=True) if self._latest_frame is not None else None
        if img is None:
            img = self.stream_processor.get_preview() if self.stream_processor else np.zeros(self.get_expected_dimensions(self.__binning), dtype=np.float32)
        self.__frame_number += 1
        return {"data": img, "properties": {"frame_number": self.__frame_number, "exposure_ms": self.__exposure_ms}}


class DiffractionPatternDetectorDevice(camera_base.CameraDevice3):
    """Timepix3 diffraction pattern (256 x 256 detector pixels).

    Shows the newest pattern the controller holds: the live scan-summed pattern
    while BF Preview runs, or the last parked-beam shot (SEM_Control -> Park
    Beam). It never drives hardware itself, so it can play alongside BF Preview.
    """

    def __init__(self, camera_id: str, name: str, controller: SEMController):
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram"
        self.controller = controller
        size = hardware_setup.DETECTOR_SIZE
        self.__sensor_dimensions = Geometry.IntSize(height=size, width=size)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, size, size)
        self.__exposure_ms = 100.0
        self.__frame_number = 0
        self.__is_playing = False

    @property
    def configuration_properties(self) -> typing.Mapping[str, typing.Any]:
        return {}

    @property
    def calibration_controls(self) -> typing.Mapping[str, typing.Union[str, int, float]]:
        return {}

    @property
    def exposure_precision(self) -> int:
        return -3

    @property
    def binning_values(self) -> typing.List[int]:
        return [1]

    def get_camera_calibrator(self, instrument_controller: typing.Any) -> camera_base.CameraCalibrator:
        return camera_base.CalibrationControlsCalibrator(instrument_controller, self)

    def close(self) -> None:
        self.__is_playing = False

    @property
    def sensor_dimensions(self) -> Geometry.IntSize: return self.__sensor_dimensions
    @property
    def readout_area(self) -> Geometry.IntRect: return self.__readout_area
    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect) -> None: self.__readout_area = value

    def get_expected_dimensions(self, binning: int) -> typing.Tuple[int, int]:
        return (self.__sensor_dimensions.height, self.__sensor_dimensions.width)

    def get_expected_dimensions_for_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.Tuple[int, int]:
        return self.get_expected_dimensions(1)

    def get_expected_calibration(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.List[Calibration]:
        return [Calibration(units="px"), Calibration(units="px")]

    def set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__exposure_ms = frame_parameters.exposure_ms

    def start_live(self) -> None:
        self.__is_playing = True

    def stop_live(self) -> None:
        self.__is_playing = False

    def acquire_image(self) -> typing.Dict[str, typing.Any]:
        # Passive view: pace polling by the exposure instead of spinning.
        time.sleep(max(self.__exposure_ms / 1000.0, 0.05))
        pattern = getattr(self.controller, "latest_diffraction", None)
        if pattern is None:
            data = np.zeros(self.get_expected_dimensions(1), dtype=np.float32)
        else:
            data = np.asarray(pattern, dtype=np.float32)
        self.__frame_number += 1
        return {"data": data, "properties": {
            "frame_number": self.__frame_number,
            "exposure_ms": self.__exposure_ms,
            "diffraction_source": getattr(self.controller, "latest_diffraction_source", ""),
        }}


class SEImageDetectorDevice(camera_base.CameraDevice3):
    """SE image (InLens or SE2) from the analog inputs read during each BF
    Preview frame (ai0 = InLens, ai1 = SE2). Passive like Diffraction Pattern:
    BF Preview drives the scan; this shows the newest completed frame."""

    def __init__(self, camera_id: str, name: str, controller: SEMController, channel_key: str = "inlens"):
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram"
        self.controller = controller
        self.channel_key = channel_key
        self.__exposure_ms = 100.0
        self.__frame_number = 0
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, *self._grid_shape())

    def _grid_shape(self) -> typing.Tuple[int, int]:
        image = getattr(self.controller, "latest_se_images", {}).get(self.channel_key)
        if image is not None:
            return int(image.shape[0]), int(image.shape[1])
        state = getattr(self.controller, "_bf_preview_shared_state", None) or {}
        return int(state.get("ny", 175)), int(state.get("nx", 250))

    @property
    def configuration_properties(self) -> typing.Mapping[str, typing.Any]:
        return {}

    @property
    def calibration_controls(self) -> typing.Mapping[str, typing.Union[str, int, float]]:
        return {}

    @property
    def exposure_precision(self) -> int:
        return -3

    @property
    def binning_values(self) -> typing.List[int]:
        return [1]

    def get_camera_calibrator(self, instrument_controller: typing.Any) -> camera_base.CameraCalibrator:
        return camera_base.CalibrationControlsCalibrator(instrument_controller, self)

    def close(self) -> None:
        pass

    @property
    def sensor_dimensions(self) -> Geometry.IntSize:
        ny, nx = self._grid_shape()
        return Geometry.IntSize(height=ny, width=nx)

    @property
    def readout_area(self) -> Geometry.IntRect: return self.__readout_area
    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect) -> None: self.__readout_area = value

    def get_expected_dimensions(self, binning: int) -> typing.Tuple[int, int]:
        return self._grid_shape()

    def get_expected_dimensions_for_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.Tuple[int, int]:
        return self._grid_shape()

    def get_expected_calibration(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.List[Calibration]:
        # Same pixel size as BF Preview's last frame (no extra SEM query here).
        state = getattr(self.controller, "scan_state", {}) or {}
        px_y = state.get("scan_sem_pixel_size_y")
        px_x = state.get("scan_sem_pixel_size_x")
        if px_y and px_x:
            return [Calibration(scale=float(px_y) * 1e10, units="A"), Calibration(scale=float(px_x) * 1e10, units="A")]
        return [Calibration(), Calibration()]

    def set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__exposure_ms = frame_parameters.exposure_ms

    def start_live(self) -> None:
        pass

    def stop_live(self) -> None:
        pass

    def acquire_image(self) -> typing.Dict[str, typing.Any]:
        time.sleep(max(self.__exposure_ms / 1000.0, 0.05))  # passive view: pace polling
        image = getattr(self.controller, "latest_se_images", {}).get(self.channel_key)
        data = np.zeros(self._grid_shape(), dtype=np.float32) if image is None else np.asarray(image, dtype=np.float32)
        self.__frame_number += 1
        return {"data": data, "properties": {
            "frame_number": self.__frame_number,
            "exposure_ms": self.__exposure_ms,
            "se_channel": self.channel_key,
            "scan_frame_number": getattr(self.controller, "se_frame_number", 0),
        }}
