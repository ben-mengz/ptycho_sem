import logging
import threading
import time
from typing import Optional, Union

from .scan import ScanConfig, ScanModel
from .detector import BaseDetector, AnalogDetector, TPX3Detector, SimulatedTPX3Detector, DetectorResult
from .fourd import acquire_4d_stem_from_detector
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
        self.daq = daq_driver or DAQDriver("Dev1")
        self.is_simulator = detector is None
        self.detector = detector or SimulatedTPX3Detector()
        self.is_running = False
        self.instrument_id = "ptycho_sem_controller"
        self._preview_thread = None
        self._preview_stop = threading.Event()
        self._stream_processor = None
        self._last_scan_config = ScanConfig()
        self.device = None
        self.sem_api: Optional[ZeissSEMAPI] = None
        
        # Metadata storage for UI (Pixel size etc)
        self.scan_state = {
            'scan_sem_pixel_size_x': 1e-9,
            'scan_sem_pixel_size_y': 1e-9
        }

    def _default_hw_params(self):
        return {
            'ao_channels': "Dev1/ao0:1",
            'co_chan': "Dev1/ctr0",
            'co_term': "/Dev1/PFI12",
            'ext_max_v_x': 10.0,
            'ext_max_v_y': 7.5,
            'def_pix_x': 1024,
            'def_pix_y': 768,
            'ext_vx_scale': 1.0,
            'ext_vy_scale': 1.0,
            'ext_vx_offset': 0.0,
            'ext_vy_offset': 0.0,
        }

    def setup_scan(self, **kwargs):
        """Store scan configuration for legacy scripts and notebooks."""
        self._last_scan_config = ScanConfig(**kwargs)
        self.scan_state.update({
            'scan_Ny': self._last_scan_config.ny,
            'scan_Nx': self._last_scan_config.nx,
            'scan_step_y': self._last_scan_config.step_y,
            'scan_step_x': self._last_scan_config.step_x,
            'scan_dwell_time': self._last_scan_config.dwell_time,
            'scan_flyback_nx': self._last_scan_config.flyback_nx,
        })
        return self.scan_state.copy()

    def get_sem_state(self):
        """Mock hardware state for UI. Should be connected to Zeiss API in production."""
        return {
            "accelerate_voltage_kev": 15.0,
            "probe_current": 50.0,
            "wd": 0.008,
            "defocus_A": 0.0,
            "astigmatism_x": 0.0,
            "astigmatism_y":0.0
        }

    def get_scanning_params(self, step_x=1.0, step_y=1.0):
        """Return scan calibration parameters; prefer live SEM hardware values when connected."""
        step_x = float(step_x)
        step_y = float(step_y)

        def _as_float(value, default):
            try:
                return float(value)
            except Exception:
                return float(default)

        base_pixel_size = self.scan_state.get('scan_sem_pixel_size_x', 1e-9)
        width = 1024
        height = 768
        mag = None
        wd = self.get_sem_state().get("wd")

        if self.sem_api:
            hw_px = self.sem_api.get("AP_PIXEL_SIZE", base_pixel_size)
            base_pixel_size = _as_float(hw_px, base_pixel_size)
            width = int(_as_float(self.sem_api.get("AP_WIDTH", width), width))
            height = int(_as_float(self.sem_api.get("AP_HEIGHT", height), height))
            mag_val = self.sem_api.get("AP_MAG", None)
            mag = _as_float(mag_val, mag_val) if mag_val is not None else None
            wd = _as_float(self.sem_api.get("AP_WD", wd), wd if wd is not None else 0.0)
            # Keep latest hardware calibration in controller state for downstream consumers.
            self.scan_state['scan_sem_pixel_size_x'] = base_pixel_size
            self.scan_state['scan_sem_pixel_size_y'] = base_pixel_size

        pixel_size_x = base_pixel_size * step_x
        pixel_size_y = base_pixel_size * step_y
        return {
            "pixel_size": (pixel_size_x + pixel_size_y) / 2.0,
            "pixel_size_x": pixel_size_x,
            "pixel_size_y": pixel_size_y,
            "width": width,
            "height": height,
            "mag": mag,
            "wd": wd,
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
        self.sem_api.set("DP_BEAM_BLANKED", "Yes")
        self.sem_api.set("DP_EXT_SCAN_CONTROL", "On")
        self.sem_api.set("DP_EXT_SCAN_SELECT", "Ext 1")
        self.sem_api.execute("CMD_UNFREEZE_ALL")
        self.sem_api.set("DP_BEAM_BLANKED", "No")

    def _finish_external_scan(self, keep_alive: bool = False):
        """Match legacy Zeiss external-scan stop sequence when SEM API is available."""
        if not self.sem_api or keep_alive:
            return
        self.sem_api.set("DP_BEAM_BLANKED", "Yes")
        self.sem_api.set("DP_EXT_SCAN_CONTROL", "Off")
        self.sem_api.execute("CMD_FREEZE_ALL")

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
            
        model = ScanModel(config)
        y_pos, x_pos = model.generate_coordinates()
        volts = model.map_to_voltages(y_pos, x_pos, hw_params)
        pulses = model.generate_pulses()
        
        # 1. Prepare Scanner (AO, CO)
        self.daq.create_ao_task(hw_params['ao_channels'], 1.0/config.dwell_time, volts, hw_params['co_term'])
        self.daq.create_co_task(hw_params['co_chan'], pulses, hw_params['co_term'])
        
        # 2. Prepare Detector (AI)
        det_config = {
            'num_samples': config.nx * config.ny + config.flyback_nx * config.ny,
            'ny': config.ny,
            'nx': config.nx,
            'clock_src': hw_params['co_term'],
            'ai_channels': hw_params.get('ai_channels', "Dev1/ai0:1")
        }
        self.detector.prepare(det_config)
        
        # 3. Fire!
        self.is_running = True
        try:
            self._prepare_external_scan()
            self.detector.start()
            self.daq.start_all()
            
            self.daq.wait_until_done(timeout=config.ny * config.nx * config.dwell_time * 1.5 + 5.0)
            
            # 4. Collection
            result = self.detector.get_result()
        finally:
            self.daq.stop_all()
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

    def acquire_bf_preview(self, ny=256, nx=256, mask=None, dwell_time=10e-6, keep_alive=True, return_dict=True, **kwargs):
        """Compatibility wrapper for BF preview notebooks and scripts."""
        config = ScanConfig(ny=ny, nx=nx, dwell_time=dwell_time, **kwargs)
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

        hw_params = self._default_hw_params()
        hw_params.update({
            'threshold': kwargs.get('threshold', kwargs.get('ThresholdVal', 3.5)),
            'detector_y': kwargs.get('detector_y', kwargs.get('ky', 256)),
            'detector_x': kwargs.get('detector_x', kwargs.get('kx', 256)),
            'mean_hits_per_pattern': kwargs.get('mean_hits_per_pattern', 40),
            'address_mode': kwargs.get('address_mode', "uniform"),
            'max_hits': kwargs.get('max_hits', 20_000_000),
        })
        self.acquire_streaming(config, hw_params, processor, keep_alive=keep_alive)

        processor.hit_queue.join()
        processor.stop()
        worker.join(timeout=1.0)

        image = processor.get_preview()
        if not return_dict:
            return image
        return {
            "bf_image": image,
            "raw_data": [],
            "processed_hits": processor.processed_hits,
            "config": config,
        }

    def acquire_4d_stem(
        self,
        defocus=0.0,
        ny=64,
        nx=64,
        ky=64,
        kx=64,
        step_y=1.0,
        step_x=1.0,
        start_y=0.0,
        start_x=0.0,
        dwell_time=20e-6,
        **kwargs,
    ):
        """Acquire or simulate a 4D-STEM data cube with shape (ny, nx, ky, kx)."""
        ny = int(ny)
        nx = int(nx)
        detector_y = kwargs.pop("detector_y", None)
        detector_x = kwargs.pop("detector_x", None)
        if detector_y is None and detector_x is None and not self.is_simulator and ky == 64 and kx == 64:
            ky, kx = 256, 256
        else:
            ky = int(detector_y if detector_y is not None else ky)
            kx = int(detector_x if detector_x is not None else kx)
        config = ScanConfig(
            ny=ny,
            nx=nx,
            step_y=float(step_y),
            step_x=float(step_x),
            start_y=float(start_y),
            start_x=float(start_x),
            dwell_time=float(dwell_time),
        )
        self._last_scan_config = config

        return acquire_4d_stem_from_detector(
            self,
            config,
            ky=ky,
            kx=kx,
            threshold=kwargs.get("threshold", kwargs.get("ThresholdVal", 3.5)),
            defocus=float(defocus),
        )

    def acquire_4dstem(self, *args, **kwargs):
        """Legacy alias for older notebooks and plugin code."""
        return self.acquire_4d_stem(*args, **kwargs)

    def stop_epix_streaming(self):
        """Legacy name used by earlier BF preview scripts."""
        if self._stream_processor:
            self._stream_processor.stop()
        if isinstance(self.detector, TPX3Detector):
            self.detector.stop()
        self.device = None
        self.is_running = False

    def acquire_streaming(self, config: ScanConfig, hw_params: dict, stream_processor, keep_alive=True):
        """
        Runs a 4D-STEM / BF Preview scan using TPX3Detector and StreamProcessor.
        """
        if not getattr(self.detector, "produces_tpx3_hits", False):
            raise ValueError("acquire_streaming requires a detector that produces TPX3-style hits.")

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
        for key in ("mean_hits_per_pattern", "seed", "address_mode", "max_hits"):
            if key in hw_params:
                det_config[key] = hw_params[key]
        if not self.detector.prepare(det_config):
            raise RuntimeError("TPX3 detector prepare failed.")
        
        # 2. Prepare Scanner
        self.daq.create_ao_task(hw_params['ao_channels'], 1.0/config.dwell_time, volts, hw_params['co_term'])
        self.daq.create_co_task(hw_params['co_chan'], pulses, hw_params['co_term'])

        # 3. Fire!
        self.is_running = True
        # TPX3 needs a callback to feed the stream processor
        dur = config.ny * (config.dwell_time * config.nx + config.flyback_duration)
        completed = False
        try:
            self._prepare_external_scan()
            if not self.detector.start(dur, callback_func=stream_processor.add_chunk):
                raise RuntimeError("TPX3 detector start failed.")
            
            self.daq.start_all()
            self.daq.wait_until_done(timeout=dur + 5.0)
            completed = True
        finally:
            # 4. Finalize
            if not keep_alive or not completed:
                self.detector.stop()
                self.daq.stop_all()
                self._finish_external_scan(keep_alive=False)
            else:
                self._finish_external_scan(keep_alive=True)
            self.is_running = False
        
        return True # Result is processed asynchronously in stream_processor
