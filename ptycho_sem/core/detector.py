import abc
import numpy as np
import logging
import threading
import time
from ..drivers.daq import DAQDriver
from .. import hardware_setup
from ..drivers.tpx3 import TPX3Driver

logger = logging.getLogger(__name__)

class DetectorResult:
    """
    Standard resulting data from a detector acquisition.
    """
    def __init__(self, data, params=None):
        self.data = data
        self.params = params or {}

class BaseDetector(abc.ABC):
    """
    Abstract interface for all ptycho_sem detectors.
    """
    @abc.abstractmethod
    def prepare(self, config: dict):
        pass

    @abc.abstractmethod
    def start(self):
        pass

    @abc.abstractmethod
    def stop(self):
        pass

    @abc.abstractmethod
    def get_result(self) -> DetectorResult:
        pass

class AnalogDetector(BaseDetector):
    """
    Reads SEM InLens and SE2 signals via NI-DAQ Analog Input.
    """
    def __init__(self, daq_driver: DAQDriver):
        self.daq = daq_driver
        self.ai_task = None
        self.num_samples = 0
        self.nx = 0
        self.ny = 0

    def prepare(self, config: dict):
        """Prepare DAQ AI task."""
        self.num_samples = config['num_samples']
        self.nx = config['nx']
        self.ny = config['ny']
        dwell_time = float(config.get('dwell_time', 20e-6))
        flyback_duration = float(config.get('flyback_duration', 10e-6))
        flyback_nx = int(config.get('flyback_nx', 0))
        if flyback_nx > 0:
            ai_rate = 1.0 / min(flyback_duration / flyback_nx, dwell_time)
        else:
            ai_rate = 1.0 / dwell_time
        self.ai_task = self.daq.create_ai_task(
            channels=config.get('ai_channels', hardware_setup.AI_CHANNELS),
            num_samples=self.num_samples,
            clock_src=config['clock_src'],
            rate=ai_rate,
            ref_clk_src=config.get('ref_clk_src'),
            ref_clk_rate=config.get('ref_clk_rate'),
        )
        return self.ai_task

    def start(self):
        if self.ai_task: self.ai_task.start()

    def get_result(self) -> DetectorResult:
        """Reads and reshapes the analog data."""
        if not self.ai_task: return DetectorResult(np.array([]))
        
        # Read from DAQ
        from nidaqmx.stream_readers import AnalogMultiChannelReader
        reader = AnalogMultiChannelReader(self.ai_task.in_stream)
        data = np.zeros((2, self.num_samples), dtype=np.float64)
        reader.read_many_sample(
            data=data,
            number_of_samples_per_channel=self.num_samples,
            timeout=10.0
        )
        
        # Reshape to InLens/SE2 frames
        # Channel 0: InLens, Channel 1: SE2
        img_inlens = data[0].reshape(self.ny, -1) # Includes flyback
        img_se2 = data[1].reshape(self.ny, -1)
        
        return DetectorResult(
            data={"inlens": img_inlens, "se2": img_se2},
            params={"num_samples": self.num_samples}
        )

    def stop(self):
        if self.ai_task: self.ai_task.stop()

class TPX3Detector(BaseDetector):
    """
    Reads 4D-STEM hits via Timepix3 / Advaspec SDK.
    """
    produces_tpx3_hits = True

    def __init__(self, tpx3_driver: TPX3Driver):
        self.driver = tpx3_driver
        self.is_running = False
        self.last_metadata = {}
        self._callback_lock = threading.Lock()
        self._callbacks_idle = threading.Event()
        self._callbacks_idle.set()
        self._active_callbacks = 0
        self._last_callback_time = time.monotonic()
        self._callback_seen = False

    def _reset_callback_tracking(self):
        with self._callback_lock:
            self._active_callbacks = 0
            self._last_callback_time = time.monotonic()
            self._callback_seen = False
            self._callbacks_idle.set()

    def _wrap_callback(self, callback_func):
        def wrapped(hits, metadata):
            with self._callback_lock:
                self._active_callbacks += 1
                self._callback_seen = True
                self._callbacks_idle.clear()
            try:
                callback_func(hits, metadata)
            finally:
                with self._callback_lock:
                    self._active_callbacks = max(0, self._active_callbacks - 1)
                    self._last_callback_time = time.monotonic()
                    if self._active_callbacks == 0:
                        self._callbacks_idle.set()
        return wrapped

    def prepare(self, config: dict):
        """Initializes TPX3 hardware if needed. Called before every frame, so a
        changed threshold is applied here, between frames (reconnect)."""
        threshold = config.get('threshold', 3.5)
        if not self.driver.initialize(config_xml_path=config.get('xml_path'), threshold_val=threshold):
            return False
        if threshold is not None:
            try:
                self.driver.set_threshold(threshold)
            except Exception as e:
                self.driver.last_error = f"threshold change failed: {e}"
                logger.error("TPX3 threshold change to %s failed: %s", threshold, e)
                return False
        return True

    def start(self, duration: float, callback_func):
        """Starts hardware-triggered acquisition with a callback."""
        self._reset_callback_tracking()
        self.is_running = self.driver.start_acquisition(duration, self._wrap_callback(callback_func))
        return self.is_running

    def finish_acquisition(self, flush_timeout: float = 1.0, idle_window: float = 0.1) -> bool:
        """End acquisition and wait briefly for trailing SDK callbacks to flush."""
        if not self.is_running:
            return True

        flush_start = time.monotonic()
        try:
            self.driver.end_acquisition()
        except Exception:
            logger.exception("Failed to end TPX3 acquisition cleanly before flush.")

        deadline = time.monotonic() + max(0.0, float(flush_timeout))
        idle_window = max(0.0, float(idle_window))

        while time.monotonic() < deadline:
            remaining = max(0.0, deadline - time.monotonic())
            self._callbacks_idle.wait(timeout=min(0.01, remaining))
            with self._callback_lock:
                callbacks_done = self._active_callbacks == 0
                last_activity_time = max(flush_start, self._last_callback_time)
            if callbacks_done and (time.monotonic() - last_activity_time) >= idle_window:
                self.is_running = False
                return True
            time.sleep(0.01)

        logger.warning(
            "Timed out waiting for trailing TPX3 callbacks to flush; proceeding with detector shutdown."
        )
        self.is_running = False
        return False

    def get_result(self) -> DetectorResult:
        """TPX3 data is usually handled via callback, but we return a handle."""
        return DetectorResult(data=None, params=self.last_metadata)

    def stop(self):
        self.driver.stop_acquisition()
        self.is_running = False


class SimulatedTPX3Detector(BaseDetector):
    """Detector-layer simulator that emits Timepix3-style hit chunks."""

    produces_tpx3_hits = True

    def __init__(self):
        self.is_running = False
        self.last_metadata = {}
        self._config = {}
        self._scan_index = 0

    def prepare(self, config: dict):
        self._config = dict(config)
        return True

    def start(self, duration: float, callback_func):
        from .fourd import simulate_tpx3_hits

        scan_config = self._config["scan_config"]
        base_mean_hits = 4 if int(scan_config.ny) * int(scan_config.nx) > 65536 else 128
        hit_multiplier = float(self._config.get("hit_multiplier", 10.0))
        default_mean_hits = max(1, int(base_mean_hits * hit_multiplier))
        max_hits = int(self._config.get("max_hits", 2_000_000))
        mean_hits = int(self._config.get("mean_hits_per_pattern", default_mean_hits))
        expected_hits = int(scan_config.ny) * int(scan_config.nx) * int(mean_hits)
        if expected_hits > max_hits:
            capped = max(1, max_hits // max(1, int(scan_config.ny) * int(scan_config.nx)))
            logger.warning(
                "SimulatedTPX3Detector: mean_hits_per_pattern=%s exceeds max_hits=%s for %sx%s scan; capping to %s.",
                mean_hits, max_hits, int(scan_config.ny), int(scan_config.nx), capped,
            )
            mean_hits = capped
        seed = int(self._config["seed"]) if "seed" in self._config else self._scan_index + 1
        self._scan_index += 1
        hits, metadata = simulate_tpx3_hits(
            scan_config,
            ky=int(self._config.get("ky", 64)),
            kx=int(self._config.get("kx", 64)),
            defocus=float(self._config.get("defocus", 0.0)),
            mean_hits_per_pattern=mean_hits,
            seed=seed,
            address_mode=str(
                self._config.get(
                    "address_mode",
                    "uniform" if int(scan_config.ny) * int(scan_config.nx) > 65536 else "pattern",
                )
            ),
            max_hits=max_hits,
        )
        self.last_metadata = metadata
        self.is_running = True
        if self._config.get("stream_chunks", True) and len(hits):
            n_chunks = max(1, min(int(scan_config.ny), 128))
            sim_duration = max(0.0, float(duration))
            t0 = time.monotonic()
            for i, chunk in enumerate(np.array_split(hits, n_chunks), start=1):
                if not self.is_running:
                    break
                if len(chunk):
                    callback_func(chunk, metadata)
                target_t = t0 + sim_duration * (i / n_chunks)
                sleep_t = target_t - time.monotonic()
                if sleep_t > 0:
                    time.sleep(sleep_t)
        else:
            t0 = time.monotonic()
            callback_func(hits, metadata)
            sim_duration = max(0.0, float(duration))
            sleep_t = (t0 + sim_duration) - time.monotonic()
            if sleep_t > 0:
                time.sleep(sleep_t)
        self.is_running = False
        return True

    def get_result(self) -> DetectorResult:
        return DetectorResult(data=None, params=self.last_metadata)

    def stop(self):
        self.is_running = False
