import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Edge, Level
    from nidaqmx.types import CtrTime
    from nidaqmx.stream_readers import AnalogMultiChannelReader
    _NIDAQMX_AVAILABLE = True
except ImportError:
    _NIDAQMX_AVAILABLE = False

class DAQDriver:
    """
    Handles NI-DAQmx interactions for AO, AI, and CO.
    """
    def __init__(self, device_name: str = "Dev1"):
        self.device_name = device_name
        self._tasks = {}

    def create_ao_task(self, channels: str, rate: float, voltages: np.ndarray, clock_src: str = None):
        """Creates a finite Analog Output task for beam deflection."""
        if not _NIDAQMX_AVAILABLE: return None
        
        task = nidaqmx.Task()
        task.ao_channels.add_ao_voltage_chan(
            channels,
            min_val=-10.0,
            max_val=10.0
        )
        task.timing.cfg_samp_clk_timing(
            rate=rate,
            source=clock_src,
            active_edge=Edge.FALLING,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=voltages.shape[1]
        )
        task.write(voltages)
        self._tasks['ao'] = task
        return task

    def create_co_task(self, channel: str, pulse_times: list, terminal: str):
        """Creates a Counter Output task for pixel clock generation."""
        if not _NIDAQMX_AVAILABLE: return None
        
        task = nidaqmx.Task()
        co_ch = task.co_channels.add_co_pulse_chan_time(
            channel,
            idle_state=Level.HIGH,
            initial_delay=0.05
        )
        # Convert [high, low] pulse list to CtrTime
        co_time_data = [CtrTime(p[0], p[1]) for p in pulse_times]
        task.timing.cfg_implicit_timing(
            sample_mode=AcquisitionType.FINITE, 
            samps_per_chan=len(co_time_data)
        )
        co_ch.co_pulse_term = terminal
        task.write(co_time_data)
        self._tasks['co'] = task
        return task

    def create_ai_task(self, channels: str, num_samples: int, clock_src: str):
        """Creates a finite Analog Input task for detector acquisition."""
        if not _NIDAQMX_AVAILABLE: return None
        
        task = nidaqmx.Task()
        task.ai_channels.add_ai_voltage_chan(
            channels, 
            min_val=-2.5, 
            max_val=2.5
        )
        task.timing.cfg_samp_clk_timing(
            rate=1000000.0, # Rate will be dictated by trigger
            source=clock_src,
            active_edge=Edge.FALLING,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=num_samples
        )
        self._tasks['ai'] = task
        return task

    def start_all(self):
        """Starts all initialized tasks. Orders is important (AI -> AO -> CO)."""
        logger.info("Starting NI-DAQ tasks...")
        if 'ai' in self._tasks: self._tasks['ai'].start()
        if 'ao' in self._tasks: self._tasks['ao'].start()
        if 'co' in self._tasks: self._tasks['co'].start()

    def wait_until_done(self, timeout: float = 10.0):
        if 'co' in self._tasks:
            self._tasks['co'].wait_until_done(timeout=timeout)

    def stop_all(self):
        for name, task in self._tasks.items():
            try:
                task.stop()
            except Exception: pass

    def close_all(self):
        for name, task in self._tasks.items():
            try:
                task.close()
            except Exception: pass
        self._tasks = {}
