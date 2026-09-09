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
    def __init__(self, device_name: str = "Dev2"):
        self.device_name = device_name
        self._tasks = {}

    def _replace_task(self, name: str, task):
        old_task = self._tasks.pop(name, None)
        if old_task is not None:
            try:
                old_task.stop()
            except Exception:
                pass
            try:
                old_task.close()
            except Exception:
                pass
        self._tasks[name] = task

    def create_ao_task(
        self,
        channels: str,
        rate: float,
        voltages: np.ndarray,
        clock_src: str = None,
        ref_clk_src: str | None = None,
        ref_clk_rate: float | None = None,
    ):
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
        if ref_clk_src:
            task.timing.ref_clk_src = ref_clk_src
        if ref_clk_rate:
            task.timing.ref_clk_rate = ref_clk_rate
        task.write(voltages)
        self._replace_task('ao', task)
        return task

    def create_co_task(
        self,
        channel: str,
        pulse_times: list,
        terminal: str,
        ref_clk_src: str | None = None,
        ref_clk_rate: float | None = None,
        output_buf_size: int | None = None,
    ):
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
        if ref_clk_src:
            task.timing.ref_clk_src = ref_clk_src
        if ref_clk_rate:
            task.timing.ref_clk_rate = ref_clk_rate
        co_ch.co_pulse_term = terminal
        if output_buf_size:
            task.out_stream.output_buf_size = int(output_buf_size)
        task.write(co_time_data)
        self._replace_task('co', task)
        return task

    def create_ai_task(
        self,
        channels: str,
        num_samples: int,
        clock_src: str,
        rate: float = 1_000_000.0,
        ref_clk_src: str | None = None,
        ref_clk_rate: float | None = None,
    ):
        """Creates a finite Analog Input task for detector acquisition."""
        if not _NIDAQMX_AVAILABLE: return None
        
        task = nidaqmx.Task()
        task.ai_channels.add_ai_voltage_chan(
            channels, 
            min_val=-2.5, 
            max_val=2.5
        )
        task.timing.cfg_samp_clk_timing(
            rate=rate,
            source=clock_src,
            active_edge=Edge.FALLING,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=num_samples
        )
        if ref_clk_src:
            task.timing.ref_clk_src = ref_clk_src
        if ref_clk_rate:
            task.timing.ref_clk_rate = ref_clk_rate
        self._replace_task('ai', task)
        return task

    def start_all(self):
        """Starts active scan tasks in legacy scan order (AO -> CO)."""
        logger.info("Starting NI-DAQ tasks...")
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
        for name, task in list(self._tasks.items()):
            try:
                task.close()
            except Exception: pass
        self._tasks = {}
