import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Edge, Level, OutputDataTransferCondition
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


# ---------------------------------------------------------------------------
# Sequences copied from the working Simple_GUI (sem_timepix_gui.py). Wiring
# constants come from hardware_setup; keep both in sync with that GUI.
# ---------------------------------------------------------------------------

def _require_nidaqmx():
    if not _NIDAQMX_AVAILABLE:
        raise RuntimeError("nidaqmx is not installed on this machine.")


def set_fast_blanker(blanked: bool) -> None:
    """SEMController._set_fast_blanker_idle_state: set the PFI14 fast-blanker
    idle level with a one-shot pulse task. blanked=True -> HIGH (blanked)."""
    from .. import hardware_setup as hs
    _require_nidaqmx()
    with nidaqmx.Task() as t:
        ch = t.co_channels.add_co_pulse_chan_time(
            hs.BLANKER_CTR, idle_state=Level.HIGH if blanked else Level.LOW,
            initial_delay=0.0, low_time=1e-4, high_time=1e-4,
        )
        ch.co_pulse_term = hs.BLANKER_TERM
        t.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=1)
        t.start()
        t.wait_until_done(timeout=3)
        t.stop()


class BeamPositioner:
    """SEMController single-point beam positioning: an on-demand (software
    timed) AO task. Must never run while a raster scan owns the AO lines."""

    def __init__(self):
        self._task = None

    def set_position_volts(self, y_volt: float, x_volt: float) -> None:
        from .. import hardware_setup as hs
        _require_nidaqmx()
        if self._task is None:
            self._task = nidaqmx.Task()
            self._task.ao_channels.add_ao_voltage_chan(hs.AO_CHANNELS, min_val=-10.0, max_val=10.0)
        self._task.write([float(y_volt), float(x_volt)])

    def close(self) -> None:
        if self._task is not None:
            try:
                self._task.close()
            except Exception:
                pass
            self._task = None


def _keep_onboard_memory_full(channel, kind):
    """Refill the card's output memory whenever it is not full (default: only
    when it runs low). Short dwell streams one sample per pixel; topping the small
    on-board memory up all the time avoids error -200016 "onboard device memory
    underflow". kind: "co" or "ao". A card that refuses it scans as before."""
    try:
        setattr(channel, f"{kind}_data_xfer_req_cond", OutputDataTransferCondition.ON_BOARD_MEMORY_LESS_THAN_FULL)
    except Exception as e:
        logger.warning("Could not set the %s data transfer condition (scanning with the default): %s", kind.upper(), e)


def count_channels(spec):
    """Number of channels in an NI channel string, e.g. "Dev1/ai0:1" -> 2."""
    n = 0
    for part in str(spec).split(","):
        name = part.strip().rsplit("/", 1)[-1]
        digits = "".join(ch if ch.isdigit() or ch == ":" else " " for ch in name).split()
        if digits and ":" in digits[-1]:
            lo, _, hi = digits[-1].partition(":")
            n += abs(int(hi) - int(lo)) + 1 if lo and hi else 1
        elif name:
            n += 1
    return max(n, 1)


_rate_limits = {}


def device_rate_limits(device_name):
    """(AI max rate per channel when sampling n channels -> callable, AO max rate)
    read from the NI driver (read-only property query; nothing is output).
    None when it cannot be read."""
    if device_name in _rate_limits:
        return _rate_limits[device_name]
    limits = None
    if _NIDAQMX_AVAILABLE:
        try:
            import nidaqmx.system
            dev = nidaqmx.system.Device(device_name)
            single = float(dev.ai_max_single_chan_rate)
            multi = float(dev.ai_max_multi_chan_rate)
            simultaneous = bool(dev.ai_simultaneous_sampling_supported)
            ao_single = float(dev.ao_max_rate)
            product = f"{dev.product_type}"

            def ai_per_channel(n):
                if n <= 1:
                    return single
                # Multiplexed cards (e.g. PCIe-6363) share one ADC: the
                # multi-channel rate is the aggregate over all channels.
                return multi if simultaneous else multi / n

            def ao_rate(n):
                # The driver only reports the 1-channel AO rate; X Series 6361/6363
                # spec: 1 ch 2.86, 2 ch 2.00, 3 ch 1.54, 4 ch 1.25 MS/s.
                if "6361" in product or "6363" in product:
                    return min(ao_single, {1: 2.86e6, 2: 2.00e6, 3: 1.54e6}.get(n, 1.25e6))
                return ao_single
            limits = (ai_per_channel, ao_rate, product)
        except Exception:
            logger.debug("Could not read NI rate limits for %s.", device_name, exc_info=True)
    _rate_limits[device_name] = limits
    return limits


def run_raster_frame(scan_pos_volt, list_pulses, total_scan_N, total_acq_duration, dwell_time,
                     flyback_nx, flyback_duration, start_detector=None, stop_detector=None,
                     with_ai=True, tpx_level_trigger=False):
    """One raster frame with the exact task set of ScanEngine.run_one_scan:

    - ctr0 -> PFI12: pixel clock pulse train (ref clock PFI0, 20 MHz)
    - ctr2 -> PFI14: fast blanker held unblanked for the whole frame, started
      by PFI12's first rising edge
    - ctr1 -> PFI13: one short pulse relayed from PFI12's first edge; PFI13 is
      what the Timepix hardware trigger input is wired to. With
      ``tpx_level_trigger`` (4D-STEM, Timepix in STEM_LEVEL_TRIGGER_MODE) it is
      run_fast_4dstem_scan's trigger instead: idle LOW, held high for
      ``total_acq_duration``, so the level opens and closes the shutter
    - ao0:1: beam positions, sample clock = PFI12 (falling edge)
    - ai0:1: analog input on the same clock, read in a thread

    ``start_detector()`` is called after the output tasks are written and
    before the AI task is created (where the GUI arms the Timepix);
    ``stop_detector()`` after all tasks have stopped. Returns the AI data (2, N),
    or None with ``with_ai=False`` (no analog inputs: for dwell times shorter
    than the card's AI conversion time; everything else is unchanged).
    """
    from .. import hardware_setup as hs
    import threading
    import time
    _require_nidaqmx()
    p = hs.SEMParameters

    with nidaqmx.Task() as co_task, nidaqmx.Task() as co_task2, \
         nidaqmx.Task() as co_task_trigger_TPX, \
         nidaqmx.Task() as ao_task, nidaqmx.Task() as ai_task:

        co_time_data = [CtrTime(pulse[0], pulse[1]) for pulse in list_pulses]

        co_channel = co_task.co_channels.add_co_pulse_chan_time(
            hs.PIXEL_CLOCK_CTR, name_to_assign_to_channel="CO_Channel",
            idle_state=Level.HIGH, initial_delay=0.05,
        )
        co_task.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=len(co_time_data))
        co_task.timing.ref_clk_src = hs.REF_CLK_SRC
        co_task.timing.ref_clk_rate = hs.REF_CLK_RATE
        co_channel.co_pulse_term = hs.PIXEL_CLOCK_TERM
        co_task.out_stream.output_buf_size = hs.CO_OUTPUT_BUF_SIZE
        _keep_onboard_memory_full(co_channel, "co")
        co_task.write(co_time_data)

        co_channel2 = co_task2.co_channels.add_co_pulse_chan_time(
            hs.BLANKER_CTR, name_to_assign_to_channel="CO_Channel2",
            idle_state=Level.HIGH, initial_delay=0.0,
            low_time=total_acq_duration, high_time=0.0001,
        )
        co_task2.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=1)
        co_task2.timing.ref_clk_src = hs.REF_CLK_SRC
        co_task2.timing.ref_clk_rate = hs.REF_CLK_RATE
        co_channel2.co_pulse_term = hs.BLANKER_TERM
        co_task2.triggers.start_trigger.cfg_dig_edge_start_trig(trigger_source=hs.PIXEL_CLOCK_TERM, trigger_edge=Edge.RISING)

        if tpx_level_trigger:
            co_channel_trigger_TPX = co_task_trigger_TPX.co_channels.add_co_pulse_chan_time(
                hs.TPX_TRIGGER_CTR, name_to_assign_to_channel="co_task_trigger_TPX",
                idle_state=Level.LOW, initial_delay=0.0, low_time=1e-7, high_time=total_acq_duration,
            )
        else:
            co_channel_trigger_TPX = co_task_trigger_TPX.co_channels.add_co_pulse_chan_time(
                hs.TPX_TRIGGER_CTR, name_to_assign_to_channel="co_task_trigger_TPX",
                idle_state=Level.HIGH, initial_delay=0.0, low_time=1e-7, high_time=1e-7,
            )
        co_task_trigger_TPX.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=1)
        co_task_trigger_TPX.timing.ref_clk_src = hs.REF_CLK_SRC
        co_task_trigger_TPX.timing.ref_clk_rate = hs.REF_CLK_RATE
        co_channel_trigger_TPX.co_pulse_term = hs.TPX_TRIGGER_TERM
        co_task_trigger_TPX.triggers.start_trigger.cfg_dig_edge_start_trig(trigger_source=hs.PIXEL_CLOCK_TERM, trigger_edge=Edge.RISING)

        ao_channel = ao_task.ao_channels.add_ao_voltage_chan(
            hs.AO_CHANNELS, name_to_assign_to_channel="AO_Channel",
            min_val=-p.ext_maxVolt_x, max_val=p.ext_maxVolt_x,
        )
        _keep_onboard_memory_full(ao_channel, "ao")
        ao_task.timing.cfg_samp_clk_timing(
            rate=1 / dwell_time, source=hs.PIXEL_CLOCK_TERM, active_edge=Edge.FALLING,
            sample_mode=AcquisitionType.FINITE, samps_per_chan=total_scan_N,
        )
        ao_task.timing.ref_clk_src = hs.REF_CLK_SRC
        ao_task.timing.ref_clk_rate = hs.REF_CLK_RATE
        ao_task.write(scan_pos_volt)

        if start_detector is not None:
            start_detector()
            time.sleep(0.01)

        ai_data = None
        ai_error = []
        thread_ai = None
        if with_ai:
            ai_task.ai_channels.add_ai_voltage_chan(
                hs.AI_CHANNELS, name_to_assign_to_channel="AI_Channel", min_val=hs.AI_MIN_V, max_val=hs.AI_MAX_V,
            )
            ai_task.timing.ref_clk_src = hs.REF_CLK_SRC
            ai_task.timing.ref_clk_rate = hs.REF_CLK_RATE
            ai_task.timing.cfg_samp_clk_timing(
                rate=1 / np.min([flyback_duration / max(flyback_nx, 1), dwell_time]),
                source=hs.PIXEL_CLOCK_TERM, active_edge=Edge.FALLING,
                sample_mode=AcquisitionType.FINITE, samps_per_chan=total_scan_N,
            )
            reader = AnalogMultiChannelReader(ai_task.in_stream)
            ai_data = np.zeros((2, total_scan_N), dtype=float)

            def acquire_ai():
                try:
                    ai_task.start()
                    reader.read_many_sample(data=ai_data, number_of_samples_per_channel=total_scan_N,
                                            timeout=total_acq_duration + 3)
                except Exception as e:  # surfaced after the frame, like the GUI's thread.join
                    ai_error.append(e)

            thread_ai = threading.Thread(target=acquire_ai)
            thread_ai.start()
            time.sleep(0.01)

        ao_task.start()
        co_task2.start()
        co_task_trigger_TPX.start()
        co_task.start()

        if thread_ai is not None:
            thread_ai.join()
        co_task.wait_until_done(timeout=total_acq_duration + 3)
        co_task2.wait_until_done(timeout=total_acq_duration + 3)
        co_task_trigger_TPX.wait_until_done(timeout=total_acq_duration + 3)
        if with_ai:
            ai_task.wait_until_done(timeout=total_acq_duration + 3)
        co_task.stop(); co_task2.stop(); co_task_trigger_TPX.stop(); ao_task.stop()
        if with_ai:
            ai_task.stop()
        time.sleep(0.01)

        if stop_detector is not None:
            stop_detector()
        if ai_error:
            raise ai_error[0]
    return ai_data


def fire_event_shot(dwell_time, detector_begin):
    """Shutter/trigger part of ScanEngine.acquire_single_event_diffraction: one
    ctr0 pulse on PFI12 relayed once by ctr1 to PFI13 (the Timepix trigger).
    The caller parks the beam, unblanks and arms the shutter duration first,
    and afterwards blanks and then aborts/ends the detector acquisition (GUI
    order). ``detector_begin()`` is acq.begin. Retries the transient DAQmx
    route conflict like the GUI."""
    from .. import hardware_setup as hs
    import time
    _require_nidaqmx()
    max_attempts, retry_delay_s = 5, 0.1

    co_task = co_task_trigger_TPX = None
    for attempt in range(max_attempts):
        co_task = nidaqmx.Task()
        co_task_trigger_TPX = nidaqmx.Task()
        try:
            co_channel = co_task.co_channels.add_co_pulse_chan_time(
                hs.PIXEL_CLOCK_CTR, name_to_assign_to_channel="CO_Channel",
                idle_state=Level.HIGH, initial_delay=0.01, low_time=0.001, high_time=0.0001,
            )
            co_task.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=1)
            co_task.timing.ref_clk_src = hs.REF_CLK_SRC
            co_task.timing.ref_clk_rate = hs.REF_CLK_RATE
            co_channel.co_pulse_term = hs.PIXEL_CLOCK_TERM

            co_channel_trigger_TPX = co_task_trigger_TPX.co_channels.add_co_pulse_chan_time(
                hs.TPX_TRIGGER_CTR, name_to_assign_to_channel="co_task_trigger_TPX",
                idle_state=Level.HIGH, initial_delay=0.0, low_time=0.001, high_time=0.0001,
            )
            co_task_trigger_TPX.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=1)
            co_task_trigger_TPX.timing.ref_clk_src = hs.REF_CLK_SRC
            co_task_trigger_TPX.timing.ref_clk_rate = hs.REF_CLK_RATE
            co_channel_trigger_TPX.co_pulse_term = hs.TPX_TRIGGER_TERM
            co_task_trigger_TPX.triggers.start_trigger.cfg_dig_edge_start_trig(
                trigger_source=hs.PIXEL_CLOCK_TERM, trigger_edge=Edge.RISING)
            break
        except Exception as e:
            co_task.close()
            co_task_trigger_TPX.close()
            co_task = co_task_trigger_TPX = None
            transient = "in use by another route" in str(e) or "-89137" in str(e)
            if attempt == max_attempts - 1 or not transient:
                raise
            time.sleep(retry_delay_s)

    try:
        detector_begin()
        time.sleep(0.005)
        co_task_trigger_TPX.start()
        co_task.start()
        co_task.wait_until_done(timeout=max(dwell_time * 3, 2.0))
        co_task_trigger_TPX.wait_until_done(timeout=max(dwell_time * 3, 2.0))
        co_task.stop()
        co_task_trigger_TPX.stop()
        time.sleep(max(dwell_time, 0.01))
    finally:
        co_task.close()
        co_task_trigger_TPX.close()
