import logging
import threading

logger = logging.getLogger(__name__)

try:
    import smaract.ctl as ctl
    _SMARACT_AVAILABLE = True
except ImportError:
    _SMARACT_AVAILABLE = False


class SmarActStageAPI:
    """
    Wrapper for the SmarAct MCS2 Control API (``smaract.ctl``): queries plus
    movement (Move/Calibrate/Reference/Stop).

    A controller typically only accepts one client connection at a time, so
    this will not connect while Precision Tool Commander (or another client)
    already holds the device open; ``connect()`` simply fails in that case.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.handle = None
        self.locator = None
        # Counts accepted move commands, so the Stage Map can record the end
        # point of every move (even a tiny one).
        self.move_count = 0

    def find_devices(self):
        """Return the list of discovered MCS2 device locators (may be empty)."""
        if not _SMARACT_AVAILABLE:
            return []
        try:
            buffer = ctl.FindDevices()
        except Exception:
            logger.error("SmarAct FindDevices failed.", exc_info=True)
            return []
        return buffer.split("\n") if buffer else []

    def connect(self, locator: str | None = None) -> bool:
        """Open a connection. If ``locator`` is given (e.g. a specific
        network/USB locator from Precision Tool Commander's Configuration
        window), connect to that device directly; otherwise connect to the
        first device FindDevices() reports."""
        if not _SMARACT_AVAILABLE:
            logger.error("smaract.ctl is not installed. SmarAct stage API disabled.")
            return False
        if self.handle is not None:
            return True
        with self._lock:
            if self.handle is not None:
                return True
            target_locator = locator
            if not target_locator:
                locators = self.find_devices()
                if not locators:
                    logger.info("No SmarAct MCS2 devices found.")
                    return False
                target_locator = locators[0]
            try:
                self.handle = ctl.Open(target_locator)
                self.locator = target_locator
                logger.info("SmarAct MCS2 connected: %s", target_locator)
                return True
            except Exception:
                logger.error("SmarAct Open failed for locator %s.", target_locator, exc_info=True)
                self.handle = None
                return False

    def close(self) -> None:
        if self.handle is not None:
            try:
                ctl.Close(self.handle)
            except Exception:
                logger.debug("SmarAct Close failed.", exc_info=True)
            finally:
                self.handle = None
                self.locator = None

    def get_position_pm(self, channel: int, default=None):
        """Read a channel's position, in picometers. Read-only: never issues Move."""
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i64(self.handle, channel, ctl.Property.POSITION)
        except Exception:
            logger.debug("SmarAct GetProperty(POSITION) failed for channel %s.", channel, exc_info=True)
            return default

    def get_channel_state(self, channel: int, default=None):
        """Read a channel's state bitmask (referenced/calibrated/moving/etc. flags)."""
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i32(self.handle, channel, ctl.Property.CHANNEL_STATE)
        except Exception:
            logger.debug("SmarAct GetProperty(CHANNEL_STATE) failed for channel %s.", channel, exc_info=True)
            return default

    def move_absolute_pm(self, channel: int, position_pm: int,
                          velocity_pm_s: int = 1_000_000_000,
                          acceleration_pm_s2: int = 1_000_000_000) -> bool:
        """Closed-loop absolute move to ``position_pm`` (picometers). Non-blocking:
        returns once the command is accepted, not once the move completes."""
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.MOVE_MODE, ctl.MoveMode.CL_ABSOLUTE)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_VELOCITY, velocity_pm_s)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_ACCELERATION, acceleration_pm_s2)
            ctl.Move(self.handle, channel, position_pm, 0)
            self.move_count += 1
            return True
        except Exception:
            logger.error("SmarAct absolute Move failed for channel %s.", channel, exc_info=True)
            return False

    def move_relative_pm(self, channel: int, distance_pm: int,
                          velocity_pm_s: int = 500_000_000,
                          acceleration_pm_s2: int = 10_000_000_000) -> bool:
        """Closed-loop relative move by ``distance_pm`` (picometers, signed). Non-blocking."""
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.MOVE_MODE, ctl.MoveMode.CL_RELATIVE)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_VELOCITY, velocity_pm_s)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_ACCELERATION, acceleration_pm_s2)
            ctl.Move(self.handle, channel, distance_pm, 0)
            self.move_count += 1
            return True
        except Exception:
            logger.error("SmarAct relative Move failed for channel %s.", channel, exc_info=True)
            return False

    def stop(self, channel: int) -> bool:
        """Stop any ongoing movement on ``channel``. Safe to call at any time."""
        if self.handle is None:
            return False
        try:
            ctl.Stop(self.handle, channel)
            return True
        except Exception:
            logger.error("SmarAct Stop failed for channel %s.", channel, exc_info=True)
            return False

    def calibrate(self, channel: int) -> bool:
        """Start the calibration sequence. Non-blocking; moves the positioner
        up to several mm. Poll ``get_channel_state`` for the CALIBRATING flag."""
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.CALIBRATION_OPTIONS, 0)
            ctl.Calibrate(self.handle, channel)
            return True
        except Exception:
            logger.error("SmarAct Calibrate failed for channel %s.", channel, exc_info=True)
            return False

    def reference(self, channel: int,
                   velocity_pm_s: int = 1_000_000_000,
                   acceleration_pm_s2: int = 10_000_000_000) -> bool:
        """Start the find-reference sequence. Non-blocking. Poll
        ``get_channel_state`` for the REFERENCING flag."""
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.REFERENCING_OPTIONS, 0)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_VELOCITY, velocity_pm_s)
            ctl.SetProperty_i64(self.handle, channel, ctl.Property.MOVE_ACCELERATION, acceleration_pm_s2)
            ctl.Reference(self.handle, channel)
            return True
        except Exception:
            logger.error("SmarAct Reference failed for channel %s.", channel, exc_info=True)
            return False

    # --- Channel configuration (mirrors PTC's Configuration > Channels tab) ---
    # None of these move the positioner; they only change stored settings that
    # later moves/referencing/calibration will use.

    def channel_type(self, channel: int, default=None):
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i32(self.handle, channel, ctl.Property.CHANNEL_TYPE)
        except Exception:
            return default

    def sensor_present(self, channel: int, default=None):
        state = self.get_channel_state(channel)
        if state is None:
            return default
        return bool(state & ctl.ChannelState.SENSOR_PRESENT)

    def get_max_cl_frequency(self, channel: int, default=None):
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i32(self.handle, channel, ctl.Property.MAX_CL_FREQUENCY)
        except Exception:
            return default

    def set_max_cl_frequency(self, channel: int, frequency_hz: int) -> bool:
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.MAX_CL_FREQUENCY, int(frequency_hz))
            return True
        except Exception:
            logger.error("SmarAct SetProperty(MAX_CL_FREQUENCY) failed for channel %s.", channel, exc_info=True)
            return False

    def get_hold_time_ms(self, channel: int, default=None):
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i32(self.handle, channel, ctl.Property.HOLD_TIME)
        except Exception:
            return default

    def set_hold_time_ms(self, channel: int, hold_time_ms: int) -> bool:
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.HOLD_TIME, int(hold_time_ms))
            return True
        except Exception:
            logger.error("SmarAct SetProperty(HOLD_TIME) failed for channel %s.", channel, exc_info=True)
            return False

    def get_range_limits_pm(self, channel: int):
        """Returns (min_pm, max_pm), either of which may be None if unset/unreadable."""
        if self.handle is None:
            return None, None
        min_pm = max_pm = None
        try:
            min_pm = ctl.GetProperty_i64(self.handle, channel, ctl.Property.RANGE_LIMIT_MIN)
        except Exception:
            pass
        try:
            max_pm = ctl.GetProperty_i64(self.handle, channel, ctl.Property.RANGE_LIMIT_MAX)
        except Exception:
            pass
        return min_pm, max_pm

    def set_range_limits_pm(self, channel: int, min_pm: int | None, max_pm: int | None) -> bool:
        """Set either or both range limits. Pass None to leave that side unchanged."""
        if self.handle is None:
            return False
        ok = True
        try:
            if min_pm is not None:
                ctl.SetProperty_i64(self.handle, channel, ctl.Property.RANGE_LIMIT_MIN, int(min_pm))
        except Exception:
            logger.error("SmarAct SetProperty(RANGE_LIMIT_MIN) failed for channel %s.", channel, exc_info=True)
            ok = False
        try:
            if max_pm is not None:
                ctl.SetProperty_i64(self.handle, channel, ctl.Property.RANGE_LIMIT_MAX, int(max_pm))
        except Exception:
            logger.error("SmarAct SetProperty(RANGE_LIMIT_MAX) failed for channel %s.", channel, exc_info=True)
            ok = False
        return ok

    def get_sensor_power_mode(self, channel: int, default=None):
        if self.handle is None:
            return default
        try:
            return ctl.GetProperty_i32(self.handle, channel, ctl.Property.SENSOR_POWER_MODE)
        except Exception:
            return default

    def set_sensor_power_mode(self, channel: int, mode: int) -> bool:
        """mode: ctl.SensorPowerMode.DISABLED / ENABLED / POWER_SAVE. This
        implicitly stops the channel and disables its control loop (per the
        MCS2 Programmer's Guide)."""
        if self.handle is None:
            return False
        try:
            ctl.SetProperty_i32(self.handle, channel, ctl.Property.SENSOR_POWER_MODE, int(mode))
            return True
        except Exception:
            logger.error("SmarAct SetProperty(SENSOR_POWER_MODE) failed for channel %s.", channel, exc_info=True)
            return False
