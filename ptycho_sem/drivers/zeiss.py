import time
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

try:
    import win32com.client
    import pythoncom
    _WIN32COM_AVAILABLE = True
except ImportError:
    _WIN32COM_AVAILABLE = False

class SimulatedSEMAPI:
    """In-memory stand-in for ZeissSEMAPI (simulator-only mode): same get / set /
    execute interface, no COM and no SmartSEM. Values use the units the real
    API returns (AP_ACTUALKV in V, AP_WD and AP_PIXEL_SIZE in m, AP_IPROBE in A)."""

    is_simulated = True

    def __init__(self):
        self.api = "simulated"      # truthy: "connected" for the controller and the UI
        self.values = {
            "AP_ACTUALKV": 30000.0,
            "AP_WD": 0.008,
            "AP_IPROBE": 3.1e-12,       # not read: the controller uses hardware_setup.PROBE_CURRENT_PA
            # 10 nm per SEM pixel (field 10.24 x 7.68 um): the pixel size the SEM scan
            # device assumes without a SEM (SIMULATOR_SEM_PIXEL_NM), so Nion's default
            # 5 um scan field fits.
            "AP_PIXEL_SIZE": 1e-8,
            "AP_WIDTH": 1024,
            "AP_HEIGHT": 768,
            "AP_MAG": 10000.0,
            "DP_BEAM_BLANKED": "Yes",
            "DP_EXT_SCAN_CONTROL": "Off",
            "DP_EXT_SCAN_SELECT": "Ext 1",
        }
        self.commands = []

    def connect(self) -> bool:
        return True

    def get(self, param: str, default=None):
        return self.values.get(param, default)

    def set(self, param: str, value) -> bool:
        if param == "AP_WD":        # SmartSEM takes the WD in mm and returns it in m
            value = float(value) / 1000.0
        self.values[param] = value
        return True

    def execute(self, command: str) -> bool:
        self.commands.append(command)
        return True


class ZeissSEMAPI:
    """
    Wrapper for Zeiss SmartSEM Remote API via COM.
    """
    def __init__(self, prog_id: str = "CZ.EMApiCtrl.1"):
        self.prog_id = prog_id
        self.api = None

    @contextmanager
    def _com_call_context(self):
        """Ensure the calling thread is COM-initialized before using SmartSEM."""
        initialized_here = False
        if _WIN32COM_AVAILABLE:
            try:
                pythoncom.CoInitialize()
                initialized_here = True
            except Exception:
                logger.debug("pythoncom.CoInitialize failed on current thread.", exc_info=True)
        try:
            yield
        finally:
            if initialized_here:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    logger.debug("pythoncom.CoUninitialize failed on current thread.", exc_info=True)

    def connect(self) -> bool:
        """Initializes connection to the SEM."""
        if not _WIN32COM_AVAILABLE:
            logger.error("win32com not available. Zeiss API disabled.")
            return False
        try:
            with self._com_call_context():
                self.api = win32com.client.Dispatch(self.prog_id)
                ret = self.api.InitialiseRemoting()
                time.sleep(1.5)
                if ret != 0:
                    logger.error(f"SmartSEM API initialization failed with code {ret}.")
                    return False
                logger.info("SmartSEM API connected successfully.")
                return True
        except Exception as e:
            logger.error(f"Failed to connect to SmartSEM API: {e}")
            return False

    def get(self, param: str, default=None):
        """Gets a parameter value from the SEM."""
        if not self.api:
            return default
        try:
            with self._com_call_context():
                # Zeiss API returns (error_code, value)
                ret = self.api.Get(param)
                if ret[0] == 0:
                    return ret[1]
                return default
        except Exception as e:
            logger.debug(f"Zeiss Get error ({param}): {e}")
            return default

    def set(self, param: str, value) -> bool:
        """Sets a parameter value on the SEM."""
        if not self.api:
            return False
        try:
            with self._com_call_context():
                ret = self.api.Set(param, str(value))
                if isinstance(ret, tuple):
                    return ret[0] == 0
                if isinstance(ret, int):
                    return ret == 0
                return bool(ret) if ret is not None else True
        except Exception as e:
            logger.error(f"Zeiss Set error ({param}): {e}")
            return False

    def execute(self, command: str) -> bool:
        """Executes a command on the SEM."""
        if not self.api:
            return False
        try:
            with self._com_call_context():
                ret = self.api.Execute(command)
                return ret == 0
        except Exception as e:
            logger.error(f"Zeiss Execute error ({command}): {e}")
            return False
