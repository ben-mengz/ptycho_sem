import logging
import time
import os
from pathlib import Path

logger = logging.getLogger(__name__)
_advssdk_logger = logging.getLogger("advssdk")

try:
    from advssdk import advs
    _ADVS_AVAILABLE = True
    # Suppress noisy per-command INFO traces from the SDK while keeping warnings/errors.
    _advssdk_logger.setLevel(logging.WARNING)
except ImportError:
    # Mock for testing
    class MockDevice:
        def __init__(self): pass
        def open(self, *args): pass
        def close(self): pass
        def finalize(self): pass
        class Board:
            def getBoardIds(self): return [0]
            def powerOn(self, *args): pass
            def powerOff(self, *args): pass
        board = Board()
        class Chip:
            def refresh(self): pass
            def getThresholdIds(self): return [0]
            def setThreshold(self, *args): pass
            def getThreshold(self, *args): pass
            def selectMode(self, *args): pass
        chip = Chip()
        class Trigger:
            def selectMode(self, *args): pass
            def setShutterDuration(self, *args): pass
        trigger = Trigger()
        class Config:
            def load(self, *args): pass
        config = Config()
        class Acq:
            def setDataCallback(self, *args): pass
            def getChannelIds(self): return [0]
            def begin(self, *args): pass
            def abort(self, *args): pass
            def end(self, *args): pass
        acq = Acq()
    
    class MockAdvs:
        def Device(self): return MockDevice()
    advs = MockAdvs()
    _ADVS_AVAILABLE = False

class TPX3Driver:
    """
    Handles Timepix3 detector via Advaspec SDK.
    """
    def __init__(self):
        self.device = None
        self.board_ids = []
        self.acq_ch = None
        self._acquisition_active = False

    def _resolve_config_xml_path(self, config_xml_path: str | None) -> Path | None:
        candidates = []
        if config_xml_path:
            candidates.append(Path(config_xml_path))
        env_xml_path = os.getenv("TPX3_XML_PATH")
        if env_xml_path:
            candidates.append(Path(env_xml_path))
        candidates.extend([
            Path(r"C:\Main\Software\Python\_Projects\2024_Timepix\E10-W0128.xml"),
            Path(r"C:\Main\Software\Python\_Projects\2026_MCP-SEM_Meng\260319_test\E10-W0128.xml"),
        ])
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def initialize(self, config_xml_path: str = None, threshold_val: float = 3.5):
        """Initializes the Timepix3 hardware."""
        if self.device:
            return True
            
        try:
            self.device = advs.Device()
            self.device.open('usb:ix:0')
            self.board_ids = self.device.board.getBoardIds()
            for bid in self.board_ids:
                self.device.board.powerOn(bid)
            
            self.device.chip.refresh()

            config_xml = self._resolve_config_xml_path(config_xml_path)
            if config_xml:
                with open(config_xml, "rb") as f:
                    xml_string = f.read().decode("utf-8")
                self.device.config.load("xml", xml_string)
                logger.info(f"Loaded TPX3 config XML: {config_xml}")
            else:
                logger.warning("No TPX3 config XML found; proceeding without loading detector XML.")

            # Legacy hardware path configured this bias before thresholding.
            self.device.bias.setBias('0', 50)
            
            thresholds = self.device.chip.getThresholdIds()
            self.device.chip.setThreshold(thresholds[0], threshold_val)
            self.device.chip.getThreshold('0')
            self.device.chip.selectMode('0:tpx3-dd-toa-tot')
            self.device.trigger.selectMode('hardware-start-shutter-duration')
            
            self.acq_ch = self.device.acq.getChannelIds()[0]
            logger.info("TPX3 Detector initialized successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize TPX3: {e}")
            self.device = None
            return False

    def start_acquisition(self, duration: float, callback_func):
        """Starts hardware-triggered acquisition."""
        if not self.device: return False
        
        try:
            self.device.trigger.setShutterDuration(duration)
            self.device.acq.setDataCallback(self.acq_ch, callback_func)
            self.device.acq.begin(self.acq_ch)
            self._acquisition_active = True
            return True
        except Exception as e:
            logger.error(f"Failed to start TPX3 acquisition: {e}")
            return False

    def end_acquisition(self):
        """End the current acquisition while keeping the detector handle open."""
        if not self.device or self.acq_ch is None or not self._acquisition_active:
            return
        try:
            self.device.acq.abort(self.acq_ch)
        except Exception:
            pass
        try:
            self.device.acq.end(self.acq_ch)
        except Exception:
            pass
        finally:
            self._acquisition_active = False

    def stop_acquisition(self):
        """Stops the detector and cleans up boards."""
        if not self.device: return
        
        try:
            self.end_acquisition()
            for bid in reversed(self.board_ids):
                self.device.board.powerOff(bid)
            self.device.close()
            self.device.finalize()
            self.device = None
            self.board_ids = []
            self.acq_ch = None
            self._acquisition_active = False
            logger.info("TPX3 Detector finalized.")
        except Exception as e:
            logger.error(f"Error closing TPX3: {e}")
