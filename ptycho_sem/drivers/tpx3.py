import logging
import time

logger = logging.getLogger(__name__)

try:
    from advssdk import advs
    _ADVS_AVAILABLE = True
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
            
            if config_xml_path:
                with open(config_xml_path, "rb") as f:
                    xml_string = f.read().decode("utf-8")
                self.device.config.load("xml", xml_string)
            
            thresholds = self.device.chip.getThresholdIds()
            self.device.chip.setThreshold(thresholds[0], threshold_val)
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
            return True
        except Exception as e:
            logger.error(f"Failed to start TPX3 acquisition: {e}")
            return False

    def stop_acquisition(self):
        """Stops the detector and cleans up boards."""
        if not self.device: return
        
        try:
            # Note: acq.abort/end might be handled by cleanup 
            # if we want to reuse handles.
            for bid in reversed(self.board_ids):
                self.device.board.powerOff(bid)
            self.device.close()
            self.device.finalize()
            self.device = None
            self.board_ids = []
            self.acq_ch = None
            logger.info("TPX3 Detector finalized.")
        except Exception as e:
            logger.error(f"Error closing TPX3: {e}")
