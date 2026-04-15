import logging
from nion.instrumentation import camera_base
from .detectors import SEMDetectorDevice, BFPreviewDetectorDevice
from .settings import SEMCameraSettings
from ..core.controller import SEMController
from ..core.detector import AnalogDetector, TPX3Detector
from ..drivers.daq import DAQDriver
from ..drivers.tpx3 import TPX3Driver

logger = logging.getLogger(__name__)

def _make_camera_source(device, settings_id: str, base_exposure_ms: float = 100.0):
    settings = SEMCameraSettings(settings_id, base_exposure_ms=base_exposure_ms)
    settings.camera_device = device
    return camera_base.CameraHardwareSource3(
        None,
        device,
        settings,
        None,
        None,
    )

def register_nion_detectors(instrument_host):
    """
    Registers the SEM and BF Preview detectors in NionSwift.
    """
    try:
        # 1. Initialize Global Drivers
        daq_driver = DAQDriver("Dev1")
        tpx3_driver = TPX3Driver()
        
        # 2. Unified Controller (Analog or Digital depends on usage)
        # Note: We can have multiple controllers or one that handles switching
        # For simplicity, we create one for each main hardware channel
        analog_ctrl = SEMController(daq_driver, AnalogDetector(daq_driver))
        tpx3_ctrl = SEMController(daq_driver, TPX3Detector(tpx3_driver))
        
        # 3. Create Nion Adapters
        inlens_dev = SEMDetectorDevice("sem_inlens", "SEM InLens", analog_ctrl)
        se2_dev = SEMDetectorDevice("sem_se2", "SEM SE2", analog_ctrl)
        bf_preview_dev = BFPreviewDetectorDevice("bf_preview", "BF Preview", tpx3_ctrl)

        sources = [
            ("sem_inlens_source", _make_camera_source(inlens_dev, "sem_inlens")),
            ("sem_se2_source", _make_camera_source(se2_dev, "sem_se2")),
            ("bf_preview_source", _make_camera_source(bf_preview_dev, "bf_preview")),
        ]
        
        # 4. Register with NionSwift
        for source_id, source in sources:
            instrument_host.register_instrument(source_id, source)
        
        logger.info("Nion Bridge: Successfully registered SEM InLens, SE2, and BF Preview detectors.")
        return True
    except Exception as e:
        logger.error(f"Nion Bridge: Registration failed: {e}")
        return False
