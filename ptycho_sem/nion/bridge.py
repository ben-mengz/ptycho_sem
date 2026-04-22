import logging
from nion.instrumentation import camera_base
from .detectors import BFPreviewDetectorDevice
# from .detectors import SEMDetectorDevice
from .settings import SEMCameraSettings
from ..core.controller import SEMController
from ..core.detector import TPX3Detector
# from ..core.detector import AnalogDetector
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
    Legacy NionSwift package hook.

    In this integrated app, BF Preview is registered by the plugin-side
    ``sem_registration`` flow. Registering another CameraHardwareSource3 here
    creates a second BFPreviewDetectorDevice instance, which causes the UI to
    update one device while live playback uses another.

    Keep this hook as a no-op so older import paths remain valid without
    duplicating hardware sources.
    """
    logger.info("Nion Bridge: skipping legacy detector registration; plugin sem_registration is authoritative.")
    return True
