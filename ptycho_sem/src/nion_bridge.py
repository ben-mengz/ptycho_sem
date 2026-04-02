"""
NionSwift Bridge for Ptychography SEM
Provides a simple interface to register detectors in NionSwift's instrumentation host.
"""

import logging
from . import scan_engine
from hardware.sem.sem_camera_device import SEMCameraDevice
from hardware.sem.bf_preview_camera_device import BFPreviewCameraDevice

logger = logging.getLogger(__name__)

def register_nion_detectors(instrument_host):
    """
    Registers the SEM InLens and SE2 detector sources in a NionSwift host.
    This replaces dozens of lines of redundant setup in the NionSwift plugin.
    """
    try:
        from nion.instrumentation import CameraHardwareSource2
        
        # 1. Instantiate Devices (Backend is the same unified SEMController)
        inlens_dev = SEMCameraDevice("sem_inlens", 0, "SEM InLens")
        se2_dev = SEMCameraDevice("sem_se2", 1, "SEM SE2")
        bf_preview_dev = BFPreviewCameraDevice()
        
        # 2. Register with NionSwift
        instrument_host.register_instrument("sem_inlens_source", CameraHardwareSource2.CameraHardwareSource(inlens_dev))
        instrument_host.register_instrument("sem_se2_source", CameraHardwareSource2.CameraHardwareSource(se2_dev))
        instrument_host.register_instrument("bf_preview_source", CameraHardwareSource2.CameraHardwareSource(bf_preview_dev))
        
        logger.info("Nion Bridge: Successfully registered SEM InLens, SE2, and BF Preview detectors.")
        return True
    except ImportError:
        logger.error("Nion Bridge: nion.instrumentation not found. Cannot register detectors.")
        return False
    except Exception as e:
        logger.error(f"Nion Bridge: Registration failed: {e}")
        return False
