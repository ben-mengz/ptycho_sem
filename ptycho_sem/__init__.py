"""
Ptycho-SEM Package
==================
Unified control for Zeiss SEM and 4D-STEM acquisition.
"""

from .core.controller import SEMController
from .core.simulator import SEMSimulator
from .core.scan import ScanConfig, ScanModel
from .core.detector import AnalogDetector, SimulatedTPX3Detector, TPX3Detector
from .drivers.daq import DAQDriver
from .drivers.zeiss import ZeissSEMAPI
from .drivers.tpx3 import TPX3Driver

__version__ = "1.0.0"
__all__ = [
    "SEMController",
    "SEMSimulator",
    "ScanConfig",
    "ScanModel",
    "AnalogDetector",
    "SimulatedTPX3Detector",
    "TPX3Detector",
    "DAQDriver",
    "ZeissSEMAPI",
    "TPX3Driver"
]
