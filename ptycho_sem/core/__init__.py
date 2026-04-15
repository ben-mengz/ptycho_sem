"""Core scan, controller, detector, and stream-processing components."""

from .controller import SEMController
from .detector import AnalogDetector, BaseDetector, DetectorResult, SimulatedTPX3Detector, TPX3Detector
from .fourd import acquire_4d_stem_from_detector, hits_to_4d, simulate_4d_stem, simulate_tpx3_hits
from .scan import ScanConfig, ScanModel
from .simulator import SEMSimulator
from .stream import BFPreviewStreamProcessor

__all__ = [
    "SEMController",
    "AnalogDetector",
    "BaseDetector",
    "DetectorResult",
    "SimulatedTPX3Detector",
    "TPX3Detector",
    "acquire_4d_stem_from_detector",
    "hits_to_4d",
    "simulate_4d_stem",
    "simulate_tpx3_hits",
    "ScanConfig",
    "ScanModel",
    "SEMSimulator",
    "BFPreviewStreamProcessor",
]
