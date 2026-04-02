"""
BF Preview SEM Package
Exposes core SEM control and data processing APIs.
"""

from .scan_engine import SEMController
from .bf_preview_processing_optimized import process_bf_preview_optimized as process_bf_preview

try:
    from .nion_bridge import register_nion_detectors
    _has_nion_bridge = True
except ImportError:
    _has_nion_bridge = False

__all__ = ["SEMController", "process_bf_preview"]
if _has_nion_bridge:
    __all__.append("register_nion_detectors")
