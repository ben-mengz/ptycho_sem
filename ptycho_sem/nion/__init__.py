"""NionSwift integration adapters."""

def register_nion_detectors(instrument_host):
    from .bridge import register_nion_detectors as _register_nion_detectors

    return _register_nion_detectors(instrument_host)

__all__ = ["register_nion_detectors"]
