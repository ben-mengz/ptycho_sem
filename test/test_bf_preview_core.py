import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ptycho_sem import SEMController

def test_ptycho_core():
    ctrl = SEMController()

    img = ctrl.acquire_ptycho_preview(ny=64, nx=64, mask=None)
    assert img.shape == (64, 64)
    assert np.isfinite(img).all()

    mask = np.zeros((256, 256), dtype=bool)
    mask[100:156, 100:156] = True
    img_masked = ctrl.acquire_ptycho_preview(ny=64, nx=64, mask=mask)
    assert img_masked.shape == (64, 64)
    assert np.isfinite(img_masked).all()

if __name__ == "__main__":
    try:
        test_ptycho_core()
    except Exception as e:
        print(f"✗ Core Test Failed: {e}")
        import traceback
        traceback.print_exc()
