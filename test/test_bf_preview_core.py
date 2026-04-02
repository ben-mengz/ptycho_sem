import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import SEMController

def test_ptycho_core():
    print("Starting Ptycho Core (Backend) Test...")
    
    # 1. Initialize Controller (Sim mode)
    ctrl = SEMController()
    print("✓ SEMController initialized.")
    
    # 2. Test acquire_ptycho_preview (BF)
    print("\nTesting acquire_ptycho_preview (Pure BF)...")
    ctrl.save_raw_data = False
    img = ctrl.acquire_ptycho_preview(ny=64, nx=64, mask=None)
    print(f"✓ BF Preview shape: {img.shape}")
    assert img.shape == (64, 64)
    print(f"✓ BF Preview Mean: {np.mean(img):.2f}")
    
    # 3. Test with Mask
    print("\nTesting acquire_ptycho_preview (Masked)...")
    mask = np.zeros((256, 256), dtype=bool)
    mask[100:156, 100:156] = True # Small square mask
    img_masked = ctrl.acquire_ptycho_preview(ny=64, nx=64, mask=mask)
    print(f"✓ Masked Preview shape: {img_masked.shape}")
    assert img_masked.shape == (64, 64)
    
    print("\n--- Core Backend Test Complete ---")

if __name__ == "__main__":
    try:
        test_ptycho_core()
    except Exception as e:
        print(f"✗ Core Test Failed: {e}")
        import traceback
        traceback.print_exc()
