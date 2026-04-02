import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from hardware.sem.ptycho_camera_device import PtychoCameraDevice
    print("✓ PtychoCameraDevice imported successfully.")
    
    # 1. Instantiate (will use Simulator if hardware not found)
    ptycho = PtychoCameraDevice()
    
    # 2. Test standard acquisition (No Mask, No Save)
    print("\nTesting standard BF acquisition (No Save)...")
    ptycho.save_raw_data = False
    ptycho.mask_type = "None"
    frame = ptycho.acquire_image()
    print(f"✓ BF Preview shape: {frame['data'].shape}")
    
    # 3. Test Masked acquisition
    print("\nTesting Masked acquisition (Circle)...")
    ptycho.mask_type = "Circle"
    ptycho.mask_radius = 40
    frame_masked = ptycho.acquire_image()
    print(f"✓ Masked Preview shape: {frame_masked['data'].shape}")
    
    print("\n--- Verification Complete ---")
    
except Exception as e:
    print(f"✗ Verification Failed: {e}")
    import traceback
    traceback.print_exc()
