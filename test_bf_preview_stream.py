import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "ptycho_sem")))

from src import SEMController

def test_bf_preview_stream():
    print("Testing BF Preview Stream Processor (Simulator Mode)...")
    
    # 1. Initialize Controller (will fallback to simulator)
    ctrl = SEMController()
    ctrl.connect_sem()
    
    # 2. Setup Scan
    ny, nx = 150, 150
    ctrl.setup_scan(ny=ny, nx=nx)
    
    # 3. Acquire Preview/Data (First Scan)
    print(f"Starting acquisition for {ny}x{nx} scan...")
    # This calls acquire_bf_preview which now returns a dict via the simulator alignment
    result = ctrl.acquire_bf_preview(ny=ny, nx=nx, keep_alive=True)
    
    if isinstance(result, dict):
        print("Success: Received dictionary from acquire_ptycho_preview.")
        bf_image = result.get('bf_image')
        raw_data = result.get('raw_data')
        
        print(f"BF Image Shape: {bf_image.shape if bf_image is not None else 'None'}")
        print(f"Raw Hits Count: {len(raw_data) if raw_data is not None else 'None'}")
        
        if bf_image is not None and bf_image.shape == (ny, nx):
            print("BF Image dimensions correct.")
        if raw_data is not None and len(raw_data) > 0:
            print("Raw hits accumulated correctly.")
            print(f"Sample Hit: {raw_data[0]}")
    
    # 4. Test Persistence (Rolling Window)
    print("\n--- Testing Rolling Window (Scan #2) ---")
    result2 = ctrl.acquire_bf_preview(ny=ny, nx=nx, keep_alive=True)
    if isinstance(result2, dict):
        print("Success: Second scan completed.")
        bf_image2 = result2.get('bf_image')
        print(f"BF Image 2 Shape: {bf_image2.shape}")
        
    # 5. Test Manual Stop
    print("\n--- Testing Manual Stop ---")
    ctrl.stop_epix_streaming()
    if ctrl.device is None:
        print("Success: Hardware handles released.")
    else:
        print("ERROR: Hardware handles still active after stop_epix_streaming.")

if __name__ == "__main__":
    test_bf_preview_stream()
