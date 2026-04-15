import os
import numpy as np
import pickle
import time
import sys
from numba import njit, prange

@njit(parallel=True)
def calculate_pixel_indices_masked(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel, 
                                   scan_Nx_incl_flyb, scan_Ny, detector_mask):
    """
    Ultra-fast calculation of pixel indices with a 256x256 detector mask.
    Uses bitwise operations for maximum performance.
    """
    n_hits = len(toa_arr)
    indices = np.full(n_hits, -1, dtype=np.int32)
    
    for i in prange(n_hits):
        # 1. Check Mask first (Fastest)
        addr = addr_arr[i]
        dx = addr & 0xFF        # det_x = addr % 256
        dy = (addr >> 8) & 0xFF # det_y = addr // 256
        
        if not detector_mask[dy, dx]:
            continue
            
        # 2. Timing logic
        t_rel = float(toa_arr[i]) - dt_dstart
        if t_rel < 0: continue
        
        row = int(t_rel // dt_line)
        if row >= scan_Ny: continue
        
        t_in_line = t_rel % dt_line
        if t_in_line < dt_flyback:
            col = 0
        else:
            col = 1 + int((t_in_line - dt_flyback) // dt_pixel)
            
        if col < scan_Nx_incl_flyb:
            indices[i] = row * scan_Nx_incl_flyb + col
            
    return indices

@njit(parallel=True)
def calculate_pixel_indices_fast(toa_arr, dt_dstart, dt_line, dt_flyback, dt_pixel, 
                                scan_Nx_incl_flyb, scan_Ny):
    """Fallback without mask for maximum raw speed (skips reading address)."""
    n_hits = len(toa_arr)
    indices = np.full(n_hits, -1, dtype=np.int32)
    for i in prange(n_hits):
        t_rel = float(toa_arr[i]) - dt_dstart
        if t_rel < 0: continue
        row = int(t_rel // dt_line)
        if row >= scan_Ny: continue
        t_in_line = t_rel % dt_line
        if t_in_line < dt_flyback:
            col = 0
        else:
            col = 1 + int((t_in_line - dt_flyback) // dt_pixel)
        if col < scan_Nx_incl_flyb:
            indices[i] = row * scan_Nx_incl_flyb + col
    return indices

def extract_bf_image(data_path, param_path, output_path=None, mask=None):
    """
    Fastest way to extract a BF image from .advs data, with optional detector mask.
    mask: np.ndarray (256, 256) of bool or uint8
    """
    start_time = time.time()
    
    # 1. Load Params
    with open(param_path, "rb") as f:
        params = pickle.load(f)
        
    scan_Nx = params['scan_Nx']
    scan_Ny = params['scan_Ny']
    flyback_Nx = params.get('flyback_Nx', 0)
    shutterStart = params['shutterStart']
    dwell_time = float(params["dwell_time"])
    flyback_dur = float(params.get('flyback_Nx_duration', 0))
    
    dt = 1.5625e-9
    dt_dstart = float(shutterStart)
    dt_line = (flyback_dur + dwell_time * scan_Nx) / dt
    dt_flyback = flyback_dur / dt
    dt_pixel = dwell_time / dt
    scan_Nx_incl_flyb = scan_Nx + (1 if flyback_Nx > 0 else 0)
    
    # 2. Prepare Results
    bf_image_flat = np.zeros(scan_Ny * scan_Nx_incl_flyb, dtype=np.uint32)
    
    # Pre-process mask
    use_mask = False
    if mask is not None:
        if mask.shape != (256, 256):
            raise ValueError("Mask must be a 256x256 matrix.")
        use_mask = True
        detector_mask = mask.astype(np.bool_)
    
    # 3. Process File
    file_size = os.path.getsize(data_path)
    dtype_hits = np.dtype([('address', '<u4'), ('ToT', '<u4'), ('ToA', '<u8')])
    total_hits = file_size // 16
    chunk_size = 100_000_000
    
    msg = f"Extracting Masked BF" if use_mask else "Extracting Pure BF"
    print(f"{msg} from {total_hits:,} hits...")
    
    with open(data_path, 'rb') as f:
        processed = 0
        while processed < total_hits:
            chunk = np.fromfile(f, dtype=dtype_hits, count=chunk_size)
            if len(chunk) == 0: break
            
            if use_mask:
                # Use Masked Kernel
                indices = calculate_pixel_indices_masked(
                    chunk['ToA'], chunk['address'], dt_dstart, dt_line, dt_flyback, dt_pixel, 
                    scan_Nx_incl_flyb, scan_Ny, detector_mask
                )
            else:
                # Optimized Pure BF Kernel
                indices = calculate_pixel_indices_fast(
                    chunk['ToA'], dt_dstart, dt_line, dt_flyback, dt_pixel, 
                    scan_Nx_incl_flyb, scan_Ny
                )
            
            valid_mask = indices >= 0
            valid_indices = indices[valid_mask]
            counts = np.bincount(valid_indices, minlength=len(bf_image_flat))
            bf_image_flat += counts.astype(np.uint32)
            
            processed += len(chunk)
            print(f" Progress: {processed/total_hits*100:.1f}%")

    bf_image = bf_image_flat.reshape((scan_Ny, scan_Nx_incl_flyb))
    if flyback_Nx > 0:
        bf_image = bf_image[:, 1:]
    
    if output_path is None:
        output_path = data_path.replace('.advs', '_masked_bf.npy') if use_mask else data_path.replace('.advs', '_bf_image.npy')
    
    np.save(output_path, bf_image.astype(np.float32))
    
    try:
        import matplotlib.pyplot as plt
        plt.imsave(output_path.replace('.npy', '.png'), bf_image, cmap='magma')
    except: pass
    
    end_time = time.time()
    print(f"--- Extraction Complete ---")
    print(f"Time Taken: {end_time - start_time:.2f} seconds")
    return bf_image

if __name__ == "__main__":
    if len(sys.argv) >= 3:
        extract_bf_image(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python fast_bf_extraction.py <data.advs> <params.pkl>")
