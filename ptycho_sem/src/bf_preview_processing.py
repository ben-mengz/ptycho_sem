import os
import numpy as np
import pickle
import h5py
import time
import resource
import sys
import gc

def load_parameters(param_path):
    """
    Load parameters from a pickle file.
    """
    with open(param_path, "rb") as f:
        params = pickle.load(f)
    return params

def save_parameters_to_txt(params, txt_path):
    """
    Save the parameters dictionary to a human-readable text file.
    """
    with open(txt_path, "w", encoding="utf-8") as f:
        for key, value in params.items():
            # Simple handling to avoid writing huge numpy arrays to text
            if isinstance(value, np.ndarray) and value.size > 100:
                f.write(f"{key}: [numpy array, size={value.size}, shape={value.shape}]\n")
            else:
                f.write(f"{key}: {value}\n")

def process_bf_preview_raw_data(data_path, param_path, output_h5_path, output_txt_path=None):
    """
    Main processing function: Load raw data and parameters, perform 4D STEM conversion, and save results.
    """
    start_time = time.time()
    
    # 1. Load parameters
    if not os.path.exists(param_path):
        raise FileNotFoundError(f"Parameter file not found: {param_path}")
    
    print(f"Loading parameters: {param_path}")
    params = load_parameters(param_path)
    
    # Save parameters to text file if path is provided
    if output_txt_path:
        print(f"Saving parameters to text file: {output_txt_path}")
        save_parameters_to_txt(params, output_txt_path)

    # 2. Fast load raw data (hits)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Raw data file not found: {data_path}")
        
    print(f"Loading raw data: {data_path}")
    # Raw data is 128 bit (16 byte) packets: 32 bit address, 32 bit tot, 64 bit toa
    dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
    hits = np.fromfile(data_path, dtype=dtype_hits)
    print(f"Read {len(hits):,} hits from file")

    # 3. Sort by toa
    print("Sorting by ToA (using stable radix-style sort)...")
    sort_indices = np.argsort(hits['toa'], kind='stable')
    ToA_sorted = hits['toa'][sort_indices]
    address_sorted = hits['address'][sort_indices]

    # 4. Scan geometry parameters
    scan_Nx = params['scan_Nx']
    scan_Ny = params['scan_Ny']
    flyback_Nx = params.get('flyback_Nx', 0)
    
    dt = 1.5625e-9  # Clock period (Timepix3 base resolution)
    t_pixel = float(params["dwell_time"])
    t_flyback = float(params.get('flyback_Nx_duration', 0))
    t_line = t_flyback + t_pixel * scan_Nx
    shutterStart = params['shutterStart']
    t_dstart = shutterStart * dt

    # 5. Construct time matrix for scan pixels (Fully vectorized)
    print("Building pixel time windows...")
    # Include flyback as an extra "scan column"
    scan_Nx_incl_flyb = scan_Nx + (1 if flyback_Nx > 0 else 0)
    N_pixel_incl_flyb = scan_Ny * scan_Nx_incl_flyb

    dt_dstart = t_dstart / dt
    dt_pixel = t_pixel / dt
    dt_flyback = t_flyback / dt
    dt_line = t_line / dt

    # Create row and column index matrices
    rows = np.arange(scan_Ny, dtype=np.float64)[:, None]
    cols = np.arange(scan_Nx_incl_flyb, dtype=np.float64)[None, :]

    # Calculate pixel start times
    if flyback_Nx > 0:
        # Column 0 is assigned for flyback time
        dt_pstart = np.where(
            cols == 0,
            dt_dstart + rows * dt_line,
            dt_dstart + dt_flyback + rows * dt_line + (cols - 1) * dt_pixel
        )
        dt_pixel_matrix = np.full((scan_Ny, scan_Nx_incl_flyb), dt_pixel)
        dt_pixel_matrix[:, 0] = dt_flyback
    else:
        dt_pstart = dt_dstart + rows * dt_line + cols * dt_pixel
        dt_pixel_matrix = np.full((scan_Ny, scan_Nx_incl_flyb), dt_pixel)

    dt_pend = dt_pstart + dt_pixel_matrix

    # Flatten for searchsorted lookup
    scan_pixel_dt_flat_end = dt_pend.reshape(-1)

    # 6. Use searchsorted for fast assignment of hits to pixel indices
    print("Assigning hits to scan pixels...")
    pixel_indices = np.searchsorted(scan_pixel_dt_flat_end, ToA_sorted, side='right')
    valid = (pixel_indices >= 0) & (pixel_indices < N_pixel_incl_flyb)
    
    # 7. Build 4D STEM array (Use bincount for significant accumulation speedup)
    print("Building 4D array...")
    data4d_imgNy, data4d_imgNx = 256, 256
    data4d_shape = (scan_Ny, scan_Nx_incl_flyb, data4d_imgNy, data4d_imgNx)
    
    # Get detector 2D coordinates
    det_y, det_x = np.unravel_index(address_sorted[valid], (data4d_imgNy, data4d_imgNx))
    # Get scan 2D coordinates
    scan_y, scan_x = np.unravel_index(pixel_indices[valid], (scan_Ny, scan_Nx_incl_flyb))
    
    # Calculate 1D flattened indices for bincount
    flat_idx = np.ravel_multi_index(
        (scan_y.astype(np.int64), scan_x.astype(np.int64), det_y.astype(np.int64), det_x.astype(np.int64)),
        data4d_shape
    )
    
    # Accumulate and reshape back to 4D
    counts = np.bincount(flat_idx, minlength=int(np.prod(data4d_shape)))
    data4d = counts.reshape(data4d_shape).astype(np.uint16)
    
    # 8. Remove extra flyback pixels, keep pure scan area
    if flyback_Nx > 0:
        data4d = data4d[:, 1:, :, :]
        print(f"Removed flyback pixels. Final data shape: {data4d.shape}")

    # 9. Pre-generate sum images for previewing
    print("Calculating sum images...")
    data4d_sum_scan = np.sum(data4d, axis=(2, 3))
    data4d_sum_det = np.sum(data4d, axis=(0, 1))

    # 10. Write to HDF5 file
    print(f"Saving results to HDF5: {output_h5_path}")
    with h5py.File(output_h5_path, 'w') as hdf:
        # Store datasets
        hdf.create_dataset('data4d', data=data4d, compression="gzip", chunks=True)
        hdf.create_dataset('data4d_sum_scan', data=data4d_sum_scan)
        hdf.create_dataset('data4d_sum_det', data=data4d_sum_det)
        
        # Save parameters (params) as attributes (Metadata) for easy viewing
        for key, value in params.items():
            try:
                if isinstance(value, (int, float, str, bool)):
                    hdf.attrs[key] = value
                elif isinstance(value, np.ndarray):
                    # Larger arrays can be stored as datasets
                    hdf.create_dataset(f'metadata/{key}', data=value)
            except Exception as e:
                print(f"Warning: Could not write metadata {key}: {e}")

    # --- Memory Cleanup ---
    print("Reclaiming memory...")
    # Get memory before cleanup for internal logging if needed
    del data4d
    # The variables 'toa', 'x', 'y' are not directly defined in this scope
    # 'ToA_sorted' and 'address_sorted' are the large arrays from hits
    if 'ToA_sorted' in locals(): del ToA_sorted
    if 'address_sorted' in locals(): del address_sorted
    gc.collect()

    total_time = time.time() - start_time
    peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Mac, maxrss is in bytes. On Linux, it's usually in kilobytes (but Python's resource.RUSAGE_SELF usually returns KB on Linux, bytes on Mac).
    # Mac check: 
    import sys
    if sys.platform == 'darwin':
        peak_mem_gb = peak_mem / (1024**3)
    else:
        peak_mem_gb = peak_mem / (1024**2) # assuming Linux KB

    print(f"--- Processing Successful! ---")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Peak Memory Usage: {peak_mem_gb:.2f} GB (High Water Mark)")
    print(f"Output file path: {output_h5_path}")
    
    return output_h5_path, params

if __name__ == "__main__":
    # This part of the script can be run directly from the command line for testing
    # python bf_preview_processing.py <data_path> <param_path> <output_h5_path>
    import sys
    if len(sys.argv) >= 4:
        data_p = sys.argv[1]
        param_p = sys.argv[2]
        out_h5 = sys.argv[3]
        out_txt = out_h5.replace('.h5', '_parameters.txt')
        process_bf_preview_raw_data(data_p, param_p, out_h5, out_txt)
