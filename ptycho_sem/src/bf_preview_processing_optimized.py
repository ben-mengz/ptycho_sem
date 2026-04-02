import os
import numpy as np
import pickle
import h5py
import time
import sys
import gc
from numba import njit, prange

@njit(parallel=True, cache=True)
def get_row_indices_kernel(toa_arr, dt_dstart, dt_line, scan_Ny):
    """
    Parallel kernel to pre-calculate row indices for all hits.
    """
    n_hits = len(toa_arr)
    row_indices = np.full(n_hits, -1, dtype=np.int32)
    for i in prange(n_hits):
        t_rel = float(toa_arr[i]) - dt_dstart
        if t_rel >= 0:
            row = int(t_rel // dt_line)
            if row < scan_Ny:
                row_indices[i] = row
    return row_indices

@njit(cache=True)
def partition_hits_by_row(row_indices, scan_Ny):
    """
    Partitions hit indices into buckets based on their scan row.
    Returns:
        partitioned_indices: hit indices grouped by row
        offsets: start/end index in partitioned_indices for each row
    """
    n_hits = len(row_indices)
    counts = np.zeros(scan_Ny, dtype=np.uint32)
    
    # Count hits per row
    valid_count = 0
    for i in range(n_hits):
        r = row_indices[i]
        if r >= 0:
            counts[r] += 1
            valid_count += 1
            
    # Calculate offsets
    offsets = np.zeros(scan_Ny + 1, dtype=np.uint32)
    for i in range(scan_Ny):
        offsets[i+1] = offsets[i] + counts[i]
        
    # Reorder hit indices into rows
    partitioned_indices = np.zeros(valid_count, dtype=np.uint32)
    current_pos = offsets[:-1].copy()
    for i in range(n_hits):
        r = row_indices[i]
        if r >= 0:
            partitioned_indices[current_pos[r]] = i
            current_pos[r] += 1
            
    return partitioned_indices, offsets

@njit(parallel=True, cache=True)
def accumulate_hits_parallel_kernel(partitioned_indices, offsets, toa_arr, addr_arr, data4d_flat, 
                                scan_Nx_incl_flyb, dt_dstart, dt_line, dt_flyback, dt_pixel):
    """
    Thread-safe parallel accumulation. Each thread handles a subset of scan rows.
    """
    scan_Ny = len(offsets) - 1
    img_ny, img_nx = 256, 256
    
    # Parallel loop over scan rows
    for row in prange(scan_Ny):
        start_idx = offsets[row]
        end_idx = offsets[row + 1]
        
        # Process all hits belonging to this specific row
        for i in range(start_idx, end_idx):
            hit_idx = partitioned_indices[i]
            toa = toa_arr[hit_idx]
            addr = addr_arr[hit_idx]
            
            # Row index is already known, but we need the column within the line
            t_rel = float(toa) - dt_dstart
            t_in_line = t_rel % dt_line
            
            if t_in_line < dt_flyback:
                col = 0
            else:
                col = 1 + int((t_in_line - dt_flyback) // dt_pixel)
                
            if col >= scan_Nx_incl_flyb:
                continue
                
            det_y = int(addr // img_nx)
            det_x = int(addr % img_nx)
            
            # Fixed coordinate: row, col, det_y, det_x
            idx = (row * scan_Nx_incl_flyb * img_ny * img_nx + 
                   col * img_ny * img_nx + 
                   det_y * img_nx + 
                   det_x)
            
            # Fully thread-safe because each 'row' is unique to one thread
            data4d_flat[idx] += 1

def load_parameters(param_path):
    with open(param_path, "rb") as f:
        return pickle.load(f)

def save_parameters_to_txt(params, txt_path):
    with open(txt_path, "w", encoding="utf-8") as f:
        for key, value in params.items():
            if isinstance(value, np.ndarray) and value.size > 100:
                f.write(f"{key}: [numpy array, size={value.size}]\n")
            else:
                f.write(f"{key}: {value}\n")

def process_bf_preview_optimized(data_path, param_path, output_h5_path, output_txt_path=None, chunk_size=50_000_000):
    """
    OPTIMIZED VERSION:
    - Chunked reading to keep memory < 10GB.
    - Numba JIT kernel to skip sorting and intermediate arrays.
    - Direct accumulation into the result array.
    """
    start_time = time.time()
    
    # 1. Load Parameters
    print(f"Loading parameters: {param_path}")
    params = load_parameters(param_path)
    if output_txt_path:
        save_parameters_to_txt(params, output_txt_path)

    scan_Nx = params['scan_Nx']
    scan_Ny = params['scan_Ny']
    flyback_Nx = params.get('flyback_Nx', 0)
    shutterStart = params['shutterStart']
    
    dt = 1.5625e-9 
    t_pixel = float(params["dwell_time"])
    t_flyback = float(params.get('flyback_Nx_duration', 0))
    t_line = t_flyback + t_pixel * scan_Nx
    
    # Constants for the kernel
    dt_dstart = float(shutterStart) # In ticks
    dt_line = t_line / dt
    dt_flyback = t_flyback / dt
    dt_pixel = t_pixel / dt
    
    scan_Nx_incl_flyb = scan_Nx + (1 if flyback_Nx > 0 else 0)
    
    # 2. Pre-allocate Result Array (approx 3GB for 150x150x256x256 uint16)
    print("Allocating memory for 4D array...")
    data4d_shape = (scan_Ny, scan_Nx_incl_flyb, 256, 256)
    total_elements = np.prod(np.array(data4d_shape, dtype=np.int64))
    data4d_flat = np.zeros(total_elements, dtype=np.uint16)
    
    # 3. Process File in Chunks
    file_size = os.path.getsize(data_path)
    dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
    bytes_per_hit = dtype_hits.itemsize # 16 bytes
    total_hits = file_size // bytes_per_hit
    
    print(f"Total hits to process: {total_hits:,}")
    print(f"Processing in chunks of {chunk_size:,} hits...")

    # Pre-compile the parallel kernels with a small mock dataset
    _mock_toa = np.array([0], dtype=np.uint64)
    _mock_rows = get_row_indices_kernel(_mock_toa, dt_dstart, dt_line, scan_Ny)
    _mock_p_idx, _mock_offsets = partition_hits_by_row(_mock_rows, scan_Ny)
    _mock_addr = np.array([0], dtype=np.uint32)
    _mock_data = np.zeros(1, dtype=np.uint16)
    accumulate_hits_parallel_kernel(_mock_p_idx, _mock_offsets, _mock_toa, _mock_addr, _mock_data, scan_Nx_incl_flyb, dt_dstart, dt_line, dt_flyback, dt_pixel)

    with open(data_path, 'rb') as f:
        processed_hits = 0
        while processed_hits < total_hits:
            # Read chunk
            hits_chunk = np.fromfile(f, dtype=dtype_hits, count=chunk_size)
            if len(hits_chunk) == 0:
                break
                
            # 1. Parallel calculate row indices
            row_indices = get_row_indices_kernel(hits_chunk['toa'], dt_dstart, dt_line, scan_Ny)
            
            # 2. Partition hits by row (Counting Sort logic)
            partitioned_indices, offsets = partition_hits_by_row(row_indices, scan_Ny)
            
            # 3. Parallel Accumulate (Thread-Safe)
            accumulate_hits_parallel_kernel(
                partitioned_indices,
                offsets,
                hits_chunk['toa'], 
                hits_chunk['address'], 
                data4d_flat,
                scan_Nx_incl_flyb,
                dt_dstart, dt_line, dt_flyback, dt_pixel
            )
            
            processed_hits += len(hits_chunk)
            print(f"Progress: {processed_hits/total_hits*100:.1f}% ({processed_hits:,} / {total_hits:,})")

    # 4. Reshape and Finalize
    data4d = data4d_flat.reshape(data4d_shape)
    
    if flyback_Nx > 0:
        data4d = data4d[:, 1:, :, :]
        print(f"Removed flyback. Final shape: {data4d.shape}")

    # 5. Pre-generate sums
    print("Generating sum images...")
    data4d_sum_scan = np.sum(data4d, axis=(2, 3))
    data4d_sum_det = np.sum(data4d, axis=(0, 1))

    # 6. Save to HDF5
    print(f"Saving to HDF5: {output_h5_path}")
    import hdf5plugin
    with h5py.File(output_h5_path, 'w') as hdf:
        # Use multi-threaded Blosc/LZ4 compression
        hdf.create_dataset(
            'data4d', 
            data=data4d, 
            **hdf5plugin.Blosc(cname='lz4', clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE)
        )
        hdf.create_dataset('data4d_sum_scan', data=data4d_sum_scan)
        hdf.create_dataset('data4d_sum_det', data=data4d_sum_det)
        
        for key, value in params.items():
            if isinstance(value, (int, float, str, bool)):
                hdf.attrs[key] = value

    # --- Memory Cleanup ---
    print("Reclaiming memory...")
    del data4d
    gc.collect()

    total_time = time.time() - start_time
    peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    
    import sys
    if sys.platform == 'darwin':
        peak_mem_gb = peak_mem / (1024**3)
    else:
        peak_mem_gb = peak_mem / (1024**2)

    print(f"--- OPTIMIZED Processing Successful! ---")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Peak Memory Usage: {peak_mem_gb:.2f} GB (High Water Mark)")
    print(f"Output file path: {output_h5_path}")
    
    return output_h5_path, params

if __name__ == "__main__":
    if len(sys.argv) >= 4:
        data_p = sys.argv[1]
        param_p = sys.argv[2]
        out_h5 = sys.argv[3]
        out_txt = out_h5.replace('.h5', '_optimized_parameters.txt')
        process_bf_preview_optimized(data_p, param_p, out_h5, out_txt)
