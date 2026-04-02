import numpy as np
import threading
import queue
import time
from numba import njit, prange

@njit(parallel=True, cache=True)
def process_hits_replacement(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel, 
                           scan_Nx_incl_flyb, scan_Ny, detector_mask, out_buffer_flat):
    """
    Two-pass kernel for 'Rolling Window' (Replacement) 4D-STEM preview.
    Pass 1: Find all scan indices in this chunk and ZERO them in the global buffer.
    Pass 2: Accumulate hits from this chunk into the global buffer.
    """
    n_hits = len(toa_arr)
    
    # 1. Pass 1: Identification & Reset
    for i in range(n_hits):
        # Filter: Mask
        addr = addr_arr[i]
        dx = addr & 0xFF
        dy = (addr >> 8) & 0xFF
        if not detector_mask[dy, dx]:
            continue
            
        # Filter: Time Window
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
            idx = row * scan_Nx_incl_flyb + col
            # Zero out the pixel relative to this chunk (Last Write Wins)
            out_buffer_flat[idx] = 0
            
    # 2. Pass 2: Accumulation
    for i in range(n_hits):
        # Same filters as Pass 1
        addr = addr_arr[i]
        dx = addr & 0xFF
        dy = (addr >> 8) & 0xFF
        if not detector_mask[dy, dx]:
            continue
            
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
            idx = row * scan_Nx_incl_flyb + col
            out_buffer_flat[idx] += 1

class BFPreviewStreamProcessor:
    """
    High-performance stateful processor for 4D-STEM (Bright Field Preview) hit streams.
    
    Features:
    - Threaded Queue: Handles high-throughput AdvaSpec Data-Driven Mode without blocking.
    - Hit Accumulation: Preserves "Original File" data in-memory for per-frame retrieval.
    - Live Updates: Updates a 2D preview buffer (BF/Masked) incrementally as chunks arrive.
    - Mask API: Dynamic detector mask updates during active scans.
    """
    def __init__(self, ny, nx, flyback_nx, dwell_time, flyback_dur, mask=None):
        # Scan Geometry
        self.ny = ny
        self.nx = nx
        self.flyback_nx = flyback_nx
        self.scan_Nx_incl_flyb = nx + (1 if flyback_nx > 0 else 0)
        
        # Timing constants (nanoseconds / clock ticks)
        # Note: All math is done in raw clock ticks (1.5625ns units)
        self.dt = 1.5625e-9
        self._flyback_dur = float(flyback_dur)
        self._dwell_time = None
        self.dwell_time = dwell_time
        
        # Result Buffers
        self.buffer_flat = np.zeros(self.ny * self.scan_Nx_incl_flyb, dtype=np.uint32)
        self.raw_hits_list = [] # List to store raw acq_data chunks
        
        # Detector Mask (256x256)
        if mask is None:
            self.mask = np.ones((256, 256), dtype=np.bool_)
        else:
            self.mask = mask.astype(np.bool_)
            
        self.shutter_start = 0.0
        self.is_shutter_synced = False
        self.processed_hits = 0
        self.chunks_received = 0
        
        # Concurrency Management
        self.queue = queue.Queue()
        self.processing_thread = threading.Thread(target=self._worker, daemon=True)
        self.is_running = True
        
        # Lock for thread-safe access to results (RLock to allow recursive calls)
        self.data_lock = threading.RLock()
        
        self.processing_thread.start()

    @property
    def dwell_time(self):
        return self._dwell_time

    @dwell_time.setter
    def dwell_time(self, value):
        self._dwell_time = float(value)
        self.dt_flyback = self._flyback_dur / self.dt
        self.dt_pixel = self._dwell_time / self.dt
        self.dt_line = (self._flyback_dur + self._dwell_time * self.nx) / self.dt

    def update_timing(self, dwell_time=None, flyback_dur=None):
        if dwell_time is not None:
            self._dwell_time = float(dwell_time)
        if flyback_dur is not None:
            self._flyback_dur = float(flyback_dur)
        self.dt_flyback = self._flyback_dur / self.dt
        self.dt_pixel = self._dwell_time / self.dt
        self.dt_line = (self._flyback_dur + self._dwell_time * self.nx) / self.dt

    def set_shutter_start(self, shutter_start):
        """Manually synchronize the shutter start time (used by some hardware/simulator configs)."""
        with self.data_lock:
            self.shutter_start = float(shutter_start)
            self.is_shutter_synced = True

    def set_mask(self, mask):
        """Dynamic API to update the detector mask for BF/DF contrast."""
        if mask.shape != (256, 256):
            raise ValueError("Detector mask must be 256x256.")
        with self.data_lock:
            self.mask = mask.astype(np.bool_)

    def reset(self):
        """Clears memory lists and counters, but PRESERVES image buffer for Rolling Window effect."""
        with self.data_lock:
            # Note: self.buffer_flat is NOT cleared to allow persistent background display
            self.raw_hits_list = []
            self.is_shutter_synced = False
            self.processed_hits = 0
            self.chunks_received = 0
            # Drain queue if items remain
            while not self.queue.empty():
                try: self.queue.get_nowait(); self.queue.task_done()
                except queue.Empty: break

    def stop(self):
        """Terminates the worker thread."""
        self.is_running = False
        self.queue.put(None) # Sentinel
        self.processing_thread.join()

    def add_chunk(self, acq_data, metadata=None):
        """
        Non-blocking entry point for detector callbacks.
        Pushes data to the background worker queue.
        """
        if acq_data is not None and len(acq_data) > 0:
            self.queue.put((acq_data, metadata))

    def _worker(self):
        """Background thread pulls chunks from queue and processes them."""
        while self.is_running:
            try:
                item = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue
                
            if item is None: # Shutdown sentinel
                break
                
            acq_data, metadata = item
            try:
                # 1. Shutter Sync (Once per frame)
                if  metadata is not None:
                    # Correctly capture the hardware shutter start timestamp (detector ticks)
                    self.shutter_start = float(metadata.get('shutterStart', 0.0))
                    self.is_shutter_synced = True
                
                # 2. Raw Hit Accumulation
                with self.data_lock:
                    self.raw_hits_list.append(acq_data)
                    
                    # 3. Incremental BF Processing (Replacement Mapping)
                    process_hits_replacement(
                        acq_data['toa'], 
                        acq_data['address'], 
                        self.shutter_start, 
                        self.dt_line, 
                        self.dt_flyback, 
                        self.dt_pixel, 
                        self.scan_Nx_incl_flyb, 
                        self.ny, 
                        self.mask, 
                        self.buffer_flat
                    )
                    self.processed_hits += len(acq_data)
                    self.chunks_received += 1
            except Exception as e:
                print(f"ERROR in BFPreviewStreamProcessor Worker: {e}")
            finally:
                self.queue.task_done()

    def get_preview(self):
        """Returns the current 2D image for real-time display."""
        with self.data_lock:
            img = self.buffer_flat.reshape((self.ny, self.scan_Nx_incl_flyb)).copy()
            
        if self.flyback_nx > 0:
            # Cut off the flyback column (column 0) if it exists
            return img[:, 1:].astype(np.float32)
        return img.astype(np.float32)

    def get_frame_data(self):
        """
        Synchronized retrieval of the full data.
        Waits for the queue to drain before returning the 'Original File' plus BF extraction.
        """
        self.queue.join() # Wait for all chunk processing to finish
        
        with self.data_lock:
            # 1. Reconstruct 'Original File' (Concatenated hits)
            if len(self.raw_hits_list) > 0:
                full_hits = np.concatenate(self.raw_hits_list)
            else:
                dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
                full_hits = np.zeros(0, dtype=dtype_hits)
                
            # 2. Get Final BF Image
            img = self.get_preview()
            
        return {
            "raw_data": full_hits,
            "bf_image": img,
            "hit_count": len(full_hits)
        }
