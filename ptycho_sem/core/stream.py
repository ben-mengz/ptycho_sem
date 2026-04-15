import numpy as np
import threading
import queue
import logging
import time

logger = logging.getLogger(__name__)

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def process_hits_kernel(hits_address, hits_toa, img_buffer, touched_pixels, detector_mask,
                           ny, nx, flyback_nx, dwell_time, flyback_dur, shutter_start_ns):
        """
        Fast Numba kernel to update a rolling BF preview buffer.
        """
        dt_ns = 1.5625 # TPX3 resolution
        t_line_ns = (flyback_dur + dwell_time * nx) * 1e9
        t_pixel_ns = dwell_time * 1e9
        t_flyback_ns = flyback_dur * 1e9
        
        for i in range(len(hits_address)):
            addr = hits_address[i]
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            toa_ns = hits_toa[i] * dt_ns
            t_rel = toa_ns - shutter_start_ns
            
            if t_rel < 0: continue
            
            row = int(t_rel // t_line_ns)
            if row >= ny: continue
            
            t_in_line = t_rel % t_line_ns
            if t_in_line < t_flyback_ns:
                col_raw = 0 # Flyback pixel
            else:
                col_raw = 1 + int((t_in_line - t_flyback_ns) // t_pixel_ns)
                
            if col_raw >= (nx + flyback_nx): continue
            
            # Map to 2D image (skipping flyback in final view)
            if col_raw >= 1:
                col = col_raw - 1
                idx = row * nx + col
                if not touched_pixels[idx]:
                    img_buffer[row, col] = 0
                    touched_pixels[idx] = True
                img_buffer[row, col] += 1
else:
    def process_hits_kernel(hits_address, hits_toa, img_buffer, touched_pixels, detector_mask,
                           ny, nx, flyback_nx, dwell_time, flyback_dur, shutter_start_ns):
        dt_ns = 1.5625
        t_line_ns = (flyback_dur + dwell_time * nx) * 1e9
        t_pixel_ns = dwell_time * 1e9
        t_flyback_ns = flyback_dur * 1e9

        for i, toa in enumerate(hits_toa):
            addr = int(hits_address[i])
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            toa_ns = toa * dt_ns
            t_rel = toa_ns - shutter_start_ns
            if t_rel < 0:
                continue
            row = int(t_rel // t_line_ns)
            if row >= ny:
                continue
            t_in_line = t_rel % t_line_ns
            if t_in_line < t_flyback_ns:
                col_raw = 0
            else:
                col_raw = 1 + int((t_in_line - t_flyback_ns) // t_pixel_ns)
            if col_raw >= (nx + flyback_nx):
                continue
            if col_raw >= 1:
                col = col_raw - 1
                idx = row * nx + col
                if not touched_pixels[idx]:
                    img_buffer[row, col] = 0
                    touched_pixels[idx] = True
                img_buffer[row, col] += 1

class BFPreviewStreamProcessor:
    """
    Worker for real-time BF image reconstruction from hit streams.
    """
    def __init__(self, ny, nx, flyback_nx, dwell_time, flyback_dur, mask=None):
        self.ny = ny
        self.nx = nx
        self.flyback_nx = flyback_nx
        self.dwell_time = dwell_time
        self.flyback_dur = flyback_dur
        if mask is None:
            self.mask = np.ones((256, 256), dtype=np.bool_)
        else:
            self.mask = mask.astype(np.bool_, copy=False)
        
        self.img_buffer = np.zeros((ny, nx), dtype=np.float32)
        self._touched_pixels = np.zeros(ny * nx, dtype=np.bool_)
        self.hit_queue = queue.Queue()
        self.shutter_start_ns = 0
        self.is_running = False
        self.processed_hits = 0

    def set_shutter_start(self, shutter_start_ticks):
        self.shutter_start_ns = shutter_start_ticks * 1.5625

    def reset(self, clear_image=False):
        if clear_image:
            self.img_buffer.fill(0)
        self._touched_pixels.fill(False)
        self.processed_hits = 0
        self.shutter_start_ns = 0
        while True:
            try:
                self.hit_queue.get_nowait()
                self.hit_queue.task_done()
            except queue.Empty:
                break

    def add_chunk(self, hits, metadata):
        if metadata and "shutterStart" in metadata and not self.shutter_start_ns:
            self.set_shutter_start(metadata["shutterStart"])
        self.hit_queue.put(hits)

    def get_preview(self):
        return self.img_buffer.copy()

    def run_worker(self):
        """Main processing loop (background thread)."""
        self.is_running = True
        while self.is_running:
            try:
                hits = self.hit_queue.get(timeout=0.1)
                if _NUMBA_AVAILABLE:
                    process_hits_kernel(
                        hits['address'], hits['toa'], self.img_buffer, self._touched_pixels, self.mask,
                        self.ny, self.nx, self.flyback_nx, self.dwell_time, self.flyback_dur, self.shutter_start_ns
                    )
                self.processed_hits += len(hits)
                self.hit_queue.task_done()
            except queue.Empty:
                continue
    
    def stop(self):
        self.is_running = False
