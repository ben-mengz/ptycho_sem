import numpy as np
import threading
import queue
import logging

logger = logging.getLogger(__name__)

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def process_hits_replacement(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel,
                                 scan_Nx_incl_flyb, scan_Ny, detector_mask, out_buffer_flat):
        for i in range(len(toa_arr)):
            addr = addr_arr[i]
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            t_rel = float(toa_arr[i]) - dt_dstart
            if t_rel < 0:
                continue
            row = int(t_rel // dt_line)
            if row >= scan_Ny:
                continue

            t_in_line = t_rel % dt_line
            if t_in_line < dt_flyback:
                col = 0
            else:
                col = 1 + int((t_in_line - dt_flyback) // dt_pixel)

            if col < scan_Nx_incl_flyb:
                idx = row * scan_Nx_incl_flyb + col
                out_buffer_flat[idx] = 0

        for i in range(len(toa_arr)):
            addr = addr_arr[i]
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            t_rel = float(toa_arr[i]) - dt_dstart
            if t_rel < 0:
                continue
            row = int(t_rel // dt_line)
            if row >= scan_Ny:
                continue

            t_in_line = t_rel % dt_line
            if t_in_line < dt_flyback:
                col = 0
            else:
                col = 1 + int((t_in_line - dt_flyback) // dt_pixel)

            if col < scan_Nx_incl_flyb:
                idx = row * scan_Nx_incl_flyb + col
                out_buffer_flat[idx] += 1
else:
    def process_hits_replacement(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel,
                                 scan_Nx_incl_flyb, scan_Ny, detector_mask, out_buffer_flat):
        for i in range(len(toa_arr)):
            addr = int(addr_arr[i])
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            t_rel = float(toa_arr[i]) - dt_dstart
            if t_rel < 0:
                continue
            row = int(t_rel // dt_line)
            if row >= scan_Ny:
                continue

            t_in_line = t_rel % dt_line
            if t_in_line < dt_flyback:
                col = 0
            else:
                col = 1 + int((t_in_line - dt_flyback) // dt_pixel)

            if col < scan_Nx_incl_flyb:
                idx = row * scan_Nx_incl_flyb + col
                out_buffer_flat[idx] = 0

        for i in range(len(toa_arr)):
            addr = int(addr_arr[i])
            dx = addr & 0xFF
            dy = (addr >> 8) & 0xFF
            if not detector_mask[dy, dx]:
                continue
            t_rel = float(toa_arr[i]) - dt_dstart
            if t_rel < 0:
                continue
            row = int(t_rel // dt_line)
            if row >= scan_Ny:
                continue

            t_in_line = t_rel % dt_line
            if t_in_line < dt_flyback:
                col = 0
            else:
                col = 1 + int((t_in_line - dt_flyback) // dt_pixel)

            if col < scan_Nx_incl_flyb:
                idx = row * scan_Nx_incl_flyb + col
                out_buffer_flat[idx] += 1


def mark_touched_pixels(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel,
                        scan_Nx_incl_flyb, scan_Ny, detector_mask, touched_flat):
    for i in range(len(toa_arr)):
        addr = int(addr_arr[i])
        dx = addr & 0xFF
        dy = (addr >> 8) & 0xFF
        if not detector_mask[dy, dx]:
            continue
        t_rel = float(toa_arr[i]) - dt_dstart
        if t_rel < 0:
            continue
        row = int(t_rel // dt_line)
        if row >= scan_Ny:
            continue

        t_in_line = t_rel % dt_line
        if t_in_line < dt_flyback:
            col = 0
        else:
            col = 1 + int((t_in_line - dt_flyback) // dt_pixel)

        if col < scan_Nx_incl_flyb:
            idx = row * scan_Nx_incl_flyb + col
            touched_flat[idx] = True


class BFPreviewStreamProcessor:
    """Legacy-style BF preview processor with queue-based background processing."""

    def __init__(self, ny, nx, flyback_nx, dwell_time, flyback_dur, mask=None, shutter_sync_callback=None):
        self.ny = ny
        self.nx = nx
        self.flyback_nx = flyback_nx
        self.scan_Nx_incl_flyb = nx + (1 if flyback_nx > 0 else 0)

        self.dt = 1.5625e-9
        self._flyback_dur = float(flyback_dur)
        self._dwell_time = None
        self.dwell_time = dwell_time

        self.buffer_flat = np.zeros(self.ny * self.scan_Nx_incl_flyb, dtype=np.uint32)
        self.previous_buffer_flat = np.zeros_like(self.buffer_flat)
        self.touched_flat = np.zeros(self.ny * self.scan_Nx_incl_flyb, dtype=np.bool_)
        self.raw_hits_list = []

        if mask is None:
            self.mask = np.ones((256, 256), dtype=np.bool_)
        else:
            self.mask = mask.astype(np.bool_)

        self.shutter_start = 0.0
        self.is_shutter_synced = False
        self.processed_hits = 0
        self.chunks_received = 0

        self.hit_queue = queue.Queue()
        self.is_running = False
        self.data_lock = threading.RLock()
        self._hits_dtype = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
        self._frame_complete = True
        self.shutter_sync_callback = shutter_sync_callback

    @property
    def dwell_time(self):
        return self._dwell_time

    @dwell_time.setter
    def dwell_time(self, value):
        self._dwell_time = float(value)
        self.dt_flyback = self._flyback_dur / self.dt
        self.dt_pixel = self._dwell_time / self.dt
        self.dt_line = (self._flyback_dur + self._dwell_time * self.nx) / self.dt

    def _normalize_hits(self, hits):
        if hits is None:
            return np.zeros(0, dtype=self._hits_dtype)
        if isinstance(hits, (bytes, bytearray, memoryview)):
            return np.frombuffer(hits, dtype=self._hits_dtype)
        if isinstance(hits, np.ndarray):
            arr = hits
        else:
            try:
                arr = np.asarray(hits)
            except Exception:
                arr = None
        if arr is not None and getattr(arr.dtype, "names", None):
            names = {name.lower(): name for name in arr.dtype.names}
            if "address" in names and "toa" in names:
                normalized = np.zeros(arr.shape, dtype=self._hits_dtype)
                normalized["address"] = arr[names["address"]]
                if "tot" in names:
                    normalized["tot"] = arr[names["tot"]]
                normalized["toa"] = arr[names["toa"]]
                return normalized
        try:
            hit_count = len(hits)
        except Exception:
            hit_count = 0
        normalized = np.zeros(hit_count, dtype=self._hits_dtype)
        for i, hit in enumerate(hits):
            if isinstance(hit, dict):
                normalized["address"][i] = hit.get("address", 0)
                normalized["tot"][i] = hit.get("tot", 0)
                normalized["toa"][i] = hit.get("toa", 0)
            else:
                normalized["address"][i] = getattr(hit, "address", 0)
                normalized["tot"][i] = getattr(hit, "tot", 0)
                normalized["toa"][i] = getattr(hit, "toa", 0)
        return normalized

    def set_shutter_start(self, shutter_start):
        with self.data_lock:
            self.shutter_start = float(shutter_start)
            self.is_shutter_synced = True
        if callable(self.shutter_sync_callback):
            try:
                self.shutter_sync_callback(self.shutter_start)
            except Exception:
                logger.exception("BFPreviewStreamProcessor: failed to propagate shutterStart.")

    def set_mask(self, mask):
        with self.data_lock:
            if mask is None:
                self.mask = np.ones((256, 256), dtype=np.bool_)
            else:
                self.mask = np.asarray(mask, dtype=np.bool_)

    def reset(self, clear_image=False):
        with self.data_lock:
            if clear_image:
                self.previous_buffer_flat.fill(0)
            else:
                self.previous_buffer_flat[:] = self.buffer_flat
            self.buffer_flat.fill(0)
            self.touched_flat.fill(False)
            self.raw_hits_list = []
            self.is_shutter_synced = False
            self.processed_hits = 0
            self.chunks_received = 0
            self._frame_complete = False
            while not self.hit_queue.empty():
                try:
                    self.hit_queue.get_nowait()
                    self.hit_queue.task_done()
                except queue.Empty:
                    break

    def finish_frame(self):
        with self.data_lock:
            self.buffer_flat[~self.touched_flat] = 0
            self.previous_buffer_flat[:] = self.buffer_flat
            self._frame_complete = True

    def _compose_rolling_preview(self):
        current = self.buffer_flat.reshape((self.ny, self.scan_Nx_incl_flyb))
        if self._frame_complete:
            return current.copy()
        previous = self.previous_buffer_flat.reshape((self.ny, self.scan_Nx_incl_flyb)).copy()
        touched = self.touched_flat.reshape((self.ny, self.scan_Nx_incl_flyb))
        previous[touched] = current[touched]
        return previous

    def add_chunk(self, acq_data, metadata=None):
        hits = self._normalize_hits(acq_data)
        if len(hits) > 0:
            self.hit_queue.put((hits, metadata))

    def run_worker(self):
        self.is_running = True
        while self.is_running:
            try:
                item = self.hit_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            hits, metadata = item
            try:
                with self.data_lock:
                    self.raw_hits_list.append(hits.copy())
                    if metadata is not None and "shutterStart" in metadata:
                        self.set_shutter_start(metadata["shutterStart"])

                    process_hits_replacement(
                        hits["toa"],
                        hits["address"],
                        self.shutter_start,
                        self.dt_line,
                        self.dt_flyback,
                        self.dt_pixel,
                        self.scan_Nx_incl_flyb,
                        self.ny,
                        self.mask,
                        self.buffer_flat,
                    )
                    mark_touched_pixels(
                        hits["toa"],
                        hits["address"],
                        self.shutter_start,
                        self.dt_line,
                        self.dt_flyback,
                        self.dt_pixel,
                        self.scan_Nx_incl_flyb,
                        self.ny,
                        self.mask,
                        self.touched_flat,
                    )
                    self.processed_hits += len(hits)
                    self.chunks_received += 1
                    print(
                        "BFPreviewStreamProcessor: "
                        f"chunk_hits={len(hits)}, "
                        f"chunks_received={self.chunks_received}, "
                        f"processed_hits={self.processed_hits}"
                    )
            except Exception:
                logger.exception("ERROR in BFPreviewStreamProcessor worker.")
            finally:
                self.hit_queue.task_done()

    def get_preview(self):
        with self.data_lock:
            img = self._compose_rolling_preview()
        if self.flyback_nx > 0:
            return img[:, 1:].astype(np.float32)
        return img.astype(np.float32)

    def get_frame_data(self):
        self.hit_queue.join()
        with self.data_lock:
            if self.raw_hits_list:
                full_hits = np.concatenate(self.raw_hits_list)
            else:
                full_hits = np.zeros(0, dtype=self._hits_dtype)
            img = self.get_preview()
        return {
            "raw_data": full_hits,
            "bf_image": img,
            "hit_count": len(full_hits),
            "processed_hits": self.processed_hits,
        }

    def stop(self):
        self.is_running = False
