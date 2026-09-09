import numpy as np
import threading
import queue
import logging

logger = logging.getLogger(__name__)

try:
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    @njit(cache=True, parallel=True)
    def _accumulate_sorted_preview_hits_numba(
        row_offsets, cols_sorted, out_buffer_flat, touched_flat, scan_Ny, scan_Nx_incl_flyb
    ):
        for row in prange(scan_Ny):
            start = row_offsets[row]
            end = row_offsets[row + 1]
            base = row * scan_Nx_incl_flyb
            for i in range(start, end):
                idx = base + cols_sorted[i]
                out_buffer_flat[idx] += 1
                touched_flat[idx] = True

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
                # Keep prior pixel value instead of forcing touched pixels to zero first.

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
    def _accumulate_sorted_preview_hits_numba(
        row_offsets, cols_sorted, out_buffer_flat, touched_flat, scan_Ny, scan_Nx_incl_flyb
    ):
        raise RuntimeError("Numba is not available.")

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
                # Keep prior pixel value instead of forcing touched pixels to zero first.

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


def accumulate_hits_vectorized(toa_arr, addr_arr, dt_dstart, dt_line, dt_flyback, dt_pixel,
                               scan_Nx_incl_flyb, scan_Ny, detector_mask, out_buffer_flat, touched_flat):
    """Map one hit chunk to scan pixels and accumulate counts with NumPy."""
    if len(toa_arr) == 0:
        return 0

    addr = np.asarray(addr_arr, dtype=np.uint32)
    dx = (addr & 0xFF).astype(np.intp, copy=False)
    dy = ((addr >> 8) & 0xFF).astype(np.intp, copy=False)
    det_valid = detector_mask[dy, dx]
    if not np.any(det_valid):
        return 0

    t_rel = np.asarray(toa_arr, dtype=np.float64) - float(dt_dstart)
    valid = det_valid & (t_rel >= 0)
    if not np.any(valid):
        return 0

    row = np.floor_divide(t_rel, float(dt_line)).astype(np.intp, copy=False)
    valid &= row < int(scan_Ny)
    if not np.any(valid):
        return 0

    t_in_line = np.remainder(t_rel, float(dt_line))
    col = np.empty_like(row)
    in_flyback = t_in_line < float(dt_flyback)
    col[in_flyback] = 0
    col[~in_flyback] = 1 + np.floor_divide(
        t_in_line[~in_flyback] - float(dt_flyback),
        float(dt_pixel),
    ).astype(np.intp, copy=False)
    valid &= col < int(scan_Nx_incl_flyb)
    if not np.any(valid):
        return 0

    row_valid = row[valid].astype(np.int64, copy=False)
    col_valid = col[valid].astype(np.int64, copy=False)

    if _NUMBA_AVAILABLE:
        order = np.argsort(row_valid, kind="stable")
        rows_sorted = row_valid[order]
        cols_sorted = col_valid[order]
        row_counts = np.bincount(rows_sorted, minlength=int(scan_Ny)).astype(np.int64, copy=False)
        row_offsets = np.empty(int(scan_Ny) + 1, dtype=np.int64)
        row_offsets[0] = 0
        np.cumsum(row_counts, out=row_offsets[1:])
        _accumulate_sorted_preview_hits_numba(
            row_offsets,
            cols_sorted,
            out_buffer_flat,
            touched_flat,
            int(scan_Ny),
            int(scan_Nx_incl_flyb),
        )
        return int(rows_sorted.size)

    idx = row_valid * int(scan_Nx_incl_flyb) + col_valid
    unique_idx, counts = np.unique(idx, return_counts=True)
    out_buffer_flat[unique_idx] += counts.astype(out_buffer_flat.dtype, copy=False)
    touched_flat[unique_idx] = True
    return int(idx.size)


class BFPreviewStreamProcessor:
    """Legacy-style BF preview processor with queue-based background processing."""

    def __init__(self, ny, nx, flyback_nx, dwell_time, flyback_dur, mask=None, shutter_sync_callback=None, frame_callback=None):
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
        self.covered_flat = np.zeros(self.ny * self.scan_Nx_incl_flyb, dtype=np.bool_)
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
        self.frame_callback = frame_callback
        self.pending_hits = 0
        self.accepting_hits = True

    def _reset_frame_state(self, clear_image=False, clear_queue=False):
        if clear_image:
            self.previous_buffer_flat.fill(0)
        else:
            self.previous_buffer_flat[:] = self.buffer_flat
        self.buffer_flat.fill(0)
        self.touched_flat.fill(False)
        self.covered_flat.fill(False)
        self.raw_hits_list = []
        self.is_shutter_synced = False
        self.processed_hits = 0
        self.chunks_received = 0
        self._frame_complete = False
        if clear_queue:
            while not self.hit_queue.empty():
                try:
                    item = self.hit_queue.get_nowait()
                    if item.get("kind") == "hits":
                        self.pending_hits = max(0, self.pending_hits - len(item.get("hits", ())))
                    self.hit_queue.task_done()
                except queue.Empty:
                    break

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
            self.accepting_hits = True
            self._reset_frame_state(clear_image=clear_image, clear_queue=True)

    def finish_frame(self):
        with self.data_lock:
            # Preserve untouched pixels from the rolling preview instead of zeroing them at frame end.
            self.previous_buffer_flat[:] = self.buffer_flat
            self._frame_complete = True

    def queue_frame_start(self, clear_image=False):
        self.hit_queue.put({
            "kind": "start_frame",
            "clear_image": bool(clear_image),
        })

    def queue_frame_finish(self):
        self.hit_queue.put({
            "kind": "finish_frame",
        })

    def _compose_rolling_preview(self):
        current = self.buffer_flat.reshape((self.ny, self.scan_Nx_incl_flyb))
        if self._frame_complete:
            return current.copy()
        previous = self.previous_buffer_flat.reshape((self.ny, self.scan_Nx_incl_flyb)).copy()
        covered = self.covered_flat.reshape((self.ny, self.scan_Nx_incl_flyb))
        previous[covered] = current[covered]
        return previous

    def _time_to_flat_index(self, toa_value):
        t_rel = float(toa_value) - float(self.shutter_start)
        if t_rel < 0:
            return None
        row = int(t_rel // float(self.dt_line))
        if row < 0 or row >= int(self.ny):
            return None
        t_in_line = t_rel % float(self.dt_line)
        if t_in_line < float(self.dt_flyback):
            col = 0
        else:
            col = 1 + int((t_in_line - float(self.dt_flyback)) // float(self.dt_pixel))
        if col < 0 or col >= int(self.scan_Nx_incl_flyb):
            return None
        return row * int(self.scan_Nx_incl_flyb) + col

    def _clear_chunk_covered_area(self, hits):
        if len(hits) == 0:
            return
        start_index = self._time_to_flat_index(np.min(hits["toa"]))
        end_index = self._time_to_flat_index(np.max(hits["toa"]))
        if start_index is None or end_index is None:
            return
        if end_index < start_index:
            start_index, end_index = end_index, start_index
        self.buffer_flat[start_index:end_index + 1] = 0
        self.covered_flat[start_index:end_index + 1] = True

    def add_chunk(self, acq_data, metadata=None):
        if not self.accepting_hits:
            return
        hits = self._normalize_hits(acq_data)
        if len(hits) > 0:
            item = {
                "kind": "hits",
                "hits": hits,
                "metadata": metadata,
            }
            with self.data_lock:
                self.pending_hits += len(hits)
            self.hit_queue.put(item)

    def get_pending_hits(self):
        with self.data_lock:
            return int(self.pending_hits)

    def _notify_frame_callback(self):
        if not callable(self.frame_callback):
            return
        try:
            self.frame_callback(self.get_preview())
        except Exception:
            logger.exception("BFPreviewStreamProcessor: failed to publish preview frame.")

    def run_worker(self):
        self.is_running = True
        while self.is_running:
            try:
                item = self.hit_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                kind = item.get("kind", "hits")
                if kind == "start_frame":
                    with self.data_lock:
                        self._reset_frame_state(
                            clear_image=bool(item.get("clear_image", False)),
                            clear_queue=False,
                        )
                    self._notify_frame_callback()
                elif kind == "finish_frame":
                    with self.data_lock:
                        self.finish_frame()
                    self._notify_frame_callback()
                elif kind == "stop":
                    break
                else:
                    hits = item["hits"]
                    metadata = item.get("metadata")
                    with self.data_lock:
                        self.raw_hits_list.append(hits.copy())
                        if metadata is not None and "shutterStart" in metadata:
                            self.set_shutter_start(metadata["shutterStart"])
                        self._clear_chunk_covered_area(hits)

                        valid_hits = accumulate_hits_vectorized(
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
                            self.touched_flat,
                        )
                        self.processed_hits += valid_hits
                        self.chunks_received += 1
                        print(
                            "BFPreviewStreamProcessor: "
                            f"chunk_hits={len(hits)}, "
                            f"chunks_received={self.chunks_received}, "
                            f"processed_hits={self.processed_hits}"
                        )
                        self.pending_hits = max(0, self.pending_hits - len(hits))
                    self._notify_frame_callback()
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

    def quiesce(self):
        with self.data_lock:
            self.accepting_hits = False
            self.frame_callback = None
            self.shutter_sync_callback = None

    def stop(self):
        self.quiesce()
        self.is_running = False
        try:
            self.hit_queue.put_nowait({"kind": "stop"})
        except Exception:
            pass
