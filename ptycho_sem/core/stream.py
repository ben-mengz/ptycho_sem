import numpy as np
import threading
import queue
import logging

from . import gpu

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


_BF_SOURCE = gpu.HIT_STRUCT + gpu.NPY_DIVMOD + r"""
extern "C" __global__ void bin_bf(
    const Hit* hits, long long n, double t_start, double dt_line, double dt_flyback, double dt_pixel,
    int ny, int nxf, const unsigned char* mask, unsigned int* counts, unsigned int* diffraction)
{
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        Hit h = hits[i];
        unsigned int a = h.address;
        if (a < 65536u) atomicAdd(&diffraction[a], 1u);
        if (!mask[((a >> 8) & 0xFFu) * 256u + (a & 0xFFu)]) continue;
        double t = (double)h.toa - t_start;
        if (t < 0.0) continue;
        double t_in_line;
        double row = npy_floordiv(t, dt_line, &t_in_line);
        if (row >= (double)ny) continue;
        long long col = 0;
        if (t_in_line >= dt_flyback) {
            double unused;
            col = 1 + (long long)npy_floordiv(t_in_line - dt_flyback, dt_pixel, &unused);
        }
        if (col >= nxf) continue;
        atomicAdd(&counts[(long long)row * nxf + col], 1u);
    }
}
"""


class _GpuPreviewBinner:
    """BF preview hit mapping on the GPU (same pixel rules as
    accumulate_hits_vectorized). Per chunk only the scan pixels the chunk can
    touch are copied back; the scan-summed diffraction pattern stays on the
    GPU until it is read."""

    def __init__(self, ny, nxf, mask):
        cp = gpu.get_cupy()
        if cp is None:
            raise RuntimeError("no GPU")
        self.cp = cp
        self.counts = cp.zeros(int(ny) * int(nxf), dtype=cp.uint32)
        self.diffraction = cp.zeros(65536, dtype=cp.uint32)
        self.diffraction_dirty = False
        self.set_mask(mask)
        self.kernel = gpu.kernel("bin_bf", _BF_SOURCE)
        self.kernel.compile()               # now, not on the first chunk of the scan

    def set_mask(self, mask):
        self.mask = self.cp.asarray(np.ascontiguousarray(np.asarray(mask, dtype=np.uint8).reshape(256, 256)))

    def add(self, hits, t_start, dt_line, dt_flyback, dt_pixel, ny, nxf, lo, hi):
        """Bin one chunk; returns the counts for flat pixels [lo, hi]."""
        cp = self.cp
        if hits.dtype.itemsize != 16:
            raise ValueError(f"unexpected hit record layout {hits.dtype}")
        hits = np.ascontiguousarray(hits)
        hits_gpu = cp.asarray(hits.view(np.uint8))
        grid, block = gpu.launch_config(len(hits))
        self.kernel(grid, block, (
            hits_gpu, cp.int64(len(hits)), cp.float64(t_start), cp.float64(dt_line),
            cp.float64(dt_flyback), cp.float64(dt_pixel), cp.int32(ny), cp.int32(nxf),
            self.mask, self.counts, self.diffraction))
        self.diffraction_dirty = True
        segment = self.counts[lo:hi + 1]
        out = segment.get()
        segment.fill(0)
        return out

    def take_diffraction(self):
        """Counts since the last call (and clear them on the GPU)."""
        if not self.diffraction_dirty:
            return None
        out = self.diffraction.get()
        self.diffraction.fill(0)
        self.diffraction_dirty = False
        return out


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

        # Scan-summed diffraction pattern: every event's detector address binned
        # over the frame (with a hardware mask, masked pixels never produce events).
        self.detector_size = 256
        self.diffraction_flat = np.zeros(self.detector_size * self.detector_size, dtype=np.uint64)
        self.last_diffraction = None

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
        self._gpu = None
        if gpu.get_cupy() is not None:
            try:
                self._gpu = _GpuPreviewBinner(self.ny, self.scan_Nx_incl_flyb, self.mask)
            except Exception as e:
                logger.warning("BF preview binning on the CPU (GPU not usable: %s).", e)

    def _sync_gpu_diffraction(self):
        if self._gpu is None:
            return
        try:
            counts = self._gpu.take_diffraction()
        except Exception:
            logger.exception("Could not read the diffraction pattern from the GPU.")
            return
        if counts is not None:
            self.diffraction_flat += counts.astype(np.uint64)

    def _reset_frame_state(self, clear_image=False, clear_queue=False):
        self._sync_gpu_diffraction()
        if clear_image:
            self.previous_buffer_flat.fill(0)
            self.last_diffraction = None
        else:
            self.previous_buffer_flat[:] = self.buffer_flat
            if self.diffraction_flat.any():
                self.last_diffraction = self.diffraction_flat.reshape(self.detector_size, self.detector_size).copy()
        self.diffraction_flat.fill(0)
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
            if self._gpu is not None:
                self._gpu.set_mask(self.mask)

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

    def _flat_index_clamped(self, toa_value):
        """_time_to_flat_index, but before the frame -> first pixel and after
        it -> last pixel. Time maps monotonically to row*nx+col, so all valid
        hits of a chunk lie between its min- and max-toa pixels."""
        nxf = int(self.scan_Nx_incl_flyb)
        size = int(self.ny) * nxf
        t_rel = float(toa_value) - float(self.shutter_start)
        if t_rel < 0:
            return 0
        row = t_rel // float(self.dt_line)
        if row >= int(self.ny):
            return size - 1
        t_in_line = t_rel % float(self.dt_line)
        col = 0
        if t_in_line >= float(self.dt_flyback):
            col = 1 + int((t_in_line - float(self.dt_flyback)) // float(self.dt_pixel))
        return min(int(row) * nxf + min(col, nxf - 1), size - 1)

    def _clear_chunk_covered_area(self, hits):
        if len(hits) == 0:
            return
        start_index = self._flat_index_clamped(np.min(hits["toa"]))
        end_index = self._flat_index_clamped(np.max(hits["toa"]))
        # Clear only pixels this frame has not reached yet: a pixel shared with
        # an earlier chunk already holds that chunk's counts for this frame.
        segment = slice(start_index, end_index + 1)
        self.buffer_flat[segment][~self.covered_flat[segment]] = 0
        self.covered_flat[segment] = True

    def _chunk_pixel_range(self, hits):
        """Flat pixels [lo, hi] the chunk's valid hits can land on, widened by
        one pixel for safety."""
        size = int(self.ny) * int(self.scan_Nx_incl_flyb)
        toa = hits["toa"]
        return (max(0, self._flat_index_clamped(np.min(toa)) - 1),
                min(size - 1, self._flat_index_clamped(np.max(toa)) + 1))

    def _accumulate(self, hits):
        """Bin one chunk into the frame buffer and the diffraction pattern;
        returns the number of hits that landed on a scan pixel."""
        if self._gpu is not None:
            try:
                lo, hi = self._chunk_pixel_range(hits)
                segment = self._gpu.add(hits, self.shutter_start, self.dt_line, self.dt_flyback,
                                        self.dt_pixel, int(self.ny), int(self.scan_Nx_incl_flyb), lo, hi)
                self.buffer_flat[lo:hi + 1] += segment
                self.touched_flat[lo:hi + 1] |= segment > 0
                return int(segment.sum())
            except Exception:
                logger.exception("BF preview GPU binning failed; continuing on the CPU.")
                self._sync_gpu_diffraction()
                self._gpu = None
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
        addresses = hits["address"].astype(np.int64)
        addresses = addresses[addresses < self.diffraction_flat.size]
        if addresses.size:
            self.diffraction_flat += np.bincount(
                addresses, minlength=self.diffraction_flat.size).astype(np.uint64)
        return valid_hits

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
                        # add_chunk already made a private copy (_normalize_hits).
                        self.raw_hits_list.append(hits)
                        if metadata is not None and "shutterStart" in metadata:
                            self.set_shutter_start(metadata["shutterStart"])
                        self._clear_chunk_covered_area(hits)
                        self.processed_hits += self._accumulate(hits)
                        self.chunks_received += 1
                        logger.debug("BFPreviewStreamProcessor: chunk_hits=%d, chunks_received=%d, "
                                     "processed_hits=%d", len(hits), self.chunks_received, self.processed_hits)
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

    def get_diffraction(self):
        """256x256 scan-summed pattern: the current frame once complete,
        otherwise the last completed frame (if any) while the next one builds."""
        with self.data_lock:
            self._sync_gpu_diffraction()
            current = self.diffraction_flat.reshape(self.detector_size, self.detector_size)
            if self._frame_complete or self.last_diffraction is None:
                return current.astype(np.float32)
            return self.last_diffraction.astype(np.float32)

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
