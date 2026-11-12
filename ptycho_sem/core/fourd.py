"""4D-STEM acquisition and Timepix3 hit reconstruction helpers."""

from __future__ import annotations

import os
import queue
import threading
import logging
import numpy as np

from .scan import ScanConfig
from . import gpu

logger = logging.getLogger(__name__)

try:
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    @njit(cache=True, parallel=True)
    def _accumulate_sorted_hits_by_row_numba(
        data4d_flat: np.ndarray,
        row_offsets: np.ndarray,
        cols_sorted: np.ndarray,
        addr_sorted: np.ndarray,
        nx: int,
        ny: int,
        ky: int,
        kx: int,
    ) -> None:
        scan_area = nx * ky * kx
        det_stride = ky * kx
        for row in prange(ny):
            start = row_offsets[row]
            end = row_offsets[row + 1]
            base = row * scan_area
            for i in range(start, end):
                flat_idx = base + cols_sorted[i] * det_stride + addr_sorted[i]
                data4d_flat[flat_idx] += 1.0
else:
    def _accumulate_sorted_hits_by_row_numba(
        data4d_flat: np.ndarray,
        row_offsets: np.ndarray,
        cols_sorted: np.ndarray,
        addr_sorted: np.ndarray,
        nx: int,
        ny: int,
        ky: int,
        kx: int,
    ) -> None:
        raise RuntimeError("Numba is not available.")


_BIN4D_SOURCE = gpu.HIT_STRUCT + r"""
extern "C" __global__ void bin4d(
    const Hit* hits, long long n, double t_start, double t_line, double t_fb, double t_px,
    int ny, int nx, int K, int has_flyback, int accept_lo, int accept_hi, int band,
    int count_behind, float* cube, unsigned long long* stats)
{
    // stats[0] = hits on rows already flushed (row < accept_lo, first pass only)
    // stats[1] = hits on rows past the GPU band, stats[2] = the largest such row
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        Hit h = hits[i];
        if (h.address >= (unsigned int)K) continue;
        double t = (double)h.toa - t_start;
        double r = floor(t / t_line);
        double tin = t - r * t_line;
        long long col;
        if (has_flyback) {
            if (tin < t_fb) continue;
            col = (long long)floor((tin - t_fb) / t_px);
        } else {
            col = (long long)floor(tin / t_px);
        }
        if (r < 0.0 || r >= (double)ny || col < 0 || col >= nx) continue;
        long long row = (long long)r;
        if (row < accept_lo) {
            if (count_behind) atomicAdd(&stats[0], 1ULL);
            continue;
        }
        if (row >= accept_hi) {
            atomicAdd(&stats[1], 1ULL);
            atomicMax(&stats[2], (unsigned long long)row);
            continue;
        }
        long long slot = row % band;
        atomicAdd(&cube[(slot * nx + col) * (long long)K + h.address], 1.0f);
    }
}
"""


_copy_pool = None


def _parallel_copy(dst, src, min_chunk_bytes=16 * 1024 * 1024):
    """np.copyto split over threads (numpy releases the GIL while copying)."""
    global _copy_pool
    dst = dst.reshape(-1)
    src = src.reshape(-1)
    workers = min(8, os.cpu_count() or 1, max(1, dst.nbytes // min_chunk_bytes))
    if workers <= 1:
        np.copyto(dst, src)
        return
    if _copy_pool is None:
        from concurrent.futures import ThreadPoolExecutor
        _copy_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="fourd-copy")
    bounds = np.linspace(0, dst.size, workers + 1, dtype=np.int64)
    futures = [_copy_pool.submit(np.copyto, dst[a:b], src[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    for f in futures:
        f.result()


class _GpuCubeBinner:
    """Bins hits into ``host_cube`` (ny, nx, ky, kx) float32 on the GPU.

    VRAM is limited, so only a band of scan rows lives on the GPU (the whole
    cube when it fits in gpu.vram_budget_bytes()). Hits arrive in time order,
    i.e. row by row: when hits for a later row arrive, the oldest rows are
    copied to ``host_cube`` and their GPU slots reused (ring buffer). The rare
    late hit for an already copied row is added on the CPU."""

    def __init__(self, host_cube, config, ky, kx):
        cp = gpu.get_cupy()
        if cp is None:
            raise RuntimeError("no GPU")
        self.cp = cp
        self.host = host_cube
        self.config = config
        self.ny, self.nx = int(config.ny), int(config.nx)
        self.K = int(ky) * int(kx)
        self.ky, self.kx = int(ky), int(kx)
        row_bytes = self.nx * self.K * 4
        scratch = 64 * 1024 * 1024          # hit upload buffers
        band = (gpu.vram_budget_bytes() - scratch) // row_bytes
        if band < 1:
            raise RuntimeError(f"not enough free VRAM for one scan row ({row_bytes / 2**20:.0f} MB)")
        self.band = int(min(band, self.ny))
        self.cube = cp.zeros((self.band, self.nx, self.K), dtype=cp.float32)
        self.stats = cp.zeros(3, dtype=cp.uint64)
        self.row0 = 0                       # first row held on the GPU
        self.flushed = False
        dt = 1.5625e-9
        self.t_line = (config.flyback_duration + config.dwell_time * config.nx) / dt
        # Rows older than the newest hit by this many rows are copied to the
        # host during the scan (>= 5 ms behind, for slightly out-of-order hits).
        self.lag_rows = max(2, int(np.ceil(5e-3 / (self.t_line * dt))))
        self.kernel = gpu.kernel("bin4d", _BIN4D_SOURCE)
        self.kernel.compile()               # now, not on the first chunk of the scan
        logger.info("4D-STEM GPU binning: %d of %d scan rows in VRAM (%.2f GB).",
                    self.band, self.ny, self.cube.nbytes / 2**30)

    def _run(self, hits_gpu, n, shutter_start, accept_lo, accept_hi, count_behind):
        cp = self.cp
        c = self.config
        dt = 1.5625e-9
        t_px = c.dwell_time / dt
        t_fb = c.flyback_duration / dt
        t_line = t_fb + t_px * c.nx
        self.stats.fill(0)
        grid, block = gpu.launch_config(n)
        self.kernel(grid, block, (
            hits_gpu, cp.int64(n), cp.float64(shutter_start), cp.float64(t_line),
            cp.float64(t_fb), cp.float64(t_px), cp.int32(self.ny), cp.int32(self.nx),
            cp.int32(self.K), cp.int32(1 if c.flyback_nx > 0 else 0),
            cp.int32(accept_lo), cp.int32(accept_hi), cp.int32(self.band),
            cp.int32(1 if count_behind else 0), self.cube, self.stats))
        behind, ahead, max_row = (int(v) for v in self.stats.get())
        return behind, ahead, max_row

    STAGING_BYTES = 256 * 1024 * 1024

    def _flush_rows(self, start, stop):
        """Copy rows [start, stop) GPU -> host and clear their slots. Goes
        through a pinned staging buffer (full PCIe speed), then several threads
        copy into the host cube: writing a fresh multi-GB array is limited by
        first-touch page faults, which parallelise across threads."""
        if stop <= start:
            return
        row_elems = self.nx * self.K
        if getattr(self, "_staging", None) is None:
            rows = max(1, min(self.band, self.STAGING_BYTES // (row_elems * 4)))
            import cupyx
            self._staging = cupyx.empty_pinned((rows, row_elems), dtype=np.float32)
        staging = self._staging
        host = self.host.reshape(self.ny, row_elems)
        row = start
        while row < stop:
            slot = row % self.band
            count = min(stop - row, self.band - slot, staging.shape[0])
            segment = self.cube[slot:slot + count]
            segment.reshape(count, row_elems).get(out=staging[:count])
            segment.fill(0)
            _parallel_copy(host[row:row + count], staging[:count])
            row += count

    MAX_UPLOAD_HITS = 4_000_000             # 64 MB per upload (part of the scratch reserve)

    def add(self, hits, shutter_start):
        for i in range(0, len(hits), self.MAX_UPLOAD_HITS):
            self._add(hits[i:i + self.MAX_UPLOAD_HITS], shutter_start)

    def _add(self, hits, shutter_start):
        n = len(hits)
        if n == 0:
            return
        if hits.dtype.itemsize != 16:
            raise ValueError(f"unexpected hit record layout {hits.dtype}")
        hits = np.ascontiguousarray(hits)
        hits_gpu = self.cp.asarray(hits.view(np.uint8))
        hi = self.row0 + self.band
        behind, ahead, max_row = self._run(hits_gpu, n, shutter_start, self.row0, hi, True)
        if behind:
            # Late hits for rows already on the host: add them there.
            _accumulate_hits_chunk(self.host, hits, self.config, self.ky, self.kx,
                                   shutter_start, row_range=(0, self.row0))
        while ahead:
            # Move the band forward (at most one band per step, so no row is
            # skipped) and bin the hits that were past it.
            new_row0 = min(max_row - self.band + 1, self.row0 + self.band)
            self._flush_rows(self.row0, new_row0)
            old_hi = hi
            self.row0 = new_row0
            hi = self.row0 + self.band
            _behind, ahead, max_row = self._run(hits_gpu, n, shutter_start, old_hi, hi, False)

        # Copy rows the scan has finished to the host while it goes on, so
        # little is left to copy when it ends.
        t_newest = float(np.max(hits["toa"])) - float(shutter_start)
        done = min(int(t_newest // self.t_line) - self.lag_rows, self.ny)
        if done > self.row0:
            self._flush_rows(self.row0, min(done, self.row0 + self.band))
            self.row0 = done

    def finish(self):
        if not self.flushed:
            try:
                self._flush_rows(self.row0, min(self.row0 + self.band, self.ny))
                self.flushed = True
            finally:
                # Hand the VRAM back (also to other processes) and drop the staging buffer.
                self.cube = None
                self._staging = None
                self.cp.get_default_memory_pool().free_all_blocks()
                self.cp.get_default_pinned_memory_pool().free_all_blocks()


# Simulated sample: round particles on a thin film, fixed in SEM pixel coordinates,
# so BF Preview, the SEM scan and a 4D-STEM sub-scan all look at the same "sample".
_SIM_FIELD_YX = (768.0, 1024.0)


def _simulated_particles() -> np.ndarray:
    rng = np.random.default_rng(20260319)
    n_large, n_small = 28, 90       # large ones for the overview, small ones for a zoomed-in scan
    n = n_large + n_small
    cy = rng.uniform(-40.0, _SIM_FIELD_YX[0] + 40.0, n)
    cx = rng.uniform(-40.0, _SIM_FIELD_YX[1] + 40.0, n)
    radius = np.concatenate([rng.uniform(18.0, 85.0, n_large), rng.uniform(1.5, 7.0, n_small)])
    depth = rng.uniform(0.35, 0.8, n)
    edge = np.minimum(3.0, radius / 3.0)
    return np.stack([cy, cx, radius, depth, edge], axis=1)


_SIM_PARTICLES = _simulated_particles()


def simulated_sample_transmission(y_px, x_px) -> np.ndarray:
    """Transmitted fraction (about 0.1 .. 1.1) of the simulated sample at SEM pixel
    positions y_px / x_px (arrays of the same shape)."""
    y = np.asarray(y_px, dtype=np.float32)
    x = np.asarray(x_px, dtype=np.float32)
    transmission = 1.0 + 0.06 * np.sin(x / 37.0) * np.cos(y / 53.0)      # film thickness ripple
    for cy, cx, radius, depth, edge in _SIM_PARTICLES:
        distance = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        transmission = transmission * (1.0 - depth * 0.5 * (1.0 - np.tanh((distance - radius) / edge)))
    return np.clip(transmission, 0.05, 1.2).astype(np.float32)


def _scan_transmission(config: ScanConfig) -> np.ndarray:
    y = float(config.start_y) + np.arange(int(config.ny), dtype=np.float32)[:, None] * float(config.step_y)
    x = float(config.start_x) + np.arange(int(config.nx), dtype=np.float32)[None, :] * float(config.step_x)
    return simulated_sample_transmission(*np.broadcast_arrays(y, x))


def _pattern_grid(ky: int, kx: int):
    qy, qx = np.mgrid[0:ky, 0:kx].astype(np.float32)
    qy = (qy - (ky - 1) / 2.0) / max(ky, 1)
    qx = (qx - (kx - 1) / 2.0) / max(kx, 1)
    radial = np.sqrt(qx * qx + qy * qy)
    aperture = radial < 0.22
    base = np.exp(-(radial / 0.18) ** 2) * 800.0 + aperture.astype(np.float32) * 120.0
    return qy, qx, base


def _simulated_pattern_probabilities(iy: int, ix: int, config: ScanConfig, ky: int, kx: int, defocus: float,
                                     grid=None) -> np.ndarray:
    qy, qx, base = grid if grid is not None else _pattern_grid(ky, kx)

    y_norm = (iy - (config.ny - 1) / 2.0) / max(config.ny, 1)
    x_norm = (ix - (config.nx - 1) / 2.0) / max(config.nx, 1)
    defocus_phase = float(defocus) * 1e9
    shift_x = 0.035 * np.sin(2.0 * np.pi * (x_norm + 0.15 * defocus_phase))
    shift_y = 0.035 * np.cos(2.0 * np.pi * (y_norm - 0.10 * defocus_phase))
    disk = np.exp(-(((qx - shift_x) ** 2 + (qy - shift_y) ** 2) / 0.006)) * 500.0
    scan_contrast = 1.0 + 0.25 * np.sin(ix * 0.17) * np.cos(iy * 0.13)
    pattern = base * scan_contrast + disk
    probabilities = np.ravel(pattern.astype(np.float64))
    probabilities /= probabilities.sum()
    return probabilities


_HIT_DTYPE = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])


def simulate_tpx3_hits(
    config: ScanConfig,
    ky: int = 64,
    kx: int = 64,
    defocus: float = 0.0,
    mean_hits_per_pattern: int = 128,
    seed: int = 1,
    shutter_start_ticks: int = 1_000_000,
    address_mode: str = "pattern",
    max_hits: int = 2_000_000,
) -> tuple[np.ndarray, dict]:
    """Generate Timepix3-style simulator hits for a 4D-STEM scan.

    The number of hits per scan position follows the simulated sample
    (simulated_sample_transmission), so the scan image shows particles on a film.
    address_mode "uniform": every hit lands in the bright-field disc (fast, for
    live previews and large scans); "pattern": a position-dependent diffraction
    pattern per scan position (4D-STEM)."""
    expected_hits = int(config.ny) * int(config.nx) * int(mean_hits_per_pattern)
    if expected_hits > int(max_hits):
        raise ValueError(
            f"Requested simulated hit stream is too large: about {expected_hits} hits. "
            f"Reduce scan size or mean_hits_per_pattern."
        )

    rng = np.random.default_rng(seed)
    dt = 1.5625e-9
    t_pixel_ticks = config.dwell_time / dt
    t_flyback_ticks = config.flyback_duration / dt
    t_line_ticks = t_flyback_ticks + t_pixel_ticks * config.nx
    ny, nx = int(config.ny), int(config.nx)
    counts = rng.poisson(float(mean_hits_per_pattern) * _scan_transmission(config)).astype(np.int64)
    total = int(counts.sum())
    hit_array = np.zeros(total, dtype=_HIT_DTYPE)
    if total == 0:
        return hit_array, {"shutterStart": shutter_start_ticks}

    position = np.repeat(np.arange(ny * nx, dtype=np.int64), counts.ravel())    # scan order = time order
    iy, ix = np.divmod(position, nx)
    pixel_start = shutter_start_ticks + iy * t_line_ticks + t_flyback_ticks + ix * t_pixel_ticks
    hit_array["toa"] = (pixel_start + rng.random(total) * t_pixel_ticks).astype(np.uint64)
    hit_array["tot"] = rng.integers(20, 120, size=total, dtype=np.uint32)

    if address_mode == "uniform":
        # Uniformly filled bright-field disc (same radius as the aperture of "pattern").
        r = 0.22 * min(ky, kx) * np.sqrt(rng.random(total))
        angle = rng.random(total) * (2.0 * np.pi)
        dy = np.clip(np.rint((ky - 1) / 2.0 + r * np.sin(angle)), 0, ky - 1).astype(np.int64)
        dx = np.clip(np.rint((kx - 1) / 2.0 + r * np.cos(angle)), 0, kx - 1).astype(np.int64)
        hit_array["address"] = (dy * kx + dx).astype(np.uint32)
    else:
        grid = _pattern_grid(ky, kx)
        offsets = np.concatenate(([0], np.cumsum(counts.ravel())))
        for index in np.flatnonzero(counts.ravel()):
            probabilities = _simulated_pattern_probabilities(int(index // nx), int(index % nx), config, ky, kx, defocus, grid)
            n_hits = int(offsets[index + 1] - offsets[index])
            hit_array["address"][offsets[index]:offsets[index + 1]] = rng.choice(ky * kx, size=n_hits, p=probabilities)
    return hit_array, {"shutterStart": shutter_start_ticks}


def simulate_4d_stem(config: ScanConfig, ky: int = 64, kx: int = 64, defocus: float = 0.0) -> np.ndarray:
    """Generate simulator hits and reconstruct them through the normal 4D-STEM path."""
    max_elements = 128 * 128 * 64 * 64
    total_elements = int(config.ny) * int(config.nx) * int(ky) * int(kx)
    if total_elements > max_elements:
        raise ValueError(
            f"Requested simulated 4D-STEM data is too large: "
            f"{config.ny}x{config.nx}x{ky}x{kx}. Reduce Num X/Y or detector size."
        )
    hits, metadata = simulate_tpx3_hits(config, ky=ky, kx=kx, defocus=defocus)
    return hits_to_4d(hits, config, ky=ky, kx=kx, shutter_start_ticks=metadata["shutterStart"])


def detector_window(size, ky: int = 256, kx: int = 256):
    """(y0, x0, d): the central d x d detector pixels a 4D-STEM cube keeps when the
    detector size is set, or None for the full detector (size empty, 0, or not
    smaller than the detector)."""
    if size in (None, "", "None"):
        return None
    d = int(round(float(size)))
    if d < 0:
        raise ValueError(f"Detector size must be positive, got {size}.")
    if d == 0 or d >= min(int(ky), int(kx)):
        return None
    return (int(ky) - d) // 2, (int(kx) - d) // 2, d


def _hits_in_window(hits, window, kx: int):
    """The hits inside the detector window, with their address renumbered for a
    d x d detector (row-major, as the binners expect)."""
    y0, x0, d = window
    address = np.asarray(hits["address"]).astype(np.int64)
    dy = address // int(kx) - y0
    dx = address % int(kx) - x0
    keep = (dy >= 0) & (dy < d) & (dx >= 0) & (dx < d)
    inside = np.asarray(hits)[keep].copy()
    inside["address"] = (dy[keep] * d + dx[keep]).astype(inside["address"].dtype)
    return inside


def acquire_4d_stem_from_detector(
    controller,
    config: ScanConfig,
    ky: int = 256,
    kx: int = 256,
    threshold: float = 3.5,
    defocus: float = 0.0,
    xml_path: str | None = None,
    detector_size: int | None = None,
) -> np.ndarray:
    """Acquire TPX3-style hits through a detector and reconstruct them into a 4D-STEM cube.
    detector_size: keep only the central detector_size x detector_size pixels (the cube is
    then (ny, nx, d, d)); None = the full detector."""
    if not getattr(controller.detector, "produces_tpx3_hits", False):
        raise ValueError("4D-STEM acquisition requires a detector that produces TPX3-style hits.")

    processor = FourDStreamProcessor(config=config, ky=ky, kx=kx, window=detector_window(detector_size, ky, kx))
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        hw_params = controller._default_hw_params()
        hw_params.update({
            "threshold": float(threshold),
            "detector_y": int(ky),
            "detector_x": int(kx),
            "defocus": float(defocus),
        })
        if xml_path:
            hw_params["xml_path"] = xml_path
        controller.acquire_streaming(config, hw_params, processor, keep_alive=False)
        processor.hit_queue.join()
    finally:
        processor.stop()
        worker.join(timeout=1.0)

    return processor.get_result()


class FourDStreamProcessor:
    """Queue-based chunk processor for 4D-STEM accumulation."""

    def __init__(self, config: ScanConfig, ky: int, kx: int, window=None):
        """window: (y0, x0, d) from detector_window(); only those detector pixels are
        binned and the cube is (ny, nx, d, d). None = the full ky x kx detector."""
        self.config = config
        self.ky = int(ky)
        self.kx = int(kx)
        self._window = window
        self._source_kx = int(kx)
        if window is not None:
            self.ky = self.kx = int(window[2])
        self._hits_dtype = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
        self.data4d = np.zeros((config.ny, config.nx, self.ky, self.kx), dtype=np.float32)
        self.hit_queue: queue.Queue = queue.Queue()
        self.metadata: dict = {}
        self.shutter_start_ticks: float | None = None
        self.processed_hits = 0
        self.processed_chunks = 0
        self.is_running = True
        self._result_lock = threading.Lock()
        self._gpu_binner = _make_gpu_binner(self.data4d, config, self.ky, self.kx)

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

    def add_chunk(self, hits, metadata):
        hits_copy = self._normalize_hits(hits)
        metadata_copy = dict(metadata) if metadata else {}
        self.hit_queue.put((hits_copy, metadata_copy))

    def run_worker(self):
        while self.is_running:
            item = self.hit_queue.get()
            if item is None:
                self.hit_queue.task_done()
                break
            hits, metadata = item
            try:
                if metadata:
                    self.metadata.update(metadata)
                    if self.shutter_start_ticks is None and "shutterStart" in self.metadata:
                        self.shutter_start_ticks = float(self.metadata["shutterStart"])
                if hits is None or len(hits) == 0:
                    continue
                if self.shutter_start_ticks is None:
                    self.shutter_start_ticks = float(np.min(hits["toa"]))
                self._accumulate(hits)
                self.processed_hits += len(hits)
                self.processed_chunks += 1
                logger.debug("FourDStreamProcessor: chunk_hits=%d, chunks_received=%d, processed_hits=%d",
                             len(hits), self.processed_chunks, self.processed_hits)
            except Exception:
                logger.exception("ERROR in FourDStreamProcessor worker.")
            finally:
                self.hit_queue.task_done()

    def _accumulate(self, hits):
        if self._window is not None:
            hits = _hits_in_window(hits, self._window, self._source_kx)
            if len(hits) == 0:
                return
        binner = self._gpu_binner
        if binner is not None:
            try:
                binner.add(hits, self.shutter_start_ticks)
                return
            except Exception:
                self._gpu_binner = None
                gpu_rows_end = binner.row0 + binner.band
                try:
                    binner.finish()      # keep what the GPU already binned
                    lost = ""
                except Exception:
                    lost = f" Rows {binner.row0}-{gpu_rows_end - 1} held on the GPU are lost."
                logger.exception("4D-STEM GPU binning failed; continuing on the CPU. This chunk may be "
                                 "incomplete on the rows that were on the GPU.%s", lost)
                # Rows the GPU never held: bin this chunk's hits for them on the CPU.
                _accumulate_hits_chunk(self.data4d, hits, self.config, self.ky, self.kx,
                                       self.shutter_start_ticks,
                                       row_range=(gpu_rows_end, self.config.ny))
                return
        _accumulate_hits_chunk(self.data4d, hits, config=self.config, ky=self.ky, kx=self.kx,
                               shutter_start_ticks=self.shutter_start_ticks)

    def stop(self):
        self.is_running = False
        self.hit_queue.put(None)

    def get_result(self) -> np.ndarray:
        with self._result_lock:
            if self._gpu_binner is not None:
                self._gpu_binner.finish()
        return self.data4d


def _make_gpu_binner(host_cube, config, ky, kx):
    if gpu.get_cupy() is None:
        return None
    try:
        return _GpuCubeBinner(host_cube, config, ky, kx)
    except Exception as e:
        logger.warning("4D-STEM binning on the CPU (GPU not usable: %s).", e)
        return None


def _accumulate_hits_chunk(
    data4d: np.ndarray,
    hits: np.ndarray,
    config: ScanConfig,
    ky: int,
    kx: int,
    shutter_start_ticks: float,
    row_range: tuple | None = None,
) -> None:
    """Accumulate one TPX3 hit chunk into a preallocated 4D cube
    (only scan rows in ``row_range`` = [lo, hi) when given)."""
    if hits is None or len(hits) == 0:
        return

    dt = 1.5625e-9
    t_pixel_ticks = config.dwell_time / dt
    t_flyback_ticks = config.flyback_duration / dt
    t_line_ticks = t_flyback_ticks + t_pixel_ticks * config.nx
    t_start_ticks = float(shutter_start_ticks)

    toa = hits["toa"]
    address = hits["address"]
    t_rel = toa.astype(np.float64) - t_start_ticks
    rows = np.floor(t_rel / t_line_ticks).astype(np.int64)
    t_in_line = t_rel - rows * t_line_ticks

    if config.flyback_nx > 0:
        cols = np.floor((t_in_line - t_flyback_ticks) / t_pixel_ticks).astype(np.int64)
        valid = (
            (rows >= 0) & (rows < config.ny) &
            (t_in_line >= t_flyback_ticks) &
            (cols >= 0) & (cols < config.nx)
        )
    else:
        cols = np.floor(t_in_line / t_pixel_ticks).astype(np.int64)
        valid = (
            (rows >= 0) & (rows < config.ny) &
            (cols >= 0) & (cols < config.nx)
        )

    det_valid = address < (ky * kx)
    valid = valid & det_valid
    if row_range is not None:
        valid &= (rows >= row_range[0]) & (rows < row_range[1])
    if not np.any(valid):
        return

    rows_v = rows[valid]
    cols_v = cols[valid]
    addr_v = address[valid].astype(np.int64)

    if _NUMBA_AVAILABLE:
        # Sort by scan row so each Numba worker owns a disjoint output slice.
        order = np.argsort(rows_v, kind="stable")
        rows_sorted = rows_v[order].astype(np.int64, copy=False)
        cols_sorted = cols_v[order].astype(np.int64, copy=False)
        addr_sorted = addr_v[order].astype(np.int64, copy=False)
        row_counts = np.bincount(rows_sorted, minlength=int(config.ny)).astype(np.int64, copy=False)
        row_offsets = np.empty(int(config.ny) + 1, dtype=np.int64)
        row_offsets[0] = 0
        np.cumsum(row_counts, out=row_offsets[1:])
        _accumulate_sorted_hits_by_row_numba(
            data4d.ravel(),
            row_offsets,
            cols_sorted,
            addr_sorted,
            int(config.nx),
            int(config.ny),
            int(ky),
            int(kx),
        )
        return

    # NumPy fallback: flatten 4D indices and reduce with bincount.
    scan_area = int(config.nx) * int(ky) * int(kx)
    det_stride = int(ky) * int(kx)
    flat_idx = rows_v * scan_area + cols_v * det_stride + addr_v
    counts = np.bincount(flat_idx, minlength=data4d.size)
    data4d.ravel()[:] += counts.astype(np.float32, copy=False)


def hits_to_4d(
    hits: np.ndarray,
    config: ScanConfig,
    ky: int = 256,
    kx: int = 256,
    shutter_start_ticks: float = 0,
    detector_size: int | None = None,
) -> np.ndarray:
    """Bin Timepix3 hits into (scan_y, scan_x, detector_y, detector_x).
    detector_size: keep only the central detector_size x detector_size pixels."""
    window = detector_window(detector_size, ky, kx)
    if window is not None:
        hits = _hits_in_window(hits, window, kx)
        ky = kx = int(window[2])
    data4d = np.zeros((config.ny, config.nx, ky, kx), dtype=np.float32)
    if len(hits) == 0:
        return data4d
    binner = _make_gpu_binner(data4d, config, ky, kx)
    if binner is not None:
        try:
            hits = np.asarray(hits)
            dtype = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
            if hits.dtype != dtype:
                packed = np.zeros(len(hits), dtype=dtype)
                for name in ("address", "tot", "toa"):
                    if name in (hits.dtype.names or ()):
                        packed[name] = hits[name]
                hits = packed
            binner.add(hits, shutter_start_ticks)
            binner.finish()
            return data4d
        except Exception:
            logger.exception("4D-STEM GPU binning failed; redoing it on the CPU.")
            data4d.fill(0)
    _accumulate_hits_chunk(
        data4d,
        hits,
        config=config,
        ky=ky,
        kx=kx,
        shutter_start_ticks=shutter_start_ticks,
    )
    return data4d
