"""4D-STEM acquisition and Timepix3 hit reconstruction helpers."""

from __future__ import annotations

import queue
import threading
import logging
import numpy as np

from .scan import ScanConfig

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


def _simulated_pattern_probabilities(iy: int, ix: int, config: ScanConfig, ky: int, kx: int, defocus: float) -> np.ndarray:
    qy, qx = np.mgrid[0:ky, 0:kx].astype(np.float32)
    qy = (qy - (ky - 1) / 2.0) / max(ky, 1)
    qx = (qx - (kx - 1) / 2.0) / max(kx, 1)
    radial = np.sqrt(qx * qx + qy * qy)
    aperture = radial < 0.22
    base = np.exp(-(radial / 0.18) ** 2) * 800.0 + aperture.astype(np.float32) * 120.0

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
    """Generate Timepix3-style simulator hits for a 4D-STEM scan."""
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
    chunks = []

    for iy in range(config.ny):
        for ix in range(config.nx):
            n_hits = int(rng.poisson(mean_hits_per_pattern))
            if n_hits <= 0:
                continue
            if address_mode == "uniform":
                addresses = rng.integers(0, ky * kx, size=n_hits)
            else:
                probabilities = _simulated_pattern_probabilities(iy, ix, config, ky, kx, defocus)
                addresses = rng.choice(ky * kx, size=n_hits, p=probabilities)
            pixel_start = shutter_start_ticks + iy * t_line_ticks + t_flyback_ticks + ix * t_pixel_ticks
            toa = pixel_start + rng.random(n_hits) * t_pixel_ticks

            hits = np.zeros(n_hits, dtype=[("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
            hits["address"] = addresses.astype(np.uint32)
            hits["tot"] = rng.integers(20, 120, size=n_hits, dtype=np.uint32)
            hits["toa"] = toa.astype(np.uint64)
            chunks.append(hits)

    if chunks:
        hit_array = np.concatenate(chunks)
    else:
        hit_array = np.zeros(0, dtype=[("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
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


def acquire_4d_stem_from_detector(
    controller,
    config: ScanConfig,
    ky: int = 256,
    kx: int = 256,
    threshold: float = 3.5,
    defocus: float = 0.0,
    xml_path: str | None = None,
) -> np.ndarray:
    """Acquire TPX3-style hits through a detector and reconstruct them into a 4D-STEM cube."""
    if not getattr(controller.detector, "produces_tpx3_hits", False):
        raise ValueError("4D-STEM acquisition requires a detector that produces TPX3-style hits.")

    processor = FourDStreamProcessor(config=config, ky=ky, kx=kx)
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

    def __init__(self, config: ScanConfig, ky: int, kx: int):
        self.config = config
        self.ky = int(ky)
        self.kx = int(kx)
        self._hits_dtype = np.dtype([("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
        self.data4d = np.zeros((config.ny, config.nx, self.ky, self.kx), dtype=np.float32)
        self.hit_queue: queue.Queue = queue.Queue()
        self.metadata: dict = {}
        self.shutter_start_ticks: float | None = None
        self.processed_hits = 0
        self.processed_chunks = 0
        self.is_running = True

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
                _accumulate_hits_chunk(
                    self.data4d,
                    hits,
                    config=self.config,
                    ky=self.ky,
                    kx=self.kx,
                    shutter_start_ticks=self.shutter_start_ticks,
                )
                self.processed_hits += len(hits)
                self.processed_chunks += 1
                print(
                    "FourDStreamProcessor: "
                    f"chunk_hits={len(hits)}, "
                    f"chunks_received={self.processed_chunks}, "
                    f"processed_hits={self.processed_hits}"
                )
            except Exception:
                logger.exception("ERROR in FourDStreamProcessor worker.")
            finally:
                self.hit_queue.task_done()

    def stop(self):
        self.is_running = False
        self.hit_queue.put(None)

    def get_result(self) -> np.ndarray:
        return self.data4d


def _accumulate_hits_chunk(
    data4d: np.ndarray,
    hits: np.ndarray,
    config: ScanConfig,
    ky: int,
    kx: int,
    shutter_start_ticks: float,
) -> None:
    """Accumulate one TPX3 hit chunk into a preallocated 4D cube."""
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
) -> np.ndarray:
    """Bin Timepix3 hits into (scan_y, scan_x, detector_y, detector_x)."""
    data4d = np.zeros((config.ny, config.nx, ky, kx), dtype=np.float32)
    if len(hits) == 0:
        return data4d
    _accumulate_hits_chunk(
        data4d,
        hits,
        config=config,
        ky=ky,
        kx=kx,
        shutter_start_ticks=shutter_start_ticks,
    )
    return data4d
