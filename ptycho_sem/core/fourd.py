"""4D-STEM acquisition and Timepix3 hit reconstruction helpers."""

from __future__ import annotations

import queue
import threading
import numpy as np

from .scan import ScanConfig, ScanModel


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

    model = ScanModel(config)
    y_pos, x_pos = model.generate_coordinates()
    hw_params = controller._default_hw_params()
    volts = model.map_to_voltages(y_pos, x_pos, hw_params)
    pulses = model.generate_pulses()
    duration = config.ny * (config.dwell_time * config.nx + config.flyback_duration)

    processor = FourDStreamProcessor(config=config, ky=ky, kx=kx)
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()

    det_config = {
        "threshold": threshold,
        "scan_config": config,
        "ky": ky,
        "kx": kx,
        "defocus": defocus,
    }
    if xml_path:
        det_config["xml_path"] = xml_path
    if not controller.detector.prepare(det_config):
        raise RuntimeError("TPX3 detector prepare failed.")

    controller.daq.create_ao_task(hw_params["ao_channels"], 1.0 / config.dwell_time, volts, hw_params["co_term"])
    controller.daq.create_co_task(hw_params["co_chan"], pulses, hw_params["co_term"])

    controller.is_running = True
    try:
        if hasattr(controller, "_prepare_external_scan"):
            controller._prepare_external_scan()
        if not controller.detector.start(duration, callback_func=processor.add_chunk):
            raise RuntimeError("TPX3 detector start failed.")
        controller.daq.start_all()
        controller.daq.wait_until_done(timeout=duration + 5.0)
    finally:
        controller.daq.stop_all()
        controller.detector.stop()
        if hasattr(controller, "_finish_external_scan"):
            controller._finish_external_scan(keep_alive=False)
        processor.hit_queue.join()
        processor.stop()
        worker.join(timeout=1.0)
        controller.is_running = False

    return processor.get_result()


class FourDStreamProcessor:
    """Queue-based chunk processor for 4D-STEM accumulation."""

    def __init__(self, config: ScanConfig, ky: int, kx: int):
        self.config = config
        self.ky = int(ky)
        self.kx = int(kx)
        self.data4d = np.zeros((config.ny, config.nx, self.ky, self.kx), dtype=np.float32)
        self.hit_queue: queue.Queue = queue.Queue()
        self.metadata: dict = {}
        self.shutter_start_ticks: float | None = None
        self.processed_hits = 0
        self.processed_chunks = 0
        self.is_running = True

    def add_chunk(self, hits, metadata):
        hits_copy = None
        if hits is not None and len(hits):
            hits_copy = np.array(hits, copy=True)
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

    # Fast chunk accumulation by flattening 4D indices and reducing with bincount.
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
