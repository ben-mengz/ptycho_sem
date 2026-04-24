import threading

import numpy as np

from ptycho_sem import DAQDriver, SEMController, ScanConfig, TPX3Detector
from ptycho_sem.core.stream import BFPreviewStreamProcessor
from ptycho_sem.drivers import tpx3


def test_bf_preview_updates_shutter_start_when_metadata_changes():
    synced_values = []
    processor = BFPreviewStreamProcessor(
        ny=1,
        nx=1,
        flyback_nx=0,
        dwell_time=20e-6,
        flyback_dur=10e-6,
        shutter_sync_callback=synced_values.append,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        first_scan_hits = np.array([(0, 0, 1000)], dtype=processor._hits_dtype)
        processor.add_chunk(first_scan_hits, {"shutterStart": 1000})
        frame = processor.get_frame_data()
        assert frame["processed_hits"] == 1
        assert processor.is_shutter_synced is True
        assert processor.shutter_start == 1000.0
        assert synced_values[-1] == 1000.0

        processor.reset(clear_image=True)

        synced_hits = np.array([(0, 0, 2000)], dtype=processor._hits_dtype)
        processor.add_chunk(synced_hits, {"shutterStart": 2000})
        frame = processor.get_frame_data()
        assert frame["processed_hits"] == 1
        assert processor.shutter_start == 2000.0
        assert synced_values[-1] == 2000.0
    finally:
        processor.stop()
        worker.join(timeout=1.0)


def test_bf_preview_publishes_frame_after_each_chunk():
    frames = []
    processor = BFPreviewStreamProcessor(
        ny=1,
        nx=2,
        flyback_nx=0,
        dwell_time=20e-6,
        flyback_dur=10e-6,
        frame_callback=frames.append,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        first_pixel = np.array([(0, 0, 1000)], dtype=processor._hits_dtype)
        second_pixel = np.array([(0, 0, 1000 + int(20e-6 / 1.5625e-9))], dtype=processor._hits_dtype)
        processor.add_chunk(first_pixel, {"shutterStart": 1000})
        processor.add_chunk(second_pixel, {"shutterStart": 1000})

        frame = processor.get_frame_data()

        assert len(frames) == 2
        assert frames[0].shape == (1, 2)
        assert frame["bf_image"].tolist() == [[1.0, 1.0]]
    finally:
        processor.stop()
        worker.join(timeout=1.0)


def test_bf_preview_vectorized_accumulation_respects_mask_and_counts_duplicates():
    mask = np.zeros((256, 256), dtype=bool)
    mask[0, 0] = True
    processor = BFPreviewStreamProcessor(
        ny=1,
        nx=2,
        flyback_nx=0,
        dwell_time=20e-6,
        flyback_dur=10e-6,
        mask=mask,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        second_pixel_toa = 1000 + int(20e-6 / 1.5625e-9)
        hits = np.array(
            [
                (0, 0, 1000),
                (0, 0, 1001),
                (1, 0, 1002),
                (0, 0, second_pixel_toa),
            ],
            dtype=processor._hits_dtype,
        )
        processor.add_chunk(hits, {"shutterStart": 1000})
        frame = processor.get_frame_data()

        assert frame["bf_image"].tolist() == [[2.0, 1.0]]
        assert frame["processed_hits"] == 3
    finally:
        processor.stop()
        worker.join(timeout=1.0)


class FailingTPX3Driver:
    def initialize(self, *args, **kwargs):
        return False


def test_acquire_streaming_falls_back_to_simulator_without_replacing_detector():
    detector = TPX3Detector(FailingTPX3Driver())
    controller = SEMController(DAQDriver("Dev1"), detector)
    processor = BFPreviewStreamProcessor(
        ny=2,
        nx=3,
        flyback_nx=3,
        dwell_time=1e-9,
        flyback_dur=1e-9,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        config = ScanConfig(ny=2, nx=3, dwell_time=1e-9, flyback_duration=1e-9)
        hw_params = controller._default_hw_params()
        hw_params.update({
            "detector_y": 16,
            "detector_x": 16,
            "mean_hits_per_pattern": 2,
            "max_hits": 1000,
            "address_mode": "uniform",
        })

        assert controller.acquire_streaming(config, hw_params, processor, keep_alive=True) is True
        frame = processor.get_frame_data()

        assert controller.detector is detector
        assert controller._fallback_stream_detector._scan_index == 1
        assert frame["bf_image"].shape == (2, 3)
        assert frame["processed_hits"] > 0

        processor.reset(clear_image=True)
        assert controller.acquire_streaming(config, hw_params, processor, keep_alive=True) is True
        assert controller._fallback_stream_detector._scan_index == 2
    finally:
        processor.stop()
        worker.join(timeout=1.0)


def test_stop_epix_streaming_stops_fallback_simulator():
    controller = SEMController()
    controller._fallback_stream_detector.is_running = True

    controller.stop_epix_streaming()

    assert controller._fallback_stream_detector.is_running is False


def test_acquire_4d_stem_falls_back_when_tpx3_sdk_is_unavailable(monkeypatch):
    monkeypatch.setattr(tpx3, "_ADVS_AVAILABLE", False)
    detector = TPX3Detector(FailingTPX3Driver())
    controller = SEMController(DAQDriver("Dev1"), detector)

    data = controller.acquire_4d_stem(
        ny=2,
        nx=3,
        ky=8,
        kx=8,
        dwell_time=1e-9,
        mean_hits_per_pattern=2,
        max_hits=1000,
        address_mode="uniform",
    )

    assert controller.detector is detector
    assert data.shape == (2, 3, 8, 8)
    assert np.sum(data) > 0
