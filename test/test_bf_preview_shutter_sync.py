import threading

import numpy as np

from ptycho_sem import DAQDriver, SEMController, ScanConfig, TPX3Detector
from ptycho_sem.core.fourd import acquire_4d_stem_from_detector
from ptycho_sem.core.stream import BFPreviewStreamProcessor
from ptycho_sem.drivers import tpx3
from ptycho_sem.nion.detectors import BFPreviewDetectorDevice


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


def test_bf_preview_queue_frame_boundaries_keep_scans_ordered():
    processor = BFPreviewStreamProcessor(
        ny=1,
        nx=1,
        flyback_nx=0,
        dwell_time=20e-6,
        flyback_dur=10e-6,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        first_scan_hits = np.array([(0, 0, 1000)], dtype=processor._hits_dtype)
        second_scan_hits = np.array([(0, 0, 2000)], dtype=processor._hits_dtype)

        processor.queue_frame_start(clear_image=True)
        processor.add_chunk(first_scan_hits, {"shutterStart": 1000})
        processor.queue_frame_finish()

        processor.queue_frame_start(clear_image=False)
        processor.add_chunk(second_scan_hits, {"shutterStart": 2000})
        processor.queue_frame_finish()

        frame = processor.get_frame_data()

        assert frame["bf_image"].tolist() == [[1.0]]
        assert frame["processed_hits"] == 1
        assert processor.shutter_start == 2000.0
    finally:
        processor.stop()
        worker.join(timeout=1.0)


def test_bf_preview_tracks_pending_hits_until_processed():
    processor = BFPreviewStreamProcessor(
        ny=1,
        nx=1,
        flyback_nx=0,
        dwell_time=20e-6,
        flyback_dur=10e-6,
    )
    worker = threading.Thread(target=processor.run_worker, daemon=True)
    worker.start()
    try:
        hits = np.array([(0, 0, 1000), (0, 0, 1001)], dtype=processor._hits_dtype)
        processor.queue_frame_start(clear_image=True)
        processor.add_chunk(hits, {"shutterStart": 1000})
        assert processor.get_pending_hits() == 2

        processor.queue_frame_finish()
        frame = processor.get_frame_data()

        assert frame["processed_hits"] == 2
        assert processor.get_pending_hits() == 0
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


class DelayedCallbackTPX3Driver:
    def __init__(self):
        self._callback = None
        self._timer = None
        self.end_calls = 0
        self.stop_calls = 0

    def initialize(self, *args, **kwargs):
        return True

    def start_acquisition(self, duration, callback_func):
        self._callback = callback_func
        return True

    def end_acquisition(self):
        self.end_calls += 1
        if self._timer is None and self._callback is not None:
            hits = np.array([(0, 1, 1_000)], dtype=[("address", "<u4"), ("tot", "<u4"), ("toa", "<u8")])
            metadata = {"shutterStart": 1_000}
            self._timer = threading.Timer(0.05, lambda: self._callback(hits, metadata))
            self._timer.start()

    def stop_acquisition(self):
        self.stop_calls += 1
        self.end_acquisition()
        if self._timer is not None:
            self._timer.join(timeout=1.0)


class DummyDAQ:
    def create_ao_task(self, *args, **kwargs):
        pass

    def create_co_task(self, *args, **kwargs):
        pass

    def start_all(self):
        pass

    def wait_until_done(self, timeout=None):
        pass

    def stop_all(self):
        pass

    def close_all(self):
        pass


class DummySEMAPI:
    def __init__(self, values):
        self._values = dict(values)

    def get(self, key, default=None):
        return self._values.get(key, default)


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


def test_get_scanning_params_requires_live_sem_pixel_size():
    controller = SEMController()
    controller.scan_state["scan_sem_pixel_size_x"] = 123.0

    assert controller.get_scanning_params(step_x=2, step_y=3) is None


def test_get_scanning_params_uses_hardware_pixel_size_without_cached_fallback():
    controller = SEMController()
    controller.scan_state["scan_sem_pixel_size_x"] = 123.0
    controller.sem_api = DummySEMAPI({
        "AP_PIXEL_SIZE": 2e-9,
        "AP_WIDTH": 2048,
        "AP_HEIGHT": 1536,
        "AP_MAG": 10000,
        "AP_WD": 0.01,
    })

    params = controller.get_scanning_params(step_x=2, step_y=3)

    assert params is not None
    assert params["base_pixel_size"] == 2e-9
    assert params["pixel_size_x"] == 4e-9
    assert params["pixel_size_y"] == 6e-9


def test_bf_preview_expected_calibration_uses_base_pixel_size_times_steps_in_angstrom():
    controller = SEMController()
    controller.sem_api = DummySEMAPI({
        "AP_PIXEL_SIZE": 2e-9,
        "AP_WIDTH": 2048,
        "AP_HEIGHT": 1536,
        "AP_MAG": 10000,
        "AP_WD": 0.01,
    })
    device = BFPreviewDetectorDevice("bf_preview", "BF Preview", controller)
    device.step_x = 2
    device.step_y = 3

    calibrations = device.get_expected_calibration(ScanConfig())

    assert calibrations[0].units == "A"
    assert calibrations[1].units == "A"
    assert calibrations[0].scale == 60.0
    assert calibrations[1].scale == 40.0


def test_acquire_streaming_keeps_external_scan_armed_between_keep_alive_scans():
    controller = SEMController()
    controller.daq = DummyDAQ()
    controller.sem_api = object()
    sem_calls = []
    controller._set_sem_param = lambda key, value: sem_calls.append((key, value))
    controller._execute_sem_command = lambda command: sem_calls.append(("CMD", command))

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
        assert controller.acquire_streaming(config, hw_params, processor, keep_alive=True) is True

        beam_blank_calls = [call for call in sem_calls if call == ("DP_BEAM_BLANKED", "Yes")]
        assert len(beam_blank_calls) == 1
        assert controller._external_scan_active is True

        controller.stop_epix_streaming()

        beam_blank_calls = [call for call in sem_calls if call == ("DP_BEAM_BLANKED", "Yes")]
        assert len(beam_blank_calls) == 2
        assert ("DP_EXT_SCAN_CONTROL", "Off") in sem_calls
        assert controller._external_scan_active is False
    finally:
        processor.stop()
        worker.join(timeout=1.0)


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


def test_acquire_4d_stem_waits_for_delayed_final_callbacks():
    driver = DelayedCallbackTPX3Driver()
    detector = TPX3Detector(driver)
    controller = SEMController(DAQDriver("Dev1"), detector)
    controller.daq = DummyDAQ()
    config = ScanConfig(ny=1, nx=1, dwell_time=20e-6, flyback_nx=0, flyback_duration=0.0)

    data = acquire_4d_stem_from_detector(controller, config, ky=4, kx=4, threshold=10)

    assert driver.end_calls >= 1
    assert driver.stop_calls == 1
    assert data.shape == (1, 1, 4, 4)
    assert float(np.sum(data)) == 1.0
