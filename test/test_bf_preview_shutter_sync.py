import threading

import numpy as np

from ptycho_sem.core.stream import BFPreviewStreamProcessor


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
