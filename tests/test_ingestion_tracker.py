import threading
import time

from core.ingestion_tracker import IngestionTracker


def test_idle_tracker_does_not_block():
    tracker = IngestionTracker()
    start = time.monotonic()
    assert tracker.wait_until_idle(timeout=5) is True
    assert time.monotonic() - start < 0.5


def test_wait_blocks_until_pending_job_finishes():
    tracker = IngestionTracker()
    tracker.start()

    def finish_later():
        time.sleep(0.3)
        tracker.finish()

    threading.Thread(target=finish_later).start()
    start = time.monotonic()
    assert tracker.wait_until_idle(timeout=5) is True
    assert time.monotonic() - start >= 0.25
    assert tracker.pending == 0


def test_wait_covers_every_overlapping_job():
    tracker = IngestionTracker()
    tracker.start()
    tracker.start()
    tracker.finish()
    assert tracker.wait_until_idle(timeout=0.1) is False
    tracker.finish()
    assert tracker.wait_until_idle(timeout=0.1) is True


def test_wait_times_out_while_job_runs():
    tracker = IngestionTracker()
    tracker.start()
    assert tracker.wait_until_idle(timeout=0.1) is False
    assert tracker.pending == 1


def test_extra_finish_does_not_go_negative():
    tracker = IngestionTracker()
    tracker.finish()
    assert tracker.pending == 0
