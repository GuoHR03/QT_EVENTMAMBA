from collections import deque
import threading
import weakref

import numpy as np
import pytest

from backend.latest_frame import LatestFrameMailbox


def mailbox_with_scheduler(clock=None):
    wakes, frames = deque(), []
    mailbox = LatestFrameMailbox(lambda: wakes.append(mailbox.drain), clock=clock)
    token = mailbox.begin_source(lambda image, timestamp: frames.append((image, timestamp)))
    return mailbox, token, wakes, frames


def test_burst_retains_latest_frame_timestamp_and_only_one_notification():
    mailbox, token, wakes, frames = mailbox_with_scheduler()
    epoch = 1_650_973_019_494_464
    for index in range(10000):
        mailbox.submit(token, index, epoch + index)
    assert len(wakes) == 1
    assert frames == []
    wakes.popleft()()
    assert frames == [(9999, epoch + 9999)]
    assert len(wakes) == 0


def test_overwritten_images_are_released_without_waiting_for_ui():
    mailbox, token, wakes, frames = mailbox_with_scheduler()
    old_image = np.zeros((720, 1280, 3), np.uint8)
    old_reference = weakref.ref(old_image)
    mailbox.submit(token, old_image, 1)
    del old_image
    latest = np.ones((720, 1280, 3), np.uint8)
    mailbox.submit(token, latest, 2)
    assert old_reference() is None
    wakes.popleft()()
    assert frames[0][0] is latest


def test_new_arrivals_during_painting_schedule_once_and_deliver_latest():
    mailbox, token, wakes, frames = mailbox_with_scheduler()

    def paint(image, timestamp):
        frames.append((image, timestamp))
        if timestamp == 1:
            for index in range(2, 101):
                mailbox.submit(token, index, index)
            assert len(wakes) == 0

    token = mailbox.begin_source(paint)
    mailbox.submit(token, 1, 1)
    wakes.popleft()()
    assert len(wakes) == 1
    wakes.popleft()()
    assert frames == [(1, 1), (100, 100)]


def test_stop_and_restart_reject_old_frames_and_reuse_pending_wakeup():
    mailbox, old_token, wakes, frames = mailbox_with_scheduler()
    mailbox.submit(old_token, "old", 100)
    mailbox.clear()
    assert not mailbox.submit(old_token, "late old", 200)
    new_token = mailbox.begin_source(lambda image, timestamp: frames.append((image, timestamp)))
    mailbox.submit(new_token, "new", 10)
    assert not mailbox.submit(old_token, "stale overwrite", 300)
    assert len(wakes) == 1
    wakes.popleft()()
    assert frames == [("new", 10)]


def test_stopping_with_pending_wakeup_does_not_draw_a_frame():
    mailbox, token, wakes, frames = mailbox_with_scheduler()
    mailbox.submit(token, "pending", 1)
    mailbox.clear()
    wakes.popleft()()
    assert frames == []


def test_render_failure_releases_notification_reservation():
    mailbox, token, wakes, frames = mailbox_with_scheduler()

    def failing_paint(image, timestamp):
        raise ValueError("paint failed")

    token = mailbox.begin_source(failing_paint)
    mailbox.submit(token, "first", 1)
    with pytest.raises(ValueError, match="paint failed"):
        wakes.popleft()()
    token = mailbox.begin_source(lambda image, timestamp: frames.append((image, timestamp)))
    mailbox.submit(token, "retry", 2)
    assert len(wakes) == 1
    wakes.popleft()()
    assert frames == [("retry", 2)]


def test_producer_and_ui_drainer_do_not_lose_final_wakeup():
    mailbox, token, wakes, frames = mailbox_with_scheduler()
    done = threading.Event()

    def produce():
        for index in range(5000):
            mailbox.submit(token, index, index)
        done.set()

    worker = threading.Thread(target=produce)
    worker.start()
    while not done.is_set() or wakes:
        if wakes:
            wakes.popleft()()
        else:
            done.wait(.001)
    worker.join(1)
    assert not worker.is_alive()
    assert frames[-1] == (4999, 4999)
    assert all(frames[i][1] < frames[i+1][1] for i in range(len(frames)-1))


def test_delivery_metrics_measure_latest_frame_wait_and_reset_interval():
    now = [1.0]
    mailbox = LatestFrameMailbox(lambda: None, clock=lambda: now[0])
    token = mailbox.begin_source(lambda *_: None)
    mailbox.submit(token, "old", 100)
    now[0] = 2.0
    mailbox.submit(token, "latest", 200)
    now[0] = 2.125
    mailbox.drain()
    metrics = mailbox.take_metrics()
    assert (metrics.submitted, metrics.overwritten, metrics.delivered) == (2, 1, 1)
    assert metrics.wait_p95_ms == 125.0
    assert metrics.overwrite_percent == 50.0
    assert "mailbox wait p95=125.00 ms" in metrics.format_log()
    empty = mailbox.take_metrics()
    assert (empty.submitted, empty.overwritten, empty.delivered, empty.wait_p95_ms) == (0, 0, 0, 0)


def test_delivery_metrics_disabled_by_default():
    mailbox, token, wakes, frames = mailbox_with_scheduler()
    mailbox.submit(token, "old", 1)
    mailbox.submit(token, "new", 2)
    wakes.popleft()()
    assert frames == [("new", 2)]
    assert mailbox.take_metrics() is None


def test_delivery_metrics_do_not_count_source_changes_as_overload():
    mailbox, token, wakes, frames = mailbox_with_scheduler(clock=lambda: 1.0)
    mailbox.submit(token, "old", 1)
    mailbox.clear()
    assert not mailbox.submit(token, "stale", 2)
    token = mailbox.begin_source(lambda *_: None)
    mailbox.submit(token, "new", 3)
    wakes.popleft()()
    metrics = mailbox.take_metrics()
    assert (metrics.submitted, metrics.overwritten, metrics.delivered) == (2, 0, 1)
