"""Tests for the FrameBuffer ring buffer."""

import time
from datetime import datetime

import numpy as np

from ni.ingest.frame_buffer import Frame, FrameBuffer


def _make_frame(camera_id: str = "test", frame_number: int = 0) -> Frame:
    """Helper: create a small test frame."""
    return Frame(
        data=np.zeros((100, 100, 3), dtype=np.uint8),
        timestamp=time.monotonic(),
        camera_id=camera_id,
        frame_number=frame_number,
        captured_at=datetime.utcnow(),
    )


def test_empty_buffer_returns_none():
    buf = FrameBuffer(maxlen=3)
    assert buf.get_latest() is None
    assert buf.size == 0


def test_put_and_get():
    buf = FrameBuffer(maxlen=3)
    f = _make_frame(frame_number=1)
    buf.put(f)
    assert buf.get_latest() is f
    assert buf.size == 1


def test_ring_buffer_drops_oldest():
    buf = FrameBuffer(maxlen=2)
    f1 = _make_frame(frame_number=1)
    f2 = _make_frame(frame_number=2)
    f3 = _make_frame(frame_number=3)

    buf.put(f1)
    buf.put(f2)
    buf.put(f3)  # f1 should be dropped

    assert buf.size == 2
    assert buf.get_latest().frame_number == 3
    assert buf.stats["total_dropped"] == 1


def test_get_and_clear():
    buf = FrameBuffer(maxlen=5)
    buf.put(_make_frame(frame_number=1))
    buf.put(_make_frame(frame_number=2))

    frame = buf.get_and_clear()
    assert frame.frame_number == 2
    assert buf.size == 0


def test_stats():
    buf = FrameBuffer(maxlen=2)
    buf.put(_make_frame())
    buf.put(_make_frame())
    buf.put(_make_frame())  # triggers one drop

    stats = buf.stats
    assert stats["total_produced"] == 3
    assert stats["total_dropped"] == 1
    assert stats["current_size"] == 2
    assert stats["latest_age_sec"] is not None
    assert stats["latest_age_sec"] < 1.0
