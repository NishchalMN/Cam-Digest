"""
Ring buffer for decoded video frames.

Uses collections.deque(maxlen=N) which is:
- Thread-safe for single-producer, single-consumer (GIL protects append/pop)
- O(1) append — automatically evicts oldest when full
- Fixed memory: N frames × frame_size_bytes, no growth

Each entry stores the frame AND a timestamp, so consumers know how stale it is.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    """A decoded video frame with metadata."""

    data: np.ndarray  # BGR uint8, shape (H, W, 3)
    timestamp: float  # time.monotonic() when frame was captured
    camera_id: str
    frame_number: int
    captured_at: datetime  # wall-clock time for event/digest timestamps


class FrameBuffer:
    """
    Fixed-size ring buffer for video frames.

    Producer (reader thread) calls put() — if full, oldest frame is silently dropped.
    Consumer (inference) calls get_latest() — returns most recent frame without removing it,
    or None if buffer is empty.
    """

    def __init__(self, maxlen: int = 3):
        self._buffer: deque[Frame] = deque(maxlen=maxlen)
        self._total_produced: int = 0
        self._total_dropped: int = 0

    def put(self, frame: Frame) -> None:
        """Add a frame. If buffer is full, oldest is automatically dropped."""
        was_full = len(self._buffer) == self._buffer.maxlen
        self._buffer.append(frame)
        self._total_produced += 1
        if was_full:
            self._total_dropped += 1

    def get_latest(self) -> Frame | None:
        """Return the most recent frame without removing it. None if empty."""
        if not self._buffer:
            return None
        return self._buffer[-1]

    def get_and_clear(self) -> Frame | None:
        """Return the most recent frame and clear the buffer. Useful for batch inference."""
        if not self._buffer:
            return None
        frame = self._buffer[-1]
        self._buffer.clear()
        return frame

    @property
    def size(self) -> int:
        return len(self._buffer)

    @property
    def stats(self) -> dict:
        """Buffer statistics for monitoring."""
        latest = self._buffer[-1] if self._buffer else None
        return {
            "current_size": len(self._buffer),
            "max_size": self._buffer.maxlen,
            "total_produced": self._total_produced,
            "total_dropped": self._total_dropped,
            "drop_rate": self._total_dropped / max(self._total_produced, 1),
            "latest_age_sec": time.monotonic() - latest.timestamp if latest else None,
        }
