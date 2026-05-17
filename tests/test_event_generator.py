"""Tests for converting tracks into persisted events."""

from datetime import datetime, timedelta

import numpy as np

from ni.events.generator import EventGenerator
from ni.events.store import EventStore
from ni.inference.tracker import Track, TrackState


def test_event_generator_uses_track_timestamps(tmp_path):
    store = EventStore(db_path=str(tmp_path / "events.db"))
    generator = EventGenerator(store=store, save_thumbnails=False)
    start = datetime(2026, 5, 17, 8, 0, 0)

    track = Track(
        track_id=1,
        class_id=0,
        class_name="person",
        state=TrackState.DELETED,
        bbox_history=[
            np.array([0, 0, 10, 10]),
            np.array([1, 1, 11, 11]),
            np.array([2, 2, 12, 12]),
            np.array([3, 3, 13, 13]),
        ],
        confidence_history=[0.7, 0.8, 0.9, 0.85],
        frame_numbers=[0, 1, 2, 3],
        timestamp_history=[
            start,
            start + timedelta(seconds=1),
            start + timedelta(seconds=2),
            start + timedelta(seconds=3),
        ],
    )

    events = generator.process_deleted_tracks([track], "front_door", fps=1.0)

    assert len(events) == 1
    assert events[0].entered_at == start
    assert events[0].exited_at == start + timedelta(seconds=3)
    assert events[0].duration_sec == 3.0
