"""Tests for converting tracks into persisted events."""

import json
from datetime import datetime, timedelta
from pathlib import Path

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
    assert events[0].action_label == "person_activity"
    assert events[0].action_confidence is not None
    assert "appeared" in events[0].behavior_json
    assert "score" in events[0].quality_json


def test_event_generator_saves_start_middle_end_evidence(tmp_path):
    store = EventStore(db_path=str(tmp_path / "events.db"))
    generator = EventGenerator(
        store=store,
        media_path=str(tmp_path / "media"),
        min_duration_frames=1,
    )
    frame = np.full((80, 80, 3), 255, dtype=np.uint8)
    track = Track(
        track_id=7,
        class_id=2,
        class_name="car",
        state=TrackState.DELETED,
        bbox_history=[
            np.array([5, 5, 25, 25]),
            np.array([20, 20, 45, 45]),
            np.array([30, 30, 65, 65]),
        ],
        confidence_history=[0.7, 0.95, 0.8],
        frame_numbers=[0, 1, 2],
        timestamp_history=[
            datetime(2026, 5, 17, 9, 0, 0),
            datetime(2026, 5, 17, 9, 0, 1),
            datetime(2026, 5, 17, 9, 0, 2),
        ],
    )

    events = generator.process_deleted_tracks(
        [track],
        "driveway",
        frame_cache={0: frame, 1: frame, 2: frame},
        fps=1.0,
    )

    evidence = json.loads(events[0].evidence_json)
    assert set(evidence) == {"start", "middle", "end"}
    assert all(Path(path).exists() for path in evidence.values())
    assert events[0].thumbnail_path == evidence["middle"]
