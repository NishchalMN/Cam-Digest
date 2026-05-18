"""Tests for SQLite event store and Event model."""

from datetime import datetime, timedelta

import pytest

from ni.events.models import Event
from ni.events.store import EventStore


@pytest.fixture
def store(tmp_path):
    """Create an EventStore with a temporary database."""
    db_path = tmp_path / "test_events.db"
    return EventStore(db_path=str(db_path))


def _make_event(
    camera_id="cam1",
    track_id=1,
    class_name="person",
    confidence=0.9,
    entered_at=None,
    duration_sec=5.0,
):
    return Event(
        camera_id=camera_id,
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        entered_at=entered_at or datetime.utcnow(),
        exited_at=datetime.utcnow(),
        duration_sec=duration_sec,
    )


class TestEventStore:
    def test_insert_and_count(self, store):
        event = _make_event()
        event_id = store.insert(event)
        assert event_id >= 1
        assert store.count() == 1

    def test_insert_multiple(self, store):
        for i in range(5):
            store.insert(_make_event(track_id=i))
        assert store.count() == 5

    def test_get_events_all(self, store):
        for i in range(3):
            store.insert(_make_event(track_id=i, class_name="person"))
        events = store.get_events()
        assert len(events) == 3
        # Should be ordered by entered_at DESC
        assert all(isinstance(e, Event) for e in events)

    def test_get_events_filter_camera(self, store):
        store.insert(_make_event(camera_id="cam1"))
        store.insert(_make_event(camera_id="cam2"))
        store.insert(_make_event(camera_id="cam1"))

        cam1 = store.get_events(camera_id="cam1")
        assert len(cam1) == 2
        assert all(e.camera_id == "cam1" for e in cam1)

    def test_get_events_filter_class(self, store):
        store.insert(_make_event(class_name="person"))
        store.insert(_make_event(class_name="car"))
        store.insert(_make_event(class_name="person"))

        persons = store.get_events(class_name="person")
        assert len(persons) == 2

    def test_get_events_filter_time_range(self, store):
        now = datetime.utcnow()
        store.insert(_make_event(entered_at=now - timedelta(hours=2)))
        store.insert(_make_event(entered_at=now - timedelta(hours=1)))
        store.insert(_make_event(entered_at=now))

        recent = store.get_events(start=now - timedelta(minutes=90))
        assert len(recent) == 2

    def test_get_events_limit(self, store):
        for i in range(10):
            store.insert(_make_event(track_id=i))
        events = store.get_events(limit=3)
        assert len(events) == 3

    def test_get_event_counts(self, store):
        store.insert(_make_event(class_name="person"))
        store.insert(_make_event(class_name="person"))
        store.insert(_make_event(class_name="car"))
        store.insert(_make_event(class_name="dog"))

        counts = store.get_event_counts()
        assert counts["person"] == 2
        assert counts["car"] == 1
        assert counts["dog"] == 1

    def test_get_recent(self, store):
        for i in range(5):
            store.insert(_make_event(track_id=i))
        recent = store.get_recent(limit=3)
        assert len(recent) == 3

    def test_empty_store(self, store):
        assert store.count() == 0
        assert store.get_events() == []
        assert store.get_event_counts() == {}

    def test_wal_mode_enabled(self, store):
        """Verify WAL journal mode is set."""
        with store._connect() as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode == "wal"

    def test_event_roundtrip_preserves_fields(self, store):
        """Insert an event and read it back — all fields should match."""
        now = datetime.utcnow()
        original = Event(
            camera_id="cam_front",
            track_id=42,
            class_name="car",
            confidence=0.85,
            bbox_json="[10, 20, 300, 400]",
            thumbnail_path="/tmp/thumb.jpg",
            evidence_json='{"start": "/tmp/start.jpg"}',
            behavior_json='{"facts": [{"type": "appeared"}]}',
            quality_json='{"score": 0.8, "level": "high"}',
            entered_at=now,
            exited_at=now,
            duration_sec=12.5,
            action_label="parked",
            action_confidence=0.7,
        )
        event_id = store.insert(original)

        events = store.get_events(camera_id="cam_front")
        assert len(events) == 1
        e = events[0]
        assert e.id == event_id
        assert e.camera_id == "cam_front"
        assert e.track_id == 42
        assert e.class_name == "car"
        assert e.confidence == pytest.approx(0.85)
        assert e.bbox_json == "[10, 20, 300, 400]"
        assert e.thumbnail_path == "/tmp/thumb.jpg"
        assert e.evidence_json == '{"start": "/tmp/start.jpg"}'
        assert e.behavior_json == '{"facts": [{"type": "appeared"}]}'
        assert e.quality_json == '{"score": 0.8, "level": "high"}'
        assert e.duration_sec == pytest.approx(12.5)
        assert e.action_label == "parked"
        assert e.action_confidence == pytest.approx(0.7)
