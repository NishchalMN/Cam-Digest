"""Tests for daily digest generation."""

from datetime import datetime, timedelta

import pytest

from ni.digest import DailyDigestGenerator, render_text_digest
from ni.events.models import Event
from ni.events.store import EventStore


@pytest.fixture
def store(tmp_path):
    return EventStore(db_path=str(tmp_path / "events.db"))


def _event(
    entered_at: datetime,
    camera_id: str = "front_door",
    track_id: int = 1,
    class_name: str = "person",
    duration_sec: float = 5.0,
    confidence: float = 0.8,
):
    return Event(
        camera_id=camera_id,
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        entered_at=entered_at,
        exited_at=entered_at + timedelta(seconds=duration_sec),
        duration_sec=duration_sec,
    )


def test_digest_clusters_nearby_same_camera_same_class(store):
    start = datetime(2026, 5, 17, 10, 0, 0)
    store.insert(_event(start, track_id=1))
    store.insert(_event(start + timedelta(seconds=60), track_id=2))
    store.insert(_event(start + timedelta(seconds=120), track_id=3))

    digest = DailyDigestGenerator(store, cluster_window_sec=300).generate(start.date())

    assert digest.total_raw_events == 3
    assert digest.item_count == 1
    assert digest.items[0].event_count == 3
    assert digest.items[0].category == "person_activity"


def test_digest_splits_events_past_cluster_window(store):
    start = datetime(2026, 5, 17, 10, 0, 0)
    store.insert(_event(start, track_id=1))
    store.insert(_event(start + timedelta(minutes=20), track_id=2))

    digest = DailyDigestGenerator(store, cluster_window_sec=300).generate(start.date())

    assert digest.item_count == 2


def test_digest_splits_different_classes(store):
    start = datetime(2026, 5, 17, 10, 0, 0)
    store.insert(_event(start, track_id=1, class_name="person"))
    store.insert(_event(start + timedelta(seconds=30), track_id=2, class_name="car"))

    digest = DailyDigestGenerator(store, cluster_window_sec=300).generate(start.date())

    assert digest.item_count == 2
    assert digest.counts_by_class == {"person": 1, "car": 1}


def test_digest_marks_lingering_activity(store):
    start = datetime(2026, 5, 17, 10, 0, 0)
    store.insert(_event(start, duration_sec=180))

    digest = DailyDigestGenerator(store, linger_threshold_sec=120).generate(start.date())

    assert digest.items[0].category == "lingering"
    assert "Long person activity" in digest.items[0].title


def test_render_text_digest_empty(store):
    day = datetime(2026, 5, 17).date()
    digest = DailyDigestGenerator(store).generate(day)

    text = render_text_digest(digest)

    assert "Raw events: 0" in text
    assert "No events found" in text
