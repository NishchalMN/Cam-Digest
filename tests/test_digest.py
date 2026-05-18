"""Tests for daily digest generation."""

import json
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
    thumbnail_path: str | None = None,
    evidence_json: str = "{}",
    behavior_json: str = "{}",
    quality_json: str = "{}",
    action_label: str | None = None,
):
    return Event(
        camera_id=camera_id,
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        thumbnail_path=thumbnail_path,
        evidence_json=evidence_json,
        behavior_json=behavior_json,
        quality_json=quality_json,
        action_label=action_label,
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
    assert digest.items[0].title == "Multiple person tracks at front door around 10:00 AM"
    assert digest.items[0].evidence_mode == "multi_track_grid"
    assert "multi_track_cluster" in digest.items[0].warnings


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


def test_digest_collects_behavior_facts_and_evidence(store, tmp_path):
    start = datetime(2026, 5, 17, 10, 0, 0)
    start_img = tmp_path / "start.jpg"
    middle_img = tmp_path / "middle.jpg"
    end_img = tmp_path / "end.jpg"
    for path in (start_img, middle_img, end_img):
        path.write_bytes(b"image")

    store.insert(
        _event(
            start,
            class_name="car",
            camera_id="driveway",
            thumbnail_path=str(middle_img),
            evidence_json=json.dumps(
                {"start": str(start_img), "middle": str(middle_img), "end": str(end_img)}
            ),
            behavior_json=json.dumps({"facts": [{"type": "vehicle_activity"}]}),
            quality_json=json.dumps({"score": 0.9, "level": "high"}),
            action_label="vehicle_activity",
        )
    )

    digest = DailyDigestGenerator(store).generate(start.date())
    item = digest.items[0]

    assert item.title == "Vehicle activity in driveway around 10:00 AM"
    assert item.evidence_paths == {
        "start": str(start_img),
        "middle": str(middle_img),
        "end": str(end_img),
    }
    assert item.evidence_mode == "single_track_triptych"
    assert item.representative_track_id == 1
    assert item.quality_level == "high"
    assert "vehicle_activity" in item.behavior_facts
    assert item.why_included


def test_digest_does_not_mix_start_middle_end_across_tracks(store, tmp_path):
    start = datetime(2026, 5, 17, 10, 0, 0)
    images = []
    for idx in range(3):
        path = tmp_path / f"track_{idx}.jpg"
        path.write_bytes(b"image")
        images.append(path)

    for idx, path in enumerate(images, start=1):
        store.insert(
            _event(
                start + timedelta(seconds=idx),
                track_id=idx,
                class_name="person",
                thumbnail_path=str(path),
                evidence_json=json.dumps(
                    {"start": str(path), "middle": str(path), "end": str(path)}
                ),
                quality_json=json.dumps({"score": 0.8, "level": "high"}),
            )
        )

    item = DailyDigestGenerator(store).generate(start.date()).items[0]

    assert item.evidence_mode == "multi_track_grid"
    assert set(item.evidence_paths) == {"track 1", "track 2", "track 3"}
    assert "continuous sequence" in item.summary


def test_render_text_digest_empty(store):
    day = datetime(2026, 5, 17).date()
    digest = DailyDigestGenerator(store).generate(day)

    text = render_text_digest(digest)

    assert "Raw events: 0" in text
    assert "No events found" in text
