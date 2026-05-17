"""Tests for deterministic behavior extraction from tracks and zones."""

from datetime import datetime, timedelta

import numpy as np

from ni.behavior import Zone, analyze_track_behavior
from ni.inference.tracker import Track, TrackState


def _track(bboxes, class_name="person", start=None):
    start = start or datetime(2026, 5, 17, 8, 0, 0)
    return Track(
        track_id=1,
        class_id=0,
        class_name=class_name,
        state=TrackState.DELETED,
        bbox_history=[np.array(b, dtype=float) for b in bboxes],
        confidence_history=[0.9 for _ in bboxes],
        frame_numbers=list(range(len(bboxes))),
        timestamp_history=[start + timedelta(seconds=i) for i in range(len(bboxes))],
    )


def test_behavior_detects_zone_transition_and_pass_through():
    zones = [
        Zone("sidewalk", ((0, 0), (50, 0), (50, 100), (0, 100))),
        Zone("porch", ((50, 0), (100, 0), (100, 100), (50, 100))),
    ]
    track = _track([[10, 10, 20, 20], [65, 10, 75, 20], [70, 10, 80, 20]])

    summary = analyze_track_behavior(track, zones=zones, fps=1.0)
    facts = {fact.type for fact in summary.facts}

    assert "appeared" in facts
    assert "disappeared" in facts
    assert "entered_zone" in facts
    assert "exited_zone" in facts
    assert "pass_through" in facts
    assert summary.zones == ["sidewalk", "porch"]


def test_behavior_marks_lingering_from_duration():
    start = datetime(2026, 5, 17, 8, 0, 0)
    track = Track(
        track_id=2,
        class_id=0,
        class_name="person",
        state=TrackState.DELETED,
        bbox_history=[np.array([0, 0, 10, 10]), np.array([1, 1, 11, 11])],
        confidence_history=[0.8, 0.8],
        frame_numbers=[0, 180],
        timestamp_history=[start, start + timedelta(seconds=180)],
    )

    summary = analyze_track_behavior(track, linger_threshold_sec=120)

    assert summary.primary_label == "lingered"
    assert "lingered" in {fact.type for fact in summary.facts}


def test_behavior_without_zones_still_has_generic_activity():
    summary = analyze_track_behavior(_track([[0, 0, 10, 10], [1, 1, 11, 11]]))

    assert summary.primary_label == "person_activity"
    assert "person_activity" in {fact.type for fact in summary.facts}
