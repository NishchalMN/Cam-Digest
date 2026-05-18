"""Tests for track quality scoring."""

from datetime import datetime, timedelta

import numpy as np

from ni.behavior.quality import score_track_quality
from ni.inference.tracker import Track, TrackState


def test_quality_scores_stable_track_high_enough_for_claims():
    start = datetime(2026, 5, 17, 8, 0, 0)
    track = Track(
        track_id=1,
        class_id=0,
        class_name="person",
        state=TrackState.DELETED,
        bbox_history=[np.array([i, i, i + 20, i + 40], dtype=float) for i in range(8)],
        confidence_history=[0.9] * 8,
        frame_numbers=list(range(8)),
        timestamp_history=[start + timedelta(seconds=i) for i in range(8)],
    )

    quality = score_track_quality(track, fps=1.0)

    assert quality.level == "high"
    assert quality.score >= 0.75
    assert quality.reasons == ["sufficient_track_evidence"]


def test_quality_flags_short_track():
    track = Track(
        track_id=2,
        class_id=0,
        class_name="person",
        state=TrackState.DELETED,
        bbox_history=[np.array([0, 0, 10, 10], dtype=float)],
        confidence_history=[0.9],
        frame_numbers=[0],
    )

    quality = score_track_quality(track, fps=1.0)

    assert quality.level == "low"
    assert "too_few_observations" in quality.reasons
