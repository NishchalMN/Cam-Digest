"""Tests for ByteTrack tracker and Kalman filter."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from ni.inference.detection import Detection, DetectionResult
from ni.inference.kalman import KalmanBoxTracker
from ni.inference.tracker import ByteTracker, TrackState, _iou

# ── IoU helper ─────────────────────────────────────────────────────────


class TestIoU:
    def test_perfect_overlap(self):
        box = np.array([0, 0, 10, 10])
        assert _iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = np.array([0, 0, 10, 10])
        b = np.array([20, 20, 30, 30])
        assert _iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = np.array([0, 0, 10, 10])
        b = np.array([5, 5, 15, 15])
        # intersection: 5x5=25, union: 100+100-25=175
        assert _iou(a, b) == pytest.approx(25.0 / 175.0, abs=1e-6)

    def test_one_inside_other(self):
        outer = np.array([0, 0, 20, 20])
        inner = np.array([5, 5, 15, 15])
        # intersection: 100, union: 400+100-100=400
        assert _iou(outer, inner) == pytest.approx(100.0 / 400.0, abs=1e-6)


# ── Kalman filter ──────────────────────────────────────────────────────


class TestKalmanBoxTracker:
    def setup_method(self):
        # Reset the global ID counter between tests
        KalmanBoxTracker._count = 0

    def test_initial_state(self):
        bbox = np.array([10, 20, 50, 60])
        kf = KalmanBoxTracker(bbox)
        state = kf.get_state()
        np.testing.assert_allclose(state, bbox, atol=1e-6)

    def test_predict_moves_forward(self):
        bbox = np.array([10, 20, 50, 60])
        kf = KalmanBoxTracker(bbox)
        pred = kf.predict()
        # With zero initial velocity, prediction should stay near initial bbox
        np.testing.assert_allclose(pred, bbox, atol=1.0)
        assert kf.time_since_update == 1

    def test_update_resets_time_since_update(self):
        bbox = np.array([10, 20, 50, 60])
        kf = KalmanBoxTracker(bbox)
        kf.predict()
        assert kf.time_since_update == 1
        kf.update(np.array([12, 22, 52, 62]))
        assert kf.time_since_update == 0
        assert kf.hits == 2

    def test_velocity_estimation(self):
        """After consistent motion, Kalman should predict in that direction."""
        kf = KalmanBoxTracker(np.array([0, 0, 10, 10]))
        # Simulate object moving right by 5px per frame
        for i in range(1, 10):
            kf.predict()
            kf.update(np.array([i * 5, 0, i * 5 + 10, 10]))

        # Predict next frame without update — should extrapolate rightward
        pred = kf.predict()
        assert pred[0] > 40  # x1 should have moved right past 40

    def test_unique_ids(self):
        kf1 = KalmanBoxTracker(np.array([0, 0, 10, 10]))
        kf2 = KalmanBoxTracker(np.array([20, 20, 30, 30]))
        assert kf1.id != kf2.id


# ── ByteTracker ────────────────────────────────────────────────────────


def _make_det(x1, y1, x2, y2, conf, class_id=0, class_name="person"):
    return Detection(
        bbox=(x1, y1, x2, y2),
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
    )


def _make_result(dets, frame_num=0, camera_id="cam1", captured_at=None):
    return DetectionResult(
        camera_id=camera_id,
        frame_number=frame_num,
        timestamp=float(frame_num),
        captured_at=captured_at or datetime(2026, 5, 17, 12, 0, 0) + timedelta(seconds=frame_num),
        detections=dets,
    )


class TestByteTracker:
    def setup_method(self):
        KalmanBoxTracker._count = 0

    def test_create_track_from_high_conf_detection(self):
        tracker = ByteTracker()
        result = _make_result([_make_det(0, 0, 50, 50, 0.9)])
        active = tracker.update(result)
        assert len(active) == 1
        assert active[0].class_name == "person"
        assert active[0].state == TrackState.TENTATIVE

    def test_track_confirms_after_min_hits(self):
        tracker = ByteTracker(min_hits_to_confirm=3)
        det = _make_det(0, 0, 50, 50, 0.9)
        for i in range(3):
            tracker.update(_make_result([det], frame_num=i))

        active = tracker.active_tracks
        assert any(t.state == TrackState.CONFIRMED for t in active)

    def test_track_deleted_after_max_lost(self):
        tracker = ByteTracker(max_lost_frames=5)
        # Create a track
        tracker.update(_make_result([_make_det(0, 0, 50, 50, 0.9)], frame_num=0))

        # Send empty frames until it gets deleted
        for i in range(1, 10):
            tracker.update(_make_result([], frame_num=i))

        deleted = tracker.pop_deleted_tracks()
        assert len(deleted) >= 1

    def test_low_conf_detections_ignored_for_new_tracks(self):
        """Low-confidence detections should NOT create new tracks."""
        tracker = ByteTracker(high_threshold=0.6, low_threshold=0.1)
        result = _make_result([_make_det(0, 0, 50, 50, 0.3)])
        active = tracker.update(result)
        assert len(active) == 0

    def test_two_stage_association(self):
        """
        Stage 2: a low-conf detection should match an existing track
        that wasn't matched in stage 1.
        """
        tracker = ByteTracker(high_threshold=0.6, low_threshold=0.1)

        # Frame 0: create track with high-conf detection
        tracker.update(_make_result([_make_det(100, 100, 200, 200, 0.9)], frame_num=0))

        # Frame 1: same location but low confidence (simulating occlusion)
        active = tracker.update(_make_result([_make_det(102, 102, 202, 202, 0.3)], frame_num=1))

        # Track should still exist (matched via stage 2)
        assert len(active) >= 1
        # Should have 2 frames of history
        assert len(active[0].frame_numbers) == 2

    def test_multiple_objects_tracked_separately(self):
        tracker = ByteTracker()
        dets = [
            _make_det(0, 0, 50, 50, 0.9, class_id=0, class_name="person"),
            _make_det(200, 200, 300, 300, 0.8, class_id=2, class_name="car"),
        ]
        active = tracker.update(_make_result(dets, frame_num=0))
        assert len(active) == 2

    def test_pop_deleted_tracks_clears_list(self):
        tracker = ByteTracker(max_lost_frames=2)
        tracker.update(_make_result([_make_det(0, 0, 50, 50, 0.9)], frame_num=0))
        for i in range(1, 6):
            tracker.update(_make_result([], frame_num=i))

        deleted = tracker.pop_deleted_tracks()
        assert len(deleted) >= 1

        # Second call should return empty
        deleted2 = tracker.pop_deleted_tracks()
        assert len(deleted2) == 0

    def test_flush_active_tracks_finalizes_confirmed_tracks(self):
        tracker = ByteTracker(min_hits_to_confirm=2)
        for i in range(2):
            tracker.update(_make_result([_make_det(0, 0, 50, 50, 0.9)], frame_num=i))

        flushed = tracker.flush_active_tracks()

        assert len(flushed) == 1
        assert flushed[0].state == TrackState.DELETED
        assert tracker.active_tracks == []

    def test_flush_active_tracks_ignores_tentative_by_default(self):
        tracker = ByteTracker(min_hits_to_confirm=3)
        tracker.update(_make_result([_make_det(0, 0, 50, 50, 0.9)], frame_num=0))

        flushed = tracker.flush_active_tracks()

        assert flushed == []
        assert len(tracker.active_tracks) == 1

    def test_track_preserves_frame_timestamps(self):
        tracker = ByteTracker(min_hits_to_confirm=2)
        start = datetime(2026, 5, 17, 12, 0, 0)
        for i in range(2):
            tracker.update(
                _make_result(
                    [_make_det(0, 0, 50, 50, 0.9)],
                    frame_num=i,
                    captured_at=start + timedelta(seconds=i),
                )
            )

        flushed = tracker.flush_active_tracks()

        assert flushed[0].timestamp_history == [
            start,
            start + timedelta(seconds=1),
        ]

    def test_iou_matrix_computation(self):
        track_boxes = [np.array([0, 0, 10, 10]), np.array([20, 20, 30, 30])]
        det_boxes = [np.array([0, 0, 10, 10]), np.array([50, 50, 60, 60])]
        iou = ByteTracker._compute_iou_matrix(track_boxes, det_boxes)
        assert iou.shape == (2, 2)
        assert iou[0, 0] == pytest.approx(1.0)
        assert iou[0, 1] == pytest.approx(0.0)
        assert iou[1, 0] == pytest.approx(0.0)
        assert iou[1, 1] == pytest.approx(0.0)

    def test_linear_assignment_greedy(self):
        iou = np.array(
            [
                [0.8, 0.1],
                [0.1, 0.7],
            ]
        )
        mt, md, ut, ud = ByteTracker._linear_assignment(iou, threshold=0.3)
        assert set(zip(mt, md)) == {(0, 0), (1, 1)}
        assert ut == []
        assert ud == []
