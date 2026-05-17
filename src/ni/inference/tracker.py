"""
ByteTrack multi-object tracker.

ByteTrack's key insight: use LOW-confidence detections too, not just high ones.
Standard trackers discard detections below the confidence threshold. ByteTrack
does two-stage association:

  Stage 1: match HIGH-confidence detections to existing tracks using IoU
  Stage 2: match remaining UNMATCHED tracks to LOW-confidence detections

This recovers occluded or partially visible objects that produce low-confidence
detections. Without stage 2, these objects get lost and create fragmented tracks.

Reference: "ByteTrack: Multi-Object Tracking by Associating Every Detection Box"
           Zhang et al., ECCV 2022
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto

import numpy as np

from ni.inference.detection import Detection, DetectionResult
from ni.inference.kalman import KalmanBoxTracker

logger = logging.getLogger(__name__)


class TrackState(Enum):
    TENTATIVE = auto()  # new track, not yet confirmed (might be noise)
    CONFIRMED = auto()  # seen enough times to be real
    LOST = auto()  # not matched for a few frames (still trackable)
    DELETED = auto()  # lost for too long, removed


@dataclass
class Track:
    """A tracked object across multiple frames."""

    track_id: int
    class_id: int
    class_name: str
    state: TrackState = TrackState.TENTATIVE
    bbox_history: list[np.ndarray] = field(default_factory=list)
    confidence_history: list[float] = field(default_factory=list)
    frame_numbers: list[int] = field(default_factory=list)
    timestamp_history: list[datetime] = field(default_factory=list)

    # Kalman filter (set after creation)
    _kalman: KalmanBoxTracker | None = field(default=None, repr=False)

    @property
    def latest_bbox(self) -> np.ndarray | None:
        return self.bbox_history[-1] if self.bbox_history else None

    @property
    def best_confidence(self) -> float:
        return max(self.confidence_history) if self.confidence_history else 0.0

    @property
    def best_frame_idx(self) -> int:
        """Index in history of the highest-confidence detection (for thumbnail)."""
        if not self.confidence_history:
            return 0
        return int(np.argmax(self.confidence_history))

    @property
    def duration_frames(self) -> int:
        if len(self.frame_numbers) < 2:
            return 0
        return self.frame_numbers[-1] - self.frame_numbers[0]


class ByteTracker:
    """
    ByteTrack multi-object tracker.

    Usage:
        tracker = ByteTracker()
        for detection_result in detection_stream:
            active_tracks = tracker.update(detection_result)
            # active_tracks: list of Track objects currently being tracked
    """

    def __init__(
        self,
        high_threshold: float = 0.6,
        low_threshold: float = 0.1,
        match_threshold: float = 0.3,
        max_lost_frames: int = 30,
        min_hits_to_confirm: int = 3,
    ):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.match_threshold = match_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits_to_confirm = min_hits_to_confirm

        self._tracks: list[Track] = []
        self._deleted_tracks: list[Track] = []  # recently deleted, for event generation

    @property
    def active_tracks(self) -> list[Track]:
        """Tracks that are TENTATIVE or CONFIRMED (not LOST or DELETED)."""
        return [t for t in self._tracks if t.state in (TrackState.TENTATIVE, TrackState.CONFIRMED)]

    @property
    def all_tracks(self) -> list[Track]:
        return list(self._tracks)

    def pop_deleted_tracks(self) -> list[Track]:
        """Return and clear the list of recently deleted tracks."""
        deleted = self._deleted_tracks
        self._deleted_tracks = []
        return deleted

    def flush_active_tracks(self, confirmed_only: bool = True) -> list[Track]:
        """
        Finalize tracks that are still alive.

        Live RTSP streams naturally delete tracks when objects leave the frame.
        Finite video files can end while objects are still active, so demos and
        offline evaluation need an explicit flush step to create final events.
        """
        if confirmed_only:
            flushed = [t for t in self._tracks if t.state == TrackState.CONFIRMED]
        else:
            flushed = [t for t in self._tracks if t.state != TrackState.DELETED]

        for track in flushed:
            track.state = TrackState.DELETED

        flushed_ids = {id(t) for t in flushed}
        self._tracks = [t for t in self._tracks if id(t) not in flushed_ids]
        return flushed

    def update(self, detection_result: DetectionResult) -> list[Track]:
        """
        Process one frame's detections and return active tracks.

        Algorithm:
          1. Predict new positions for all existing tracks (Kalman)
          2. Split detections into HIGH and LOW confidence
          3. Stage 1: match HIGH detections to tracks using IoU
          4. Stage 2: match unmatched tracks to LOW detections
          5. Create new tracks for unmatched HIGH detections
          6. Age out LOST tracks that haven't been seen
        """
        detections = detection_result.detections
        frame_num = detection_result.frame_number

        # ── Step 1: Predict ─────────────────────────────────────────────
        for track in self._tracks:
            if track._kalman:
                track._kalman.predict()

        # ── Step 2: Split detections ────────────────────────────────────
        high_dets = []
        low_dets = []
        high_indices = []
        low_indices = []

        for i, det in enumerate(detections):
            if det.confidence >= self.high_threshold:
                high_dets.append(det)
                high_indices.append(i)
            elif det.confidence >= self.low_threshold:
                low_dets.append(det)
                low_indices.append(i)

        # ── Step 3: Match HIGH detections to tracks ─────────────────────
        unmatched_tracks = list(range(len(self._tracks)))
        unmatched_high = list(range(len(high_dets)))

        if self._tracks and high_dets:
            iou_matrix = self._compute_iou_matrix(
                [t._kalman.get_state() for t in self._tracks if t._kalman],
                [np.array(d.bbox) for d in high_dets],
            )

            matched_t, matched_d, unmatched_tracks, unmatched_high = self._linear_assignment(
                iou_matrix, self.match_threshold
            )

            for t_idx, d_idx in zip(matched_t, matched_d):
                self._update_track(
                    self._tracks[t_idx],
                    high_dets[d_idx],
                    frame_num,
                    detection_result.captured_at,
                )

        # ── Step 4: Match remaining tracks to LOW detections ────────────
        if unmatched_tracks and low_dets:
            remaining_tracks = [self._tracks[i] for i in unmatched_tracks]
            iou_matrix = self._compute_iou_matrix(
                [t._kalman.get_state() for t in remaining_tracks if t._kalman],
                [np.array(d.bbox) for d in low_dets],
            )

            matched_t, matched_d, still_unmatched_t, _ = self._linear_assignment(
                iou_matrix, self.match_threshold
            )

            for t_idx, d_idx in zip(matched_t, matched_d):
                self._update_track(
                    remaining_tracks[t_idx],
                    low_dets[d_idx],
                    frame_num,
                    detection_result.captured_at,
                )

            # Update unmatched_tracks to only the truly unmatched ones
            unmatched_tracks = [unmatched_tracks[i] for i in still_unmatched_t]

        # ── Step 5: Create new tracks for unmatched HIGH detections ─────
        for d_idx in unmatched_high:
            self._create_track(high_dets[d_idx], frame_num, detection_result.captured_at)

        # ── Step 6: Handle unmatched tracks (age out lost ones) ─────────
        for t_idx in unmatched_tracks:
            track = self._tracks[t_idx]
            if track._kalman and track._kalman.time_since_update > self.max_lost_frames:
                track.state = TrackState.DELETED
            elif track.state == TrackState.CONFIRMED:
                track.state = TrackState.LOST

        # Move deleted tracks to the deleted list and remove from active
        newly_deleted = [t for t in self._tracks if t.state == TrackState.DELETED]
        self._deleted_tracks.extend(newly_deleted)
        self._tracks = [t for t in self._tracks if t.state != TrackState.DELETED]

        return self.active_tracks

    def _update_track(
        self,
        track: Track,
        det: Detection,
        frame_num: int,
        captured_at: datetime,
    ) -> None:
        """Update a track with a matched detection."""
        bbox = np.array(det.bbox)
        track._kalman.update(bbox)
        track.bbox_history.append(bbox)
        track.confidence_history.append(det.confidence)
        track.frame_numbers.append(frame_num)
        track.timestamp_history.append(captured_at)

        if track.state == TrackState.TENTATIVE and track._kalman.hits >= self.min_hits_to_confirm:
            track.state = TrackState.CONFIRMED
        elif track.state == TrackState.LOST:
            track.state = TrackState.CONFIRMED

    def _create_track(self, det: Detection, frame_num: int, captured_at: datetime) -> None:
        """Create a new track from an unmatched detection."""
        bbox = np.array(det.bbox)
        kalman = KalmanBoxTracker(bbox)
        track = Track(
            track_id=kalman.id,
            class_id=det.class_id,
            class_name=det.class_name,
            state=TrackState.TENTATIVE,
            bbox_history=[bbox],
            confidence_history=[det.confidence],
            frame_numbers=[frame_num],
            timestamp_history=[captured_at],
            _kalman=kalman,
        )
        self._tracks.append(track)

    @staticmethod
    def _compute_iou_matrix(
        track_boxes: list[np.ndarray],
        det_boxes: list[np.ndarray],
    ) -> np.ndarray:
        """Compute IoU matrix between track predictions and detection boxes."""
        n_tracks = len(track_boxes)
        n_dets = len(det_boxes)
        iou_matrix = np.zeros((n_tracks, n_dets), dtype=np.float64)

        for t in range(n_tracks):
            for d in range(n_dets):
                iou_matrix[t, d] = _iou(track_boxes[t], det_boxes[d])

        return iou_matrix

    @staticmethod
    def _linear_assignment(
        iou_matrix: np.ndarray,
        threshold: float,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """
        Greedy matching (not Hungarian — simpler and fast enough for our scale).

        For each track, find the detection with highest IoU above threshold.
        Returns (matched_track_ids, matched_det_ids, unmatched_tracks, unmatched_dets).
        """
        n_tracks, n_dets = iou_matrix.shape
        matched_t = []
        matched_d = []
        used_dets = set()

        # Sort tracks by their best IoU match (descending) for greedy assignment
        track_order = []
        for t in range(n_tracks):
            best_iou = iou_matrix[t].max() if n_dets > 0 else 0
            track_order.append((best_iou, t))
        track_order.sort(reverse=True)

        for _, t in track_order:
            best_d = -1
            best_val = threshold
            for d in range(n_dets):
                if d not in used_dets and iou_matrix[t, d] > best_val:
                    best_val = iou_matrix[t, d]
                    best_d = d

            if best_d >= 0:
                matched_t.append(t)
                matched_d.append(best_d)
                used_dets.add(best_d)

        unmatched_tracks = [t for t in range(n_tracks) if t not in matched_t]
        unmatched_dets = [d for d in range(n_dets) if d not in used_dets]

        return matched_t, matched_d, unmatched_tracks, unmatched_dets


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    return inter / max(union, 1e-6)
