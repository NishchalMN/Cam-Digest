"""Track quality scoring for digest claim gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ni.inference.tracker import Track


@dataclass(frozen=True, slots=True)
class TrackQuality:
    """A compact quality score for one finalized track."""

    score: float
    level: str
    observation_count: int
    duration_sec: float
    mean_center_jump: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def score_track_quality(track: Track, fps: float = 5.0) -> TrackQuality:
    """Score whether a track can support temporal claims in a digest."""
    observation_count = len(track.bbox_history)
    duration_sec = _duration_seconds(track, fps)
    mean_jump = _mean_center_jump(track)

    observation_score = min(1.0, observation_count / 8.0)
    duration_score = min(1.0, duration_sec / 3.0)
    smoothness_score = max(0.0, 1.0 - min(mean_jump / 3.0, 1.0))
    evidence_score = 1.0 if observation_count >= 3 else 0.4

    score = (
        0.35 * observation_score
        + 0.25 * duration_score
        + 0.25 * smoothness_score
        + 0.15 * evidence_score
    )
    reasons = _quality_reasons(observation_count, duration_sec, mean_jump)
    level = "high" if score >= 0.75 else "medium" if score >= 0.45 else "low"

    return TrackQuality(
        score=round(score, 3),
        level=level,
        observation_count=observation_count,
        duration_sec=round(duration_sec, 3),
        mean_center_jump=round(mean_jump, 3),
        reasons=reasons,
    )


def _duration_seconds(track: Track, fps: float) -> float:
    if len(track.timestamp_history) >= 2:
        return max(0.0, (track.timestamp_history[-1] - track.timestamp_history[0]).total_seconds())
    if len(track.frame_numbers) >= 2:
        return max(0.0, (track.frame_numbers[-1] - track.frame_numbers[0]) / max(fps, 1e-6))
    return 0.0


def _mean_center_jump(track: Track) -> float:
    if len(track.bbox_history) < 2:
        return 0.0

    jumps = []
    for prev, cur in zip(track.bbox_history, track.bbox_history[1:]):
        prev_center = _center(prev)
        cur_center = _center(cur)
        center_dist = float(np.linalg.norm(cur_center - prev_center))
        diag = max(_diag(prev), 1.0)
        jumps.append(center_dist / diag)
    return float(np.mean(jumps)) if jumps else 0.0


def _center(bbox: np.ndarray) -> np.ndarray:
    return np.array([(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0])


def _diag(bbox: np.ndarray) -> float:
    return float(np.hypot(max(0.0, bbox[2] - bbox[0]), max(0.0, bbox[3] - bbox[1])))


def _quality_reasons(observation_count: int, duration_sec: float, mean_jump: float) -> list[str]:
    reasons = []
    if observation_count < 3:
        reasons.append("too_few_observations")
    if duration_sec < 1.0:
        reasons.append("short_track")
    if mean_jump > 2.0:
        reasons.append("jumpy_bbox")
    if not reasons:
        reasons.append("sufficient_track_evidence")
    return reasons
