"""Extract deterministic behavior facts from tracks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ni.behavior.zones import Zone
from ni.inference.tracker import Track


@dataclass(frozen=True, slots=True)
class BehaviorFact:
    """One auditable temporal fact."""

    type: str
    zone: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class BehaviorSummary:
    """Behavior facts and a primary digest label for one finalized track."""

    primary_label: str
    facts: list[BehaviorFact]
    zones: list[str]
    duration_sec: float

    def to_dict(self) -> dict:
        return {
            "primary_label": self.primary_label,
            "facts": [asdict(f) for f in self.facts],
            "zones": self.zones,
            "duration_sec": self.duration_sec,
        }


def analyze_track_behavior(
    track: Track,
    zones: list[Zone] | None = None,
    frame_shape: tuple[int, int] | None = None,
    fps: float = 5.0,
    linger_threshold_sec: float = 120.0,
) -> BehaviorSummary:
    """Create behavior facts from a track's bbox history and timestamps."""
    duration = _duration_seconds(track, fps)
    facts = [
        BehaviorFact("appeared"),
        BehaviorFact("disappeared"),
    ]

    if track.class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}:
        facts.append(BehaviorFact("vehicle_activity"))
        primary_label = "vehicle_activity"
    elif track.class_name == "person":
        facts.append(BehaviorFact("person_activity"))
        primary_label = "person_activity"
    else:
        primary_label = f"{track.class_name}_activity"

    if duration >= linger_threshold_sec:
        facts.append(BehaviorFact("lingered", detail=f"{duration:.0f}s"))
        primary_label = "lingered"

    zone_sequence = _track_zone_sequence(track, zones or [], frame_shape)
    compact_zones = _compact_sequence(zone_sequence)
    if len(compact_zones) >= 2:
        first_zone = compact_zones[0]
        last_zone = compact_zones[-1]
        facts.append(BehaviorFact("exited_zone", zone=first_zone))
        facts.append(BehaviorFact("entered_zone", zone=last_zone))
        facts.append(BehaviorFact("pass_through", detail=f"{first_zone}->{last_zone}"))
        if primary_label not in {"lingered"}:
            primary_label = "pass_through"
    elif compact_zones:
        facts.append(BehaviorFact("entered_zone", zone=compact_zones[0]))

    return BehaviorSummary(
        primary_label=primary_label,
        facts=facts,
        zones=compact_zones,
        duration_sec=duration,
    )


def _duration_seconds(track: Track, fps: float) -> float:
    if len(track.timestamp_history) >= 2:
        return max(0.0, (track.timestamp_history[-1] - track.timestamp_history[0]).total_seconds())
    if len(track.frame_numbers) >= 2:
        return max(0.0, (track.frame_numbers[-1] - track.frame_numbers[0]) / max(fps, 1e-6))
    return 0.0


def _track_zone_sequence(
    track: Track,
    zones: list[Zone],
    frame_shape: tuple[int, int] | None,
) -> list[str]:
    sequence = []
    if not zones:
        return sequence

    for bbox in track.bbox_history:
        center = _bbox_center(bbox)
        matched = next((zone.name for zone in zones if zone.contains(center, frame_shape)), None)
        if matched:
            sequence.append(matched)

    return sequence


def _compact_sequence(values: list[str]) -> list[str]:
    compact = []
    for value in values:
        if not compact or compact[-1] != value:
            compact.append(value)
    return compact


def _bbox_center(bbox: np.ndarray) -> tuple[float, float]:
    return float((bbox[0] + bbox[2]) / 2.0), float((bbox[1] + bbox[3]) / 2.0)
