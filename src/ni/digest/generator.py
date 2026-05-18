"""
Daily digest generation from raw events.

Raw detections/tracks are too noisy for users. The digest layer clusters nearby
events into a smaller set of stories that can later be rendered in a dashboard,
email, or notification.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, time, timedelta

from ni.digest.models import DailyDigest, DigestItem
from ni.events.models import Event
from ni.events.store import EventStore


class DailyDigestGenerator:
    """Convert SQLite events into a concise daily digest."""

    def __init__(
        self,
        store: EventStore,
        cluster_window_sec: float = 300.0,
        linger_threshold_sec: float = 120.0,
    ):
        self.store = store
        self.cluster_window_sec = cluster_window_sec
        self.linger_threshold_sec = linger_threshold_sec

    def generate(self, day: date | None = None) -> DailyDigest:
        """Generate a digest for one calendar day."""
        day = day or datetime.utcnow().date()
        start = datetime.combine(day, time.min)
        end = start + timedelta(days=1)

        events = self.store.get_events(start=start, end=end, limit=10_000)
        events = sorted(events, key=lambda e: e.entered_at)
        clusters = self._cluster_events(events)
        items = [self._cluster_to_item(cluster) for cluster in clusters]

        counts = Counter(e.class_name for e in events)
        return DailyDigest(
            day=day,
            items=items,
            total_raw_events=len(events),
            counts_by_class=dict(counts),
        )

    def _cluster_events(self, events: list[Event]) -> list[list[Event]]:
        """Group nearby events with same camera and class."""
        clusters: list[list[Event]] = []

        for event in events:
            if not clusters:
                clusters.append([event])
                continue

            last_cluster = clusters[-1]
            last_event = last_cluster[-1]
            gap = (event.entered_at - self._event_end(last_event)).total_seconds()

            same_stream = (
                event.camera_id == last_event.camera_id
                and event.class_name == last_event.class_name
            )
            if same_stream and gap <= self.cluster_window_sec:
                last_cluster.append(event)
            else:
                clusters.append([event])

        return clusters

    def _cluster_to_item(self, cluster: list[Event]) -> DigestItem:
        first = cluster[0]
        started_at = min(e.entered_at for e in cluster)
        ended_at = max(self._event_end(e) for e in cluster)
        activity_window_sec = max(0.0, (ended_at - started_at).total_seconds())
        track_ids = sorted({e.track_id for e in cluster})
        is_multi_track = len(track_ids) > 1
        representative = max(cluster, key=self._representative_score)
        behavior_facts = self._collect_behavior_facts(cluster)
        evidence_paths = self._collect_evidence_paths(cluster, representative, is_multi_track)
        evidence_mode = "multi_track_grid" if is_multi_track else "single_track_triptych"
        representative_quality = _json_dict(representative.quality_json)
        quality_score = float(representative_quality.get("score", 0.0))
        quality_level = str(representative_quality.get("level", "unknown"))
        warnings = self._make_warnings(is_multi_track, quality_level)
        category = self._categorize(
            first.class_name,
            representative.duration_sec,
            behavior_facts,
            is_multi_track,
            quality_level,
        )

        title = self._make_title(
            first.class_name,
            first.camera_id,
            started_at,
            category,
            is_multi_track,
        )
        summary = self._make_summary(
            cluster,
            representative.duration_sec,
            activity_window_sec,
            category,
            behavior_facts,
            is_multi_track,
        )
        why_included = self._make_why_included(
            cluster,
            representative.duration_sec,
            activity_window_sec,
            category,
            behavior_facts,
            is_multi_track,
        )

        return DigestItem(
            title=title,
            summary=summary,
            category=category,
            camera_id=first.camera_id,
            class_name=first.class_name,
            started_at=started_at,
            ended_at=ended_at,
            event_count=len(cluster),
            event_ids=[e.id for e in cluster if e.id is not None],
            track_ids=track_ids,
            representative_track_id=representative.track_id,
            thumbnail_path=representative.thumbnail_path,
            evidence_paths=evidence_paths,
            evidence_mode=evidence_mode,
            behavior_facts=behavior_facts,
            quality_score=quality_score,
            quality_level=quality_level,
            warnings=warnings,
            why_included=why_included,
        )

    def _categorize(
        self,
        class_name: str,
        representative_duration_sec: float,
        behavior_facts: list[str] | None = None,
        is_multi_track: bool = False,
        quality_level: str = "unknown",
    ) -> str:
        behavior_facts = behavior_facts or []
        if is_multi_track:
            if class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}:
                return "vehicle"
            if class_name == "person":
                return "person_activity"
            return "multi_track_activity"
        if representative_duration_sec >= self.linger_threshold_sec or "lingered" in behavior_facts:
            return "lingering"
        if "pass_through" in behavior_facts and quality_level != "low":
            return "pass_through"
        if class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}:
            return "vehicle"
        if class_name in {"dog", "cat"}:
            return "animal"
        if class_name == "person":
            return "person_activity"
        if class_name in {"backpack", "handbag", "suitcase"}:
            return "object"
        return "other"

    @staticmethod
    def _event_end(event: Event) -> datetime:
        return event.exited_at or event.entered_at

    @staticmethod
    def _make_title(
        class_name: str,
        camera_id: str,
        started_at: datetime,
        category: str,
        is_multi_track: bool = False,
    ) -> str:
        readable_camera = camera_id.replace("_", " ")
        time_text = started_at.strftime("%I:%M %p").lstrip("0")
        if is_multi_track and category == "vehicle":
            return f"Multiple vehicle tracks in {readable_camera} around {time_text}"
        if is_multi_track and category == "person_activity":
            return f"Multiple person tracks at {readable_camera} around {time_text}"
        if is_multi_track:
            return f"Multiple {class_name} tracks at {readable_camera} around {time_text}"
        if category == "lingering":
            return f"Long {class_name} activity at {readable_camera} around {time_text}"
        if category == "vehicle":
            return f"Vehicle activity in {readable_camera} around {time_text}"
        if category == "person_activity":
            return f"Person activity at {readable_camera} around {time_text}"
        if category == "pass_through":
            return f"Pass-through activity at {readable_camera} around {time_text}"
        if category == "animal":
            return f"Animal activity at {readable_camera} around {time_text}"
        if category == "object":
            return f"Object activity at {readable_camera} around {time_text}"
        return f"{class_name.title()} activity at {readable_camera} around {time_text}"

    @staticmethod
    def _make_summary(
        cluster: list[Event],
        representative_duration_sec: float,
        activity_window_sec: float,
        category: str,
        behavior_facts: list[str],
        is_multi_track: bool,
    ) -> str:
        first = cluster[0]
        time_text = first.entered_at.strftime("%I:%M %p").lstrip("0")
        duration_text = f"{representative_duration_sec:.0f}s"
        window_text = f"{activity_window_sec:.0f}s"
        if is_multi_track:
            return (
                f"{len(cluster)} {first.class_name} tracks were detected in the same "
                f"activity window around {time_text}, spanning about {window_text}. "
                "Evidence is shown per track, not as one continuous sequence."
            )
        if category == "lingering":
            return (
                f"{first.class_name.title()} activity lasted about "
                f"{duration_text} near {time_text}."
            )
        if "pass_through" in behavior_facts:
            return (
                f"{first.class_name.title()} moved through configured zones around "
                f"{time_text}, lasting about {duration_text}."
            )
        if len(cluster) == 1:
            return (
                f"One {first.class_name} event around {time_text}, lasting about {duration_text}."
            )
        return (
            f"{len(cluster)} related {first.class_name} events around {time_text}, "
            f"totaling about {duration_text}."
        )

    @staticmethod
    def _make_why_included(
        cluster: list[Event],
        representative_duration_sec: float,
        activity_window_sec: float,
        category: str,
        behavior_facts: list[str],
        is_multi_track: bool,
    ) -> str:
        if is_multi_track:
            return (
                f"Included because {len(cluster)} related tracks occurred close together; "
                "direction and start-to-end continuity are not claimed."
            )
        if category == "lingering":
            return (
                "Included because tracked activity lasted about "
                f"{representative_duration_sec:.0f}s."
            )
        if "pass_through" in behavior_facts:
            return "Included because the track crossed configured camera zones."
        if len(cluster) > 1:
            return f"Included because {len(cluster)} related detections were clustered together."
        return "Included because a tracked object produced a complete enter/exit event."

    @staticmethod
    def _collect_behavior_facts(cluster: list[Event]) -> list[str]:
        facts = []
        for event in cluster:
            data = _json_dict(event.behavior_json)
            for fact in data.get("facts", []):
                fact_type = fact.get("type") if isinstance(fact, dict) else None
                if fact_type and fact_type not in facts:
                    facts.append(fact_type)
            if event.action_label and event.action_label not in facts:
                facts.append(event.action_label)
        return facts

    @staticmethod
    def _collect_evidence_paths(
        cluster: list[Event],
        representative: Event,
        is_multi_track: bool,
    ) -> dict[str, str]:
        if is_multi_track:
            ranked = sorted(cluster, key=DailyDigestGenerator._representative_score, reverse=True)
            evidence = {}
            for event in ranked[:3]:
                path = _json_dict(event.evidence_json).get("middle") or event.thumbnail_path
                if path:
                    evidence[f"track {event.track_id}"] = path
            return evidence

        event_evidence = _json_dict(representative.evidence_json)
        evidence = {
            "start": event_evidence.get("start") or representative.thumbnail_path,
            "middle": event_evidence.get("middle") or representative.thumbnail_path,
            "end": event_evidence.get("end") or representative.thumbnail_path,
        }
        return {k: v for k, v in evidence.items() if v}

    @staticmethod
    def _representative_score(event: Event) -> float:
        quality = _json_dict(event.quality_json)
        return float(quality.get("score", 0.0)) + event.confidence

    @staticmethod
    def _make_warnings(is_multi_track: bool, quality_level: str) -> list[str]:
        warnings = []
        if is_multi_track:
            warnings.append("multi_track_cluster")
        if quality_level == "low":
            warnings.append("low_track_quality")
        return warnings


def _json_dict(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def render_text_digest(digest: DailyDigest) -> str:
    """Render a digest as plain text for CLI demos."""
    lines = [
        f"Daily Digest: {digest.day.isoformat()}",
        f"Raw events: {digest.total_raw_events}",
        f"Digest items: {digest.item_count}",
        f"Counts by class: {digest.counts_by_class}",
        "",
    ]

    if not digest.items:
        lines.append("No events found for this day.")
        return "\n".join(lines)

    for idx, item in enumerate(digest.items, start=1):
        lines.append(f"{idx}. {item.title}")
        lines.append(f"   {item.summary}")
        lines.append(
            f"   camera={item.camera_id}, category={item.category}, raw_events={item.event_count}"
        )
        if item.thumbnail_path:
            lines.append(f"   thumbnail={item.thumbnail_path}")
        lines.append("")

    return "\n".join(lines).rstrip()
