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
        total_duration = sum(e.duration_sec for e in cluster)
        representative = max(cluster, key=lambda e: e.confidence)
        behavior_facts = self._collect_behavior_facts(cluster)
        evidence_paths = self._collect_evidence_paths(cluster, representative)
        category = self._categorize(first.class_name, total_duration, behavior_facts)

        title = self._make_title(first.class_name, first.camera_id, started_at, category)
        summary = self._make_summary(cluster, total_duration, category, behavior_facts)
        why_included = self._make_why_included(cluster, total_duration, category, behavior_facts)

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
            thumbnail_path=representative.thumbnail_path,
            evidence_paths=evidence_paths,
            behavior_facts=behavior_facts,
            why_included=why_included,
        )

    def _categorize(
        self,
        class_name: str,
        total_duration_sec: float,
        behavior_facts: list[str] | None = None,
    ) -> str:
        behavior_facts = behavior_facts or []
        if total_duration_sec >= self.linger_threshold_sec or "lingered" in behavior_facts:
            return "lingering"
        if "pass_through" in behavior_facts:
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
    ) -> str:
        readable_camera = camera_id.replace("_", " ")
        time_text = started_at.strftime("%I:%M %p").lstrip("0")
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
        total_duration_sec: float,
        category: str,
        behavior_facts: list[str],
    ) -> str:
        first = cluster[0]
        time_text = first.entered_at.strftime("%I:%M %p").lstrip("0")
        duration_text = f"{total_duration_sec:.0f}s"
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
        total_duration_sec: float,
        category: str,
        behavior_facts: list[str],
    ) -> str:
        if category == "lingering":
            return f"Included because tracked activity lasted about {total_duration_sec:.0f}s."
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
    def _collect_evidence_paths(cluster: list[Event], representative: Event) -> dict[str, str]:
        first = cluster[0]
        last = cluster[-1]
        evidence = {
            "start": _json_dict(first.evidence_json).get("start") or first.thumbnail_path,
            "middle": _json_dict(representative.evidence_json).get("middle")
            or representative.thumbnail_path,
            "end": _json_dict(last.evidence_json).get("end") or last.thumbnail_path,
        }
        return {k: v for k, v in evidence.items() if v}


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
