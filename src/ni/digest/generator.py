"""
Daily digest generation from raw events.

Raw detections/tracks are too noisy for users. The digest layer clusters nearby
events into a smaller set of stories that can later be rendered in a dashboard,
email, or notification.
"""

from __future__ import annotations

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
        category = self._categorize(first.class_name, total_duration)

        title = self._make_title(first.class_name, first.camera_id, len(cluster), category)
        summary = self._make_summary(cluster, total_duration, category)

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
        )

    def _categorize(self, class_name: str, total_duration_sec: float) -> str:
        if total_duration_sec >= self.linger_threshold_sec:
            return "lingering"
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
        event_count: int,
        category: str,
    ) -> str:
        readable_camera = camera_id.replace("_", " ")
        if category == "lingering":
            return f"Long {class_name} activity on {readable_camera}"
        if event_count == 1:
            return f"{class_name.title()} seen on {readable_camera}"
        return f"{event_count} {class_name} events on {readable_camera}"

    @staticmethod
    def _make_summary(
        cluster: list[Event],
        total_duration_sec: float,
        category: str,
    ) -> str:
        first = cluster[0]
        time_text = first.entered_at.strftime("%I:%M %p").lstrip("0")
        duration_text = f"{total_duration_sec:.0f}s"
        if category == "lingering":
            return (
                f"{first.class_name.title()} activity lasted about "
                f"{duration_text} near {time_text}."
            )
        if len(cluster) == 1:
            return (
                f"One {first.class_name} event around {time_text}, lasting about {duration_text}."
            )
        return (
            f"{len(cluster)} related {first.class_name} events around {time_text}, "
            f"totaling about {duration_text}."
        )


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
