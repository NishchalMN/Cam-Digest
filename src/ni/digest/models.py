"""Data models for daily digest output."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass(frozen=True, slots=True)
class DigestItem:
    """A user-facing summary created from one or more raw events."""

    title: str
    summary: str
    category: str
    camera_id: str
    class_name: str
    started_at: datetime
    ended_at: datetime
    event_count: int
    event_ids: list[int] = field(default_factory=list)
    thumbnail_path: str | None = None
    evidence_paths: dict[str, str] = field(default_factory=dict)
    behavior_facts: list[str] = field(default_factory=list)
    why_included: str = ""
    enrichment_note: str | None = None

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.ended_at - self.started_at).total_seconds())


@dataclass(frozen=True, slots=True)
class DailyDigest:
    """Digest for a single day."""

    day: date
    items: list[DigestItem]
    total_raw_events: int
    counts_by_class: dict[str, int]

    @property
    def item_count(self) -> int:
        return len(self.items)
