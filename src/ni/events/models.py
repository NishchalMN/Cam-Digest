"""
Event data models — represent tracked objects that entered and exited a camera's view.

An Event is created when a Track is finalized (object leaves frame or track is lost).
Events are the core data structure consumed by the digest (Phase 3) and anomaly
detection (Phase 4) pipelines.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class Event(BaseModel):
    """A detected object's visit in a camera's field of view."""

    model_config = ConfigDict(from_attributes=True)

    id: int | None = None  # auto-set by SQLite
    camera_id: str
    track_id: int
    class_name: str  # "person", "car", etc.
    confidence: float  # best confidence during track
    bbox_json: str = "[]"  # best bbox as JSON string
    thumbnail_path: str | None = None
    clip_path: str | None = None
    evidence_json: str = "{}"  # start/middle/end evidence image paths as JSON
    behavior_json: str = "{}"  # deterministic temporal facts as JSON
    quality_json: str = "{}"  # track quality score/reasons as JSON
    entered_at: datetime
    exited_at: datetime | None = None
    duration_sec: float = 0.0
    action_label: str | None = None  # Phase 2: "lingering", "carrying", etc.
    action_confidence: float | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
