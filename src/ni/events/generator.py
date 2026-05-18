"""
Event generator — converts finalized tracks into structured events.

Sits between the tracker and the event store:
  Tracker → Track(DELETED) → EventGenerator → Event → EventStore

When a track is deleted (object left the frame or was lost), the generator:
  1. Computes the visit duration
  2. Extracts a thumbnail (highest-confidence frame)
  3. Creates an Event with all metadata
  4. Persists it to the EventStore
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ni.behavior import Zone, analyze_track_behavior, score_track_quality
from ni.events.models import Event
from ni.events.store import EventStore
from ni.inference.tracker import Track

logger = logging.getLogger(__name__)


class EventGenerator:
    """Converts finalized Track objects into persisted Events."""

    def __init__(
        self,
        store: EventStore,
        media_path: str = "data/media",
        save_thumbnails: bool = True,
        min_duration_frames: int = 3,  # ignore very short tracks (likely noise)
        zones_by_camera: dict[str, list[Zone]] | None = None,
        linger_threshold_sec: float = 120.0,
    ):
        self.store = store
        self.media_path = Path(media_path)
        self.save_thumbnails = save_thumbnails
        self.min_duration_frames = min_duration_frames
        self.zones_by_camera = zones_by_camera or {}
        self.linger_threshold_sec = linger_threshold_sec

        if save_thumbnails:
            (self.media_path / "thumbnails").mkdir(parents=True, exist_ok=True)
            (self.media_path / "evidence").mkdir(parents=True, exist_ok=True)

    def process_deleted_tracks(
        self,
        tracks: list[Track],
        camera_id: str,
        frame_cache: dict[int, np.ndarray] | None = None,
        fps: float = 5.0,
    ) -> list[Event]:
        """
        Convert a batch of deleted tracks into events.

        Args:
            tracks: deleted Track objects from tracker.pop_deleted_tracks()
            camera_id: which camera these tracks came from
            frame_cache: optional {frame_number: frame_data} for thumbnail extraction
            fps: frames per second, used to estimate real-time duration
        """
        events = []

        for track in tracks:
            if track.duration_frames < self.min_duration_frames:
                continue  # too short, likely false positive

            event = self._track_to_event(track, camera_id, frame_cache, fps)
            if event:
                event_id = self.store.insert(event)
                event.id = event_id
                events.append(event)
                logger.info(
                    f"[{camera_id}] Event created: {event.class_name} "
                    f"track={track.track_id} duration={event.duration_sec:.1f}s "
                    f"conf={event.confidence:.2f}"
                )

        return events

    def _track_to_event(
        self,
        track: Track,
        camera_id: str,
        frame_cache: dict[int, np.ndarray] | None,
        fps: float,
    ) -> Event | None:
        """Convert a single Track to an Event."""
        if not track.frame_numbers:
            return None

        entered_frame = track.frame_numbers[0]
        exited_frame = track.frame_numbers[-1]
        duration_sec = (exited_frame - entered_frame) / fps

        # Best bbox (highest confidence)
        best_idx = track.best_frame_idx
        best_bbox = track.bbox_history[best_idx] if best_idx < len(track.bbox_history) else None
        bbox_json = json.dumps(best_bbox.tolist()) if best_bbox is not None else "[]"

        frame_shape = self._frame_shape(frame_cache)
        behavior = analyze_track_behavior(
            track,
            zones=self.zones_by_camera.get(camera_id, []),
            frame_shape=frame_shape,
            fps=fps,
            linger_threshold_sec=self.linger_threshold_sec,
        )
        quality = score_track_quality(track, fps=fps)
        duration_sec = behavior.duration_sec

        # Evidence images
        evidence_paths: dict[str, str] = {}
        thumbnail_path = None
        if self.save_thumbnails and frame_cache:
            evidence_paths = self._save_evidence_images(frame_cache, track, camera_id)
            thumbnail_path = evidence_paths.get("middle")

        if (
            thumbnail_path is None
            and self.save_thumbnails
            and frame_cache
            and best_idx < len(track.frame_numbers)
        ):
            best_frame_num = track.frame_numbers[best_idx]
            if best_frame_num in frame_cache:
                thumbnail_path = self._save_thumbnail(frame_cache[best_frame_num], track, camera_id)

        if track.timestamp_history:
            entered_at = track.timestamp_history[0]
            exited_at = track.timestamp_history[-1]
        else:
            entered_at = datetime.utcnow()
            exited_at = entered_at

        return Event(
            camera_id=camera_id,
            track_id=track.track_id,
            class_name=track.class_name,
            confidence=track.best_confidence,
            bbox_json=bbox_json,
            thumbnail_path=str(thumbnail_path) if thumbnail_path else None,
            evidence_json=json.dumps(evidence_paths),
            behavior_json=json.dumps(behavior.to_dict()),
            quality_json=json.dumps(quality.to_dict()),
            entered_at=entered_at,
            exited_at=exited_at,
            duration_sec=duration_sec,
            action_label=behavior.primary_label,
            action_confidence=quality.score,
        )

    @staticmethod
    def _frame_shape(frame_cache: dict[int, np.ndarray] | None) -> tuple[int, int] | None:
        if not frame_cache:
            return None
        first = next(iter(frame_cache.values()), None)
        if first is None:
            return None
        h, w = first.shape[:2]
        return h, w

    def _save_evidence_images(
        self,
        frame_cache: dict[int, np.ndarray],
        track: Track,
        camera_id: str,
    ) -> dict[str, str]:
        """Save start/middle/end evidence crops for a track."""
        if not track.frame_numbers or not track.bbox_history:
            return {}

        last_idx = len(track.frame_numbers) - 1
        candidates = {
            "start": 0,
            "middle": min(track.best_frame_idx, last_idx),
            "end": last_idx,
        }
        paths = {}

        for label, idx in candidates.items():
            frame_num = track.frame_numbers[idx]
            frame = frame_cache.get(frame_num)
            if frame is None or idx >= len(track.bbox_history):
                continue
            saved = self._save_crop(
                frame,
                track.bbox_history[idx],
                track,
                camera_id,
                label,
                frame_num,
            )
            if saved:
                paths[label] = str(saved)

        return paths

    def _save_thumbnail(self, frame: np.ndarray, track: Track, camera_id: str) -> Path | None:
        """Save a cropped thumbnail of the detected object."""
        if track.latest_bbox is None:
            return None

        bbox = track.bbox_history[track.best_frame_idx]
        h, w = frame.shape[:2]

        # Clamp bbox to frame boundaries with 10% padding
        pad_x = int((bbox[2] - bbox[0]) * 0.1)
        pad_y = int((bbox[3] - bbox[1]) * 0.1)
        x1 = max(0, int(bbox[0]) - pad_x)
        y1 = max(0, int(bbox[1]) - pad_y)
        x2 = min(w, int(bbox[2]) + pad_x)
        y2 = min(h, int(bbox[3]) + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]

        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        thumb_dir = self.media_path / "thumbnails" / date_str / camera_id
        thumb_dir.mkdir(parents=True, exist_ok=True)

        filename = f"track_{track.track_id}_{track.class_name}.jpg"
        thumb_path = thumb_dir / filename
        cv2.imwrite(str(thumb_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

        return thumb_path

    def _save_crop(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        track: Track,
        camera_id: str,
        label: str,
        frame_num: int,
    ) -> Path | None:
        """Save one cropped evidence image."""
        h, w = frame.shape[:2]

        pad_x = int((bbox[2] - bbox[0]) * 0.1)
        pad_y = int((bbox[3] - bbox[1]) * 0.1)
        x1 = max(0, int(bbox[0]) - pad_x)
        y1 = max(0, int(bbox[1]) - pad_y)
        x2 = min(w, int(bbox[2]) + pad_x)
        y2 = min(h, int(bbox[3]) + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        date = (
            track.timestamp_history[0].date()
            if track.timestamp_history
            else datetime.utcnow().date()
        )
        evidence_dir = self.media_path / "evidence" / date.isoformat() / camera_id
        evidence_dir.mkdir(parents=True, exist_ok=True)

        filename = f"track_{track.track_id}_{track.class_name}_{label}_{frame_num}.jpg"
        path = evidence_dir / filename
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return path
