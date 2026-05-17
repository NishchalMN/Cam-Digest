"""
Detection pipeline — connects stream ingestion → inference → tracking → events.

This is the main orchestration loop:
  1. Pull latest frame from StreamManager
  2. Run YOLOv8 detection via InferenceEngine
  3. Update ByteTracker with detections
  4. Feed deleted tracks to EventGenerator → SQLite

Runs in its own thread so it doesn't block the main application.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from ni.events.generator import EventGenerator
from ni.events.store import EventStore
from ni.inference.detection import DetectionResult
from ni.inference.engine import InferenceEngine
from ni.inference.tracker import ByteTracker
from ni.ingest.stream_manager import StreamManager

logger = logging.getLogger(__name__)


class DetectionPipeline:
    """
    Orchestrates the full detection + tracking + event generation loop.

    Usage:
        pipeline = DetectionPipeline(
            stream_manager=manager,
            engine=engine,
            event_store=store,
        )
        pipeline.start()
        # ... pipeline runs in background thread ...
        pipeline.stop()
    """

    def __init__(
        self,
        stream_manager: StreamManager,
        engine: InferenceEngine,
        event_store: EventStore,
        target_fps: float = 5.0,
        save_thumbnails: bool = True,
        media_path: str = "data/media",
        frame_cache_size: int = 30,
    ):
        self.stream_manager = stream_manager
        self.engine = engine
        self.target_fps = target_fps

        # One tracker per camera
        self._trackers: dict[str, ByteTracker] = {}
        for cam_id in stream_manager.camera_ids:
            self._trackers[cam_id] = ByteTracker()

        self._event_gen = EventGenerator(
            store=event_store,
            media_path=media_path,
            save_thumbnails=save_thumbnails,
        )

        # Frame cache for thumbnail extraction (per camera)
        self._frame_caches: dict[str, dict[int, np.ndarray]] = {}
        self._frame_cache_size = frame_cache_size

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Stats
        self._stats = {
            "frames_processed": 0,
            "detections_total": 0,
            "events_created": 0,
            "avg_inference_ms": 0.0,
        }
        self._latencies: deque[float] = deque(maxlen=100)

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def start(self) -> None:
        """Start the pipeline in a background thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("Pipeline already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="detection-pipeline",
            daemon=True,
        )
        self._thread.start()
        logger.info("Detection pipeline started")

    def stop(self) -> None:
        """Stop the pipeline."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        logger.info(f"Detection pipeline stopped. Stats: {self._stats}")

    def process_frame(self, camera_id: str) -> DetectionResult | None:
        """
        Process one frame from a camera. Can be called directly instead of
        using the background thread loop.

        Returns DetectionResult or None if no frame available.
        """
        frame_obj = self.stream_manager.get_frame(camera_id)
        if frame_obj is None:
            return None

        # Cache frame for thumbnail extraction later
        if camera_id not in self._frame_caches:
            self._frame_caches[camera_id] = {}
        cache = self._frame_caches[camera_id]
        cache[frame_obj.frame_number] = frame_obj.data
        # Evict old frames from cache
        if len(cache) > self._frame_cache_size:
            oldest = min(cache.keys())
            del cache[oldest]

        # Detect
        t0 = time.perf_counter()
        result = self.engine.detect_single(
            frame_obj.data,
            camera_id=camera_id,
            frame_number=frame_obj.frame_number,
            timestamp=frame_obj.timestamp,
            captured_at=frame_obj.captured_at,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        self._latencies.append(latency_ms)

        self._stats["frames_processed"] += 1
        self._stats["detections_total"] += result.count
        self._stats["avg_inference_ms"] = sum(self._latencies) / len(self._latencies)

        # Track
        tracker = self._trackers[camera_id]
        tracker.update(result)

        # Generate events from deleted tracks
        deleted = tracker.pop_deleted_tracks()
        if deleted:
            events = self._event_gen.process_deleted_tracks(
                deleted, camera_id, cache, self.target_fps
            )
            self._stats["events_created"] += len(events)

        return result

    def flush_events(self, confirmed_only: bool = True) -> int:
        """
        Finalize active tracks into events.

        This is mainly for finite file/video demos. RTSP streams can run
        indefinitely, but a local clip may end before tracks age out naturally.
        """
        created = 0
        for camera_id, tracker in self._trackers.items():
            flushed = tracker.flush_active_tracks(confirmed_only=confirmed_only)
            if not flushed:
                continue

            cache = self._frame_caches.get(camera_id, {})
            events = self._event_gen.process_deleted_tracks(
                flushed, camera_id, cache, self.target_fps
            )
            created += len(events)

        self._stats["events_created"] += created
        return created

    def _run_loop(self) -> None:
        """Main detection loop — runs in background thread."""
        interval = 1.0 / self.target_fps

        while not self._stop_event.is_set():
            loop_start = time.monotonic()

            for camera_id in self.stream_manager.camera_ids:
                if self._stop_event.is_set():
                    return
                self.process_frame(camera_id)

            # Sleep to maintain target FPS
            elapsed = time.monotonic() - loop_start
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                self._stop_event.wait(timeout=sleep_time)

            # Log stats periodically
            if self._stats["frames_processed"] % 100 == 0 and self._stats["frames_processed"] > 0:
                logger.info(
                    f"Pipeline stats: {self._stats['frames_processed']} frames, "
                    f"{self._stats['detections_total']} detections, "
                    f"{self._stats['events_created']} events, "
                    f"avg latency: {self._stats['avg_inference_ms']:.1f}ms"
                )
