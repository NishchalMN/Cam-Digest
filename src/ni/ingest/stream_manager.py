"""
Stream manager: orchestrates multiple camera streams.

Responsibilities:
- Start/stop all cameras
- Monitor health (detect dead streams, log stats)
- Provide a unified interface for consumers to grab frames from any camera
"""

from __future__ import annotations

import atexit
import logging
import signal
import threading
import time

from ni.config import AppConfig
from ni.ingest.camera_stream import CameraStream, StreamState
from ni.ingest.frame_buffer import Frame

logger = logging.getLogger(__name__)


class StreamManager:
    """
    Manages all camera streams.

    Usage:
        config = load_config()
        manager = StreamManager(config)
        manager.start_all()

        # Grab latest frame from a specific camera
        frame = manager.get_frame("front_door")

        # Graceful shutdown
        manager.stop_all()
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._streams: dict[str, CameraStream] = {}
        self._health_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Create a CameraStream for each configured camera
        for cam_cfg in config.cameras:
            self._streams[cam_cfg.id] = CameraStream(
                camera=cam_cfg,
                stream_config=config.stream,
            )

        # Register cleanup so FFmpeg processes don't become zombies
        atexit.register(self.stop_all)
        signal.signal(signal.SIGTERM, lambda *_: self.stop_all())

    def start_all(self) -> None:
        """Start all camera streams and the health monitor."""
        logger.info(f"Starting {len(self._streams)} camera stream(s)")
        for camera_id, stream in self._streams.items():
            logger.info(f"Starting stream: {camera_id}")
            stream.start()

        # Start health monitoring thread
        self._stop_event.clear()
        self._health_thread = threading.Thread(
            target=self._health_monitor,
            name="stream-health",
            daemon=True,
        )
        self._health_thread.start()

    def stop_all(self) -> None:
        """Stop all streams and health monitor."""
        logger.info("Stopping all streams")
        self._stop_event.set()
        for stream in self._streams.values():
            stream.stop()
        if self._health_thread and self._health_thread.is_alive():
            self._health_thread.join(timeout=5)

    def get_frame(self, camera_id: str) -> Frame | None:
        """Get the latest frame from a specific camera."""
        stream = self._streams.get(camera_id)
        if stream is None:
            raise KeyError(f"Unknown camera: {camera_id}")
        return stream.buffer.get_latest()

    def get_all_frames(self) -> dict[str, Frame | None]:
        """Get the latest frame from every camera. Useful for batch inference."""
        return {
            cam_id: stream.buffer.get_latest()
            for cam_id, stream in self._streams.items()
        }

    @property
    def camera_ids(self) -> list[str]:
        return list(self._streams.keys())

    def get_stats(self) -> dict[str, dict]:
        """Get health stats for all cameras."""
        return {
            cam_id: {
                "state": stream.state.name,
                "buffer": stream.buffer.stats,
            }
            for cam_id, stream in self._streams.items()
        }

    def _health_monitor(self) -> None:
        """Periodically log stream health stats."""
        while not self._stop_event.wait(timeout=10):
            for cam_id, stream in self._streams.items():
                stats = stream.buffer.stats
                state = stream.state.name
                age = stats["latest_age_sec"]
                age_str = f"{age:.1f}s" if age is not None else "no frames"
                logger.info(
                    f"[{cam_id}] state={state} "
                    f"buf={stats['current_size']}/{stats['max_size']} "
                    f"produced={stats['total_produced']} "
                    f"dropped={stats['total_dropped']} "
                    f"latest_age={age_str}"
                )
