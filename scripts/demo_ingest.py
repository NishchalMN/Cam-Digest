"""
Demo script: test the stream ingestion pipeline.

Usage:
    # 1. Start test RTSP server (see scripts/test_rtsp_server.sh)
    # 2. Update configs/cameras.yaml with test camera URL
    # 3. Run:
    python scripts/demo_ingest.py

    # Or pass a camera URL directly:
    python scripts/demo_ingest.py --url rtsp://localhost:8554/test --id test_cam

This will connect to the camera, display frames with OpenCV, and print buffer stats.
Press 'q' to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2

from ni.config import AppConfig, CameraConfig, StreamConfig, load_config
from ni.ingest import StreamManager
from ni.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def main():
    # Initialize logging first — before any other module logs anything
    from ni.config import load_config as _load_cfg

    _base_cfg = _load_cfg()
    setup_logging(_base_cfg.logging)

    parser = argparse.ArgumentParser(description="Test stream ingestion")
    parser.add_argument("--url", help="RTSP URL (overrides cameras.yaml)")
    parser.add_argument("--id", default="test_cam", help="Camera ID")
    parser.add_argument("--fps", type=int, default=5, help="Target FPS")
    parser.add_argument("--no-display", action="store_true", help="Skip OpenCV window")
    parser.add_argument("--no-hwaccel", action="store_true", help="Disable GPU decoding")
    args = parser.parse_args()

    # Build config: either from YAML or from CLI args
    if args.url:
        config = AppConfig(
            stream=StreamConfig(
                target_fps=args.fps,
                hwaccel=not args.no_hwaccel,
            ),
            cameras=[CameraConfig(id=args.id, url=args.url)],
        )
    else:
        config = load_config()
        if not config.cameras:
            logger.error("No cameras configured. Either pass --url or edit configs/cameras.yaml")
            sys.exit(1)

    manager = StreamManager(config)
    manager.start_all()

    logger.info("Streams started. Waiting for frames...")
    time.sleep(2)  # Give FFmpeg time to connect and decode first frames

    try:
        while True:
            for cam_id in manager.camera_ids:
                frame = manager.get_frame(cam_id)
                if frame is None:
                    continue

                # Print stats every 50 frames
                if frame.frame_number % 50 == 0:
                    stats = manager.get_stats()[cam_id]
                    logger.info(f"[{cam_id}] Frame #{frame.frame_number} | {stats['buffer']}")

                # Display frame (optional)
                if not args.no_display:
                    # Add info overlay
                    display = frame.data.copy()
                    age = time.monotonic() - frame.timestamp
                    text = f"{cam_id} | #{frame.frame_number} | age: {age:.2f}s"
                    cv2.putText(
                        display,
                        text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow(f"NI - {cam_id}", display)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        raise KeyboardInterrupt

            time.sleep(0.05)  # ~20 Hz polling (faster than our 5fps, so we never miss)

    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        manager.stop_all()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
