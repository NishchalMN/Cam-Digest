"""
Run the Phase 1 end-to-end pipeline on a local video file or RTSP stream.

This is the first real product slice:

  video/RTSP -> FFmpeg -> FrameBuffer -> YOLOv8 ONNX -> ByteTrack
             -> EventGenerator -> SQLite

The script is intentionally small and explicit so it can be used for learning,
debugging, and interview demos.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from ni.config import AppConfig, CameraConfig, LoggingConfig, StorageConfig, StreamConfig
from ni.events.store import EventStore
from ni.inference.detection import SURVEILLANCE_CLASSES
from ni.inference.engine import InferenceEngine
from ni.inference.pipeline import DetectionPipeline
from ni.ingest import StreamManager
from ni.logging_setup import setup_logging

logger = logging.getLogger("demo_pipeline")


def _build_config(args: argparse.Namespace) -> AppConfig:
    source = args.url or str(Path(args.video).resolve())
    return AppConfig(
        stream=StreamConfig(
            target_fps=args.fps,
            hwaccel=args.hwaccel,
            buffer_size=args.buffer_size,
            reconnect_delay=2.0,
            max_reconnect_attempts=-1,
        ),
        storage=StorageConfig(
            db_path=args.db,
            media_path=args.media_dir,
        ),
        logging=LoggingConfig(level=args.log_level, file=args.log_file),
        cameras=[CameraConfig(id=args.camera_id, url=source)],
    )


def _reset_database(db_path: str) -> None:
    db = Path(db_path)
    for path in (db, db.with_name(f"{db.name}-wal"), db.with_name(f"{db.name}-shm")):
        if path.exists():
            path.unlink()


def _print_summary(store: EventStore, pipeline: DetectionPipeline) -> None:
    stats = pipeline.stats
    print("\n=== Pipeline Summary ===")
    print(f"Frames processed:   {stats['frames_processed']}")
    print(f"Detections total:   {stats['detections_total']}")
    print(f"Events created:     {stats['events_created']}")
    print(f"Avg inference ms:   {stats['avg_inference_ms']:.1f}")
    print(f"Total DB events:    {store.count()}")
    print(f"Events by class:    {store.get_event_counts()}")

    recent = store.get_recent(limit=10)
    if not recent:
        print("\nNo events were created.")
        print("Try lowering --conf-threshold or increasing --duration.")
        return

    print("\nRecent events:")
    for event in recent:
        thumb = event.thumbnail_path or "-"
        print(
            f"  #{event.id:<3} {event.camera_id:<12} {event.class_name:<10} "
            f"conf={event.confidence:.2f} duration={event.duration_sec:.1f}s "
            f"thumb={thumb}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full detection/tracking/event pipeline")
    parser.add_argument("--video", default="data/videos/meva_samples/ex000-abandon-package.mp4")
    parser.add_argument("--url", help="RTSP URL or video path. Overrides --video.")
    parser.add_argument("--camera-id", default="demo_cam")
    parser.add_argument("--model", default="models/export/yolov8n.onnx")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.45)
    parser.add_argument("--classes", default=",".join(SURVEILLANCE_CLASSES.keys()))
    parser.add_argument("--db", default="data/demo_events.db")
    parser.add_argument("--reset-db", action="store_true", help="Delete existing demo DB first")
    parser.add_argument("--media-dir", default="data/media")
    parser.add_argument("--buffer-size", type=int, default=30)
    parser.add_argument("--hwaccel", action="store_true", help="Use FFmpeg CUDA decode")
    parser.add_argument("--no-thumbnails", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    setup_logging(LoggingConfig(level=args.log_level, file=args.log_file))

    source = args.url or args.video
    if not args.url and not Path(args.video).exists():
        logger.error("Video not found: %s", args.video)
        logger.error("Run: make download-sample-videos")
        return 1

    if not Path(args.model).exists():
        logger.error("ONNX model not found: %s", args.model)
        logger.error("Run: python scripts/export_onnx.py")
        return 1

    logger.info("Source: %s", source)
    logger.info("Model: %s", args.model)
    logger.info("Duration: %.1fs @ %dfps", args.duration, args.fps)
    allowed_classes = {c.strip() for c in args.classes.split(",") if c.strip()}
    logger.info("Allowed classes: %s", sorted(allowed_classes))

    config = _build_config(args)
    if args.reset_db:
        logger.info("Resetting database: %s", config.storage.db_path)
        _reset_database(config.storage.db_path)

    store = EventStore(config.storage.db_path)
    manager = StreamManager(config)
    engine = InferenceEngine(
        model_path=args.model,
        conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
        allowed_classes=allowed_classes,
    )
    pipeline = DetectionPipeline(
        stream_manager=manager,
        engine=engine,
        event_store=store,
        target_fps=args.fps,
        save_thumbnails=not args.no_thumbnails,
        media_path=config.storage.media_path,
    )

    manager.start_all()
    time.sleep(2.0)
    pipeline.start()

    try:
        end_time = time.monotonic() + args.duration
        last_print = 0.0
        while time.monotonic() < end_time:
            now = time.monotonic()
            if now - last_print >= 5.0:
                stats = pipeline.stats
                logger.info(
                    "progress: frames=%s detections=%s events=%s avg_ms=%.1f",
                    stats["frames_processed"],
                    stats["detections_total"],
                    stats["events_created"],
                    stats["avg_inference_ms"],
                )
                last_print = now
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        pipeline.stop()
        flushed = pipeline.flush_events(confirmed_only=True)
        if flushed:
            logger.info("Flushed %d active tracks into events", flushed)
        manager.stop_all()

    _print_summary(store, pipeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
