"""
Create annotated visual outputs for detector + tracker validation.

This is a QA tool, not the production ingestion path. It reads a local video
with OpenCV, runs the same InferenceEngine and ByteTracker components used by
the pipeline, then writes an annotated MP4 plus representative JPEG frames.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, "src")

from ni.config import LoggingConfig
from ni.inference.detection import SURVEILLANCE_CLASSES, Detection
from ni.inference.engine import InferenceEngine
from ni.inference.tracker import ByteTracker, Track
from ni.logging_setup import setup_logging

logger = logging.getLogger("visualize_pipeline")


TRACK_COLORS = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
]


def _color_for_track(track_id: int) -> tuple[int, int, int]:
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


def _draw_label(
    frame,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(y, h + 6)
    cv2.rectangle(frame, (x, y - h - 6), (x + w + 8, y + baseline), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, scale, (255, 255, 255), thickness)


def _draw_detection(frame, det: Detection) -> None:
    x1, y1, x2, y2 = [int(v) for v in det.bbox]
    color = (80, 80, 80)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    _draw_label(frame, f"{det.class_name} {det.confidence:.2f}", (x1, y1), color)


def _draw_track(frame, track: Track) -> None:
    if track.latest_bbox is None:
        return
    x1, y1, x2, y2 = [int(v) for v in track.latest_bbox]
    color = _color_for_track(track.track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    _draw_label(
        frame,
        f"ID {track.track_id} {track.class_name} {track.best_confidence:.2f}",
        (x1, y1),
        color,
    )


def _write_keyframe(output_dir: Path, frame, label: str) -> str:
    output_path = output_dir / f"{label}.jpg"
    cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize detection + tracking outputs")
    parser.add_argument("--video", default="data/videos/meva_samples/ex000-abandon-package.mp4")
    parser.add_argument("--model", default="models/export/yolov8n.onnx")
    parser.add_argument("--output-dir", default="data/visualizations")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--conf-threshold", type=float, default=0.2)
    parser.add_argument("--classes", default=",".join(SURVEILLANCE_CLASSES.keys()))
    parser.add_argument("--draw-detections", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(LoggingConfig(level=args.log_level, file=None))

    video_path = Path(args.video)
    model_path = Path(args.model)
    if not video_path.exists():
        logger.error("Video not found: %s", video_path)
        logger.error("Run: make download-sample-videos")
        return 1
    if not model_path.exists():
        logger.error("Model not found: %s", model_path)
        logger.error("Run: python scripts/export_onnx.py")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    video_output = output_dir / f"{stem}_annotated.mp4"
    summary_output = output_dir / f"{stem}_summary.json"

    allowed_classes = {c.strip() for c in args.classes.split(",") if c.strip()}
    engine = InferenceEngine(
        model_path=str(model_path),
        conf_threshold=args.conf_threshold,
        allowed_classes=allowed_classes,
    )
    tracker = ByteTracker()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Could not open video: %s", video_path)
        return 1

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_step = max(1, int(round(source_fps / args.sample_fps)))
    max_processed = max(1, int(args.duration * args.sample_fps))

    writer = cv2.VideoWriter(
        str(video_output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.sample_fps,
        (width, height),
    )

    logger.info("Visualizing %s", video_path)
    logger.info("Output: %s", video_output)
    logger.info("Source FPS %.2f, sampling every %d frame(s)", source_fps, frame_step)

    processed = 0
    total_detections = 0
    keyframes: dict[str, str] = {}
    t0 = time.perf_counter()

    source_frame_idx = 0
    while processed < max_processed:
        ok, frame = cap.read()
        if not ok:
            break

        if source_frame_idx % frame_step != 0:
            source_frame_idx += 1
            continue

        result = engine.detect_single(
            frame,
            camera_id="visual",
            frame_number=processed,
            timestamp=processed / args.sample_fps,
        )
        active_tracks = tracker.update(result)
        total_detections += result.count

        annotated = frame.copy()
        if args.draw_detections:
            for det in result.detections:
                _draw_detection(annotated, det)
        for track in active_tracks:
            _draw_track(annotated, track)

        cv2.putText(
            annotated,
            f"frame={processed} dets={result.count} tracks={len(active_tracks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        writer.write(annotated)

        if processed == 0:
            keyframes["first"] = _write_keyframe(output_dir, annotated, f"{stem}_first")
        if processed == max_processed // 2:
            keyframes["middle"] = _write_keyframe(output_dir, annotated, f"{stem}_middle")
        processed += 1
        source_frame_idx += 1

    if processed > 0:
        keyframes["last"] = _write_keyframe(output_dir, annotated, f"{stem}_last")

    cap.release()
    writer.release()

    summary = {
        "video": str(video_path),
        "annotated_video": str(video_output),
        "keyframes": keyframes,
        "frames_processed": processed,
        "detections_total": total_detections,
        "active_tracks_end": len(tracker.active_tracks),
        "provider": engine.provider,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    summary_output.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
