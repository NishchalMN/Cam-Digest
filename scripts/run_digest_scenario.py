"""
Run a reproducible multi-clip scenario for digest validation.

The goal is not benchmark accuracy. The goal is to answer:

  If a day contains several distinct video events, does the system produce
  several digest items instead of one noisy blob?

Each clip is processed with synthetic wall-clock timestamps so the digest sees
events spread across a single day.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import yaml

from ni.behavior import zones_from_config
from ni.config import LoggingConfig
from ni.digest import DailyDigestGenerator, render_text_digest
from ni.events.generator import EventGenerator
from ni.events.store import EventStore
from ni.inference.detection import SURVEILLANCE_CLASSES
from ni.inference.engine import InferenceEngine
from ni.inference.tracker import ByteTracker
from ni.logging_setup import setup_logging

logger = logging.getLogger("run_digest_scenario")


@dataclass(frozen=True, slots=True)
class ScenarioClip:
    label: str
    path: str
    camera_id: str
    offset_min: int


DEFAULT_SCENARIO = [
    ScenarioClip(
        label="abandon_package",
        path="data/videos/meva_samples/ex000-abandon-package.mp4",
        camera_id="front_door",
        offset_min=8 * 60,
    ),
    ScenarioClip(
        label="enter_vehicle",
        path="data/videos/meva_samples/ex013-enter-vehicle.mp4",
        camera_id="driveway",
        offset_min=10 * 60,
    ),
    ScenarioClip(
        label="load_vehicle",
        path="data/videos/meva_samples/ex033-load-vehicle.mp4",
        camera_id="driveway",
        offset_min=14 * 60,
    ),
    ScenarioClip(
        label="vehicle_pickup",
        path="data/videos/meva_samples/ex093-vehicle-picksup-person.mp4",
        camera_id="driveway",
        offset_min=18 * 60,
    ),
]


def _reset_database(db_path: str) -> None:
    db = Path(db_path)
    for path in (db, db.with_name(f"{db.name}-wal"), db.with_name(f"{db.name}-shm")):
        if path.exists():
            path.unlink()


def _load_manifest(path: str | None) -> tuple[list[ScenarioClip], dict]:
    if not path:
        return DEFAULT_SCENARIO, {}

    manifest_path = Path(path)
    if not manifest_path.exists():
        return DEFAULT_SCENARIO, {}

    data = yaml.safe_load(manifest_path.read_text()) or {}
    clips = [
        ScenarioClip(
            label=str(item["label"]),
            path=str(item["path"]),
            camera_id=str(item["camera_id"]),
            offset_min=int(item["offset_min"]),
        )
        for item in data.get("clips", [])
    ]
    return clips or DEFAULT_SCENARIO, data


def _zones_from_manifest(manifest: dict) -> dict:
    cameras = manifest.get("cameras", {}) if manifest else {}
    zones_by_camera = {}
    for camera_id, camera_config in cameras.items():
        zones = zones_from_config(camera_config.get("zones", {}))
        if zones:
            zones_by_camera[str(camera_id)] = zones
    return zones_by_camera


def _process_clip(
    clip: ScenarioClip,
    engine: InferenceEngine,
    event_generator: EventGenerator,
    scenario_start: datetime,
    sample_fps: float,
    max_seconds: float,
) -> int:
    video_path = Path(clip.path)
    if not video_path.exists():
        raise FileNotFoundError(f"Missing sample video: {video_path}")

    tracker = ByteTracker()
    frame_cache = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(source_fps / sample_fps)))
    max_processed = max(1, int(max_seconds * sample_fps))
    clip_start = scenario_start + timedelta(minutes=clip.offset_min)

    logger.info(
        "Processing %-18s camera=%s synthetic_start=%s",
        clip.label,
        clip.camera_id,
        clip_start.isoformat(timespec="seconds"),
    )

    source_frame_idx = 0
    processed = 0
    events_created = 0
    while processed < max_processed:
        ok, frame = cap.read()
        if not ok:
            break

        if source_frame_idx % frame_step != 0:
            source_frame_idx += 1
            continue

        captured_at = clip_start + timedelta(seconds=processed / sample_fps)
        result = engine.detect_single(
            frame,
            camera_id=clip.camera_id,
            frame_number=processed,
            timestamp=processed / sample_fps,
            captured_at=captured_at,
        )
        tracker.update(result)
        frame_cache[processed] = frame
        deleted = tracker.pop_deleted_tracks()
        if deleted:
            events = event_generator.process_deleted_tracks(
                deleted,
                clip.camera_id,
                frame_cache=frame_cache,
                fps=sample_fps,
            )
            events_created += len(events)

        processed += 1
        source_frame_idx += 1

    cap.release()
    flushed = tracker.flush_active_tracks(confirmed_only=True)
    events = event_generator.process_deleted_tracks(
        flushed,
        clip.camera_id,
        frame_cache=frame_cache,
        fps=sample_fps,
    )
    events_created += len(events)
    logger.info(
        "Created %d event(s) from %s after %d sampled frame(s)",
        events_created,
        clip.label,
        processed,
    )
    return events_created


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-clip digest scenario")
    parser.add_argument("--db", default="data/scenario_events.db")
    parser.add_argument("--media-dir", default="data/scenario_media")
    parser.add_argument("--model", default="models/export/yolov8n.onnx")
    parser.add_argument("--manifest", default="configs/demo_scenario.yaml")
    parser.add_argument("--report", default="data/scenario_report.json")
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--max-seconds", type=float, default=8.0)
    parser.add_argument("--conf-threshold", type=float, default=0.2)
    parser.add_argument("--classes", default=",".join(SURVEILLANCE_CLASSES.keys()))
    parser.add_argument("--reset-db", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(LoggingConfig(level=args.log_level, file=None))

    if args.reset_db:
        _reset_database(args.db)

    scenario, manifest = _load_manifest(args.manifest)
    missing = [clip.path for clip in scenario if not Path(clip.path).exists()]
    if missing:
        logger.error("Missing sample videos: %s", missing)
        logger.error("Run: make download-sample-videos")
        return 1

    scenario_start = datetime.strptime(args.date, "%Y-%m-%d")
    allowed_classes = {c.strip() for c in args.classes.split(",") if c.strip()}

    store = EventStore(args.db)
    event_generator = EventGenerator(
        store=store,
        media_path=args.media_dir,
        zones_by_camera=_zones_from_manifest(manifest),
    )
    engine = InferenceEngine(
        model_path=args.model,
        conf_threshold=args.conf_threshold,
        allowed_classes=allowed_classes,
    )

    total_events = 0
    clip_reports = []
    for clip in scenario:
        started = time.perf_counter()
        events_created = _process_clip(
            clip=clip,
            engine=engine,
            event_generator=event_generator,
            scenario_start=scenario_start,
            sample_fps=args.sample_fps,
            max_seconds=args.max_seconds,
        )
        runtime_sec = time.perf_counter() - started
        total_events += events_created
        clip_reports.append(
            {
                "label": clip.label,
                "camera_id": clip.camera_id,
                "events_created": events_created,
                "runtime_sec": round(runtime_sec, 3),
            }
        )

    digest = DailyDigestGenerator(store=store).generate(scenario_start.date())
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "date": scenario_start.date().isoformat(),
                "db": args.db,
                "digest_items": digest.item_count,
                "events_created": total_events,
                "clips": clip_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(render_text_digest(digest))
    print()
    print(f"Scenario DB: {args.db}")
    print(f"Scenario report: {report_path}")
    print(f"Events created: {total_events}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
