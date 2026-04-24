"""
Smoke test: verifies the stream ingestion pipeline end-to-end using a local video file.

Why a local file instead of RTSP:
  A real smoke test should not depend on external services (mediamtx, network).
  FFmpeg accepts file paths just like RTSP URLs — the same code path is exercised.
  The only difference is the input protocol; decoding, frame buffer, and reader
  thread are identical.

What this tests:
  1. ffprobe can detect resolution from a local video file
  2. FFmpeg decodes the video and outputs raw BGR frames to stdout
  3. CameraStream reader thread assembles frames correctly
  4. FrameBuffer receives and stores frames
  5. StreamManager orchestrates startup/shutdown cleanly

Usage:
  python scripts/smoke_test.py
  python scripts/smoke_test.py --video data/videos/test_pattern.mp4
  python scripts/smoke_test.py --duration 5 --min-frames 15

Exit codes: 0 = pass, 1 = fail
"""

from __future__ import annotations

import argparse
import sys
import time
import logging

# Ensure src/ is on the path when run directly
sys.path.insert(0, "src")

from ni.config import AppConfig, CameraConfig, StreamConfig, LoggingConfig
from ni.ingest import StreamManager
from ni.logging_setup import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Neighborhood Intelligence smoke test")
    parser.add_argument("--video", default="data/videos/test_pattern.mp4")
    parser.add_argument("--duration", type=float, default=10.0, help="Test duration in seconds")
    parser.add_argument("--min-frames", type=int, default=20, help="Minimum frames to receive")
    parser.add_argument("--fps", type=int, default=5, help="Target FPS for frame decimation")
    args = parser.parse_args()

    # Quiet logging during test — only show warnings and errors
    setup_logging(LoggingConfig(level="WARNING", file=None))
    logger = logging.getLogger("smoke_test")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[smoke] %(message)s"))
    logger.addHandler(handler)

    logger.info(f"=== Neighborhood Intelligence Smoke Test ===")
    logger.info(f"Video: {args.video}")

    # ── Preflight ──────────────────────────────────────────────────────────
    import shutil, pathlib
    if not pathlib.Path(args.video).exists():
        logger.error(f"Video file not found: {args.video}")
        logger.error("Generate one with: make generate-test-video")
        return 1

    if not shutil.which("ffmpeg"):
        logger.error("ffmpeg not found in PATH. Install with: brew install ffmpeg")
        return 1

    if not shutil.which("ffprobe"):
        logger.error("ffprobe not found (usually installed with ffmpeg)")
        return 1

    # ── Build config using local video file as camera "URL" ────────────────
    # FFmpeg accepts file paths as input — same code path as RTSP, no server needed
    video_path = str(pathlib.Path(args.video).resolve())
    config = AppConfig(
        stream=StreamConfig(
            target_fps=args.fps,
            hwaccel=False,          # no GPU on CI/local Mac
            buffer_size=30,         # larger buffer to absorb any read bursts
            reconnect_delay=2.0,
            max_reconnect_attempts=2,
            transport="tcp",        # ignored for file inputs, harmless
        ),
        cameras=[
            CameraConfig(
                id="smoke_test",
                url=video_path,     # local file path — ffprobe + ffmpeg handle it natively
            )
        ],
    )

    # ── Start stream ───────────────────────────────────────────────────────
    logger.info(f"Starting ingestion pipeline (target {args.fps} fps)...")
    manager = StreamManager(config)
    manager.start_all()

    # Wait for FFmpeg to decode and buffer first frames
    time.sleep(3)

    # ── Collect frames ─────────────────────────────────────────────────────
    logger.info(f"Collecting frames for {args.duration}s...")
    start = time.monotonic()
    unique_frames: set[int] = set()
    last_checked = -1

    while time.monotonic() - start < args.duration:
        frame = manager.get_frame("smoke_test")
        if frame is not None and frame.frame_number != last_checked:
            unique_frames.add(frame.frame_number)
            last_checked = frame.frame_number

            # Basic frame validation: correct shape and dtype
            h, w, c = frame.data.shape
            assert c == 3, f"Expected 3 channels, got {c}"
            assert frame.data.dtype.name == "uint8", f"Expected uint8, got {frame.data.dtype}"
            assert frame.camera_id == "smoke_test"
            assert frame.timestamp > 0

        time.sleep(0.05)

    manager.stop_all()

    # ── Evaluate ───────────────────────────────────────────────────────────
    n = len(unique_frames)
    fps_observed = n / args.duration
    stats = manager.get_stats()
    buf_stats = stats.get("smoke_test", {}).get("buffer", {})

    logger.info(f"Unique frames received: {n} ({fps_observed:.1f} fps observed)")
    logger.info(f"Buffer stats: {buf_stats}")

    if n < args.min_frames:
        logger.error(
            f"FAILED: only received {n} frames, expected at least {args.min_frames}"
        )
        logger.error("This suggests FFmpeg is not decoding or the reader thread is blocked.")
        return 1

    logger.info(f"=== SMOKE TEST PASSED ({n} frames @ {fps_observed:.1f} fps) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
