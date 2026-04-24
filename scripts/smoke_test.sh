#!/bin/bash
# Smoke test: verifies the full stream ingestion pipeline end-to-end.
#
# What it tests:
#   1. mediamtx RTSP server can be started
#   2. FFmpeg can re-stream a local video file as RTSP
#   3. Our ingestion pipeline connects, decodes frames, and fills the buffer
#   4. Frames are actually received (not just "no error" — we check frame count)
#   5. All processes clean up on exit (no zombie FFmpeg processes)
#
# Usage:
#   ./scripts/smoke_test.sh                          # uses data/videos/test_pattern.mp4
#   ./scripts/smoke_test.sh data/videos/my_video.mp4
#
# Exit codes:
#   0 = success
#   1 = failure (see error message)

set -euo pipefail

VIDEO_FILE="${1:-data/videos/test_pattern.mp4}"
RTSP_URL="rtsp://localhost:8554/smoke_test"
DURATION_SEC=10
MIN_FRAMES=20   # at 5fps over 10s we expect ~50 frames; 20 is a conservative pass threshold
MEDIAMTX_PORT=8554

# ─── Colors ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()    { echo -e "${GREEN}[smoke]${NC} $*"; }
warning() { echo -e "${YELLOW}[smoke]${NC} $*"; }
error()   { echo -e "${RED}[smoke]${NC} $*" >&2; }

# ─── Cleanup on exit ─────────────────────────────────────────────────────────
MEDIAMTX_PID=""
FFMPEG_PID=""

cleanup() {
    info "Cleaning up..."
    [ -n "$FFMPEG_PID" ]   && kill "$FFMPEG_PID"   2>/dev/null || true
    [ -n "$MEDIAMTX_PID" ] && kill "$MEDIAMTX_PID" 2>/dev/null || true
    # Make sure no stray FFmpeg processes linger
    pkill -f "rtsp://localhost:${MEDIAMTX_PORT}/smoke_test" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# ─── Preflight checks ────────────────────────────────────────────────────────
info "=== Neighborhood Intelligence Smoke Test ==="
info "Video: $VIDEO_FILE"

if [ ! -f "$VIDEO_FILE" ]; then
    error "Test video not found: $VIDEO_FILE"
    error "Generate one with: ffmpeg -f lavfi -i 'testsrc2=size=1280x720:rate=30' -t 30 -c:v libx264 -y data/videos/test_pattern.mp4"
    exit 1
fi

for cmd in ffmpeg mediamtx python; do
    if ! command -v "$cmd" &>/dev/null; then
        error "Required command not found: $cmd"
        error "Install with: brew install $cmd"
        exit 1
    fi
done

# Check Python package is installed
if ! python -c "import ni" 2>/dev/null; then
    error "ni package not installed. Run: pip install -e '.[dev]'"
    exit 1
fi

# ─── Start mediamtx RTSP server ──────────────────────────────────────────────
info "Starting mediamtx RTSP server on port $MEDIAMTX_PORT..."
mediamtx configs/mediamtx.yml >/tmp/mediamtx.log 2>&1 &
MEDIAMTX_PID=$!

# Give mediamtx a moment to bind the port
sleep 1

if ! kill -0 "$MEDIAMTX_PID" 2>/dev/null; then
    error "mediamtx failed to start. Check /tmp/mediamtx.log"
    exit 1
fi
info "mediamtx started (PID $MEDIAMTX_PID)"

# ─── Re-stream video as RTSP ─────────────────────────────────────────────────
info "Streaming $VIDEO_FILE as RTSP..."
ffmpeg -re -stream_loop -1 -i "$VIDEO_FILE" \
    -c:v libx264 -preset ultrafast -tune zerolatency \
    -f rtsp "$RTSP_URL" \
    >/tmp/ffmpeg_stream.log 2>&1 &
FFMPEG_PID=$!

sleep 2  # Give FFmpeg time to connect and start streaming

if ! kill -0 "$FFMPEG_PID" 2>/dev/null; then
    error "FFmpeg streamer failed. Check /tmp/ffmpeg_stream.log"
    exit 1
fi
info "RTSP stream live at $RTSP_URL"

# ─── Run ingestion pipeline ──────────────────────────────────────────────────
info "Running ingestion pipeline for ${DURATION_SEC}s..."

# The Python script counts received frames and exits with the count
FRAME_COUNT=$(python - <<PYEOF
import sys, time
sys.path.insert(0, 'src')

from ni.config import AppConfig, CameraConfig, StreamConfig
from ni.ingest import StreamManager
from ni.logging_setup import setup_logging
from ni.config import LoggingConfig

setup_logging(LoggingConfig(level="WARNING", file=None))  # quiet during test

config = AppConfig(
    stream=StreamConfig(target_fps=5, hwaccel=False, buffer_size=10),
    cameras=[CameraConfig(id="smoke_test", url="$RTSP_URL")],
)

manager = StreamManager(config)
manager.start_all()
time.sleep(3)  # wait for FFmpeg to connect and buffer frames

start = time.monotonic()
frame_count = 0
last_frame_num = -1

while time.monotonic() - start < ${DURATION_SEC}:
    frame = manager.get_frame("smoke_test")
    if frame and frame.frame_number != last_frame_num:
        frame_count += 1
        last_frame_num = frame.frame_number
    time.sleep(0.1)

manager.stop_all()
print(frame_count)
PYEOF
)

# ─── Evaluate result ─────────────────────────────────────────────────────────
info "Received $FRAME_COUNT unique frames in ${DURATION_SEC}s"

if [ "$FRAME_COUNT" -lt "$MIN_FRAMES" ]; then
    error "FAILED: received only $FRAME_COUNT frames, expected at least $MIN_FRAMES"
    error "This suggests the ingestion pipeline is not decoding frames correctly."
    exit 1
fi

info "=== SMOKE TEST PASSED ==="
info "Pipeline received $FRAME_COUNT frames (~$(echo "$FRAME_COUNT / $DURATION_SEC" | bc) fps)"
