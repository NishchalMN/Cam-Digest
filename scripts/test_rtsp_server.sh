#!/bin/bash
# Re-streams a local video file as an RTSP feed for development.
#
# Requires: ffmpeg, mediamtx (lightweight RTSP server)
#
# Setup (one-time):
#   brew install ffmpeg
#   brew install mediamtx   # or download from https://github.com/bluenviron/mediamtx/releases
#
# Usage:
#   1. Place a test video in data/videos/ (any .mp4 file)
#   2. Start mediamtx:    mediamtx &
#   3. Run this script:   ./scripts/test_rtsp_server.sh data/videos/test.mp4
#   4. Stream is now at:  rtsp://localhost:8554/test
#
# How it works:
#   mediamtx is a tiny RTSP server that accepts incoming streams and re-publishes them.
#   FFmpeg reads our video file, re-encodes to H.264, and pushes to mediamtx via RTSP.
#   Our ingestion code then connects to mediamtx as if it were a real camera.

VIDEO_FILE="${1:?Usage: $0 <video_file>}"

if [ ! -f "$VIDEO_FILE" ]; then
    echo "Error: File not found: $VIDEO_FILE"
    exit 1
fi

echo "Streaming $VIDEO_FILE to rtsp://localhost:8554/test"
echo "Press Ctrl+C to stop"
echo ""

# -re: read at native framerate (simulates real-time camera)
# -stream_loop -1: loop forever (camera never stops)
# -c:v libx264: encode as H.264 (what real cameras output)
# -f rtsp: output as RTSP stream to mediamtx
ffmpeg \
    -re \
    -stream_loop -1 \
    -i "$VIDEO_FILE" \
    -c:v libx264 \
    -preset ultrafast \
    -tune zerolatency \
    -f rtsp \
    rtsp://localhost:8554/test
