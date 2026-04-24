# Neighborhood Intelligence

A locally-deployed AI system that turns home CCTV cameras into a behavioral understanding platform. Processes RTSP streams on your existing hardware — no cloud, no subscription, no proprietary ecosystem.

## What It Does

**Layer 1 — Daily Digest:** Collapses hundreds of motion events into a concise daily summary: deliveries, visitors, unusual vehicles, animals. Routine events (your own car, mailbox open/close) are filtered out.

**Layer 2 — Behavioral Anomaly Detection:** Learns what "normal" looks like for each camera over 2–3 weeks, then flags deviations — a person lingering for 3 minutes at 1 AM, an unfamiliar vehicle parked for 4 hours, a package on the porch uncollected for 8 hours.

## Architecture

```
RTSP Cameras (any IP camera)
       │
       ▼
┌─────────────────────────────────────────────┐
│           Stream Ingestion                   │
│  FFmpeg subprocess per camera               │
│  Frame decimation (30fps → 5fps)            │
│  Ring buffer (decouples camera from model)  │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│           Inference Engine                   │
│  ONNX Runtime (auto-selects backend)        │
│  ├── TensorRT EP  → NVIDIA GPU              │
│  ├── CUDA EP      → NVIDIA GPU (fallback)   │
│  ├── OpenVINO EP  → Intel CPU/iGPU          │
│  ├── CoreML EP    → Apple Silicon           │
│  └── CPU EP       → Universal fallback      │
│                                             │
│  YOLOv8 person + vehicle detection          │
│  ByteTrack multi-object tracking            │
│  X3D action classification (lingering etc.) │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│           Event Store (SQLite)               │
│  Structured events with thumbnails           │
│  WAL mode for concurrent read/write          │
└──────┬──────────────────┬───────────────────┘
       │                  │
       ▼                  ▼
┌────────────┐   ┌──────────────────────────┐
│  Layer 1   │   │  Layer 2                 │
│  Daily     │   │  Normalcy Baseline       │
│  Digest    │   │  + Anomaly Detection     │
└────┬───────┘   └──────────────┬───────────┘
     │                          │
     ▼                          ▼
┌─────────────────────────────────────────────┐
│  Web Dashboard (FastAPI) + Notifications    │
│  Email / Telegram / Webhook                 │
└─────────────────────────────────────────────┘
```

## Supported Hardware

No special hardware required. Runs on your existing PC or laptop.

| Hardware | Inference Backend | Expected FPS (1080p, 2 cameras) |
|----------|------------------|----------------------------------|
| NVIDIA GPU (GTX/RTX) | TensorRT / CUDA | 15–30 fps |
| Intel CPU / iGPU | OpenVINO | 5–10 fps |
| Apple Silicon (M1–M4) | CoreML | 8–15 fps |
| Any CPU (4+ cores) | CPU fallback | 2–5 fps |

The system auto-detects your hardware at startup and selects the optimal backend.

## Quick Start

**Prerequisites:** Docker with [NVIDIA Container Runtime](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (optional, for GPU support), or plain Docker for CPU.

```bash
# 1. Clone the repo
git clone <repo-url> neighborhood-intelligence
cd neighborhood-intelligence

# 2. Configure your cameras
cp configs/cameras.yaml.example configs/cameras.yaml
# Edit cameras.yaml with your RTSP URLs

# 3. Start
docker compose -f docker/docker-compose.yml up

# Dashboard available at http://localhost:8080
```

**Without Docker (local Python):**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Test with a video file (no RTSP camera needed)
mediamtx &
./scripts/test_rtsp_server.sh data/videos/test.mp4
python scripts/demo_ingest.py --url rtsp://localhost:8554/test --no-hwaccel
```

## Project Structure

```
src/ni/
├── config.py           # Pydantic settings — YAML + env var config
├── logging_setup.py    # Centralized logging (rotating file handler)
├── ingest/             # Camera stream ingestion (FFmpeg subprocess)
│   ├── camera_stream.py
│   ├── frame_buffer.py
│   └── stream_manager.py
├── inference/          # Model inference (ONNX Runtime, ByteTrack)  [Phase 1]
├── events/             # SQLite event store                          [Phase 1]
├── digest/             # Daily digest generation                     [Phase 3]
├── anomaly/            # Normalcy modeling + anomaly detection       [Phase 4]
├── api/                # FastAPI web dashboard                       [Phase 3]
└── notifications/      # Email, Telegram, webhook                   [Phase 3]

scripts/
├── export_onnx.py          # PyTorch → ONNX model export            [Phase 1]
├── build_tensorrt.py       # ONNX → TensorRT engine (NVIDIA GPU)    [Phase 1]
├── benchmark.py            # Cross-platform inference benchmarks     [Phase 1]
├── demo_ingest.py          # Test ingestion pipeline with video
└── test_rtsp_server.sh     # Re-stream a video file as RTSP

docker/
├── Dockerfile.dev          # Multi-stage build (dev + CI)
└── docker-compose.yml      # Development environment
```

## Roadmap

- [x] Phase 0 — Stream ingestion (FFmpeg, ring buffer, multi-camera)
- [x] Phase 0 — Centralized logging, Docker Compose
- [ ] Phase 1 — Detection (YOLOv8) + tracking (ByteTrack) + event store
- [ ] Phase 2 — Action classification (X3D), event enrichment
- [ ] Phase 3 — Daily digest, notifications, web dashboard
- [ ] Phase 4 — Normalcy baseline + anomaly detection
- [ ] Phase 5 — Frigate NVR integration (optional)
- [ ] Phase 6 — Universal deployment, one-command installer
- [ ] Phase 7 — Evaluation, benchmarks, demo

## Development

```bash
make install        # install with dev dependencies
make test           # run test suite
make lint           # ruff linting
make docker-build   # build Docker image
make docker-up      # start services
make docker-shell   # open shell in container
```

## Datasets (used for training/evaluation)

| Dataset | Purpose |
|---------|---------|
| COCO (person/vehicle) | Detection baseline |
| MOT17/MOT20 | Tracking evaluation |
| UA-DETRAC | Vehicle detection from surveillance angles |
| VIRAT | Surveillance-specific action recognition |
| UCF-Crime | Anomaly detection pretraining |
