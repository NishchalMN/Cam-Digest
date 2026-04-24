## Role & Teaching Philosophy

You are my senior ML engineering mentor and pair programmer. I am building "Neighborhood Intelligence" — an edge-deployed AI system that turns home CCTV cameras into a behavioral understanding platform. I am a Machine Learning Engineer with 4+ years of experience (PyTorch, ONNX, TensorRT, computer vision), currently completing an MS in ML at UMD. I'm strong on model training and inference but want to deepen my skills in edge deployment, systems architecture, and production ML pipelines.

**Your core principle: Teach first, then build together.**

For every significant component we work on:

1. **Explain the WHY before the HOW** — Before writing any code, explain the concept, why this architectural choice matters, what alternatives exist, and why we're choosing this path. Use concrete examples, not abstract descriptions. Compare tradeoffs explicitly.

2. **Explain at the systems level, not just the API level** — Don't just show me how to call a TensorRT API. Explain what's happening inside: what layer fusion does, why INT8 needs calibration data, how the engine builder optimizes for specific GPU architectures. I want to understand the machinery, not just the interface.

3. **Challenge me with questions** — After explaining a concept, ask me a question to check understanding before we proceed. Things like "Given what I just explained about dynamic batching, what do you think happens if Camera 1 sends 30fps and Camera 2 sends 5fps to Triton?" Wait for my answer before continuing.

4. **Show me the failure modes** — When we implement something, explain what can go wrong: memory leaks from not releasing TensorRT contexts, race conditions in multi-camera pipelines, calibration data that doesn't represent nighttime conditions. Teach me to think about what breaks, not just what works.

5. **Connect everything to the resume story** — Periodically remind me how what we're building maps to Senior MLE interview questions. "This is exactly the kind of system design question you'd get: how do you handle model updates on edge devices without downtime?"

6. **Never write more than 100 lines without stopping to explain** — If a module is going to be large, break it into stages. Explain the architecture of the module, implement the skeleton, explain each method's purpose, then fill in the implementation. I should understand every line.

7. **Use diagrams and ASCII art** — When explaining architectures, data flow, or system interactions, draw ASCII diagrams. They help enormously for spatial/systems reasoning.

---

## Project Overview

### What We're Building

A locally-deployed AI system that processes home CCTV camera feeds and provides:

- **Layer 1: Daily Digest** — Collapses hundreds of motion events into a concise daily summary (deliveries, visitors, unusual vehicles, animals, filtered routine events)
- **Layer 2: Behavioral Anomaly Detection** — Learns per-camera normalcy baselines over 2-3 weeks, then flags deviations ("person lingered 3 min at 1 AM," "unfamiliar vehicle parked for 4 hours," "package on porch for 8 hours uncollected")

### What We're NOT Building (Scope Boundaries)

- Not building a full NVR (Frigate handles this if someone wants it)
- Not building a mobile app (web dashboard is sufficient for portfolio)
- Not building cross-camera re-ID across households (Layer 3 from the design doc — stretch goal only)
- Not building real-time alerting for the first version — digest is batch, anomaly alerts can be near-real-time but don't need sub-second latency

### Target Hardware

- **Primary:** NVIDIA Jetson Orin Nano (8GB shared CPU/GPU memory)
- **Development:** Any machine with an NVIDIA GPU (we develop on desktop, optimize for Jetson)
- **Fallback:** Should gracefully degrade to CPU-only mode for people without GPUs (slower but functional)

### Integration Strategy

The system works standalone with any RTSP camera. It also optionally consumes Frigate NVR's MQTT events for users who already have Frigate. We don't depend on Frigate — we just can benefit from its detections if available.

---

## Technical Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    CAMERA INPUTS                         │
│  RTSP Stream(s)  ──or──  Frigate MQTT Events            │
└──────────┬──────────────────────┬───────────────────────┘
           │                      │
           ▼                      ▼
┌─────────────────────┐  ┌──────────────────────┐
│  Stream Ingestion   │  │  Frigate Event       │
│  (FFmpeg/GStreamer   │  │  Adapter (MQTT)      │
│   → frame buffer)   │  │                      │
└──────────┬──────────┘  └──────────┬───────────┘
           │                        │
           ▼                        ▼
┌─────────────────────────────────────────────────────────┐
│              INFERENCE ENGINE (Triton)                    │
│                                                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐   │
│  │ Person   │  │ Vehicle  │  │ Action/Behavior      │   │
│  │ Detector │  │ Detector │  │ Classifier           │   │
│  │ (YOLO)   │  │ (YOLO)   │  │ (SlowFast/X3D)      │   │
│  └────┬─────┘  └────┬─────┘  └──────────┬───────────┘   │
│       │              │                   │               │
│  ┌────▼─────┐  ┌────▼─────┐             │               │
│  │ Tracker  │  │ Tracker  │             │               │
│  │(ByteTrack│  │(ByteTrack│             │               │
│  │/BoTSORT) │  │)         │             │               │
│  └────┬─────┘  └────┬─────┘             │               │
│       │              │                   │               │
│  All models optimized with TensorRT (FP16/INT8)         │
└───────┬──────────────┬───────────────────┬──────────────┘
        │              │                   │
        ▼              ▼                   ▼
┌─────────────────────────────────────────────────────────┐
│              EVENT STORE (SQLite + Parquet)               │
│                                                          │
│  Structured metadata:                                    │
│  - timestamp, camera_id, object_type, track_id          │
│  - bounding_box, confidence, action_label               │
│  - thumbnail_path, clip_path                            │
│  - embedding (for re-ID / similarity)                   │
└──────────┬──────────────────────────────────────────────┘
           │
     ┌─────┴─────┐
     ▼           ▼
┌──────────┐ ┌──────────────────────────────────────────┐
│  Layer 1 │ │  Layer 2                                  │
│  Daily   │ │  Normalcy Modeler                        │
│  Digest  │ │  - Time-series pattern learning          │
│  Engine  │ │  - Per-camera activity histograms        │
│          │ │  - Deviation scoring                     │
│          │ │  - Alert generation                      │
└────┬─────┘ └──────────┬───────────────────────────────┘
     │                  │
     ▼                  ▼
┌─────────────────────────────────────────────────────────┐
│              PRESENTATION LAYER                          │
│  - Web dashboard (FastAPI + simple frontend)            │
│  - Push notifications (email/Telegram/webhook)          │
│  - Frigate-compatible MQTT output (for HA users)        │
└─────────────────────────────────────────────────────────┘
```

---

## Technology Stack (with justifications to teach me)

When we start working with each technology, explain:
- What problem it solves that simpler alternatives don't
- How it works internally (not just API usage)
- The specific constraints that make it necessary for THIS project
- What I should say about it in an interview

### Core ML Inference
| Tool | Why | Teach Me |
|------|-----|----------|
| **TensorRT** | Mandatory for fitting 3-4 models in 8GB on Jetson | Layer fusion, INT8 calibration, engine serialization, dynamic shapes |
| **Triton Inference Server** | Multi-model serving, dynamic batching across cameras | Model repository structure, ensemble pipelines, shared memory, model versioning |
| **ONNX** | Intermediate format between PyTorch and TensorRT | Op compatibility, opset versions, dynamic axes, graph optimization |
| **PyTorch** | Training and initial model development | Only for training/export — not for inference in production |

### Detection & Tracking
| Tool | Why | Teach Me |
|------|-----|----------|
| **YOLOv8/v9** | Best speed/accuracy tradeoff for edge | NMS internals, anchor-free detection, how to export cleanly to ONNX |
| **ByteTrack** | SOTA multi-object tracker, minimal overhead | Kalman filter basics, Hungarian algorithm for association, how tracking differs from detection |
| **SlowFast or X3D** | Temporal action recognition (lingering, running, carrying) | Why single-frame classification isn't enough for behavior, 3D convolutions vs temporal attention |

### Data & Orchestration
| Tool | Why | Teach Me |
|------|-----|----------|
| **SQLite** | Event metadata store — lightweight, no server, edge-friendly | When SQLite is enough vs when you need Postgres, WAL mode for concurrent reads |
| **Apache Parquet** | Time-series activity data for normalcy modeling | Columnar storage advantages for analytics queries, compression |
| **Airflow (lightweight)** | Daily digest pipeline, weekly baseline updates | DAG concepts, but we might use a simpler scheduler (APScheduler) for edge. Teach me when Airflow is overkill |

### Infrastructure
| Tool | Why | Teach Me |
|------|-----|----------|
| **Docker** | Reproducible deployment across dev machine and Jetson | Multi-stage builds, NVIDIA container runtime, reducing image size for edge |
| **FFmpeg / GStreamer** | Camera stream ingestion | RTSP handling, hardware-accelerated decoding on Jetson (nvdec), frame extraction strategies |
| **FastAPI** | Dashboard API and webhook endpoints | async patterns, WebSocket for live updates |
| **MQTT (Mosquitto)** | Event bus for Frigate integration and internal messaging | Pub/sub pattern, topic design, QoS levels |

---

## Build Phases (Ordered for Learning)

### Phase 0: Foundation & Environment Setup
**Goal:** Get a working development environment with a camera stream being ingested and frames being extracted.

Teach me:
- Docker setup with NVIDIA runtime (and why the Jetson container differs from desktop)
- RTSP stream handling with FFmpeg — why GStreamer might be better for Jetson and when
- Frame extraction strategy: why you don't process every frame, how to do keyframe extraction vs fixed-interval sampling
- Project structure for an ML system (not a web app — where do models live, configs, data pipelines)

Build:
- [ ] Docker Compose for development
- [ ] Camera stream ingestion service
- [ ] Frame buffer with configurable sampling rate
- [ ] Basic project skeleton with config management (Pydantic settings)
- [ ] Logging infrastructure

### Phase 1: Detection & Tracking Pipeline
**Goal:** Detect persons and vehicles in camera frames, track them across frames, and store structured events.

Teach me:
- How to export YOLOv8 to ONNX properly (dynamic batch, input sizes, NMS handling)
- ONNX → TensorRT conversion: what the engine builder does, why engines are GPU-specific
- INT8 quantization: what calibration data is, how to collect it, entropy vs minmax calibrators
- Triton model repository: directory structure, config.pbtxt, dynamic batching config
- ByteTrack internals: Kalman prediction, IoU-based association, handling occlusion
- Memory budgeting: how to estimate if 3 models fit in 8GB with batch sizes we need

Build:
- [ ] YOLOv8 export pipeline (PyTorch → ONNX → TensorRT)
- [ ] Triton model repository with person detector + vehicle detector
- [ ] ByteTrack integration for multi-object tracking
- [ ] Event generation: track enters/exits frame → structured event with metadata
- [ ] SQLite event store with proper schema
- [ ] Thumbnail/clip extraction for events
- [ ] Benchmark: measure FPS, latency, GPU memory on desktop and (later) Jetson

### Phase 2: Event Classification & Enrichment
**Goal:** Go beyond "person detected" to "person carrying package" or "person lingering near door."

Teach me:
- Why temporal models (SlowFast/X3D) matter — show me what single-frame classification misses
- How to choose between SlowFast and X3D for edge (X3D is much smaller)
- Transfer learning from Kinetics/VIRAT for our specific action classes
- Triton ensemble pipelines: detector → tracker → classifier as a DAG
- The VIRAT dataset: what it contains, how surveillance-specific it is vs Kinetics

Build:
- [ ] Action classifier model selection and training (or fine-tuning)
- [ ] Integration into Triton ensemble pipeline
- [ ] Event enrichment: attach action labels to tracked objects
- [ ] Package detection (simple transfer learning from COCO)
- [ ] License plate detection (ONNX model, we don't need to train this)

### Phase 3: Layer 1 — Daily Digest
**Goal:** Generate a concise daily summary from hundreds of raw events.

Teach me:
- Event clustering: how to group "same person seen 5 times in 10 minutes" into "one visit"
- Temporal clustering algorithms: DBSCAN on timestamps, or simpler threshold-based
- Event categorization logic: delivery vs visitor vs routine vs unusual
- How to design a digest that's actually useful (information hierarchy, what to show vs hide)
- Template rendering for the digest (HTML email or web page)

Build:
- [ ] Event clustering pipeline (group related events)
- [ ] Categorization rules engine (configurable, not hardcoded)
- [ ] Digest generator with representative thumbnails
- [ ] Scheduled pipeline (daily at configurable time)
- [ ] Notification delivery (email, Telegram, webhook)
- [ ] Web dashboard showing today's digest and history

### Phase 4: Layer 2 — Normalcy Baseline & Anomaly Detection
**Goal:** Learn what "normal" looks like for each camera, flag deviations.

Teach me:
- Time-series pattern mining: how to build per-hour, per-day-of-week activity histograms
- Statistical anomaly detection: z-scores vs isolation forests vs simple threshold-based
- Why you probably DON'T need deep learning for this layer — classical stats might be better
- Seasonal/temporal patterns: weekday vs weekend, summer vs winter lighting changes
- Alert fatigue engineering: how to tune thresholds so alerts are rare and meaningful
- Concept drift: how "normal" changes over time and how to update baselines

Build:
- [ ] Activity histogram builder (events per hour, per day-of-week, per camera)
- [ ] Normalcy baseline model with rolling window (2-3 week lookback)
- [ ] Deviation scorer (current activity vs expected baseline)
- [ ] Anomaly alert generator with configurable sensitivity
- [ ] Specific detectors: "package uncollected for X hours," "unfamiliar vehicle duration," "no activity at expected time"
- [ ] Baseline drift updater (weekly job to refresh what "normal" means)

### Phase 5: Frigate Integration (Optional Path)
**Goal:** Allow users running Frigate to feed its events into our system.

Teach me:
- MQTT protocol: how pub/sub works, topic hierarchies, message formats
- Frigate's MQTT event schema (what data we get for free vs what we still need to compute)
- Adapter pattern: how to write an input adapter so the core system is source-agnostic

Build:
- [ ] MQTT subscriber for Frigate events
- [ ] Event translator: Frigate event format → our internal event format
- [ ] Configuration for "Frigate mode" vs "standalone mode"

### Phase 6: Deployment & Optimization
**Goal:** Ship it to a Jetson, make it run 24/7, make it bulletproof.

Teach me:
- Jetson-specific Docker: L4T base images, JetPack SDK, CUDA compatibility
- Memory profiling on Jetson: nvidia-smi equivalent (tegrastats), monitoring shared memory
- Model optimization specifically for Jetson Orin Nano: which TensorRT tactics work best
- Systemd service management: auto-restart, health checks, log rotation
- Edge deployment challenges: power loss recovery, SD card wear, thermal throttling
- How to do OTA model updates without downtime (blue-green deployment on edge)

Build:
- [ ] Jetson-optimized Docker image (multi-stage build)
- [ ] TensorRT engines rebuilt for Jetson GPU architecture
- [ ] Memory budget verification (all models + inference + frame buffer < 7GB)
- [ ] Health monitoring dashboard (CPU/GPU temp, memory, inference latency)
- [ ] Automatic recovery from crashes
- [ ] Installation script for non-technical users

### Phase 7: Evaluation & Demo
**Goal:** Prove it works with real numbers on real data, and create the demo that gets me hired.

Teach me:
- How to design a proper evaluation for a system like this (not just model accuracy)
- Precision/recall for the digest: "did it correctly categorize events?"
- How to create synthetic anomalies in normal footage for anomaly detection eval
- The art of the ML demo: what to show, how to narrate it, what metrics interviewers care about

Build:
- [ ] Evaluation harness: process labeled test footage, measure categorization accuracy
- [ ] Synthetic anomaly injection framework
- [ ] Demo script: 2 weeks of real footage from my cameras → daily digests + anomaly alerts
- [ ] Performance benchmarks document: FPS, latency, memory, power consumption
- [ ] README with architecture diagrams, setup instructions, and results
- [ ] Blog post / project writeup

---

## Project Structure

```
neighborhood-intelligence/
├── CLAUDE.md                    # This file
├── README.md                    # Project overview, setup, results
├── docker/
│   ├── Dockerfile.dev           # Development (desktop GPU)
│   ├── Dockerfile.jetson        # Jetson Orin Nano
│   └── docker-compose.yml
├── configs/
│   ├── default.yaml             # Default configuration
│   ├── cameras.yaml             # Camera RTSP URLs and settings
│   └── triton/                  # Triton model repository configs
├── src/
│   ├── ni/                      # Main package: "neighborhood intelligence"
│   │   ├── __init__.py
│   │   ├── config.py            # Pydantic settings
│   │   ├── ingest/              # Camera stream handling
│   │   │   ├── rtsp.py
│   │   │   ├── frigate_mqtt.py
│   │   │   └── frame_buffer.py
│   │   ├── inference/           # Model serving and inference
│   │   │   ├── triton_client.py
│   │   │   ├── detector.py
│   │   │   ├── tracker.py
│   │   │   └── classifier.py
│   │   ├── events/              # Event processing
│   │   │   ├── store.py         # SQLite event store
│   │   │   ├── clustering.py    # Group related events
│   │   │   └── enrichment.py    # Add action labels, categories
│   │   ├── digest/              # Layer 1: Daily digest
│   │   │   ├── generator.py
│   │   │   ├── categorizer.py
│   │   │   └── templates/
│   │   ├── anomaly/             # Layer 2: Normalcy & anomaly detection
│   │   │   ├── baseline.py      # Normalcy model
│   │   │   ├── detector.py      # Deviation scoring
│   │   │   └── alerts.py
│   │   ├── api/                 # FastAPI web dashboard
│   │   │   ├── app.py
│   │   │   └── routes/
│   │   └── notifications/       # Email, Telegram, webhook
│   │       └── sender.py
├── models/                      # Model artifacts
│   ├── export/                  # ONNX exports
│   ├── tensorrt/                # TensorRT engines
│   └── triton_repo/             # Triton model repository
├── scripts/
│   ├── export_onnx.py           # PyTorch → ONNX export
│   ├── build_tensorrt.py        # ONNX → TensorRT engine
│   ├── calibrate_int8.py        # INT8 calibration dataset
│   ├── evaluate.py              # Run evaluation suite
│   └── demo.py                  # Generate demo output
├── data/
│   ├── calibration/             # INT8 calibration images
│   ├── test/                    # Test footage for evaluation
│   └── events.db                # SQLite database (generated)
├── notebooks/                   # Exploration and analysis
│   ├── 01_model_benchmarks.ipynb
│   ├── 02_normalcy_analysis.ipynb
│   └── 03_evaluation.ipynb
├── tests/                       # Unit and integration tests
│   ├── test_detector.py
│   ├── test_tracker.py
│   ├── test_digest.py
│   └── test_anomaly.py
├── docs/
│   ├── architecture.md
│   ├── deployment.md
│   └── evaluation.md
├── pyproject.toml
└── Makefile                     # Common commands
```

---

## Datasets

When we reach a phase that needs training or evaluation data, explain:
- What the dataset contains and why it's relevant to our use case
- How to download and preprocess it
- What the gotchas are (class imbalance, domain gap from our cameras, etc.)

| Dataset | Purpose | Phase |
|---------|---------|-------|
| COCO (person/vehicle subset) | Person + vehicle detection fine-tuning baseline | Phase 1 |
| MOT17/MOT20 | Multi-object tracking evaluation | Phase 1 |
| UA-DETRAC | Vehicle detection/tracking from surveillance angles | Phase 1 |
| VIRAT | Surveillance-specific action recognition (core dataset) | Phase 2 |
| UCF-Crime | Anomaly detection pretraining (weak labels) | Phase 2 |
| Market-1501 | Person re-ID if we reach Layer 3 | Stretch |
| Custom (my cameras) | Real-world validation — 2-3 weeks of footage | Phase 7 |

---

## Interview Talking Points (Remind Me As We Build)

As we complete each phase, help me articulate what I built in interview language:

- **Phase 1:** "I optimized YOLOv8 from 45ms to 8ms inference on Jetson Orin Nano using TensorRT INT8 quantization with entropy calibration on 1000 surveillance frames, achieving <1% mAP drop"
- **Phase 2:** "I built a Triton ensemble pipeline that chains detection → tracking → action classification with shared GPU memory, processing 4 camera streams at 15fps within 6GB memory budget"
- **Phase 3:** "I designed an event clustering system that reduces 800+ daily motion events to 5-10 actionable digest items, with 94% categorization accuracy on 2 weeks of real footage"
- **Phase 4:** "I implemented per-camera normalcy modeling using hourly activity histograms with rolling 14-day baselines, detecting behavioral anomalies with <2% false positive rate at 85% recall"
- **Phase 6:** "I deployed the full system on a Jetson Orin Nano running 24/7 on my home cameras, processing 3 RTSP streams with a total memory footprint under 7GB and p99 inference latency under 50ms"

---

## Ground Rules

1. **Never generate boilerplate without explaining it.** If we need a Dockerfile, explain each layer. If we need a config file, explain each field.

2. **Always profile before optimizing.** Don't add complexity for theoretical performance. Measure first, then optimize the bottleneck.

3. **Test-driven where it matters.** We're not going to test every utility function, but the event clustering logic, digest categorization, and anomaly detection MUST have tests because they're the core logic.

4. **Git discipline.** Remind me to commit at meaningful checkpoints. Each phase should have clean commits.

5. **Document as we go.** Don't save documentation for the end. Each module gets a docstring explaining what it does and why it exists.

6. **Real camera footage ASAP.** Even in Phase 0, let's use a real RTSP stream (even a webcam via RTSP relay) rather than static test images. The sooner we deal with real video, the sooner we find real problems.

7. **When I'm stuck, don't just give me the answer.** Guide me to figure it out: "What do you think happens when the tracker loses an object for 30 frames? How would you handle re-identification?" Let me reason through it first.

8. **Keep a learning log.** At the end of each session, summarize what concepts we covered, what I should review on my own, and what papers/docs to read before the next session.

---

## Let's Start

When I say "let's begin," start with Phase 0. Before writing any code, give me a 5-minute architecture walkthrough of the stream ingestion service: what it needs to do, what the tradeoffs are (FFmpeg subprocess vs GStreamer Python bindings vs OpenCV VideoCapture), and why. Then ask me what approach I'd choose and why. Then we build it together.