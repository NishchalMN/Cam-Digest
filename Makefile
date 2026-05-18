.PHONY: install test lint format demo pipeline-demo visualize-pipeline inspect-events \
        generate-digest digest-scenario digest-html-demo evaluate-digest ni-doctor \
        virat-scenario virat-html-demo evaluate-virat \
        rtsp-server smoke-test download-sample-videos \
        docker-build docker-up docker-down docker-shell docker-logs

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
PYTEST ?= $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)

# Install in editable mode with dev dependencies
install:
	$(PYTHON) -m pip install -e ".[dev]"

# Run tests
test:
	$(PYTEST) tests/ -v

# Lint with ruff
lint:
	$(RUFF) check src/ tests/ scripts/
	$(RUFF) format --check src/ tests/ scripts/

# Format code
format:
	$(RUFF) format src/ tests/

# Run the demo ingestion script (pass URL= to override)
# Usage: make demo URL=rtsp://localhost:8554/test
demo:
	$(PYTHON) scripts/demo_ingest.py $(if $(URL),--url $(URL),)

# Run the full Phase 1 detection/tracking/event pipeline
# Usage: make pipeline-demo VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4
pipeline-demo:
	$(PYTHON) scripts/demo_pipeline.py --reset-db $(if $(VIDEO),--video $(VIDEO),)

# Save annotated detection/tracking video and keyframes for visual QA
# Usage: make visualize-pipeline VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4
visualize-pipeline:
	$(PYTHON) scripts/visualize_pipeline.py $(if $(VIDEO),--video $(VIDEO),)

# Inspect raw events in the demo SQLite database
inspect-events:
	$(PYTHON) scripts/inspect_events.py

# Generate a text daily digest from the demo SQLite database
generate-digest:
	$(PYTHON) scripts/generate_digest.py

# Process several real clips as one synthetic day and generate a digest
digest-scenario:
	$(PYTHON) scripts/run_digest_scenario.py --manifest configs/demo_scenario.yaml --reset-db

# Render the scenario digest as static HTML
digest-html-demo:
	$(PYTHON) scripts/render_digest_html.py --db data/scenario_events.db --out data/digests/demo.html --enrich none

# Evaluate the scenario digest against the manifest
evaluate-digest:
	$(PYTHON) scripts/evaluate_digest.py --manifest configs/demo_scenario.yaml --db data/scenario_events.db

# Process the local VIRAT static-camera clip as the stronger digest evaluation.
virat-scenario:
	$(PYTHON) scripts/run_digest_scenario.py --manifest configs/virat_s_000002_eval.yaml \
	  --db data/virat_eval_events.db --media-dir data/virat_eval_media \
	  --report data/virat_eval_report.json --date 2026-05-17 \
	  --sample-fps 1 --max-seconds 303 --reset-db

# Render the VIRAT evaluation digest as static HTML.
virat-html-demo:
	$(PYTHON) scripts/render_digest_html.py --db data/virat_eval_events.db \
	  --out data/digests/virat_s_000002.html --date 2026-05-17 --enrich none

# Evaluate the VIRAT digest against the scenario manifest.
evaluate-virat:
	$(PYTHON) scripts/evaluate_digest.py --manifest configs/virat_s_000002_eval.yaml \
	  --db data/virat_eval_events.db --date 2026-05-17 --report data/virat_eval_report.json

# Print hardware capability and runtime recommendation
ni-doctor:
	$(PYTHON) scripts/ni_doctor.py --explain

# Start test RTSP server (pass VIDEO= for the video file)
# Usage: make rtsp-server VIDEO=data/videos/test.mp4
rtsp-server:
	./scripts/test_rtsp_server.sh $(VIDEO)

# Generate a synthetic test video (no camera needed)
generate-test-video:
	ffmpeg -f lavfi -i "testsrc2=size=1280x720:rate=30" -t 30 -c:v libx264 -preset fast -y \
	  data/videos/test_pattern.mp4

# Run end-to-end smoke test using a local video file (no RTSP server needed)
# Usage: make smoke-test
# Usage: make smoke-test VIDEO=data/videos/my_video.mp4
smoke-test:
	$(PYTHON) scripts/smoke_test.py $(if $(VIDEO),--video $(VIDEO),)

# Download a small real surveillance-style sample pack from public MEVA examples
download-sample-videos:
	$(PYTHON) scripts/download_sample_videos.py

# ─── Docker targets ───────────────────────────────────────────────────────────

# Build the Docker image
docker-build:
	docker compose -f docker/docker-compose.yml build

# Start all services (detached)
docker-up:
	docker compose -f docker/docker-compose.yml up -d

# Stop all services
docker-down:
	docker compose -f docker/docker-compose.yml down

# Open a shell inside the running ni container
docker-shell:
	docker compose -f docker/docker-compose.yml exec ni bash

# Tail logs from the ni container
docker-logs:
	docker compose -f docker/docker-compose.yml logs -f ni
