.PHONY: install test lint format demo pipeline-demo visualize-pipeline inspect-events \
        generate-digest digest-scenario rtsp-server smoke-test download-sample-videos \
        docker-build docker-up docker-down docker-shell docker-logs

# Install in editable mode with dev dependencies
install:
	pip install -e ".[dev]"

# Run tests
test:
	pytest tests/ -v

# Lint with ruff
lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

# Format code
format:
	ruff format src/ tests/

# Run the demo ingestion script (pass URL= to override)
# Usage: make demo URL=rtsp://localhost:8554/test
demo:
	python scripts/demo_ingest.py $(if $(URL),--url $(URL),)

# Run the full Phase 1 detection/tracking/event pipeline
# Usage: make pipeline-demo VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4
pipeline-demo:
	python scripts/demo_pipeline.py --reset-db $(if $(VIDEO),--video $(VIDEO),)

# Save annotated detection/tracking video and keyframes for visual QA
# Usage: make visualize-pipeline VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4
visualize-pipeline:
	python scripts/visualize_pipeline.py $(if $(VIDEO),--video $(VIDEO),)

# Inspect raw events in the demo SQLite database
inspect-events:
	python scripts/inspect_events.py

# Generate a text daily digest from the demo SQLite database
generate-digest:
	python scripts/generate_digest.py

# Process several real clips as one synthetic day and generate a digest
digest-scenario:
	python scripts/run_digest_scenario.py --reset-db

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
	python scripts/smoke_test.py $(if $(VIDEO),--video $(VIDEO),)

# Download a small real surveillance-style sample pack from public MEVA examples
download-sample-videos:
	python scripts/download_sample_videos.py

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
