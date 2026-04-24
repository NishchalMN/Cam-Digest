.PHONY: install test lint format demo rtsp-server smoke-test \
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

# Start test RTSP server (pass VIDEO= for the video file)
# Usage: make rtsp-server VIDEO=data/videos/test.mp4
rtsp-server:
	./scripts/test_rtsp_server.sh $(VIDEO)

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
