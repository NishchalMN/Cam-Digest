.PHONY: install test lint demo rtsp-server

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
