"""Tests for digest scenario evaluator CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from ni.events.models import Event
from ni.events.store import EventStore


def test_evaluate_digest_script_passes_for_fixture(tmp_path):
    db_path = tmp_path / "events.db"
    evidence = tmp_path / "evidence.jpg"
    evidence.write_bytes(b"image")
    store = EventStore(str(db_path))
    store.insert(
        Event(
            camera_id="driveway",
            track_id=1,
            class_name="car",
            confidence=0.9,
            thumbnail_path=str(evidence),
            evidence_json=json.dumps(
                {"start": str(evidence), "middle": str(evidence), "end": str(evidence)}
            ),
            behavior_json=json.dumps({"facts": [{"type": "vehicle_activity"}]}),
            entered_at=datetime(2026, 5, 17, 10, 0, 0),
            exited_at=datetime(2026, 5, 17, 10, 0, 0) + timedelta(seconds=8),
            duration_sec=8,
            action_label="vehicle_activity",
        )
    )
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        """
clips:
  - label: vehicle
expected:
  min_digest_items: 1
  min_evidence_items: 1
  required_categories: ["vehicle"]
""",
        encoding="utf-8",
    )

    env = {**os.environ, "PYTHONPATH": str(Path.cwd() / "src")}
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_digest.py",
            "--manifest",
            str(manifest),
            "--db",
            str(db_path),
            "--date",
            "2026-05-17",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0
    assert "RESULT: PASS" in result.stdout
