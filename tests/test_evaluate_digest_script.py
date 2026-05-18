"""Tests for digest scenario evaluator CLI."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from ni.digest.models import DigestItem
from ni.events.models import Event
from ni.events.store import EventStore

_SPEC = importlib.util.spec_from_file_location(
    "evaluate_digest_script",
    Path.cwd() / "scripts" / "evaluate_digest.py",
)
_EVALUATE_DIGEST = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_EVALUATE_DIGEST)
_has_mixed_triptych = _EVALUATE_DIGEST._has_mixed_triptych
_has_unsupported_temporal_claim = _EVALUATE_DIGEST._has_unsupported_temporal_claim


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


def test_evaluator_detects_mixed_single_track_triptych():
    item = DigestItem(
        title="Person activity",
        summary="summary",
        category="person_activity",
        camera_id="front_door",
        class_name="person",
        started_at=datetime(2026, 5, 17, 8, 0, 0),
        ended_at=datetime(2026, 5, 17, 8, 0, 5),
        event_count=3,
        evidence_paths={
            "start": "track_1_person_start_0.jpg",
            "middle": "track_2_person_middle_1.jpg",
            "end": "track_3_person_end_2.jpg",
        },
        evidence_mode="single_track_triptych",
    )

    assert _has_mixed_triptych(item)


def test_evaluator_rejects_temporal_claim_on_multi_track_item():
    item = DigestItem(
        title="Pass-through activity",
        summary="summary",
        category="pass_through",
        camera_id="front_door",
        class_name="person",
        started_at=datetime(2026, 5, 17, 8, 0, 0),
        ended_at=datetime(2026, 5, 17, 8, 0, 5),
        event_count=3,
        evidence_mode="multi_track_grid",
        quality_level="high",
    )

    assert _has_unsupported_temporal_claim(item)
