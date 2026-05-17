#!/usr/bin/env python
"""Evaluate a generated digest against a scenario manifest."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import yaml

from ni.digest import DailyDigestGenerator
from ni.events.store import EventStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate digest scenario output")
    parser.add_argument("--manifest", default="configs/demo_scenario.yaml")
    parser.add_argument("--db", default="data/scenario_events.db")
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument("--report", default="data/scenario_report.json")
    args = parser.parse_args()

    manifest = yaml.safe_load(Path(args.manifest).read_text()) or {}
    expected = manifest.get("expected", {})
    day = datetime.strptime(args.date, "%Y-%m-%d").date()
    digest = DailyDigestGenerator(EventStore(args.db)).generate(day)

    min_items = int(expected.get("min_digest_items", 1))
    min_evidence = int(expected.get("min_evidence_items", 0))
    required_categories = set(expected.get("required_categories", []))
    categories = {item.category for item in digest.items}
    evidence_items = sum(1 for item in digest.items if _evidence_exists(item.evidence_paths))

    metrics = {
        "digest_items": digest.item_count,
        "expected_min_items": min_items,
        "expected_item_recall": min(1.0, digest.item_count / max(min_items, 1)),
        "under_clustering_count": max(0, min_items - digest.item_count),
        "over_clustering_count": max(0, digest.item_count - len(manifest.get("clips", []))),
        "categories": sorted(categories),
        "required_categories_present": sorted(required_categories & categories),
        "missing_required_categories": sorted(required_categories - categories),
        "evidence_items": evidence_items,
        "expected_min_evidence_items": min_evidence,
        "runtime_per_clip_sec": _runtime_by_clip(args.report),
    }

    passed = (
        digest.item_count >= min_items
        and evidence_items >= min_evidence
        and not metrics["missing_required_categories"]
    )

    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def _evidence_exists(paths: dict[str, str]) -> bool:
    return bool(paths) and all(Path(path).exists() for path in paths.values())


def _runtime_by_clip(report_path: str) -> dict[str, float]:
    path = Path(report_path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {clip["label"]: clip["runtime_sec"] for clip in data.get("clips", [])}


if __name__ == "__main__":
    raise SystemExit(main())
