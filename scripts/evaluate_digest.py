#!/usr/bin/env python
"""Evaluate a generated digest against a scenario manifest."""

from __future__ import annotations

import argparse
import json
import re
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
    mixed_triptychs = [item.title for item in digest.items if _has_mixed_triptych(item)]
    unsupported_claims = [
        item.title for item in digest.items if _has_unsupported_temporal_claim(item)
    ]
    multi_track_items = sum(1 for item in digest.items if item.evidence_mode == "multi_track_grid")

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
        "mixed_triptych_count": len(mixed_triptychs),
        "mixed_triptych_items": mixed_triptychs,
        "unsupported_temporal_claim_count": len(unsupported_claims),
        "unsupported_temporal_claim_items": unsupported_claims,
        "multi_track_items": multi_track_items,
        "runtime_per_clip_sec": _runtime_by_clip(args.report),
    }

    passed = (
        digest.item_count >= min_items
        and evidence_items >= min_evidence
        and not metrics["missing_required_categories"]
        and not mixed_triptychs
        and not unsupported_claims
    )

    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def _evidence_exists(paths: dict[str, str]) -> bool:
    return bool(paths) and all(Path(path).exists() for path in paths.values())


def _has_mixed_triptych(item) -> bool:
    if item.evidence_mode != "single_track_triptych":
        return False
    if not {"start", "middle", "end"}.issubset(item.evidence_paths):
        return False
    track_ids = {_track_id_from_path(path) for path in item.evidence_paths.values()}
    track_ids.discard(None)
    return len(track_ids) > 1


def _has_unsupported_temporal_claim(item) -> bool:
    temporal_category = item.category in {"pass_through", "lingering"}
    if not temporal_category:
        return False
    return item.evidence_mode != "single_track_triptych" or item.quality_level == "low"


def _track_id_from_path(path: str) -> int | None:
    match = re.search(r"track_(\d+)_", path)
    return int(match.group(1)) if match else None


def _runtime_by_clip(report_path: str) -> dict[str, float]:
    path = Path(report_path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {clip["label"]: clip["runtime_sec"] for clip in data.get("clips", [])}


if __name__ == "__main__":
    raise SystemExit(main())
