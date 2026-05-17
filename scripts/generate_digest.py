"""Generate a daily digest from the SQLite event store."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from ni.digest import DailyDigestGenerator, render_text_digest
from ni.events.store import EventStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily digest")
    parser.add_argument("--db", default="data/demo_events.db")
    parser.add_argument("--date", help="YYYY-MM-DD. Defaults to today in UTC.")
    parser.add_argument("--cluster-window-sec", type=float, default=300.0)
    parser.add_argument("--linger-threshold-sec", type=float, default=120.0)
    args = parser.parse_args()

    if not Path(args.db).exists():
        print(f"Database not found: {args.db}")
        print("Run: make pipeline-demo VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4")
        return 1

    day = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else datetime.utcnow().date()

    store = EventStore(args.db)
    generator = DailyDigestGenerator(
        store=store,
        cluster_window_sec=args.cluster_window_sec,
        linger_threshold_sec=args.linger_threshold_sec,
    )
    digest = generator.generate(day)
    print(render_text_digest(digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
