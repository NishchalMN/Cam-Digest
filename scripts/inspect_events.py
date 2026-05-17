"""Inspect events stored in SQLite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ni.events.store import EventStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect event database")
    parser.add_argument("--db", default="data/demo_events.db")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    if not Path(args.db).exists():
        print(f"Database not found: {args.db}")
        print("Run: make pipeline-demo VIDEO=data/videos/meva_samples/ex000-abandon-package.mp4")
        return 1

    store = EventStore(args.db)
    events = store.get_recent(limit=args.limit)

    print(f"Database: {args.db}")
    print(f"Total events: {store.count()}")
    print(f"Counts by class: {store.get_event_counts()}")
    print()

    if not events:
        print("No events found.")
        return 0

    print("Recent events:")
    for event in events:
        print(
            f"  #{event.id:<4} {event.entered_at} camera={event.camera_id:<10} "
            f"class={event.class_name:<10} conf={event.confidence:.2f} "
            f"duration={event.duration_sec:.1f}s thumb={event.thumbnail_path or '-'}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
