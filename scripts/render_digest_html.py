#!/usr/bin/env python
"""Render a static evidence-backed daily digest HTML file."""

from __future__ import annotations

import argparse
from datetime import datetime

from ni.digest import DailyDigestGenerator, write_html_digest
from ni.digest.enrichment import make_enricher
from ni.events.store import EventStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Render daily digest HTML")
    parser.add_argument("--db", default="data/scenario_events.db")
    parser.add_argument("--out", default="data/digests/demo.html")
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument("--enrich", default="none", choices=["none", "local-vlm"])
    args = parser.parse_args()

    day = datetime.strptime(args.date, "%Y-%m-%d").date()
    store = EventStore(args.db)
    digest = DailyDigestGenerator(store).generate(day)
    digest = make_enricher(args.enrich).enrich_digest(digest)
    output_path = write_html_digest(digest, args.out)

    print(f"HTML digest: {output_path}")
    print(f"Digest items: {digest.item_count}")
    print(f"Raw events: {digest.total_raw_events}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
