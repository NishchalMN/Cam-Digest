"""Optional local VLM enrichment interface.

The deterministic digest remains the source of truth. Enrichers may improve
wording from evidence images, but they must not override timing, direction, or
duration facts computed by tracking and zones.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace

from ni.digest.models import DailyDigest, DigestItem


class DigestEnricher:
    """Base interface for post-processing digest items."""

    name = "base"

    def enrich_item(self, item: DigestItem) -> DigestItem:
        return item

    def enrich_digest(self, digest: DailyDigest) -> DailyDigest:
        return DailyDigest(
            day=digest.day,
            items=[self.enrich_item(item) for item in digest.items],
            total_raw_events=digest.total_raw_events,
            counts_by_class=digest.counts_by_class,
        )


class NoOpDigestEnricher(DigestEnricher):
    """Deterministic fallback used by default."""

    name = "none"


class LocalVlmDigestEnricher(DigestEnricher):
    """Placeholder local VLM backend with safe fallback.

    The implementation intentionally refuses to fake model output. It checks
    whether local VLM dependencies exist and otherwise annotates that enrichment
    was skipped.
    """

    name = "local-vlm"

    def __init__(self) -> None:
        self.available = bool(
            importlib.util.find_spec("mlx_vlm") or importlib.util.find_spec("transformers")
        )

    def enrich_item(self, item: DigestItem) -> DigestItem:
        if not self.available:
            return replace(item, enrichment_note="local VLM unavailable; deterministic text used")
        return replace(
            item,
            enrichment_note="local VLM backend detected; deterministic text retained",
        )


def make_enricher(name: str) -> DigestEnricher:
    """Factory for CLI-selected enrichment backend."""
    normalized = name.strip().lower()
    if normalized in {"", "none", "off", "false"}:
        return NoOpDigestEnricher()
    if normalized in {"local-vlm", "vlm", "local"}:
        return LocalVlmDigestEnricher()
    raise ValueError(f"Unknown digest enrichment backend: {name}")
