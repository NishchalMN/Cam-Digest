"""Tests for optional digest enrichment fallback."""

from datetime import date, datetime

from ni.digest.enrichment import LocalVlmDigestEnricher, make_enricher
from ni.digest.models import DailyDigest, DigestItem


def _digest():
    return DailyDigest(
        day=date(2026, 5, 17),
        items=[
            DigestItem(
                title="Person activity at front door around 8:00 AM",
                summary="One person event around 8:00 AM, lasting about 5s.",
                category="person_activity",
                camera_id="front_door",
                class_name="person",
                started_at=datetime(2026, 5, 17, 8, 0, 0),
                ended_at=datetime(2026, 5, 17, 8, 0, 5),
                event_count=1,
            )
        ],
        total_raw_events=1,
        counts_by_class={"person": 1},
    )


def test_noop_enricher_keeps_digest_unchanged():
    digest = _digest()

    enriched = make_enricher("none").enrich_digest(digest)

    assert enriched.items[0] == digest.items[0]


def test_local_vlm_fallback_does_not_change_core_digest(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    digest = _digest()

    enriched = LocalVlmDigestEnricher().enrich_digest(digest)

    assert enriched.items[0].title == digest.items[0].title
    assert "unavailable" in enriched.items[0].enrichment_note
