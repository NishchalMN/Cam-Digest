"""Tests for HTML digest rendering."""

from datetime import date, datetime, timedelta

from ni.digest.html import render_html_digest
from ni.digest.models import DailyDigest, DigestItem


def test_html_renderer_includes_evidence_and_why(tmp_path):
    image = tmp_path / "start.jpg"
    image.write_bytes(b"image")
    item = DigestItem(
        title="Vehicle activity in driveway around 10:00 AM",
        summary="One car event around 10:00 AM, lasting about 8s.",
        category="vehicle",
        camera_id="driveway",
        class_name="car",
        started_at=datetime(2026, 5, 17, 10, 0, 0),
        ended_at=datetime(2026, 5, 17, 10, 0, 0) + timedelta(seconds=8),
        event_count=1,
        evidence_paths={"start": str(image)},
        behavior_facts=["vehicle_activity"],
        why_included="Included because a tracked object produced a complete enter/exit event.",
    )
    digest = DailyDigest(
        day=date(2026, 5, 17),
        items=[item],
        total_raw_events=1,
        counts_by_class={"car": 1},
    )

    html = render_html_digest(digest, tmp_path / "digest.html")

    assert "Vehicle activity in driveway" in html
    assert "vehicle_activity" in html
    assert "Included because" in html
    assert "start.jpg" in html
