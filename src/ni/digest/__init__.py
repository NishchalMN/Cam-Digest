"""Daily digest generation from structured events."""

from ni.digest.generator import DailyDigestGenerator, render_text_digest
from ni.digest.html import render_html_digest, write_html_digest
from ni.digest.models import DailyDigest, DigestItem

__all__ = [
    "DailyDigest",
    "DailyDigestGenerator",
    "DigestItem",
    "render_html_digest",
    "render_text_digest",
    "write_html_digest",
]
