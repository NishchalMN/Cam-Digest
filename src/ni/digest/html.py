"""Static HTML rendering for evidence-backed daily digests."""

from __future__ import annotations

import html
import os
from pathlib import Path

from ni.digest.models import DailyDigest, DigestItem


def render_html_digest(digest: DailyDigest, output_path: str | Path | None = None) -> str:
    """Render a standalone static HTML digest."""
    out_dir = Path(output_path).parent if output_path else Path(".")
    items = "\n".join(_render_item(item, out_dir) for item in digest.items)
    counts_text = html.escape(str(digest.counts_by_class))
    if not items:
        items = "<p class='empty'>No events found for this day.</p>"

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Neighborhood Intelligence Digest {digest.day.isoformat()}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f8fa;
      --panel: #ffffff;
      --ink: #16202a;
      --muted: #667085;
      --line: #d8dee8;
      --accent: #166b5b;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{
      max-width: 1100px;
      margin: 0 auto;
      padding: 28px 18px 48px;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      margin-bottom: 20px;
      padding-bottom: 16px;
    }}
    h1 {{
      font-size: 28px;
      margin: 0 0 8px;
      letter-spacing: 0;
    }}
    .meta, .item-meta, .why {{
      color: var(--muted);
      font-size: 14px;
    }}
    article {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      margin: 14px 0;
      padding: 18px;
    }}
    h2 {{
      font-size: 19px;
      margin: 0 0 8px;
      letter-spacing: 0;
    }}
    .summary {{
      margin: 0 0 12px;
      line-height: 1.45;
    }}
    .evidence {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }}
    figure {{
      margin: 0;
      border: 1px solid var(--line);
      border-radius: 6px;
      overflow: hidden;
      background: #eef1f5;
    }}
    img {{
      display: block;
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: cover;
    }}
    figcaption {{
      padding: 7px 9px;
      color: var(--muted);
      font-size: 13px;
      text-transform: capitalize;
    }}
    .tag {{
      display: inline-block;
      border: 1px solid #b7d8d1;
      color: var(--accent);
      border-radius: 999px;
      padding: 2px 8px;
      font-size: 12px;
      margin-left: 6px;
    }}
    .warning {{
      border-color: #e2c16b;
      color: #8a5d00;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Daily Digest: {html.escape(digest.day.isoformat())}</h1>
      <div class="meta">
        Raw events: {digest.total_raw_events} · Digest items: {digest.item_count} ·
        Counts: {counts_text}
      </div>
    </header>
    {items}
  </main>
</body>
</html>
"""
    return html_text


def write_html_digest(digest: DailyDigest, output_path: str | Path) -> Path:
    """Write a digest HTML file and return its path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html_digest(digest, path), encoding="utf-8")
    return path


def _render_item(item: DigestItem, out_dir: Path) -> str:
    evidence = "\n".join(
        _render_evidence(label, path, out_dir) for label, path in item.evidence_paths.items()
    )
    facts = " ".join(f"<span class='tag'>{html.escape(f)}</span>" for f in item.behavior_facts)
    warnings = " ".join(f"<span class='tag warning'>{html.escape(w)}</span>" for w in item.warnings)
    enrichment = (
        f"<p class='why'>{html.escape(item.enrichment_note)}</p>" if item.enrichment_note else ""
    )
    return f"""<article>
  <h2>{html.escape(item.title)} {facts} {warnings}</h2>
  <p class="summary">{html.escape(item.summary)}</p>
  <div class="item-meta">
    {html.escape(item.started_at.strftime("%I:%M %p").lstrip("0"))} -
    {html.escape(item.ended_at.strftime("%I:%M %p").lstrip("0"))} ·
    camera={html.escape(item.camera_id)} · category={html.escape(item.category)} ·
    raw_events={item.event_count} · evidence={html.escape(item.evidence_mode)} ·
    quality={html.escape(item.quality_level)} ({item.quality_score:.2f})
  </div>
  <p class="why">{html.escape(item.why_included)}</p>
  {enrichment}
  <div class="evidence">{evidence}</div>
</article>"""


def _render_evidence(label: str, path: str, out_dir: Path) -> str:
    image = Path(path)
    src = os.path.relpath(image, out_dir) if image.exists() else path
    return f"""<figure>
  <img src="{html.escape(src)}" alt="{html.escape(label)} evidence">
  <figcaption>{html.escape(label)}</figcaption>
</figure>"""
