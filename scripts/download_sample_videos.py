"""
Download a small curated set of real surveillance-style clips.

The clips come from MEVA public example videos hosted in the public AWS S3
bucket. They are intentionally small so local development does not require
downloading the full MEVA dataset.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://mevadata-public-01.s3.amazonaws.com/examples/videos"


@dataclass(frozen=True, slots=True)
class SampleVideo:
    filename: str
    label: str
    reason: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.filename}"


SAMPLES = [
    SampleVideo(
        "ex000-abandon-package.mp4",
        "abandon_package",
        "Closest public proxy for package-left-on-porch behavior.",
    ),
    SampleVideo(
        "ex013-enter-vehicle.mp4",
        "enter_vehicle",
        "Driveway-like person/vehicle interaction.",
    ),
    SampleVideo(
        "ex020-exit-vehicle.mp4",
        "exit_vehicle",
        "Tests whether tracking survives vehicle occlusion.",
    ),
    SampleVideo(
        "ex033-load-vehicle.mp4",
        "load_vehicle",
        "Useful later for package/loading action enrichment.",
    ),
    SampleVideo(
        "ex086-unload-vehicle.mp4",
        "unload_vehicle",
        "Tests person/object/vehicle proximity around a car.",
    ),
    SampleVideo(
        "ex093-vehicle-picksup-person.mp4",
        "vehicle_pickup",
        "Tests multiple actors, vehicle motion, and track fragmentation.",
    ),
]


def download(url: str, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        print(f"[skip] {output_path} already exists")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    print(f"           -> {output_path}")
    urllib.request.urlretrieve(url, output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download real sample videos")
    parser.add_argument("--output-dir", default="data/videos/meva_samples")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true", help="List samples without downloading")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    print("MEVA sample videos:")
    for sample in SAMPLES:
        print(f"  - {sample.label:18s} {sample.filename}")
        print(f"    {sample.reason}")

    if args.list:
        return 0

    try:
        for sample in SAMPLES:
            output_path = output_dir / sample.filename
            download(sample.url, output_path, args.overwrite)
    except Exception as exc:
        print(f"[error] download failed: {exc}", file=sys.stderr)
        return 1

    print(f"\nDone. Downloaded samples are in: {output_dir}")
    print(
        "Try: python scripts/smoke_test.py "
        "--video data/videos/meva_samples/ex000-abandon-package.mp4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
