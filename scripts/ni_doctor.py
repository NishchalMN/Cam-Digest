#!/usr/bin/env python
"""Print hardware capability and recommended runtime mode."""

from __future__ import annotations

import argparse

from ni.hardware.profiler import explain_profile, profile_hardware


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect hardware support for local CCTV AI")
    parser.add_argument("--model", default="models/export/yolov8n.onnx")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--explain", action="store_true", help="Print human-readable report")
    args = parser.parse_args()

    profile = profile_hardware(model_path=args.model)
    if args.json and not args.explain:
        print(profile.to_json())
    else:
        print(explain_profile(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
