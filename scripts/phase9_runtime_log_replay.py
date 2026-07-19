#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.task.runtime_log import render_runtime_summary, summarize_runtime_log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=ROOT / "logs" / "phase4_integrated_camera" / "runtime.jsonl")
    parser.add_argument("--json", action="store_true", help="print machine-readable summary")
    args = parser.parse_args()

    if not args.log.exists():
        parser.error(f"runtime log not found: {args.log}")

    summary = summarize_runtime_log(args.log)
    if args.json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_runtime_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
