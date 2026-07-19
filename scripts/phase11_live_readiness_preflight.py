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

from combat_robot.safety.preflight import render_preflight_report, run_live_readiness_preflight


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--board", action="store_true", help="check board-only device/model/dependency paths")
    parser.add_argument("--json", action="store_true", help="print machine-readable report")
    parser.add_argument("--strict-exit", action="store_true", help="return non-zero when required checks fail")
    args = parser.parse_args()

    report = run_live_readiness_preflight(args.root, board_checks=args.board)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_preflight_report(report))

    if args.strict_exit and not report.ready:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
