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

from combat_robot.safety.live_stop_smoke import (
    LIVE_CONFIRM_FLAG,
    OPERATOR_SAFE_FLAG,
    LiveStopSmokeError,
    build_refusal_evidence,
    build_success_evidence,
    render_live_stop_smoke_result,
    run_live_stop_smoke,
    write_live_stop_smoke_evidence,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--port", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--live", action="store_true", help="Open serial and send one stop command")
    parser.add_argument("--board-preflight", action="store_true", help="Run board path/dependency checks in dry-run mode")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "phase12_live_stop_smoke")
    parser.add_argument(LIVE_CONFIRM_FLAG, dest="danger_confirmed", action="store_true")
    parser.add_argument(OPERATOR_SAFE_FLAG, dest="operator_safe_confirmed", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        result = run_live_stop_smoke(
            root=args.root,
            port=args.port,
            baud=args.baud,
            live=args.live,
            danger_confirmed=args.danger_confirmed,
            operator_safe_confirmed=args.operator_safe_confirmed,
            board_preflight=args.board_preflight,
        )
    except LiveStopSmokeError as exc:
        evidence = build_refusal_evidence(
            root=args.root,
            port=args.port,
            baud=args.baud,
            live=args.live,
            board_preflight=args.board_preflight,
            reason=str(exc),
            preflight=exc.preflight,
        )
        evidence_path = write_live_stop_smoke_evidence(evidence, args.out_dir)
        print(f"live stop smoke refused: {exc}", file=sys.stderr)
        print(f"evidence: {evidence_path}", file=sys.stderr)
        return 2

    evidence_path = write_live_stop_smoke_evidence(build_success_evidence(result), args.out_dir)
    if args.json:
        payload = result.to_dict()
        payload["evidence_path"] = str(evidence_path)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_live_stop_smoke_result(result))
        print(f"evidence: {evidence_path}")
        if not args.live:
            print("dry-run only; no serial port opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
