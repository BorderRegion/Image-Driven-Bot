#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig


LIVE_CONFIRM_FLAG = "--i-understand-this-can-move-robot"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--live", action="store_true", help="Open serial and send commands")
    parser.add_argument(
        LIVE_CONFIRM_FLAG,
        dest="confirmed",
        action="store_true",
        help="Required with --live because this can move the robot",
    )
    parser.add_argument(
        "--sequence",
        choices=("stop", "tiny-forward", "tiny-turn-left"),
        default="stop",
        help="Safety-limited command sequence",
    )
    args = parser.parse_args()

    if args.live and not args.confirmed:
        parser.error(f"{LIVE_CONFIRM_FLAG} is required with --live")

    robot = SerialComm(SerialConfig(port=args.port, baud=args.baud, dry_run=not args.live))
    print("mode:", "LIVE" if args.live else "DRY_RUN")
    print("port:", args.port, "baud:", args.baud, "sequence:", args.sequence)

    with robot:
        if args.sequence == "stop":
            robot.stop()
        elif args.sequence == "tiny-forward":
            robot.move_forward(100)
            time.sleep(0.15 if args.live else 0)
            robot.stop()
        elif args.sequence == "tiny-turn-left":
            robot.turn_left(100)
            time.sleep(0.15 if args.live else 0)
            robot.stop()

    print("commands:", ", ".join(record.command for record in robot.history))
    if args.live:
        print("live serial smoke completed")
    else:
        print("dry-run only; no serial port opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
