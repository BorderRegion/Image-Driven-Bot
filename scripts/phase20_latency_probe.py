#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig


LIVE_CONFIRM_FLAG = "--i-understand-this-can-move-robot"


def source_value(raw: str):
    return int(raw) if raw.isdigit() else raw


def decode_fourcc(value: int) -> str:
    chars = [chr((int(value) >> 8 * idx) & 0xFF) for idx in range(4)]
    text = "".join(ch for ch in chars if ch and ch.isprintable())
    return text or str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe camera visual latency after a short robot motion command.")
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--serial-port", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--command", default="cw220")
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--probe-frames", type=int, default=120)
    parser.add_argument("--threshold", type=float, default=8.0, help="Mean absolute frame-diff threshold.")
    parser.add_argument("--no-wait-ok", action="store_true", help="Do not wait for lower-controller OK before reading frames.")
    parser.add_argument("--stop-after", action="store_true", help="Send st after probing as an extra bounded stop.")
    parser.add_argument("--live", action="store_true", help="Actually send the motion command.")
    parser.add_argument(LIVE_CONFIRM_FLAG, dest="danger_confirmed", action="store_true")
    args = parser.parse_args()

    if args.live and not args.danger_confirmed:
        parser.error(f"{LIVE_CONFIRM_FLAG} is required with --live")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required") from exc

    cap = cv2.VideoCapture(source_value(args.source), cv2.CAP_V4L2)
    fourcc = str(args.fourcc).upper()[:4]
    if len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {args.source}")

    for _ in range(max(0, args.warmup_frames)):
        cap.read()

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("failed to read baseline frame")
    previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    command_sent_monotonic = None
    command_returned_monotonic = None
    command_record = None
    if args.live:
        serial_config = SerialConfig(
            port=args.serial_port,
            baud=args.baud,
            dry_run=False,
            wait_for_ok=not args.no_wait_ok,
        )
        with SerialComm(serial_config) as robot:
            command_sent_monotonic = time.monotonic()
            command_record = robot.send_text(args.command)
            command_returned_monotonic = time.monotonic()
    else:
        command_sent_monotonic = time.monotonic()
        command_returned_monotonic = command_sent_monotonic

    first_change = None
    samples: list[dict[str, float]] = []
    for idx in range(max(1, args.probe_frames)):
        ok, frame = cap.read()
        now = time.monotonic()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, previous_gray)
        mean_diff = float(diff.mean())
        elapsed_ms = (now - command_sent_monotonic) * 1000.0
        samples.append({"frame": idx, "elapsed_ms": round(elapsed_ms, 2), "mean_diff": round(mean_diff, 3)})
        if first_change is None and mean_diff >= args.threshold:
            first_change = samples[-1]
        previous_gray = gray
        if first_change is not None and idx > first_change["frame"] + 8:
            break

    actual_fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))
    cap.release()
    stop_record = None
    if args.live and args.stop_after:
        with SerialComm(SerialConfig(port=args.serial_port, baud=args.baud, dry_run=False)) as robot:
            stop_record = robot.stop()
    payload = {
        "live": args.live,
        "command": args.command,
        "command_ack": None if command_record is None else command_record.response,
        "command_send_return_ms": round((command_returned_monotonic - command_sent_monotonic) * 1000.0, 2)
        if command_returned_monotonic is not None
        else None,
        "wait_for_ok": not args.no_wait_ok,
        "stop_after_ack": None if stop_record is None else stop_record.response,
        "threshold": args.threshold,
        "first_change": first_change,
        "camera": {
            "requested_fourcc": fourcc,
            "actual_fourcc": actual_fourcc,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
        },
        "samples": samples[:20],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if first_change is not None else 3


if __name__ == "__main__":
    raise SystemExit(main())
