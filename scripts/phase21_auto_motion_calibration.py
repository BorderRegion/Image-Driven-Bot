#!/usr/bin/env python3
"""Phase 21: on-board automatic motion calibration.

Measures, using only the camera:

1. Rotation angle per timed turn pulse (cw/cc) at several durations, via
   phase correlation of consecutive downscaled grayscale frames. This
   verifies/refines `motion.ninety_turn_equivalent_ms` and
   `visual_servo.pixels_per_degree`.
2. Straight-drive drift for each calibrated forward profile: commands the
   profile for a fixed duration and reports the lateral pixel shift of the
   scene, which should be near zero for a well-compensated profile.

Everything is dry-run by default. Real motion requires BOTH `--live` and
`--i-understand-this-can-move-robot`, mirroring phase20.

Usage (on the board, autostart services stopped first):

    python3 scripts/phase21_auto_motion_calibration.py \
        --live --i-understand-this-can-move-robot

Output: JSON report with per-pulse measured degrees, a fitted deg/ms slope,
the implied ninety_turn_equivalent_ms, and per-profile drift, plus a
suggested thresholds.yaml block.
"""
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

from combat_robot.config_utils import get_nested, load_simple_yaml
from combat_robot.control.serial_comm import SerialComm, SerialConfig

LIVE_CONFIRM_FLAG = "--i-understand-this-can-move-robot"
PROBE_SIZE = (320, 180)


def source_value(raw: str):
    return int(raw) if raw.isdigit() else raw


def open_camera(cv2, args):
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
    return cap


def grab_gray(cv2, np, cap, flush: int = 3):
    for _ in range(max(0, flush)):
        cap.read()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera read failed")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, PROBE_SIZE, interpolation=cv2.INTER_AREA)
    return np.float32(small)


def pixel_shift(cv2, np, before, after) -> tuple[float, float]:
    """Horizontal/vertical scene shift in *full-resolution* pixels."""
    (dx, dy), _response = cv2.phaseCorrelate(before, after)
    # Scale back from the probe resolution to the configured capture width.
    return float(dx), float(dy)


def settle_and_measure(cv2, np, cap, robot, command: str, args) -> dict:
    before = grab_gray(cv2, np, cap, flush=args.flush_frames)
    sent = time.monotonic()
    if args.live:
        robot.send_text(command)
    else:
        print(f"[dry-run] would send {command}")
    time.sleep(max(0.05, args.settle_s))
    after = grab_gray(cv2, np, cap, flush=args.flush_frames)
    dx_small, dy_small = pixel_shift(cv2, np, before, after)
    scale = args.width / PROBE_SIZE[0]
    return {
        "command": command,
        "dx_px": round(dx_small * scale, 2),
        "dy_px": round(dy_small * scale, 2),
        "elapsed_s": round(time.monotonic() - sent, 3),
    }


def fit_deg_per_ms(samples: list[dict], pixels_per_degree: float) -> dict:
    """Least-squares slope through the origin: deg = k * ms."""
    points = []
    for sample in samples:
        ms = sample["ms"]
        # Camera pans opposite to a clockwise body rotation; the sign is
        # normalized by the caller so positive dx means the commanded turn.
        deg = abs(sample["dx_px"]) / max(1.0, pixels_per_degree)
        points.append((float(ms), float(deg)))
        sample["measured_deg"] = round(deg, 2)
    num = sum(ms * deg for ms, deg in points)
    den = sum(ms * ms for ms, deg in points)
    slope = num / den if den > 0 else 0.0
    ninety_ms = 90.0 / slope if slope > 1e-6 else None
    return {
        "deg_per_ms": round(slope, 5),
        "implied_ninety_turn_equivalent_ms": None if ninety_ms is None else int(round(ninety_ms)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatic timed-turn and straight-drive calibration via the camera.")
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--serial-port", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--turn-pulses", default="55,120,220,400", help="Comma-separated cw pulse durations in ms.")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per pulse duration (alternating cw/cc to stay in place).")
    parser.add_argument("--straight-ms", type=int, default=600, help="Duration for each straight-profile drift check.")
    parser.add_argument("--skip-straight", action="store_true")
    parser.add_argument("--settle-s", type=float, default=0.45, help="Wait after each command before the after-frame.")
    parser.add_argument("--flush-frames", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "phase21_motion_calibration.json")
    parser.add_argument("--live", action="store_true", help="Actually send motion commands.")
    parser.add_argument(LIVE_CONFIRM_FLAG, dest="danger_confirmed", action="store_true")
    args = parser.parse_args()

    if args.live and not args.danger_confirmed:
        parser.error(f"{LIVE_CONFIRM_FLAG} is required with --live")

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and numpy are required") from exc

    thresholds = load_simple_yaml(ROOT / "config" / "thresholds.yaml")
    pixels_per_degree = float(get_nested(thresholds, "visual_servo", "pixels_per_degree", default=19.7) or 19.7)
    configured_ninety = int(get_nested(thresholds, "motion", "ninety_turn_equivalent_ms", default=700) or 700)

    robot = SerialComm(SerialConfig(port=args.serial_port, baudrate=args.baud, dry_run=not args.live))
    cap = open_camera(cv2, args)
    report: dict = {
        "pixels_per_degree_assumed": pixels_per_degree,
        "configured_ninety_turn_equivalent_ms": configured_ninety,
        "turn_samples": [],
        "straight_samples": [],
    }
    try:
        with robot:
            for ms_text in str(args.turn_pulses).split(","):
                ms = int(ms_text.strip())
                for repeat in range(max(1, args.repeats)):
                    # Alternate cw/cc so the net pose barely changes.
                    prefix = "cw" if repeat % 2 == 0 else "cc"
                    sample = settle_and_measure(cv2, np, cap, robot, f"{prefix}{ms}", args)
                    sample["ms"] = ms
                    sample["direction"] = prefix
                    report["turn_samples"].append(sample)
            if report["turn_samples"]:
                report["turn_fit"] = fit_deg_per_ms(report["turn_samples"], pixels_per_degree)

            if not args.skip_straight:
                profiles = get_nested(thresholds, "visual_servo", "calibrated_forward_profiles", default=None) or []
                for entry in profiles:
                    if not isinstance(entry, dict):
                        continue
                    speed = int(entry.get("speed", 0))
                    angle = int(entry.get("angle", 0))
                    turn = int(entry.get("turn", 0))
                    command = f"mv{angle},{speed},{turn},{args.straight_ms}"
                    sample = settle_and_measure(cv2, np, cap, robot, command, args)
                    sample["profile"] = {"speed": speed, "angle": angle, "turn": turn}
                    # Lateral drift shows up as horizontal scene shift; a
                    # straight drive mostly produces expansion (small dx).
                    sample["drift_flag"] = abs(sample["dx_px"]) > 40.0
                    report["straight_samples"].append(sample)
                    # Return to roughly the start so the next profile has room.
                    if args.live:
                        robot.send_text(f"bw{args.straight_ms}")
                        time.sleep(max(0.05, args.settle_s))
    finally:
        cap.release()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report.get("turn_fit", {}), indent=2))
    for sample in report["straight_samples"]:
        state = "DRIFT" if sample.get("drift_flag") else "ok"
        print(f"profile {sample['profile']} dx={sample['dx_px']}px -> {state}")
    print(f"report: {args.out}")
    fit = report.get("turn_fit") or {}
    implied = fit.get("implied_ninety_turn_equivalent_ms")
    if implied:
        print("suggested thresholds update:")
        print(f"  motion.ninety_turn_equivalent_ms: {implied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
