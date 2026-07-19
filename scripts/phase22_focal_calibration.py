#!/usr/bin/env python3
"""Phase 22: camera focal-length calibration from the QR code.

The QR-metric blind commit needs two numbers in thresholds.yaml:

    visual_servo.qr_code_side_mm       (measure the printed QR with a ruler)
    visual_servo.camera_focal_length_px

This script computes the focal length from one or more observations of the
QR code at known distances, using the pinhole model

    f_px = distance_mm * side_px / side_mm

Two input modes:

1. Live camera (default on the board): place the robot so the QR is fully
   visible, measure the true camera-to-QR distance with a tape, then run

       python3 scripts/phase22_focal_calibration.py \
           --qr-side-mm 80 --distance-mm 500

   Repeat at 2-3 distances (e.g. 300 / 500 / 800 mm); the script averages.

2. Image files: --image path.jpg (repeatable, pairs with --distance-mm in
   the same order) for offline calibration from saved photos.

No motion commands are ever sent; this script only reads the camera.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def source_value(raw: str):
    return int(raw) if raw.isdigit() else raw


def qr_side_px(cv2, np, image) -> float | None:
    detector = cv2.QRCodeDetector()
    ok, points = detector.detect(image)
    if not ok or points is None:
        return None
    quad = np.asarray(points).reshape(-1, 2)
    if quad.shape[0] < 4:
        return None
    sides = []
    for index in range(4):
        a = quad[index]
        b = quad[(index + 1) % 4]
        sides.append(float(np.hypot(*(b - a))))
    return sum(sides) / len(sides)


def capture_frames(cv2, args) -> list:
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
    frames = []
    try:
        for _ in range(10):
            cap.read()
        for _ in range(max(1, args.samples)):
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("no frames captured")
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate camera focal length from QR observations at known distances.")
    parser.add_argument("--qr-side-mm", type=float, required=True, help="Physical QR side length in mm (measure with a ruler).")
    parser.add_argument("--distance-mm", type=float, action="append", required=True, help="True camera-to-QR distance in mm. Repeatable.")
    parser.add_argument("--image", type=Path, action="append", default=None, help="Optional image file(s) instead of the live camera; pairs with --distance-mm order.")
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--samples", type=int, default=5, help="Frames to average per live measurement.")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "phase22_focal_calibration.json")
    args = parser.parse_args()

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and numpy are required") from exc

    if args.qr_side_mm <= 0:
        parser.error("--qr-side-mm must be positive")

    measurements: list[dict] = []
    if args.image:
        if len(args.image) != len(args.distance_mm):
            parser.error("--image count must match --distance-mm count")
        for path, distance in zip(args.image, args.distance_mm):
            image = cv2.imread(str(path))
            if image is None:
                print(f"warn: failed to read {path}")
                continue
            side = qr_side_px(cv2, np, image)
            if side is None:
                print(f"warn: QR not detected in {path}")
                continue
            measurements.append({"source": str(path), "distance_mm": distance, "side_px": round(side, 2)})
    else:
        if len(args.distance_mm) != 1:
            parser.error("live mode takes exactly one --distance-mm per run; repeat the run per distance")
        distance = args.distance_mm[0]
        sides = []
        for frame in capture_frames(cv2, args):
            side = qr_side_px(cv2, np, frame)
            if side is not None:
                sides.append(side)
        if not sides:
            raise RuntimeError("QR not detected in any live frame; move closer or improve lighting")
        side = statistics.median(sides)
        measurements.append({"source": "live", "distance_mm": distance, "side_px": round(side, 2), "n_frames": len(sides)})

    if not measurements:
        raise RuntimeError("no usable measurements")

    focals = [m["distance_mm"] * m["side_px"] / args.qr_side_mm for m in measurements]
    focal = statistics.median(focals)
    spread = (max(focals) - min(focals)) / focal * 100.0 if len(focals) > 1 else 0.0

    report = {
        "qr_side_mm": args.qr_side_mm,
        "measurements": measurements,
        "focal_length_px_each": [round(f, 1) for f in focals],
        "focal_length_px": round(focal, 1),
        "spread_percent": round(spread, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Append history instead of overwriting so multi-distance runs accumulate.
    history = []
    if args.out.exists():
        try:
            history = json.loads(args.out.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = [history]
        except json.JSONDecodeError:
            history = []
    history.append(report)
    args.out.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    all_focals = [f for entry in history for f in entry.get("focal_length_px_each", [])]
    combined = statistics.median(all_focals) if all_focals else focal
    print("suggested thresholds update:")
    print(f"  visual_servo.camera_focal_length_px: {round(combined, 1)}")
    print(f"  visual_servo.qr_code_side_mm: {args.qr_side_mm}")
    if len(all_focals) < 3:
        print("note: repeat at 2-3 distances (e.g. 300/500/800 mm) before trusting the value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
