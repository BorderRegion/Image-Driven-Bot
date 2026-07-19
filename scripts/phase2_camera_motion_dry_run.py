#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.types import Detection
from combat_robot.perception.yolo_detector import YoloScriptDetector, filter_detections


def pick_largest(detections: list[Detection], cls: str) -> Detection | None:
    candidates = filter_detections(detections, cls)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.area)


def choose_motion(detections: list[Detection], motion: MotionPrimitives):
    pillar = pick_largest(detections, "pillar")
    label = pick_largest(detections, "label")
    gong = pick_largest(detections, "gong")
    if label or pillar:
        return motion.circle_search_label(pillar, label)
    if gong:
        return motion.fine_align_for_attack(gong)
    return motion.search_step("right")


def detection_to_dict(det: Detection) -> dict[str, Any]:
    cx, cy = det.center
    return {
        "class": det.cls,
        "class_id": det.class_id,
        "confidence": det.conf,
        "bbox": [round(v, 2) for v in det.bbox],
        "center": [round(cx, 2), round(cy, 2)],
        "area": round(det.area, 2),
        "frame_w": det.frame_w,
        "frame_h": det.frame_h,
    }


def source_value(raw: str):
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "phase2_camera_motion")
    args = parser.parse_args()

    if args.frames <= 0 or args.frames > 20:
        parser.error("--frames must be in 1..20")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera dry-run") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = args.out_dir / "decisions.jsonl"
    if decisions_path.exists():
        decisions_path.unlink()

    cap = cv2.VideoCapture(source_value(args.source), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {args.source}")

    detector = YoloScriptDetector()
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot)

    try:
        for idx in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"failed to read frame {idx}")

            frame_path = args.out_dir / f"frame_{idx:03d}.jpg"
            if not cv2.imwrite(str(frame_path), frame):
                raise RuntimeError(f"failed to write {frame_path}")

            yolo_out = args.out_dir / f"yolo_{idx:03d}"
            start = time.perf_counter()
            detections = detector.detect_image(frame_path, output_dir=yolo_out)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            decision = choose_motion(detections, motion)

            record = {
                "frame": idx,
                "source_image": str(frame_path),
                "yolo_output_dir": str(yolo_out),
                "elapsed_ms": round(elapsed_ms, 2),
                "detections": [detection_to_dict(det) for det in detections],
                "decision": {
                    "action": decision.action.value,
                    "reason": decision.reason,
                    "command": decision.command,
                    "target_cls": decision.target_cls,
                    "offset_px": None if decision.offset_px is None else round(decision.offset_px, 2),
                    "area": None if decision.area is None else round(decision.area, 2),
                },
            }
            with decisions_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            det_text = ", ".join(f"{det.cls}:{det.conf:.2f}" for det in detections) or "none"
            print(
                f"frame={idx}",
                f"infer_total={elapsed_ms:.1f}ms",
                f"detections={det_text}",
                f"decision={decision.action.value}",
                f"command={decision.command}",
                decision.reason,
            )
            if idx != args.frames - 1:
                time.sleep(max(0.0, args.interval))
    finally:
        cap.release()

    print("dry-run commands:", ", ".join(record.command for record in robot.history))
    print("log:", decisions_path)
    print("camera motion dry-run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
