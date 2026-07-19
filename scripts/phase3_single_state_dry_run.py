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
from combat_robot.perception.yolo_detector import AtlasAclYoloDetector
from combat_robot.task.single_state import SingleState, decide_single_state


def source_value(raw: str):
    if raw.isdigit():
        return int(raw)
    return raw


def detection_to_dict(det: Detection) -> dict[str, Any]:
    cx, cy = det.center
    return {
        "class": det.cls,
        "class_id": det.class_id,
        "confidence": round(det.conf, 4),
        "bbox": [round(v, 2) for v in det.bbox],
        "center": [round(cx, 2), round(cy, 2)],
        "area": round(det.area, 2),
        "frame_w": det.frame_w,
        "frame_h": det.frame_h,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", choices=[item.value for item in SingleState], required=True)
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "phase3_single_state")
    args = parser.parse_args()

    if args.frames <= 0 or args.frames > 200:
        parser.error("--frames must be in 1..200")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for single-state dry-run") from exc

    state = SingleState(args.state)
    out_dir = args.out_dir / state.value
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = out_dir / "decisions.jsonl"
    if decisions_path.exists():
        decisions_path.unlink()

    cap = cv2.VideoCapture(source_value(args.source), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {args.source}")

    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot)
    infer_times: list[float] = []

    try:
        with AtlasAclYoloDetector() as detector:
            for idx in range(args.frames):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"failed to read frame {idx}")

                start = time.perf_counter()
                detections = detector.detect(frame)
                infer_ms = (time.perf_counter() - start) * 1000.0
                infer_times.append(infer_ms)
                state_decision = decide_single_state(state, detections, motion)
                decision = state_decision.motion

                frame_path = None
                if idx % args.save_every == 0 or idx == args.frames - 1:
                    frame_path = out_dir / f"frame_{idx:03d}.jpg"
                    cv2.imwrite(str(frame_path), frame)

                record = {
                    "frame": idx,
                    "source_image": None if frame_path is None else str(frame_path),
                    "infer_ms": round(infer_ms, 2),
                    "detections": [detection_to_dict(det) for det in detections],
                    "state_decision": {
                        "state": state_decision.state.value,
                        "selected_target": state_decision.selected_target,
                        "next_hint": state_decision.next_hint,
                    },
                    "motion": {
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
                    f"state={state.value}",
                    f"infer={infer_ms:.2f}ms",
                    f"detections={det_text}",
                    f"action={decision.action.value}",
                    f"command={decision.command}",
                    f"next={state_decision.next_hint}",
                    decision.reason,
                )
    finally:
        cap.release()

    avg_ms = sum(infer_times) / len(infer_times) if infer_times else 0.0
    print("dry-run commands:", ", ".join(record.command for record in robot.history))
    print(f"avg_infer_ms={avg_ms:.2f}")
    print("log:", decisions_path)
    print("single-state dry-run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
