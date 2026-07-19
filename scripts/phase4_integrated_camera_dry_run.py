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
from combat_robot.safety.safety_monitor import SafetyMonitor, SafetyMonitorConfig
from combat_robot.task.perception_bridge import RuntimePerceptionBridge
from combat_robot.task.runtime import step_runtime
from combat_robot.task.state_machine import CombatStateMachine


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
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "phase4_integrated_camera")
    args = parser.parse_args()

    if args.frames <= 0 or args.frames > 200:
        parser.error("--frames must be in 1..200")
    if args.save_every <= 0:
        parser.error("--save-every must be positive")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for integrated dry-run") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "runtime.jsonl"
    if log_path.exists():
        log_path.unlink()

    cap = cv2.VideoCapture(source_value(args.source), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {args.source}")

    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot)
    machine = CombatStateMachine(robot, motion)
    safety = SafetyMonitor(robot, SafetyMonitorConfig(camera_timeout_s=2.0, state_timeout_s=30.0))
    bridge = RuntimePerceptionBridge()
    infer_times: list[float] = []

    try:
        with AtlasAclYoloDetector() as detector:
            for idx in range(args.frames):
                ok, frame = cap.read()
                now = time.monotonic()
                if not ok:
                    safety_event = safety.check(now)
                    print("camera_read_failed", safety_event.safe, safety_event.reason, safety_event.command)
                    if not safety_event.safe:
                        break
                    raise RuntimeError(f"failed to read frame {idx}")

                start = time.perf_counter()
                detections = detector.detect(frame)
                infer_ms = (time.perf_counter() - start) * 1000.0
                infer_times.append(infer_ms)
                bridge_output = bridge.build_input(machine.state, frame, detections)
                runtime = step_runtime(
                    machine,
                    safety,
                    detections=bridge_output.step_input.detections,
                    ocr_task=bridge_output.step_input.ocr_task,
                    qr_result=bridge_output.step_input.qr_result,
                    hit=bridge_output.step_input.hit,
                    now=now,
                )

                frame_path = None
                if idx % args.save_every == 0 or idx == args.frames - 1:
                    frame_path = args.out_dir / f"frame_{idx:03d}.jpg"
                    cv2.imwrite(str(frame_path), frame)

                state = runtime.state_result
                record = {
                    "frame": idx,
                    "source_image": None if frame_path is None else str(frame_path),
                    "infer_ms": round(infer_ms, 2),
                    "detections": [detection_to_dict(det) for det in detections],
                    "safety": {
                        "safe": runtime.safety.safe,
                        "reason": runtime.safety.reason,
                        "command": runtime.safety.command,
                    },
                    "bridge": {
                        "ocr_attempted": bridge_output.details.ocr_attempted,
                        "qr_attempted": bridge_output.details.qr_attempted,
                        "hit_attempted": bridge_output.details.hit_attempted,
                        "ocr_error": bridge_output.details.ocr_error,
                        "qr_error": bridge_output.details.qr_error,
                        "hit_error": bridge_output.details.hit_error,
                    },
                    "state": None
                    if state is None
                    else {
                        "previous": state.previous_state.value,
                        "current": state.state.value,
                        "reason": state.reason,
                        "command": state.command,
                        "context": state.context_snapshot,
                    },
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

                det_text = ", ".join(f"{det.cls}:{det.conf:.2f}" for det in detections) or "none"
                state_text = "none" if state is None else f"{state.previous_state.value}->{state.state.value}"
                command = runtime.safety.command if runtime.safety.command else None if state is None else state.command
                print(
                    f"frame={idx}",
                    f"infer={infer_ms:.2f}ms",
                    f"detections={det_text}",
                    f"safety={runtime.safety.safe}:{runtime.safety.reason}",
                    f"state={state_text}",
                    f"command={command}",
                )
    finally:
        cap.release()

    avg_ms = sum(infer_times) / len(infer_times) if infer_times else 0.0
    print("dry-run commands:", ", ".join(record.command for record in robot.history))
    print(f"avg_infer_ms={avg_ms:.2f}")
    print("log:", log_path)
    print("integrated camera state-machine dry-run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
