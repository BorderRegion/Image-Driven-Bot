#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.types import Detection
from combat_robot.perception.yolo_detector import YoloScriptDetector, detections_from_json, filter_detections


def pick_largest(detections: list[Detection], cls: str) -> Detection | None:
    candidates = filter_detections(detections, cls)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.area)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-json", type=Path, help="Existing YOLO result JSON")
    parser.add_argument("--image", type=Path, help="Image to run through Atlas YOLO script")
    parser.add_argument("--clockwise", action="store_true", default=True)
    args = parser.parse_args()

    if not args.yolo_json and not args.image:
        parser.error("provide --yolo-json or --image")

    if args.yolo_json:
        detections = detections_from_json(args.yolo_json)
    else:
        detections = YoloScriptDetector().detect_image(args.image, output_dir=ROOT / "logs" / "phase2_yolo_motion")

    for det in detections:
        cx, cy = det.center
        print(f"det {det.cls} conf={det.conf:.3f} center=({cx:.1f},{cy:.1f}) area={det.area:.0f}")

    pillar = pick_largest(detections, "pillar")
    label = pick_largest(detections, "label")
    gong = pick_largest(detections, "gong")

    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot)

    if label or pillar:
        decision = motion.circle_search_label(pillar, label, clockwise=args.clockwise)
    elif gong:
        decision = motion.fine_align_for_attack(gong)
    else:
        decision = motion.search_step("right" if args.clockwise else "left")

    print(
        "decision",
        decision.action.value,
        decision.command,
        decision.reason,
        f"target={decision.target_cls}",
        f"offset={decision.offset_px:.1f}" if decision.offset_px is not None else "",
        f"area={decision.area:.0f}" if decision.area is not None else "",
    )
    print("commands:", ", ".join(record.command for record in robot.history))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
