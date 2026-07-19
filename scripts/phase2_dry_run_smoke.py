#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.types import Detection


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


def main() -> int:
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000))

    cases = [
        ("pillar_left", motion.approach_until_area(det("pillar", (80, 120, 180, 360)))),
        ("pillar_right", motion.approach_until_area(det("pillar", (460, 120, 560, 360)))),
        ("pillar_far_center", motion.approach_until_area(det("pillar", (280, 150, 360, 320)))),
        ("pillar_close_center", motion.approach_until_area(det("pillar", (230, 80, 410, 360)))),
        ("label_found", motion.circle_search_label(det("pillar", (260, 80, 380, 360)), det("label", (280, 150, 360, 230)))),
        ("circle_step", motion.circle_search_label(det("pillar", (260, 80, 380, 360)), None)),
    ]

    for name, decision in cases:
        print(
            name,
            decision.action.value,
            decision.command,
            decision.reason,
            f"offset={decision.offset_px:.1f}" if decision.offset_px is not None else "",
            f"area={decision.area:.0f}" if decision.area is not None else "",
        )

    commands = [record.command for record in robot.history]
    expected = ["cc300", "cw300", "fw400", "st", "st", "cw300"]
    assert commands == expected, commands
    print("commands:", ", ".join(commands))
    print("[phase2] dry-run smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
