#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.label_ocr import parse_label_text
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


def main() -> int:
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000, gong_stop_area=18000))
    machine = CombatStateMachine(robot, motion)

    script = [
        StateStepInput(),
        StateStepInput(detections=[det("pillar", (280, 120, 360, 350))]),
        StateStepInput(detections=[det("pillar", (230, 80, 410, 360))]),
        StateStepInput(detections=[det("pillar", (260, 80, 380, 360)), det("label", (280, 150, 360, 230))]),
        StateStepInput(detections=[det("label", (280, 150, 360, 230))]),
        StateStepInput(ocr_task=parse_label_text("位置1\n劈砍")),
        StateStepInput(),
        StateStepInput(detections=[det("gong", (280, 140, 360, 300))]),
        StateStepInput(detections=[det("gong", (220, 100, 420, 340))]),
        StateStepInput(qr_result=QRResult("GONG1", 1, True)),
        StateStepInput(detections=[det("gong", (220, 100, 420, 340))]),
        StateStepInput(),
        StateStepInput(hit=True),
    ]

    results = []
    for item in script:
        result = machine.step(item)
        row = {
            "previous": result.previous_state.value,
            "state": result.state.value,
            "reason": result.reason,
            "command": result.command,
            "context": result.context_snapshot,
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    assert machine.state == TaskState.SUCCESS, machine.state
    assert "pk" in [record.command for record in robot.history], [record.command for record in robot.history]
    print("commands:", ", ".join(record.command for record in robot.history))
    print("state machine dry-run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
