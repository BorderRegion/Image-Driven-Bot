#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.types import Detection
from combat_robot.safety.safety_monitor import SafetyMonitor, SafetyMonitorConfig
from combat_robot.task.runtime import step_runtime
from combat_robot.task.state_machine import CombatStateMachine, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


class Phase7RuntimeTests(unittest.TestCase):
    def make_runtime(self):
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000))
        machine = CombatStateMachine(robot, motion)
        safety = SafetyMonitor(robot, SafetyMonitorConfig(camera_timeout_s=1.0, state_timeout_s=5.0), clock=lambda: 100.0)
        return robot, machine, safety

    def test_runtime_init_tick(self) -> None:
        robot, machine, safety = self.make_runtime()
        result = step_runtime(machine, safety, now=100.0)
        self.assertTrue(result.safety.safe)
        self.assertIsNotNone(result.state_result)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(robot.history, [])

    def test_runtime_search_tick_emits_dry_command(self) -> None:
        robot, machine, safety = self.make_runtime()
        step_runtime(machine, safety, now=100.0)
        result = step_runtime(machine, safety, now=100.1)
        self.assertTrue(result.safety.safe)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(robot.history[-1].command, "cw300")

    def test_runtime_moves_to_approach_on_pillar(self) -> None:
        robot, machine, safety = self.make_runtime()
        step_runtime(machine, safety, now=100.0)
        first = step_runtime(machine, safety, detections=[det("pillar", (280, 120, 360, 350))], now=100.1)
        self.assertTrue(first.safety.safe)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        result = step_runtime(machine, safety, detections=[det("pillar", (280, 120, 360, 350))], now=100.2)
        self.assertTrue(result.safety.safe)
        self.assertEqual(machine.state, TaskState.APPROACH_PILLAR)
        self.assertEqual(robot.history[-1].command, "st")

    def test_runtime_serial_error_trips_safe_stop(self) -> None:
        robot, machine, safety = self.make_runtime()
        safety.record_serial_error(100.0)
        result = step_runtime(machine, safety, now=100.0)
        self.assertFalse(result.safety.safe)
        self.assertIsNone(result.state_result)
        self.assertEqual(machine.state, TaskState.SAFE_STOP)
        self.assertEqual(robot.history[-1].command, "st")

    def test_disabled_safety_monitor_does_not_trip_safe_stop(self) -> None:
        robot, machine, safety = self.make_runtime()
        safety.record_serial_error(100.0)
        result = step_runtime(machine, safety, now=100.0, safety_enabled=False)
        self.assertTrue(result.safety.safe)
        self.assertEqual(result.safety.reason, "disabled")
        self.assertIsNotNone(result.state_result)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        self.assertNotIn("st", [record.command for record in robot.history])


if __name__ == "__main__":
    unittest.main()
