#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


def load_phase15_module():
    spec = importlib.util.spec_from_file_location(
        "phase15_combat_live_mission", ROOT / "scripts" / "phase15_combat_live_mission.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RobustControlFixTests(unittest.TestCase):
    def make_machine(self, **context_kwargs) -> tuple[SerialComm, CombatStateMachine]:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000, gong_stop_area=18000),
        )
        context = TaskContext(**context_kwargs) if context_kwargs else None
        return robot, CombatStateMachine(robot, motion, context=context)

    def test_qr_mismatch_suppresses_gong_candidates_for_bounded_steps(self) -> None:
        robot, machine = self.make_machine(qr_mismatch_search_steps=2)
        machine.context.set_task(1, "chop", "pk")
        machine.context.qr_mismatch_search_steps = 2
        machine.state = TaskState.SCAN_QR
        result = machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertEqual(machine.context.qr_mismatch_suppress_steps, 2)
        self.assertEqual(result.command, "bw550")
        self.assertEqual(machine.context.pending_qr_reject_turn_command, "s90")

        gong_frame = StateStepInput(detections=[det("gong", (280, 140, 360, 300))])
        result = machine.step(gong_frame)
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertIn("turn away after backoff", result.reason)
        self.assertEqual(result.command, "s90")
        self.assertEqual(machine.context.qr_mismatch_suppress_steps, 2)

        for expected_remaining in (1, 0):
            result = machine.step(gong_frame)
            self.assertEqual(result.state, TaskState.SEARCH_GONG)
            self.assertIn("cooldown", result.reason)
            self.assertTrue(result.command.startswith("cw"))
            self.assertEqual(machine.context.qr_mismatch_suppress_steps, expected_remaining)

        # Cooldown over: candidate is considered again (confirmation starts).
        result = machine.step(gong_frame)
        self.assertNotIn("cooldown", result.reason)
        self.assertEqual(machine.context.gong_seen_frames, 1)

    def test_attack_gate_requires_consecutive_stable_frames(self) -> None:
        robot, machine = self.make_machine(attack_stable_frames_required=2)
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1)
        machine.state = TaskState.FINE_ALIGN
        close_gong = StateStepInput(detections=[det("gong", (220, 100, 420, 340))])

        first = machine.step(close_gong)
        self.assertEqual(first.state, TaskState.FINE_ALIGN)
        self.assertIn("attack gate", first.reason)
        self.assertEqual(first.command, "st")
        self.assertNotIn("pk", [record.command for record in robot.history])

        second = machine.step(close_gong)
        self.assertEqual(second.state, TaskState.EXECUTE_ATTACK)

        third = machine.step(StateStepInput())
        self.assertEqual(third.state, TaskState.HIT_JUDGE)
        self.assertEqual(third.command, "pk")

    def test_attack_gate_resets_when_target_drops_out(self) -> None:
        robot, machine = self.make_machine(attack_stable_frames_required=2)
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1)
        machine.state = TaskState.FINE_ALIGN
        close_gong = StateStepInput(detections=[det("gong", (220, 100, 420, 340))])

        machine.step(close_gong)
        self.assertEqual(machine.context.attack_stable_frames, 1)
        machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.context.attack_stable_frames, 0)
        self.assertEqual(machine.state, TaskState.FINE_ALIGN)

    def test_run_identity_reports_boot_and_process_fields(self) -> None:
        phase15 = load_phase15_module()
        identity = phase15.run_identity(serial_port="/dev/ttyAMA0")
        self.assertEqual(identity["pid"], os.getpid())
        self.assertEqual(identity["serial_port"], "/dev/ttyAMA0")
        for key in ("ppid", "boot_id", "monotonic_s", "wall_time"):
            self.assertIn(key, identity)
        self.assertIsInstance(identity["monotonic_s"], float)

    def test_mission_lock_env_marker_short_circuits(self) -> None:
        phase15 = load_phase15_module()
        os.environ["COMBAT_ROBOT_MISSION_LOCK_HELD"] = "1"
        try:
            acquired, handle, detail = phase15.acquire_mission_lock(Path("/tmp/does_not_matter.lock"))
        finally:
            os.environ.pop("COMBAT_ROBOT_MISSION_LOCK_HELD", None)
        self.assertTrue(acquired)
        self.assertIsNone(handle)
        self.assertEqual(detail, "held_by_launcher")

    def test_mission_lock_rejects_second_holder(self) -> None:
        try:
            import fcntl  # noqa: F401
        except ImportError:
            self.skipTest("fcntl is only available on Unix-like systems")

        phase15 = load_phase15_module()
        os.environ.pop("COMBAT_ROBOT_MISSION_LOCK_HELD", None)
        lock_path = Path("/tmp/test_combat_robot_mission.lock")
        acquired, handle, detail = phase15.acquire_mission_lock(lock_path)
        self.assertTrue(acquired)
        self.assertEqual(detail, "acquired")
        try:
            import subprocess

            probe = subprocess.run(
                [sys.executable, "-c",
                 "import fcntl,sys;h=open(sys.argv[1],'w')\n"
                 "try: fcntl.flock(h.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB); print('free')\n"
                 "except OSError: print('busy')",
                 str(lock_path)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(probe.stdout.strip(), "busy")
        finally:
            if handle is not None:
                handle.close()


if __name__ == "__main__":
    unittest.main()
