#!/usr/bin/env python3
"""Tests for the 2026-07-07 same-wall sibling frontal reposition.

Board symptom: with both gongs on the SAME wall, the sibling switch turned
toward the second gong from QR-scan range (~30-40 cm) and drove almost
parallel to the wall - the chassis clipped the wall and the QR ended at an
incidence angle that in-place rotation could never recover. The switch now
schedules a bounded frontal reposition: back off the gong wall first (unless
the front wall already reads far enough), then strafe wall-facing until the
sibling is roughly centered, then approach straight on.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionAction, MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=1280, frame_h=720)


def wall_obs(cm: float, age: int = 0) -> DistanceObservation:
    return DistanceObservation(
        estimates={"wall_distance_cm": cm},
        primary_distance_type="wall_distance_cm",
        primary_distance_cm=cm,
        age_frames=age,
    )


WRONG_GONG = det("gong", (300, 200, 500, 400))          # cx=400
SIBLING_RIGHT = det("gong", (760, 210, 960, 410))       # cx=860, +220 off center
SIBLING_LEFT = det("gong", (320, 210, 520, 410))        # cx=420, -220 off center
SIBLING_CENTERED = det("gong", (560, 210, 760, 410))    # cx=660, +20 off center


def make_machine(**config_overrides):
    robot = SerialComm(SerialConfig(dry_run=True))
    kwargs = dict(center_deadband_px=45)
    kwargs.update(config_overrides)
    motion = MotionPrimitives(robot, VisualServoConfig(**kwargs))
    machine = CombatStateMachine(robot, motion)
    machine.context.set_task(2, "chop", "pk")
    machine.state = TaskState.SCAN_QR
    machine.context.update_gong_candidate_anchor((400.0, 300.0))
    return robot, machine


def mismatch_input(detections, wall_cm: float | None = None) -> StateStepInput:
    return StateStepInput(
        detections=list(detections),
        qr_result=QRResult("GONG1", 1, True),
        distance=wall_obs(wall_cm) if wall_cm is not None else None,
    )


class SiblingBackoffTests(unittest.TestCase):
    def test_switch_backs_off_wall_first_when_wall_unknown(self) -> None:
        robot, machine = make_machine()
        result = machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT]))
        self.assertIn("sibling gong visible", result.reason)
        self.assertIn("back off gong wall", result.reason)
        self.assertTrue((result.command or "").startswith("bw"))
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        # The backward is consumed; only the strafe budget remains pending.
        self.assertEqual(machine.context.pending_sibling_backoff_ms, 0)
        self.assertGreater(machine.context.pending_sibling_strafe_steps, 0)

    def test_switch_backs_off_wall_when_close(self) -> None:
        robot, machine = make_machine()
        result = machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT], wall_cm=35.0))
        self.assertIn("back off gong wall", result.reason)
        self.assertTrue((result.command or "").startswith("bw"))

    def test_switch_skips_backoff_when_standoff_sufficient(self) -> None:
        robot, machine = make_machine()
        machine.context.sibling_switch_min_standoff_cm = 60.0
        result = machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT], wall_cm=90.0))
        self.assertIn("sibling gong visible", result.reason)
        self.assertNotIn("back off gong wall", result.reason)
        # Far enough already: go straight to the wall-facing strafe.
        self.assertIn("strafe right", result.reason)

    def test_stale_pending_qr_reject_forward_is_cleared_on_switch(self) -> None:
        robot, machine = make_machine()
        machine.context.pending_qr_reject_forward_ms = 500
        machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT]))
        # A stale reposition drive from an earlier reject must never fire
        # right after a sibling switch (it would drive INTO the gong wall).
        self.assertEqual(machine.context.pending_qr_reject_forward_ms, 0)


class SiblingStrafeTests(unittest.TestCase):
    def run_switch(self, machine) -> None:
        machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT]))

    def test_strafe_follows_pixel_offset_direction(self) -> None:
        robot, machine = make_machine(strafe_left_angle=90, strafe_right_angle=270)
        self.run_switch(machine)
        # Sibling right of center -> strafe right (mv angle 270, turn 0).
        result = machine.step(StateStepInput(detections=[SIBLING_RIGHT]))
        self.assertIn("strafe right", result.reason)
        self.assertTrue((result.command or "").startswith("mv270,"))
        self.assertIn(",0,", result.command or "")

    def test_strafe_left_when_sibling_left_of_center(self) -> None:
        robot, machine = make_machine(strafe_left_angle=90, strafe_right_angle=270)
        # Mirror geometry: the rejected gong sits on the RIGHT, the sibling
        # on the LEFT of the frame.
        machine.context.clear_gong_candidate_anchor()
        machine.context.update_gong_candidate_anchor((860.0, 300.0))
        wrong_right = det("gong", (760, 200, 960, 400))
        machine.step(mismatch_input([wrong_right, SIBLING_LEFT]))
        result = machine.step(StateStepInput(detections=[SIBLING_LEFT]))
        self.assertIn("strafe left", result.reason)
        self.assertTrue((result.command or "").startswith("mv90,"))

    def test_centered_sibling_hands_off_to_normal_approach(self) -> None:
        robot, machine = make_machine()
        self.run_switch(machine)
        machine.step(StateStepInput(detections=[SIBLING_RIGHT]))  # one strafe
        # Bring the sibling near the frame center (as the strafe would):
        # the reposition ends and the pre-credited confirm frame locks the
        # gong into the normal straight-on approach.
        follow = machine.step(StateStepInput(detections=[SIBLING_CENTERED]))
        self.assertEqual(follow.state, TaskState.APPROACH_GONG)
        self.assertEqual(machine.context.pending_sibling_strafe_steps, 0)
        self.assertIsNone(machine.context.sibling_strafe_direction)

    def test_sibling_lost_mid_strafe_aborts_reposition(self) -> None:
        robot, machine = make_machine()
        self.run_switch(machine)
        machine.step(StateStepInput(detections=[SIBLING_RIGHT]))  # one strafe
        result = machine.step(StateStepInput(detections=[]))
        # No blind strafing without the target: the plan is dropped and the
        # normal bounded search takes over.
        self.assertEqual(machine.context.pending_sibling_strafe_steps, 0)
        self.assertNotIn("strafe", result.reason)
        self.assertEqual(result.state, TaskState.SEARCH_GONG)

    def test_strafe_budget_is_bounded(self) -> None:
        robot, machine = make_machine()
        machine.context.sibling_switch_strafe_max_steps = 3
        self.run_switch(machine)
        strafes = 0
        for _ in range(10):
            result = machine.step(StateStepInput(detections=[SIBLING_RIGHT]))
            if "strafe" in result.reason:
                strafes += 1
            else:
                break
        self.assertEqual(strafes, 3)
        self.assertEqual(machine.context.pending_sibling_strafe_steps, 0)

    def test_wall_guard_preempts_strafe(self) -> None:
        robot, machine = make_machine(
            wall_safety_enabled=False,
            wall_soft_limit_enabled=True,
            wall_soft_escape_distance_cm=38.0,
        )
        self.run_switch(machine)
        result = machine.step(
            StateStepInput(detections=[SIBLING_RIGHT], distance=wall_obs(20.0))
        )
        # Nose too close to the wall: the strafe primitive must yield to the
        # wall escape instead of translating along the wall.
        self.assertNotIn("strafe", (result.command or ""))
        self.assertIn("wall", result.reason)


class PostMismatchStandoffTests(unittest.TestCase):
    """Turn-away path: a gong re-locked right after a mismatch, while the
    robot is still near the gong wall, gets one bounded backward before the
    approach so the drive is not almost parallel to the wall."""

    BIG_GONG = det("gong", (540, 150, 740, 470))    # height 320/720 = 0.44
    SMALL_GONG = det("gong", (600, 300, 680, 400))  # height 100/720 = 0.14

    def make_rejected_machine(self, **config_overrides):
        robot, machine = make_machine(**config_overrides)
        # Mismatch WITHOUT a visible sibling -> classic turn-away path.
        result = machine.step(mismatch_input([WRONG_GONG]))
        self.assertIn("turn away", result.reason)
        self.assertTrue(machine.context.post_mismatch_standoff_pending)
        # Consume the pending 90 deg turn and the mismatch cooldown.
        machine.step(StateStepInput(detections=[]))
        while machine.context.qr_mismatch_suppress_steps > 0:
            machine.step(StateStepInput(detections=[]))
        return robot, machine

    def relock(self, machine, gong, wall_cm=None, frames=4):
        result = None
        for _ in range(frames):
            result = machine.step(
                StateStepInput(
                    detections=[gong],
                    distance=wall_obs(wall_cm) if wall_cm is not None else None,
                )
            )
            if result.state == TaskState.APPROACH_GONG or "standoff" in result.reason:
                break
        return result

    def test_relock_near_wall_backs_off_before_approach(self) -> None:
        robot, machine = self.make_rejected_machine()
        result = self.relock(machine, self.BIG_GONG, wall_cm=40.0)
        self.assertIn("post-mismatch standoff restore", result.reason)
        self.assertTrue((result.command or "").startswith("bw") or result.command == "st")
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertFalse(machine.context.post_mismatch_standoff_pending)
        # The very next sighting completes the lock into the approach.
        follow = self.relock(machine, self.BIG_GONG, wall_cm=70.0)
        self.assertEqual(follow.state, TaskState.APPROACH_GONG)

    def test_relock_far_from_wall_skips_backoff(self) -> None:
        robot, machine = self.make_rejected_machine()
        result = self.relock(machine, self.BIG_GONG, wall_cm=95.0)
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertNotIn("standoff", result.reason)
        self.assertFalse(machine.context.post_mismatch_standoff_pending)

    def test_relock_of_small_far_gong_skips_backoff(self) -> None:
        robot, machine = self.make_rejected_machine()
        result = self.relock(machine, self.SMALL_GONG, wall_cm=40.0)
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertNotIn("standoff", result.reason)

    def test_unknown_wall_requires_near_filling_gong(self) -> None:
        robot, machine = self.make_rejected_machine()
        # BIG_GONG height ratio 0.44 < unknown-wall gate 0.45: with no wall
        # estimate the restore must not spend a blind backward.
        result = self.relock(machine, self.BIG_GONG, wall_cm=None)
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertNotIn("standoff", result.reason)

    def test_unknown_wall_with_frame_filling_gong_backs_off(self) -> None:
        robot, machine = self.make_rejected_machine()
        huge = det("gong", (440, 60, 840, 660))  # height 600/720 = 0.83
        result = self.relock(machine, huge, wall_cm=None)
        self.assertIn("post-mismatch standoff restore", result.reason)

    def test_restore_fires_at_most_once_per_reject(self) -> None:
        robot, machine = self.make_rejected_machine()
        first = self.relock(machine, self.BIG_GONG, wall_cm=40.0)
        self.assertIn("standoff", first.reason)
        # Even if the wall still reads close, the approach proceeds.
        follow = self.relock(machine, self.BIG_GONG, wall_cm=40.0)
        self.assertEqual(follow.state, TaskState.APPROACH_GONG)

    def test_sibling_switch_disarms_turn_away_restore(self) -> None:
        robot, machine = make_machine()
        machine.context.post_mismatch_standoff_pending = True
        machine.step(mismatch_input([WRONG_GONG, SIBLING_RIGHT]))
        # The switch schedules its own reposition; the turn-away restore
        # must not fire on top of it later.
        self.assertFalse(machine.context.post_mismatch_standoff_pending)


class SiblingStrafePrimitiveTests(unittest.TestCase):
    def test_pure_strafe_keeps_zero_turn(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                sibling_strafe_step_ms=320,
                sibling_strafe_speed=16,
                strafe_left_angle=90,
                strafe_right_angle=270,
            ),
        )
        decision = motion.sibling_strafe_step("right")
        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(decision.command, "mv270,16,0,320")
        decision = motion.sibling_strafe_step("left")
        self.assertEqual(decision.command, "mv90,16,0,320")


if __name__ == "__main__":
    unittest.main()
