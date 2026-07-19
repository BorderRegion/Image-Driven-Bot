#!/usr/bin/env python3
"""Tests for the 2026-07-07 OCR-failure recovery direction fix.

Board symptom (handoff known risk #2): after an uncertain OCR read,
``_ocr_view_recovery_motion`` alternated the recovery direction on every
second recovery regardless of the current view, while the follow-up
``ocr_recovery_orbit_remaining`` coarse steps kept the established orbit
direction. At a side view the two fought each other and the robot wiggled
around the side angle instead of escaping the side-view basin.

New policy (same calibrated frontality bands as the pre-OCR refine path;
frontal ~1.0, 60 deg ~0.24):

- side-view basin (strong oblique or frontality < ``label_refine_far_frontality``):
  full orbit step, established direction, follow-up coarse burst kept;
- mid band (< ``label_refine_tilt_min_frontality``): one refine step,
  established direction, follow-up burst cancelled;
- near-frontal: small alternating dither, follow-up burst cancelled;
- frontality unknown: same-direction refine step, no follow-up.
"""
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
from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.label_ocr import LabelTask
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=1280, frame_h=720)


PILLAR = det("pillar", (560, 260, 720, 560))
FAILED_OCR = LabelTask(
    raw_text="??",
    normalized_text="",
    position_id=None,
    action_key=None,
    action_command=None,
    matched=False,
)

# Board orbit calibration: clockwise orbit -> mv260..., counter-clockwise -> mv100...
CW_PREFIX = "mv260"
CCW_PREFIX = "mv100"


def frontality_obs(score: float | None, **extra_features) -> DistanceObservation | None:
    features = dict(extra_features)
    if score is not None:
        features["label_frontality_score"] = score
    if not features:
        return None
    return DistanceObservation(features=features)


def make_machine(**ctx_kwargs):
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(
        robot,
        VisualServoConfig(
            center_deadband_px=45,
            orbit_speed=24,
            orbit_turn=125,
            orbit_step_ms=900,
            orbit_left_angle_deg=260,
            orbit_right_angle_deg=100,
            label_refine_orbit_step_ms=240,
            label_refine_tilt_min_frontality=0.75,
            label_refine_far_frontality=0.35,
            wall_soft_limit_enabled=False,
            label_min_conf=0.5,
        ),
    )
    kwargs = dict(label_ocr_defer_frames=0, max_ocr_angle_recoveries=6)
    kwargs.update(ctx_kwargs)
    context = TaskContext(**kwargs)
    machine = CombatStateMachine(robot, motion, context=context)
    machine.state = TaskState.OCR_LABEL
    machine.context.label_orbit_clockwise = True
    return robot, machine


def recover_once(machine, score: float | None, **extra_features):
    machine.state = TaskState.OCR_LABEL
    return machine.step(
        StateStepInput(
            detections=[PILLAR],
            ocr_task=FAILED_OCR,
            distance=frontality_obs(score, **extra_features),
        )
    )


class SideViewBasinTests(unittest.TestCase):
    def test_low_frontality_takes_full_step_in_orbit_direction(self) -> None:
        robot, machine = make_machine()
        result = recover_once(machine, 0.24)
        self.assertIn("ocr uncertain", result.reason)
        self.assertTrue(result.command.startswith(CW_PREFIX), result.command)
        self.assertTrue(result.command.endswith(",900"), result.command)
        # The escape burst stays scheduled (ocr_recovery_orbit_steps - 1).
        expected_remaining = max(0, int(machine.context.ocr_recovery_orbit_steps) - 1)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, expected_remaining)

    def test_repeated_side_view_recoveries_never_reverse(self) -> None:
        robot, machine = make_machine()
        directions = []
        for _ in range(3):
            machine.context.ocr_recovery_orbit_remaining = 0
            result = recover_once(machine, 0.24)
            directions.append(result.command.split(",")[0])
        self.assertEqual(directions, [CW_PREFIX] * 3, directions)

    def test_follow_up_burst_uses_same_direction_as_recovery_step(self) -> None:
        robot, machine = make_machine()
        first = recover_once(machine, 0.24)
        self.assertGreater(machine.context.ocr_recovery_orbit_remaining, 0)
        # Next frame lands in CIRCLE_SEARCH_LABEL and consumes the burst.
        follow = machine.step(StateStepInput(detections=[PILLAR], distance=frontality_obs(0.24)))
        self.assertIn("keep changing label viewing angle", follow.reason)
        self.assertEqual(
            follow.command.split(",")[0],
            first.command.split(",")[0],
            (first.command, follow.command),
        )

    def test_strong_oblique_without_score_also_uses_basin_escape(self) -> None:
        robot, machine = make_machine()
        result = recover_once(machine, None, label_side_color_ratio=1.2)
        self.assertTrue(result.command.startswith(CW_PREFIX), result.command)
        self.assertTrue(result.command.endswith(",900"), result.command)
        self.assertGreater(machine.context.ocr_recovery_orbit_remaining, 0)

    def test_counterclockwise_orbit_is_respected(self) -> None:
        robot, machine = make_machine()
        machine.context.label_orbit_clockwise = False
        result = recover_once(machine, 0.24)
        self.assertTrue(result.command.startswith(CCW_PREFIX), result.command)


class MidBandTests(unittest.TestCase):
    def test_mid_frontality_single_refine_step_same_direction_no_burst(self) -> None:
        robot, machine = make_machine()
        result = recover_once(machine, 0.55)
        self.assertTrue(result.command.startswith(CW_PREFIX), result.command)
        self.assertTrue(result.command.endswith(",240"), result.command)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)
        # Second recovery from the mid band keeps the direction.
        result2 = recover_once(machine, 0.55)
        self.assertTrue(result2.command.startswith(CW_PREFIX), result2.command)


class NearFrontalTests(unittest.TestCase):
    def test_near_frontal_dither_alternates_without_burst(self) -> None:
        robot, machine = make_machine()
        first = recover_once(machine, 0.95)
        self.assertTrue(first.command.endswith(",240"), first.command)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)
        second = recover_once(machine, 0.95)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)
        self.assertNotEqual(
            first.command.split(",")[0],
            second.command.split(",")[0],
            (first.command, second.command),
        )

    def test_dither_never_schedules_follow_up_steps(self) -> None:
        robot, machine = make_machine()
        for _ in range(4):
            recover_once(machine, 0.95)
            self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)


class UnknownFrontalityTests(unittest.TestCase):
    def test_unknown_frontality_keeps_orbit_direction_and_refine_step(self) -> None:
        robot, machine = make_machine()
        first = recover_once(machine, None)
        second = recover_once(machine, None)
        for result in (first, second):
            self.assertTrue(result.command.startswith(CW_PREFIX), result.command)
            self.assertTrue(result.command.endswith(",240"), result.command)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)


if __name__ == "__main__":
    unittest.main()
