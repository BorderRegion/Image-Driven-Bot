#!/usr/bin/env python3
"""Tests for the 2026-07-05 orbit/OCR/QR fixes.

Covers: settle covering full command duration + orbit angle classification,
wall-slowed orbit keeping the calibrated arc geometry, tilt-directed
proportional label refinement, the label-loss reversed backstep, blind orbit
half-steps, and the SCAN_QR too-close backward recovery.
"""
from __future__ import annotations

import importlib.util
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
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def load_phase15():
    spec = importlib.util.spec_from_file_location(
        "phase15_combat_live_mission", ROOT / "scripts" / "phase15_combat_live_mission.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=1280, frame_h=720)


def mv_angle(command_part: str) -> int:
    if not command_part.startswith("mv"):
        raise AssertionError(f"not an mv command part: {command_part!r}")
    return int(command_part[2:])


class SettleTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p15 = load_phase15()
        cls.thresholds = cls.p15.load_runtime_settings(ROOT)["thresholds"]

    def test_calibrated_orbit_angles_classified_as_orbit(self) -> None:
        for cmd in (
            "mv260,24,125,900",
            "mv100,24,-125,900",
            "mv240,24,140,900",
            "mv280,24,145,900",
            "mv80,24,-140,450",
            "mv120,24,-145,450",
            "mv90,16,90,160",
            "mv270,16,-90,160",
        ):
            kind, _ = self.p15.command_kind_and_duration_ms(cmd, self.thresholds)
            self.assertEqual(kind, "orbit", cmd)
        for cmd in ("mv0,30,0,210", "mv347,50,-40,550"):
            kind, _ = self.p15.command_kind_and_duration_ms(cmd, self.thresholds)
            self.assertEqual(kind, "drive", cmd)

    def test_settle_covers_full_command_duration(self) -> None:
        """The decision frame must postdate the end of the motion. A 900 ms
        orbit arc must therefore wait ~0.9 s, not the 0.16-0.18 s settle
        constant that let frames be captured mid-arc."""
        wait_orbit = self.p15.command_settle_delay("mv260,24,125,900", self.thresholds)
        self.assertGreaterEqual(wait_orbit, 0.85)
        wait_commit = self.p15.command_settle_delay("mv347,50,-40,800", self.thresholds)
        self.assertGreaterEqual(wait_commit, 0.75)
        # Short commands keep roughly their old timing (flush credit).
        wait_turn = self.p15.command_settle_delay("cw55", self.thresholds)
        self.assertLessEqual(wait_turn, 0.30)


class OrbitWallGeometryTests(unittest.TestCase):
    def test_wall_slow_keeps_orbit_speed_and_caps_step_only(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                orbit_speed=24,
                orbit_turn=125,
                orbit_step_ms=900,
                orbit_left_angle_deg=260,
                orbit_right_angle_deg=100,
                wall_soft_limit_enabled=True,
                wall_soft_slow_distance_cm=45.0,
                wall_soft_escape_distance_cm=30.0,
                wall_soft_forward_cap_ms=180,
                wall_safety_enabled=False,
                orbit_recenter_deadband_min_px=110,
                orbit_recenter_deadband_ratio=0.09,
            ),
        )
        distance = DistanceObservation(
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=40.0,
            estimates={"wall_distance_cm": 40.0},
        )
        pillar = det("pillar", (560, 200, 720, 620))  # centered
        decision = motion.orbit_around_pillar(pillar, clockwise=True, distance=distance)
        self.assertEqual(decision.action, MotionAction.ORBIT)
        parts = decision.command.split(",")
        self.assertEqual(int(parts[1]), 24, "wall slowing must NOT change the calibrated arc speed")
        self.assertEqual(int(parts[3]), 180, "wall slowing shortens the same arc instead")

    def test_blind_orbit_uses_half_step(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                orbit_speed=24,
                orbit_turn=125,
                orbit_step_ms=900,
                orbit_left_angle_deg=260,
                blind_orbit_step_scale=0.5,
                wall_soft_limit_enabled=False,
            ),
        )
        decision = motion.blind_orbit_search(clockwise=True)
        self.assertTrue(decision.command.endswith(",450"), decision.command)


class TiltDirectedRefinementTests(unittest.TestCase):
    def make_machine(self):
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=45,
                orbit_speed=24,
                orbit_turn=125,
                orbit_step_ms=900,
                orbit_full_step_deg=45.0,
                orbit_left_angle_deg=260,
                orbit_right_angle_deg=100,
                label_refine_orbit_step_ms=240,
                label_refine_orbit_speed=24,
                label_refine_orbit_turn=125,
                label_refine_tilt_min_deg=3.0,
                label_refine_min_step_ms=110,
                label_refine_tilt_step_gain=0.55,
                label_refine_flip_confirm_frames=2,
                label_refine_tilt_clockwise_when_positive=True,
                orbit_recenter_deadband_min_px=110,
                orbit_recenter_deadband_ratio=0.09,
                wall_soft_limit_enabled=False,
            ),
        )
        context = TaskContext(label_ocr_defer_frames=0, label_ocr_max_tilt_deg=8.0)
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        return robot, machine

    @staticmethod
    def label_and_pillar():
        # Centered, unclipped, large-enough label; pillar centered.
        return [det("label", (560, 300, 720, 420)), det("pillar", (560, 260, 720, 560))]

    def test_large_positive_tilt_keeps_current_orbit_direction(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = False  # search was going ccw
        distance = DistanceObservation(features={"label_text_tilt_deg": 15.0})
        result = machine.step(StateStepInput(detections=self.label_and_pillar(), distance=distance))
        self.assertIn("tilted", result.reason)
        parts = result.command.split(",")
        self.assertEqual(mv_angle(parts[0]), 100)
        self.assertEqual(int(parts[3]), 240)
        self.assertNotIn("wait one frame", result.motion.reason)
        self.assertFalse(machine.context.label_orbit_clockwise)

    def test_large_negative_tilt_keeps_current_orbit_direction(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = True
        distance = DistanceObservation(features={"label_text_tilt_deg": -20.0})
        result = machine.step(StateStepInput(detections=self.label_and_pillar(), distance=distance))
        parts = result.command.split(",")
        self.assertEqual(mv_angle(parts[0]), 260)
        self.assertEqual(int(parts[3]), 240)
        self.assertNotIn("wait one frame", result.motion.reason)
        self.assertTrue(machine.context.label_orbit_clockwise)

    def test_small_tilt_passes_gate_and_ocr_starts(self) -> None:
        robot, machine = self.make_machine()
        distance = DistanceObservation(features={"label_text_tilt_deg": 2.0})
        result = machine.step(StateStepInput(detections=self.label_and_pillar(), distance=distance))
        self.assertEqual(result.state, TaskState.OCR_LABEL)

    def test_strong_oblique_keeps_current_orbit_direction(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = False
        machine.context.label_gate_force_ocr_steps = 1
        distance = DistanceObservation(
            features={
                "label_text_tilt_deg": 20.0,
                "label_frontality_score": 0.20,
                "label_side_color_ratio": 1.15,
                "label_to_pillar_width_ratio": 0.24,
                "label_offset_in_pillar": 0.72,
            }
        )

        result = machine.step(StateStepInput(detections=self.label_and_pillar(), distance=distance))

        self.assertIn("strongly oblique", result.reason)
        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertFalse(machine.context.label_orbit_clockwise)
        parts = result.command.split(",")
        self.assertEqual(mv_angle(parts[0]), 100)
        self.assertEqual(int(parts[3]), 240)


class LabelBackstepTests(unittest.TestCase):
    def make_machine(self):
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
                label_refine_orbit_speed=24,
                label_refine_orbit_turn=125,
                label_backstep_on_loss_enabled=True,
                label_backstep_recent_steps=2,
                label_backstep_min_seen_frames=1,
                label_backstep_cooldown_steps=8,
                orbit_recenter_deadband_min_px=110,
                orbit_recenter_deadband_ratio=0.09,
                wall_soft_limit_enabled=False,
                label_min_conf=0.5,
            ),
        )
        context = TaskContext(label_ocr_defer_frames=0)
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        return robot, machine

    def test_losing_label_right_after_seeing_it_steps_back_once(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = True
        pillar = det("pillar", (560, 260, 720, 560))
        visible = StateStepInput(
            detections=[det("label", (560, 300, 720, 420)), pillar],
            distance=DistanceObservation(features={"label_text_tilt_deg": 20.0}),
        )
        machine.step(visible)
        self.assertTrue(machine.context.label_orbit_clockwise)
        # Next frame the label is gone: expect ONE reversed refine step.
        result = machine.step(StateStepInput(detections=[pillar]))
        self.assertIn("reversed half-step", result.reason)
        self.assertFalse(machine.context.label_orbit_clockwise)
        parts = result.command.split(",")
        self.assertEqual(mv_angle(parts[0]), 100)  # reversed direction
        self.assertEqual(int(parts[3]), 240)
        # A further loss does not spend a second backstep.
        result2 = machine.step(StateStepInput(detections=[pillar]))
        self.assertNotIn("reversed half-step", result2.reason)

    def test_single_frame_label_flicker_can_reverse_once_for_recovery(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = True
        pillar = det("pillar", (560, 260, 720, 560))
        machine.step(
            StateStepInput(
                detections=[det("label", (560, 300, 720, 420)), pillar],
                distance=DistanceObservation(features={"label_text_tilt_deg": 20.0}),
            )
        )

        result = machine.step(StateStepInput(detections=[pillar]))

        self.assertIn("reversed half-step", result.reason)
        self.assertFalse(machine.context.label_orbit_clockwise)
        self.assertEqual(mv_angle(result.command.split(",")[0]), 100)

    def test_backstep_cooldown_blocks_repeated_direction_flips(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = True
        pillar = det("pillar", (560, 260, 720, 560))
        visible = StateStepInput(
            detections=[det("label", (560, 300, 720, 420)), pillar],
            distance=DistanceObservation(features={"label_text_tilt_deg": 20.0}),
        )
        machine.step(visible)
        first_loss = machine.step(StateStepInput(detections=[pillar]))
        self.assertIn("reversed half-step", first_loss.reason)
        self.assertFalse(machine.context.label_orbit_clockwise)

        # Reacquiring the label can clear the one-shot flag, but the cooldown
        # prevents a detection flicker from immediately flipping direction
        # again and oscillating around the same label edge.
        machine.step(visible)
        machine.step(visible)
        second_loss = machine.step(StateStepInput(detections=[pillar]))

        self.assertNotIn("reversed half-step", second_loss.reason)
        self.assertFalse(machine.context.label_orbit_clockwise)
        self.assertEqual(mv_angle(second_loss.command.split(",")[0]), 100)

    def test_backstep_is_not_intercepted_by_pillar_recentering(self) -> None:
        robot, machine = self.make_machine()
        machine.context.label_orbit_clockwise = True
        off_center_pillar = det("pillar", (820, 260, 980, 560))
        visible = StateStepInput(
            detections=[det("label", (560, 300, 720, 420)), off_center_pillar],
            distance=DistanceObservation(features={"label_text_tilt_deg": 20.0}),
        )
        machine.step(visible)

        result = machine.step(StateStepInput(detections=[off_center_pillar]))

        self.assertIn("reversed half-step", result.reason)
        self.assertTrue(result.command.startswith("mv100,"), result.command)
        parts = result.command.split(",")
        self.assertEqual(int(parts[2]), -125)
        self.assertEqual(int(parts[3]), 240)

    def test_backstep_not_used_for_stale_sighting(self) -> None:
        robot, machine = self.make_machine()
        pillar = det("pillar", (560, 260, 720, 560))
        machine.context.label_last_seen_step = 1
        machine.context.step_index = 10  # sighting is long stale
        result = machine.step(StateStepInput(detections=[pillar]))
        self.assertNotIn("reversed half-step", result.reason)


class LabelGeometryRefinementTests(unittest.TestCase):
    def test_off_center_visible_label_uses_small_yaw_before_orbiting(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                turn_step_ms=55,
                min_turn_step_ms=20,
                orbit_speed=24,
                orbit_turn=125,
                orbit_step_ms=900,
                orbit_left_angle_deg=260,
                orbit_right_angle_deg=100,
                label_refine_orbit_step_ms=240,
                label_refine_orbit_speed=24,
                label_refine_orbit_turn=125,
                wall_soft_limit_enabled=False,
                label_min_conf=0.5,
            ),
        )
        machine = CombatStateMachine(robot, motion, context=TaskContext(label_ocr_defer_frames=0))
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        pillar = det("pillar", (560, 260, 720, 560))
        far_right_label = det("label", (1030, 300, 1190, 420))

        result = machine.step(StateStepInput(detections=[far_right_label, pillar]))

        self.assertIn("crop/view is not stable enough", result.reason)
        self.assertIn("label crop geometry recenter", result.motion.reason)
        self.assertEqual(result.motion.action, MotionAction.TURN_RIGHT)
        self.assertTrue(result.command.startswith("cw"), result.command)


class QrTooCloseBackoffTests(unittest.TestCase):
    def make_machine(self):
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                qr_too_close_backoff_ms=260,
                qr_too_close_max_backoffs=2,
                qr_too_close_edge_margin_px=3.0,
                qr_too_close_height_ratio=0.55,
                qr_gong_too_close_area_ratio=0.55,
                wall_soft_limit_enabled=False,
            ),
        )
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SCAN_QR
        return robot, machine

    def test_clipped_qrcode_backs_up(self) -> None:
        robot, machine = self.make_machine()
        clipped_qr = det("qrcode", (300, 0, 900, 560))  # y1 at frame edge
        result = machine.step(StateStepInput(detections=[clipped_qr]))
        self.assertEqual(result.command, "bw260")
        self.assertIn("qr too close", result.reason)
        self.assertEqual(result.state, TaskState.SCAN_QR)

    def test_frame_filling_qrcode_backs_up(self) -> None:
        robot, machine = self.make_machine()
        big_qr = det("qrcode", (340, 120, 940, 640))  # height 520 >= 0.55*720
        result = machine.step(StateStepInput(detections=[big_qr]))
        self.assertEqual(result.command, "bw260")

    def test_frame_filling_gong_without_qr_backs_up(self) -> None:
        robot, machine = self.make_machine()
        big_gong = det("gong", (60, 40, 1220, 700))
        result = machine.step(StateStepInput(detections=[big_gong]))
        self.assertEqual(result.command, "bw260")

    def test_backoff_budget_is_bounded_then_normal_recovery(self) -> None:
        robot, machine = self.make_machine()
        clipped_qr = det("qrcode", (300, 0, 900, 560))
        machine.step(StateStepInput(detections=[clipped_qr]))
        machine.step(StateStepInput(detections=[clipped_qr]))
        result = machine.step(StateStepInput(detections=[clipped_qr]))
        self.assertNotEqual(result.command, "bw260")
        self.assertIn("adjust qr viewing angle", result.reason)

    def test_small_centered_qr_does_not_back_up(self) -> None:
        robot, machine = self.make_machine()
        normal_qr = det("qrcode", (560, 300, 720, 440))
        result = machine.step(StateStepInput(detections=[normal_qr]))
        self.assertNotEqual(result.command, "bw260")


if __name__ == "__main__":
    unittest.main()
