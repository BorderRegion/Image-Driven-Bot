"""Tests for the 2026-07-05 gong-approach rework.

Covers: per-speed calibrated forward profiles, the align-then-commit gong
approach, the no-fallback candidate filter, confidence gates, anchor aging,
wrong-gong bearing sectors, the QR-metric blind commit, and the
forward-guard audit.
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
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import (
    CombatStateMachine,
    StateStepInput,
    StateStepResult,
    TaskState,
    _detections_for_candidate_gong,
    _is_forward_type_command,
    _qr_metric_distance_mm,
)


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=640, frame_h=480)


def make_motion(**overrides) -> tuple[SerialComm, MotionPrimitives]:
    robot = SerialComm(SerialConfig(dry_run=True))
    kwargs = {"center_deadband_px": 40, "gong_stop_area": 26000}
    kwargs.update(overrides)
    config = VisualServoConfig(**kwargs)
    return robot, MotionPrimitives(robot, config)


class ForwardProfileTests(unittest.TestCase):
    def test_commit_uses_calibrated_profile_at_matching_speed(self) -> None:
        robot, motion = make_motion(
            calibrated_forward_enabled=True,
            calibrated_forward_angle=347,
            calibrated_forward_speed=50,
            calibrated_forward_turn=-40,
        )
        # Centered far gong -> confirm hold, then far-tier commit.
        gong = det("gong", (280, 180, 360, 300))
        motion.approach_until_area(gong)
        decision = motion.approach_until_area(gong)
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(decision.command, "mv347,50,-40,1000")

    def test_low_speed_arc_gets_no_injected_compensation(self) -> None:
        """The speed-50 drift compensation must not leak into the 20-40
        speed band where the chassis was measured to track straight."""
        robot, motion = make_motion(
            calibrated_forward_enabled=True,
            calibrated_forward_angle=347,
            calibrated_forward_speed=50,
            calibrated_forward_turn=-40,
            fine_steer_speed=24,
            allow_pillar_forward_steer_without_distance=True,
            pillar_stop_area=1_000_000,
        )
        pillar = det("pillar", (390, 180, 490, 300))
        decision = motion.approach_until_area(pillar, forward_steer=True)
        self.assertEqual(decision.action, MotionAction.APPROACH_ARC)
        self.assertTrue(decision.command.startswith("mv0,24,"), decision.command)
        self.assertNotIn("347", decision.command.split(",")[0])

    def test_profile_table_prefers_nearest_speed_within_tolerance(self) -> None:
        robot, motion = make_motion(
            calibrated_forward_enabled=True,
            calibrated_forward_profiles=((30, 0, 0), (50, 347, -40)),
            calibrated_forward_speed=50,
        )
        profile = motion._calibrated_profile_for_speed(48)
        self.assertEqual(profile, (50, 347, -40))
        profile = motion._calibrated_profile_for_speed(30)
        self.assertEqual(profile, (30, 0, 0))
        self.assertIsNone(motion._calibrated_profile_for_speed(40))


class GongCommitTests(unittest.TestCase):
    def test_commit_tier_scales_with_area_ratio(self) -> None:
        robot, motion = make_motion(gong_recommit_confirm_frames=1, gong_stop_area=60000)
        far = det("gong", (300, 210, 340, 270))  # ratio ~0.0078 -> far
        motion.approach_until_area(far)  # confirm 1/2
        decision = motion.approach_until_area(far)
        self.assertEqual(decision.command, "fw1000")

        near = det("gong", (220, 100, 420, 340))  # ratio ~0.156 -> near
        decision = motion.approach_until_area(near)
        self.assertEqual(decision.command, "fw220")

    def test_offset_gong_only_rotates_never_arcs(self) -> None:
        robot, motion = make_motion()
        decision = motion.approach_until_area(det("gong", (420, 180, 520, 300)), forward_steer=True)
        self.assertIn(decision.action, {MotionAction.TURN_RIGHT, MotionAction.TURN_LEFT})
        self.assertFalse(decision.command.startswith("mv"))

    def test_zero_speed_fine_turn_uses_timed_turn_not_mv_spin(self) -> None:
        robot, motion = make_motion(
            fine_turn_control_enabled=True,
            fine_turn_speed=0,
            fine_turn_step_ms=180,
        )
        decision = motion.approach_until_area(det("gong", (420, 180, 520, 300)), forward_steer=True)
        self.assertIn(decision.action, {MotionAction.TURN_RIGHT, MotionAction.TURN_LEFT})
        self.assertTrue(decision.command.startswith("cw") or decision.command.startswith("cc"))
        self.assertFalse(decision.command.startswith("mv0,0"))

    def test_lost_target_resets_centered_confirmation(self) -> None:
        robot, motion = make_motion()
        gong = det("gong", (280, 180, 360, 300))
        motion.approach_until_area(gong)  # confirm 1/2
        motion.note_gong_target_lost()
        decision = motion.approach_until_area(gong)  # must restart at 1/2
        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertIn("gong commit gate", decision.reason)

    def test_commit_straight_respects_wall_escape(self) -> None:
        from combat_robot.perception.distance_runtime import DistanceObservation

        robot, motion = make_motion(
            wall_safety_enabled=False,
            wall_soft_limit_enabled=True,
            wall_soft_escape_distance_cm=25.0,
        )
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 20.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=20.0,
        )
        decision = motion.commit_straight(800, distance=distance)
        self.assertEqual(decision.action, MotionAction.BACKWARD)

    def test_edge_gong_near_wall_backs_off_before_alignment(self) -> None:
        robot, motion = make_motion(
            wall_safety_enabled=False,
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            qr_view_wall_escape_distance_cm=38.0,
        )
        edge_gong = det("gong", (580, 60, 639, 440))
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 40.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=40.0,
        )

        decision = motion.approach_until_area(edge_gong, distance=distance)

        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertEqual(decision.command, "bw300")
        self.assertIn("boundary guard", decision.reason)

    def test_gong_commit_caps_when_projected_wall_distance_enters_slow_band(self) -> None:
        robot, motion = make_motion(
            calibrated_forward_enabled=True,
            calibrated_forward_profiles=((50, 347, -40),),
            calibrated_forward_speed=50,
            gong_align_confirm_frames=1,
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_forward_cap_ms=140,
        )
        far_gong = det("gong", (300, 210, 340, 270))
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 65.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=65.0,
        )

        decision = motion.approach_until_area(far_gong, distance=distance)

        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(decision.command, "mv347,50,-40,377")
        self.assertIn("wall-clearance-capped", decision.reason)


class PillarCommitTests(unittest.TestCase):
    def test_centered_far_pillar_uses_long_calibrated_straight_commit(self) -> None:
        robot, motion = make_motion(
            pillar_commit_enabled=True,
            pillar_stop_distance_cm=35.0,
            calibrated_forward_enabled=True,
            calibrated_forward_profiles=((50, 347, -40),),
            calibrated_forward_speed=50,
        )
        pillar = det("pillar", (280, 150, 360, 320))
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 80.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=80.0,
        )

        decision = motion.approach_until_area(pillar, distance=distance, forward_steer=True)

        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertIn("pillar commit straight forward", decision.reason)
        self.assertEqual(decision.command, "mv347,50,-40,550")

    def test_offset_pillar_aligns_with_pure_turn_before_commit(self) -> None:
        robot, motion = make_motion(pillar_commit_enabled=True, pillar_align_deadband_px=40)
        decision = motion.approach_until_area(det("pillar", (420, 180, 520, 300)), forward_steer=True)
        self.assertIn(decision.action, {MotionAction.TURN_LEFT, MotionAction.TURN_RIGHT})
        self.assertFalse(decision.command.startswith("mv"))

    def test_pillar_commit_does_not_drive_when_distance_is_at_stop_threshold(self) -> None:
        robot, motion = make_motion(pillar_commit_enabled=True, pillar_stop_distance_cm=35.0)
        pillar = det("pillar", (280, 150, 360, 320))
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 35.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=35.0,
        )

        decision = motion.approach_until_area(pillar, distance=distance, forward_steer=True)

        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertIn("distance at stop threshold", decision.reason)
        self.assertEqual(robot.history[-1].command, "st")


class CandidateFilterTests(unittest.TestCase):
    def test_anchor_miss_does_not_fall_back_to_full_frame(self) -> None:
        context = TaskContext()
        context.update_gong_candidate_anchor((100.0, 240.0))
        far_ghost = det("gong", (560, 150, 630, 300))
        filtered = _detections_for_candidate_gong([far_ghost], context)
        self.assertEqual(filtered, [])

    def test_low_confidence_gong_is_gated(self) -> None:
        context = TaskContext(gong_min_conf=0.35)
        ghost = det("gong", (280, 180, 360, 300), conf=0.31)
        real = det("gong", (280, 180, 360, 300), conf=0.80)
        self.assertEqual(_detections_for_candidate_gong([ghost], context), [])
        self.assertEqual(len(_detections_for_candidate_gong([real], context)), 1)


class AnchorAgingTests(unittest.TestCase):
    def test_anchor_expires_after_commanded_rotation(self) -> None:
        context = TaskContext(anchor_max_rotation_deg=30.0)
        context.begin_step()
        context.update_gong_candidate_anchor((320.0, 240.0))
        context.note_command("cw300")  # ~38.6 deg
        context.begin_step()
        self.assertIsNone(context.gong_candidate_anchor)

    def test_anchor_survives_small_realistic_turns(self) -> None:
        context = TaskContext(anchor_max_rotation_deg=30.0)
        context.begin_step()
        context.update_gong_candidate_anchor((320.0, 240.0))
        for _ in range(3):
            context.note_command("cw55")  # ~7 deg each
            context.begin_step()
        self.assertIsNotNone(context.gong_candidate_anchor)

    def test_heading_integrates_ninety_degree_turns(self) -> None:
        context = TaskContext()
        context.note_command("s90")
        context.note_command("cw350")  # 45 deg
        context.note_command("n90")
        self.assertAlmostEqual(context.estimated_heading_deg, 45.0, places=1)


class WrongGongSectorTests(unittest.TestCase):
    def test_bearing_near_recorded_wrong_gong_is_blocked(self) -> None:
        context = TaskContext(wrong_gong_sector_deg=50.0)
        context.record_wrong_gong_heading()  # heading 0
        self.assertTrue(context.bearing_is_near_wrong_gong(0.0))
        self.assertTrue(context.bearing_is_near_wrong_gong(300.0))  # ~15 deg
        # After turning ~128 deg away, a centered target is outside the sector.
        context.note_command("s90")
        context.note_command("cw300")
        self.assertFalse(context.bearing_is_near_wrong_gong(0.0))

    def test_sector_memory_expires_by_age(self) -> None:
        context = TaskContext(wrong_gong_heading_max_age_steps=2)
        context.record_wrong_gong_heading()
        for _ in range(3):
            context.begin_step()
        self.assertFalse(context.bearing_is_near_wrong_gong(0.0))


class BlindCommitTests(unittest.TestCase):
    def make_machine(self) -> tuple[SerialComm, CombatStateMachine]:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                gong_stop_area=18000,
                camera_focal_length_px=900.0,
                qr_code_side_mm=80.0,
                calibrated_forward_mm_per_s=530.0,
                attack_standoff_thrust_mm=120.0,
                gong_blind_commit_max_distance_mm=600.0,
            ),
        )
        return robot, CombatStateMachine(robot, motion)

    def test_qr_match_with_metric_distance_triggers_single_commit_then_attack(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "thrust", "cj")
        machine.state = TaskState.SCAN_QR
        # QR quad with 160 px sides -> d = 900*80/160 = 450 mm.
        points = ((240.0, 160.0), (400.0, 160.0), (400.0, 320.0), (240.0, 320.0))
        result = machine.step(
            StateStepInput(
                detections=[det("gong", (220, 100, 420, 340))],
                qr_result=QRResult("GONG1", 1, True, points),
            )
        )
        self.assertEqual(result.state, TaskState.EXECUTE_ATTACK)
        self.assertTrue(result.command.startswith("fw") or result.command.startswith("mv"))
        # (450 - 120) mm at 530 mm/s -> ~623 ms.
        self.assertIn("62", result.command)
        self.assertTrue(machine.context.blind_commit_done)

        attack = machine.step(StateStepInput())
        self.assertEqual(attack.state, TaskState.HIT_JUDGE)
        self.assertEqual(attack.command, "cj")

    def test_blind_commit_disabled_without_focal_calibration(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(center_deadband_px=40, gong_stop_area=18000),
        )
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(1, "thrust", "cj")
        machine.state = TaskState.SCAN_QR
        points = ((240.0, 160.0), (400.0, 160.0), (400.0, 320.0), (240.0, 320.0))
        result = machine.step(
            StateStepInput(
                detections=[det("gong", (220, 100, 420, 340))],
                qr_result=QRResult("GONG1", 1, True, points),
            )
        )
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertFalse(machine.context.blind_commit_done)

    def test_qr_metric_distance_math(self) -> None:
        points = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))
        qr = QRResult("GONG1", 1, True, points)
        self.assertAlmostEqual(_qr_metric_distance_mm(qr, 900.0, 80.0), 720.0, places=1)
        self.assertIsNone(_qr_metric_distance_mm(qr, 0.0, 80.0))
        self.assertIsNone(_qr_metric_distance_mm(QRResult("GONG1", 1, True), 900.0, 80.0))


class ForwardGuardTests(unittest.TestCase):
    def test_forward_command_classifier(self) -> None:
        self.assertTrue(_is_forward_type_command("fw400"))
        self.assertTrue(_is_forward_type_command("mv347,50,-40,800"))
        self.assertTrue(_is_forward_type_command("mv0,24,120,210"))
        self.assertFalse(_is_forward_type_command("mv90,16,0,110"))
        self.assertFalse(_is_forward_type_command("mv285,18,70,300"))
        self.assertFalse(_is_forward_type_command("cw55"))
        self.assertFalse(_is_forward_type_command("st"))
        self.assertFalse(_is_forward_type_command(None))

    def test_audit_trips_on_forward_without_current_frame_target(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig())
        machine = CombatStateMachine(robot, motion)
        fake = StateStepResult(
            previous_state=TaskState.APPROACH_GONG,
            state=TaskState.APPROACH_GONG,
            reason="synthetic",
            command="fw400",
        )
        machine._audit_forward_guard(StateStepInput(detections=[]), fake)
        self.assertEqual(machine.context.forward_guard_trips, 1)
        # With a qualifying detection present, no trip.
        machine._audit_forward_guard(
            StateStepInput(detections=[det("gong", (280, 180, 360, 300))]), fake
        )
        self.assertEqual(machine.context.forward_guard_trips, 1)

    def test_full_mission_never_trips_forward_guard(self) -> None:
        from combat_robot.task.scenario_runner import built_in_scenario, run_state_scenario

        for name in ("success_chop_gong1", "qr_mismatch_then_success", "hit_retry_then_success"):
            run = run_state_scenario(name, built_in_scenario(name))
            trips = run.records[-1].context.get("forward_guard_trips")
            self.assertEqual(trips, 0, f"{name} tripped forward guard")


if __name__ == "__main__":
    unittest.main()
