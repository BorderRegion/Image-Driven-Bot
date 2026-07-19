#!/usr/bin/env python3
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
from combat_robot.perception.types import Detection


def detection(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


PILLAR_BBOX_DISTANCE_SAMPLES = (
    (0.48888889, 80.0),
    (0.54814815, 70.0),
    (0.63518519, 60.0),
    (0.98866619, 50.0),
    (1.01820766, 40.0),
    (1.09946518, 30.0),
    (1.17117631, 20.0),
    (1.43672531, 10.0),
)


class Phase2MotionTests(unittest.TestCase):
    def make_motion(self) -> tuple[SerialComm, MotionPrimitives]:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000))
        return robot, motion

    def test_turns_toward_offset_target(self) -> None:
        robot, motion = self.make_motion()
        left = motion.approach_until_area(detection("pillar", (80, 120, 180, 360)))
        right = motion.approach_until_area(detection("pillar", (460, 120, 560, 360)))
        self.assertEqual(left.action, MotionAction.TURN_LEFT)
        self.assertEqual(right.action, MotionAction.TURN_RIGHT)
        self.assertEqual([r.command for r in robot.history], ["cc264", "cw264"])

    def test_moves_forward_when_centered_and_far(self) -> None:
        robot, motion = self.make_motion()
        decision = motion.approach_until_area(detection("pillar", (280, 150, 360, 320)))
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(robot.history[-1].command, "fw400")

    def test_calibrated_forward_uses_measured_mv_compensation(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_stop_area=18000,
                forward_step_ms=210,
                calibrated_forward_enabled=True,
                calibrated_forward_angle=347,
                calibrated_forward_speed=50,
                calibrated_forward_turn=-40,
            ),
        )

        decision = motion.approach_until_area(detection("pillar", (280, 150, 360, 320)))

        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(robot.history[-1].command, "mv347,50,-40,210")

    def test_stops_when_distance_model_says_pillar_is_close(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"pillar_distance_cm": 42.0}, primary_distance_type="pillar_distance_cm", primary_distance_cm=42.0)
        target = detection("pillar", (280, 150, 360, 320))
        first = motion.approach_until_area(target, distance=distance)
        self.assertEqual(first.action, MotionAction.FORWARD)
        decision = motion.approach_until_area(target, distance=distance)
        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertIn("distance_stop", decision.reason)
        self.assertEqual(robot.history[-1].command, "st")

    def test_stale_distance_observation_is_not_trusted(self) -> None:
        robot, motion = self.make_motion()
        stale = DistanceObservation(
            estimates={"pillar_distance_cm": 42.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=42.0,
            age_frames=5,
        )
        target = detection("pillar", (280, 150, 360, 320))
        for _ in range(3):
            decision = motion.approach_until_area(target, distance=stale)
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(robot.history[-1].command, "fw400")

    def test_distance_ignored_when_red_feature_does_not_overlap_target(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 42.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=42.0,
            features={"red_bbox_x": 500, "red_bbox_y": 300, "red_bbox_w": 80, "red_bbox_h": 120},
        )
        target = detection("pillar", (280, 150, 360, 320))
        for _ in range(3):
            decision = motion.approach_until_area(target, distance=distance)
        self.assertEqual(decision.action, MotionAction.FORWARD)

    def test_distance_model_prevents_label_area_from_stopping_too_early(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"pillar_distance_cm": 70.0}, primary_distance_type="pillar_distance_cm", primary_distance_cm=70.0)
        decision = motion.approach_until_area(
            detection("label", (260, 120, 380, 260)),
            stop_area=1000,
            distance=distance,
        )
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(robot.history[-1].command, "fw400")

    def test_wall_distance_blocks_forward_motion(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"wall_distance_cm": 24.0}, primary_distance_type="wall_distance_cm", primary_distance_cm=24.0)
        decision = motion.approach_until_area(detection("gong", (280, 150, 360, 320)), distance=distance)
        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertEqual(robot.history[-1].command, "bw180")

    def test_search_backs_away_when_front_wall_is_too_close(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"wall_distance_cm": 24.0}, primary_distance_type="wall_distance_cm", primary_distance_cm=24.0)
        decision = motion.search_step("right", distance=distance)
        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertIn("wall safety", decision.reason)
        self.assertEqual(robot.history[-1].command, "bw180")

    def test_stale_wall_distance_keeps_soft_wall_behavior_after_missing_distance(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                wall_safety_enabled=False,
                wall_soft_limit_enabled=True,
                wall_soft_slow_distance_cm=40.0,
                wall_soft_escape_distance_cm=25.0,
                wall_soft_forward_cap_ms=180,
                wall_stale_fallback_enabled=True,
                wall_stale_forward_decay_cm_per_100ms=6.0,
            ),
        )
        target = detection("gong", (280, 150, 360, 320))
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 38.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=38.0,
        )

        confirm = motion.approach_until_area(target, distance=distance)
        first = motion.approach_until_area(target, distance=None)
        second = motion.approach_until_area(target, distance=None)
        third = motion.approach_until_area(target, distance=None)
        fourth = motion.approach_until_area(target, distance=None)

        self.assertEqual(confirm.action, MotionAction.STOP)
        self.assertIn("gong commit gate", confirm.reason)
        self.assertEqual(first.action, MotionAction.FORWARD)
        self.assertEqual(second.action, MotionAction.FORWARD)
        self.assertEqual(third.action, MotionAction.FORWARD)
        self.assertEqual(fourth.action, MotionAction.BACKWARD)
        self.assertEqual([record.command for record in robot.history], ["st", "fw100", "fw100", "fw100", "bw180"])

    def test_missing_wall_distance_caps_forward_after_unknown_steps(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                wall_soft_limit_enabled=True,
                wall_unknown_forward_cap_after_steps=1,
                wall_soft_forward_cap_ms=180,
                forward_step_ms=400,
            ),
        )
        target = detection("gong", (280, 150, 360, 320))

        confirm = motion.approach_until_area(target, distance=None)
        first = motion.approach_until_area(target, distance=None)
        second = motion.approach_until_area(target, distance=None)

        # Gong commit mode: one centered-confirm hold, then bounded straight
        # commits; the second commit is capped once the wall distance has
        # been unknown for too many forward steps.
        self.assertEqual(confirm.action, MotionAction.STOP)
        self.assertIn("gong commit gate", confirm.reason)
        self.assertEqual(first.action, MotionAction.FORWARD)
        self.assertEqual(second.action, MotionAction.FORWARD)
        self.assertEqual([record.command for record in robot.history], ["st", "fw550", "fw180"])

    def test_stops_when_forward_area_does_not_grow(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_stop_area=18000,
                max_forward_steps_without_area_growth=2,
            ),
        )
        target = detection("pillar", (280, 150, 360, 320))
        self.assertEqual(motion.approach_until_area(target).action, MotionAction.FORWARD)
        self.assertEqual(motion.approach_until_area(target).action, MotionAction.FORWARD)
        decision = motion.approach_until_area(target)
        self.assertEqual(decision.action, MotionAction.ERROR)
        self.assertEqual(robot.history[-1].command, "st")

    def test_stops_when_centered_and_close(self) -> None:
        robot, motion = self.make_motion()
        decision = motion.approach_until_area(detection("pillar", (230, 80, 410, 360)))
        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertEqual(robot.history[-1].command, "st")

    def test_visual_close_overrides_bad_far_pillar_distance(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"pillar_distance_cm": 80.0}, primary_distance_type="pillar_distance_cm", primary_distance_cm=80.0)
        target = detection("pillar", (120, 10, 520, 470))
        first = motion.approach_until_area(target, distance=distance)
        self.assertEqual(first.action, MotionAction.FORWARD)
        decision = motion.approach_until_area(target, distance=distance)
        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertIn("visual_close_stop", decision.reason)
        self.assertEqual(robot.history[-1].command, "st")

    def test_bbox_distance_prevents_visual_close_from_stopping_too_early(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_bbox_distance_enabled=True,
                pillar_bbox_distance_samples=PILLAR_BBOX_DISTANCE_SAMPLES,
                pillar_stop_distance_cm=35.0,
            ),
        )
        target = detection("pillar", (190, 40, 450, 420))

        decision = motion.approach_until_area(target)

        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(robot.history[-1].command, "fw400")

    def test_clipping_alone_does_not_count_as_visually_close(self) -> None:
        robot, motion = self.make_motion()
        # Tall thin bbox touching the top edge but small in area: a distant
        # pillar clipped by camera pitch must not stop the approach.
        target = detection("pillar", (300, 0, 340, 200))
        for _ in range(3):
            decision = motion.approach_until_area(target)
        self.assertEqual(decision.action, MotionAction.FORWARD)

    def test_direction_flip_is_suppressed_near_center(self) -> None:
        robot, motion = self.make_motion()
        # First a clear right turn, then the target jitters slightly left of
        # the deadband: flipping to cc is suppressed for one hold frame.
        right = motion.align_to_center(detection("pillar", (460, 120, 560, 360)))
        self.assertEqual(right.action, MotionAction.TURN_RIGHT)
        jitter_left = motion.align_to_center(detection("pillar", (220, 120, 320, 360)))
        self.assertEqual(jitter_left.action, MotionAction.STOP)
        self.assertIn("direction flip suppressed", jitter_left.reason)
        self.assertEqual(robot.history[-1].command, "st")
        retry_left = motion.align_to_center(detection("pillar", (220, 120, 320, 360)))
        self.assertEqual(retry_left.action, MotionAction.TURN_LEFT)

    def test_direction_flip_allowed_for_large_offset(self) -> None:
        robot, motion = self.make_motion()
        right = motion.align_to_center(detection("pillar", (460, 120, 560, 360)))
        self.assertEqual(right.action, MotionAction.TURN_RIGHT)
        far_left = motion.align_to_center(detection("pillar", (80, 120, 180, 360)))
        self.assertEqual(far_left.action, MotionAction.TURN_LEFT)

    def test_fine_align_requires_stable_centered_frames_before_forward(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_stop_area=26000,
                gong_align_confirm_frames=2,
            ),
        )
        # Centered gong, area ratio ~0.031 -> "far" commit tier.
        target = detection("gong", (280, 180, 360, 300))

        first = motion.fine_align_for_attack(target)
        second = motion.fine_align_for_attack(target)

        self.assertEqual(first.action, MotionAction.STOP)
        self.assertIn("gong commit gate", first.reason)
        self.assertEqual(first.command, "st")
        self.assertEqual(second.action, MotionAction.FORWARD)
        self.assertEqual(second.command, "fw1000")
        self.assertIn("gong commit straight forward", second.reason)

    def test_fine_align_never_arc_steers_toward_gong(self) -> None:
        """Board evidence (gong_twitch 2026-07-05): forward+turn arcs slip
        laterally about half the forward travel and never converge. Gong
        alignment must therefore use pure rotation, never an mv arc."""
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_stop_area=26000,
                fine_steer_speed=24,
                fine_steer_turn_max=260,
                fine_steer_max_offset_ratio=0.45,
                forward_step_ms=180,
            ),
        )

        decision = motion.fine_align_for_attack(detection("gong", (390, 180, 490, 300)))

        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        self.assertTrue(decision.command.startswith("cw"))
        self.assertNotIn("mv", decision.command)

    def test_close_offset_gong_realigns_with_pure_rotation(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_center_deadband_px=45,
                fine_steer_turn_max=180,
                fine_steer_max_offset_ratio=0.30,
            ),
        )

        decision = motion.fine_align_for_attack(detection("gong", (360, 120, 560, 360)))

        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        self.assertTrue(decision.command.startswith("cw"))
        self.assertNotEqual(decision.command, "bw300")

    def test_close_offset_gong_never_strafes_sideways(self) -> None:
        """Sideways slides near the gong were the wall-wedge mechanism: the
        side of the robot is a sensor blind zone and the gong sits near a
        wall. Close-range recentering must never emit mv90/mv270."""
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_center_deadband_px=45,
                strafe_left_angle=90,
                strafe_right_angle=270,
                fine_steer_turn_max=180,
                fine_steer_max_offset_ratio=0.30,
            ),
        )

        decision = motion.fine_align_for_attack(detection("gong", (360, 120, 560, 360)))

        self.assertFalse(decision.command.startswith("mv90"))
        self.assertFalse(decision.command.startswith("mv270"))
        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)

    def test_fine_turn_uses_mv_yaw_for_gong_alignment_when_enabled(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                fine_turn_control_enabled=True,
                fine_turn_speed=12,
                fine_turn_step_ms=180,
                fine_turn_min_turn=12,
                fine_turn_max_turn=90,
                turn_full_offset_ratio=0.35,
            ),
        )

        decision = motion.align_to_center(detection("gong", (410, 180, 510, 300)))

        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        self.assertEqual(decision.command, "mv0,12,61,180")
        self.assertIn("fine arc yaw", decision.reason)

    def test_impossible_stop_area_is_capped_by_frame_ratio(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_stop_area=26000,
                max_stop_area_ratio=0.88,
            ),
        )

        decision = motion.fine_align_for_attack(
            detection("gong", (0, 0, 639, 479)),
            stop_area=500000,
        )

        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertIn("target reached stop area", decision.reason)
        self.assertEqual(decision.command, "st")

    def test_circle_search_stops_on_label(self) -> None:
        robot, motion = self.make_motion()
        decision = motion.circle_search_label(
            detection("pillar", (260, 80, 380, 360)),
            detection("label", (280, 150, 360, 230)),
        )
        self.assertEqual(decision.action, MotionAction.LOCKED)
        self.assertEqual(robot.history[-1].command, "st")

    def test_circle_search_steps_when_no_label(self) -> None:
        robot, motion = self.make_motion()
        decision = motion.circle_search_label(detection("pillar", (260, 80, 380, 360)), None)
        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv225,18,55,300")

    def test_circle_search_coarse_orbit_uses_larger_step(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                orbit_step_ms=220,
                orbit_speed=14,
                label_orbit_coarse_step_ms=280,
                label_orbit_coarse_speed=18,
            ),
        )

        decision = motion.circle_search_label(detection("pillar", (260, 80, 380, 360)), None, coarse=True)

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv225,18,55,280")

    def test_circle_search_keeps_right_standoff_at_good_distance(self) -> None:
        robot, motion = self.make_motion()
        distance = DistanceObservation(estimates={"pillar_distance_cm": 42.0}, primary_distance_type="pillar_distance_cm", primary_distance_cm=42.0)
        decision = motion.circle_search_label(detection("pillar", (260, 80, 380, 360)), None, distance=distance)
        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv285,18,70,300")

    def test_orbit_recenters_before_sideways_motion_when_pillar_drifts(self) -> None:
        robot, motion = self.make_motion()
        decision = motion.circle_search_label(detection("pillar", (420, 80, 540, 360)), None)
        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        self.assertIn("recenter pillar before orbit", decision.reason)
        self.assertTrue(robot.history[-1].command.startswith("cw"))

    def test_smooth_orbit_continues_when_pillar_offset_is_recoverable(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                orbit_step_ms=300,
                orbit_speed=18,
                orbit_turn=105,
                orbit_forward_bias_deg=20,
                orbit_recenter_deadband_min_px=120,
                pillar_standoff_min_cm=24,
                pillar_standoff_max_cm=38,
            ),
        )
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 30.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=30.0,
        )

        decision = motion.circle_search_label(detection("pillar", (360, 80, 480, 360)), None, distance=distance)

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertIn("standoff ok", decision.reason)
        self.assertEqual(robot.history[-1].command, "mv290,18,161,300")

    def test_calibrated_60_degree_orbit_uses_measured_command(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                orbit_step_ms=900,
                orbit_speed=24,
                orbit_turn=125,
                orbit_left_angle_deg=260,
                orbit_right_angle_deg=100,
                orbit_radius_adjust_deg=20,
                pillar_standoff_min_cm=24,
                pillar_standoff_max_cm=38,
            ),
        )
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 30.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=30.0,
        )

        decision = motion.circle_search_label(detection("pillar", (260, 80, 380, 360)), None, distance=distance)

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv260,24,125,900")

    def test_calibrated_60_degree_orbit_mirrors_for_reverse_direction(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                orbit_step_ms=900,
                orbit_speed=24,
                orbit_turn=125,
                orbit_left_angle_deg=260,
                orbit_right_angle_deg=100,
                orbit_radius_adjust_deg=20,
                pillar_standoff_min_cm=24,
                pillar_standoff_max_cm=38,
            ),
        )
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 30.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=30.0,
        )

        decision = motion.circle_search_label(
            detection("pillar", (260, 80, 380, 360)),
            None,
            clockwise=False,
            distance=distance,
        )

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv100,24,-125,900")

    def test_calibrated_pillar_bbox_distance_keeps_70cm_as_too_far_not_too_close(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_bbox_distance_enabled=True,
                pillar_bbox_distance_samples=PILLAR_BBOX_DISTANCE_SAMPLES,
            ),
        )
        # This height ratio is about 0.55, matching the 70cm calibration image.
        # The old visual-close threshold treated it as too close; calibrated
        # bbox distance correctly keeps it outside the 35-50cm orbit band.
        target = detection("pillar", (270, 100, 370, 363))

        decision = motion.circle_search_label(target, None)

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertIn("too_far", decision.reason)
        self.assertEqual(robot.history[-1].command, "mv315,18,90,300")

    def test_calibrated_pillar_bbox_distance_stops_near_40cm(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_bbox_distance_enabled=True,
                pillar_bbox_distance_samples=PILLAR_BBOX_DISTANCE_SAMPLES,
            ),
        )
        target = detection("pillar", (244, 0, 397, 410))

        first = motion.approach_until_area(target)
        second = motion.approach_until_area(target)

        self.assertEqual(first.action, MotionAction.FORWARD)
        self.assertEqual(second.action, MotionAction.STOP)
        self.assertIn("distance_stop", second.reason)
        self.assertEqual(robot.history[-1].command, "st")

    def test_calibrated_pillar_bbox_distance_overrides_bad_external_pillar_distance(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_bbox_distance_enabled=True,
                pillar_bbox_distance_samples=PILLAR_BBOX_DISTANCE_SAMPLES,
            ),
        )
        target = detection("pillar", (270, 100, 370, 363))
        bad_external = DistanceObservation(
            estimates={"pillar_distance_cm": 35.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=35.0,
            features={"red_bbox_x": 270, "red_bbox_y": 100, "red_bbox_w": 100, "red_bbox_h": 263},
        )

        decision = motion.circle_search_label(target, None, distance=bad_external)

        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertIn("too_far", decision.reason)
        self.assertEqual(robot.history[-1].command, "mv315,18,90,300")

    def test_qr_view_adjust_backs_away_from_wall_before_frontal_alignment(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                wall_safety_enabled=False,
                wall_soft_limit_enabled=True,
                wall_soft_escape_distance_cm=25.0,
                wall_escape_step_ms=180,
                qr_view_wall_escape_distance_cm=38.0,
            ),
        )
        target = detection("qrcode", (300, 200, 340, 240))
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 35.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=35.0,
        )

        decision = motion.qr_view_adjust(target, distance=distance)

        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertIn("boundary guard", decision.reason)
        self.assertEqual(robot.history[-1].command, "bw300")


if __name__ == "__main__":
    unittest.main()
