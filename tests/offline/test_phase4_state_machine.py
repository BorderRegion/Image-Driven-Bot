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
from combat_robot.perception.label_ocr import parse_label_text
from combat_robot.perception.qr_scanner import QR_RETRY_EXHAUSTED, QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


class Phase4StateMachineTests(unittest.TestCase):
    def make_machine(self) -> tuple[SerialComm, CombatStateMachine]:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000, gong_stop_area=18000))
        return robot, CombatStateMachine(robot, motion)

    def test_refuses_live_serial_by_default(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=False))
        motion = MotionPrimitives(robot)
        with self.assertRaises(RuntimeError):
            CombatStateMachine(robot, motion)

    def test_rejects_attack_before_qr_confirmation(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.EXECUTE_ATTACK
        result = machine.step(StateStepInput())
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertNotIn("pk", [record.command for record in robot.history])
        self.assertEqual(robot.history[-1].command, "st")

    def test_ocr_success_stores_task(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.OCR_LABEL
        result = machine.step(StateStepInput(ocr_task=parse_label_text("位置2 刺击")))
        self.assertEqual(result.state, TaskState.TASK_CONFIRMED)
        self.assertEqual(result.command, "vc22")
        self.assertEqual(machine.context.target_gong_id, 2)
        self.assertEqual(machine.context.action_command, "cj")
        self.assertTrue(machine.context.voice_command_sent)
        self.assertEqual(robot.history[-1].command, "vc22")

    def test_qr_mismatch_excludes_gong_without_attack(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((150.0, 225.0))
        machine.state = TaskState.SCAN_QR
        result = machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertEqual(result.command, "bw550")
        self.assertIn(2, machine.context.excluded_gong_ids)
        self.assertEqual(machine.context.excluded_gong_anchors, [(150.0, 225.0)])
        self.assertIsNone(machine.context.gong_candidate_anchor)
        self.assertEqual(machine.context.pending_qr_reject_turn_command, "s90")
        self.assertTrue(machine.context.qr_mismatch_follow_search_direction)
        self.assertNotIn("pk", [record.command for record in robot.history])

        turn = machine.step(StateStepInput())
        self.assertEqual(turn.state, TaskState.SEARCH_GONG)
        self.assertEqual(turn.command, "s90")
        self.assertIsNone(machine.context.pending_qr_reject_turn_command)

    def test_qr_mismatch_cooldown_keeps_turn_away_direction_for_right_side_wrong_gong(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((500.0, 225.0))
        machine.state = TaskState.SCAN_QR

        reject = machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        turn = machine.step(StateStepInput())
        cooldown = machine.step(StateStepInput())

        self.assertEqual(reject.command, "bw550")
        self.assertEqual(turn.command, "n90")
        self.assertEqual(machine.context.qr_mismatch_search_direction, "left")
        self.assertEqual(cooldown.command, "cc260")

    def test_qr_mismatch_keeps_same_search_direction_after_cooldown(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(robot, motion, context=TaskContext(qr_mismatch_search_steps=1))
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((500.0, 225.0))
        machine.state = TaskState.SCAN_QR

        reject = machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        turn = machine.step(StateStepInput())
        cooldown = machine.step(StateStepInput())
        self.assertEqual(machine.context.gong_search_steps, 0)
        follow = machine.step(StateStepInput(detections=[]))

        self.assertEqual(reject.command, "bw550")
        self.assertEqual(turn.command, "n90")
        self.assertEqual(cooldown.command, "cc260")
        self.assertEqual(follow.command, "cc260")
        self.assertIn("follow-through", follow.reason)
        # After n90 + cc260 the camera has rotated far beyond
        # anchor_max_rotation_deg, so the pixel exclusion anchor is expired
        # on purpose; the persistent wrong-gong memory is the heading sector.
        self.assertEqual(machine.context.excluded_gong_anchors, [])
        self.assertEqual(len(machine.context.wrong_gong_headings), 1)

    def test_qr_mismatch_lock_survives_new_gong_detection_and_second_mismatch(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(robot, motion, context=TaskContext(qr_mismatch_search_steps=1))
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((500.0, 225.0))
        machine.state = TaskState.SCAN_QR

        machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        machine.step(StateStepInput())
        machine.step(StateStepInput())
        result = machine.step(StateStepInput(detections=[det("gong", (80, 150, 200, 300))]))

        self.assertTrue(machine.context.qr_mismatch_follow_search_direction)
        self.assertEqual(machine.context.qr_mismatch_search_direction, "left")
        self.assertEqual(result.motion.target_cls, "gong")

        machine.state = TaskState.SCAN_QR
        machine.context.update_gong_candidate_anchor((140.0, 225.0))
        second_reject = machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))

        self.assertEqual(second_reject.command, "bw550")
        self.assertEqual(machine.context.pending_qr_reject_turn_command, "n90")
        self.assertEqual(machine.context.qr_mismatch_search_direction, "left")
        self.assertTrue(machine.context.qr_mismatch_follow_search_direction)

    def test_qr_mismatch_pixel_anchor_expires_but_sector_memory_persists(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(robot, motion, context=TaskContext(qr_mismatch_search_steps=1))
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((500.0, 225.0))
        machine.state = TaskState.SCAN_QR

        machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        machine.step(StateStepInput())  # n90 turn away
        machine.step(StateStepInput())  # cooldown search

        # The pixel anchor is meaningless after ~128 deg of rotation and is
        # expired; the wrong-gong bearing sector is what persists.
        self.assertEqual(machine.context.excluded_gong_anchors, [])
        self.assertEqual(len(machine.context.wrong_gong_headings), 1)

        # A gong appearing now sits ~128 deg away from the rejected bearing,
        # so it is a legitimate new candidate and must NOT be blocked.
        result = machine.step(StateStepInput(detections=[det("gong", (440, 150, 560, 300))]))
        self.assertEqual(result.motion.target_cls, "gong")
        self.assertIn("confirming detection", result.reason)

    def test_wrong_gong_bearing_sector_blocks_candidates_at_same_heading(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(qr_mismatch_search_steps=1),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((320.0, 225.0))
        machine.state = TaskState.SCAN_QR

        machine.step(StateStepInput(qr_result=QRResult("GONG2", 2, True)))
        # Simulate that the robot has NOT rotated away yet: cancel the
        # scheduled avoidance turn and cooldown so the bearing estimate
        # still points straight at the rejected gong.
        machine.context.pending_qr_reject_turn_command = None
        machine.context.qr_mismatch_suppress_steps = 0
        machine.context.qr_mismatch_follow_search_direction = False

        near_wrong_bearing = StateStepInput(
            detections=[
                det("gong", (260, 150, 380, 300)),
                det("qrcode", (300, 200, 340, 240)),
            ]
        )
        blocked = machine.step(near_wrong_bearing)
        # The centered gong sits inside the rejected bearing sector, so it
        # must not become a candidate; the machine keeps searching instead.
        self.assertEqual(blocked.state, TaskState.SEARCH_GONG)
        self.assertNotIn("confirming detection", blocked.reason)

        # Once the sector memory expires, the same detection is accepted.
        machine.context.wrong_gong_headings.clear()
        accepted = machine.step(near_wrong_bearing)
        self.assertIn(accepted.motion.target_cls, {"gong", "qrcode"})

    def test_qr_retry_exhausted_adjusts_view_without_excluding_gong(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((320.0, 220.0))
        machine.state = TaskState.SCAN_QR
        result = machine.step(
            StateStepInput(
                detections=[det("qrcode", (300, 200, 340, 240))],
                qr_result=QRResult(QR_RETRY_EXHAUSTED, None, False),
            )
        )
        self.assertEqual(result.state, TaskState.SCAN_QR)
        self.assertEqual(robot.history[-1].command, "mv90,14,90,160")
        self.assertEqual(machine.context.excluded_gong_anchors, [])
        self.assertIsNone(machine.context.pending_qr_reject_turn_command)
        self.assertEqual(machine.context.qr_view_recovery_steps, 1)

    def test_qr_retry_exhausted_backs_away_before_wall_qr_alignment(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                qr_view_wall_escape_distance_cm=38.0,
                wall_escape_step_ms=180,
                wall_safety_enabled=False,
                wall_soft_limit_enabled=True,
            ),
        )
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((320.0, 220.0))
        machine.state = TaskState.SCAN_QR
        distance = DistanceObservation(
            estimates={"wall_distance_cm": 35.0},
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=35.0,
        )

        result = machine.step(
            StateStepInput(
                detections=[det("qrcode", (300, 200, 340, 240))],
                distance=distance,
                qr_result=QRResult(QR_RETRY_EXHAUSTED, None, False),
            )
        )

        self.assertEqual(result.state, TaskState.SCAN_QR)
        self.assertEqual(result.command, "bw300")
        self.assertIn("boundary guard", result.motion.reason)

    def test_circle_search_label_orbits_when_label_is_behind_pillar(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        result = machine.step(StateStepInput(detections=[det("pillar", (260, 80, 380, 360))]))
        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(result.command, "mv225,18,55,300")
        self.assertEqual(robot.history[-1].command, "mv225,18,55,300")

    def test_search_pillar_can_transition_on_high_confidence_label_fallback(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.SEARCH_PILLAR
        first = machine.step(StateStepInput(detections=[det("label", (280, 160, 360, 240), conf=0.88)]))
        self.assertEqual(first.state, TaskState.SEARCH_PILLAR)
        self.assertIn("confirming", first.reason)
        result = machine.step(StateStepInput(detections=[det("label", (280, 160, 360, 240), conf=0.88)]))
        self.assertEqual(result.state, TaskState.APPROACH_PILLAR)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.pillar_search_steps, 0)
        self.assertEqual(robot.history[-1].command, "st")

    def test_single_frame_detection_does_not_enter_approach(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.SEARCH_PILLAR
        machine.step(StateStepInput(detections=[det("pillar", (280, 150, 360, 320))]))
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        # Miss on the next frame resets the confirmation counter.
        machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.context.pillar_seen_frames, 0)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)

    def test_pillar_search_stops_after_bounded_attempts(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_pillar_search_steps=2),
        )
        machine.step(StateStepInput())
        self.assertEqual(machine.step(StateStepInput()).command, "cw300")
        self.assertEqual(machine.step(StateStepInput()).command, "cw300")

        result = machine.step(StateStepInput())
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.last_error, "pillar not found within bounded search")

    def test_label_orbit_stops_after_bounded_attempts(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_label_orbit_steps=2, max_label_orbit_recoveries=0),
        )
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        self.assertEqual(machine.step(StateStepInput(detections=[det("pillar", (260, 80, 380, 360))])).command, "mv225,18,55,300")

        result = machine.step(StateStepInput(detections=[det("pillar", (260, 80, 380, 360))]))
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.last_error, "label not found within bounded orbit search")

    def test_label_orbit_recovery_backs_off_and_reverses_direction(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300, wall_escape_step_ms=180))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_label_orbit_steps=1, max_label_orbit_recoveries=1),
        )
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(StateStepInput(detections=[det("pillar", (260, 80, 380, 360))]))

        self.assertEqual(result.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(result.command, "bw180")
        self.assertEqual(machine.context.label_orbit_recoveries, 1)
        self.assertFalse(machine.context.label_orbit_clockwise)
        self.assertIsNone(machine.context.last_error)

    def test_circle_search_label_enters_ocr_when_label_crop_is_ready(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(label_ocr_defer_frames=0)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        result = machine.step(StateStepInput(detections=[det("label", (290, 234, 381, 295), conf=0.33)]))
        self.assertEqual(result.state, TaskState.OCR_LABEL)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.label_orbit_steps, 0)

    def test_circle_search_defers_initial_label_ocr_while_orbiting_for_frontal_view(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        frame = StateStepInput(
            detections=[
                det("pillar", (260, 80, 380, 360)),
                det("label", (290, 234, 381, 295), conf=0.33),
            ]
        )

        for expected_ready_frames in (1, 2, 3):
            result = machine.step(frame)
            self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
            self.assertIn("defer OCR", result.reason)
            self.assertEqual(machine.context.label_ready_frames, expected_ready_frames)

        result = machine.step(frame)
        self.assertEqual(result.state, TaskState.OCR_LABEL)
        self.assertEqual(result.command, "st")

    def test_visible_label_uses_small_refinement_orbit_before_ocr(self) -> None:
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
                label_refine_orbit_step_ms=450,
                label_refine_orbit_speed=24,
                label_refine_orbit_turn=125,
                pillar_standoff_min_cm=24,
                pillar_standoff_max_cm=38,
            ),
        )
        machine = CombatStateMachine(robot, motion, context=TaskContext(label_ocr_defer_frames=1))
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (260, 80, 380, 360)),
                    det("label", (290, 234, 381, 295), conf=0.33),
                ],
                distance=DistanceObservation(
                    estimates={"pillar_distance_cm": 30.0},
                    primary_distance_type="pillar_distance_cm",
                    primary_distance_cm=30.0,
                ),
            )
        )

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertIn("defer OCR", result.reason)
        self.assertEqual(result.command, "mv260,24,125,450")

    def test_circle_search_does_not_ocr_side_edge_label_even_when_detected(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(label_ocr_defer_frames=0)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (260, 80, 380, 360)),
                    det("label", (500, 210, 620, 300), conf=0.7),
                ]
            )
        )

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertIn("not stable enough", result.reason)
        self.assertNotEqual(result.command, "st")

    def test_circle_search_waits_when_label_text_tilt_is_too_large(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(
            label_ocr_defer_frames=0,
            label_ocr_max_tilt_deg=12.0,
            label_ocr_force_after_ready_frames=4,
        )
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (260, 80, 380, 360)),
                    det("label", (290, 234, 381, 295), conf=0.33),
                ],
                distance=DistanceObservation(features={"label_text_tilt_deg": 20.0}),
            )
        )

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertIn("label text tilted", result.reason)
        self.assertTrue(result.command.startswith("mv"))

    def test_circle_search_continues_blind_orbit_on_short_pillar_loss(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_target_lost_frames=2)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(StateStepInput(detections=[]))

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(result.motion.action, MotionAction.ORBIT)
        self.assertEqual(result.command, "mv285,18,70,150")
        self.assertEqual(machine.context.label_lost_frames, 1)
        self.assertEqual(machine.context.label_orbit_steps, 1)

    def test_ocr_failure_stops_after_bounded_attempts(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_ocr_failures=1)
        machine.state = TaskState.OCR_LABEL
        result = machine.step(StateStepInput(ocr_task=parse_label_text("")))
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.last_error, "ocr failed within bounded attempts")

    def test_ocr_uncertain_relocks_label_before_orbiting_away(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_ocr_failures=2)
        machine.state = TaskState.OCR_LABEL
        result = machine.step(StateStepInput(ocr_task=parse_label_text("")))
        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.ocr_failures, 1)

    def test_ocr_failure_can_adjust_viewing_angle_instead_of_error(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_ocr_failures=1, max_ocr_angle_recoveries=2, ocr_recovery_orbit_steps=3)
        machine.state = TaskState.OCR_LABEL

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (260, 60, 390, 420)),
                    det("label", (302, 170, 350, 310), conf=0.45),
                ],
                ocr_task=parse_label_text(""),
            )
        )

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertIn("adjust label viewing angle", result.reason)
        self.assertEqual(machine.context.ocr_angle_recoveries, 1)
        self.assertEqual(machine.context.ocr_failures, 0)
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 2)
        self.assertTrue(result.command.startswith("mv"))
        self.assertNotEqual(machine.context.last_error, "ocr failed within bounded attempts")

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (260, 60, 390, 420)),
                    det("label", (302, 170, 350, 310), conf=0.45),
                ]
            )
        )

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertIn("ocr recovery", result.reason)
        self.assertTrue(result.command.startswith("mv"))
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 1)

    def test_repeated_ocr_view_recovery_keeps_same_orbit_direction(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_ocr_failures=1, max_ocr_angle_recoveries=3, ocr_recovery_orbit_steps=1)
        machine.context.label_orbit_clockwise = True

        for expected_recoveries in (1, 2):
            machine.state = TaskState.OCR_LABEL
            result = machine.step(
                StateStepInput(
                    detections=[
                        det("pillar", (260, 60, 390, 420)),
                        det("label", (302, 170, 350, 310), conf=0.45),
                    ],
                    ocr_task=parse_label_text(""),
                )
            )
            self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
            self.assertEqual(machine.context.ocr_angle_recoveries, expected_recoveries)
            self.assertTrue(machine.context.label_orbit_clockwise)

    def test_label_lock_requires_centered_label_before_ocr(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.LABEL_LOCK
        result = machine.step(StateStepInput(detections=[det("label", (40, 150, 120, 230))]))
        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertNotEqual(result.command, "st")
        self.assertEqual(machine.context.label_lost_frames, 0)

    def test_label_lock_rejects_off_center_label_before_ocr(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(label_ocr_defer_frames=0)
        machine.state = TaskState.LABEL_LOCK
        result = machine.step(StateStepInput(detections=[det("label", (402, 236, 496, 298), conf=0.33)]))
        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertNotEqual(result.command, "st")

    def test_label_lock_waits_when_label_white_frame_is_not_frontal(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(
            label_ocr_defer_frames=0,
            label_ocr_min_frontality_score=0.45,
            label_ocr_frontality_force_after_ready_frames=10,
        )
        machine.state = TaskState.LABEL_LOCK

        result = machine.step(
            StateStepInput(
                detections=[det("label", (270, 200, 370, 280), conf=0.45)],
                distance=DistanceObservation(
                    features={
                        "label_frontality_score": 0.22,
                        "label_text_tilt_deg": 0.0,
                    }
                ),
            )
        )

        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertIn("not frontal enough", result.reason)
        self.assertNotEqual(result.command, "st")

    def test_strong_oblique_label_is_not_forced_to_ocr(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(
            label_gate_force_ocr_steps=1,
            label_ocr_defer_frames=0,
            label_ocr_min_frontality_score=0.45,
            label_ocr_frontality_force_after_ready_frames=1,
        )
        machine.state = TaskState.LABEL_LOCK

        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (240, 80, 420, 430)),
                    det("label", (302, 170, 350, 310), conf=0.45),
                ],
                distance=DistanceObservation(
                    features={
                        "label_frontality_score": 0.25,
                        "label_text_tilt_deg": 0.0,
                        "label_side_color_ratio": 1.20,
                        "label_to_pillar_width_ratio": 0.24,
                        "label_offset_in_pillar": 0.78,
                    }
                ),
            )
        )

        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertIn("strongly oblique", result.reason)
        self.assertNotEqual(result.command, "st")
        self.assertEqual(machine.context.label_gate_fail_streak, 0)

    def test_good_label_white_frame_can_pass_when_text_tilt_is_missing(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(
            label_ocr_defer_frames=0,
            label_ocr_no_tilt_defer_frames=5,
            label_ocr_min_frontality_score=0.45,
        )
        machine.state = TaskState.LABEL_LOCK

        result = machine.step(
            StateStepInput(
                detections=[det("label", (270, 200, 370, 280), conf=0.45)],
                distance=DistanceObservation(features={"label_frontality_score": 0.72}),
            )
        )

        self.assertEqual(result.state, TaskState.OCR_LABEL)
        self.assertEqual(result.command, "st")

    def test_label_lock_tolerates_short_label_loss(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_target_lost_frames=1),
        )
        machine.state = TaskState.LABEL_LOCK
        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(result.state, TaskState.LABEL_LOCK)
        self.assertEqual(result.command, "st")
        self.assertIn("hold", result.reason)

        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)

    def test_pillar_approach_uses_distance_stop(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.APPROACH_PILLAR
        distance = DistanceObservation(estimates={"pillar_distance_cm": 40.0}, primary_distance_type="pillar_distance_cm", primary_distance_cm=40.0)
        step = StateStepInput(
            detections=[det("pillar", (280, 150, 360, 320))],
            distance=distance,
        )
        first = machine.step(step)
        self.assertEqual(first.state, TaskState.APPROACH_PILLAR)
        result = machine.step(step)
        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(result.command, "st")

    def test_pillar_stagnant_forward_enters_orbit_when_already_at_standoff(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_stop_area=18000,
                pillar_commit_enabled=True,
                pillar_align_deadband_px=40,
                pillar_stop_distance_cm=35.0,
                pillar_standoff_max_cm=38.0,
                max_forward_steps_without_area_growth=1,
            ),
        )
        machine = CombatStateMachine(robot, motion)
        machine.state = TaskState.APPROACH_PILLAR
        distance = DistanceObservation(
            estimates={"pillar_distance_cm": 36.0},
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=36.0,
        )
        step = StateStepInput(
            detections=[det("pillar", (250, 80, 390, 360))],
            distance=distance,
        )

        first = machine.step(step)
        second = machine.step(step)

        self.assertEqual(first.state, TaskState.APPROACH_PILLAR)
        self.assertEqual(second.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(second.command, "st")
        self.assertIn("orbit standoff", second.reason)

    def test_pillar_approach_stops_for_ready_label_crop(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(label_ocr_defer_frames=0)
        machine.state = TaskState.APPROACH_PILLAR
        result = machine.step(
            StateStepInput(
                detections=[
                    det("pillar", (270, 140, 370, 335)),
                    det("label", (292, 232, 386, 294), conf=0.34),
                ]
            )
        )
        self.assertEqual(result.state, TaskState.OCR_LABEL)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.pillar_approach_steps, 0)

    def test_pillar_approach_turn_correction_does_not_consume_approach_limit(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, turn_step_ms=75))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_pillar_approach_steps=1),
        )
        machine.state = TaskState.APPROACH_PILLAR

        result = machine.step(StateStepInput(detections=[det("pillar", (520, 150, 610, 330))]))

        self.assertEqual(result.state, TaskState.APPROACH_PILLAR)
        self.assertEqual(result.motion.action, MotionAction.TURN_RIGHT)
        self.assertEqual(machine.context.pillar_approach_steps, 0)

    def test_approach_pillar_short_loss_sweeps_toward_last_seen_side(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_target_lost_frames=3, max_pillar_approach_steps=10),
        )
        machine.context.pillar_last_offset_px = -180.0
        machine.state = TaskState.APPROACH_PILLAR

        first = machine.step(StateStepInput(detections=[]))
        second = machine.step(StateStepInput(detections=[]))

        self.assertEqual(first.command, "st")
        self.assertEqual(second.command, "cc120")
        self.assertEqual([record.command for record in robot.history], ["st", "cc120"])
        self.assertEqual(second.state, TaskState.APPROACH_PILLAR)

    def test_search_pillar_reacquires_toward_last_seen_side(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(pillar_last_offset_px=-180.0, pillar_lost_frames=7),
        )
        machine.state = TaskState.SEARCH_PILLAR

        result = machine.step(StateStepInput(detections=[]))

        self.assertEqual(result.command, "cc120")
        self.assertEqual(result.state, TaskState.SEARCH_PILLAR)

    def test_search_pillar_recovery_accepts_single_reacquired_target(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(pillar_lost_frames=7, min_target_confirm_frames=2),
        )
        machine.state = TaskState.SEARCH_PILLAR

        result = machine.step(StateStepInput(detections=[det("label", (286, 220, 322, 305), conf=0.33)]))

        self.assertEqual(result.state, TaskState.APPROACH_PILLAR)
        self.assertEqual(machine.context.pillar_lost_frames, 0)
        self.assertEqual(machine.context.pillar_seen_frames, 0)

    def test_search_pillar_recovery_alternates_after_stale_offset(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(
                pillar_last_offset_px=-180.0,
                pillar_lost_frames=7,
                pillar_search_steps=24,
                max_pillar_search_steps=48,
            ),
        )
        machine.state = TaskState.SEARCH_PILLAR

        result = machine.step(StateStepInput(detections=[]))

        self.assertEqual(result.command, "cw120")
        self.assertEqual(result.state, TaskState.SEARCH_PILLAR)

    def test_label_search_short_loss_sends_only_one_blind_orbit_command(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig())
        machine = CombatStateMachine(robot, motion, context=TaskContext(max_target_lost_frames=3))
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(StateStepInput(detections=[]))

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(result.motion.action, MotionAction.ORBIT)
        self.assertEqual([record.command for record in robot.history], ["mv285,18,70,150"])

    def test_label_search_uses_coarse_orbit_after_threshold(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                orbit_step_ms=220,
                orbit_speed=14,
                label_orbit_coarse_after_steps=1,
                label_orbit_coarse_step_ms=280,
                label_orbit_coarse_speed=18,
            ),
        )
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(label_orbit_steps=1, max_label_orbit_steps=20),
        )
        machine.state = TaskState.CIRCLE_SEARCH_LABEL

        result = machine.step(StateStepInput(detections=[det("pillar", (260, 80, 380, 360))]))

        self.assertEqual(result.state, TaskState.CIRCLE_SEARCH_LABEL)
        self.assertEqual(result.motion.action, MotionAction.ORBIT)
        self.assertEqual(robot.history[-1].command, "mv225,18,55,280")

    def test_pillar_long_loss_backs_off_before_recovery_search(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=120, wall_escape_step_ms=180))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_target_lost_frames=1, max_pillar_approach_steps=10),
        )
        machine.state = TaskState.APPROACH_PILLAR
        machine.context.pillar_last_offset_px = -180.0

        first = machine.step(StateStepInput(detections=[]))
        second = machine.step(StateStepInput(detections=[]))

        self.assertEqual(first.command, "st")
        self.assertEqual(second.command, "bw180")
        self.assertEqual(second.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(machine.context.pillar_search_steps, 0)

    def test_gong_wall_safety_stop_does_not_skip_to_qr_scan(self) -> None:
        robot, machine = self.make_machine()
        machine.state = TaskState.APPROACH_GONG
        distance = DistanceObservation(estimates={"wall_distance_cm": 20.0}, primary_distance_type="wall_distance_cm", primary_distance_cm=20.0)
        result = machine.step(
            StateStepInput(
                detections=[det("gong", (280, 150, 360, 320))],
                distance=distance,
            )
        )
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.command, "bw180")
        self.assertEqual(robot.history[-1].command, "bw180")

    def test_gong_wall_safety_stop_does_not_execute_attack(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1)
        machine.state = TaskState.FINE_ALIGN
        distance = DistanceObservation(estimates={"wall_distance_cm": 20.0}, primary_distance_type="wall_distance_cm", primary_distance_cm=20.0)
        result = machine.step(
            StateStepInput(
                detections=[det("gong", (280, 150, 360, 320))],
                distance=distance,
            )
        )
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(result.command, "bw180")
        self.assertNotIn("pk", [record.command for record in robot.history])

    def test_fine_align_tracks_confirmed_qr_gong_not_largest_gong(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                pillar_stop_area=18000,
                gong_stop_area=18000,
                # Realistic board turn pulses (~7 deg) keep the confirmed
                # anchor within its rotation budget between frames.
                turn_step_ms=55,
                min_turn_step_ms=20,
            ),
        )
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SCAN_QR
        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (90, 150, 210, 300)),
                    det("gong", (390, 80, 610, 360)),
                    det("qrcode", (130, 205, 170, 245)),
                ],
                qr_result=QRResult("GONG1", 1, True),
            )
        )
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(machine.context.confirmed_gong_anchor, (150.0, 225.0))

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (95, 150, 215, 300)),
                    det("gong", (390, 80, 610, 360)),
                ],
            )
        )
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertLess(result.motion.offset_px, 0)
        self.assertEqual(machine.context.confirmed_gong_anchor, (155.0, 225.0))

    def test_qr_confirmation_anchors_to_gong_body_center(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SCAN_QR

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (40, 130, 220, 350)),
                    det("qrcode", (40, 230, 78, 285)),
                ],
                qr_result=QRResult("GONG1", 1, True),
            )
        )

        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(machine.context.confirmed_gong_anchor, (130.0, 240.0))

    def test_qr_match_can_use_same_frame_gong_for_final_attack_gate(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, gong_stop_area=18000))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(attack_stable_frames_required=1),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SCAN_QR

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (220, 100, 420, 340)),
                    det("qrcode", (294, 200, 346, 252)),
                ],
                qr_result=QRResult("GONG1", 1, True),
            )
        )

        self.assertEqual(result.state, TaskState.EXECUTE_ATTACK)
        self.assertEqual(result.motion.target_cls, "gong")
        self.assertEqual(result.command, "st")
        self.assertTrue(machine.context.qr_confirmed)
        self.assertEqual(machine.context.confirmed_gong_anchor, (320.0, 220.0))

    def test_thrust_qr_match_requires_much_closer_gong_before_attack(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                gong_stop_area=18000,
                thrust_gong_stop_area=160000,
            ),
        )
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(attack_stable_frames_required=1),
        )
        machine.context.set_task(1, "thrust", "cj")
        machine.state = TaskState.SCAN_QR

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (220, 100, 420, 340)),
                    det("qrcode", (294, 200, 346, 252)),
                ],
                qr_result=QRResult("GONG1", 1, True),
            )
        )

        # Commit mode: the first centered frame after the QR match is a
        # confirm hold, the next issues a bounded straight commit.
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(result.motion.action, MotionAction.STOP)
        self.assertIn("gong commit gate", result.motion.reason)
        self.assertNotIn("cj", [record.command for record in robot.history])

        dets = [det("gong", (220, 100, 420, 340)), det("qrcode", (294, 200, 346, 252))]
        result = machine.step(StateStepInput(detections=dets))
        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(result.motion.action, MotionAction.FORWARD)
        self.assertEqual(result.command, "fw220")
        self.assertNotIn("cj", [record.command for record in robot.history])

        result = machine.step(StateStepInput(detections=[det("gong", (40, 20, 600, 460))]))

        self.assertEqual(result.state, TaskState.EXECUTE_ATTACK)
        self.assertEqual(result.command, "st")

    def test_gong_approach_tracks_candidate_anchor_not_largest_gong(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.update_gong_candidate_anchor((150.0, 225.0))
        machine.state = TaskState.APPROACH_GONG

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (95, 150, 215, 300)),
                    det("gong", (390, 80, 610, 360)),
                    det("qrcode", (455, 180, 515, 240)),
                ],
            )
        )

        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.motion.target_cls, "gong")
        self.assertLess(result.motion.offset_px, 0)
        self.assertEqual(machine.context.gong_candidate_anchor, (155.0, 225.0))

    def test_fine_align_forward_gate_does_not_consume_approach_limit(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=70,
                gong_stop_area=26000,
                fine_forward_stable_frames_required=2,
                forward_step_ms=180,
            ),
        )
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_gong_approach_steps=1),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1)
        machine.state = TaskState.FINE_ALIGN

        result = machine.step(StateStepInput(detections=[det("gong", (280, 180, 360, 300))]))

        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertIn("forward gate", result.reason)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.gong_approach_steps, 0)

    def test_fine_align_turn_correction_consumes_bounded_approach_budget(self) -> None:
        """Turn corrections now count toward the gong approach budget on
        purpose: without this, a jittering detection could keep the robot
        spinning in place forever without ever exhausting the bound."""
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, turn_step_ms=75))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_gong_approach_steps=2),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1)
        machine.state = TaskState.FINE_ALIGN

        result = machine.step(StateStepInput(detections=[det("gong", (610, 170, 638, 290))]))

        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertEqual(result.motion.action, MotionAction.TURN_RIGHT)
        self.assertEqual(machine.context.gong_approach_steps, 1)

        result = machine.step(StateStepInput(detections=[det("gong", (610, 170, 638, 290))]))
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertIn("bounded steps", result.reason)

    def test_fine_align_long_loss_preserves_qr_confirmation_for_reacquire(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_target_lost_frames=0),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1, (40.0, 240.0))
        machine.state = TaskState.FINE_ALIGN

        result = machine.step(StateStepInput(detections=[]))

        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertTrue(machine.context.qr_confirmed)
        self.assertEqual(machine.context.confirmed_gong_id, 1)
        self.assertEqual(machine.context.gong_candidate_anchor, (40.0, 240.0))
        self.assertEqual(machine.context.confirmed_gong_anchor, (40.0, 240.0))
        self.assertTrue(machine.context.ready_to_attack)

    def test_search_gong_reacquires_confirmed_target_without_rescanning_qr(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(1, "chop", "pk")
        machine.context.confirm_qr(1, (150.0, 225.0))
        machine.state = TaskState.SEARCH_GONG

        result = machine.step(
            StateStepInput(
                detections=[
                    det("gong", (95, 150, 215, 300)),
                    det("qrcode", (130, 205, 170, 245)),
                ],
            )
        )

        self.assertEqual(result.state, TaskState.FINE_ALIGN)
        self.assertNotEqual(result.state, TaskState.SCAN_QR)
        self.assertEqual(result.motion.target_cls, "gong")
        self.assertEqual(machine.context.confirmed_gong_anchor, (155.0, 225.0))

    def test_gong_search_stops_after_bounded_attempts(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_gong_search_steps=2),
        )
        machine.state = TaskState.SEARCH_GONG
        self.assertEqual(machine.step(StateStepInput()).command, "cw300")
        self.assertEqual(machine.step(StateStepInput()).command, "cw300")

        result = machine.step(StateStepInput())
        self.assertEqual(result.state, TaskState.ERROR)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.last_error, "gong not found within bounded search")

    def test_gong_search_limit_treats_center_qrcode_as_valid_target(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=300))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_gong_search_steps=1),
        )
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SEARCH_GONG
        machine.context.gong_search_steps = 1

        result = machine.step(StateStepInput(detections=[det("qrcode", (280, 190, 360, 270))]))

        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.command, "st")
        self.assertIsNone(machine.context.last_error)

    def test_gong_approach_tolerates_short_detection_loss(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(search_step_ms=120))
        machine = CombatStateMachine(
            robot,
            motion,
            context=TaskContext(max_target_lost_frames=2, max_gong_approach_steps=10),
        )
        machine.state = TaskState.APPROACH_GONG
        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.command, "st")
        self.assertIn("hold", result.reason)
        self.assertEqual(machine.context.gong_lost_frames, 1)

        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.command, "st")
        self.assertEqual(machine.context.gong_lost_frames, 2)

        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertEqual(machine.context.gong_lost_frames, 3)

    def test_search_gong_uses_centered_qrcode_as_approach_target(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.state = TaskState.SEARCH_GONG
        result = machine.step(
            StateStepInput(
                detections=[det("gong", (40, 130, 180, 260)), det("qrcode", (280, 180, 360, 260))],
            )
        )
        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertEqual(result.command, "st")

    def test_approach_gong_can_enter_qr_scan_when_qrcode_is_large_enough(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.context.update_gong_candidate_anchor((320.0, 220.0))
        machine.state = TaskState.APPROACH_GONG
        result = machine.step(
            StateStepInput(
                detections=[det("qrcode", (260, 150, 380, 290))],
            )
        )
        self.assertEqual(result.state, TaskState.SCAN_QR)
        self.assertEqual(result.command, "st")

    def test_search_gong_ignores_edge_qrcodes_before_gong_lock(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.state = TaskState.SEARCH_GONG
        detections = [
            det("gong", (70, 150, 190, 300)),
            det("gong", (430, 150, 550, 300)),
            det("qrcode", (30, 190, 70, 230)),
            det("qrcode", (570, 190, 610, 230)),
        ]

        first = machine.step(StateStepInput(detections=detections))
        second = machine.step(StateStepInput(detections=detections))

        self.assertEqual(first.state, TaskState.SEARCH_GONG)
        self.assertEqual(first.motion.target_cls, "gong")
        self.assertEqual(machine.context.gong_candidate_anchor, (130.0, 225.0))
        self.assertEqual(second.state, TaskState.APPROACH_GONG)
        self.assertEqual(first.command, "st")

    def test_search_gong_filters_excluded_wrong_target_anchor(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.context.exclude_gong_anchor((130.0, 225.0))
        machine.state = TaskState.SEARCH_GONG
        detections = [
            det("gong", (70, 150, 190, 300)),
            det("qrcode", (110, 195, 150, 235)),
            det("gong", (430, 150, 550, 300)),
        ]

        result = machine.step(StateStepInput(detections=detections))

        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertEqual(result.motion.target_cls, "gong")
        self.assertEqual(machine.context.gong_candidate_anchor, (490.0, 225.0))

    def test_candidate_gong_tracking_is_not_killed_by_old_exclusion_anchor(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, gong_stop_area=36000))
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(1, "chop", "pk")
        machine.context.exclude_gong_anchor((261.0, 255.0))
        machine.context.update_gong_candidate_anchor((534.0, 257.0))
        machine.state = TaskState.APPROACH_GONG

        result = machine.step(StateStepInput(detections=[det("gong", (386, 185, 529, 328))]))

        self.assertEqual(result.state, TaskState.APPROACH_GONG)
        self.assertNotIn("temporarily lost", result.reason)
        self.assertEqual(machine.context.gong_lost_frames, 0)

    def test_qr_retry_exhausted_keeps_candidate_anchor_for_more_scanning(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.context.update_gong_candidate_anchor((490.0, 225.0))
        machine.state = TaskState.SCAN_QR

        result = machine.step(
            StateStepInput(
                detections=[det("gong", (430, 150, 550, 300))],
                qr_result=QRResult(QR_RETRY_EXHAUSTED, None, False),
            )
        )

        self.assertEqual(result.state, TaskState.SCAN_QR)
        self.assertTrue(result.command.startswith("cw"))
        self.assertIsNone(machine.context.pending_qr_reject_turn_command)
        self.assertEqual(machine.context.excluded_gong_anchors, [])
        self.assertEqual(machine.context.gong_candidate_anchor, (490.0, 225.0))

    def test_search_gong_clears_stale_unconfirmed_candidate_anchor(self) -> None:
        robot, machine = self.make_machine()
        machine.context.set_task(2, "thrust", "cj")
        machine.state = TaskState.SEARCH_GONG

        machine.step(StateStepInput(detections=[det("gong", (0, 190, 60, 310))]))
        self.assertIsNotNone(machine.context.gong_candidate_anchor)

        for _ in range(3):
            machine.step(StateStepInput(detections=[]))

        self.assertIsNone(machine.context.gong_candidate_anchor)
        self.assertEqual(machine.state, TaskState.SEARCH_GONG)

    def test_full_dry_path_requires_hit_to_succeed(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(max_attack_attempts=3, label_ocr_defer_frames=0)
        steps = [
            StateStepInput(),
            # search_pillar: two consecutive detections confirm the pillar.
            StateStepInput(detections=[det("pillar", (280, 120, 360, 350))]),
            StateStepInput(detections=[det("pillar", (280, 120, 360, 350))]),
            StateStepInput(detections=[det("pillar", (230, 80, 410, 360))]),
            StateStepInput(detections=[det("pillar", (260, 80, 380, 360)), det("label", (280, 150, 360, 230))]),
            StateStepInput(detections=[det("label", (280, 150, 360, 230))]),
            StateStepInput(ocr_task=parse_label_text("位置1 劈砍")),
            StateStepInput(),
            # search_gong: two consecutive detections confirm the gong.
            StateStepInput(detections=[det("gong", (280, 140, 360, 300))]),
            StateStepInput(detections=[det("gong", (280, 140, 360, 300))]),
            StateStepInput(detections=[det("gong", (220, 100, 420, 340))]),
            StateStepInput(qr_result=QRResult("GONG1", 1, True)),
            # fine_align: attack gate needs two stable aligned frames.
            StateStepInput(detections=[det("gong", (220, 100, 420, 340))]),
            StateStepInput(detections=[det("gong", (220, 100, 420, 340))]),
            StateStepInput(),
        ]
        for item in steps:
            machine.step(item)
        self.assertEqual(machine.state, TaskState.HIT_JUDGE)
        self.assertIn("pk", [record.command for record in robot.history])

        machine.step(StateStepInput(hit=False))
        self.assertEqual(machine.state, TaskState.RETRY_ADJUST)
        self.assertNotEqual(machine.state, TaskState.SUCCESS)

        machine.state = TaskState.HIT_JUDGE
        machine.step(StateStepInput(hit=True))
        self.assertEqual(machine.state, TaskState.SUCCESS)

    def test_hit_judge_waits_after_attack_command(self) -> None:
        robot, machine = self.make_machine()
        machine.context = TaskContext(
            target_gong_id=1,
            action_key="chop",
            action_command="pk",
            qr_confirmed=True,
            confirmed_gong_id=1,
            hit_judge_delay_frames=2,
        )
        machine.state = TaskState.EXECUTE_ATTACK
        result = machine.step(StateStepInput())
        self.assertEqual(result.state, TaskState.HIT_JUDGE)
        self.assertEqual(result.command, "pk")

        result = machine.step(StateStepInput(hit=True))
        self.assertEqual(result.state, TaskState.HIT_JUDGE)
        self.assertEqual(machine.context.hit_judge_wait_remaining, 1)

        result = machine.step(StateStepInput(hit=True))
        self.assertEqual(result.state, TaskState.HIT_JUDGE)
        self.assertEqual(machine.context.hit_judge_wait_remaining, 0)

        result = machine.step(StateStepInput(hit=True))
        self.assertEqual(result.state, TaskState.SUCCESS)
        self.assertEqual(robot.history[-1].command, "st")


if __name__ == "__main__":
    unittest.main()
