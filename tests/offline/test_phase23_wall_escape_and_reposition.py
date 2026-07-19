"""Tests for the 2026-07-06 expert fixes.

Covers: the turn-out wall escape maneuver and its blind-backward budget,
stale-wall invalidation after commanded rotation, the QR blind commit's
soft-wall exemption, the same-gong repeated-rejection reposition leg, and
the max-channel OCR crop variants for yellow/green pillars.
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
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=640, frame_h=480)


def wall_obs(cm: float, age: int = 0) -> DistanceObservation:
    return DistanceObservation(
        estimates={"wall_distance_cm": cm},
        primary_distance_type="wall_distance_cm",
        primary_distance_cm=cm,
        age_frames=age,
    )


def make_motion(**overrides) -> tuple[SerialComm, MotionPrimitives]:
    robot = SerialComm(SerialConfig(dry_run=True))
    kwargs = dict(
        center_deadband_px=40,
        wall_safety_enabled=False,
        wall_soft_limit_enabled=True,
        wall_soft_slow_distance_cm=55.0,
        wall_soft_escape_distance_cm=38.0,
        wall_escape_step_ms=180,
    )
    kwargs.update(overrides)
    return robot, MotionPrimitives(robot, VisualServoConfig(**kwargs))


ESCAPE_ON = dict(
    wall_escape_turn_out_enabled=True,
    wall_escape_blind_backward_budget_ms=400,
    wall_escape_turn_out_ms=700,
    wall_escape_turn_out_forward_ms=400,
    calibrated_forward_enabled=True,
    calibrated_forward_angle=347,
    calibrated_forward_speed=50,
    calibrated_forward_turn=-40,
)


class LegacyEscapeUnchangedTests(unittest.TestCase):
    def test_disabled_turn_out_keeps_single_backward_and_reason(self) -> None:
        robot, motion = make_motion()
        decision = motion.search_step("left", distance=wall_obs(30.0))
        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertEqual(decision.command, "bw180")
        self.assertEqual(decision.reason, "wall safety/soft escape backward during search")

    def test_disabled_turn_out_keeps_boundary_guard_bw300(self) -> None:
        robot, motion = make_motion(
            gong_commit_enabled=True,
            qr_view_wall_escape_distance_cm=38.0,
        )
        edge_gong = det("gong", (580, 60, 639, 440))
        decision = motion.approach_until_area(edge_gong, distance=wall_obs(40.0))
        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertEqual(decision.command, "bw300")
        self.assertIn("boundary guard", decision.reason)


class TurnOutEscapeTests(unittest.TestCase):
    def test_escape_spends_budget_then_turns_out_then_drives_calibrated(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        near = wall_obs(30.0)

        first = motion.search_step("left", distance=near)
        self.assertEqual(first.action, MotionAction.BACKWARD)
        self.assertEqual(first.command, "bw180")
        self.assertIn("blind backward budget", first.reason)

        second = motion.search_step("left", distance=near)
        self.assertEqual(second.command, "bw180")

        # 360/400 ms spent: the next escape cannot afford another 180 ms
        # blind step and must rotate out instead of backing further.
        third = motion.search_step("left", distance=near)
        self.assertIn(third.action, {MotionAction.TURN_LEFT, MotionAction.TURN_RIGHT})
        self.assertIn(third.command, {"cc700", "cw700"})
        self.assertIn("turn out", third.reason)

        # Heading changed ~90 deg: the stale front-wall estimate is dropped,
        # and the owed drive-out leg fires even with no distance observation.
        fourth = motion.search_step("left", distance=None)
        self.assertEqual(fourth.action, MotionAction.FORWARD)
        self.assertTrue(fourth.command.startswith("mv347,50,-40,"), fourth.command)
        self.assertIn("drive out", fourth.reason)

        # Escape complete: normal behavior resumes.
        fifth = motion.search_step("left", distance=None)
        self.assertEqual(fifth.action, MotionAction.SEARCH)

    def test_turn_out_invalidates_stale_wall_estimate(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON, wall_stale_fallback_enabled=True)
        near = wall_obs(30.0)
        motion.search_step("left", distance=near)
        motion.search_step("left", distance=near)
        turn = motion.search_step("left", distance=near)
        self.assertIn("turn out", turn.reason)
        # Without the invalidation, the 30 cm stale estimate would keep the
        # escape tripping forever; instead wall is unknown after the turn.
        self.assertIsNone(motion._wall_cm(None))

    def test_forward_travel_refills_blind_budget(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        near = wall_obs(30.0)
        motion.search_step("left", distance=near)
        motion.search_step("left", distance=near)
        self.assertEqual(motion._blind_backward_ms_since_wall_obs, 360)
        # A fresh FRONT wall observation must NOT refill the budget: seeing
        # the front wall says nothing about the unmeasured rear clearance.
        motion.search_step("left", distance=wall_obs(80.0))
        self.assertEqual(motion._blind_backward_ms_since_wall_obs, 360)
        # Forward travel does: the counter tracks net rearward displacement.
        motion.commit_straight(300, distance=wall_obs(80.0))
        self.assertEqual(motion._blind_backward_ms_since_wall_obs, 60)

    def test_corner_case_still_tripped_after_turn_out_turns_again(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        near = wall_obs(30.0)
        motion.search_step("left", distance=near)
        motion.search_step("left", distance=near)
        motion.search_step("left", distance=near)  # turn out
        # A fresh observation on the new heading still reads 30 cm (corner):
        # rotate again instead of driving into the second wall.
        decision = motion.search_step("left", distance=wall_obs(30.0))
        self.assertIn(decision.action, {MotionAction.TURN_LEFT, MotionAction.TURN_RIGHT})
        self.assertIn("turn out", decision.reason)

    def test_turn_out_direction_moves_away_from_target_side(self) -> None:
        # Pillar targets keep the budgeted escape (a pillar approach can
        # have a wall at its back); gong/qrcode targets are wall-mounted and
        # use the unclamped rear-clear backward instead (tested below).
        zero_budget = {**ESCAPE_ON, "wall_escape_blind_backward_budget_ms": 0, "pillar_stop_area": 1_000_000}
        robot, motion = make_motion(**zero_budget)
        left_pillar = det("pillar", (40, 180, 160, 300))
        decision = motion.approach_until_area(left_pillar, distance=wall_obs(30.0))
        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        right_pillar = det("pillar", (480, 180, 600, 300))
        robot2, motion2 = make_motion(**zero_budget)
        decision2 = motion2.approach_until_area(right_pillar, distance=wall_obs(30.0))
        self.assertEqual(decision2.action, MotionAction.TURN_LEFT)

    def test_wall_mounted_targets_back_off_without_turn_out(self) -> None:
        """Facing a wall-mounted gong the tail points at the field interior:
        the escape must stay a plain backward even with the budget spent, so
        the frontal viewpoint is never abandoned by a 90 deg turn-out."""
        zero_budget = {**ESCAPE_ON, "wall_escape_blind_backward_budget_ms": 0}
        robot, motion = make_motion(**zero_budget)
        gong = det("gong", (280, 180, 360, 300))
        decision = motion.approach_until_area(gong, distance=wall_obs(30.0))
        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertIn("rear toward field interior", decision.reason)
        # QR view guard likewise never turns out.
        robot2, motion2 = make_motion(**zero_budget, qr_view_wall_escape_distance_cm=38.0)
        qr = det("qrcode", (300, 200, 340, 260))
        view = motion2.qr_view_adjust(qr, distance=wall_obs(30.0))
        self.assertEqual(view.action, MotionAction.BACKWARD)
        self.assertIn("rear toward field interior", view.reason)


class BoundedBackwardTests(unittest.TestCase):
    def test_bounded_backward_clamps_to_remaining_budget(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        record = motion.bounded_backward(550)
        self.assertEqual(record.command, "bw400")
        # Budget exhausted: a further backoff degrades to a stop.
        record2 = motion.bounded_backward(550)
        self.assertEqual(record2.command, "st")

    def test_bounded_backward_unclamped_when_disabled(self) -> None:
        robot, motion = make_motion()
        record = motion.bounded_backward(550)
        self.assertEqual(record.command, "bw550")

    def test_guaranteed_clear_backoff_is_not_clamped_but_accounted(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        record = motion.bounded_backward(260, guaranteed_clear=True)
        self.assertEqual(record.command, "bw260")
        self.assertEqual(motion._blind_backward_ms_since_wall_obs, 260)


class StaleWallRotationTests(unittest.TestCase):
    def test_stale_wall_dropped_after_commanded_rotation(self) -> None:
        robot, motion = make_motion(
            wall_stale_fallback_enabled=True,
            wall_stale_max_age_frames=30,
            wall_stale_max_turn_deg=60.0,
            ninety_turn_equivalent_ms=700,
            search_step_ms=300,
        )
        # Seed a fresh wall observation at a safe distance.
        self.assertEqual(motion._wall_cm(wall_obs(50.0)), 50.0)
        # Stale fallback still returns it before any rotation.
        self.assertEqual(motion._wall_cm(None), 50.0)
        # ~38.6 deg per 300 ms search step: two steps exceed the 60 deg cap.
        motion.search_step("left", distance=None)
        motion.search_step("left", distance=None)
        self.assertIsNone(motion._wall_cm(None))

    def test_external_rotation_hook_counts_toward_the_cap(self) -> None:
        robot, motion = make_motion(
            wall_stale_fallback_enabled=True,
            wall_stale_max_turn_deg=60.0,
        )
        self.assertEqual(motion._wall_cm(wall_obs(50.0)), 50.0)
        motion.note_external_rotation(90.0)
        self.assertIsNone(motion._wall_cm(None))


class CommitSoftWallExemptionTests(unittest.TestCase):
    def test_commit_straight_soft_escape_replaces_commit_by_default(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        decision = motion.commit_straight(600, distance=wall_obs(30.0))
        self.assertNotEqual(decision.action, MotionAction.FORWARD)

    def test_commit_straight_ignore_wall_soft_drives_through(self) -> None:
        robot, motion = make_motion(**ESCAPE_ON)
        decision = motion.commit_straight(600, distance=wall_obs(30.0), ignore_wall_soft=True)
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertTrue(decision.command.startswith("mv347,50,-40,600"), decision.command)


class RepeatRejectRepositionTests(unittest.TestCase):
    def _machine(self) -> CombatStateMachine:
        robot = SerialComm(SerialConfig(dry_run=True))
        config = VisualServoConfig(
            center_deadband_px=40,
            wall_safety_enabled=False,
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            wall_escape_turn_out_enabled=True,
            wall_escape_blind_backward_budget_ms=2000,
            calibrated_forward_enabled=True,
            calibrated_forward_angle=347,
            calibrated_forward_speed=50,
            calibrated_forward_turn=-40,
            qr_mismatch_backoff_ms=550,
        )
        motion = MotionPrimitives(robot, config)
        context = TaskContext(
            qr_reject_reposition_after_rejects=2,
            qr_reject_reposition_forward_ms=500,
        )
        return CombatStateMachine(robot, motion, context=context)

    def _reject_once(self, machine: CombatStateMachine) -> None:
        machine.context.confirmed_gong_id = 1
        data = StateStepInput(detections=[det("gong", (280, 180, 360, 300))])
        machine._reject_current_gong_and_turn_away(data)

    def test_first_rejection_backs_off_without_reposition(self) -> None:
        machine = self._machine()
        self._reject_once(machine)
        self.assertEqual(machine.context.pending_qr_reject_forward_ms, 0)
        self.assertIsNotNone(machine.context.pending_qr_reject_turn_command)

    def test_second_rejection_of_same_gong_schedules_reposition_drive(self) -> None:
        machine = self._machine()
        self._reject_once(machine)
        self._reject_once(machine)
        self.assertEqual(machine.context.same_gong_reject_count, 2)
        self.assertEqual(machine.context.pending_qr_reject_forward_ms, 500)

        # SEARCH_GONG consumes: first the pending 90-deg turn ...
        machine.state = TaskState.SEARCH_GONG
        result = machine.step(StateStepInput(detections=[]))
        self.assertIn("turn away after backoff", result.reason)
        self.assertIn(result.command, {"s90", "n90"})
        # ... then the calibrated reposition drive to a new vantage.
        result2 = machine.step(StateStepInput(detections=[]))
        self.assertIn("reposition drive", result2.reason)
        self.assertTrue(result2.command.startswith("mv347,50,-40,500"), result2.command)
        self.assertEqual(machine.context.pending_qr_reject_forward_ms, 0)

    def test_mismatch_backoff_goes_through_blind_budget(self) -> None:
        machine = self._machine()
        machine.motion.config = machine.motion.config  # no-op, readability
        machine.context.confirmed_gong_id = 1
        data = StateStepInput(detections=[det("gong", (280, 180, 360, 300))])
        record = machine._reject_current_gong_and_turn_away(data)
        self.assertEqual(record.command, "bw550")
        self.assertEqual(machine.motion._blind_backward_ms_since_wall_obs, 550)


class ColoredPillarOcrVariantTests(unittest.TestCase):
    def _synthetic_label_on_pillar(self, pillar_bgr):
        import numpy as np

        crop = np.zeros((60, 120, 3), dtype=np.uint8)
        crop[:, :] = pillar_bgr  # pillar-colored padding ring
        crop[10:50, 20:100] = (235, 235, 235)  # white paper
        crop[24:36, 34:86] = (10, 10, 10)  # black text strokes
        return crop

    def test_value_variant_erases_yellow_pillar_ring(self) -> None:
        import cv2
        import numpy as np
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        # Dim yellow (BGR): luminance ~ paper level, the failure case.
        crop = self._synthetic_label_on_pillar((40, 200, 210))
        variants = dict(_preprocessed_crop_variants(cv2, crop))
        self.assertIn("value_otsu", variants)
        value = variants["value_otsu"]
        scale = value.shape[0] // crop.shape[0]
        # The pillar ring must binarize white (background), leaving only the
        # text dark: sample the left ring region.
        ring = value[:, : 15 * scale]
        self.assertGreater(float((ring == 255).mean()), 0.95)
        text = value[26 * scale : 34 * scale, 36 * scale : 84 * scale]
        self.assertGreater(float((text == 0).mean()), 0.5)

    def test_value_variant_is_first_and_keeps_legacy_variants(self) -> None:
        import cv2
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        crop = self._synthetic_label_on_pillar((60, 200, 60))  # green pillar
        names = [name for name, _img in _preprocessed_crop_variants(cv2, crop)]
        self.assertEqual(names[0], "value_otsu")
        for legacy in ("otsu", "adaptive", "sharpen"):
            self.assertIn(legacy, names)

    def test_grayscale_input_still_supported(self) -> None:
        import cv2
        import numpy as np
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        gray = np.full((60, 120), 200, dtype=np.uint8)
        names = [name for name, _img in _preprocessed_crop_variants(cv2, gray)]
        self.assertNotIn("value_otsu", names)
        self.assertIn("otsu", names)


if __name__ == "__main__":
    unittest.main()


class BoundedBlindOrbitTests(unittest.TestCase):
    def test_blind_orbit_stops_translating_after_streak_limit(self) -> None:
        robot, motion = make_motion(blind_orbit_max_translation_steps=4)
        for _step in range(4):
            decision = motion.blind_orbit_search(clockwise=True)
            self.assertEqual(decision.action, MotionAction.ORBIT)
            self.assertTrue(decision.command.startswith("mv"), decision.command)
        fifth = motion.blind_orbit_search(clockwise=True)
        self.assertEqual(fifth.action, MotionAction.SEARCH)
        self.assertTrue(fifth.command.startswith("cw"), fifth.command)
        self.assertIn("rotate in place", fifth.reason)
        # Counterclockwise orbits spin the other way.
        robot2, motion2 = make_motion(blind_orbit_max_translation_steps=1)
        motion2.blind_orbit_search(clockwise=False)
        spin = motion2.blind_orbit_search(clockwise=False)
        self.assertTrue(spin.command.startswith("cc"), spin.command)

    def test_pillar_sighting_resets_streak_and_translation_resumes(self) -> None:
        robot, motion = make_motion(blind_orbit_max_translation_steps=2)
        motion.blind_orbit_search(clockwise=True)
        motion.blind_orbit_search(clockwise=True)
        spin = motion.blind_orbit_search(clockwise=True)
        self.assertEqual(spin.action, MotionAction.SEARCH)
        pillar = det("pillar", (280, 140, 360, 340))
        motion.orbit_around_pillar(pillar, clockwise=True)
        resumed = motion.blind_orbit_search(clockwise=True)
        self.assertEqual(resumed.action, MotionAction.ORBIT)
        self.assertTrue(resumed.command.startswith("mv"), resumed.command)

    def test_zero_limit_keeps_legacy_unbounded_translation(self) -> None:
        robot, motion = make_motion()
        for _step in range(15):
            decision = motion.blind_orbit_search(clockwise=True)
            self.assertEqual(decision.action, MotionAction.ORBIT)


class OcrParsingHardeningTests(unittest.TestCase):
    def test_ambiguous_bare_digits_abstain(self) -> None:
        from combat_robot.perception.label_ocr import parse_label_text

        # Board runtime log noise sample: contains BOTH a stray 2 and a
        # stray 1 with no positional context -- the parser must abstain
        # instead of confidently picking whichever digit comes first.
        noisy = "!\n的\n2人\n    的区\n和 陋\n让\n本\n术\n1\n由"
        task = parse_label_text(noisy)
        self.assertIsNone(task.position_id)
        # Contextual digit wins even with other stray digits around.
        task2 = parse_label_text("位置2 噪1声")
        self.assertEqual(task2.position_id, 2)
        task3 = parse_label_text("噪2声 1号")
        self.assertEqual(task3.position_id, 1)
        # A single unambiguous bare digit is still trusted.
        task4 = parse_label_text("嘈杂 1 文本")
        self.assertEqual(task4.position_id, 1)

    def test_numeral_symbol_variants_map_to_positions(self) -> None:
        from combat_robot.perception.label_ocr import parse_label_text

        self.assertEqual(parse_label_text("位置① 劈砍").position_id, 1)
        self.assertEqual(parse_label_text("位置Ⅱ 刺击").position_id, 2)

    def test_action_confusables_recovered(self) -> None:
        from combat_robot.perception.label_ocr import parse_label_text

        self.assertEqual(parse_label_text("位置1 剌击").action_key, "thrust")
        self.assertEqual(parse_label_text("位置2 霹坎").action_key, "chop")

    def test_despeckled_value_variant_survives_pepper_noise(self) -> None:
        import cv2
        import numpy as np
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        rng = np.random.default_rng(7)
        crop = np.zeros((60, 120, 3), dtype=np.uint8)
        crop[:, :] = (40, 200, 210)
        crop[10:50, 20:100] = (235, 235, 235)
        crop[24:36, 34:86] = (10, 10, 10)
        # Pepper noise on the paper region (paper grain / pillar texture).
        ys = rng.integers(11, 22, 60)
        xs = rng.integers(21, 99, 60)
        crop[ys, xs] = (5, 5, 5)
        variants = dict(_preprocessed_crop_variants(cv2, crop))
        value = variants["value_otsu"]
        scale = value.shape[0] // crop.shape[0]
        noise_band = value[12 * scale : 21 * scale, 22 * scale : 98 * scale]
        # CLOSE removes isolated black specks: the band must be nearly all
        # white, while the text strokes remain solid black.
        self.assertGreater(float((noise_band == 255).mean()), 0.97)
        text = value[26 * scale : 34 * scale, 36 * scale : 84 * scale]
        self.assertGreater(float((text == 0).mean()), 0.5)

    def test_psm7_retry_fires_once_on_first_variant(self) -> None:
        import numpy as np
        from combat_robot.perception.label_ocr import TesseractConfig, TesseractLabelOcr

        calls: list[tuple[str, object]] = []

        class FakeOcr(TesseractLabelOcr):
            def read_text(self, image_path, psm=None):  # type: ignore[override]
                calls.append((str(image_path).rsplit("label", 1)[-1], psm))
                # Raw crop and psm-6 passes fail; the psm-7 single-line pass
                # on the first variant recovers the full label.
                if psm == 7:
                    return "位置1 劈砍"
                return "噪声"

        ocr = FakeOcr(TesseractConfig(use_preprocessing=True, debug_dir=None))
        crop = np.zeros((60, 120, 3), dtype=np.uint8)
        crop[:, :] = (40, 200, 210)
        crop[10:50, 20:100] = (235, 235, 235)
        task = ocr.recognize_frame(crop, (10.0, 10.0, 110.0, 50.0))
        self.assertTrue(task.matched)
        self.assertEqual(task.position_id, 1)
        self.assertEqual(task.action_key, "chop")
        psm7_calls = [c for c in calls if c[1] == 7]
        self.assertEqual(len(psm7_calls), 1)
        self.assertIn("value_otsu", psm7_calls[0][0])


class MissionRetryTests(unittest.TestCase):
    def _machine(self, retries: int = 2) -> CombatStateMachine:
        robot = SerialComm(SerialConfig(dry_run=True))
        config = VisualServoConfig(
            calibrated_forward_enabled=True,
            calibrated_forward_angle=347,
            calibrated_forward_speed=50,
            calibrated_forward_turn=-40,
        )
        motion = MotionPrimitives(robot, config)
        context = TaskContext(
            max_pillar_search_steps=2,
            max_mission_retries=retries,
            mission_retry_reposition_forward_ms=500,
            max_qr_view_recovery_steps=3,
        )
        return CombatStateMachine(robot, motion, context=context)

    def test_bounded_search_failure_retries_with_reposition(self) -> None:
        machine = self._machine()
        machine.state = TaskState.SEARCH_PILLAR
        machine.step(StateStepInput(detections=[]))
        machine.step(StateStepInput(detections=[]))
        result = machine.step(StateStepInput(detections=[]))
        self.assertNotEqual(machine.state, TaskState.ERROR)
        self.assertIn("mission retry 1/2", result.reason)
        self.assertTrue(result.command.startswith("mv347,50,-40,500"), result.command)
        self.assertEqual(machine.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(machine.context.pillar_search_steps, 0)

    def test_retries_exhausted_ends_in_error(self) -> None:
        machine = self._machine(retries=1)
        machine.state = TaskState.SEARCH_PILLAR
        for _round in range(2):
            for _step in range(2):
                machine.step(StateStepInput(detections=[]))
            result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.state, TaskState.ERROR)
        self.assertIn("pillar not found", result.reason)

    def test_task_knowledge_survives_retry(self) -> None:
        machine = self._machine()
        machine.context.set_task(2, "chop", "pk")
        machine.state = TaskState.SEARCH_PILLAR
        machine.context.pillar_search_steps = 2
        machine.step(StateStepInput(detections=[]))
        # With the task confirmed, retry resumes at gong search, keeping OCR.
        self.assertEqual(machine.state, TaskState.SEARCH_GONG)
        self.assertEqual(machine.context.target_gong_id, 2)

    def test_qr_view_recovery_is_now_bounded(self) -> None:
        machine = self._machine()
        machine.context.set_task(1, "chop", "pk")
        machine.state = TaskState.SCAN_QR
        gong = det("gong", (280, 180, 360, 300))
        machine.context.qr_view_recovery_steps = 3  # at the limit
        result = machine.step(StateStepInput(detections=[gong]))
        self.assertIn("mission retry", result.reason)
        self.assertNotEqual(machine.state, TaskState.ERROR)
        self.assertEqual(machine.context.qr_view_recovery_steps, 0)

    def test_zero_retries_keeps_legacy_terminal_error(self) -> None:
        machine = self._machine(retries=0)
        machine.state = TaskState.SEARCH_PILLAR
        machine.context.pillar_search_steps = 2
        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.state, TaskState.ERROR)
        self.assertIn("pillar not found", result.reason)


class PoseGuardTests(unittest.TestCase):
    POSE_ON = dict(
        pose_guard_enabled=True,
        pose_guard_focal_px=457.0,
        camera_focal_length_px=689.1,
        orbit_step_ms=900,
        orbit_speed=24,
        orbit_turn=125,
        orbit_left_angle_deg=260,
        orbit_right_angle_deg=100,
        wall_soft_forward_cap_ms=140,
    )

    def _pillar_det(self, h_px: float, cx: float = 320.0) -> Detection:
        half = h_px / 2.0
        return Detection(
            cls="pillar",
            bbox=(cx - 30, 240 - half, cx + 30, 240 + half),
            conf=0.9,
            frame_w=640,
            frame_h=480,
        )

    def test_anchor_range_math_uses_override_focal(self) -> None:
        robot, motion = make_motion(**self.POSE_ON)
        # h=200px at focal 457 with H=370mm -> face range 84.5cm, +23 offset.
        motion._pose_anchor_from_pillar(self._pillar_det(200.0))
        self.assertIsNotNone(motion._pose_rel_cm)
        px, py = motion._pose_rel_cm
        r = (px * px + py * py) ** 0.5
        self.assertAlmostEqual(r, 457.0 * 370.0 / 200.0 / 10.0 + 23.0, delta=0.5)
        margin = motion._pose_wall_margin_cm()
        self.assertIsNotNone(margin)
        # 125 - 107.5 - unc(5+0.05r=10.4) - robot radius: inside the danger band.
        self.assertLess(margin, 0.0)

    def test_clipped_bbox_falls_back_to_width_anchor(self) -> None:
        robot, motion = make_motion(**self.POSE_ON)
        # Vertically clipped (close range): anchors via the 18 cm width.
        v_clipped = Detection(cls="pillar", bbox=(290, 0, 350, 480), conf=0.9, frame_w=640, frame_h=480)
        motion._pose_anchor_from_pillar(v_clipped)
        self.assertIsNotNone(motion._pose_rel_cm)
        px, py = motion._pose_rel_cm
        r = (px * px + py * py) ** 0.5
        self.assertAlmostEqual(r, 457.0 * 180.0 / 60.0 / 10.0 + 23.0, delta=0.5)
        # Clipped in BOTH axes: no anchor at all.
        robot2, motion2 = make_motion(**self.POSE_ON)
        both = Detection(cls="pillar", bbox=(0, 0, 640, 480), conf=0.9, frame_w=640, frame_h=480)
        motion2._pose_anchor_from_pillar(both)
        self.assertIsNone(motion2._pose_rel_cm)
        tiny = Detection(cls="pillar", bbox=(314, 230, 326, 250), conf=0.9, frame_w=640, frame_h=480)
        motion2._pose_anchor_from_pillar(tiny)
        self.assertIsNone(motion2._pose_rel_cm)

    def test_orbit_arc_dead_reckoning_preserves_center_distance(self) -> None:
        robot, motion = make_motion(**self.POSE_ON)
        # The board-measured orbit command family now preserves the radius
        # around the pillar center while changing viewing angle.
        h_px = 457.0 * 370.0 / 440.0  # bbox height for 44cm face range
        motion._pose_anchor_from_pillar(self._pillar_det(h_px))
        px, py = motion._pose_rel_cm
        r0 = (px * px + py * py) ** 0.5
        for _step in range(4):  # 4 x 45 deg = half revolution
            motion._pose_note_orbit_arc(True, 900)
        px, py = motion._pose_rel_cm
        r1 = (px * px + py * py) ** 0.5
        self.assertAlmostEqual(r0, 67.0, delta=0.5)
        self.assertAlmostEqual(r1, r0, delta=0.5)
        # Uncertainty grew with the blind sweep.
        self.assertGreater(motion._pose_unc_cm, 5.0)

    def test_blind_orbit_stops_translating_at_stop_margin(self) -> None:
        robot, motion = make_motion(**self.POSE_ON, wall_soft_limit_enabled=False)
        # Fabricate a pose right at the wall band: r=105 -> margin ~= -6.
        motion._pose_rel_cm = (105.0, 0.0)
        motion._pose_unc_cm = 10.0
        decision = motion.blind_orbit_search(clockwise=True)
        self.assertEqual(decision.action, MotionAction.SEARCH)
        self.assertIn("pose guard", decision.reason)
        self.assertTrue(decision.command.startswith("cw"), decision.command)

    def test_visible_orbit_pulls_ring_inward_at_slow_margin(self) -> None:
        robot, motion = make_motion(**self.POSE_ON, wall_soft_limit_enabled=False)
        # The visible-orbit path re-anchors from the bbox, so the ballooned
        # ring must come from the bbox itself: face range 82cm -> r = 105,
        # unc = 5 + 5.25, margin is inside the slow band.
        pillar = self._pillar_det(457.0 * 370.0 / 820.0)
        decision = motion.orbit_around_pillar(pillar, clockwise=True, allow_recenter=False)
        self.assertEqual(decision.action, MotionAction.ORBIT)
        self.assertIn("pose guard", decision.reason)
        # too_close zone -> inward angle (225 with default zone mapping is
        # overridden by explicit 260/100 config: 260 - 20 = 240), short arc.
        self.assertTrue(decision.command.endswith(",140"), decision.command)

    def test_gong_commit_caps_forward_step_at_pose_guard_slow_margin(self) -> None:
        robot, motion = make_motion(
            **ESCAPE_ON,
            pose_guard_enabled=True,
            pose_guard_field_half_cm=125.0,
            pose_guard_robot_radius_cm=30.0,
            pose_guard_slow_margin_cm=12.0,
            pose_guard_stop_margin_cm=5.0,
            wall_soft_forward_cap_ms=140,
            gong_align_confirm_frames=1,
        )
        motion._pose_rel_cm = (80.0, 0.0)
        motion._pose_unc_cm = 3.0
        gong = det("gong", (290, 180, 350, 300))
        decision = motion.approach_until_area(gong)
        self.assertEqual(decision.action, MotionAction.FORWARD)
        self.assertEqual(decision.command, "mv347,50,-40,140")
        self.assertIn("pose-capped", decision.reason)

    def test_high_uncertainty_disables_the_guard(self) -> None:
        robot, motion = make_motion(**self.POSE_ON)
        motion._pose_rel_cm = (110.0, 0.0)
        motion._pose_unc_cm = 80.0
        self.assertIsNone(motion._pose_wall_margin_cm())

    def test_guard_disabled_by_default(self) -> None:
        robot, motion = make_motion()
        motion._pose_anchor_from_pillar(self._pillar_det(200.0))
        self.assertIsNone(motion._pose_rel_cm)
        self.assertIsNone(motion._pose_wall_margin_cm())


class BoardReadinessHardeningTests(unittest.TestCase):
    """QR decode robustness, SCAN_QR settle frames, OCR perspective deskew."""

    def _oblique_label_crop(self):
        import cv2
        import numpy as np

        # Frontal source: white paper with a black text bar on yellow pillar.
        src = np.zeros((120, 240, 3), dtype=np.uint8)
        src[:, :] = (40, 200, 210)
        src[20:100, 30:210] = (240, 240, 240)
        src[52:68, 55:185] = (10, 10, 10)
        # Oblique view: right edge foreshortened + vertical shear.
        h, w = src.shape[:2]
        quad_src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        quad_dst = np.float32([[0, 8], [w * 0.62, 0], [w * 0.62, h * 0.72], [0, h - 1]])
        matrix = cv2.getPerspectiveTransform(quad_src, quad_dst)
        oblique = cv2.warpPerspective(src, matrix, (w, h), borderValue=(40, 200, 210))
        return oblique

    def test_oblique_label_gets_deskewed_first_variant(self) -> None:
        import cv2
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        variants = _preprocessed_crop_variants(cv2, self._oblique_label_crop())
        names = [name for name, _ in variants]
        self.assertEqual(names[0], "deskew_value_otsu")
        image = variants[0][1]
        h, w = image.shape[:2]
        # Rectified paper restores a wide aspect and a solid black text band
        # around mid-height spanning most of the width.
        self.assertGreater(w / h, 1.4)
        band = image[int(h * 0.38) : int(h * 0.62), int(w * 0.16) : int(w * 0.84)]
        self.assertGreater(float((band == 0).mean()), 0.30)

    def test_frontal_label_skips_deskew(self) -> None:
        import cv2
        import numpy as np
        from combat_robot.perception.label_ocr import _preprocessed_crop_variants

        crop = np.zeros((120, 240, 3), dtype=np.uint8)
        crop[:, :] = (40, 200, 210)
        crop[20:100, 30:210] = (240, 240, 240)
        crop[52:68, 55:185] = (10, 10, 10)
        names = [name for name, _ in _preprocessed_crop_variants(cv2, crop)]
        self.assertNotIn("deskew_value_otsu", names)
        self.assertEqual(names[0], "value_otsu")

    def test_qr_settle_frames_do_not_consume_retry_budget(self) -> None:
        import numpy as np
        from combat_robot.task.perception_bridge import RuntimePerceptionBridge
        from combat_robot.task.state_machine import TaskState

        class NoDecode:
            last_debug: dict = {}

            def scan_frame(self, frame, target=None):
                return []

        bridge = RuntimePerceptionBridge(qr_scanner=NoDecode(), qr_retry_frames=2, qr_settle_frames=1)
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        gong = det("gong", (10, 10, 50, 50))
        # Frame 1: settle -- failure is free (no exhaustion after 2 more).
        out1 = bridge.build_input(TaskState.SCAN_QR, frame, [gong])
        self.assertIsNone(out1.step_input.qr_result)
        out2 = bridge.build_input(TaskState.SCAN_QR, frame, [gong])
        self.assertIsNone(out2.step_input.qr_result)
        out3 = bridge.build_input(TaskState.SCAN_QR, frame, [gong])
        self.assertIsNotNone(out3.step_input.qr_result)
        self.assertEqual(out3.step_input.qr_result.raw_text, "__QR_RETRY_EXHAUSTED__")
        # Leaving and re-entering SCAN_QR re-arms the settle allowance.
        bridge.build_input(TaskState.SEARCH_GONG, frame, [gong])
        out4 = bridge.build_input(TaskState.SCAN_QR, frame, [gong])
        self.assertIsNone(out4.step_input.qr_result)

    def test_pyzbar_absent_keeps_scanner_working(self) -> None:
        from combat_robot.perception import qr_scanner as qs

        self.assertIsNone(qs._PYZBAR)  # not installed in this environment
        self.assertEqual(qs._pyzbar_decode(None), [])
