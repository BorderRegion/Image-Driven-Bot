"""Regression tests for the 2026-07-07 board-log oscillation fixes.

Evidence base: boot_acb3dcb4_mono_0000067869_pid_19261/runtime.jsonl
- f69-f77: fine-align offset -13px -> +772px under monotonically escalating
  same-direction corrections (delayed-feedback runaway);
- f93-f96: scene still sweeping ~400px/frame during 4 consecutive `st`
  frames (multi-frame camera pipeline staleness);
- 22x "fine align target temporarily lost, hold" with a large gong plainly
  in frame (180px anchor tolerance vs 300-400px/frame sweeps);
- wall estimate flapping 36 <-> 110 cm between adjacent frames.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from combat_robot.control.motion_primitives import MotionAction, MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.distance_runtime import (
    DistanceObservation,
    RuntimeDistanceConfig,
    RuntimeDistanceEstimator,
)
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.single_state import SingleState, decide_single_state
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=640, frame_h=480)


def gong_at(cx: float, size: float = 80.0) -> Detection:
    half = size / 2.0
    return det("gong", (cx - half, 200 - half, cx + half, 200 + half))


def obs(features: dict | None = None, wall_cm: float | None = None) -> DistanceObservation:
    estimates = {} if wall_cm is None else {"wall_distance_cm": wall_cm}
    return DistanceObservation(estimates=estimates, features=features or {})


def make_motion(**overrides) -> tuple[SerialComm, MotionPrimitives]:
    robot = SerialComm(SerialConfig(dry_run=True))
    kwargs = dict(
        center_deadband_px=40,
        wall_safety_enabled=False,
        gong_commit_enabled=True,
        gong_align_deadband_px=50,
    )
    kwargs.update(overrides)
    return robot, MotionPrimitives(robot, VisualServoConfig(**kwargs))


class AlignStaleHoldTests(unittest.TestCase):
    """Fix: divergence breaker for same-direction non-improving turns."""

    def test_third_same_direction_non_improving_turn_holds(self) -> None:
        _, motion = make_motion(align_stale_hold_after=2)
        d1 = motion.approach_until_area(gong_at(520))
        d2 = motion.approach_until_area(gong_at(560))
        d3 = motion.approach_until_area(gong_at(600))
        self.assertEqual(d1.action, MotionAction.TURN_RIGHT)
        self.assertEqual(d2.action, MotionAction.TURN_RIGHT)
        self.assertEqual(d3.action, MotionAction.STOP)
        self.assertIn("stale frame suspected", d3.reason)
        # The hold resets the streak: alignment resumes on the next frame.
        d4 = motion.approach_until_area(gong_at(600))
        self.assertEqual(d4.action, MotionAction.TURN_RIGHT)

    def test_improving_offsets_never_hold(self) -> None:
        _, motion = make_motion(align_stale_hold_after=2)
        for cx in (600, 540, 480, 420):
            decision = motion.approach_until_area(gong_at(cx))
            self.assertEqual(decision.action, MotionAction.TURN_RIGHT, decision.reason)

    def test_direction_change_resets_streak(self) -> None:
        _, motion = make_motion(align_stale_hold_after=2)
        motion.approach_until_area(gong_at(520))
        motion.approach_until_area(gong_at(560))
        left = motion.approach_until_area(gong_at(120))
        # Direction flipped; the flip-hold logic may ask for confirmation but
        # the STALE hold must not fire (its reason is distinct).
        self.assertNotIn("stale frame suspected", left.reason)

    def test_disabled_keeps_legacy_behavior(self) -> None:
        _, motion = make_motion(align_stale_hold_after=0)
        for cx in (520, 560, 600, 620):
            decision = motion.approach_until_area(gong_at(cx))
            self.assertEqual(decision.action, MotionAction.TURN_RIGHT)


class FineAlignAnchorReseatTests(unittest.TestCase):
    """Fix: single-candidate wide-tolerance anchor re-seat in FINE_ALIGN."""

    def _machine(self, **context_overrides) -> CombatStateMachine:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(
                center_deadband_px=40,
                wall_safety_enabled=False,
                gong_commit_enabled=True,
                gong_align_deadband_px=50,
                align_stale_hold_after=0,
            ),
        )
        context = TaskContext(**context_overrides)
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.FINE_ALIGN
        machine.context.target_gong_id = 1
        machine.context.confirm_qr(1, (100.0, 200.0))
        assert machine.context.qr_confirmed
        return machine

    def test_single_far_candidate_is_reseated_not_lost(self) -> None:
        machine = self._machine()
        # 350px from the anchor: outside the strict 180px tolerance but
        # inside the wide reacquire tolerance (0.85 * 480 = 408px).
        result = machine.step(StateStepInput(detections=[gong_at(450)]))
        self.assertNotIn("temporarily lost", result.reason)
        self.assertIn("anchor re-seated", result.reason)
        self.assertEqual(machine.state, TaskState.FINE_ALIGN)
        # The anchor followed the accepted detection.
        self.assertIsNotNone(machine.context.confirmed_gong_anchor)
        self.assertAlmostEqual(machine.context.confirmed_gong_anchor[0], 450.0, delta=1.0)

    def test_two_candidates_keep_strict_hold(self) -> None:
        machine = self._machine()
        result = machine.step(
            StateStepInput(detections=[gong_at(450), gong_at(620, size=60)])
        )
        self.assertIn("temporarily lost", result.reason)

    def test_beyond_wide_tolerance_still_lost(self) -> None:
        machine = self._machine()
        # 520px from the anchor: outside even the 408px wide tolerance.
        result = machine.step(StateStepInput(detections=[gong_at(620)]))
        self.assertIn("temporarily lost", result.reason)


class FineAlignLostProbeTests(unittest.TestCase):
    """Fix: bounded reacquire turn after the initial stopped holds."""

    def _machine(self, hold_frames: int = 2, probe: bool = True) -> CombatStateMachine:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(
            robot,
            VisualServoConfig(center_deadband_px=40, wall_safety_enabled=False, turn_step_ms=55),
        )
        context = TaskContext(
            max_target_lost_frames=6,
            fine_align_lost_hold_frames=hold_frames,
            fine_align_lost_probe_enabled=probe,
        )
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.FINE_ALIGN
        machine.context.target_gong_id = 1
        machine.context.confirm_qr(1, (520.0, 200.0))
        machine.context.gong_last_offset_px = 200.0
        return machine

    def test_holds_then_probes_toward_last_seen_side(self) -> None:
        machine = self._machine(hold_frames=2)
        r1 = machine.step(StateStepInput(detections=[]))
        r2 = machine.step(StateStepInput(detections=[]))
        self.assertIn("temporarily lost, hold", r1.reason)
        self.assertIn("temporarily lost, hold", r2.reason)
        r3 = machine.step(StateStepInput(detections=[]))
        self.assertIn("bounded reacquire turn", r3.reason)
        self.assertTrue(r3.command.startswith("cw"), r3.command)
        self.assertEqual(machine.state, TaskState.FINE_ALIGN)

    def test_probe_turns_left_for_negative_offset(self) -> None:
        machine = self._machine(hold_frames=0)
        machine.context.gong_last_offset_px = -200.0
        result = machine.step(StateStepInput(detections=[]))
        self.assertIn("bounded reacquire turn", result.reason)
        self.assertTrue(result.command.startswith("cc"), result.command)

    def test_lost_budget_still_falls_back_to_search(self) -> None:
        machine = self._machine(hold_frames=2)
        for _ in range(6):
            machine.step(StateStepInput(detections=[]))
            self.assertEqual(machine.state, TaskState.FINE_ALIGN)
        result = machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.state, TaskState.SEARCH_GONG)
        self.assertIn("resume search", result.reason)

    def test_probe_disabled_keeps_hold_only(self) -> None:
        machine = self._machine(hold_frames=1, probe=False)
        for _ in range(4):
            result = machine.step(StateStepInput(detections=[]))
            self.assertIn("temporarily lost, hold", result.reason)


class WallMedianSmoothingTests(unittest.TestCase):
    """Fix: rolling median over the flapping front-wall estimate."""

    def _estimator(self, window: int = 3) -> RuntimeDistanceEstimator:
        return RuntimeDistanceEstimator(
            RuntimeDistanceConfig(enabled=True, wall_median_window=window)
        )

    def _wall(self, estimator: RuntimeDistanceEstimator, cm: float) -> DistanceObservation:
        return estimator._from_raw(
            {
                "estimates": {"wall_distance_cm": cm},
                "primary_distance_type": "wall_distance_cm",
                "primary_distance_cm": cm,
            },
            frame_index=0,
            estimate_ms=1.0,
        )

    def test_single_frame_spike_is_removed(self) -> None:
        estimator = self._estimator()
        self._wall(estimator, 110.0)
        spike = self._wall(estimator, 36.0)
        recovered = self._wall(estimator, 110.0)
        self.assertEqual(recovered.estimates["wall_distance_cm"], 110.0)
        self.assertEqual(recovered.estimates["wall_distance_cm_raw"], 110.0)
        # The spike frame keeps its raw value available for logging.
        self.assertEqual(spike.estimates["wall_distance_cm_raw"], 36.0)

    def test_sustained_close_readings_pass_through(self) -> None:
        estimator = self._estimator()
        self._wall(estimator, 110.0)
        self._wall(estimator, 36.0)
        third = self._wall(estimator, 35.0)
        self.assertEqual(third.estimates["wall_distance_cm"], 36.0)

    def test_missing_reading_is_not_fabricated(self) -> None:
        estimator = self._estimator()
        self._wall(estimator, 60.0)
        observation = estimator._from_raw(
            {"estimates": {}, "primary_distance_type": None, "primary_distance_cm": None},
            frame_index=1,
            estimate_ms=1.0,
        )
        self.assertNotIn("wall_distance_cm", observation.estimates)

    def test_window_one_disables_smoothing(self) -> None:
        estimator = self._estimator(window=1)
        self._wall(estimator, 110.0)
        second = self._wall(estimator, 36.0)
        self.assertEqual(second.estimates["wall_distance_cm"], 36.0)
        self.assertNotIn("wall_distance_cm_raw", second.estimates)


class WallMountedTargetNearWallTests(unittest.TestCase):
    """Fixes for wall-mounted gong/QR behavior near the black boundary."""

    def test_qrcode_scan_area_wins_over_wall_escape(self) -> None:
        robot, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_escape_distance_cm=38.0,
            qrcode_scan_stop_area_ratio=0.008,
        )
        qrcode = det("qrcode", (285, 185, 355, 255))

        decision = motion.approach_until_area(
            qrcode,
            distance=obs(wall_cm=35.0),
        )

        self.assertEqual(decision.action, MotionAction.STOP)
        self.assertEqual(decision.command, "st")
        self.assertIn("reached stop area before wall escape", decision.reason)

    def test_near_wall_gong_uses_stricter_centering_before_commit(self) -> None:
        _, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            qr_view_wall_escape_distance_cm=38.0,
            gong_align_deadband_px=85.0,
            gong_near_wall_align_deadband_px=45.0,
        )
        gong = det("gong", (340, 160, 420, 240))

        decision = motion.approach_until_area(
            gong,
            distance=obs(wall_cm=40.0),
        )

        self.assertEqual(decision.action, MotionAction.TURN_RIGHT)
        self.assertIn("target right of center", decision.reason)

    def test_qr_view_adjust_backs_off_before_lateral_adjust_near_wall(self) -> None:
        _, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            qr_view_wall_escape_distance_cm=38.0,
        )
        qrcode = det("qrcode", (285, 185, 355, 255))

        decision = motion.qr_view_adjust(
            qrcode,
            clockwise=True,
            distance=obs(wall_cm=40.0),
        )

        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertIn("qr view boundary guard", decision.reason)

    def test_qr_view_floor_line_guard_handles_false_clear_wall_distance(self) -> None:
        _, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            qr_view_wall_escape_distance_cm=38.0,
        )
        qrcode = det("qrcode", (285, 185, 355, 255))

        decision = motion.qr_view_adjust(
            qrcode,
            clockwise=True,
            distance=obs(features={"wall": {"wall_floor_line_y_norm": 0.84}}, wall_cm=110.0),
        )

        self.assertEqual(decision.action, MotionAction.BACKWARD)
        self.assertIn("floor-line guard", decision.reason)

    def test_approach_gong_prefers_scan_ready_qrcode_without_forwarding(self) -> None:
        robot, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_escape_distance_cm=38.0,
            qrcode_scan_stop_area_ratio=0.008,
        )
        gong = det("gong", (230, 130, 430, 330))
        qrcode = det("qrcode", (285, 185, 355, 255))

        decision = decide_single_state(
            SingleState.APPROACH_GONG,
            [gong, qrcode],
            motion,
            distance=obs(wall_cm=40.0),
        )

        self.assertEqual(decision.selected_target, "qrcode")
        self.assertEqual(decision.next_hint, "scan_qr")
        self.assertEqual(decision.motion.action, MotionAction.STOP)
        self.assertEqual(robot.history[-1].command, "st")

    def test_wall_recovery_suppresses_new_gong_candidates_after_backoff(self) -> None:
        robot, motion = make_motion(
            wall_soft_limit_enabled=True,
            wall_soft_slow_distance_cm=55.0,
            wall_soft_escape_distance_cm=38.0,
            qr_view_wall_escape_distance_cm=38.0,
            gong_near_wall_align_deadband_px=45.0,
        )
        context = TaskContext(wall_recovery_search_steps=3)
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.APPROACH_GONG
        context.update_gong_candidate_anchor((320.0, 220.0))
        gong = det("gong", (250, 150, 390, 290))

        first = machine.step(StateStepInput(detections=[gong], distance=obs(wall_cm=40.0)))

        self.assertEqual(machine.state, TaskState.SEARCH_GONG)
        self.assertEqual(first.motion.action, MotionAction.BACKWARD)
        self.assertIn("near-wall recovery", first.reason)
        self.assertGreater(machine.context.wall_recovery_suppress_steps, 0)

        new_gong = det("gong", (480, 150, 600, 270))
        second = machine.step(StateStepInput(detections=[new_gong], distance=obs(wall_cm=70.0)))

        self.assertEqual(machine.state, TaskState.SEARCH_GONG)
        self.assertIn("wall recovery cooldown", second.reason)
        self.assertNotIn("search gong", second.reason)


class LabelRefineFrontalityTests(unittest.TestCase):
    """Fix: below the frontality gate, refine commits a decisive orbit step
    in the current direction instead of tilt-driven micro corrections."""

    def _machine(self, **config_overrides) -> CombatStateMachine:
        robot = SerialComm(SerialConfig(dry_run=True))
        kwargs = dict(
            center_deadband_px=40,
            wall_safety_enabled=False,
            orbit_step_ms=900,
            orbit_full_step_deg=45.0,
            label_refine_orbit_step_ms=240,
            label_refine_tilt_min_deg=3.0,
            label_refine_tilt_min_frontality=0.75,
            label_refine_far_frontality=0.35,
        )
        kwargs.update(config_overrides)
        motion = MotionPrimitives(robot, VisualServoConfig(**kwargs))
        machine = CombatStateMachine(robot, motion, context=TaskContext())
        machine.context.label_orbit_clockwise = True
        return machine

    def _refine(self, machine: CombatStateMachine, features: dict):
        pillar = det("pillar", (280, 120, 380, 400))
        data = StateStepInput(detections=[pillar], distance=obs(features=features))
        return machine._label_view_refinement_motion(pillar, data)

    def test_mid_low_frontality_uses_refine_step_same_direction(self) -> None:
        machine = self._machine()
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.45, "label_text_tilt_deg": 6.0},
        )
        self.assertTrue(decision.command.endswith(",240"), decision.command)
        self.assertTrue(machine.context.label_orbit_clockwise)

    def test_far_frontality_takes_full_orbit_step(self) -> None:
        machine = self._machine()
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.24, "label_text_tilt_deg": 6.0},
        )
        self.assertTrue(decision.command.endswith(",900"), decision.command)

    def test_low_frontality_ignores_tilt_direction_flip(self) -> None:
        machine = self._machine()
        # Tilt sign would ask for a counterclockwise flip; below the
        # frontality gate the current (clockwise) direction is kept and no
        # flip-confirmation stop is emitted.
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.30, "label_text_tilt_deg": -8.0},
        )
        self.assertNotIn("wait one frame to confirm", decision.reason)
        self.assertTrue(machine.context.label_orbit_clockwise)

    def test_near_side_frontality_keeps_current_orbit_direction(self) -> None:
        machine = self._machine()
        # Around 40 deg side view can look plausible enough to score above
        # 0.55, but the tilt sign is still unreliable. It must keep the
        # established orbit direction instead of reversing/refusing a frame.
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.65, "label_text_tilt_deg": -6.0},
        )
        self.assertTrue(decision.command.endswith(",240"), decision.command)
        self.assertNotIn("wait one frame to confirm", decision.reason)
        self.assertTrue(machine.context.label_orbit_clockwise)

    def test_ocr_rejected_tilt_keeps_current_orbit_direction(self) -> None:
        machine = self._machine()
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.85, "label_text_tilt_deg": -12.0},
        )
        self.assertTrue(decision.command.endswith(",240"), decision.command)
        self.assertNotIn("wait one frame to confirm", decision.reason)
        self.assertTrue(machine.context.label_orbit_clockwise)

    def test_good_frontality_keeps_tilt_refinement(self) -> None:
        machine = self._machine()
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.85, "label_text_tilt_deg": 6.0},
        )
        # Tilt-proportional step: 6 deg * (900/45) * 0.55 = 66 -> min 110ms.
        self.assertTrue(decision.command.endswith(",110"), decision.command)

    def test_gate_disabled_restores_legacy_tilt_behavior(self) -> None:
        machine = self._machine(label_refine_tilt_min_frontality=0.0)
        decision = self._refine(
            machine,
            {"label_frontality_score": 0.30, "label_text_tilt_deg": 6.0},
        )
        self.assertTrue(decision.command.endswith(",110"), decision.command)


if __name__ == "__main__":
    unittest.main()
