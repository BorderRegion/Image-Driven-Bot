#!/usr/bin/env python3
"""Tests for the 2026-07-07 round-8 fixes.

1. Mission-complete-after-attack: only two gongs exist, so once the
   QR-confirmed gong has been attacked the mission must terminate. The
   conservative visual hit judge (frame diff) returning False/None must
   never route back to gong search; a silent judge (hit stays None) is
   bounded by a timeout instead of waiting forever.
2. Post-mismatch sibling search extra settle: each search turn step on the
   reject-recovery path schedules ~500 ms of extra decision-frame settle so
   the ~4-5 frame camera pipeline lag drains before the next look.
3. Image-based anti-wall-scrape guard on the gong approach: edge-hug and
   slim-aspect signals from the detection bbox itself (never the jumpy
   front-wall estimate) block forward commits and run bounded strafe-away /
   backoff recoveries.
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
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=1280, frame_h=720)


# ---------------------------------------------------------------------------
# 1. Mission complete after attack
# ---------------------------------------------------------------------------


def make_attack_machine(**ctx_kwargs):
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=45))
    kwargs = dict(max_attack_attempts=3, hit_judge_delay_frames=0)
    kwargs.update(ctx_kwargs)
    context = TaskContext(**kwargs)
    machine = CombatStateMachine(robot, motion, context=context)
    machine.context.set_task(2, "chop", "pk")
    machine.context.qr_confirmed = True
    machine.state = TaskState.HIT_JUDGE
    return robot, machine


class AttackTerminalTests(unittest.TestCase):
    def test_hit_true_still_enters_success(self) -> None:
        robot, machine = make_attack_machine()
        machine.context.attack_attempts = 1
        result = machine.step(StateStepInput(hit=True))
        self.assertEqual(result.state, TaskState.SUCCESS)
        self.assertIn("hit confirmed", result.reason)

    def test_attempts_exhausted_completes_instead_of_researching(self) -> None:
        robot, machine = make_attack_machine(max_mission_retries=2)
        machine.context.attack_attempts = 3
        # Leftover recovery work must not leak past the terminal state.
        machine.context.pending_sibling_strafe_steps = 4
        machine.context.qr_mismatch_suppress_steps = 3
        result = machine.step(StateStepInput(hit=False))
        self.assertEqual(result.state, TaskState.SUCCESS)
        self.assertIn("mission complete", result.reason)
        self.assertEqual(machine.context.pending_sibling_strafe_steps, 0)
        self.assertEqual(machine.context.qr_mismatch_suppress_steps, 0)
        # Terminal state holds: a later frame stays SUCCESS.
        follow = machine.step(StateStepInput())
        self.assertEqual(follow.state, TaskState.SUCCESS)

    def test_hit_false_with_attempts_left_still_retries_in_place(self) -> None:
        robot, machine = make_attack_machine()
        machine.context.attack_attempts = 1
        result = machine.step(StateStepInput(hit=False))
        self.assertEqual(result.state, TaskState.RETRY_ADJUST)

    def test_silent_hit_judge_times_out_to_success(self) -> None:
        robot, machine = make_attack_machine(hit_judge_timeout_frames=3)
        machine.context.attack_attempts = 1
        states = []
        for _ in range(3):
            result = machine.step(StateStepInput(hit=None))
            states.append(result.state)
        self.assertEqual(states[-1], TaskState.SUCCESS)
        self.assertIn("mission complete", result.reason)
        self.assertTrue(all(s == TaskState.HIT_JUDGE for s in states[:-1]), states)

    def test_legacy_behavior_preserved_when_flag_off(self) -> None:
        robot, machine = make_attack_machine(
            attack_complete_is_terminal=False,
            max_mission_retries=1,
            mission_retry_reposition_forward_ms=400,
        )
        machine.context.attack_attempts = 3
        result = machine.step(StateStepInput(hit=False))
        # Old semantics: bounded mission retry back into gong search.
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        self.assertIn("mission retry", result.reason)
        # And a silent judge keeps waiting (no timeout) with the flag off.
        machine.state = TaskState.HIT_JUDGE
        for _ in range(20):
            wait = machine.step(StateStepInput(hit=None))
            self.assertEqual(wait.state, TaskState.HIT_JUDGE)


# ---------------------------------------------------------------------------
# 2. Post-mismatch sibling search extra settle
# ---------------------------------------------------------------------------


def make_search_machine(**ctx_kwargs):
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=45))
    kwargs = dict(qr_mismatch_search_extra_settle_ms=500)
    kwargs.update(ctx_kwargs)
    context = TaskContext(**kwargs)
    machine = CombatStateMachine(robot, motion, context=context)
    machine.context.set_task(2, "chop", "pk")
    machine.state = TaskState.SEARCH_GONG
    return robot, machine


class SiblingSearchSettleTests(unittest.TestCase):
    def test_cooldown_search_step_schedules_extra_settle(self) -> None:
        robot, machine = make_search_machine()
        machine.context.qr_mismatch_suppress_steps = 2
        result = machine.step(StateStepInput(detections=[]))
        self.assertIn("keep searching away", result.reason)
        self.assertEqual(machine.context.pending_extra_settle_ms, 500)
        self.assertEqual(machine.context.consume_extra_settle_ms(), 500)
        self.assertEqual(machine.context.consume_extra_settle_ms(), 0)

    def test_follow_through_search_step_schedules_extra_settle(self) -> None:
        robot, machine = make_search_machine()
        # Set after set_task (which resets the flag) exactly as a QR reject does.
        machine.context.qr_mismatch_follow_search_direction = True
        machine.context.qr_mismatch_search_direction = "right"
        result = machine.step(StateStepInput(detections=[]))
        self.assertIn("follow-through search direction", result.reason)
        self.assertEqual(machine.context.consume_extra_settle_ms(), 500)

    def test_turn_away_command_schedules_extra_settle(self) -> None:
        robot, machine = make_search_machine()
        machine.context.pending_qr_reject_turn_command = "s90"
        result = machine.step(StateStepInput(detections=[]))
        self.assertIn("turn away after backoff", result.reason)
        self.assertEqual(machine.context.consume_extra_settle_ms(), 500)

    def test_disabled_by_default_zero_config(self) -> None:
        robot, machine = make_search_machine(qr_mismatch_search_extra_settle_ms=0)
        machine.context.qr_mismatch_suppress_steps = 2
        machine.step(StateStepInput(detections=[]))
        self.assertEqual(machine.context.consume_extra_settle_ms(), 0)


# ---------------------------------------------------------------------------
# 3. Image-based anti-wall-scrape guard
# ---------------------------------------------------------------------------


def make_motion(**cfg_overrides):
    robot = SerialComm(SerialConfig(dry_run=True))
    kwargs = dict(
        center_deadband_px=45,
        gong_align_deadband_px=60,
        gong_align_confirm_frames=1,
        gong_commit_enabled=True,
        wall_soft_limit_enabled=False,
        wall_escape_turn_out_enabled=False,
        gong_view_guard_enabled=True,
        gong_view_guard_min_area_ratio=0.02,
        gong_view_min_aspect_ratio=0.72,
        gong_view_aspect_confirm_frames=2,
        gong_edge_hug_margin_ratio=0.05,
        gong_edge_hug_confirm_frames=3,
        gong_view_guard_strafe_ms=300,
        gong_view_guard_strafe_speed=16,
        gong_view_guard_backoff_ms=350,
        gong_view_guard_max_actions=8,
        strafe_left_angle=90,
        strafe_right_angle=270,
    )
    kwargs.update(cfg_overrides)
    return robot, MotionPrimitives(robot, VisualServoConfig(**kwargs))


# Frame 1280x720. Hugging the left edge, tall (frontal-ish aspect kept above
# the slim gate so the two signals are tested independently).
HUG_LEFT_GONG = det("gong", (0, 200, 150, 400))       # aspect 0.75, area 30000
# Centered but heavily foreshortened: aspect 0.5.
SLIM_CENTER_GONG = det("gong", (590, 200, 690, 400))  # area 20000
# Far tiny gong: below the 2% area arming ratio.
FAR_GONG = det("gong", (600, 300, 680, 380))          # area 6400 < 18432
# Centered, round, close: normal commit material.
ROUND_CENTER_GONG = det("gong", (540, 160, 740, 360))  # aspect 1.0, area 40000


class GongViewGuardTests(unittest.TestCase):
    def test_edge_hug_strafes_away_from_hugged_edge(self) -> None:
        robot, motion = make_motion()
        decisions = [motion.approach_until_area(HUG_LEFT_GONG, stop_area=10**9) for _ in range(3)]
        # First two frames: hug not yet confirmed -> normal align turn.
        for d in decisions[:2]:
            self.assertIn(d.action, {MotionAction.TURN_LEFT, MotionAction.TURN_RIGHT}, d.reason)
        # Third same-side frame confirms: pure strafe AWAY from the left edge.
        guard = decisions[2]
        self.assertIn("gong view guard", guard.reason)
        self.assertIn("strafe right", guard.reason)
        self.assertTrue(guard.command.startswith("mv270,16,0,300"), guard.command)

    def test_slim_aspect_without_side_backs_off(self) -> None:
        robot, motion = make_motion()
        first = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        # Frame 1: slim not confirmed yet -> centered-confirm stop is fine.
        self.assertNotIn("gong view guard", first.reason)
        second = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("gong view guard", second.reason)
        self.assertIn("open range", second.reason)
        self.assertEqual(second.command, "bw350", second.command)

    def test_far_gong_never_arms_the_guard(self) -> None:
        robot, motion = make_motion()
        for _ in range(6):
            d = motion.approach_until_area(FAR_GONG, stop_area=10**9)
            self.assertNotIn("gong view guard", d.reason)

    def test_stop_area_reached_bypasses_guard(self) -> None:
        robot, motion = make_motion()
        # Prime the slim counter, then reach attack range: the stop must win.
        motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        d = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10000.0)
        self.assertEqual(d.action, MotionAction.STOP)
        self.assertIn("stop area", d.reason)

    def test_guard_budget_degrades_to_hold_not_forward(self) -> None:
        robot, motion = make_motion(gong_view_aspect_confirm_frames=1, gong_view_guard_max_actions=1)
        first = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("gong view guard", first.reason)
        second = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("budget spent", second.reason)
        self.assertEqual(second.action, MotionAction.STOP)

    def test_round_centered_gong_commits_normally(self) -> None:
        robot, motion = make_motion()
        forward = None
        for _ in range(4):
            d = motion.approach_until_area(ROUND_CENTER_GONG, stop_area=10**9)
            self.assertNotIn("gong view guard", d.reason)
            if d.action == MotionAction.FORWARD:
                forward = d
                break
        self.assertIsNotNone(forward, "expected a normal forward commit")

    def test_guard_disabled_falls_back_to_old_behavior(self) -> None:
        robot, motion = make_motion(gong_view_guard_enabled=False)
        for _ in range(4):
            d = motion.approach_until_area(HUG_LEFT_GONG, stop_area=10**9)
            self.assertNotIn("gong view guard", d.reason)

    def test_intermittent_hug_still_confirms_via_gap_tolerance(self) -> None:
        """The real scrape spiral: turn re-centers the gong, the next forward
        drifts it back to the edge. Hug frames are INTERMITTENT; strictly
        consecutive counting would never confirm."""
        robot, motion = make_motion()
        off_center = det("gong", (700, 200, 850, 400))  # off-center, not hugging
        sequence = [HUG_LEFT_GONG, off_center, HUG_LEFT_GONG, off_center, HUG_LEFT_GONG]
        decisions = [motion.approach_until_area(d, stop_area=10**9) for d in sequence]
        for d in decisions[:4]:
            self.assertNotIn("gong view guard", d.reason, d.reason)
        guard = decisions[4]
        self.assertIn("gong view guard", guard.reason)
        self.assertIn("strafe right", guard.reason)

    def test_sustained_gap_clears_hug_count(self) -> None:
        robot, motion = make_motion()
        off_center = det("gong", (700, 200, 850, 400))
        # Two hugs, then a 3-frame non-hug run (> reset gap 2) clears the
        # count; the next hug starts over and must not trigger.
        sequence = [HUG_LEFT_GONG, HUG_LEFT_GONG, off_center, off_center, off_center, HUG_LEFT_GONG]
        for d in sequence:
            decision = motion.approach_until_area(d, stop_area=10**9)
            self.assertNotIn("gong view guard", decision.reason, decision.reason)

    def test_stop_area_flicker_does_not_refresh_action_budget(self) -> None:
        robot, motion = make_motion(gong_view_aspect_confirm_frames=1, gong_view_guard_max_actions=1)
        # Spend the single-action budget.
        first = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("gong view guard", first.reason)
        # One frame at/above stop area (attack-range flicker)...
        motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10000.0)
        # ...must NOT hand back a fresh budget: the next confirmed signal
        # holds instead of acting again.
        again = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("budget spent", again.reason)

    def test_guard_actions_interleave_with_alignment(self) -> None:
        """After any guard action both signal counters reset, so with the
        default confirm_frames >= 2 two guard actions can never fire on
        consecutive frames - a normal align/stop frame is guaranteed in
        between (confirm_frames=1 intentionally opts out of the guarantee)."""
        robot, motion = make_motion()  # confirm_frames=2 (default)
        frame1 = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertNotIn("gong view guard", frame1.reason)
        frame2 = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("gong view guard", frame2.reason)
        frame3 = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertNotIn("gong view guard", frame3.reason, frame3.reason)
        frame4 = motion.approach_until_area(SLIM_CENTER_GONG, stop_area=10**9)
        self.assertIn("gong view guard", frame4.reason)

    def test_target_lost_resets_guard_counters(self) -> None:
        robot, motion = make_motion()
        motion.approach_until_area(HUG_LEFT_GONG, stop_area=10**9)
        motion.approach_until_area(HUG_LEFT_GONG, stop_area=10**9)
        motion.note_gong_target_lost()
        d = motion.approach_until_area(HUG_LEFT_GONG, stop_area=10**9)
        # Counter restarted: no guard action on the first post-loss frame.
        self.assertNotIn("gong view guard", d.reason)


if __name__ == "__main__":
    unittest.main()
