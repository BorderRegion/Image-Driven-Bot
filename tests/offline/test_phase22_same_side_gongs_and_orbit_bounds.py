#!/usr/bin/env python3
"""Tests for the 2026-07-06 fixes: same-side gongs (sibling switch, sector
starvation bypass, repeat-reject escalation) and bounded orbit/OCR loops
(glimpse-proof total budget, forced OCR after gate starvation, bounded OCR
recovery steps; recovery direction policy updated 2026-07-07 to be
frontality-aware and direction-consistent, see
test_phase26_ocr_recovery_frontality)."""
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
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.context import TaskContext
from combat_robot.task.state_machine import (
    CombatStateMachine,
    StateStepInput,
    TaskState,
    _detections_for_gong_search,
)


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=1280, frame_h=720)


class SiblingGongSwitchTests(unittest.TestCase):
    def make_machine(self):
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=45))
        machine = CombatStateMachine(robot, motion)
        machine.context.set_task(2, "chop", "pk")
        machine.state = TaskState.SCAN_QR
        return robot, machine

    def test_mismatch_with_visible_sibling_switches_candidate_directly(self) -> None:
        robot, machine = self.make_machine()
        machine.context.update_gong_candidate_anchor((400.0, 300.0))
        wrong_gong = det("gong", (300, 200, 500, 400))
        sibling = det("gong", (760, 210, 960, 410))
        result = machine.step(
            StateStepInput(
                detections=[wrong_gong, sibling],
                qr_result=QRResult("GONG1", 1, True),
            )
        )
        self.assertIn("sibling gong visible", result.reason)
        self.assertEqual(result.state, TaskState.SEARCH_GONG)
        # Candidate anchor now binds the sibling; no turn-away scheduled.
        self.assertIsNone(machine.context.pending_qr_reject_turn_command)
        self.assertEqual(machine.context.qr_mismatch_suppress_steps, 0)
        anchor = machine.context.gong_candidate_anchor
        self.assertIsNotNone(anchor)
        self.assertGreater(anchor[0], 700.0)
        # 2026-07-07 same-wall fix: the robot is at QR-scan range, so the
        # switch first backs off the gong wall instead of turning into an
        # almost wall-parallel approach that clipped the wall on the board.
        self.assertIn("back off gong wall", result.reason)
        self.assertTrue((result.command or "").startswith("bw"))
        # Off-center sibling: wall-facing strafe steps toward it.
        strafe = machine.step(StateStepInput(detections=[sibling]))
        self.assertEqual(strafe.state, TaskState.SEARCH_GONG)
        self.assertIn("strafe right", strafe.reason)
        # Once the sibling is roughly centered the normal lock takes over
        # (confirm frames pre-credited to 1 remaining sighting).
        centered_sibling = det("gong", (560, 210, 760, 410))
        follow = machine.step(StateStepInput(detections=[centered_sibling]))
        self.assertEqual(follow.state, TaskState.APPROACH_GONG)

    def test_mismatch_without_sibling_falls_back_to_turn_away(self) -> None:
        robot, machine = self.make_machine()
        machine.context.update_gong_candidate_anchor((400.0, 300.0))
        wrong_gong = det("gong", (300, 200, 500, 400))
        result = machine.step(
            StateStepInput(detections=[wrong_gong], qr_result=QRResult("GONG1", 1, True))
        )
        self.assertIn("turn away", result.reason)
        self.assertIsNotNone(machine.context.pending_qr_reject_turn_command)

    def test_repeat_reject_of_same_gong_escalates_cooldown(self) -> None:
        robot, machine = self.make_machine()
        machine.context.update_gong_candidate_anchor((400.0, 300.0))
        machine.step(StateStepInput(detections=[], qr_result=QRResult("GONG1", 1, True)))
        first_suppress = machine.context.qr_mismatch_suppress_steps
        # Re-lock and reject the same gong again.
        machine.state = TaskState.SCAN_QR
        machine.context.update_gong_candidate_anchor((420.0, 300.0))
        machine.context.qr_mismatch_suppress_steps = 0
        machine.step(StateStepInput(detections=[], qr_result=QRResult("GONG1", 1, True)))
        second_suppress = machine.context.qr_mismatch_suppress_steps
        self.assertGreater(second_suppress, first_suppress)


class SectorStarvationTests(unittest.TestCase):
    def test_sector_becomes_preference_after_starvation(self) -> None:
        context = TaskContext(wrong_gong_sector_deg=30.0, wrong_gong_sector_bypass_after_steps=3)
        context.record_wrong_gong_heading()  # heading 0
        # Two gongs both inside the sector (offsets ~ -8deg and +12deg).
        gong_a = det("gong", (380, 200, 580, 400))   # cx=480, offset -160px ~ -8deg
        gong_b = det("gong", (780, 200, 980, 400))   # cx=880, offset +240px ~ +12deg
        for _ in range(2):
            out = _detections_for_gong_search([gong_a, gong_b], context, 45.0)
            self.assertEqual([d for d in out if d.cls == "gong"], [])
        # Third starved step reaches the bypass threshold: the suspect
        # farthest in bearing from the rejected heading is returned.
        out = _detections_for_gong_search([gong_a, gong_b], context, 45.0)
        gongs = [d for d in out if d.cls == "gong"]
        self.assertEqual(len(gongs), 1)
        self.assertEqual(gongs[0].center[0], gong_b.center[0])

    def test_starvation_counter_resets_when_clean_candidate_exists(self) -> None:
        context = TaskContext(wrong_gong_sector_deg=10.0, wrong_gong_sector_bypass_after_steps=3)
        context.record_wrong_gong_heading()
        inside = det("gong", (560, 200, 720, 400))   # ~0 deg, inside sector
        outside = det("gong", (1080, 200, 1240, 400))  # ~+26 deg, outside
        _detections_for_gong_search([inside], context, 45.0)
        self.assertEqual(context.sector_starved_steps, 1)
        out = _detections_for_gong_search([inside, outside], context, 45.0)
        self.assertEqual(context.sector_starved_steps, 0)
        self.assertTrue(any(d.cls == "gong" for d in out))

    def test_candidate_anchor_binding_bypasses_sector(self) -> None:
        context = TaskContext(wrong_gong_sector_deg=30.0)
        context.record_wrong_gong_heading()
        context.update_gong_candidate_anchor((880.0, 300.0))
        gong_b = det("gong", (780, 200, 980, 400))
        out = _detections_for_gong_search([gong_b], context, 45.0)
        self.assertTrue(any(d.cls == "gong" for d in out))


class BoundedOrbitLoopTests(unittest.TestCase):
    def make_machine(self, **ctx_kwargs):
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
                wall_soft_limit_enabled=False,
                label_min_conf=0.5,
            ),
        )
        context = TaskContext(label_ocr_defer_frames=0, **ctx_kwargs)
        machine = CombatStateMachine(robot, motion, context=context)
        machine.state = TaskState.CIRCLE_SEARCH_LABEL
        return robot, machine

    def test_total_orbit_budget_survives_label_glimpses(self) -> None:
        """Per-leg budget resets on sightings; the total budget must not."""
        robot, machine = self.make_machine(
            max_label_orbit_total_steps=6,
            max_label_orbit_recoveries=1,
            max_label_orbit_steps=100,
        )
        pillar = det("pillar", (560, 260, 720, 560))
        reasons = []
        recovered = False
        for _ in range(10):
            result = machine.step(StateStepInput(detections=[pillar]))
            reasons.append(result.reason)
            if "recovery" in result.reason:
                recovered = True
                break
            # Simulate the glimpse reset that used to defeat the bound.
            machine.context.label_orbit_steps = 0
        self.assertTrue(recovered, reasons)
        self.assertEqual(result.state, TaskState.SEARCH_PILLAR)
        self.assertEqual(machine.context.label_orbit_total_steps, 0)

    def test_prolonged_gate_failure_forces_ocr(self) -> None:
        robot, machine = self.make_machine(label_gate_force_ocr_steps=3)
        pillar = det("pillar", (560, 260, 720, 560))
        # Label visible but badly off-center: geometry gate keeps failing.
        skewed_label = det("label", (1050, 300, 1210, 420))
        reasons = []
        for _ in range(4):
            result = machine.step(StateStepInput(detections=[skewed_label, pillar]))
            reasons.append(result.reason)
            if result.state == TaskState.OCR_LABEL:
                break
        self.assertEqual(machine.state, TaskState.OCR_LABEL, reasons)

    def test_ocr_recovery_without_frontality_keeps_small_same_direction_steps(self) -> None:
        # 2026-07-07 fix: with no frontality evidence the recovery must be
        # conservative - small refine step, established orbit direction on
        # every recovery, and no follow-up coarse burst. The old behavior
        # (alternate direction every second recovery while the follow-up
        # steps kept the original direction) oscillated at side views.
        robot, machine = self.make_machine(max_ocr_angle_recoveries=4)
        machine.state = TaskState.OCR_LABEL
        machine.context.label_orbit_clockwise = True
        pillar = det("pillar", (560, 260, 720, 560))
        from combat_robot.perception.label_ocr import LabelTask

        failed = LabelTask(raw_text="??", normalized_text="", position_id=None, action_key=None, action_command=None, matched=False)
        result = machine.step(StateStepInput(detections=[pillar], ocr_task=failed))
        self.assertIn("ocr uncertain", result.reason)
        # Small refine step (240 ms), not a full 900 ms arc.
        self.assertTrue(result.command.endswith(",240"), result.command)
        first_dir = result.command.split(",")[0]
        # No coarse follow-up burst without angle evidence.
        self.assertEqual(machine.context.ocr_recovery_orbit_remaining, 0)
        # Second recovery keeps the same direction (no blind alternation).
        machine.state = TaskState.OCR_LABEL
        result2 = machine.step(StateStepInput(detections=[pillar], ocr_task=failed))
        self.assertIn("ocr uncertain", result2.reason)
        self.assertEqual(result2.command.split(",")[0], first_dir)


if __name__ == "__main__":
    unittest.main()
