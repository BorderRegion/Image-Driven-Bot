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
from combat_robot.perception.types import Detection
from combat_robot.task.single_state import SingleState, decide_single_state


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=640, frame_h=480)


class Phase3SingleStateTests(unittest.TestCase):
    def make_motion(self) -> tuple[SerialComm, MotionPrimitives]:
        robot = SerialComm(SerialConfig(dry_run=True))
        motion = MotionPrimitives(robot, VisualServoConfig(center_deadband_px=40, pillar_stop_area=18000, gong_stop_area=18000))
        return robot, motion

    def test_search_pillar_without_target_rotates(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.SEARCH_PILLAR, [], motion)
        self.assertEqual(result.motion.action, MotionAction.SEARCH)
        self.assertEqual(result.next_hint, "stay_search_pillar")
        self.assertEqual(robot.history[-1].command, "cw300")

    def test_search_pillar_can_use_high_confidence_label_as_fallback(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.SEARCH_PILLAR, [det("label", (280, 160, 360, 240), conf=0.88)], motion)
        self.assertEqual(result.motion.action, MotionAction.LOCKED)
        self.assertEqual(result.selected_target, "label")
        self.assertEqual(result.next_hint, "approach_pillar")
        self.assertEqual(robot.history[-1].command, "st")

    def test_approach_pillar_centered_far_moves_forward(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.APPROACH_PILLAR, [det("pillar", (280, 150, 360, 320))], motion)
        self.assertEqual(result.motion.action, MotionAction.FORWARD)
        self.assertEqual(result.next_hint, "approach_pillar")
        self.assertEqual(robot.history[-1].command, "fw400")

    def test_circle_label_transitions_to_label_lock(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(
            SingleState.CIRCLE_SEARCH_LABEL,
            [det("pillar", (260, 80, 380, 360)), det("label", (280, 150, 360, 230))],
            motion,
        )
        self.assertEqual(result.motion.action, MotionAction.LOCKED)
        self.assertEqual(result.next_hint, "label_lock")
        self.assertEqual(robot.history[-1].command, "st")

    def test_circle_label_orbits_when_label_is_missing(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.CIRCLE_SEARCH_LABEL, [det("pillar", (260, 80, 380, 360))], motion)
        self.assertEqual(result.motion.action, MotionAction.ORBIT)
        self.assertEqual(result.next_hint, "circle_search_label")
        self.assertEqual(robot.history[-1].command, "mv225,18,55,300")

    def test_label_lock_prefers_high_confidence_label_over_large_low_confidence_box(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(
            SingleState.LABEL_LOCK,
            [
                det("label", (180, 245, 350, 405), conf=0.13),
                det("label", (280, 160, 360, 240), conf=0.88),
            ],
            motion,
        )
        self.assertEqual(result.motion.action, MotionAction.LOCKED)
        self.assertEqual(result.next_hint, "ocr_label")
        self.assertEqual(robot.history[-1].command, "st")

    def test_label_lock_ignores_low_confidence_label(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.LABEL_LOCK, [det("label", (180, 245, 350, 405), conf=0.13)], motion)
        self.assertEqual(result.motion.action, MotionAction.SEARCH)
        self.assertEqual(result.next_hint, "circle_search_label")
        self.assertEqual(robot.history[-1].command, "cw300")

    def test_search_gong_without_target_rotates(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.SEARCH_GONG, [], motion)
        self.assertEqual(result.motion.action, MotionAction.SEARCH)
        self.assertEqual(result.next_hint, "stay_search_gong")
        self.assertEqual(robot.history[-1].command, "cw300")

    def test_search_gong_uses_centered_qrcode_as_approach_proxy(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(
            SingleState.SEARCH_GONG,
            [det("gong", (40, 130, 180, 260)), det("qrcode", (280, 180, 360, 260))],
            motion,
        )
        self.assertEqual(result.selected_target, "qrcode")
        self.assertEqual(result.next_hint, "approach_gong")
        self.assertEqual(robot.history[-1].command, "st")

    def test_approach_gong_moves_toward_small_qrcode_before_scan(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(
            SingleState.APPROACH_GONG,
            [det("qrcode", (300, 220, 340, 260))],
            motion,
        )
        self.assertEqual(result.selected_target, "qrcode")
        self.assertEqual(result.motion.action, MotionAction.FORWARD)
        self.assertEqual(result.next_hint, "approach_gong")
        self.assertEqual(robot.history[-1].command, "fw550")

    def test_approach_gong_scans_only_when_qrcode_is_large_enough(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(
            SingleState.APPROACH_GONG,
            [det("qrcode", (270, 170, 370, 270))],
            motion,
        )
        self.assertEqual(result.selected_target, "qrcode")
        self.assertEqual(result.motion.action, MotionAction.STOP)
        self.assertEqual(result.next_hint, "scan_qr")
        self.assertEqual(robot.history[-1].command, "st")

    def test_approach_gong_prioritizes_gong_body_over_qrcode(self) -> None:
        robot, motion = self.make_motion()
        dets = [det("gong", (280, 180, 360, 300)), det("qrcode", (296, 205, 344, 253))]
        first = decide_single_state(SingleState.APPROACH_GONG, dets, motion)
        second = decide_single_state(SingleState.APPROACH_GONG, dets, motion)
        self.assertEqual(first.selected_target, "gong")
        self.assertEqual(first.motion.action, MotionAction.STOP)
        self.assertIn("gong commit gate", first.motion.reason)
        self.assertEqual(second.selected_target, "gong")
        self.assertEqual(second.motion.action, MotionAction.FORWARD)
        self.assertEqual(second.next_hint, "approach_gong")
        self.assertEqual(robot.history[-1].command, "fw1000")

    def test_fine_align_gong_close_stops(self) -> None:
        robot, motion = self.make_motion()
        result = decide_single_state(SingleState.FINE_ALIGN, [det("gong", (220, 100, 420, 340))], motion)
        self.assertEqual(result.motion.action, MotionAction.STOP)
        self.assertEqual(result.next_hint, "execute_attack")
        self.assertEqual(robot.history[-1].command, "st")


if __name__ == "__main__":
    unittest.main()
