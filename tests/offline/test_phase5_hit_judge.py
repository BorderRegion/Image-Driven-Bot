#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from combat_robot.perception.hit_judge import VisualHitJudge, VisualHitJudgeConfig
from combat_robot.perception.types import Detection


class Phase5HitJudgeTests(unittest.TestCase):
    def test_no_change_is_not_hit(self) -> None:
        judge = VisualHitJudge()
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        result = judge.judge(before, after)
        self.assertFalse(result.hit)
        self.assertLess(result.confidence, 1.0)

    def test_large_change_is_hit(self) -> None:
        judge = VisualHitJudge(VisualHitJudgeConfig(min_mean_diff=8, min_changed_ratio=0.05))
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        after[30:70, 30:70] = 255
        result = judge.judge(before, after)
        self.assertTrue(result.hit)
        self.assertGreaterEqual(result.changed_ratio, 0.05)

    def test_target_crop_limits_measurement(self) -> None:
        judge = VisualHitJudge(VisualHitJudgeConfig(min_mean_diff=8, min_changed_ratio=0.05, crop_padding_ratio=0.0))
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        after[0:20, 0:20] = 255
        target = Detection("gong", (40, 40, 80, 80), 0.9, 100, 100)
        result = judge.judge(before, after, target)
        self.assertFalse(result.hit)

    def test_shape_mismatch_is_not_hit(self) -> None:
        judge = VisualHitJudge()
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = np.zeros((80, 100, 3), dtype=np.uint8)
        result = judge.judge(before, after)
        self.assertFalse(result.hit)
        self.assertEqual(result.reason, "frame shape mismatch")


if __name__ == "__main__":
    unittest.main()
