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

from combat_robot.perception.label_ocr import parse_label_text
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.perception_bridge import (
    RuntimePerceptionBridge,
    estimate_label_frontality,
    estimate_label_text_tilt_deg,
    estimate_qr_scene_tilt_deg,
)
from combat_robot.task.state_machine import TaskState


def det(cls: str, bbox, conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=bbox, conf=conf, frame_w=100, frame_h=100)


class FakeOcr:
    def __init__(self):
        self.calls = 0

    def recognize_frame(self, frame, label):
        self.calls += 1
        return parse_label_text("位置2 刺击")


class SequenceOcr:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def recognize_frame(self, frame, label):
        self.calls += 1
        text = self.texts[min(self.calls - 1, len(self.texts) - 1)]
        return parse_label_text(text)


class FakeQr:
    def __init__(self):
        self.calls = 0
        self.targets = []

    def scan_frame(self, frame, gong):
        self.calls += 1
        self.targets.append(gong)
        return [QRResult("GONG2", 2, True)]


class FakeHitJudge:
    def __init__(self):
        self.calls = 0

    def judge(self, before, after, target=None):
        self.calls += 1

        class Result:
            hit = True

        return Result()


class Phase8PerceptionBridgeTests(unittest.TestCase):
    def test_ocr_only_runs_in_ocr_state(self) -> None:
        ocr = FakeOcr()
        bridge = RuntimePerceptionBridge(label_ocr=ocr, qr_scanner=FakeQr(), hit_judge=FakeHitJudge(), ocr_vote_frames=1)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = bridge.build_input(TaskState.OCR_LABEL, frame, [det("label", (20, 20, 60, 60))])
        self.assertTrue(out.details.ocr_attempted)
        self.assertEqual(out.step_input.ocr_task.position_id, 2)
        self.assertEqual(out.step_input.ocr_task.action_command, "cj")
        self.assertEqual(ocr.calls, 1)

    def test_ocr_can_use_recent_cached_label_after_transition(self) -> None:
        ocr = FakeOcr()
        bridge = RuntimePerceptionBridge(
            label_ocr=ocr,
            qr_scanner=FakeQr(),
            hit_judge=FakeHitJudge(),
            ocr_vote_frames=1,
            max_cached_label_age_frames=2,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        bridge.build_input(TaskState.CIRCLE_SEARCH_LABEL, frame, [det("label", (20, 20, 60, 60))])

        out = bridge.build_input(TaskState.OCR_LABEL, frame, [])

        self.assertTrue(out.details.ocr_attempted)
        self.assertIsNone(out.details.ocr_error)
        self.assertEqual(out.step_input.ocr_task.position_id, 2)
        self.assertEqual(out.step_input.ocr_task.action_command, "cj")
        self.assertEqual(ocr.calls, 1)

    def test_ocr_returns_immediately_on_matched_sample_before_vote_window(self) -> None:
        ocr = SequenceOcr(["GONG1 pk"])
        bridge = RuntimePerceptionBridge(
            label_ocr=ocr,
            qr_scanner=FakeQr(),
            hit_judge=FakeHitJudge(),
            ocr_vote_frames=3,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        out = bridge.build_input(TaskState.OCR_LABEL, frame, [det("label", (20, 20, 60, 60))])

        self.assertEqual(out.step_input.ocr_task.position_id, 1)
        self.assertEqual(out.step_input.ocr_task.action_command, "pk")
        self.assertEqual(out.details.ocr_samples, 1)
        self.assertTrue(out.details.ocr_vote_matched)
        self.assertEqual(ocr.calls, 1)

    def test_ocr_majority_vote_uses_three_frame_window_for_uncertain_samples(self) -> None:
        ocr = SequenceOcr(["GONG2", "cj", "noise"])
        bridge = RuntimePerceptionBridge(
            label_ocr=ocr,
            qr_scanner=FakeQr(),
            hit_judge=FakeHitJudge(),
            ocr_vote_frames=3,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        first = bridge.build_input(TaskState.OCR_LABEL, frame, [det("label", (20, 20, 60, 60))])
        second = bridge.build_input(TaskState.OCR_LABEL, frame, [det("label", (20, 20, 60, 60))])
        third = bridge.build_input(TaskState.OCR_LABEL, frame, [det("label", (20, 20, 60, 60))])

        self.assertIsNone(first.step_input.ocr_task)
        self.assertIsNone(second.step_input.ocr_task)
        self.assertIsNotNone(third.step_input.ocr_task)
        self.assertEqual(third.details.ocr_samples, 3)
        self.assertEqual(ocr.calls, 3)

    def test_qr_only_runs_in_scan_state(self) -> None:
        qr = FakeQr()
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=qr, hit_judge=FakeHitJudge())
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = bridge.build_input(TaskState.SCAN_QR, frame, [det("gong", (20, 20, 70, 70))])
        self.assertTrue(out.details.qr_attempted)
        self.assertEqual(out.step_input.qr_result.gong_id, 2)
        self.assertEqual(qr.calls, 1)

    def test_qr_prefers_qrcode_detection_over_gong_crop(self) -> None:
        qr = FakeQr()
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=qr, hit_judge=FakeHitJudge())
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = bridge.build_input(
            TaskState.SCAN_QR,
            frame,
            [det("gong", (10, 10, 90, 90)), det("qrcode", (40, 40, 55, 55))],
        )
        self.assertEqual(out.step_input.qr_result.gong_id, 2)
        self.assertEqual(qr.targets[-1].cls, "qrcode")

    def test_qr_scan_augments_distance_with_scene_tilt(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        points = np.asarray([[0, 130], [319, 165], [319, 239], [0, 239]], dtype=np.int32)
        cv2.fillPoly(frame, [points], (255, 255, 255))
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=FakeQr(), hit_judge=FakeHitJudge())
        direct = estimate_qr_scene_tilt_deg(frame, det("qrcode", (140, 110, 180, 150)))

        out = bridge.build_input(TaskState.SCAN_QR, frame, [det("qrcode", (140, 110, 180, 150))])

        tilt = out.step_input.distance.features.get("black_white_boundary_angle_deg")
        self.assertIsNotNone(tilt)
        self.assertIsNotNone(direct)
        self.assertGreater(float(tilt), 3.0)
        self.assertIsNotNone(out.details.qr_scene_tilt_deg)

    def test_label_states_augment_distance_with_text_tilt(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        frame = np.full((160, 240, 3), 180, dtype=np.uint8)
        cv2.rectangle(frame, (60, 55), (180, 105), (255, 255, 255), -1)
        cv2.line(frame, (78, 88), (164, 72), (0, 0, 0), 4)
        label = det("label", (60, 55, 180, 105))
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=FakeQr(), hit_judge=FakeHitJudge())
        direct = estimate_label_text_tilt_deg(frame, label)

        out = bridge.build_input(TaskState.CIRCLE_SEARCH_LABEL, frame, [label])

        tilt = out.step_input.distance.features.get("label_text_tilt_deg")
        self.assertIsNotNone(direct)
        self.assertIsNotNone(tilt)
        self.assertLess(float(tilt), -3.0)
        self.assertIsNotNone(out.details.label_text_tilt_deg)

    def test_label_frontality_is_added_to_distance_features(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        frame = np.zeros((140, 240, 3), dtype=np.uint8)
        cv2.rectangle(frame, (55, 45), (190, 105), (255, 255, 255), -1)
        cv2.putText(frame, "1", (78, 86), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        cv2.putText(frame, "A", (122, 86), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        label = det("label", (52, 42, 194, 108))
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=FakeQr(), hit_judge=FakeHitJudge())
        direct = estimate_label_frontality(frame, label)

        out = bridge.build_input(TaskState.CIRCLE_SEARCH_LABEL, frame, [label])
        features = out.step_input.distance.features

        self.assertIsNotNone(direct)
        self.assertGreater(float(features["label_frontality_score"]), 0.55)
        self.assertGreater(float(features["label_white_aspect_ratio"]), 1.4)
        self.assertIsNotNone(out.details.label_frontality_score)

    def test_vertical_label_on_pillar_scores_frontal(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (260, 55), (380, 430), (0, 180, 0), -1)
        cv2.rectangle(frame, (276, 130), (364, 315), (255, 255, 255), -1)
        cv2.putText(frame, "1", (302, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        cv2.putText(frame, "A", (300, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        label = Detection(cls="label", bbox=(276, 130, 364, 315), conf=0.9, frame_w=640, frame_h=480)
        pillar = Detection(cls="pillar", bbox=(260, 55, 380, 430), conf=0.9, frame_w=640, frame_h=480)

        score = estimate_label_frontality(frame, label, pillar)
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=FakeQr(), hit_judge=FakeHitJudge())
        out = bridge.build_input(TaskState.CIRCLE_SEARCH_LABEL, frame, [pillar, label])
        features = out.step_input.distance.features

        self.assertIsNotNone(score)
        self.assertGreater(float(score["label_frontality_score"]), 0.65)
        self.assertGreater(float(features["label_frontality_score"]), 0.65)
        self.assertGreater(float(features["label_to_pillar_width_ratio"]), 0.60)
        self.assertLess(float(features["label_side_color_ratio"]), 0.50)
        self.assertIsNotNone(out.details.label_to_pillar_width_ratio)

    def test_side_view_label_frontality_scores_low(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (240, 55), (420, 430), (0, 0, 220), -1)
        cv2.rectangle(frame, (360, 135), (396, 315), (255, 255, 255), -1)
        cv2.line(frame, (368, 220), (390, 220), (0, 0, 0), 4)
        label = Detection(cls="label", bbox=(360, 135, 396, 315), conf=0.9, frame_w=640, frame_h=480)
        pillar = Detection(cls="pillar", bbox=(240, 55, 420, 430), conf=0.9, frame_w=640, frame_h=480)

        score = estimate_label_frontality(frame, label, pillar)

        self.assertIsNotNone(score)
        self.assertLess(float(score["label_frontality_score"]), 0.45)
        self.assertGreater(float(score["label_side_color_ratio"]), 1.0)
        self.assertLess(float(score["label_to_pillar_width_ratio"]), 0.30)

    def test_hit_judge_uses_stored_before_frame(self) -> None:
        hit_judge = FakeHitJudge()
        bridge = RuntimePerceptionBridge(label_ocr=FakeOcr(), qr_scanner=FakeQr(), hit_judge=hit_judge)
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        bridge.build_input(TaskState.FINE_ALIGN, before, [det("gong", (20, 20, 70, 70))])
        out = bridge.build_input(TaskState.HIT_JUDGE, after, [])
        self.assertTrue(out.details.hit_attempted)
        self.assertTrue(out.step_input.hit)
        self.assertEqual(hit_judge.calls, 1)

    def test_search_state_does_not_call_expensive_components(self) -> None:
        ocr = FakeOcr()
        qr = FakeQr()
        hit_judge = FakeHitJudge()
        bridge = RuntimePerceptionBridge(label_ocr=ocr, qr_scanner=qr, hit_judge=hit_judge)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = bridge.build_input(TaskState.SEARCH_PILLAR, frame, [det("pillar", (20, 20, 70, 70))])
        self.assertFalse(out.details.ocr_attempted)
        self.assertFalse(out.details.qr_attempted)
        self.assertFalse(out.details.hit_attempted)
        self.assertEqual(ocr.calls, 0)
        self.assertEqual(qr.calls, 0)
        self.assertEqual(hit_judge.calls, 0)
        self.assertEqual(len(out.step_input.detections), 1)


if __name__ == "__main__":
    unittest.main()
