#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.distance_runtime import RuntimeDistanceConfig, RuntimeDistanceEstimator
from combat_robot.perception.distance_estimator import (
    PillarDimensions,
    PillarDistanceConfig,
    estimate_pillar_distance,
    focal_length_from_known_distance,
)
from combat_robot.perception.label_ocr import majority_vote, parse_label_text
from combat_robot.perception.qr_scanner import (
    REFERENCE_QR_MODULES,
    _classify_reference_modules,
    _decode_version1_modules_robust,
    _parse_version1_qr_modules,
    extract_gong_id,
)
from combat_robot.perception.types import Detection
from combat_robot.perception.yolo_detector import _postprocess_acl_output, detections_from_json


class FakeSerial:
    def __init__(self, responses):
        self.responses = list(responses)
        self.writes = []
        self.reset_count = 0

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        return None

    def reset_input_buffer(self):
        self.reset_count += 1

    def readline(self):
        if self.responses:
            return self.responses.pop(0)
        return b""

    def close(self):
        return None


class Phase1UnitTests(unittest.TestCase):
    def test_label_parser(self) -> None:
        first = parse_label_text("位置1\n劈砍")
        self.assertTrue(first.matched)
        self.assertEqual(first.position_id, 1)
        self.assertEqual(first.action_command, "pk")

        second = parse_label_text("2号铜锣 刺击")
        self.assertTrue(second.matched)
        self.assertEqual(second.position_id, 2)
        self.assertEqual(second.action_command, "cj")

        noisy = parse_label_text("位置2\n刘击")
        self.assertTrue(noisy.matched)
        self.assertEqual(noisy.position_id, 2)
        self.assertEqual(noisy.action_command, "cj")

    def test_label_vote(self) -> None:
        tasks = [
            parse_label_text("位置1 劈砍"),
            parse_label_text("位置1 劈砍"),
            parse_label_text("位置2 刺击"),
        ]
        result = majority_vote(tasks, min_ratio=0.60)
        self.assertTrue(result.matched)
        self.assertEqual(result.position_id, 1)
        self.assertEqual(result.action_command, "pk")

    def test_label_vote_combines_partial_ocr_evidence(self) -> None:
        tasks = [
            parse_label_text("位置2"),
            parse_label_text("全置2"),
            parse_label_text("刘击"),
            parse_label_text("剂击"),
            parse_label_text("unknown"),
        ]
        result = majority_vote(tasks, min_ratio=0.60)
        self.assertTrue(result.matched)
        self.assertEqual(result.position_id, 2)
        self.assertEqual(result.action_command, "cj")

    def test_label_vote_accepts_single_action_when_position_is_stable(self) -> None:
        tasks = [
            parse_label_text("鲁2"),
            parse_label_text("位置2"),
            parse_label_text("unknown"),
            parse_label_text("unknown"),
            parse_label_text("剂击"),
        ]
        result = majority_vote(tasks, min_ratio=0.60)
        self.assertTrue(result.matched)
        self.assertEqual(result.position_id, 2)
        self.assertEqual(result.action_command, "cj")

    def test_qr_parser(self) -> None:
        self.assertEqual(extract_gong_id("1"), 1)
        self.assertEqual(extract_gong_id("POS=1"), 1)
        self.assertEqual(extract_gong_id("pos:2"), 2)
        self.assertEqual(extract_gong_id("GONG2"), 2)
        self.assertIsNone(extract_gong_id("unknown"))

    def test_reference_qr_modules_decode_sample_images(self) -> None:
        for gong_id, rows in REFERENCE_QR_MODULES.items():
            modules = np.asarray([[1 if char == "1" else 0 for char in row] for row in rows], dtype=np.uint8)
            self.assertEqual(_parse_version1_qr_modules(modules), f"POS={gong_id}")
            self.assertEqual(_classify_reference_modules(modules), gong_id)

    def test_reference_qr_modules_decode_rotated_camera_orientation(self) -> None:
        modules = np.asarray([[1 if char == "1" else 0 for char in row] for row in REFERENCE_QR_MODULES[2]], dtype=np.uint8)
        camera_like = np.rot90(modules, -1)
        camera_like[10, 10] ^= 1
        self.assertEqual(_decode_version1_modules_robust(camera_like), "POS=2")

    def test_pillar_height_distance_estimate(self) -> None:
        det = Detection("pillar", (200, 100, 320, 190), 0.9, 640, 480)
        cfg = PillarDistanceConfig(PillarDimensions(0.36, 0.15, 0.18), focal_length_px=500.0)
        estimate = estimate_pillar_distance(det, cfg)
        self.assertTrue(estimate.calibrated)
        self.assertAlmostEqual(estimate.distance_m or 0.0, 1.0, places=3)
        self.assertEqual(estimate.real_size_m, 0.18)

    def test_pillar_distance_without_calibration_does_not_guess(self) -> None:
        det = Detection("pillar", (200, 100, 320, 285), 0.9, 640, 480)
        estimate = estimate_pillar_distance(det, PillarDistanceConfig())
        self.assertIsNone(estimate.distance_m)
        self.assertFalse(estimate.calibrated)
        self.assertIn("not calibrated", estimate.reason)

    def test_focal_length_from_known_distance(self) -> None:
        focal = focal_length_from_known_distance(pixel_size=90.0, real_size_m=0.18, distance_m=1.0)
        self.assertAlmostEqual(focal, 500.0, places=3)

    def test_serial_dry_run(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        robot.move_forward(500)
        robot.move_backward(200)
        robot.turn_left(300)
        robot.turn_right(300)
        robot.turn_left_90()
        robot.turn_right_90()
        robot.move_control(90, 18, -260, 300)
        robot.voice(1, "chop")
        robot.attack("thrust")
        robot.stop()
        self.assertEqual(
            [r.command for r in robot.history],
            ["fw500", "bw200", "cc300", "cw300", "n90", "s90", "mv90,18,-260,300", "vc11", "cj", "st"],
        )

    def test_serial_voice_commands(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=True))
        robot.voice(1, "chop")
        robot.voice(1, "thrust")
        robot.voice(2, "pk")
        robot.voice(2, "cj")
        self.assertEqual([r.command for r in robot.history], ["vc11", "vc12", "vc21", "vc22"])

    def test_serial_live_waits_for_ok(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=False, ack_timeout_s=0.05))
        robot._serial = FakeSerial([b"READY v10\n", b"OK\n"])
        record = robot.send_text("??")
        self.assertEqual(record.command, "??")
        self.assertTrue(record.ack_ok)
        self.assertEqual(record.response, "OK")
        self.assertEqual(robot._serial.writes, [b"??\n"])
        self.assertEqual(robot._serial.reset_count, 1)

    def test_serial_live_ack_timeout(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=False, ack_timeout_s=0.01))
        robot._serial = FakeSerial([b"READY v10\n"])
        with self.assertRaises(TimeoutError):
            robot.send_text("??")
        self.assertEqual(robot.history, [])

    def test_yolo_json_adapter(self) -> None:
        sample = {
            "detections": [
                {"class_id": 0, "confidence": 0.9, "xyxy": [10, 20, 100, 220]},
                {"class_id": 1, "confidence": 0.8, "xyxy": [20, 50, 80, 120]},
                {"class_id": 2, "confidence": 0.7, "xyxy": [30, 60, 70, 100]},
                {"class_id": 3, "confidence": 0.6, "xyxy": [40, 70, 90, 130]},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "result.json"
            path.write_text(json.dumps(sample), encoding="utf-8")
            detections = detections_from_json(path, frame_w=640, frame_h=480)
        self.assertEqual([d.cls for d in detections], ["pillar", "gong", "qrcode", "label"])
        self.assertEqual(detections[0].frame_w, 640)
        self.assertGreater(detections[0].area, detections[1].area)

    def test_yolo_acl_postprocess_uses_four_class_order(self) -> None:
        pred = np.zeros((4, 9), dtype=np.float32)
        for cls_id in range(4):
            pred[cls_id, :4] = [50 + cls_id * 80, 80, 30, 40]
            pred[cls_id, 4] = 1.0
            pred[cls_id, 5 + cls_id] = 0.9
        detections = _postprocess_acl_output(
            pred,
            (480, 640, 3),
            ratio=1.0,
            pad=(0, 0),
            conf_thres=0.25,
            class_conf=[0.25, 0.25, 0.20, 0.25],
            iou_thres=0.45,
        )
        self.assertEqual([det.cls for det in detections], ["pillar", "gong", "qrcode", "label"])

    def test_runtime_distance_rejects_out_of_range_pillar_distance(self) -> None:
        module_text = """
def load_model(path):
    return {}

def estimate_rgb(rgb, model):
    return {
        "primary_distance_type": "pillar_distance_cm",
        "primary_distance_cm": 160.0,
        "estimates": {"pillar_distance_cm": 160.0, "wall_distance_cm": 80.0},
        "features": {},
    }
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            module_path = Path(tmp_dir) / "distance_model.py"
            model_path = Path(tmp_dir) / "distance_model.json"
            module_path.write_text(module_text, encoding="utf-8")
            model_path.write_text("{}", encoding="utf-8")
            estimator = RuntimeDistanceEstimator(RuntimeDistanceConfig(enabled=True, module=module_path, model=model_path))
            observation = estimator.estimate(np.zeros((10, 10, 3), dtype=np.uint8), frame_index=0)
        self.assertEqual(observation.primary_distance_type, "wall_distance_cm")
        self.assertEqual(observation.primary_distance_cm, 80.0)


if __name__ == "__main__":
    unittest.main()
