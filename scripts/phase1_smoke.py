#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.label_ocr import TesseractLabelOcr, parse_label_text
from combat_robot.perception.qr_scanner import extract_gong_id
from combat_robot.perception.yolo_detector import detections_from_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr-image", type=Path)
    parser.add_argument("--yolo-json", type=Path)
    parser.add_argument("--qr-text", default="GONG1")
    args = parser.parse_args()

    print("[phase1] parser checks")
    task = parse_label_text("位置1\n劈砍")
    assert task.matched and task.position_id == 1 and task.action_command == "pk", task
    task = parse_label_text("2号 刺击")
    assert task.matched and task.position_id == 2 and task.action_command == "cj", task
    assert extract_gong_id(args.qr_text) in (1, 2), args.qr_text
    print("  label parser: OK")
    print("  qr text parser: OK")

    print("[phase1] serial dry-run checks")
    robot = SerialComm(SerialConfig(dry_run=True))
    robot.move_forward(500)
    robot.turn_left(300)
    robot.attack("chop")
    robot.stop()
    commands = [item.command for item in robot.history]
    assert commands == ["fw500", "cc300", "pk", "st"], commands
    print("  commands:", ", ".join(commands))

    if args.yolo_json:
        print("[phase1] yolo json checks")
        detections = detections_from_json(args.yolo_json)
        print("  detections:", ", ".join(f"{d.cls}:{d.conf:.3f}" for d in detections) or "none")
        assert all(d.cls in {"pillar", "gong", "qrcode", "label"} for d in detections)

    if args.ocr_image:
        print("[phase1] tesseract OCR check")
        result = TesseractLabelOcr().recognize_image(args.ocr_image)
        print("  raw:", result.raw_text.replace("\n", " | "))
        print("  parsed:", f"position={result.position_id}", f"action={result.action_key}", f"matched={result.matched}")
        assert result.matched, result

    print("[phase1] smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
