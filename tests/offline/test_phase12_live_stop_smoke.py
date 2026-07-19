#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
import unittest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.safety.live_stop_smoke import (
    LiveStopSmokeError,
    build_refusal_evidence,
    build_success_evidence,
    run_live_stop_smoke,
    write_live_stop_smoke_evidence,
)


class RecordingRobot(SerialComm):
    constructed_configs: list[SerialConfig] = []

    def __init__(self, config: SerialConfig):
        super().__init__(config)
        self.constructed_configs.append(config)


class Phase12LiveStopSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        RecordingRobot.constructed_configs = []

    def test_dry_run_stop_uses_one_command_without_live_flags(self) -> None:
        result = run_live_stop_smoke(ROOT, robot_factory=RecordingRobot)

        self.assertFalse(result.live)
        self.assertTrue(result.dry_run)
        self.assertEqual(result.command, "st")
        self.assertEqual(result.history_len, 1)
        self.assertEqual(len(RecordingRobot.constructed_configs), 1)
        self.assertTrue(RecordingRobot.constructed_configs[0].dry_run)

    def test_live_requires_danger_confirmation_before_preflight_or_serial(self) -> None:
        with self.assertRaises(LiveStopSmokeError) as ctx:
            run_live_stop_smoke(ROOT, live=True, robot_factory=RecordingRobot)

        self.assertIn("i-understand", str(ctx.exception))
        self.assertEqual(RecordingRobot.constructed_configs, [])

    def test_live_requires_operator_safe_confirmation(self) -> None:
        with self.assertRaises(LiveStopSmokeError) as ctx:
            run_live_stop_smoke(ROOT, live=True, danger_confirmed=True, robot_factory=RecordingRobot)

        self.assertIn("operator-confirms", str(ctx.exception))
        self.assertEqual(RecordingRobot.constructed_configs, [])

    def test_preflight_failure_happens_before_serial_construction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "config").mkdir()
            (root / "config" / "system_config.yaml").write_text(
                "serial:\n  dry_run_default: false\n  stop_code: st\n",
                encoding="utf-8",
            )
            (root / "config" / "serial_protocol.yaml").write_text(
                "commands:\n  stop: st\n  attack_chop: pk\n  attack_thrust: cj\n",
                encoding="utf-8",
            )
            with self.assertRaises(LiveStopSmokeError) as ctx:
                run_live_stop_smoke(root, robot_factory=RecordingRobot)

        self.assertIn("preflight not ready", str(ctx.exception))
        self.assertEqual(RecordingRobot.constructed_configs, [])
        self.assertIsNotNone(ctx.exception.preflight)

    def test_success_evidence_is_written_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = run_live_stop_smoke(ROOT, robot_factory=RecordingRobot)
            path = write_live_stop_smoke_evidence(build_success_evidence(result), Path(tmp_dir))
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(path.name.endswith("_completed.json"))
        self.assertEqual(payload["event"], "live_stop_smoke")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["result"]["command"], "st")
        self.assertTrue(payload["result"]["dry_run"])
        self.assertTrue(payload["preflight"]["ready"])

    def test_refusal_evidence_is_written_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            record = build_refusal_evidence(
                root=ROOT,
                port="/dev/ttyAMA0",
                baud=115200,
                live=True,
                board_preflight=True,
                reason="operator confirmation missing",
            )
            path = write_live_stop_smoke_evidence(record, Path(tmp_dir))
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(path.name.endswith("_refused.json"))
        self.assertEqual(payload["status"], "refused")
        self.assertTrue(payload["request"]["live"])
        self.assertEqual(payload["reason"], "operator confirmation missing")


if __name__ == "__main__":
    unittest.main()
