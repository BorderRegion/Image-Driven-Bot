#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.safety.preflight import render_preflight_report, run_live_readiness_preflight


class Phase11PreflightTests(unittest.TestCase):
    def test_repo_preflight_without_board_checks_is_ready(self) -> None:
        report = run_live_readiness_preflight(ROOT, board_checks=False)

        self.assertTrue(report.ready, render_preflight_report(report))
        self.assertEqual(report.required_failures, [])

    def test_dry_run_default_false_is_required_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_minimal_project(root)
            system_config = root / "config" / "system_config.yaml"
            system_config.write_text(
                system_config.read_text(encoding="utf-8").replace("dry_run_default: true", "dry_run_default: false"),
                encoding="utf-8",
            )

            report = run_live_readiness_preflight(root, board_checks=False)

        self.assertFalse(report.ready)
        self.assertIn("serial dry_run_default", [check.name for check in report.required_failures])

    def test_board_checks_fail_missing_devices_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_minimal_project(root)

            report = run_live_readiness_preflight(root, board_checks=True)

        failures = {check.name for check in report.required_failures}
        self.assertIn("board camera device", failures)
        self.assertIn("board serial device", failures)
        self.assertIn("board default model yolov5n .om", failures)

    def _write_minimal_project(self, root: Path) -> None:
        for relative in (
            "config",
            "src/combat_robot/control",
            "src/combat_robot/perception",
            "src/combat_robot/safety",
            "src/combat_robot/task",
            "scripts",
            "systemd",
        ):
            (root / relative).mkdir(parents=True, exist_ok=True)

        (root / "config" / "system_config.yaml").write_text(
            "\n".join(
                [
                    "camera:",
                    "  source: /missing/video0",
                    "models:",
                    "  default: yolov5n",
                    "  yolov5n:",
                    "    om: /missing/yolov5n.om",
                    "  acl_infer_script: /missing/infer.py",
                    "  acl_deploy_dir: /missing/deploy",
                    "  ascend_env: /missing/set_env.sh",
                    "serial:",
                    "  port: /missing/ttyAMA0",
                    "  baud: 115200",
                    "  dry_run_default: true",
                    "  stop_code: st",
                    "ocr:",
                    "  binary: tesseract",
                ]
            ),
            encoding="utf-8",
        )
        (root / "config" / "serial_protocol.yaml").write_text(
            "\n".join(
                [
                    "commands:",
                    "  stop: st",
                    "  attack_chop: pk",
                    "  attack_thrust: cj",
                ]
            ),
            encoding="utf-8",
        )
        for relative in ("thresholds.yaml", "task_mapping.yaml"):
            (root / "config" / relative).write_text("{}\n", encoding="utf-8")
        for relative in (
            "src/combat_robot/control/serial_comm.py",
            "src/combat_robot/config_utils.py",
            "src/combat_robot/control/start_signal.py",
            "src/combat_robot/control/motion_primitives.py",
            "src/combat_robot/perception/distance_estimator.py",
            "src/combat_robot/perception/distance_runtime.py",
            "src/combat_robot/perception/yolo_detector.py",
            "src/combat_robot/perception/label_ocr.py",
            "src/combat_robot/perception/qr_scanner.py",
            "src/combat_robot/perception/hit_judge.py",
            "src/combat_robot/safety/live_stop_smoke.py",
            "src/combat_robot/safety/preflight.py",
            "src/combat_robot/safety/safety_monitor.py",
            "src/combat_robot/task/state_machine.py",
            "src/combat_robot/task/runtime.py",
            "src/combat_robot/task/perception_bridge.py",
            "scripts/phase4_integrated_camera_dry_run.py",
            "scripts/phase10_state_scenario_dry_run.py",
            "scripts/phase11_live_readiness_preflight.py",
            "scripts/phase12_live_stop_smoke.py",
            "scripts/phase14_start_signal_daemon.py",
            "scripts/phase15_combat_live_mission.py",
            "scripts/run_live_mission.sh",
            "scripts/run_start_listener.sh",
            "scripts/install_start_listener_service.sh",
            "systemd/combat-robot-start-listener.service",
        ):
            (root / relative).write_text("# placeholder\n", encoding="utf-8")
        (root / "scripts" / "phase3_serial_smoke.py").write_text(
            "--i-understand-this-can-move-robot\n"
            "dry_run=not args.live\n"
            "tiny-forward tiny-turn-left stop\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
