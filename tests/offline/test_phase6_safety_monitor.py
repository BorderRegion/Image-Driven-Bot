#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.safety.safety_monitor import SafetyMonitor, SafetyMonitorConfig


class Phase6SafetyMonitorTests(unittest.TestCase):
    def make_monitor(self) -> tuple[SerialComm, SafetyMonitor]:
        robot = SerialComm(SerialConfig(dry_run=True))
        monitor = SafetyMonitor(
            robot,
            SafetyMonitorConfig(camera_timeout_s=1.0, state_timeout_s=5.0, serial_error_timeout_s=0.0),
            clock=lambda: 100.0,
        )
        return robot, monitor

    def test_refuses_live_serial_by_default(self) -> None:
        robot = SerialComm(SerialConfig(dry_run=False))
        with self.assertRaises(RuntimeError):
            SafetyMonitor(robot)

    def test_camera_timeout_stops_once(self) -> None:
        robot, monitor = self.make_monitor()
        monitor.record_frame(100.0)
        event = monitor.check(101.2)
        self.assertFalse(event.safe)
        self.assertEqual(event.reason, "camera frame timeout")
        self.assertEqual(event.command, "st")
        event = monitor.check(102.0)
        self.assertIsNone(event.command)
        self.assertEqual([record.command for record in robot.history], ["st"])

    def test_state_timeout_stops(self) -> None:
        robot, monitor = self.make_monitor()
        monitor.record_frame(106.0)
        monitor.record_state("approach_pillar", 100.0)
        event = monitor.check(106.0)
        self.assertFalse(event.safe)
        self.assertEqual(event.reason, "state timeout: approach_pillar")
        self.assertEqual(robot.history[-1].command, "st")

    def test_serial_error_stops(self) -> None:
        robot, monitor = self.make_monitor()
        monitor.record_frame(100.0)
        monitor.record_state("search_pillar", 100.0)
        monitor.record_serial_error(100.5)
        event = monitor.check(100.5)
        self.assertFalse(event.safe)
        self.assertEqual(event.reason, "serial error")
        self.assertEqual(robot.history[-1].command, "st")

    def test_no_timeout_is_safe(self) -> None:
        robot, monitor = self.make_monitor()
        monitor.record_frame(100.0)
        monitor.record_state("search_pillar", 100.0)
        event = monitor.check(100.2)
        self.assertTrue(event.safe)
        self.assertEqual(event.reason, "ok")
        self.assertEqual(robot.history, [])


if __name__ == "__main__":
    unittest.main()
