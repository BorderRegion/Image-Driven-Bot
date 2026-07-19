#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.start_signal import (
    HeartbeatConfig,
    HeartbeatLost,
    HeartbeatMonitor,
    IterableLineSource,
    StartSignalTimeout,
    parse_start_signal_line,
    wait_for_start_signal,
    wait_for_start_signal_from_sources,
)


class Phase14StartSignalTests(unittest.TestCase):
    def test_parse_known_lines(self) -> None:
        self.assertEqual(parse_start_signal_line("START").kind, "start")
        self.assertEqual(parse_start_signal_line("READY v10").kind, "ready")
        self.assertEqual(parse_start_signal_line("OK").kind, "ok")
        self.assertEqual(parse_start_signal_line("noise").kind, "unknown")

    def test_wait_ignores_ready_by_default_until_start(self) -> None:
        source = IterableLineSource(["READY v10", "OK", "START"])
        seen = []
        event = wait_for_start_signal(source.read_line, timeout_s=0.2, on_event=seen.append, sleep_s=0.001)
        self.assertEqual(event.kind, "start")
        self.assertEqual([item.kind for item in seen], ["ready", "ok", "start"])

    def test_start_on_ready_option(self) -> None:
        source = IterableLineSource(["READY v10", "START"])
        event = wait_for_start_signal(
            source.read_line,
            timeout_s=0.2,
            start_on_ready=True,
            sleep_s=0.001,
        )
        self.assertEqual(event.kind, "ready")

    def test_timeout_without_start(self) -> None:
        source = IterableLineSource(["READY v10"])
        with self.assertRaises(StartSignalTimeout):
            wait_for_start_signal(source.read_line, timeout_s=0.02, sleep_s=0.001)

    def test_wait_from_multiple_sources_marks_trigger_port(self) -> None:
        left = IterableLineSource(["READY v10"])
        right = IterableLineSource(["", "START"])

        event = wait_for_start_signal_from_sources(
            [("/dev/ttyAMA0", left.read_line), ("/dev/ttyAMA1", right.read_line)],
            timeout_s=0.2,
            sleep_s=0.001,
        )

        self.assertEqual(event.kind, "start")
        self.assertEqual(event.source, "/dev/ttyAMA1")

    def test_custom_trigger_can_ignore_first_start(self) -> None:
        source = IterableLineSource(["START", "START"])
        seen_starts = 0

        def is_trigger(event):
            nonlocal seen_starts
            if event.kind != "start":
                return False
            seen_starts += 1
            return seen_starts > 1

        event = wait_for_start_signal_from_sources(
            [("/dev/ttyAMA1", source.read_line)],
            timeout_s=0.2,
            is_trigger=is_trigger,
            sleep_s=0.001,
        )

        self.assertEqual(event.kind, "start")
        self.assertEqual(seen_starts, 2)

    def test_heartbeat_sends_command_and_accepts_ok(self) -> None:
        now = 100.0
        sent = []
        events = []

        def clock() -> float:
            return now

        monitor = HeartbeatMonitor(
            "/dev/ttyAMA1",
            sent.append,
            HeartbeatConfig(command="??", interval_s=2.0, timeout_s=1.0, max_missed=2),
            clock=clock,
        )
        monitor.tick(events.append)
        self.assertEqual(sent, ["??"])
        self.assertEqual(events[-1].kind, "sent")

        monitor.observe_event(parse_start_signal_line("OK", now=now + 0.2, source="/dev/ttyAMA1"), events.append)
        self.assertEqual(events[-1].kind, "ok")
        self.assertEqual(monitor.missed, 0)

    def test_heartbeat_raises_after_consecutive_timeouts(self) -> None:
        now = 100.0
        sent = []
        events = []

        def clock() -> float:
            return now

        monitor = HeartbeatMonitor(
            "/dev/ttyAMA1",
            sent.append,
            HeartbeatConfig(command="??", interval_s=0.1, timeout_s=1.0, max_missed=2),
            clock=clock,
        )
        monitor.tick(events.append)
        now = 101.1
        monitor.tick(events.append)
        now = 101.3
        monitor.tick(events.append)
        now = 102.4
        with self.assertRaises(HeartbeatLost):
            monitor.tick(events.append)
        self.assertEqual([event.kind for event in events if event.kind == "timeout"], ["timeout", "timeout"])

    def test_boot_listener_defaults_accept_real_start_after_drain(self) -> None:
        script = (ROOT / "scripts" / "run_start_listener.sh").read_text(encoding="utf-8")
        daemon = (ROOT / "scripts" / "phase14_start_signal_daemon.py").read_text(encoding="utf-8")
        service = (ROOT / "systemd" / "combat-robot-start-listener.service").read_text(encoding="utf-8")
        self.assertIn('--heartbeat-command "${COMBAT_ROBOT_HEARTBEAT_COMMAND:-??}"', script)
        self.assertIn("  --once \\", script)
        self.assertIn("--start-on-heartbeat-ok", script)
        self.assertIn('--startup-drain-s "${COMBAT_ROBOT_STARTUP_DRAIN_S:-4.0}"', script)
        self.assertIn('--ignore-start-window-s "${COMBAT_ROBOT_IGNORE_START_WINDOW_S:-0.0}"', script)
        self.assertIn("/opt/combat_robot/scripts/run_live_mission.sh", script)
        self.assertIn("if args.heartbeat_on_open:", daemon)
        self.assertIn('parser.add_argument("--start-on-heartbeat-ok", action="store_true")', daemon)
        self.assertIn('event.kind == "ok" and args.start_on_heartbeat_ok', daemon)
        self.assertIn("heartbeat_monitors[source.port].tick(on_heartbeat_event)", daemon)
        self.assertIn("mission_nonzero_suppressed_restart", daemon)
        self.assertIn("ExecStart=/bin/su - root -c /opt/combat_robot/scripts/run_start_listener.sh", service)
        self.assertIn("Restart=on-failure", service)
        self.assertIn("RestartSec=5s", service)


if __name__ == "__main__":
    unittest.main()
