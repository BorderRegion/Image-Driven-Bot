#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.safety.safety_monitor import SafetyMonitor, SafetyMonitorConfig


def main() -> int:
    now = 100.0

    def clock() -> float:
        return now

    robot = SerialComm(SerialConfig(dry_run=True))
    monitor = SafetyMonitor(
        robot,
        SafetyMonitorConfig(camera_timeout_s=1.0, state_timeout_s=5.0, serial_error_timeout_s=0.0),
        clock=clock,
    )
    monitor.record_frame(now)
    monitor.record_state("search_pillar", now)

    ok = monitor.check(now + 0.5)
    print("fresh:", ok.safe, ok.reason, ok.command)
    assert ok.safe

    stale = monitor.check(now + 1.2)
    print("stale_camera:", stale.safe, stale.reason, stale.command)
    assert not stale.safe
    assert stale.command == "st"
    assert [record.command for record in robot.history] == ["st"]

    repeated = monitor.check(now + 2.0)
    print("repeated:", repeated.safe, repeated.reason, repeated.command)
    assert not repeated.safe
    assert [record.command for record in robot.history] == ["st"]

    print("safety smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
