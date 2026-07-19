from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from combat_robot.control.serial_comm import SerialComm


@dataclass(frozen=True)
class SafetyMonitorConfig:
    camera_timeout_s: float = 1.0
    state_timeout_s: float = 30.0
    serial_error_timeout_s: float = 0.0


@dataclass(frozen=True)
class SafetyEvent:
    safe: bool
    reason: str
    command: str | None = None


class SafetyMonitor:
    """Independent dry-run friendly safety monitor.

    It tracks external heartbeats and issues one bounded stop command when a
    safety condition trips. Live serial is refused unless `allow_live=True` is
    explicit.
    """

    def __init__(
        self,
        robot: SerialComm,
        config: SafetyMonitorConfig | None = None,
        clock: Callable[[], float] | None = None,
        allow_live: bool = False,
    ):
        if not robot.config.dry_run and not allow_live:
            raise RuntimeError("SafetyMonitor refuses live serial unless allow_live=True")
        self.robot = robot
        self.config = config or SafetyMonitorConfig()
        self.clock = clock or time.monotonic
        now = self.clock()
        self.last_frame_time = now
        self.last_state_change_time = now
        self.current_state: str | None = None
        self.serial_error_time: float | None = None
        self.tripped_reason: str | None = None

    def record_frame(self, now: float | None = None) -> None:
        self.last_frame_time = self._now(now)

    def record_state(self, state: str, now: float | None = None) -> None:
        current_time = self._now(now)
        if state != self.current_state:
            self.current_state = state
            self.last_state_change_time = current_time

    def record_serial_ok(self) -> None:
        self.serial_error_time = None

    def record_serial_error(self, now: float | None = None) -> None:
        self.serial_error_time = self._now(now)

    def check(self, now: float | None = None) -> SafetyEvent:
        current_time = self._now(now)
        if self.tripped_reason is not None:
            return SafetyEvent(False, self.tripped_reason)

        reason = self._detect_reason(current_time)
        if reason is None:
            return SafetyEvent(True, "ok")

        self.tripped_reason = reason
        record = self.robot.stop()
        return SafetyEvent(False, reason, record.command)

    def _detect_reason(self, now: float) -> str | None:
        if now - self.last_frame_time > self.config.camera_timeout_s:
            return "camera frame timeout"
        if self.current_state is not None and now - self.last_state_change_time > self.config.state_timeout_s:
            return f"state timeout: {self.current_state}"
        if self.serial_error_time is not None and now - self.serial_error_time >= self.config.serial_error_timeout_s:
            return "serial error"
        return None

    def _now(self, now: float | None = None) -> float:
        return self.clock() if now is None else now
