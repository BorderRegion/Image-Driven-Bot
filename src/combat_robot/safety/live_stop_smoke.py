from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from combat_robot.control.serial_comm import CommandRecord, SerialComm, SerialConfig

from .preflight import PreflightReport, run_live_readiness_preflight


LIVE_CONFIRM_FLAG = "--i-understand-this-can-move-robot"
OPERATOR_SAFE_FLAG = "--operator-confirms-robot-is-safe"


class LiveStopSmokeError(RuntimeError):
    def __init__(self, message: str, preflight: PreflightReport | None = None):
        super().__init__(message)
        self.preflight = preflight


@dataclass(frozen=True)
class LiveStopSmokeResult:
    live: bool
    port: str
    baud: int
    preflight: PreflightReport
    command: str
    dry_run: bool
    history_len: int

    def to_dict(self) -> dict[str, object]:
        return {
            "live": self.live,
            "port": self.port,
            "baud": self.baud,
            "preflight_ready": self.preflight.ready,
            "command": self.command,
            "dry_run": self.dry_run,
            "history_len": self.history_len,
        }


RobotFactory = Callable[[SerialConfig], SerialComm]


def run_live_stop_smoke(
    root: str | Path,
    port: str = "/dev/ttyAMA0",
    baud: int = 115200,
    live: bool = False,
    danger_confirmed: bool = False,
    operator_safe_confirmed: bool = False,
    board_preflight: bool = False,
    robot_factory: RobotFactory = SerialComm,
) -> LiveStopSmokeResult:
    """Run the narrowest possible serial smoke: one STOP command only.

    In live mode this function requires two independent confirmation flags and
    always runs board-level preflight before constructing the serial object.
    """

    if live and not danger_confirmed:
        raise LiveStopSmokeError(f"{LIVE_CONFIRM_FLAG} is required with live stop smoke")
    if live and not operator_safe_confirmed:
        raise LiveStopSmokeError(f"{OPERATOR_SAFE_FLAG} is required with live stop smoke")

    effective_board_preflight = board_preflight or live
    preflight = run_live_readiness_preflight(root, board_checks=effective_board_preflight)
    if not preflight.ready:
        names = ", ".join(check.name for check in preflight.required_failures)
        raise LiveStopSmokeError(f"preflight not ready: {names}", preflight=preflight)

    robot = robot_factory(SerialConfig(port=port, baud=baud, dry_run=not live))
    with robot:
        record: CommandRecord = robot.stop()

    return LiveStopSmokeResult(
        live=live,
        port=port,
        baud=baud,
        preflight=preflight,
        command=record.command,
        dry_run=record.dry_run,
        history_len=len(robot.history),
    )


def render_live_stop_smoke_result(result: LiveStopSmokeResult) -> str:
    mode = "LIVE" if result.live else "DRY_RUN"
    return "\n".join(
        [
            "Live stop smoke",
            f"- mode: {mode}",
            f"- port: {result.port}",
            f"- baud: {result.baud}",
            f"- preflight ready: {result.preflight.ready}",
            f"- command: {result.command}",
            f"- command dry_run: {result.dry_run}",
            f"- history length: {result.history_len}",
        ]
    )


def build_success_evidence(result: LiveStopSmokeResult) -> dict[str, object]:
    return {
        "schema_version": 1,
        "event": "live_stop_smoke",
        "status": "completed",
        "created_at_unix": time.time(),
        "result": result.to_dict(),
        "preflight": result.preflight.to_dict(),
    }


def build_refusal_evidence(
    root: str | Path,
    port: str,
    baud: int,
    live: bool,
    board_preflight: bool,
    reason: str,
    preflight: PreflightReport | None = None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "event": "live_stop_smoke",
        "status": "refused",
        "created_at_unix": time.time(),
        "request": {
            "root": str(root),
            "port": port,
            "baud": baud,
            "live": live,
            "board_preflight": board_preflight,
        },
        "reason": reason,
        "preflight": None if preflight is None else preflight.to_dict(),
    }


def write_live_stop_smoke_evidence(record: dict[str, object], out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    created = float(record.get("created_at_unix", time.time()))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(created))
    millis = int((created - int(created)) * 1000)
    status = str(record.get("status", "unknown")).replace("/", "_")
    path = directory / f"live_stop_smoke_{stamp}_{millis:03d}_{status}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return path
