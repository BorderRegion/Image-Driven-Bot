#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.start_signal import (
    HeartbeatConfig,
    HeartbeatLost,
    HeartbeatMonitor,
    IterableLineSource,
    SerialLineSource,
    StartSignalTimeout,
    wait_for_start_signal,
    wait_for_start_signal_from_sources,
)


def write_jsonl(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def run_mission(command: str, root: Path, log_path: Path, trigger=None) -> int:
    if not command:
        write_jsonl(log_path, {"event": "mission_skipped", "timestamp": time.time(), "reason": "empty command"})
        return 0
    env = os.environ.copy()
    src = str(root / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    trigger_data = None if trigger is None else trigger.to_dict()
    if trigger is not None and trigger.source:
        env["COMBAT_ROBOT_TRIGGER_SOURCE"] = trigger.source
    stdout_path = log_path.parent / "mission_stdout.log"
    stderr_path = log_path.parent / "mission_stderr.log"
    write_jsonl(
        log_path,
        {
            "event": "mission_start",
            "timestamp": time.time(),
            "command": command,
            "trigger": trigger_data,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        },
    )
    with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout_handle, stderr_path.open(
        "w",
        encoding="utf-8",
        errors="replace",
    ) as stderr_handle:
        completed = subprocess.run(command, shell=True, cwd=str(root), env=env, stdout=stdout_handle, stderr=stderr_handle)
    write_jsonl(
        log_path,
        {
            "event": "mission_exit",
            "timestamp": time.time(),
            "command": command,
            "returncode": completed.returncode,
            "trigger": trigger_data,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        },
    )
    return completed.returncode


def parse_ports(port_args: list[str] | None, ports_arg: str | None) -> list[str]:
    ports: list[str] = []
    if ports_arg:
        ports.extend(item.strip() for item in ports_arg.split(",") if item.strip())
    if port_args:
        ports.extend(item.strip() for item in port_args if item.strip())
    if not ports:
        ports.append("/dev/ttyAMA0")

    deduped: list[str] = []
    for port in ports:
        if port not in deduped:
            deduped.append(port)
    return deduped


def console_tty_names() -> set[str]:
    try:
        text = Path("/proc/cmdline").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return set()
    names = set()
    for match in re.finditer(r"(?:^|\s)console=([^,\s]+)", text):
        names.add(Path(match.group(1)).name)
    return names


def is_console_port(port: str) -> bool:
    return Path(port).name in console_tty_names()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--port", action="append", help="serial port to monitor; can be repeated")
    parser.add_argument("--ports", help="comma-separated serial ports to monitor")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "start_listener")
    parser.add_argument("--mission-command", default="")
    parser.add_argument("--start-on-ready", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--wait-timeout", type=float, default=None)
    parser.add_argument("--heartbeat-on-open", action="store_true")
    parser.add_argument("--heartbeat-command", default="??")
    parser.add_argument("--heartbeat-interval-s", type=float, default=0.0)
    parser.add_argument("--heartbeat-timeout-s", type=float, default=2.0)
    parser.add_argument("--heartbeat-max-missed", type=int, default=3)
    parser.add_argument("--start-on-heartbeat-ok", action="store_true")
    parser.add_argument("--fake-lines", nargs="*", help="test-only input lines; does not open serial")
    parser.add_argument("--open-retry-s", type=float, default=3.0)
    parser.add_argument("--allow-console-ports", action="store_true")
    parser.add_argument("--wake-on-open-newline", action="store_true")
    parser.add_argument("--wake-interval-s", type=float, default=0.0)
    parser.add_argument("--wake-until-s", type=float, default=0.0)
    parser.add_argument("--reset-input-on-open", action="store_true")
    parser.add_argument("--startup-drain-s", type=float, default=0.0)
    parser.add_argument("--ignore-start-window-s", type=float, default=0.0)
    parser.add_argument("--ack-first-start", action="store_true")
    args = parser.parse_args()

    log_path = args.out_dir / "start_listener.jsonl"
    ports = parse_ports(args.port, args.ports)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        log_path,
        {
            "event": "daemon_start",
            "timestamp": time.time(),
            "ports": ports,
            "baud": args.baud,
            "start_on_ready": args.start_on_ready,
            "fake_lines": args.fake_lines is not None,
            "mission_command": args.mission_command,
            "heartbeat_command": args.heartbeat_command,
            "heartbeat_interval_s": args.heartbeat_interval_s,
            "heartbeat_timeout_s": args.heartbeat_timeout_s,
            "heartbeat_max_missed": args.heartbeat_max_missed,
            "start_on_heartbeat_ok": args.start_on_heartbeat_ok,
        },
    )

    heartbeat_monitors: dict[str, HeartbeatMonitor] = {}
    heartbeat_ready_sources: set[str] = set()

    def on_heartbeat_event(event) -> None:
        if event.kind == "ok":
            heartbeat_ready_sources.add(event.source)
        write_jsonl(log_path, {"event": "heartbeat", **event.to_dict()})
        print(f"heartbeat source={event.source} kind={event.kind} missed={event.missed}", flush=True)

    def on_event(event) -> None:
        write_jsonl(log_path, {"event": "serial_line", **event.to_dict()})
        source = f" source={event.source}" if event.source else ""
        print(f"serial_line{source} kind={event.kind} raw={event.raw_line!r}", flush=True)
        if event.source and event.source in heartbeat_monitors:
            heartbeat_monitors[event.source].observe_event(event, on_heartbeat_event)

    while True:
        if args.fake_lines is not None:
            source = IterableLineSource(args.fake_lines)
            try:
                event = wait_for_start_signal(
                    source.read_line,
                    timeout_s=args.wait_timeout if args.wait_timeout is not None else 0.5,
                    start_on_ready=args.start_on_ready,
                    on_event=on_event,
                    sleep_s=0.01,
                )
            except StartSignalTimeout as exc:
                write_jsonl(log_path, {"event": "wait_timeout", "timestamp": time.time(), "reason": str(exc)})
                return 2
        else:
            sources = []
            skipped_ports = []
            for port in ports:
                if is_console_port(port) and not args.allow_console_ports:
                    skipped_ports.append(port)
                    write_jsonl(
                        log_path,
                        {
                            "event": "serial_skipped_console_port",
                            "timestamp": time.time(),
                            "port": port,
                        },
                    )
                    print(f"serial_skipped_console_port port={port}", flush=True)
                    continue
                source = SerialLineSource(port, args.baud, timeout_s=0.1)
                try:
                    source.open()
                except Exception as exc:
                    write_jsonl(
                        log_path,
                        {
                            "event": "serial_open_failed",
                            "timestamp": time.time(),
                            "port": port,
                            "error": repr(exc),
                        },
                    )
                    print(f"serial_open_failed port={port} error={exc!r}", flush=True)
                    continue
                write_jsonl(log_path, {"event": "serial_opened", "timestamp": time.time(), "port": port})
                if args.reset_input_on_open:
                    source.reset_input_buffer()
                    write_jsonl(log_path, {"event": "serial_input_reset", "timestamp": time.time(), "port": port})
                if args.startup_drain_s > 0:
                    drained = 0
                    drain_until = time.monotonic() + args.startup_drain_s
                    while time.monotonic() < drain_until:
                        line = source.read_line()
                        if line is not None and line != "":
                            drained += 1
                    if args.reset_input_on_open:
                        source.reset_input_buffer()
                        write_jsonl(log_path, {"event": "serial_input_reset", "timestamp": time.time(), "port": port, "reason": "post_startup_drain"})
                    write_jsonl(
                        log_path,
                        {
                            "event": "serial_startup_drain",
                            "timestamp": time.time(),
                            "port": port,
                            "duration_s": args.startup_drain_s,
                            "drained_lines": drained,
                        },
                    )
                if args.wake_on_open_newline:
                    source.write_line("")
                    write_jsonl(log_path, {"event": "serial_wake_sent", "timestamp": time.time(), "port": port})
                sources.append(source)

            if not sources:
                write_jsonl(
                    log_path,
                    {
                        "event": "no_serial_ports_open",
                        "timestamp": time.time(),
                        "ports": ports,
                        "skipped_ports": skipped_ports,
                        "retry_s": args.open_retry_s,
                    },
                )
                time.sleep(args.open_retry_s)
                continue

            def make_reader(source: SerialLineSource):
                def read_line() -> str | None:
                    try:
                        return source.read_line()
                    except Exception as exc:
                        write_jsonl(
                            log_path,
                            {
                                "event": "serial_read_failed",
                                "timestamp": time.time(),
                                "port": source.port,
                                "error": repr(exc),
                            },
                        )
                        return None

                return read_line

            first_start_acked: set[str] = set()
            last_wake = {source.port: time.monotonic() for source in sources}
            wake_until = time.monotonic() + args.wake_until_s if args.wake_until_s > 0 else None
            ignore_start_until = time.monotonic() + args.ignore_start_window_s
            heartbeat_monitors = {}
            heartbeat_ready_sources.clear()
            if args.heartbeat_interval_s > 0 or args.heartbeat_on_open:
                heartbeat_config = HeartbeatConfig(
                    command=args.heartbeat_command,
                    interval_s=args.heartbeat_interval_s if args.heartbeat_interval_s > 0 else 3600.0,
                    timeout_s=args.heartbeat_timeout_s,
                    max_missed=max(1, args.heartbeat_max_missed),
                )
                for source in sources:
                    heartbeat_monitors[source.port] = HeartbeatMonitor(
                        source.port,
                        lambda command, serial_source=source: serial_source.write_line(command),
                        heartbeat_config,
                    )
                    if args.heartbeat_on_open:
                        heartbeat_monitors[source.port].tick(on_heartbeat_event)

            def is_real_trigger(event) -> bool:
                if event.kind == "ok" and args.start_on_heartbeat_ok and event.source in heartbeat_ready_sources:
                    return True
                if event.kind == "ready":
                    return args.start_on_ready
                if event.kind != "start":
                    return False
                if time.monotonic() < ignore_start_until:
                    for source in sources:
                        if source.port == event.source:
                            source.write_line(args.heartbeat_command)
                            last_wake[source.port] = time.monotonic()
                            write_jsonl(
                                log_path,
                                {
                                    "event": "startup_start_heartbeat_sent",
                                    "timestamp": time.time(),
                                    "port": event.source,
                                    "command": args.heartbeat_command,
                                },
                            )
                            break
                    write_jsonl(
                        log_path,
                        {
                            "event": "start_ignored_startup_window",
                            "timestamp": time.time(),
                            "port": event.source,
                            "raw_line": event.raw_line,
                            "ignore_start_window_s": args.ignore_start_window_s,
                        },
                    )
                    print(f"start_ignored_startup_window port={event.source}", flush=True)
                    return False
                if args.ack_first_start and event.source and event.source not in first_start_acked:
                    first_start_acked.add(event.source)
                    for source in sources:
                        if source.port == event.source:
                            source.write_line(args.heartbeat_command)
                            write_jsonl(
                                log_path,
                                {
                                    "event": "start_handshake_acked",
                                    "timestamp": time.time(),
                                    "port": event.source,
                                    "raw_line": event.raw_line,
                                    "command": args.heartbeat_command,
                                },
                            )
                            print(f"start_handshake_acked port={event.source}", flush=True)
                            break
                    return False
                return True

            def wake_idle() -> None:
                if args.wake_interval_s <= 0:
                    pass
                else:
                    if wake_until is None or time.monotonic() <= wake_until:
                        now = time.monotonic()
                        for source in sources:
                            if now - last_wake[source.port] < args.wake_interval_s:
                                continue
                            source.write_line("")
                            last_wake[source.port] = now
                            write_jsonl(log_path, {"event": "serial_wake_sent", "timestamp": time.time(), "port": source.port})
                for monitor in heartbeat_monitors.values():
                    monitor.tick(on_heartbeat_event)

            try:
                event = wait_for_start_signal_from_sources(
                    [(source.port, make_reader(source)) for source in sources],
                    timeout_s=args.wait_timeout,
                    start_on_ready=args.start_on_ready,
                    on_event=on_event,
                    is_trigger=is_real_trigger,
                    on_idle=wake_idle,
                )
            except StartSignalTimeout as exc:
                write_jsonl(log_path, {"event": "wait_timeout", "timestamp": time.time(), "reason": str(exc)})
                return 2
            except HeartbeatLost as exc:
                write_jsonl(
                    log_path,
                    {
                        "event": "serial_health_restart",
                        "timestamp": time.time(),
                        "reason": str(exc),
                        "retry_s": args.open_retry_s,
                    },
                )
                time.sleep(args.open_retry_s)
                continue
            except Exception as exc:
                write_jsonl(
                    log_path,
                    {
                        "event": "serial_health_restart",
                        "timestamp": time.time(),
                        "reason": repr(exc),
                        "retry_s": args.open_retry_s,
                    },
                )
                time.sleep(args.open_retry_s)
                continue
            finally:
                for source in sources:
                    source.close()
                heartbeat_monitors = {}

        write_jsonl(log_path, {"event": "start_triggered", "timestamp": time.time(), "trigger": event.to_dict()})
        source = f" from {event.source}" if event.source else ""
        print(f"start_triggered by {event.kind}{source}", flush=True)
        code = run_mission(args.mission_command, args.root, log_path, trigger=event)
        if args.once or args.fake_lines is not None:
            if args.once and args.mission_command and code != 0:
                write_jsonl(
                    log_path,
                    {
                        "event": "mission_nonzero_suppressed_restart",
                        "timestamp": time.time(),
                        "returncode": code,
                        "reason": "once mode treats a completed mission attempt as handled so systemd does not restart it from the beginning",
                    },
                )
                return 0
            return code


if __name__ == "__main__":
    raise SystemExit(main())
