from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence


@dataclass(frozen=True)
class StartSignalEvent:
    kind: str
    raw_line: str
    timestamp: float
    source: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "kind": self.kind,
            "raw_line": self.raw_line,
            "timestamp": self.timestamp,
        }
        if self.source is not None:
            data["source"] = self.source
        return data


class StartSignalTimeout(TimeoutError):
    pass


class HeartbeatLost(RuntimeError):
    pass


@dataclass(frozen=True)
class HeartbeatConfig:
    command: str = "??"
    interval_s: float = 2.0
    timeout_s: float = 2.0
    max_missed: int = 3


@dataclass(frozen=True)
class HeartbeatEvent:
    kind: str
    source: str
    timestamp: float
    command: str
    missed: int = 0
    latency_s: float | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "kind": self.kind,
            "source": self.source,
            "timestamp": self.timestamp,
            "command": self.command,
            "missed": self.missed,
        }
        if self.latency_s is not None:
            data["latency_s"] = self.latency_s
        return data


class HeartbeatMonitor:
    def __init__(
        self,
        source: str,
        write_command: Callable[[str], None],
        config: HeartbeatConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.source = source
        self.write_command = write_command
        self.config = config or HeartbeatConfig()
        self.clock = clock
        self.pending_since: float | None = None
        self.next_due = self.clock()
        self.missed = 0

    def tick(self, on_event: Callable[[HeartbeatEvent], None] | None = None) -> None:
        now = self.clock()
        if self.pending_since is not None and now - self.pending_since >= self.config.timeout_s:
            self.missed += 1
            self.pending_since = None
            self.next_due = now + self.config.interval_s
            self._emit("timeout", now, on_event)
            if self.missed >= self.config.max_missed:
                self._emit("lost", now, on_event)
                raise HeartbeatLost(f"{self.source} missed {self.missed} heartbeat OK replies")

        if self.pending_since is None and now >= self.next_due:
            self.write_command(self.config.command)
            self.pending_since = now
            self._emit("sent", now, on_event)

    def observe_event(self, event: StartSignalEvent, on_event: Callable[[HeartbeatEvent], None] | None = None) -> None:
        if event.kind != "ok":
            return
        now = self.clock()
        if self.pending_since is None:
            self._emit("unexpected_ok", now, on_event)
            return
        latency = now - self.pending_since
        self.pending_since = None
        self.missed = 0
        self.next_due = now + self.config.interval_s
        self._emit("ok", now, on_event, latency_s=latency)

    def _emit(
        self,
        kind: str,
        now: float,
        on_event: Callable[[HeartbeatEvent], None] | None,
        latency_s: float | None = None,
    ) -> None:
        if on_event is None:
            return
        on_event(
            HeartbeatEvent(
                kind=kind,
                source=self.source,
                timestamp=time.time(),
                command=self.config.command,
                missed=self.missed,
                latency_s=latency_s,
            )
        )


def parse_start_signal_line(line: str, now: float | None = None, source: str | None = None) -> StartSignalEvent:
    raw = line.strip()
    upper = raw.upper()
    timestamp = time.time() if now is None else now
    if upper == "START":
        kind = "start"
    elif upper.startswith("READY"):
        kind = "ready"
    elif upper == "OK":
        kind = "ok"
    elif upper == "STOP":
        kind = "stop"
    elif raw:
        kind = "unknown"
    else:
        kind = "empty"
    return StartSignalEvent(kind=kind, raw_line=raw, timestamp=timestamp, source=source)


def wait_for_start_signal(
    read_line: Callable[[], str | None],
    timeout_s: float | None = None,
    start_on_ready: bool = False,
    on_event: Callable[[StartSignalEvent], None] | None = None,
    is_trigger: Callable[[StartSignalEvent], bool] | None = None,
    on_idle: Callable[[], None] | None = None,
    sleep_s: float = 0.02,
    clock: Callable[[], float] = time.monotonic,
) -> StartSignalEvent:
    return wait_for_start_signal_from_sources(
        [("default", read_line)],
        timeout_s=timeout_s,
        start_on_ready=start_on_ready,
        on_event=on_event,
        is_trigger=is_trigger,
        on_idle=on_idle,
        sleep_s=sleep_s,
        clock=clock,
        include_default_source=False,
    )


def wait_for_start_signal_from_sources(
    readers: Sequence[tuple[str, Callable[[], str | None]]],
    timeout_s: float | None = None,
    start_on_ready: bool = False,
    on_event: Callable[[StartSignalEvent], None] | None = None,
    is_trigger: Callable[[StartSignalEvent], bool] | None = None,
    on_idle: Callable[[], None] | None = None,
    sleep_s: float = 0.02,
    clock: Callable[[], float] = time.monotonic,
    include_default_source: bool = True,
) -> StartSignalEvent:
    if not readers:
        raise ValueError("at least one line source is required")
    trigger = is_trigger or (lambda event: event.kind == "start" or (start_on_ready and event.kind == "ready"))
    deadline = None if timeout_s is None else clock() + timeout_s
    while True:
        if deadline is not None and clock() >= deadline:
            raise StartSignalTimeout("timed out waiting for START")
        saw_line = False
        for name, read_line in readers:
            line = read_line()
            if line is None or line == "":
                continue
            saw_line = True
            source = name if include_default_source else None
            event = parse_start_signal_line(line, source=source)
            if on_event is not None:
                on_event(event)
            if trigger(event):
                return event
        if not saw_line:
            if on_idle is not None:
                on_idle()
            time.sleep(sleep_s)


class IterableLineSource:
    def __init__(self, lines: Iterable[str]):
        self._lines = iter(lines)

    def read_line(self) -> str | None:
        try:
            return next(self._lines)
        except StopIteration:
            return None


class SerialLineSource:
    def __init__(self, port: str, baud: int, timeout_s: float = 1.0):
        self.port = port
        self.baud = baud
        self.timeout_s = timeout_s
        self._serial = None

    def open(self) -> None:
        if self._serial is not None:
            return
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("pyserial is required for serial start listener") from exc
        self._serial = serial.Serial(self.port, self.baud, timeout=self.timeout_s)
        time.sleep(0.2)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> "SerialLineSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def write_line(self, text: str) -> None:
        if self._serial is None:
            self.open()
        assert self._serial is not None
        self._serial.write((text + "\n").encode("utf-8"))
        self._serial.flush()

    def reset_input_buffer(self) -> None:
        if self._serial is None:
            self.open()
        assert self._serial is not None
        reset = getattr(self._serial, "reset_input_buffer", None)
        if reset is not None:
            reset()

    def read_line(self) -> str | None:
        if self._serial is None:
            self.open()
        assert self._serial is not None
        data = self._serial.readline()
        if not data:
            return None
        return data.decode("utf-8", errors="replace").strip()
