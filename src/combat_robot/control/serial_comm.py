from __future__ import annotations

import time
from dataclasses import dataclass, field


ACTION_TO_CODE = {
    "chop": "pk",
    "thrust": "cj",
    "劈砍": "pk",
    "刺击": "cj",
    "pk": "pk",
    "cj": "cj",
}

VOICE_TO_CODE = {
    (1, "chop"): "vc11",
    (1, "thrust"): "vc12",
    (2, "chop"): "vc21",
    (2, "thrust"): "vc22",
}


@dataclass(frozen=True)
class SerialConfig:
    port: str = "/dev/ttyAMA0"
    baud: int = 115200
    timeout_s: float = 1.0
    dry_run: bool = True
    stop_code: str = "st"
    wait_for_ok: bool = True
    ack_timeout_s: float = 5.0
    reset_input_before_write: bool = True


@dataclass(frozen=True)
class CommandRecord:
    timestamp: float
    command: str
    dry_run: bool
    ack_ok: bool | None = None
    response: str | None = None


@dataclass
class SerialComm:
    config: SerialConfig = field(default_factory=SerialConfig)
    _serial: object | None = field(default=None, init=False, repr=False)
    history: list[CommandRecord] = field(default_factory=list, init=False)

    def open(self) -> None:
        if self.config.dry_run:
            return
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("pyserial is required when dry_run=False") from exc
        self._serial = serial.Serial(self.config.port, self.config.baud, timeout=self.config.timeout_s)
        time.sleep(0.2)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> "SerialComm":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def send_text(self, command: str, ack_timeout_s: float | None = None) -> CommandRecord:
        if not command or "\n" in command or "\r" in command:
            raise ValueError(f"invalid one-line robot command: {command!r}")
        if self.config.dry_run:
            record = CommandRecord(time.time(), command, self.config.dry_run)
            self.history.append(record)
            return record
        if self._serial is None:
            self.open()
        assert self._serial is not None
        if self.config.reset_input_before_write:
            reset = getattr(self._serial, "reset_input_buffer", None)
            if reset is not None:
                reset()
        self._serial.write((command + "\n").encode("utf-8"))
        self._serial.flush()
        ack_ok = None
        response = None
        if self.config.wait_for_ok:
            response = self._wait_for_ok(ack_timeout_s or self.config.ack_timeout_s)
            ack_ok = response == "OK"
            if not ack_ok:
                raise TimeoutError(f"robot command {command!r} did not receive OK, last response={response!r}")
        record = CommandRecord(time.time(), command, self.config.dry_run, ack_ok, response)
        self.history.append(record)
        return record

    def motion_set(self, number: int) -> CommandRecord:
        if number < 0 or number > 9:
            raise ValueError("motion set number must be in 0..9 until protocol is confirmed")
        return self.send_text(str(number))

    def motion_run(self, action: str) -> CommandRecord:
        return self.send_text(ACTION_TO_CODE.get(action, action))

    def attack(self, action: str) -> CommandRecord:
        code = ACTION_TO_CODE.get(action)
        if code is None:
            raise ValueError(f"unsupported attack action: {action!r}")
        return self.send_text(code)

    def voice(self, position_id: int, action: str) -> CommandRecord:
        action_key = _action_key(action)
        code = VOICE_TO_CODE.get((int(position_id), action_key))
        if code is None:
            raise ValueError(f"unsupported voice task: position={position_id!r}, action={action!r}")
        return self.send_text(code)

    def move_forward(self, ms: int = 500) -> CommandRecord:
        return self._timed("fw", ms)

    def move_backward(self, ms: int = 500) -> CommandRecord:
        return self._timed("bw", ms)

    def turn_left(self, ms: int = 300) -> CommandRecord:
        return self._timed("cc", ms)

    def turn_right(self, ms: int = 300) -> CommandRecord:
        return self._timed("cw", ms)

    def turn_left_90(self) -> CommandRecord:
        return self.send_text("n90")

    def turn_right_90(self) -> CommandRecord:
        return self.send_text("s90")

    def move_control(self, angle: int, speed: int, turn: int, ms: int) -> CommandRecord:
        if angle < 0 or angle > 360:
            raise ValueError("move_control angle must be in 0..360 degrees")
        if speed < 0 or speed > 100:
            raise ValueError("move_control speed must be in 0..100")
        if turn < -1000 or turn > 1000:
            raise ValueError("move_control turn must be in -1000..1000")
        if ms <= 0 or ms > 30000:
            raise ValueError("move_control duration must be 1..30000 ms")
        command = f"mv{int(angle)},{int(speed)},{int(turn)},{int(ms)}"
        return self.send_text(command, ack_timeout_s=max(self.config.ack_timeout_s, (ms / 1000.0) + 3.0))

    def stop(self) -> CommandRecord:
        return self.send_text(self.config.stop_code)

    def _timed(self, prefix: str, ms: int) -> CommandRecord:
        if ms <= 0 or ms > 30000:
            raise ValueError("movement duration must be 1..30000 ms")
        return self.send_text(f"{prefix}{int(ms)}", ack_timeout_s=max(self.config.ack_timeout_s, (ms / 1000.0) + 3.0))

    def _wait_for_ok(self, timeout_s: float) -> str | None:
        assert self._serial is not None
        deadline = time.monotonic() + timeout_s
        last_response = None
        while time.monotonic() < deadline:
            line = self._serial.readline()
            if not line:
                continue
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            last_response = text
            if text == "OK":
                return text
        return last_response


def _action_key(action: str) -> str:
    code = ACTION_TO_CODE.get(action, action)
    if code == "pk":
        return "chop"
    if code == "cj":
        return "thrust"
    return action
