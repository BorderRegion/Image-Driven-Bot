from __future__ import annotations

import importlib
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    ok: bool
    detail: str
    required: bool = True

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS"
        return "FAIL" if self.required else "WARN"

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "ok": self.ok,
            "required": self.required,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PreflightReport:
    root: str
    board_checks: bool
    checks: list[PreflightCheck] = field(default_factory=list)

    @property
    def required_failures(self) -> list[PreflightCheck]:
        return [check for check in self.checks if check.required and not check.ok]

    @property
    def warnings(self) -> list[PreflightCheck]:
        return [check for check in self.checks if not check.required and not check.ok]

    @property
    def ready(self) -> bool:
        return not self.required_failures

    def to_dict(self) -> dict[str, object]:
        return {
            "root": self.root,
            "board_checks": self.board_checks,
            "ready": self.ready,
            "required_failures": len(self.required_failures),
            "warnings": len(self.warnings),
            "checks": [check.to_dict() for check in self.checks],
        }


REQUIRED_PROJECT_FILES = (
    "config/system_config.yaml",
    "config/thresholds.yaml",
    "config/task_mapping.yaml",
    "config/serial_protocol.yaml",
    "systemd/combat-robot-start-listener.service",
    "src/combat_robot/config_utils.py",
    "src/combat_robot/control/serial_comm.py",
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
    "scripts/phase3_serial_smoke.py",
    "scripts/phase4_integrated_camera_dry_run.py",
    "scripts/phase10_state_scenario_dry_run.py",
    "scripts/phase11_live_readiness_preflight.py",
    "scripts/phase12_live_stop_smoke.py",
    "scripts/phase14_start_signal_daemon.py",
    "scripts/phase15_combat_live_mission.py",
    "scripts/run_live_mission.sh",
    "scripts/run_start_listener.sh",
    "scripts/install_start_listener_service.sh",
)


def run_live_readiness_preflight(root: str | Path, board_checks: bool = False) -> PreflightReport:
    project_root = Path(root)
    checks: list[PreflightCheck] = []

    checks.append(_exists_check("project root", project_root))
    checks.extend(_project_file_checks(project_root))

    system_config = _load_simple_yaml(project_root / "config" / "system_config.yaml")
    serial_protocol = _load_simple_yaml(project_root / "config" / "serial_protocol.yaml")

    checks.extend(_config_safety_checks(system_config, serial_protocol))
    checks.extend(_live_gate_checks(project_root))
    checks.extend(_import_checks())
    checks.extend(_runtime_guard_checks())

    if board_checks:
        checks.extend(_board_path_checks(system_config))
        checks.extend(_board_console_port_checks(system_config))
        checks.extend(_board_dependency_checks(system_config))

    return PreflightReport(str(project_root), board_checks, checks)


def render_preflight_report(report: PreflightReport) -> str:
    lines = [
        "Live readiness preflight",
        f"- root: {report.root}",
        f"- board checks: {report.board_checks}",
        f"- status: {'READY' if report.ready else 'NOT_READY'}",
        f"- required failures: {len(report.required_failures)}",
        f"- warnings: {len(report.warnings)}",
        "- checks:",
    ]
    for check in report.checks:
        required = "required" if check.required else "advisory"
        lines.append(f"  [{check.status}] {check.name} ({required}) - {check.detail}")
    return "\n".join(lines)


def _project_file_checks(root: Path) -> list[PreflightCheck]:
    return [_exists_check(f"required file {relative}", root / relative) for relative in REQUIRED_PROJECT_FILES]


def _config_safety_checks(system_config: dict[str, Any], serial_protocol: dict[str, Any]) -> list[PreflightCheck]:
    checks: list[PreflightCheck] = []
    dry_run_default = _get(system_config, "serial", "dry_run_default")
    checks.append(
        PreflightCheck(
            "serial dry_run_default",
            dry_run_default is True,
            f"value={dry_run_default!r}; expected true before live smoke",
        )
    )

    stop_code = _get(system_config, "serial", "stop_code")
    protocol_stop = _get(serial_protocol, "commands", "stop")
    checks.append(
        PreflightCheck(
            "stop code configured",
            isinstance(stop_code, str) and bool(stop_code) and stop_code == protocol_stop,
            f"system_config={stop_code!r}, serial_protocol={protocol_stop!r}",
        )
    )

    attack_chop = _get(serial_protocol, "commands", "attack_chop")
    attack_thrust = _get(serial_protocol, "commands", "attack_thrust")
    checks.append(
        PreflightCheck(
            "attack commands configured",
            attack_chop == "pk" and attack_thrust == "cj",
            f"attack_chop={attack_chop!r}, attack_thrust={attack_thrust!r}",
        )
    )

    serial_port = _get(system_config, "serial", "port")
    baud = _get(system_config, "serial", "baud")
    camera_source = _get(system_config, "camera", "source")
    checks.append(
        PreflightCheck(
            "serial and camera paths configured",
            isinstance(serial_port, str) and bool(serial_port) and isinstance(camera_source, str) and bool(camera_source),
            f"serial_port={serial_port!r}, baud={baud!r}, camera_source={camera_source!r}",
        )
    )
    return checks


def _live_gate_checks(root: Path) -> list[PreflightCheck]:
    script = root / "scripts" / "phase3_serial_smoke.py"
    try:
        text = script.read_text(encoding="utf-8")
    except OSError as exc:
        return [PreflightCheck("live serial smoke gate", False, f"cannot read script: {exc}")]

    has_confirm_flag = "--i-understand-this-can-move-robot" in text
    dry_run_default = "dry_run=not args.live" in text
    bounded_sequences = all(item in text for item in ("tiny-forward", "tiny-turn-left", "stop"))
    return [
        PreflightCheck(
            "live serial smoke confirmation flag",
            has_confirm_flag,
            "requires explicit danger acknowledgement flag" if has_confirm_flag else "confirmation flag missing",
        ),
        PreflightCheck(
            "serial smoke dry-run default",
            dry_run_default,
            "script uses dry_run=not args.live" if dry_run_default else "dry-run default guard not found",
        ),
        PreflightCheck(
            "serial smoke bounded sequences",
            bounded_sequences,
            "only stop/tiny-forward/tiny-turn-left are exposed",
        ),
    ]


def _import_checks() -> list[PreflightCheck]:
    modules = (
        "combat_robot.control.serial_comm",
        "combat_robot.control.motion_primitives",
        "combat_robot.perception.distance_runtime",
        "combat_robot.perception.types",
        "combat_robot.safety.safety_monitor",
        "combat_robot.task.state_machine",
        "combat_robot.task.runtime",
    )
    checks = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:
            checks.append(PreflightCheck(f"import {module}", False, repr(exc)))
        else:
            checks.append(PreflightCheck(f"import {module}", True, "ok"))
    return checks


def _runtime_guard_checks() -> list[PreflightCheck]:
    checks: list[PreflightCheck] = []
    try:
        from combat_robot.control.motion_primitives import MotionPrimitives
        from combat_robot.control.serial_comm import SerialComm, SerialConfig
        from combat_robot.safety.safety_monitor import SafetyMonitor
        from combat_robot.task.state_machine import CombatStateMachine

        live_robot = SerialComm(SerialConfig(dry_run=False))
        motion = MotionPrimitives(live_robot)
        try:
            CombatStateMachine(live_robot, motion)
        except RuntimeError:
            checks.append(PreflightCheck("state machine refuses live by default", True, "RuntimeError raised"))
        else:
            checks.append(PreflightCheck("state machine refuses live by default", False, "no RuntimeError"))

        try:
            SafetyMonitor(live_robot)
        except RuntimeError:
            checks.append(PreflightCheck("safety monitor refuses live by default", True, "RuntimeError raised"))
        else:
            checks.append(PreflightCheck("safety monitor refuses live by default", False, "no RuntimeError"))

        dry_robot = SerialComm(SerialConfig(dry_run=True))
        record = dry_robot.stop()
        checks.append(
            PreflightCheck(
                "dry-run stop does not open serial",
                record.dry_run and dry_robot._serial is None and len(dry_robot.history) == 1,
                f"command={record.command!r}, dry_run={record.dry_run}",
            )
        )
    except Exception as exc:
        checks.append(PreflightCheck("runtime guard checks", False, repr(exc)))
    return checks


def _board_path_checks(system_config: dict[str, Any]) -> list[PreflightCheck]:
    camera_source = _as_path(_get(system_config, "camera", "source"))
    serial_port = _as_path(_get(system_config, "serial", "port"))
    start_listener_ports = _start_listener_ports(system_config)
    default_model = _get(system_config, "models", "default")
    model_om = _as_path(_get(system_config, "models", str(default_model), "om"))
    acl_script = _as_path(_get(system_config, "models", "acl_infer_script"))
    acl_deploy_dir = _as_path(_get(system_config, "models", "acl_deploy_dir"))
    ascend_env = _as_path(_get(system_config, "models", "ascend_env"))
    distance_enabled = _get(system_config, "distance_model", "enabled") is True
    distance_module = _as_path(_get(system_config, "distance_model", "module"))
    distance_model = _as_path(_get(system_config, "distance_model", "model"))

    checks = [
        _path_check("board camera device", camera_source),
        _path_check("board serial device", serial_port),
        _path_check(f"board default model {default_model} .om", model_om),
        _path_check("board ACL infer script", acl_script),
        _path_check("board ACL deploy dir", acl_deploy_dir),
        _path_check("board Ascend env script", ascend_env),
    ]
    if distance_enabled:
        checks.append(_path_check("board distance model module", distance_module))
        checks.append(_path_check("board distance model json", distance_model))
    checks.extend(_path_check(f"board start listener serial device {port}", port) for port in start_listener_ports)
    return checks


def _board_dependency_checks(system_config: dict[str, Any]) -> list[PreflightCheck]:
    checks = []
    for module in ("cv2", "serial"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            checks.append(PreflightCheck(f"board import {module}", False, repr(exc)))
        else:
            checks.append(PreflightCheck(f"board import {module}", True, "ok"))

    tesseract = _get(system_config, "ocr", "binary") or "tesseract"
    found = shutil.which(str(tesseract))
    checks.append(
        PreflightCheck(
            "board tesseract binary",
            found is not None,
            f"{tesseract} -> {found}" if found else f"{tesseract} not found in PATH",
            required=False,
        )
    )
    return checks


def _board_console_port_checks(system_config: dict[str, Any]) -> list[PreflightCheck]:
    console_names = _kernel_console_tty_names()
    serial_port = _get(system_config, "serial", "port")
    start_listener_ports = _start_listener_ports(system_config)
    serial_allow_console = _get(system_config, "serial", "allow_console_port") is True
    start_allow_console = _get(system_config, "start_listener", "allow_console_port") is True
    checked_ports = []
    if serial_port:
        checked_ports.append(("movement serial port console policy", Path(str(serial_port)), serial_allow_console))
    checked_ports.extend((f"start listener port console policy {port}", port, start_allow_console) for port in start_listener_ports)

    checks: list[PreflightCheck] = []
    for name, port, allow_console in checked_ports:
        is_console = port.name in console_names
        getty_active = _serial_getty_active(port.name)
        ok = not is_console or (allow_console and not getty_active)
        if not is_console:
            detail = f"{port} not in kernel consoles {sorted(console_names)}"
        elif allow_console and not getty_active:
            detail = f"{port} is kernel console but allowed; serial-getty@{port.name}.service inactive"
        elif allow_console and getty_active:
            detail = f"{port} is allowed but serial-getty@{port.name}.service is active"
        else:
            detail = f"{port} is kernel console and allow_console_port is false"
        checks.append(
            PreflightCheck(
                name,
                ok,
                detail,
            )
        )
    return checks


def _exists_check(name: str, path: Path) -> PreflightCheck:
    return PreflightCheck(name, path.exists(), str(path))


def _path_check(name: str, path: Path | None) -> PreflightCheck:
    if path is None:
        return PreflightCheck(name, False, "path missing from config")
    return PreflightCheck(name, path.exists(), str(path))


def _as_path(value: Any) -> Path | None:
    if value is None:
        return None
    return Path(str(value))


def _start_listener_ports(system_config: dict[str, Any]) -> list[Path]:
    ports = _get(system_config, "start_listener", "ports")
    if isinstance(ports, list):
        return [Path(str(port)) for port in ports if str(port)]
    if isinstance(ports, str) and ports.strip():
        return [Path(item.strip()) for item in ports.split(",") if item.strip()]
    port = _get(system_config, "start_listener", "port")
    if port:
        return [Path(str(port))]
    return []


def _kernel_console_tty_names() -> set[str]:
    path = Path("/proc/cmdline")
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8", errors="replace")
    return {Path(match.group(1)).name for match in re.finditer(r"(?:^|\s)console=([^,\s]+)", text)}


def _serial_getty_active(tty_name: str) -> bool:
    service = f"serial-getty@{tty_name}.service"
    try:
        completed = subprocess.run(
            ["systemctl", "is-active", "--quiet", service],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    return completed.returncode == 0


def _get(data: dict[str, Any], *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    root: dict[str, Any] = {}
    parsed_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    stack: list[tuple[int, Any]] = [(-1, root)]
    for index, raw_line in enumerate(parsed_lines):
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1] if stack else root

        if stripped.startswith("- "):
            if isinstance(parent, list):
                parent.append(_parse_scalar(stripped[2:].strip()))
            continue

        if ":" not in line:
            continue
        key, raw_value = line.strip().split(":", 1)
        value_text = raw_value.strip()
        if not isinstance(parent, dict):
            continue
        if value_text == "":
            child: Any = [] if _next_yaml_value_is_list(parsed_lines, index, indent) else {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value_text)
    return root


def _next_yaml_value_is_list(lines: list[str], index: int, parent_indent: int) -> bool:
    for raw_line in lines[index + 1 :]:
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= parent_indent:
            return False
        return line.strip().startswith("- ")
    return False


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        return value.strip("'\"")
