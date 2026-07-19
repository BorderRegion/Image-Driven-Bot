#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]


STAGES = [
    ("init", "初始化"),
    ("search_pillar", "寻找立柱"),
    ("approach_pillar", "靠近立柱"),
    ("circle_search_label", "绕柱找标签"),
    ("label_lock", "锁定标签"),
    ("ocr_label", "识别标签文字"),
    ("task_confirmed", "任务确认"),
    ("search_gong", "寻找铜锣"),
    ("approach_gong", "靠近铜锣"),
    ("scan_qr", "扫描二维码"),
    ("fine_align", "精对准"),
    ("execute_attack", "执行打击"),
    ("hit_judge", "命中判断"),
    ("success", "完成"),
]

BOX_COLORS = {
    "pillar": (0, 200, 255),
    "label": (80, 220, 80),
    "gong": (255, 170, 0),
    "qrcode": (200, 120, 255),
}


class RuntimeLogCache:
    def __init__(self, log_root: Path):
        self.log_root = log_root
        self._path: Path | None = None
        self._stat_key: tuple[int, int] | None = None
        self._records: list[dict[str, Any]] = []
        self._selection: dict[str, Any] = {}
        self._inspect_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    def latest_log_path(self) -> Path | None:
        current_boot_id = read_current_boot_id()
        current_monotonic_s = read_current_monotonic_s()
        active_log = active_mission_log_path(self.log_root)
        if active_log is not None and active_log.exists():
            self._selection = {
                "reason": "active_phase15_out_dir",
                "current_boot_id": current_boot_id,
                "current_monotonic_s": current_monotonic_s,
                "selected_path": str(active_log),
                "selected_boot_id": None,
                "current_boot_log_count": None,
                "history_log_count": None,
                "matches_current_boot": None,
            }
            return active_log

        candidates: list[Path] = []
        direct = self.log_root / "runtime.jsonl"
        if direct.exists():
            candidates.append(direct)
        if self.log_root.exists():
            candidates.extend(path for path in self.log_root.glob("*/runtime.jsonl") if path.is_file())
        if not candidates:
            self._selection = {
                "reason": "no_runtime_log",
                "current_boot_id": current_boot_id,
                "current_monotonic_s": current_monotonic_s,
                "selected_path": None,
                "selected_boot_id": None,
                "current_boot_log_count": 0,
                "history_log_count": 0,
                "matches_current_boot": None,
            }
            return None

        infos = [self.inspect_runtime_log(path) for path in candidates]
        if current_boot_id:
            current_infos = [info for info in infos if info.get("boot_id") == current_boot_id]
            if not current_infos:
                self._selection = {
                    "reason": "waiting_for_current_boot_log",
                    "current_boot_id": current_boot_id,
                    "current_monotonic_s": current_monotonic_s,
                    "selected_path": None,
                    "selected_boot_id": None,
                    "current_boot_log_count": 0,
                    "history_log_count": len(infos),
                    "matches_current_boot": False,
                }
                return None
            selected = max(
                current_infos,
                key=lambda info: (
                    float(info.get("monotonic_s") or -1.0),
                    int(info.get("last_frame") or -1),
                    int(info.get("size") or 0),
                ),
            )
            selected_path = Path(str(selected["path"]))
            self._selection = {
                "reason": "current_boot_latest_monotonic",
                "current_boot_id": current_boot_id,
                "current_monotonic_s": current_monotonic_s,
                "selected_path": str(selected_path),
                "selected_boot_id": selected.get("boot_id"),
                "current_boot_log_count": len(current_infos),
                "history_log_count": len(infos) - len(current_infos),
                "matches_current_boot": True,
            }
            return selected_path

        selected_path = max(candidates, key=lambda path: path.stat().st_mtime_ns)
        info = self.inspect_runtime_log(selected_path)
        self._selection = {
            "reason": "fallback_mtime_no_boot_id",
            "current_boot_id": current_boot_id,
            "current_monotonic_s": current_monotonic_s,
            "selected_path": str(selected_path),
            "selected_boot_id": info.get("boot_id"),
            "current_boot_log_count": None,
            "history_log_count": None,
            "matches_current_boot": None,
        }
        return selected_path

    def records(self) -> tuple[Path | None, list[dict[str, Any]]]:
        path = self.latest_log_path()
        if path is None:
            self._path = None
            self._stat_key = None
            self._records = []
            return None, []
        stat = path.stat()
        stat_key = (stat.st_mtime_ns, stat.st_size)
        if path == self._path and stat_key == self._stat_key:
            return path, self._records
        records: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict):
                        records.append(item)
        except OSError:
            records = []
        self._path = path
        self._stat_key = stat_key
        self._records = records
        return path, records

    def selection(self) -> dict[str, Any]:
        return dict(self._selection)

    def inspect_runtime_log(self, path: Path) -> dict[str, Any]:
        try:
            stat = path.stat()
        except OSError:
            return inspect_runtime_log(path)
        cache_key = str(path)
        stat_key = (stat.st_mtime_ns, stat.st_size)
        cached = self._inspect_cache.get(cache_key)
        if cached and cached[0] == stat_key:
            return dict(cached[1])
        info = inspect_runtime_log(path)
        self._inspect_cache[cache_key] = (stat_key, dict(info))
        return info


def read_current_boot_id() -> str | None:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def read_current_monotonic_s() -> float | None:
    try:
        text = Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
        return round(float(text), 3)
    except (OSError, IndexError, ValueError):
        return round(time.monotonic(), 3)


def active_mission_log_path(log_root: Path) -> Path | None:
    proc = Path("/proc")
    if not proc.exists():
        return None
    for child in proc.iterdir():
        if not child.name.isdigit():
            continue
        try:
            parts = [
                item.decode("utf-8", "replace")
                for item in (child / "cmdline").read_bytes().split(b"\x00")
                if item
            ]
        except OSError:
            continue
        if not any(part.endswith("phase15_combat_live_mission.py") or "phase15_combat_live_mission.py" in part for part in parts):
            continue
        for index, part in enumerate(parts):
            if part == "--out-dir" and index + 1 < len(parts):
                return Path(parts[index + 1]) / "runtime.jsonl"
            if part.startswith("--out-dir="):
                return Path(part.split("=", 1)[1]) / "runtime.jsonl"
    return None


def inspect_runtime_log(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "boot_id": None,
        "monotonic_s": None,
        "pid": None,
        "last_frame": None,
        "size": 0,
    }
    try:
        info["size"] = path.stat().st_size
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, Mapping):
                    continue
                if record.get("event") == "mission_config":
                    identity = record.get("run_identity") if isinstance(record.get("run_identity"), Mapping) else {}
                    info["boot_id"] = identity.get("boot_id") if isinstance(identity, Mapping) else None
                    info["monotonic_s"] = identity.get("monotonic_s") if isinstance(identity, Mapping) else None
                    info["pid"] = identity.get("pid") if isinstance(identity, Mapping) else None
                if record.get("event") == "runtime_step":
                    info["last_frame"] = record.get("frame")
    except OSError:
        pass
    return info


def build_payload(cache: RuntimeLogCache) -> dict[str, Any]:
    log_path, records = cache.records()
    selection = cache.selection()
    runtime_steps = [record for record in records if record.get("event") == "runtime_step"]
    latest_step = runtime_steps[-1] if runtime_steps else None
    latest_image_record = latest_record_with_image(runtime_steps)
    mission_config = next((record for record in records if record.get("event") == "mission_config"), None)
    run_identity = extract_run_identity(mission_config)
    latest_event = records[-1] if records else None
    transitions = build_transitions(runtime_steps)
    commands = build_commands(records)
    stages = build_stages(latest_step, runtime_steps)
    detections = latest_step.get("detections", []) if isinstance(latest_step, Mapping) else []
    distance = latest_step.get("distance") if isinstance(latest_step, Mapping) else None
    state = latest_step.get("state") if isinstance(latest_step, Mapping) else None
    bridge = latest_step.get("bridge") if isinstance(latest_step, Mapping) else None
    safety = latest_step.get("safety") if isinstance(latest_step, Mapping) else None
    selected_boot_id = selection.get("selected_boot_id") or run_identity.get("boot_id")
    matches_current_boot = selection.get("matches_current_boot")
    if matches_current_boot is None and selection.get("current_boot_id") and selected_boot_id:
        matches_current_boot = selection.get("current_boot_id") == selected_boot_id

    return {
        "now": time.time(),
        "boot": {
            "current_boot_id": selection.get("current_boot_id"),
            "current_boot_short": short_id(selection.get("current_boot_id")),
            "current_monotonic_s": selection.get("current_monotonic_s"),
            "selected_boot_id": selected_boot_id,
            "selected_boot_short": short_id(selected_boot_id),
            "matches_current_boot": matches_current_boot,
            "selection_reason": selection.get("reason"),
            "current_boot_log_count": selection.get("current_boot_log_count"),
            "history_log_count": selection.get("history_log_count"),
            "wall_clock_warning": "开发板时钟可能在重启后重置，当前页面按 boot_id 和单调时间区分测试轮次。",
        },
        "log_path": None if log_path is None else str(log_path),
        "run_dir": None if log_path is None else str(log_path.parent),
        "log_age_s": None if log_path is None else round(max(0.0, time.time() - log_path.stat().st_mtime), 2),
        "record_count": len(records),
        "runtime_step_count": len(runtime_steps),
        "latest_event": compact_event(latest_event),
        "latest_step": latest_step,
        "latest_image_frame": latest_image_record.get("frame") if latest_image_record else None,
        "has_latest_image": latest_image_record is not None,
        "control_frame": control_frame_meta(cache),
        "mission_config": summarize_config(mission_config),
        "run_identity": run_identity,
        "state": state,
        "safety": safety,
        "bridge": bridge,
        "distance": distance,
        "detections": detections,
        "commands": commands[-60:],
        "transitions": transitions[-40:],
        "stages": stages,
        "processes": process_snapshot(),
        "network": network_snapshot(),
        "recent": compact_recent(runtime_steps[-40:]),
    }


def latest_record_with_image(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    for record in reversed(records):
        path = record.get("source_image")
        if isinstance(path, str) and path and Path(path).exists():
            return record
    return None


def build_transitions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    last_state: str | None = None
    for record in records:
        state = record.get("state")
        if not isinstance(state, Mapping):
            continue
        current = as_str(state.get("current"))
        previous = as_str(state.get("previous"))
        if current and current != last_state:
            transitions.append(
                {
                    "frame": record.get("frame"),
                    "previous": previous or last_state,
                    "current": current,
                    "reason": state.get("reason"),
                    "command": state.get("command"),
                }
            )
            last_state = current
    return transitions


def build_commands(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    commands: list[dict[str, Any]] = []
    for record in records:
        event = as_str(record.get("event"))
        command = as_str(record.get("command"))
        if event == "runtime_step":
            safety = record.get("safety")
            state = record.get("state")
            if isinstance(safety, Mapping):
                command = as_str(safety.get("command")) or command
            if isinstance(state, Mapping):
                command = as_str(state.get("command")) or command
        if command:
            commands.append({"frame": record.get("frame"), "event": event, "command": command, "timestamp": record.get("timestamp")})
    return commands


def build_stages(latest_step: Mapping[str, Any] | None, runtime_steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reached = set()
    for record in runtime_steps:
        state = record.get("state")
        if isinstance(state, Mapping):
            current = as_str(state.get("current"))
            if current:
                reached.add(current)
    current = None
    if isinstance(latest_step, Mapping):
        state = latest_step.get("state")
        if isinstance(state, Mapping):
            current = as_str(state.get("current"))
    current_index = stage_index(current)
    output: list[dict[str, Any]] = []
    for index, (key, label) in enumerate(STAGES):
        if key == current:
            status = "current"
        elif key in reached:
            status = "done"
        elif current_index is not None and index < current_index:
            status = "skipped"
        else:
            status = "pending"
        output.append({"key": key, "label": label, "status": status})
    return output


def stage_index(state: str | None) -> int | None:
    if state is None:
        return None
    for index, (key, _) in enumerate(STAGES):
        if key == state:
            return index
    return None


def summarize_config(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(record, Mapping):
        return None
    visual = record.get("visual_servo") if isinstance(record.get("visual_servo"), Mapping) else {}
    return {
        "run_identity": extract_run_identity(record),
        "runtime_safety_monitor": record.get("runtime_safety_monitor"),
        "model": record.get("model"),
        "source": record.get("source"),
        "serial_port": record.get("serial_port"),
        "baud": record.get("baud"),
        "field": record.get("field"),
        "pillar": (record.get("objects") or {}).get("pillar") if isinstance(record.get("objects"), Mapping) else None,
        "pillar_bbox_distance_enabled": visual.get("pillar_bbox_distance_enabled") if isinstance(visual, Mapping) else None,
        "pillar_stop_distance_cm": visual.get("pillar_stop_distance_cm") if isinstance(visual, Mapping) else None,
        "pillar_standoff_min_cm": visual.get("pillar_standoff_min_cm") if isinstance(visual, Mapping) else None,
        "pillar_standoff_max_cm": visual.get("pillar_standoff_max_cm") if isinstance(visual, Mapping) else None,
        "label_fallback_stop_area": visual.get("label_fallback_stop_area") if isinstance(visual, Mapping) else None,
        "gong_stop_area": visual.get("gong_stop_area") if isinstance(visual, Mapping) else None,
        "max_ocr_angle_recoveries": visual.get("max_ocr_angle_recoveries") if isinstance(visual, Mapping) else None,
        "wall_safety_enabled": visual.get("wall_safety_enabled") if isinstance(visual, Mapping) else None,
        "wall_safety_distance_cm": visual.get("wall_safety_distance_cm") if isinstance(visual, Mapping) else None,
    }


def extract_run_identity(record: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        return {}
    identity = record.get("run_identity")
    if not isinstance(identity, Mapping):
        return {}
    return {
        "pid": identity.get("pid"),
        "ppid": identity.get("ppid"),
        "boot_id": identity.get("boot_id"),
        "boot_short": short_id(identity.get("boot_id")),
        "monotonic_s": identity.get("monotonic_s"),
        "wall_time": identity.get("wall_time"),
        "serial_port": identity.get("serial_port"),
        "mission_lock_acquired": identity.get("mission_lock_acquired"),
        "mission_lock_detail": identity.get("mission_lock_detail"),
        "mission_lock_path": identity.get("mission_lock_path"),
    }


def short_id(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text[:8] if text else None


def compact_event(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(record, Mapping):
        return None
    keys = ["event", "frame", "timestamp", "state", "command", "error", "reason", "exit_code"]
    return {key: record.get(key) for key in keys if key in record}


def compact_recent(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recent: list[dict[str, Any]] = []
    for record in records:
        state = record.get("state") if isinstance(record.get("state"), Mapping) else {}
        distance = record.get("distance") if isinstance(record.get("distance"), Mapping) else {}
        recent.append(
            {
                "frame": record.get("frame"),
                "infer_ms": record.get("infer_ms"),
                "state": state.get("current") if isinstance(state, Mapping) else None,
                "reason": state.get("reason") if isinstance(state, Mapping) else None,
                "command": state.get("command") if isinstance(state, Mapping) else None,
                "distance": distance.get("primary_distance_cm") if isinstance(distance, Mapping) else None,
                "detections": len(record.get("detections") or []),
            }
        )
    return recent


def process_snapshot() -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    proc = Path("/proc")
    children = proc.iterdir() if proc.exists() else []
    for child in children:
        if not child.name.isdigit():
            continue
        try:
            raw = (child / "cmdline").read_bytes()
        except OSError:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if not cmd:
            continue
        if any(token in cmd for token in ("phase14_start_signal_daemon.py", "phase15_combat_live_mission.py", "phase19_debug_dashboard.py")):
            matches.append({"pid": int(child.name), "cmd": cmd})
    return sorted(matches, key=lambda item: item["pid"])


def network_snapshot() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    net = Path("/sys/class/net")
    if not net.exists():
        return output
    for iface in sorted(path.name for path in net.iterdir() if path.is_dir()):
        if iface == "lo":
            continue
        addrs = []
        try:
            with os.popen(f"ip -o -4 addr show dev {iface} 2>/dev/null") as handle:
                for line in handle:
                    parts = line.split()
                    if "inet" in parts:
                        addrs.append(parts[parts.index("inet") + 1])
        except OSError:
            pass
        output.append({"iface": iface, "addresses": addrs, "wireless": (net / iface / "wireless").exists() or iface.startswith("wl")})
    return output


def latest_jpeg(cache: RuntimeLogCache) -> bytes:
    _, records = cache.records()
    runtime_steps = [record for record in records if record.get("event") == "runtime_step"]
    image_record = latest_record_with_image(runtime_steps)
    try:
        import cv2
        import numpy as np
    except Exception:
        cv2 = None
        np = None

    if cv2 is None or np is None or image_record is None:
        return placeholder_jpeg("waiting for current boot mission frame")

    path = Path(str(image_record.get("source_image")))
    image = cv2.imread(str(path))
    if image is None:
        return placeholder_jpeg("failed to read latest frame")
    draw_overlay(image, image_record)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return placeholder_jpeg("failed to encode latest frame")
    return encoded.tobytes()


def control_frame_dir(cache: RuntimeLogCache) -> Path | None:
    path = cache.latest_log_path()
    return path.parent if path is not None else None


def control_frame_jpeg(cache: RuntimeLogCache) -> bytes:
    directory = control_frame_dir(cache)
    if directory is None:
        return placeholder_jpeg("waiting for mission control frame")
    path = directory / "control_frame_latest.jpg"
    if not path.exists():
        return placeholder_jpeg("control frame not written yet")
    try:
        return path.read_bytes()
    except OSError:
        return placeholder_jpeg("failed to read control frame")


def control_frame_meta(cache: RuntimeLogCache) -> dict[str, Any] | None:
    directory = control_frame_dir(cache)
    if directory is None:
        return None
    path = directory / "control_frame_latest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def debug_image(path_value: str | None) -> bytes:
    if not path_value:
        return placeholder_jpeg("waiting for debug crop")
    path = Path(path_value)
    if not path.exists() or not path.is_file():
        return placeholder_jpeg("debug crop not found")
    try:
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            return placeholder_jpeg("failed to read debug crop")
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            return encoded.tobytes()
    except Exception:
        pass
    return placeholder_jpeg("failed to encode debug crop")


def latest_debug_path(cache: RuntimeLogCache, key: str) -> str | None:
    _, records = cache.records()
    runtime_steps = [record for record in records if record.get("event") == "runtime_step"]
    for record in reversed(runtime_steps):
        bridge = record.get("bridge") if isinstance(record.get("bridge"), Mapping) else None
        if not isinstance(bridge, Mapping):
            continue
        if key == "ocr_crop":
            value = bridge.get("ocr_crop_path")
            if isinstance(value, str) and value:
                return value
        if key == "ocr_preprocessed":
            values = bridge.get("ocr_variant_paths")
            if isinstance(values, list) and values:
                return str(values[0])
        if key == "qr_roi":
            values = bridge.get("qr_roi_paths")
            if isinstance(values, list) and values:
                return str(values[0])
        if key == "qr_preprocessed":
            values = bridge.get("qr_variant_paths")
            if isinstance(values, list) and values:
                return str(values[0])
    return None


def draw_overlay(image: Any, record: Mapping[str, Any]) -> None:
    import cv2

    height, width = image.shape[:2]
    detections = record.get("detections") or []
    for item in detections:
        if not isinstance(item, Mapping):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        frame_w = float(item.get("frame_w") or width)
        frame_h = float(item.get("frame_h") or height)
        scale_x = width / max(frame_w, 1.0)
        scale_y = height / max(frame_h, 1.0)
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        x1 = int(x1 * scale_x)
        x2 = int(x2 * scale_x)
        y1 = int(y1 * scale_y)
        y2 = int(y2 * scale_y)
        cls = str(item.get("class") or "unknown")
        color = BOX_COLORS.get(cls, (240, 240, 240))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        label = f"{cls} {float(item.get('confidence') or 0):.2f}"
        cv2.rectangle(image, (x1, max(0, y1 - 28)), (min(width - 1, x1 + 220), y1), color, -1)
        cv2.putText(image, label, (x1 + 5, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)

    state = record.get("state") if isinstance(record.get("state"), Mapping) else {}
    distance = record.get("distance") if isinstance(record.get("distance"), Mapping) else {}
    lines = [
        f"frame {record.get('frame')} infer {record.get('infer_ms')}ms",
        f"state {state.get('current') if isinstance(state, Mapping) else '-'} cmd {state.get('command') if isinstance(state, Mapping) else '-'}",
    ]
    if isinstance(distance, Mapping):
        lines.append(f"distance {distance.get('primary_distance_type')} {distance.get('primary_distance_cm')}cm age {distance.get('age_frames')}")
    y = 34
    for line in lines:
        cv2.putText(image, str(line), (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, str(line), (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34


def placeholder_jpeg(message: str) -> bytes:
    try:
        import cv2
        import numpy as np

        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[:, :] = (245, 247, 250)
        cv2.putText(image, message, (80, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 50, 60), 3, cv2.LINE_AA)
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            return encoded.tobytes()
    except Exception:
        pass
    return b""


def as_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def render_index() -> bytes:
    return INDEX_HTML.encode("utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    cache: RuntimeLogCache

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/" or path == "/index.html":
            self.send_bytes(render_index(), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            body = json.dumps(build_payload(self.cache), ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_bytes(body, "application/json; charset=utf-8")
            return
        if path == "/latest.jpg":
            self.send_bytes(latest_jpeg(self.cache), "image/jpeg")
            return
        if path == "/control_frame.jpg":
            self.send_bytes(control_frame_jpeg(self.cache), "image/jpeg")
            return
        if path == "/debug_crop.jpg":
            query = parse_qs(parsed.query)
            key = (query.get("key") or [""])[0]
            self.send_bytes(debug_image(latest_debug_path(self.cache, key)), "image/jpeg")
            return
        self.send_response(404)
        self.end_headers()

    def send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>机器人调试监控</title>
  <style>
    :root { --bg:#f4f6f8; --panel:#fff; --line:#d7dee8; --text:#17202a; --muted:#637083; --ok:#136f3b; --bad:#a32929; --warn:#8a5600; --blue:#195fb8; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Arial, "Microsoft YaHei", sans-serif; background:var(--bg); color:var(--text); }
    header { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:12px 16px; background:#fff; border-bottom:1px solid var(--line); }
    h1 { margin:0; font-size:18px; }
    main { padding:14px; display:grid; grid-template-columns:minmax(420px, 1.15fr) minmax(360px, 0.85fr); gap:12px; }
    section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px; }
    h2 { margin:0 0 10px; font-size:15px; }
    .status { display:flex; gap:8px; flex-wrap:wrap; font-size:12px; color:var(--muted); }
    .pill { border:1px solid var(--line); border-radius:6px; padding:5px 8px; background:#fff; }
    .ok { color:var(--ok); font-weight:700; } .bad { color:var(--bad); font-weight:700; } .warn { color:var(--warn); font-weight:700; }
    img { width:100%; display:block; background:#eef2f6; border:1px solid var(--line); border-radius:6px; }
    .grid { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:8px; }
    .grid2 { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px; }
    .cropgrid { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:8px; }
    .cropgrid img { aspect-ratio:4/3; object-fit:contain; }
    .cropcap { font-size:12px; color:var(--muted); margin:4px 0 0; }
    .metric { border:1px solid var(--line); border-radius:6px; padding:8px; min-height:58px; }
    .metric .k { color:var(--muted); font-size:12px; }
    .metric .v { font-size:16px; font-weight:700; margin-top:5px; overflow-wrap:anywhere; }
    table { width:100%; border-collapse:collapse; }
    th, td { border-bottom:1px solid var(--line); padding:6px 4px; text-align:left; vertical-align:top; font-size:12px; }
    th { color:var(--muted); }
    code { background:#eef3f8; border-radius:4px; padding:1px 4px; }
    .cols { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:12px; }
    .stage { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding:5px 0; font-size:13px; }
    .done { color:var(--ok); } .current { color:var(--blue); font-weight:700; } .pending { color:var(--muted); } .skipped { color:var(--warn); }
    .small { font-size:12px; color:var(--muted); overflow-wrap:anywhere; }
    .notice { margin-top:10px; border:1px solid var(--line); border-radius:6px; padding:8px; background:#f8fbff; font-size:13px; color:var(--muted); }
    @media (max-width: 980px) { main { grid-template-columns:1fr; } .grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } .cols { grid-template-columns:1fr; } .cropgrid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
  </style>
</head>
<body>
<header>
  <h1>机器人调试监控</h1>
  <div id="top" class="status"></div>
</header>
<main>
  <div>
    <section>
      <h2>相机画面 / YOLO</h2>
      <div class="grid2">
        <div>
          <img id="view" src="/latest.jpg" alt="机器人最新相机画面">
          <p class="cropcap">实时画面（人眼看到的当前帧）</p>
        </div>
        <div>
          <img id="ctrlview" src="/control_frame.jpg" alt="状态机控制帧">
          <p class="cropcap" id="ctrlcap">控制帧（状态机本步实际使用的画面与命令）</p>
        </div>
      </div>
    </section>
    <div class="cols">
      <section>
        <h2>检测结果</h2>
        <table><thead><tr><th>类别</th><th>置信度</th><th>框</th><th>尺寸</th></tr></thead><tbody id="detections"></tbody></table>
      </section>
      <section>
        <h2>距离识别</h2>
        <div id="distance" class="small"></div>
      </section>
    </div>
    <section style="margin-top:12px;">
      <h2>OCR / 二维码裁切</h2>
      <div class="cropgrid">
        <div><img id="ocrCrop" src="/debug_crop.jpg?key=ocr_crop" alt="OCR原始裁切"><p class="cropcap">OCR 原始裁切</p></div>
        <div><img id="ocrPrep" src="/debug_crop.jpg?key=ocr_preprocessed" alt="OCR预处理"><p class="cropcap">OCR 预处理</p></div>
        <div><img id="qrCrop" src="/debug_crop.jpg?key=qr_roi" alt="二维码裁切"><p class="cropcap">二维码裁切</p></div>
        <div><img id="qrPrep" src="/debug_crop.jpg?key=qr_preprocessed" alt="二维码预处理"><p class="cropcap">二维码预处理</p></div>
      </div>
      <div id="perception" class="small" style="margin-top:8px;"></div>
    </section>
  </div>
  <div>
    <section>
      <h2>任务状态</h2>
      <div class="grid">
        <div class="metric"><div class="k">帧号</div><div id="frame" class="v">-</div></div>
        <div class="metric"><div class="k">状态</div><div id="state" class="v">-</div></div>
        <div class="metric"><div class="k">下位机命令</div><div id="command" class="v">-</div></div>
        <div class="metric"><div class="k">推理耗时</div><div id="infer" class="v">-</div></div>
        <div class="metric"><div class="k">安全状态</div><div id="safety" class="v">-</div></div>
        <div class="metric"><div class="k">画面帧</div><div id="imageframe" class="v">-</div></div>
        <div class="metric"><div class="k">当前开机</div><div id="bootid" class="v">-</div></div>
        <div class="metric"><div class="k">日志轮次</div><div id="logboot" class="v">-</div></div>
        <div class="metric"><div class="k">监控状态</div><div id="monitor" class="v">-</div></div>
      </div>
      <p id="reason" class="small"></p>
      <div id="bootnotice" class="notice"></div>
    </section>
    <section style="margin-top:12px;">
      <h2>阶段进度</h2>
      <div id="stages"></div>
    </section>
    <section style="margin-top:12px;">
      <h2>命令记录</h2>
      <table><thead><tr><th>帧</th><th>事件</th><th>命令</th></tr></thead><tbody id="commands"></tbody></table>
    </section>
    <section style="margin-top:12px;">
      <h2>最近流程</h2>
      <table><thead><tr><th>帧</th><th>状态</th><th>命令</th><th>原因</th></tr></thead><tbody id="recent"></tbody></table>
    </section>
    <section style="margin-top:12px;">
      <h2>进程 / 网络</h2>
      <div id="processes" class="small"></div>
      <div id="network" class="small" style="margin-top:8px;"></div>
    </section>
  </div>
</main>
<script>
function esc(v) {
  if (v === null || v === undefined) return "-";
  return String(v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function set(id, value) { document.getElementById(id).innerHTML = esc(value); }
const stageNames = {
  init:"初始化", search_pillar:"寻找立柱", approach_pillar:"靠近立柱", circle_search_label:"绕柱找标签",
  label_lock:"锁定标签", ocr_label:"识别标签文字", task_confirmed:"任务确认", search_gong:"寻找铜锣",
  approach_gong:"靠近铜锣", scan_qr:"扫描二维码", fine_align:"精对准", execute_attack:"执行打击",
  hit_judge:"命中判断", retry_adjust:"重试调整", success:"完成", error:"错误", safe_stop:"安全停止"
};
const selectionText = {
  active_phase15_out_dir:"正在显示运行中的实车任务",
  current_boot_latest_monotonic:"当前开机的最新测试",
  waiting_for_current_boot_log:"等待本次开机的新测试",
  no_runtime_log:"尚无测试日志",
  fallback_mtime_no_boot_id:"无开机标识，按文件时间兜底"
};
const statusText = { current:"正在执行", done:"已执行", pending:"尚未执行", skipped:"已越过" };
function cls(status) { return status === "current" ? "current" : status === "done" ? "done" : status === "skipped" ? "skipped" : "pending"; }
function stateName(v) { return stageNames[v] || v || "-"; }
function selectionName(v) { return selectionText[v] || v || "-"; }
async function refresh() {
  let data;
  try {
    const res = await fetch("/api/state?ts=" + Date.now(), {cache:"no-store"});
    data = await res.json();
  } catch (e) {
    document.getElementById("top").innerHTML = '<span class="pill bad">调试页连接失败</span>';
    return;
  }
  const state = data.state || {};
  const safety = data.safety || {};
  const latest = data.latest_step || {};
  const boot = data.boot || {};
  const bridge = data.bridge || {};
  const cmd = (safety.command || state.command || "-");
  const age = data.log_age_s === null ? "-" : data.log_age_s + "s";
  const missionRunning = (data.processes || []).some(p => p.cmd.includes("phase15"));
  const listenerRunning = (data.processes || []).some(p => p.cmd.includes("phase14"));
  const missionText = missionRunning ? "实车任务运行中" : (listenerRunning ? "等待下位机心跳" : "任务未运行");
  const matchClass = boot.matches_current_boot === false ? "bad" : (boot.matches_current_boot === true ? "ok" : "warn");
  const matchText = boot.matches_current_boot === false ? "否" : (boot.matches_current_boot === true ? "是" : "等待");
  document.getElementById("top").innerHTML =
    '<span class="pill">日志 ' + esc(data.log_path || "等待本次开机新日志") + '</span>' +
    '<span class="pill">文件更新 ' + esc(age) + '</span>' +
    '<span class="pill">记录 ' + esc(data.record_count) + '</span>' +
    '<span class="pill ' + (missionRunning ? "ok" : (listenerRunning ? "warn" : "bad")) + '">' + esc(missionText) + '</span>' +
    '<span class="pill ' + matchClass + '">开机匹配 ' + esc(matchText) + '</span>';
  set("frame", latest.frame);
  set("state", stateName(state.current));
  set("command", cmd);
  set("infer", latest.infer_ms ? latest.infer_ms + " ms" : "-");
  set("safety", safety.reason === "disabled" ? "已关闭" : (safety.safe === false ? "不安全" : "正常"));
  set("imageframe", data.latest_image_frame);
  set("bootid", boot.current_boot_short || "-");
  set("logboot", boot.selected_boot_short || "-");
  set("monitor", selectionName(boot.selection_reason));
  set("reason", state.reason || "暂无状态原因");
  document.getElementById("bootnotice").innerHTML =
    '当前开机ID：<code>' + esc(boot.current_boot_id || "-") + '</code><br>' +
    '日志开机ID：<code>' + esc(boot.selected_boot_id || "-") + '</code><br>' +
    '选择依据：' + esc(selectionName(boot.selection_reason)) + '；当前开机日志 ' + esc(boot.current_boot_log_count) +
    ' 个，历史日志 ' + esc(boot.history_log_count) + ' 个。<br>' +
    esc(boot.wall_clock_warning || "");
  if (data.has_latest_image) document.getElementById("view").src = "/latest.jpg?ts=" + Date.now();
  document.getElementById("ctrlview").src = "/control_frame.jpg?ts=" + Date.now();
  if (data.control_frame) {
    const cf = data.control_frame;
    document.getElementById("ctrlcap").textContent =
      "控制帧 #" + cf.frame + " | " + (cf.state || "-") + " | cmd=" + (cf.command || "-") +
      " | seq=" + (cf.capture_seq ?? "-") + " | age=" + (cf.capture_age_ms ?? "-") + "ms";
  }
  document.getElementById("ocrCrop").src = "/debug_crop.jpg?key=ocr_crop&ts=" + Date.now();
  document.getElementById("ocrPrep").src = "/debug_crop.jpg?key=ocr_preprocessed&ts=" + Date.now();
  document.getElementById("qrCrop").src = "/debug_crop.jpg?key=qr_roi&ts=" + Date.now();
  document.getElementById("qrPrep").src = "/debug_crop.jpg?key=qr_preprocessed&ts=" + Date.now();

  document.getElementById("detections").innerHTML = (data.detections || []).map(d => {
    const b = d.bbox || [];
    const size = b.length === 4 ? Math.round(b[2] - b[0]) + "x" + Math.round(b[3] - b[1]) : "-";
    return '<tr><td><code>' + esc(d.class) + '</code></td><td>' + esc(d.confidence) + '</td><td>' + esc(JSON.stringify(b)) + '</td><td>' + esc(size) + '</td></tr>';
  }).join("") || '<tr><td colspan="4">暂无检测</td></tr>';

  const dist = data.distance || {};
  document.getElementById("distance").innerHTML =
    '<div>主距离：<b>' + esc(dist.primary_distance_type) + '</b> ' + esc(dist.primary_distance_cm) + ' cm</div>' +
    '<div>距离帧龄：' + esc(dist.age_frames) + '，估计耗时：' + esc(dist.estimate_ms) + ' ms</div>' +
    '<pre>' + esc(JSON.stringify({estimates: dist.estimates, features: dist.features, error: dist.error}, null, 2)) + '</pre>';
  document.getElementById("perception").innerHTML =
    '<div><b>OCR</b> 尝试：' + esc(bridge.ocr_attempted) +
    '；样本：' + esc(bridge.ocr_samples) +
    '；最近文本：<code>' + esc(bridge.ocr_last_raw_text) + '</code>' +
    '；投票：' + esc(JSON.stringify({position: bridge.ocr_vote_position_id, action: bridge.ocr_vote_action_key, matched: bridge.ocr_vote_matched})) +
    '；错误：' + esc(bridge.ocr_error) + '</div>' +
    '<div><b>二维码</b> 尝试：' + esc(bridge.qr_attempted) +
    '；次数：' + esc(bridge.qr_attempts) +
    '；原文：<code>' + esc(bridge.qr_raw_text) + '</code>' +
    '；锣号：' + esc(bridge.qr_gong_id) +
    '；匹配：' + esc(bridge.qr_matched) +
    '；错误：' + esc(bridge.qr_error) + '</div>';

  document.getElementById("stages").innerHTML = (data.stages || []).map(s =>
    '<div class="stage"><span>' + esc(s.label) + '</span><span class="' + cls(s.status) + '">' + esc(statusText[s.status] || s.status) + '</span></div>'
  ).join("");
  document.getElementById("commands").innerHTML = (data.commands || []).slice(-12).reverse().map(c =>
    '<tr><td>' + esc(c.frame) + '</td><td>' + esc(c.event) + '</td><td><code>' + esc(c.command) + '</code></td></tr>'
  ).join("") || '<tr><td colspan="3">暂无命令</td></tr>';
  document.getElementById("recent").innerHTML = (data.recent || []).slice(-14).reverse().map(r =>
    '<tr><td>' + esc(r.frame) + '</td><td>' + esc(stateName(r.state)) + '</td><td><code>' + esc(r.command) + '</code></td><td>' + esc(r.reason) + '</td></tr>'
  ).join("") || '<tr><td colspan="4">暂无流程记录</td></tr>';
  document.getElementById("processes").innerHTML = '<b>进程</b><br>' + ((data.processes || []).map(p => esc(p.pid + " " + p.cmd)).join("<br>") || "暂无相关进程");
  document.getElementById("network").innerHTML = '<b>网络</b><br>' + ((data.network || []).map(n => esc(n.iface + " " + (n.wireless ? "无线 " : "") + (n.addresses || []).join(","))).join("<br>") || "暂无网络信息");
}
setInterval(refresh, 800);
refresh();
</script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10032)
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs" / "phase15_live_mission")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    DashboardHandler.cache = RuntimeLogCache(args.log_root)
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"debug dashboard listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
