from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


@dataclass(frozen=True)
class RuntimeTransition:
    frame: int | None
    previous: str | None
    current: str | None
    reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "previous": self.previous,
            "current": self.current,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class UnsafeEvent:
    frame: int | None
    reason: str | None
    command: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "reason": self.reason,
            "command": self.command,
        }


@dataclass(frozen=True)
class RuntimeLogSummary:
    frames: int = 0
    source_images: int = 0
    total_detections: int = 0
    avg_infer_ms: float = 0.0
    min_infer_ms: float = 0.0
    max_infer_ms: float = 0.0
    detection_boxes_by_class: dict[str, int] = field(default_factory=dict)
    detection_frames_by_class: dict[str, int] = field(default_factory=dict)
    state_counts: dict[str, int] = field(default_factory=dict)
    transitions: list[RuntimeTransition] = field(default_factory=list)
    command_counts: dict[str, int] = field(default_factory=dict)
    bridge_attempts: dict[str, int] = field(default_factory=dict)
    bridge_errors: dict[str, list[str]] = field(default_factory=dict)
    unsafe_events: list[UnsafeEvent] = field(default_factory=list)
    first_state: str | None = None
    final_state: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "source_images": self.source_images,
            "total_detections": self.total_detections,
            "avg_infer_ms": round(self.avg_infer_ms, 2),
            "min_infer_ms": round(self.min_infer_ms, 2),
            "max_infer_ms": round(self.max_infer_ms, 2),
            "detection_boxes_by_class": dict(self.detection_boxes_by_class),
            "detection_frames_by_class": dict(self.detection_frames_by_class),
            "state_counts": dict(self.state_counts),
            "transitions": [item.to_dict() for item in self.transitions],
            "command_counts": dict(self.command_counts),
            "bridge_attempts": dict(self.bridge_attempts),
            "bridge_errors": {key: list(values) for key, values in self.bridge_errors.items()},
            "unsafe_events": [item.to_dict() for item in self.unsafe_events],
            "first_state": self.first_state,
            "final_state": self.final_state,
        }


def iter_runtime_records(path: str | Path) -> Iterator[dict[str, Any]]:
    log_path = Path(path)
    with log_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{log_path}:{line_no}: invalid JSONL record: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{log_path}:{line_no}: expected JSON object")
            yield record


def summarize_runtime_records(records: Iterable[Mapping[str, Any]]) -> RuntimeLogSummary:
    frames = 0
    source_images = 0
    infer_values: list[float] = []
    total_detections = 0
    detection_boxes_by_class: dict[str, int] = {}
    detection_frames_by_class: dict[str, int] = {}
    state_counts: dict[str, int] = {}
    transitions: list[RuntimeTransition] = []
    command_counts: dict[str, int] = {}
    bridge_attempts = {"ocr": 0, "qr": 0, "hit": 0}
    bridge_errors: dict[str, list[str]] = {}
    unsafe_events: list[UnsafeEvent] = []
    first_state: str | None = None
    final_state: str | None = None

    for record in records:
        frames += 1
        frame = _as_int(record.get("frame"))
        if record.get("source_image"):
            source_images += 1

        infer_ms = _as_float(record.get("infer_ms"))
        if infer_ms is not None:
            infer_values.append(infer_ms)

        frame_classes: set[str] = set()
        detections = record.get("detections") or []
        if isinstance(detections, list):
            for item in detections:
                if not isinstance(item, Mapping):
                    continue
                cls = str(item.get("class") or item.get("cls") or "unknown")
                total_detections += 1
                frame_classes.add(cls)
                detection_boxes_by_class[cls] = detection_boxes_by_class.get(cls, 0) + 1
        for cls in frame_classes:
            detection_frames_by_class[cls] = detection_frames_by_class.get(cls, 0) + 1

        safety = record.get("safety") or {}
        if isinstance(safety, Mapping):
            safe = safety.get("safe", True)
            safety_command = _as_command(safety.get("command"))
            if safety_command:
                command_counts[safety_command] = command_counts.get(safety_command, 0) + 1
            if safe is False:
                unsafe_events.append(UnsafeEvent(frame, _as_str(safety.get("reason")), safety_command))

        bridge = record.get("bridge") or {}
        if isinstance(bridge, Mapping):
            _count_bridge(bridge_attempts, bridge, "ocr")
            _count_bridge(bridge_attempts, bridge, "qr")
            _count_bridge(bridge_attempts, bridge, "hit")
            _collect_bridge_error(bridge_errors, bridge, "ocr")
            _collect_bridge_error(bridge_errors, bridge, "qr")
            _collect_bridge_error(bridge_errors, bridge, "hit")

        state = record.get("state") or {}
        if isinstance(state, Mapping):
            previous = _as_str(state.get("previous"))
            current = _as_str(state.get("current"))
            reason = _as_str(state.get("reason"))
            if current:
                if first_state is None:
                    first_state = previous or current
                final_state = current
                state_counts[current] = state_counts.get(current, 0) + 1
            if previous != current:
                transitions.append(RuntimeTransition(frame, previous, current, reason))
            state_command = _as_command(state.get("command"))
            if state_command:
                command_counts[state_command] = command_counts.get(state_command, 0) + 1

    if infer_values:
        avg_infer_ms = sum(infer_values) / len(infer_values)
        min_infer_ms = min(infer_values)
        max_infer_ms = max(infer_values)
    else:
        avg_infer_ms = min_infer_ms = max_infer_ms = 0.0

    return RuntimeLogSummary(
        frames=frames,
        source_images=source_images,
        total_detections=total_detections,
        avg_infer_ms=avg_infer_ms,
        min_infer_ms=min_infer_ms,
        max_infer_ms=max_infer_ms,
        detection_boxes_by_class=_sorted_counts(detection_boxes_by_class),
        detection_frames_by_class=_sorted_counts(detection_frames_by_class),
        state_counts=_sorted_counts(state_counts),
        transitions=transitions,
        command_counts=_sorted_counts(command_counts),
        bridge_attempts={key: bridge_attempts[key] for key in sorted(bridge_attempts)},
        bridge_errors={key: values for key, values in sorted(bridge_errors.items())},
        unsafe_events=unsafe_events,
        first_state=first_state,
        final_state=final_state,
    )


def summarize_runtime_log(path: str | Path) -> RuntimeLogSummary:
    return summarize_runtime_records(iter_runtime_records(path))


def render_runtime_summary(summary: RuntimeLogSummary) -> str:
    lines = [
        "Runtime log summary",
        f"- frames: {summary.frames}",
        f"- saved source images: {summary.source_images}",
        (
            "- inference ms: "
            f"avg={summary.avg_infer_ms:.2f}, min={summary.min_infer_ms:.2f}, max={summary.max_infer_ms:.2f}"
        ),
        f"- first state: {summary.first_state or 'none'}",
        f"- final state: {summary.final_state or 'none'}",
        f"- unsafe events: {len(summary.unsafe_events)}",
        f"- total detections: {summary.total_detections}",
        f"- detection boxes by class: {_format_counts(summary.detection_boxes_by_class)}",
        f"- detection frames by class: {_format_counts(summary.detection_frames_by_class)}",
        f"- state counts: {_format_counts(summary.state_counts)}",
        f"- command counts: {_format_counts(summary.command_counts)}",
        f"- bridge attempts: {_format_counts(summary.bridge_attempts)}",
    ]
    if summary.bridge_errors:
        lines.append(f"- bridge errors: {_format_error_counts(summary.bridge_errors)}")
    if summary.transitions:
        lines.append("- transitions:")
        for item in summary.transitions:
            lines.append(f"  frame {item.frame}: {item.previous} -> {item.current} ({item.reason})")
    if summary.unsafe_events:
        lines.append("- unsafe event details:")
        for item in summary.unsafe_events:
            lines.append(f"  frame {item.frame}: {item.reason}, command={item.command}")
    return "\n".join(lines)


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_command(value: Any) -> str | None:
    if value is None:
        return None
    command = str(value)
    return command if command else None


def _count_bridge(counts: dict[str, int], bridge: Mapping[str, Any], name: str) -> None:
    if bridge.get(f"{name}_attempted") is True:
        counts[name] = counts.get(name, 0) + 1


def _collect_bridge_error(errors: dict[str, list[str]], bridge: Mapping[str, Any], name: str) -> None:
    error = _as_str(bridge.get(f"{name}_error"))
    if error:
        errors.setdefault(name, []).append(error)


def _sorted_counts(counts: dict[str, int]) -> dict[str, int]:
    return {key: counts[key] for key in sorted(counts)}


def _format_counts(counts: Mapping[str, int]) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{key}={value}" for key, value in counts.items())


def _format_error_counts(errors: Mapping[str, list[str]]) -> str:
    if not errors:
        return "none"
    return ", ".join(f"{key}={len(values)}" for key, values in errors.items())
