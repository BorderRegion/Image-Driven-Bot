from __future__ import annotations

from pathlib import Path
from typing import Any


def load_simple_yaml(path: str | Path) -> dict[str, Any]:
    yaml_path = Path(path)
    if not yaml_path.exists():
        return {}

    root: dict[str, Any] = {}
    parsed_lines = yaml_path.read_text(encoding="utf-8", errors="replace").splitlines()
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


def get_nested(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    return default


def as_str(value: Any, default: str) -> str:
    if value is None:
        return default
    return str(value)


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
    if value.startswith("{") and value.endswith("}"):
        inline = _parse_inline_mapping(value)
        if inline is not None:
            return inline
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def _parse_inline_mapping(value: str) -> dict[str, Any] | None:
    """Parse a simple single-level YAML flow mapping like
    ``{speed: 50, angle: 347, turn: -40}``. Returns None if the content is
    not a plain comma-separated key: value list (no nesting support)."""
    body = value[1:-1].strip()
    if not body:
        return {}
    if "{" in body or "}" in body or "[" in body or "]" in body:
        return None
    result: dict[str, Any] = {}
    for part in body.split(","):
        if ":" not in part:
            return None
        key, raw = part.split(":", 1)
        key = key.strip().strip("'\"")
        if not key:
            return None
        result[key] = _parse_scalar(raw.strip())
    return result
