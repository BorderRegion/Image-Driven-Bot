from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class RuntimeDistanceConfig:
    enabled: bool = False
    module: Path = Path("/root/yolo_board_work/distance_model.py")
    model: Path = Path("/root/yolo_board_work/distance_model.json")
    cadence_frames: int = 2
    max_age_frames: int = 6
    min_pillar_cm: float = 10.0
    max_pillar_cm: float = 85.0
    min_wall_cm: float = 0.0
    max_wall_cm: float = 115.0
    # Rolling-median window over the last valid front-wall readings. The
    # 2026-07-07 board run shows the monocular wall estimate flapping
    # 36 <-> 110 cm between adjacent frames near a wall gong, which makes
    # soft-guard behavior alternate approach/hold/escape around one band.
    # A median of 3 removes single-frame spikes in BOTH directions (a false
    # 33 cm that triggers an escape, and a false 110 cm ceiling that masks a
    # real near wall) at the cost of one frame of lag. 1 disables.
    wall_median_window: int = 3


@dataclass(frozen=True)
class DistanceObservation:
    primary_distance_type: str | None = None
    primary_distance_cm: float | None = None
    estimates: Mapping[str, Any] = field(default_factory=dict)
    features: Mapping[str, Any] = field(default_factory=dict)
    frame_index: int | None = None
    age_frames: int = 0
    estimate_ms: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.primary_distance_cm is not None

    def estimate_cm(self, key: str) -> float | None:
        value = self.estimates.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @property
    def pillar_distance_cm(self) -> float | None:
        return self.estimate_cm("pillar_distance_cm") or self.estimate_cm("red_pillar_distance_cm")

    @property
    def wall_distance_cm(self) -> float | None:
        return self.estimate_cm("wall_distance_cm")

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_distance_type": self.primary_distance_type,
            "primary_distance_cm": None if self.primary_distance_cm is None else round(float(self.primary_distance_cm), 2),
            "estimates": dict(self.estimates),
            "features": dict(self.features),
            "frame_index": self.frame_index,
            "age_frames": self.age_frames,
            "estimate_ms": None if self.estimate_ms is None else round(float(self.estimate_ms), 2),
            "error": self.error,
        }


class RuntimeDistanceEstimator:
    def __init__(self, config: RuntimeDistanceConfig):
        self.config = config
        self._module: Any | None = None
        self._model: Any | None = None
        self._last: DistanceObservation | None = None
        self._wall_history: list[float] = []

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def reset(self) -> None:
        self._last = None
        self._wall_history = []

    def estimate_if_due(self, frame_bgr: Any, frame_index: int) -> DistanceObservation | None:
        if not self.config.enabled:
            return None
        cadence = max(1, int(self.config.cadence_frames))
        if self._last is not None and frame_index % cadence != 0:
            age = frame_index - (self._last.frame_index or frame_index)
            if age <= max(0, int(self.config.max_age_frames)):
                return DistanceObservation(
                    primary_distance_type=self._last.primary_distance_type,
                    primary_distance_cm=self._last.primary_distance_cm,
                    estimates=self._last.estimates,
                    features=self._last.features,
                    frame_index=self._last.frame_index,
                    age_frames=age,
                    estimate_ms=self._last.estimate_ms,
                    error=self._last.error,
                )
        self._last = self.estimate(frame_bgr, frame_index)
        return self._last

    def estimate(self, frame_bgr: Any, frame_index: int | None = None) -> DistanceObservation:
        try:
            module = self._load_module()
            model = self._load_model(module)
            start = time.perf_counter()
            rgb = frame_bgr[:, :, ::-1]
            raw = module.estimate_rgb(rgb, model)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return self._from_raw(raw, frame_index, elapsed_ms)
        except Exception as exc:
            return DistanceObservation(frame_index=frame_index, error=repr(exc))

    def _load_module(self):
        if self._module is not None:
            return self._module
        path = self.config.module
        if not path.exists():
            raise FileNotFoundError(str(path))
        spec = importlib.util.spec_from_file_location("combat_runtime_distance_model", str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load distance module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._module = module
        return module

    def _load_model(self, module):
        if self._model is None:
            self._model = module.load_model(str(self.config.model))
        return self._model

    def _from_raw(self, raw: Mapping[str, Any], frame_index: int | None, estimate_ms: float) -> DistanceObservation:
        estimates = dict(raw.get("estimates", {}) or {})
        self._smooth_wall_estimate(estimates)
        primary_type = raw.get("primary_distance_type")
        primary_cm = _as_float(raw.get("primary_distance_cm"))
        primary_type, primary_cm = self._validated_primary(primary_type, primary_cm, estimates)
        return DistanceObservation(
            primary_distance_type=primary_type,
            primary_distance_cm=primary_cm,
            estimates=estimates,
            features=dict(raw.get("features", {}) or {}),
            frame_index=frame_index,
            estimate_ms=estimate_ms,
        )

    def _smooth_wall_estimate(self, estimates: dict[str, Any]) -> None:
        """Replace wall_distance_cm with a rolling median of recent valid
        readings; the raw value stays available as wall_distance_cm_raw.
        No reading is fabricated: a frame without a valid wall estimate
        publishes none (guards already handle the unknown-wall case) and
        does not extend the history."""
        window = max(1, int(self.config.wall_median_window))
        raw_wall = _as_float(estimates.get("wall_distance_cm"))
        if raw_wall is None or not _in_range(raw_wall, self.config.min_wall_cm, self.config.max_wall_cm):
            return
        if window <= 1:
            return
        estimates["wall_distance_cm_raw"] = raw_wall
        self._wall_history.append(raw_wall)
        if len(self._wall_history) > window:
            self._wall_history = self._wall_history[-window:]
        ordered = sorted(self._wall_history)
        estimates["wall_distance_cm"] = float(ordered[len(ordered) // 2])

    def _validated_primary(
        self,
        primary_type: Any,
        primary_cm: float | None,
        estimates: Mapping[str, Any],
    ) -> tuple[str | None, float | None]:
        if primary_type == "pillar_distance_cm" and _in_range(primary_cm, self.config.min_pillar_cm, self.config.max_pillar_cm):
            return "pillar_distance_cm", primary_cm
        if primary_type == "wall_distance_cm" and _in_range(primary_cm, self.config.min_wall_cm, self.config.max_wall_cm):
            return "wall_distance_cm", primary_cm

        pillar = _as_float(estimates.get("pillar_distance_cm") or estimates.get("red_pillar_distance_cm"))
        if _in_range(pillar, self.config.min_pillar_cm, self.config.max_pillar_cm):
            return "pillar_distance_cm", pillar
        wall = _as_float(estimates.get("wall_distance_cm"))
        if _in_range(wall, self.config.min_wall_cm, self.config.max_wall_cm):
            return "wall_distance_cm", wall
        return None, None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _in_range(value: float | None, lower: float, upper: float) -> bool:
    return value is not None and lower <= value <= upper
