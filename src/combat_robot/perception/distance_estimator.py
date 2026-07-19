from __future__ import annotations

from dataclasses import dataclass, field

from .types import Detection


@dataclass(frozen=True)
class PillarDimensions:
    width_m: float = 0.18
    depth_m: float = 0.15
    height_m: float = 0.37


@dataclass(frozen=True)
class PillarDistanceConfig:
    dimensions: PillarDimensions = field(default_factory=PillarDimensions)
    focal_length_px: float = 0.0
    method: str = "pillar_height"
    enabled: bool = True
    min_pixel_size: float = 2.0

    @property
    def calibrated(self) -> bool:
        return self.enabled and self.focal_length_px > 0.0


@dataclass(frozen=True)
class DistanceEstimate:
    distance_m: float | None
    method: str
    pixel_size: float | None
    real_size_m: float | None
    calibrated: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "method": self.method,
            "calibrated": self.calibrated,
            "reason": self.reason,
        }
        if self.distance_m is not None:
            data["distance_m"] = round(self.distance_m, 3)
        if self.pixel_size is not None:
            data["pixel_size"] = round(self.pixel_size, 2)
        if self.real_size_m is not None:
            data["real_size_m"] = round(self.real_size_m, 3)
        return data


def estimate_pillar_distance(det: Detection, config: PillarDistanceConfig | None = None) -> DistanceEstimate:
    cfg = config or PillarDistanceConfig()
    method = cfg.method
    if det.cls != "pillar":
        return DistanceEstimate(None, method, None, None, cfg.calibrated, "not a pillar detection")
    if not cfg.enabled:
        return DistanceEstimate(None, method, None, None, False, "distance estimation disabled")
    if cfg.focal_length_px <= 0.0:
        return DistanceEstimate(None, method, None, _real_size_for_method(cfg), False, "camera focal_length_px is not calibrated")

    pixel_size = _pixel_size_for_method(det, cfg)
    real_size_m = _real_size_for_method(cfg)
    if real_size_m is None:
        return DistanceEstimate(None, method, pixel_size, None, cfg.calibrated, "unsupported distance method")
    if pixel_size is None or pixel_size < cfg.min_pixel_size:
        return DistanceEstimate(None, method, pixel_size, real_size_m, cfg.calibrated, "pillar pixel size too small")

    distance_m = cfg.focal_length_px * real_size_m / pixel_size
    return DistanceEstimate(distance_m, method, pixel_size, real_size_m, True, "ok")


def focal_length_from_known_distance(pixel_size: float, real_size_m: float, distance_m: float) -> float:
    if pixel_size <= 0:
        raise ValueError("pixel_size must be positive")
    if real_size_m <= 0:
        raise ValueError("real_size_m must be positive")
    if distance_m <= 0:
        raise ValueError("distance_m must be positive")
    return pixel_size * distance_m / real_size_m


def _pixel_size_for_method(det: Detection, config: PillarDistanceConfig) -> float | None:
    if config.method == "pillar_height":
        return det.height
    if config.method in {"pillar_width_18cm", "pillar_depth_15cm"}:
        return det.width
    return None


def _real_size_for_method(config: PillarDistanceConfig) -> float | None:
    if config.method == "pillar_height":
        return config.dimensions.height_m
    if config.method == "pillar_width_18cm":
        return config.dimensions.width_m
    if config.method == "pillar_depth_15cm":
        return config.dimensions.depth_m
    return None
