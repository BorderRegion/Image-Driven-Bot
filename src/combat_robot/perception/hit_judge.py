from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .types import Detection, expand_bbox


@dataclass(frozen=True)
class VisualHitJudgeConfig:
    pixel_diff_threshold: float = 28.0
    min_mean_diff: float = 10.0
    min_changed_ratio: float = 0.08
    crop_padding_ratio: float = 0.20


@dataclass(frozen=True)
class HitJudgeResult:
    hit: bool
    confidence: float
    mean_diff: float
    changed_ratio: float
    reason: str


class VisualHitJudge:
    """Frame-difference hit judge.

    This is a conservative visual-only placeholder. It is evidence of visible
    motion/change in the gong region, not proof of physical impact.
    """

    def __init__(self, config: VisualHitJudgeConfig | None = None):
        self.config = config or VisualHitJudgeConfig()

    def judge(self, before_frame: Any, after_frame: Any, target: Detection | None = None) -> HitJudgeResult:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is required for visual hit judgement") from exc

        if before_frame is None or after_frame is None:
            return HitJudgeResult(False, 0.0, 0.0, 0.0, "missing frame")
        if before_frame.shape != after_frame.shape:
            return HitJudgeResult(False, 0.0, 0.0, 0.0, "frame shape mismatch")

        before = before_frame
        after = after_frame
        if target is not None:
            h, w = before.shape[:2]
            x1, y1, x2, y2 = expand_bbox(target.bbox, w, h, self.config.crop_padding_ratio)
            before = before[y1:y2, x1:x2]
            after = after[y1:y2, x1:x2]
            if before.size == 0 or after.size == 0:
                return HitJudgeResult(False, 0.0, 0.0, 0.0, "empty target crop")

        diff = np.abs(before.astype("float32") - after.astype("float32"))
        if diff.ndim == 3:
            diff = diff.mean(axis=2)
        mean_diff = float(diff.mean())
        changed_ratio = float((diff >= self.config.pixel_diff_threshold).mean())
        mean_score = min(mean_diff / max(self.config.min_mean_diff, 1e-6), 1.0)
        ratio_score = min(changed_ratio / max(self.config.min_changed_ratio, 1e-6), 1.0)
        confidence = max(mean_score, ratio_score)
        hit = mean_diff >= self.config.min_mean_diff or changed_ratio >= self.config.min_changed_ratio
        reason = "visual change above threshold" if hit else "visual change below threshold"
        return HitJudgeResult(hit, confidence, mean_diff, changed_ratio, reason)
