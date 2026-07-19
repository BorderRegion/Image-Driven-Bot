from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple


@dataclass(frozen=True)
class Detection:
    cls: str
    bbox: Tuple[float, float, float, float]
    conf: float
    frame_w: int
    frame_h: int
    class_id: int | None = None

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y2(self) -> float:
        return self.bbox[3]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def clipped(self) -> "Detection":
        x1, y1, x2, y2 = clip_bbox(self.bbox, self.frame_w, self.frame_h)
        return Detection(self.cls, (x1, y1, x2, y2), self.conf, self.frame_w, self.frame_h, self.class_id)


def clip_bbox(bbox: Iterable[float], frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = min(max(x1, 0.0), max(frame_w - 1, 0))
    x2 = min(max(x2, 0.0), max(frame_w - 1, 0))
    y1 = min(max(y1, 0.0), max(frame_h - 1, 0))
    y2 = min(max(y2, 0.0), max(frame_h - 1, 0))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def expand_bbox(
    bbox: Iterable[float],
    frame_w: int,
    frame_h: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = clip_bbox(bbox, frame_w, frame_h)
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    ex1, ey1, ex2, ey2 = clip_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), frame_w, frame_h)
    return int(round(ex1)), int(round(ey1)), int(round(ex2)), int(round(ey2))
