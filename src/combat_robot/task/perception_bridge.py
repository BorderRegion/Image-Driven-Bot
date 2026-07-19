from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.hit_judge import VisualHitJudge
from combat_robot.perception.label_ocr import LabelTask, TesseractLabelOcr, majority_vote, parse_label_text
from combat_robot.perception.qr_scanner import QR_RETRY_EXHAUSTED, OpenCvQrScanner, QRResult
from combat_robot.perception.types import Detection, clip_bbox, expand_bbox
from combat_robot.perception.yolo_detector import filter_detections

from .state_machine import StateStepInput, TaskState


@dataclass(frozen=True)
class BridgeDetails:
    ocr_attempted: bool = False
    qr_attempted: bool = False
    hit_attempted: bool = False
    ocr_samples: int = 0
    qr_attempts: int = 0
    ocr_error: str | None = None
    qr_error: str | None = None
    hit_error: str | None = None
    qr_target_class: str | None = None
    qr_target_bbox: tuple[float, float, float, float] | None = None
    qr_raw_text: str | None = None
    qr_gong_id: int | None = None
    qr_matched: bool | None = None
    qr_points_count: int = 0
    qr_scene_tilt_deg: float | None = None
    label_text_tilt_deg: float | None = None
    label_frontality_score: float | None = None
    label_white_aspect_ratio: float | None = None
    label_white_fill_ratio: float | None = None
    label_text_span_ratio: float | None = None
    label_bbox_aspect_ratio: float | None = None
    label_to_pillar_width_ratio: float | None = None
    label_offset_in_pillar: float | None = None
    label_side_color_ratio: float | None = None
    label_side_color_imbalance: float | None = None
    ocr_last_raw_text: str | None = None
    ocr_last_normalized_text: str | None = None
    ocr_last_position_id: int | None = None
    ocr_last_action_key: str | None = None
    ocr_last_matched: bool | None = None
    ocr_vote_position_id: int | None = None
    ocr_vote_action_key: str | None = None
    ocr_vote_matched: bool | None = None
    ocr_crop_path: str | None = None
    ocr_variant_paths: tuple[str, ...] = ()
    ocr_text_path: str | None = None
    qr_roi_paths: tuple[str, ...] = ()
    qr_variant_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class BridgeOutput:
    step_input: StateStepInput
    details: BridgeDetails


@dataclass
class RuntimePerceptionBridge:
    label_ocr: Any = field(default_factory=TesseractLabelOcr)
    qr_scanner: Any = field(default_factory=OpenCvQrScanner)
    hit_judge: Any = field(default_factory=VisualHitJudge)
    ocr_vote_frames: int = 3
    ocr_min_vote_ratio: float = 0.60
    qr_retry_frames: int = 5
    # First frame(s) after entering SCAN_QR are captured while the chassis
    # is still finishing its last timed motion command -> motion blur. A
    # blurred frame decodes as failure and silently burns 1/qr_retry_frames
    # of the budget. Settle frames are scanned but their failures are free.
    qr_settle_frames: int = 1
    max_cached_label_age_frames: int = 2
    _before_attack_frame: Any = field(default=None, init=False, repr=False)
    _before_attack_gong: Detection | None = field(default=None, init=False, repr=False)
    _ocr_samples: list[LabelTask] = field(default_factory=list, init=False, repr=False)
    _qr_attempts: int = field(default=0, init=False, repr=False)
    _qr_state_frames: int = field(default=0, init=False, repr=False)
    _last_label_frame: Any = field(default=None, init=False, repr=False)
    _last_label_detection: Detection | None = field(default=None, init=False, repr=False)
    _last_label_age_frames: int = field(default=9999, init=False, repr=False)

    def build_input(
        self,
        state: TaskState,
        frame: Any,
        detections: Sequence[Detection],
        distance: DistanceObservation | None = None,
    ) -> BridgeOutput:
        ocr_task = None
        qr_result = None
        hit = None
        step_distance = distance
        details = BridgeDetails()
        self._update_label_cache(frame, detections)

        if state != TaskState.OCR_LABEL:
            self._ocr_samples.clear()
        if state != TaskState.SCAN_QR:
            self._qr_attempts = 0
            self._qr_state_frames = 0

        gong = _pick_largest(detections, "gong")
        qrcode = _pick_largest(detections, "qrcode")
        label_for_tilt = _pick_highest_confidence(detections, "label")
        pillar_for_frontality = _pick_largest(detections, "pillar")
        if state in {TaskState.APPROACH_PILLAR, TaskState.CIRCLE_SEARCH_LABEL, TaskState.LABEL_LOCK, TaskState.OCR_LABEL}:
            label_tilt = estimate_label_text_tilt_deg(frame, label_for_tilt)
            if label_tilt is not None:
                step_distance = _distance_with_feature(step_distance, "label_text_tilt_deg", label_tilt)
                details = _replace(details, label_text_tilt_deg=round(float(label_tilt), 2))
            frontality = estimate_label_frontality(frame, label_for_tilt, pillar_for_frontality)
            if frontality is not None:
                for key, value in frontality.items():
                    step_distance = _distance_with_feature(step_distance, key, value)
                details = _replace(
                    details,
                    label_frontality_score=round(float(frontality.get("label_frontality_score", 0.0)), 3),
                    label_white_aspect_ratio=round(float(frontality.get("label_white_aspect_ratio", 0.0)), 3),
                    label_white_fill_ratio=round(float(frontality.get("label_white_fill_ratio", 0.0)), 3),
                    label_text_span_ratio=round(float(frontality.get("label_text_span_ratio", 0.0)), 3),
                    label_bbox_aspect_ratio=_round_optional(frontality.get("label_bbox_aspect_ratio")),
                    label_to_pillar_width_ratio=_round_optional(frontality.get("label_to_pillar_width_ratio")),
                    label_offset_in_pillar=_round_optional(frontality.get("label_offset_in_pillar")),
                    label_side_color_ratio=_round_optional(frontality.get("label_side_color_ratio")),
                    label_side_color_imbalance=_round_optional(frontality.get("label_side_color_imbalance")),
                )
        if state in {TaskState.FINE_ALIGN, TaskState.EXECUTE_ATTACK} and gong is not None:
            self._before_attack_frame = frame.copy() if hasattr(frame, "copy") else frame
            self._before_attack_gong = gong

        if state == TaskState.OCR_LABEL:
            label = _pick_highest_confidence(detections, "label")
            ocr_frame = frame
            details = _replace(details, ocr_attempted=True)
            if label is None:
                cached = self._cached_label()
                if cached is None:
                    self._ocr_samples.clear()
                    ocr_task = parse_label_text("")
                    details = _replace(details, ocr_error="missing label")
                else:
                    ocr_frame, label = cached
            if label is not None:
                try:
                    sample = self.label_ocr.recognize_frame(ocr_frame, label)
                    self._ocr_samples.append(sample)
                    ocr_debug = getattr(self.label_ocr, "last_debug", {}) or {}
                    details = _replace(details, ocr_samples=len(self._ocr_samples))
                    details = _replace(
                        details,
                        ocr_last_raw_text=sample.raw_text,
                        ocr_last_normalized_text=sample.normalized_text,
                        ocr_last_position_id=sample.position_id,
                        ocr_last_action_key=sample.action_key,
                        ocr_last_matched=sample.matched,
                        ocr_crop_path=_as_str_or_none(ocr_debug.get("crop_path")),
                        ocr_variant_paths=_as_str_tuple(ocr_debug.get("variant_paths")),
                        ocr_text_path=_as_str_or_none(ocr_debug.get("text_path")),
                    )
                    if sample.matched:
                        ocr_task = sample
                        details = _replace(
                            details,
                            ocr_vote_position_id=sample.position_id,
                            ocr_vote_action_key=sample.action_key,
                            ocr_vote_matched=True,
                        )
                        self._ocr_samples.clear()
                except Exception as exc:
                    details = _replace(details, ocr_error=str(exc))
                required = max(1, self.ocr_vote_frames)
                if ocr_task is None and len(self._ocr_samples) >= required:
                    ocr_task = majority_vote(self._ocr_samples, min_ratio=self.ocr_min_vote_ratio)
                    details = _replace(
                        details,
                        ocr_vote_position_id=ocr_task.position_id,
                        ocr_vote_action_key=ocr_task.action_key,
                        ocr_vote_matched=ocr_task.matched,
                    )
                    self._ocr_samples.clear()

        if state == TaskState.SCAN_QR:
            details = _replace(details, qr_attempted=True)
            qr_target = qrcode or gong
            tilt_deg = estimate_qr_scene_tilt_deg(frame, qr_target)
            if tilt_deg is not None:
                step_distance = _distance_with_feature(step_distance, "black_white_boundary_angle_deg", tilt_deg)
                details = _replace(details, qr_scene_tilt_deg=round(float(tilt_deg), 2))
            if qr_target is not None:
                details = _replace(
                    details,
                    qr_target_class=qr_target.cls,
                    qr_target_bbox=tuple(float(value) for value in qr_target.bbox),
                )
                try:
                    qr_result = _first_matched(self.qr_scanner.scan_frame(frame, qr_target))
                    qr_debug = getattr(self.qr_scanner, "last_debug", {}) or {}
                    details = _replace(
                        details,
                        qr_roi_paths=_as_str_tuple(qr_debug.get("roi_paths")),
                        qr_variant_paths=_as_str_tuple(qr_debug.get("variant_paths")),
                    )
                    if qr_result is not None:
                        details = _replace(
                            details,
                            qr_raw_text=qr_result.raw_text,
                            qr_gong_id=qr_result.gong_id,
                            qr_matched=qr_result.matched,
                            qr_points_count=len(qr_result.points),
                        )
                except Exception as exc:
                    details = _replace(details, qr_error=str(exc))
            else:
                details = _replace(details, qr_error="missing qrcode/gong")
            self._qr_state_frames += 1
            if qr_result is not None and qr_result.matched:
                self._qr_attempts = 0
            elif self._qr_state_frames <= max(0, int(self.qr_settle_frames)):
                # Settling after arrival: scan happened (a lucky decode still
                # counts) but a failure is free -- the frame was likely
                # motion-blurred by the previous command.
                details = _replace(details, qr_attempts=self._qr_attempts)
            else:
                self._qr_attempts += 1
                details = _replace(details, qr_attempts=self._qr_attempts)
                if self._qr_attempts >= max(1, self.qr_retry_frames):
                    qr_result = QRResult(QR_RETRY_EXHAUSTED, None, False)
                    self._qr_attempts = 0

        if state == TaskState.HIT_JUDGE:
            details = _replace(details, hit_attempted=True)
            if self._before_attack_frame is not None:
                try:
                    hit_result = self.hit_judge.judge(self._before_attack_frame, frame, self._before_attack_gong)
                    hit = hit_result.hit
                except Exception as exc:
                    details = _replace(details, hit_error=str(exc))

        return BridgeOutput(
            StateStepInput(detections=detections, distance=step_distance, ocr_task=ocr_task, qr_result=qr_result, hit=hit),
            details,
        )

    def _update_label_cache(self, frame: Any, detections: Sequence[Detection]) -> None:
        label = _pick_highest_confidence(detections, "label")
        if label is not None:
            self._last_label_frame = frame.copy() if hasattr(frame, "copy") else frame
            self._last_label_detection = label
            self._last_label_age_frames = 0
            return
        self._last_label_age_frames += 1
        if self._last_label_age_frames > max(0, self.max_cached_label_age_frames):
            self._last_label_frame = None
            self._last_label_detection = None

    def _cached_label(self) -> tuple[Any, Detection] | None:
        if self._last_label_frame is None or self._last_label_detection is None:
            return None
        if self._last_label_age_frames > max(0, self.max_cached_label_age_frames):
            return None
        return self._last_label_frame, self._last_label_detection


def _pick_largest(detections: Sequence[Detection], cls: str) -> Detection | None:
    candidates = filter_detections(detections, cls)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.area)


def _pick_highest_confidence(detections: Sequence[Detection], cls: str) -> Detection | None:
    candidates = filter_detections(detections, cls)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.conf)


def _first_matched(results: Sequence[QRResult]) -> QRResult | None:
    for result in results:
        if result.matched:
            return result
    return results[0] if results else None


def estimate_qr_scene_tilt_deg(frame: Any, target: Detection | None = None) -> float | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    except Exception:
        return None
    height, width = gray.shape[:2]
    if height < 80 or width < 120:
        return None

    roi_y1 = int(height * 0.28)
    roi_y2 = height
    if target is not None:
        tx1 = max(0, int(target.x1 - target.width * 1.5))
        tx2 = min(width, int(target.x2 + target.width * 1.5))
        if tx2 - tx1 >= width * 0.25:
            roi_x1, roi_x2 = tx1, tx2
        else:
            roi_x1, roi_x2 = 0, width
    else:
        roi_x1, roi_x2 = 0, width
    roi = gray[roi_y1:roi_y2, roi_x1:roi_x2]
    if roi.size == 0:
        return None

    try:
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        edges = cv2.Canny(blurred, 45, 135)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=max(24, int(width * 0.06)),
            minLineLength=max(40, int(width * 0.16)),
            maxLineGap=max(12, int(width * 0.035)),
        )
    except Exception:
        return None
    if lines is None:
        return None

    horizontal: list[tuple[float, float]] = []
    vertical: list[tuple[float, float]] = []
    for raw in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [float(value) for value in raw]
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length < 40.0:
            continue
        angle = _line_angle_deg(dx, dy)
        if abs(angle) <= 32.0:
            horizontal.append((angle, length))
            continue
        if abs(abs(angle) - 90.0) <= 28.0:
            vertical_tilt = angle - 90.0 if angle > 0.0 else angle + 90.0
            vertical.append((vertical_tilt, length * 0.7))
    if horizontal:
        return _weighted_angle(horizontal)
    if vertical:
        return _weighted_angle(vertical)
    return None


def estimate_label_text_tilt_deg(frame: Any, label: Detection | None = None) -> float | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if frame is None or label is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = expand_bbox(label.bbox, frame_w, frame_h, 0.06)
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    except Exception:
        return None
    if gray.size == 0:
        return None
    height, width = gray.shape[:2]
    if height < 18 or width < 24:
        return None

    try:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_w = max(3, int(round(width * 0.06)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
        connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(connected, 40, 120)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=max(10, int(width * 0.12)),
            minLineLength=max(12, int(width * 0.22)),
            maxLineGap=max(4, int(width * 0.04)),
        )
    except Exception:
        return None

    candidates: list[tuple[float, float]] = []
    if lines is not None:
        for raw in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [float(value) for value in raw]
            dx, dy = x2 - x1, y2 - y1
            length = (dx * dx + dy * dy) ** 0.5
            if length < max(12.0, width * 0.18):
                continue
            angle = _line_angle_deg(dx, dy)
            if abs(angle) <= 35.0:
                candidates.append((angle, length))
    if candidates:
        return _weighted_angle(candidates)

    try:
        ys, xs = np.where(connected > 0)
        if len(xs) < max(20, int(width * height * 0.01)):
            return None
        points = np.column_stack([xs, ys]).astype(np.float32)
        rect = cv2.minAreaRect(points)
        angle = float(rect[-1])
        if angle < -45.0:
            angle += 90.0
        if angle > 45.0:
            angle -= 90.0
        return angle
    except Exception:
        return None


def estimate_label_frontality(
    frame: Any,
    label: Detection | None = None,
    pillar: Detection | None = None,
) -> dict[str, float] | None:
    """Estimate whether the detected label paper is close to a frontal view.

    Text tilt only says that black strokes are roughly horizontal; a side-view
    label can still have horizontal text but be too oblique for reliable OCR.
    The real field label is a mostly vertical paper strip on a rectangular
    pillar, so the score combines the white-paper shape with calibrated pose
    cues from the label/pillar boxes and the amount of colored pillar side
    visible beside the label.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if frame is None or label is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        frame_h, frame_w = frame.shape[:2]
        lx1, ly1, lx2, ly2 = clip_bbox(label.bbox, frame_w, frame_h)
        label_w = max(1.0, lx2 - lx1)
        label_h = max(1.0, ly2 - ly1)
        label_bbox_aspect = float(label_w / label_h)
        x1, y1, x2, y2 = expand_bbox(label.bbox, frame_w, frame_h, 0.04)
        crop = frame[y1:y2, x1:x2]
    except Exception:
        return None
    if crop.size == 0:
        return None
    height, width = crop.shape[:2]
    if height < 24 or width < 32:
        return None

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV) if len(crop.shape) == 3 else None
        if hsv is None:
            saturation = np.zeros_like(gray)
            value = gray
        else:
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]
        white_mask = ((value >= 150) & (saturation <= 95)).astype("uint8") * 255
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(3, int(round(width * 0.035))), max(3, int(round(height * 0.035)))),
        )
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return None
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    if contour_area < max(180.0, float(width * height) * 0.08):
        return None
    px, py, pw, ph = cv2.boundingRect(contour)
    if pw < max(18, int(width * 0.18)) or ph < max(14, int(height * 0.18)):
        return None

    rect_area = float(max(1, pw * ph))
    crop_area = float(max(1, width * height))
    aspect = float(pw / max(1, ph))
    fill_ratio = float(contour_area / rect_area)
    white_area_ratio = float(contour_area / crop_area)
    white_width_ratio = float(pw / max(1, width))

    text_span_ratio = 0.0
    text_area_ratio = 0.0
    try:
        inner = gray[py : py + ph, px : px + pw]
        if inner.size:
            _, inv = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            dark = (inv > 0) & (inner < 175)
            ys, xs = np.where(dark)
            text_area_ratio = float(len(xs) / max(1, pw * ph))
            if len(xs) >= max(12, int(pw * ph * 0.004)):
                text_span_ratio = float((int(xs.max()) - int(xs.min()) + 1) / max(1, pw))
    except Exception:
        text_span_ratio = 0.0
        text_area_ratio = 0.0

    label_to_pillar_width_ratio: float | None = None
    label_offset_in_pillar: float | None = None
    if pillar is not None:
        try:
            px1, _py1, px2, _py2 = clip_bbox(pillar.bbox, frame_w, frame_h)
            pillar_w = max(1.0, px2 - px1)
            label_to_pillar_width_ratio = float(label_w / pillar_w)
            label_offset_in_pillar = float((((lx1 + lx2) / 2.0) - ((px1 + px2) / 2.0)) / max(1.0, pillar_w / 2.0))
        except Exception:
            label_to_pillar_width_ratio = None
            label_offset_in_pillar = None

    side_color_ratio, side_color_imbalance = _estimate_label_side_color(
        frame,
        (lx1, ly1, lx2, ly2),
        pillar.bbox if pillar is not None else None,
    )

    shape_score = _label_shape_score(aspect)
    bbox_shape_score = _label_shape_score(label_bbox_aspect)
    fill_score = _clip01((fill_ratio - 0.50) / 0.30)
    width_score = _clip01((white_width_ratio - 0.55) / 0.25)
    text_score = _clip01((text_span_ratio - 0.25) / 0.30)
    paper_score = 0.55 * shape_score + 0.20 * fill_score + 0.10 * width_score + 0.15 * text_score

    if label_to_pillar_width_ratio is not None:
        pillar_width_score = _clip01((label_to_pillar_width_ratio - 0.30) / 0.32)
    else:
        pillar_width_score = None
    if label_offset_in_pillar is not None:
        offset_score = 1.0 - _clip01((abs(label_offset_in_pillar) - 0.15) / 0.50)
    else:
        offset_score = None
    if side_color_ratio is not None:
        side_clear_score = 1.0 - _clip01((side_color_ratio - 0.12) / 0.78)
    else:
        side_clear_score = None

    if pillar_width_score is not None and offset_score is not None and side_clear_score is not None:
        score = (
            0.25 * max(shape_score, bbox_shape_score)
            + 0.30 * side_clear_score
            + 0.25 * pillar_width_score
            + 0.20 * offset_score
        )
    elif side_clear_score is not None:
        score = 0.55 * paper_score + 0.45 * side_clear_score
    else:
        score = paper_score

    result = {
        "label_frontality_score": round(float(_clip01(score)), 6),
        "label_white_aspect_ratio": round(aspect, 6),
        "label_white_fill_ratio": round(fill_ratio, 6),
        "label_white_area_ratio": round(white_area_ratio, 6),
        "label_white_width_ratio": round(white_width_ratio, 6),
        "label_text_span_ratio": round(text_span_ratio, 6),
        "label_text_area_ratio": round(text_area_ratio, 6),
        "label_bbox_aspect_ratio": round(label_bbox_aspect, 6),
        "label_shape_score": round(float(shape_score), 6),
        "label_paper_score": round(float(_clip01(paper_score)), 6),
    }
    if label_to_pillar_width_ratio is not None:
        result["label_to_pillar_width_ratio"] = round(label_to_pillar_width_ratio, 6)
        result["label_pillar_width_score"] = round(float(pillar_width_score or 0.0), 6)
    if label_offset_in_pillar is not None:
        result["label_offset_in_pillar"] = round(label_offset_in_pillar, 6)
        result["label_offset_score"] = round(float(offset_score or 0.0), 6)
    if side_color_ratio is not None:
        result["label_side_color_ratio"] = round(side_color_ratio, 6)
        result["label_side_color_imbalance"] = round(side_color_imbalance, 6)
        result["label_side_clear_score"] = round(float(side_clear_score or 0.0), 6)
    return result


def _estimate_label_side_color(
    frame: Any,
    label_bbox: tuple[float, float, float, float],
    pillar_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[float | None, float | None]:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None, None
    if frame is None or getattr(frame, "size", 0) == 0 or len(frame.shape) < 3:
        return None, None
    try:
        frame_h, frame_w = frame.shape[:2]
        lx1, ly1, lx2, ly2 = clip_bbox(label_bbox, frame_w, frame_h)
        label_w = max(1.0, lx2 - lx1)
        label_h = max(1.0, ly2 - ly1)
        band_y1 = int(max(0.0, ly1 + label_h * 0.08))
        band_y2 = int(min(float(frame_h), ly2 - label_h * 0.08))
        if band_y2 <= band_y1:
            band_y1, band_y2 = int(max(0.0, ly1)), int(min(float(frame_h), ly2))
        if pillar_bbox is not None:
            px1, py1, px2, py2 = clip_bbox(pillar_bbox, frame_w, frame_h)
            band_y1 = int(max(float(band_y1), py1, ly1))
            band_y2 = int(min(float(band_y2), py2, ly2))
            left = (int(max(0.0, px1)), band_y1, int(max(px1, lx1)), band_y2)
            right = (int(min(lx2, px2)), band_y1, int(min(float(frame_w), px2)), band_y2)
        else:
            side_w = max(12.0, label_w * 0.65)
            left = (int(max(0.0, lx1 - side_w)), band_y1, int(max(0.0, lx1)), band_y2)
            right = (int(min(float(frame_w), lx2)), band_y1, int(min(float(frame_w), lx2 + side_w)), band_y2)
        if band_y2 <= band_y1:
            return None, None
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        color_mask = (saturation >= 70) & (value >= 45)

        def count_color(box: tuple[int, int, int, int]) -> int:
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                return 0
            region = color_mask[y1:y2, x1:x2]
            if region.size == 0:
                return 0
            return int(np.count_nonzero(region))

        left_count = count_color(left)
        right_count = count_color(right)
        total = left_count + right_count
        ratio = float(total / max(1.0, label_w * label_h))
        imbalance = float((right_count - left_count) / max(1, total))
        return ratio, imbalance
    except Exception:
        return None, None


def _distance_with_feature(
    distance: DistanceObservation | None,
    key: str,
    value: float,
) -> DistanceObservation:
    if distance is None:
        return DistanceObservation(features={key: float(value)})
    features = dict(distance.features or {})
    features[key] = float(value)
    return DistanceObservation(
        primary_distance_type=distance.primary_distance_type,
        primary_distance_cm=distance.primary_distance_cm,
        estimates=distance.estimates,
        features=features,
        frame_index=distance.frame_index,
        age_frames=distance.age_frames,
        estimate_ms=distance.estimate_ms,
        error=distance.error,
    )


def _line_angle_deg(dx: float, dy: float) -> float:
    import math

    angle = math.degrees(math.atan2(dy, dx))
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0
    return angle


def _weighted_angle(items: Sequence[tuple[float, float]]) -> float | None:
    total = sum(weight for _, weight in items)
    if total <= 0.0:
        return None
    return sum(angle * weight for angle, weight in items) / total


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _label_shape_score(aspect: float) -> float:
    """Score the paper shape for both real vertical labels and legacy tests."""
    if aspect < 0.45:
        return _clip01((aspect - 0.22) / 0.23)
    if aspect < 0.62:
        return _clip01((aspect - 0.45) / 0.17)
    if aspect <= 1.75:
        return 1.0
    return _clip01((2.25 - aspect) / 0.50)


def _round_optional(value: object, digits: int = 3) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _replace(details: BridgeDetails, **changes) -> BridgeDetails:
    data = {
        "ocr_attempted": details.ocr_attempted,
        "qr_attempted": details.qr_attempted,
        "hit_attempted": details.hit_attempted,
        "ocr_samples": details.ocr_samples,
        "qr_attempts": details.qr_attempts,
        "ocr_error": details.ocr_error,
        "qr_error": details.qr_error,
        "hit_error": details.hit_error,
        "qr_target_class": details.qr_target_class,
        "qr_target_bbox": details.qr_target_bbox,
        "qr_raw_text": details.qr_raw_text,
        "qr_gong_id": details.qr_gong_id,
        "qr_matched": details.qr_matched,
        "qr_points_count": details.qr_points_count,
        "qr_scene_tilt_deg": details.qr_scene_tilt_deg,
        "label_text_tilt_deg": details.label_text_tilt_deg,
        "label_frontality_score": details.label_frontality_score,
        "label_white_aspect_ratio": details.label_white_aspect_ratio,
        "label_white_fill_ratio": details.label_white_fill_ratio,
        "label_text_span_ratio": details.label_text_span_ratio,
        "label_bbox_aspect_ratio": details.label_bbox_aspect_ratio,
        "label_to_pillar_width_ratio": details.label_to_pillar_width_ratio,
        "label_offset_in_pillar": details.label_offset_in_pillar,
        "label_side_color_ratio": details.label_side_color_ratio,
        "label_side_color_imbalance": details.label_side_color_imbalance,
        "ocr_last_raw_text": details.ocr_last_raw_text,
        "ocr_last_normalized_text": details.ocr_last_normalized_text,
        "ocr_last_position_id": details.ocr_last_position_id,
        "ocr_last_action_key": details.ocr_last_action_key,
        "ocr_last_matched": details.ocr_last_matched,
        "ocr_vote_position_id": details.ocr_vote_position_id,
        "ocr_vote_action_key": details.ocr_vote_action_key,
        "ocr_vote_matched": details.ocr_vote_matched,
        "ocr_crop_path": details.ocr_crop_path,
        "ocr_variant_paths": details.ocr_variant_paths,
        "ocr_text_path": details.ocr_text_path,
        "qr_roi_paths": details.qr_roi_paths,
        "qr_variant_paths": details.qr_variant_paths,
    }
    data.update(changes)
    return BridgeDetails(**data)


def _as_str_or_none(value: object) -> str | None:
    return str(value) if value else None


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value if item)
