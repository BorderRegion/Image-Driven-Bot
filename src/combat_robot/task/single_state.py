from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from combat_robot.control.motion_primitives import MotionDecision, MotionPrimitives
from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.types import Detection
from combat_robot.perception.yolo_detector import filter_detections


class SingleState(str, Enum):
    SEARCH_PILLAR = "search_pillar"
    APPROACH_PILLAR = "approach_pillar"
    CIRCLE_SEARCH_LABEL = "circle_search_label"
    LABEL_LOCK = "label_lock"
    SEARCH_GONG = "search_gong"
    APPROACH_GONG = "approach_gong"
    FINE_ALIGN = "fine_align"


@dataclass(frozen=True)
class SingleStateDecision:
    state: SingleState
    motion: MotionDecision
    selected_target: str | None
    next_hint: str


def decide_single_state(
    state: SingleState | str,
    detections: Sequence[Detection],
    motion: MotionPrimitives,
    clockwise: bool = True,
    distance: DistanceObservation | None = None,
    attack_stop_area: float | None = None,
    attack_stop_area_ratio: float | None = None,
    label_orbit_coarse: bool = False,
) -> SingleStateDecision:
    current = SingleState(state)
    pillar = _pick_largest(detections, "pillar")
    label = _pick_highest_confidence(detections, "label", min_conf=motion.config.label_min_conf)
    gong = _pick_largest(detections, "gong")
    qrcode = _pick_largest(detections, "qrcode")
    pillar_or_label = pillar or label

    if current == SingleState.SEARCH_PILLAR:
        if pillar_or_label is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "stay_search_pillar")
        decision = motion.align_to_center(pillar_or_label)
        return SingleStateDecision(current, decision, pillar_or_label.cls, "approach_pillar")

    if current == SingleState.APPROACH_PILLAR:
        if pillar_or_label is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "search_pillar")
        stop_area = motion.config.pillar_stop_area if pillar_or_label.cls == "pillar" else motion.config.label_fallback_stop_area
        decision = motion.approach_until_area(
            pillar_or_label,
            stop_area=stop_area,
            distance=distance,
            stop_distance_cm=motion.config.pillar_stop_distance_cm,
            forward_steer=True,
        )
        next_hint = "circle_search_label" if _target_reached(decision) else "approach_pillar"
        return SingleStateDecision(current, decision, pillar_or_label.cls, next_hint)

    if current == SingleState.CIRCLE_SEARCH_LABEL:
        decision = motion.circle_search_label(
            pillar,
            label,
            clockwise=clockwise,
            distance=distance,
            coarse=label_orbit_coarse,
        )
        next_hint = "label_lock" if label is not None else "circle_search_label"
        return SingleStateDecision(current, decision, "label" if label else "pillar" if pillar else None, next_hint)

    if current == SingleState.LABEL_LOCK:
        if label is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "circle_search_label")
        decision = motion.align_to_center(label)
        return SingleStateDecision(current, decision, "label", "ocr_label")

    if current == SingleState.SEARCH_GONG:
        if qrcode is not None:
            decision = motion.align_to_center(qrcode)
            next_hint = "approach_gong" if decision.action.value == "locked" else "stay_search_gong"
            return SingleStateDecision(current, decision, "qrcode", next_hint)
        if gong is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "stay_search_gong")
        decision = motion.align_to_center(gong)
        return SingleStateDecision(current, decision, "gong", "approach_gong")

    if current == SingleState.APPROACH_GONG:
        if gong is not None:
            decision = motion.approach_until_area(gong, distance=distance, forward_steer=True)
            next_hint = "scan_qr" if _target_reached(decision) else "approach_gong"
            return SingleStateDecision(current, decision, "gong", next_hint)
        if qrcode is not None:
            decision = motion.approach_until_area(
                qrcode,
                stop_area=motion.config.qrcode_scan_stop_area,
                stop_area_ratio=motion.config.qrcode_scan_stop_area_ratio,
                forward_step_override_ms=motion.config.qrcode_approach_step_ms,
                adaptive_forward=False,
            )
            next_hint = "scan_qr" if _target_reached(decision) else "approach_gong"
            return SingleStateDecision(current, decision, "qrcode", next_hint)
        if gong is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "search_gong")

    if current == SingleState.FINE_ALIGN:
        if gong is None:
            decision = motion.search_step("right" if clockwise else "left", distance=distance)
            return SingleStateDecision(current, decision, None, "search_gong")
        decision = motion.fine_align_for_attack(
            gong,
            stop_area=attack_stop_area,
            distance=distance,
            stop_area_ratio=attack_stop_area_ratio,
        )
        next_hint = "execute_attack" if _target_reached(decision) else "fine_align"
        return SingleStateDecision(current, decision, "gong", next_hint)

    raise ValueError(f"unsupported state: {state}")


def _pick_largest(detections: Sequence[Detection], cls: str) -> Detection | None:
    candidates = filter_detections(detections, cls)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.area)


def _pick_highest_confidence(detections: Sequence[Detection], cls: str, min_conf: float = 0.0) -> Detection | None:
    candidates = filter_detections(detections, cls, min_conf=min_conf)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.conf)


def _target_reached(decision: MotionDecision) -> bool:
    if decision.action.value == "locked":
        return True
    if decision.action.value != "stop":
        return False
    return "target reached stop area" in decision.reason or "distance reached stop threshold" in decision.reason
