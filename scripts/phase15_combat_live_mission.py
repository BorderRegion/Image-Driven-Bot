#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.config_utils import as_bool, as_float, as_int, as_str, get_nested, load_simple_yaml
from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.distance_runtime import (
    DistanceObservation,
    RuntimeDistanceConfig,
    RuntimeDistanceEstimator,
)
from combat_robot.perception.distance_estimator import (
    PillarDimensions,
    PillarDistanceConfig,
    estimate_pillar_distance,
)
from combat_robot.perception.label_ocr import TesseractConfig, TesseractLabelOcr
from combat_robot.perception.qr_scanner import OpenCvQrScanner
from combat_robot.perception.types import Detection
from combat_robot.perception.yolo_detector import AtlasAclConfig, AtlasAclYoloDetector
from combat_robot.safety.preflight import render_preflight_report, run_live_readiness_preflight
from combat_robot.safety.safety_monitor import SafetyMonitor, SafetyMonitorConfig
from combat_robot.task.context import TaskContext
from combat_robot.task.perception_bridge import RuntimePerceptionBridge
from combat_robot.task.runtime import step_runtime
from combat_robot.task.state_machine import CombatStateMachine, TaskState


LIVE_CONFIRM_FLAG = "--i-understand-this-can-move-robot"
OPERATOR_SAFE_FLAG = "--operator-confirms-robot-is-safe"
TERMINAL_STATES = {TaskState.SUCCESS, TaskState.ERROR, TaskState.SAFE_STOP}


def source_value(raw: str):
    if raw.isdigit():
        return int(raw)
    return raw


def optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def default_serial_port() -> str:
    return os.environ.get("COMBAT_ROBOT_TRIGGER_SOURCE") or os.environ.get("COMBAT_ROBOT_SERIAL_PORT") or "/dev/ttyAMA0"


def load_runtime_settings(root: Path) -> dict[str, dict[str, Any]]:
    return {
        "system": load_simple_yaml(root / "config" / "system_config.yaml"),
        "thresholds": load_simple_yaml(root / "config" / "thresholds.yaml"),
    }


def field_summary(system_config: dict[str, Any]) -> dict[str, object]:
    return {
        "length_m": as_float(get_nested(system_config, "field", "length_m"), 2.50),
        "width_m": as_float(get_nested(system_config, "field", "width_m"), 2.50),
        "positioning": as_str(get_nested(system_config, "field", "positioning"), "vision_only"),
    }


def build_pillar_dimensions(system_config: dict[str, Any]) -> PillarDimensions:
    return PillarDimensions(
        width_m=as_float(get_nested(system_config, "objects", "pillar", "width_m"), 0.18),
        depth_m=as_float(get_nested(system_config, "objects", "pillar", "depth_m"), 0.15),
        height_m=as_float(get_nested(system_config, "objects", "pillar", "height_m"), 0.37),
    )


def build_pillar_distance_config(system_config: dict[str, Any]) -> PillarDistanceConfig:
    return PillarDistanceConfig(
        dimensions=build_pillar_dimensions(system_config),
        focal_length_px=as_float(get_nested(system_config, "camera", "calibration", "focal_length_px"), 0.0),
        method=as_str(get_nested(system_config, "camera", "calibration", "distance_method"), "pillar_height"),
    )


def pillar_summary(system_config: dict[str, Any]) -> dict[str, object]:
    dims = build_pillar_dimensions(system_config)
    return {
        "width_m": dims.width_m,
        "depth_m": dims.depth_m,
        "height_m": dims.height_m,
    }


def distance_summary(system_config: dict[str, Any]) -> dict[str, object]:
    cfg = build_pillar_distance_config(system_config)
    runtime_cfg = build_runtime_distance_config(system_config)
    return {
        "calibrated": cfg.calibrated,
        "focal_length_px": cfg.focal_length_px,
        "method": cfg.method,
        "formula": "distance_m = focal_length_px * real_size_m / pixel_size",
        "runtime_model": {
            "enabled": runtime_cfg.enabled,
            "module": str(runtime_cfg.module),
            "model": str(runtime_cfg.model),
            "cadence_frames": runtime_cfg.cadence_frames,
            "max_age_frames": runtime_cfg.max_age_frames,
            "valid_pillar_cm": [runtime_cfg.min_pillar_cm, runtime_cfg.max_pillar_cm],
            "valid_wall_cm": [runtime_cfg.min_wall_cm, runtime_cfg.max_wall_cm],
        },
    }


def build_runtime_distance_config(system_config: dict[str, Any]) -> RuntimeDistanceConfig:
    return RuntimeDistanceConfig(
        enabled=get_nested(system_config, "distance_model", "enabled") is True,
        module=Path(as_str(get_nested(system_config, "distance_model", "module"), "/root/yolo_board_work/distance_model.py")),
        model=Path(as_str(get_nested(system_config, "distance_model", "model"), "/root/yolo_board_work/distance_model.json")),
        cadence_frames=as_int(get_nested(system_config, "distance_model", "cadence_frames"), 2),
        max_age_frames=as_int(get_nested(system_config, "distance_model", "max_age_frames"), 6),
        min_pillar_cm=as_float(get_nested(system_config, "distance_model", "min_pillar_cm"), 10.0),
        max_pillar_cm=as_float(get_nested(system_config, "distance_model", "max_pillar_cm"), 85.0),
        min_wall_cm=as_float(get_nested(system_config, "distance_model", "min_wall_cm"), 0.0),
        max_wall_cm=as_float(get_nested(system_config, "distance_model", "max_wall_cm"), 115.0),
        wall_median_window=as_int(get_nested(system_config, "distance_model", "wall_median_window"), 3),
    )


_CONTROL_FRAME_COLORS = {
    "pillar": (255, 180, 0),
    "label": (0, 220, 255),
    "gong": (0, 90, 255),
    "qrcode": (0, 255, 120),
}


def write_control_frame_view(
    cv2: Any,
    out_dir: Path,
    frame: Any,
    detections: Sequence[Detection],
    frame_index: int,
    capture_meta: dict[str, Any] | None,
    state_name: str,
    command: str | None,
    reason: str,
) -> None:
    """Persist the exact frame the state machine consumed, annotated with
    its detections and the command it produced.

    The debug dashboard shows the live camera; with a ~0.5-1.0 s control
    cycle a human watching it sees a *newer* scene than the one that
    produced the command currently executing, which reads as "no gong on
    screen but the robot still approaches". This view removes the
    ambiguity: it is always the decision frame, never the display frame.
    Written atomically (tmp + os.replace) so the dashboard never reads a
    half-written file. Failures are swallowed: diagnostics must never take
    down the mission loop.
    """
    try:
        annotated = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        scale_x = 640.0 / max(1.0, float(frame.shape[1]))
        scale_y = 360.0 / max(1.0, float(frame.shape[0]))
        for det in detections:
            color = _CONTROL_FRAME_COLORS.get(det.cls, (200, 200, 200))
            x1 = int(det.x1 * scale_x)
            y1 = int(det.y1 * scale_y)
            x2 = int(det.x2 * scale_x)
            y2 = int(det.y2 * scale_y)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"{det.cls} {det.conf:.2f}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
        header = f"ctrl frame {frame_index} | {state_name} | cmd={command or '-'}"
        cv2.putText(annotated, header, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated, reason[:78], (6, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

        image_tmp = out_dir / "control_frame_latest.jpg.tmp"
        image_path = out_dir / "control_frame_latest.jpg"
        cv2.imwrite(str(image_tmp), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        os.replace(image_tmp, image_path)

        meta = {
            "frame": frame_index,
            "timestamp": time.time(),
            "capture_seq": (capture_meta or {}).get("capture_seq"),
            "capture_age_ms": (capture_meta or {}).get("capture_age_ms"),
            "state": state_name,
            "command": command,
            "reason": reason,
            "detections": [
                {"class": det.cls, "confidence": round(det.conf, 3), "bbox": [round(v, 1) for v in det.bbox]}
                for det in detections
            ],
        }
        meta_tmp = out_dir / "control_frame_latest.json.tmp"
        meta_path = out_dir / "control_frame_latest.json"
        meta_tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
    except Exception:
        pass


def _forward_profiles_from_thresholds(thresholds: dict[str, Any]) -> tuple[tuple[int, int, int], ...]:
    """Parse visual_servo.calibrated_forward_profiles entries of the form
    {speed: 50, angle: 347, turn: -40} into (speed, angle, turn) tuples."""
    raw = get_nested(thresholds, "visual_servo", "calibrated_forward_profiles", default=None)
    profiles: list[tuple[int, int, int]] = []
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            try:
                profiles.append(
                    (
                        int(entry.get("speed")),
                        int(entry.get("angle", 0)),
                        int(entry.get("turn", 0)),
                    )
                )
            except (TypeError, ValueError):
                continue
    return tuple(profiles)


def build_motion_config(thresholds: dict[str, Any]) -> VisualServoConfig:
    visual = get_nested(thresholds, "visual_servo", default={})
    approach = get_nested(thresholds, "visual_servo", "approach_stop_area", default={})
    approach_ratio = get_nested(thresholds, "visual_servo", "approach_stop_area_ratio", default={})
    min_conf = get_nested(thresholds, "visual_servo", "min_detection_conf", default={})
    bbox_distance = visual.get("pillar_bbox_distance") if isinstance(visual, dict) else {}
    conf_values = [
        as_float(min_conf.get("pillar") if isinstance(min_conf, dict) else None, 0.25),
        as_float(min_conf.get("gong") if isinstance(min_conf, dict) else None, 0.25),
        as_float(min_conf.get("qrcode") if isinstance(min_conf, dict) else None, 0.20),
        as_float(min_conf.get("label") if isinstance(min_conf, dict) else None, 0.30),
    ]
    stop_distance = get_nested(thresholds, "visual_servo", "approach_stop_distance_cm", default={})
    close_target = get_nested(thresholds, "visual_servo", "close_target", default={})
    return VisualServoConfig(
        center_deadband_px=as_float(visual.get("center_deadband_px") if isinstance(visual, dict) else None, 45.0),
        turn_step_ms=as_int(visual.get("turn_step_ms") if isinstance(visual, dict) else None, 300),
        min_turn_step_ms=as_int(visual.get("min_turn_step_ms") if isinstance(visual, dict) else None, 60),
        turn_full_offset_ratio=as_float(
            visual.get("turn_full_offset_ratio") if isinstance(visual, dict) else None,
            0.35,
        ),
        forward_step_ms=as_int(visual.get("forward_step_ms") if isinstance(visual, dict) else None, 400),
        fine_forward_step_ms=as_int(visual.get("fine_forward_step_ms") if isinstance(visual, dict) else None, 180),
        search_step_ms=as_int(visual.get("search_step_ms") if isinstance(visual, dict) else None, 300),
        orbit_step_ms=as_int(visual.get("orbit_step_ms") if isinstance(visual, dict) else None, 300),
        orbit_speed=as_int(visual.get("orbit_speed") if isinstance(visual, dict) else None, 18),
        orbit_turn=as_int(visual.get("orbit_turn") if isinstance(visual, dict) else None, 70),
        orbit_forward_bias_deg=as_int(
            visual.get("orbit_forward_bias_deg") if isinstance(visual, dict) else None,
            15,
        ),
        orbit_left_angle_deg=optional_int(
            visual.get("orbit_left_angle_deg") if isinstance(visual, dict) else None
        ),
        orbit_right_angle_deg=optional_int(
            visual.get("orbit_right_angle_deg") if isinstance(visual, dict) else None
        ),
        orbit_radius_adjust_deg=as_int(
            visual.get("orbit_radius_adjust_deg") if isinstance(visual, dict) else None,
            20,
        ),
        orbit_recenter_deadband_ratio=as_float(
            visual.get("orbit_recenter_deadband_ratio") if isinstance(visual, dict) else None,
            0.07,
        ),
        orbit_recenter_deadband_min_px=as_float(
            visual.get("orbit_recenter_deadband_min_px") if isinstance(visual, dict) else None,
            0.0,
        ),
        label_orbit_coarse_after_steps=as_int(
            visual.get("label_orbit_coarse_after_steps") if isinstance(visual, dict) else None,
            24,
        ),
        label_orbit_coarse_step_ms=as_int(
            visual.get("label_orbit_coarse_step_ms") if isinstance(visual, dict) else None,
            280,
        ),
        label_orbit_coarse_speed=as_int(
            visual.get("label_orbit_coarse_speed") if isinstance(visual, dict) else None,
            18,
        ),
        label_refine_orbit_step_ms=as_int(
            visual.get("label_refine_orbit_step_ms") if isinstance(visual, dict) else None,
            0,
        ),
        label_refine_orbit_speed=as_int(
            visual.get("label_refine_orbit_speed") if isinstance(visual, dict) else None,
            0,
        ),
        label_refine_orbit_turn=as_int(
            visual.get("label_refine_orbit_turn") if isinstance(visual, dict) else None,
            0,
        ),
        orbit_full_step_deg=as_float(get_nested(thresholds, "visual_servo", "orbit_full_step_deg"), 45.0),
        blind_orbit_step_scale=as_float(get_nested(thresholds, "visual_servo", "blind_orbit_step_scale"), 0.5),
        blind_orbit_max_translation_steps=as_int(
            get_nested(thresholds, "visual_servo", "blind_orbit_max_translation_steps"), 0
        ),
        blind_orbit_half_step_limit=as_int(
            get_nested(thresholds, "visual_servo", "blind_orbit_half_step_limit"), 10
        ),
        label_refine_tilt_min_deg=as_float(
            get_nested(thresholds, "visual_servo", "label_refine_tilt_min_deg"), 3.0
        ),
        label_refine_min_step_ms=as_int(
            get_nested(thresholds, "visual_servo", "label_refine_min_step_ms"), 110
        ),
        label_refine_tilt_step_gain=as_float(
            get_nested(thresholds, "visual_servo", "label_refine_tilt_step_gain"), 0.55
        ),
        label_refine_flip_confirm_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_refine_flip_confirm_frames"), 2
        ),
        label_refine_tilt_clockwise_when_positive=(
            get_nested(thresholds, "visual_servo", "label_refine_tilt_clockwise_when_positive", default=True)
            is not False
        ),
        label_backstep_on_loss_enabled=(
            get_nested(thresholds, "visual_servo", "label_backstep_on_loss_enabled", default=True) is not False
        ),
        label_backstep_recent_steps=as_int(
            get_nested(thresholds, "visual_servo", "label_backstep_recent_steps"), 2
        ),
        label_backstep_min_seen_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_backstep_min_seen_frames"), 1
        ),
        label_backstep_cooldown_steps=as_int(
            get_nested(thresholds, "visual_servo", "label_backstep_cooldown_steps"), 8
        ),
        qr_too_close_backoff_ms=as_int(get_nested(thresholds, "visual_servo", "qr_too_close_backoff_ms"), 260),
        qr_too_close_max_backoffs=as_int(
            get_nested(thresholds, "visual_servo", "qr_too_close_max_backoffs"), 3
        ),
        qr_too_close_edge_margin_px=as_float(
            get_nested(thresholds, "visual_servo", "qr_too_close_edge_margin_px"), 3.0
        ),
        qr_too_close_height_ratio=as_float(
            get_nested(thresholds, "visual_servo", "qr_too_close_height_ratio"), 0.55
        ),
        qr_gong_too_close_area_ratio=as_float(
            get_nested(thresholds, "visual_servo", "qr_gong_too_close_area_ratio"), 0.55
        ),
        wall_escape_step_ms=as_int(visual.get("wall_escape_step_ms") if isinstance(visual, dict) else None, 180),
        pillar_stop_area=as_float(approach.get("pillar") if isinstance(approach, dict) else None, 22000.0),
        label_fallback_stop_area=as_float(approach.get("label_fallback") if isinstance(approach, dict) else None, 4200.0),
        gong_stop_area=as_float(approach.get("gong") if isinstance(approach, dict) else None, 26000.0),
        thrust_gong_stop_area=as_float(approach.get("gong_thrust") if isinstance(approach, dict) else None, 500000.0),
        gong_stop_area_ratio=as_float(
            approach_ratio.get("gong") if isinstance(approach_ratio, dict) else None,
            0.0,
        ),
        thrust_gong_stop_area_ratio=as_float(
            approach_ratio.get("gong_thrust") if isinstance(approach_ratio, dict) else None,
            0.0,
        ),
        max_stop_area_ratio=as_float(visual.get("max_stop_area_ratio") if isinstance(visual, dict) else None, 0.88),
        min_conf=min(conf_values),
        label_min_conf=as_float(min_conf.get("label") if isinstance(min_conf, dict) else None, 0.30),
        pillar_stop_distance_cm=as_float(
            stop_distance.get("pillar") if isinstance(stop_distance, dict) else None,
            45.0,
        ),
        pillar_standoff_min_cm=as_float(
            stop_distance.get("pillar_standoff_min") if isinstance(stop_distance, dict) else None,
            35.0,
        ),
        pillar_standoff_max_cm=as_float(
            stop_distance.get("pillar_standoff_max") if isinstance(stop_distance, dict) else None,
            50.0,
        ),
        wall_safety_enabled=(visual.get("wall_safety_enabled") if isinstance(visual, dict) else True) is not False,
        wall_safety_distance_cm=as_float(
            stop_distance.get("wall_safety") if isinstance(stop_distance, dict) else None,
            28.0,
        ),
        wall_soft_limit_enabled=(visual.get("wall_soft_limit_enabled") if isinstance(visual, dict) else False) is True,
        wall_soft_slow_distance_cm=as_float(
            stop_distance.get("wall_soft_slow") if isinstance(stop_distance, dict) else None,
            40.0,
        ),
        wall_soft_escape_distance_cm=as_float(
            stop_distance.get("wall_soft_escape") if isinstance(stop_distance, dict) else None,
            25.0,
        ),
        wall_soft_forward_cap_ms=as_int(
            visual.get("wall_soft_forward_cap_ms") if isinstance(visual, dict) else None,
            180,
        ),
        wall_escape_turn_out_enabled=(
            visual.get("wall_escape_turn_out_enabled") if isinstance(visual, dict) else False
        )
        is True,
        wall_escape_blind_backward_budget_ms=as_int(
            visual.get("wall_escape_blind_backward_budget_ms") if isinstance(visual, dict) else None,
            600,
        ),
        wall_escape_turn_out_ms=as_int(
            visual.get("wall_escape_turn_out_ms") if isinstance(visual, dict) else None,
            700,
        ),
        wall_escape_turn_out_forward_ms=as_int(
            visual.get("wall_escape_turn_out_forward_ms") if isinstance(visual, dict) else None,
            400,
        ),
        wall_stale_max_turn_deg=as_float(
            visual.get("wall_stale_max_turn_deg") if isinstance(visual, dict) else None,
            0.0,
        ),
        ninety_turn_equivalent_ms=as_int(get_nested(thresholds, "motion", "ninety_turn_equivalent_ms"), 700),
        pose_guard_enabled=(visual.get("pose_guard_enabled") if isinstance(visual, dict) else False) is True,
        pose_guard_pillar_height_mm=as_float(visual.get("pose_guard_pillar_height_mm") if isinstance(visual, dict) else None, 370.0),
        pose_guard_field_half_cm=as_float(visual.get("pose_guard_field_half_cm") if isinstance(visual, dict) else None, 125.0),
        pose_guard_robot_radius_cm=as_float(visual.get("pose_guard_robot_radius_cm") if isinstance(visual, dict) else None, 16.0),
        pose_guard_range_offset_cm=as_float(visual.get("pose_guard_range_offset_cm") if isinstance(visual, dict) else None, 23.0),
        pose_guard_pixels_per_degree=as_float(visual.get("pose_guard_pixels_per_degree") if isinstance(visual, dict) else None, 19.7),
        pose_guard_max_uncertainty_cm=as_float(visual.get("pose_guard_max_uncertainty_cm") if isinstance(visual, dict) else None, 35.0),
        pose_guard_slow_margin_cm=as_float(visual.get("pose_guard_slow_margin_cm") if isinstance(visual, dict) else None, 12.0),
        pose_guard_stop_margin_cm=as_float(visual.get("pose_guard_stop_margin_cm") if isinstance(visual, dict) else None, 5.0),
        pose_guard_orbit_pivot_ahead_cm=as_float(visual.get("pose_guard_orbit_pivot_ahead_cm") if isinstance(visual, dict) else None, 44.0),
        pose_guard_anchor_min_conf=as_float(visual.get("pose_guard_anchor_min_conf") if isinstance(visual, dict) else None, 0.30),
        wall_stale_fallback_enabled=(
            visual.get("wall_stale_fallback_enabled") if isinstance(visual, dict) else True
        )
        is not False,
        wall_stale_max_age_frames=as_int(
            visual.get("wall_stale_max_age_frames") if isinstance(visual, dict) else None,
            30,
        ),
        wall_stale_forward_decay_cm_per_100ms=as_float(
            visual.get("wall_stale_forward_decay_cm_per_100ms") if isinstance(visual, dict) else None,
            6.0,
        ),
        wall_unknown_forward_cap_after_steps=as_int(
            visual.get("wall_unknown_forward_cap_after_steps") if isinstance(visual, dict) else None,
            3,
        ),
        max_forward_steps_without_area_growth=as_int(
            visual.get("max_forward_steps_without_area_growth") if isinstance(visual, dict) else None,
            5,
        ),
        min_area_growth_ratio=as_float(visual.get("min_area_growth_ratio") if isinstance(visual, dict) else None, 0.02),
        max_forward_step_ms=as_int(visual.get("max_forward_step_ms") if isinstance(visual, dict) else None, 400),
        forward_step_growth_ms=as_int(
            visual.get("forward_step_growth_ms") if isinstance(visual, dict) else None,
            80,
        ),
        forward_stable_growth_frames=as_int(
            visual.get("forward_stable_growth_frames") if isinstance(visual, dict) else None,
            2,
        ),
        close_height_ratio=as_float(close_target.get("height_ratio") if isinstance(close_target, dict) else None, 0.52),
        close_width_ratio=as_float(close_target.get("width_ratio") if isinstance(close_target, dict) else None, 0.20),
        close_area_ratio=as_float(close_target.get("area_ratio") if isinstance(close_target, dict) else None, 0.11),
        direction_flip_deadband_ratio=as_float(
            visual.get("direction_flip_deadband_ratio") if isinstance(visual, dict) else None, 2.0
        ),
        direction_flip_confirm_frames=as_int(
            visual.get("direction_flip_confirm_frames") if isinstance(visual, dict) else None,
            2,
        ),
        distance_trust_max_age_frames=as_int(
            visual.get("distance_trust_max_age_frames") if isinstance(visual, dict) else None, 2
        ),
        distance_stop_confirm_frames=as_int(
            visual.get("distance_stop_confirm_frames") if isinstance(visual, dict) else None, 2
        ),
        visual_close_min_cues=as_int(visual.get("visual_close_min_cues") if isinstance(visual, dict) else None, 2),
        visual_close_confirm_frames=as_int(
            visual.get("visual_close_confirm_frames") if isinstance(visual, dict) else None, 2
        ),
        fine_forward_stable_frames_required=as_int(
            visual.get("fine_forward_stable_frames_required") if isinstance(visual, dict) else None, 1
        ),
        fine_steer_speed=as_int(visual.get("fine_steer_speed") if isinstance(visual, dict) else None, 24),
        gong_steer_speed=as_int(visual.get("gong_steer_speed") if isinstance(visual, dict) else None, 0),
        fine_steer_turn_max=as_int(visual.get("fine_steer_turn_max") if isinstance(visual, dict) else None, 260),
        align_stale_hold_after=as_int(
            get_nested(thresholds, "visual_servo", "align_stale_hold_after"), 2
        ),
        label_refine_tilt_min_frontality=as_float(
            get_nested(thresholds, "visual_servo", "label_refine_tilt_min_frontality"), 0.75
        ),
        label_refine_far_frontality=as_float(
            get_nested(thresholds, "visual_servo", "label_refine_far_frontality"), 0.35
        ),
        fine_steer_max_offset_ratio=as_float(
            visual.get("fine_steer_max_offset_ratio") if isinstance(visual, dict) else None, 0.45
        ),
        calibrated_forward_enabled=(
            visual.get("calibrated_forward_enabled") if isinstance(visual, dict) else False
        )
        is True,
        calibrated_forward_angle=as_int(
            visual.get("calibrated_forward_angle") if isinstance(visual, dict) else None,
            0,
        ),
        calibrated_forward_speed=as_int(
            visual.get("calibrated_forward_speed") if isinstance(visual, dict) else None,
            50,
        ),
        calibrated_forward_turn=as_int(
            visual.get("calibrated_forward_turn") if isinstance(visual, dict) else None,
            0,
        ),
        calibrated_forward_reference_speed=as_int(
            visual.get("calibrated_forward_reference_speed") if isinstance(visual, dict) else None,
            50,
        ),
        strafe_left_angle=as_int(
            visual.get("strafe_left_angle") if isinstance(visual, dict) else None,
            90,
        ),
        strafe_right_angle=as_int(
            visual.get("strafe_right_angle") if isinstance(visual, dict) else None,
            270,
        ),
        sibling_strafe_step_ms=as_int(
            visual.get("sibling_strafe_step_ms") if isinstance(visual, dict) else None,
            320,
        ),
        sibling_strafe_speed=as_int(
            visual.get("sibling_strafe_speed") if isinstance(visual, dict) else None,
            16,
        ),
        fine_turn_control_enabled=(
            visual.get("fine_turn_control_enabled") if isinstance(visual, dict) else False
        )
        is True,
        fine_turn_speed=as_int(visual.get("fine_turn_speed") if isinstance(visual, dict) else None, 0),
        fine_turn_step_ms=as_int(visual.get("fine_turn_step_ms") if isinstance(visual, dict) else None, 120),
        fine_turn_min_turn=as_int(visual.get("fine_turn_min_turn") if isinstance(visual, dict) else None, 18),
        fine_turn_max_turn=as_int(visual.get("fine_turn_max_turn") if isinstance(visual, dict) else None, 120),
        gong_center_deadband_px=as_float(
            visual.get("gong_center_deadband_px") if isinstance(visual, dict) else None, 0.0
        ),
        gong_commit_enabled=(
            get_nested(thresholds, "visual_servo", "gong_commit_enabled", default=True) is not False
        ),
        gong_arc_steer_enabled=(
            visual.get("gong_arc_steer_enabled") if isinstance(visual, dict) else False
        )
        is True,
        gong_align_deadband_px=as_float(
            visual.get("gong_align_deadband_px") if isinstance(visual, dict) else None, 60.0
        ),
        gong_align_confirm_frames=as_int(
            visual.get("gong_align_confirm_frames") if isinstance(visual, dict) else None, 2
        ),
        gong_recommit_confirm_frames=as_int(
            visual.get("gong_recommit_confirm_frames") if isinstance(visual, dict) else None, 1
        ),
        gong_commit_far_ms=as_int(visual.get("gong_commit_far_ms") if isinstance(visual, dict) else None, 1000),
        gong_commit_mid_ms=as_int(visual.get("gong_commit_mid_ms") if isinstance(visual, dict) else None, 550),
        gong_commit_near_ms=as_int(visual.get("gong_commit_near_ms") if isinstance(visual, dict) else None, 220),
        gong_commit_far_area_ratio=as_float(
            visual.get("gong_commit_far_area_ratio") if isinstance(visual, dict) else None, 0.04
        ),
        gong_commit_near_area_ratio=as_float(
            visual.get("gong_commit_near_area_ratio") if isinstance(visual, dict) else None, 0.10
        ),
        gong_view_guard_enabled=as_bool(
            visual.get("gong_view_guard_enabled") if isinstance(visual, dict) else None, True
        ),
        gong_view_guard_min_area_ratio=as_float(
            visual.get("gong_view_guard_min_area_ratio") if isinstance(visual, dict) else None, 0.02
        ),
        gong_view_min_aspect_ratio=as_float(
            visual.get("gong_view_min_aspect_ratio") if isinstance(visual, dict) else None, 0.72
        ),
        gong_view_aspect_confirm_frames=as_int(
            visual.get("gong_view_aspect_confirm_frames") if isinstance(visual, dict) else None, 2
        ),
        gong_edge_hug_margin_ratio=as_float(
            visual.get("gong_edge_hug_margin_ratio") if isinstance(visual, dict) else None, 0.05
        ),
        gong_edge_hug_confirm_frames=as_int(
            visual.get("gong_edge_hug_confirm_frames") if isinstance(visual, dict) else None, 3
        ),
        gong_edge_hug_reset_gap_frames=as_int(
            visual.get("gong_edge_hug_reset_gap_frames") if isinstance(visual, dict) else None, 2
        ),
        gong_view_guard_strafe_ms=as_int(
            visual.get("gong_view_guard_strafe_ms") if isinstance(visual, dict) else None, 300
        ),
        gong_view_guard_strafe_speed=as_int(
            visual.get("gong_view_guard_strafe_speed") if isinstance(visual, dict) else None, 16
        ),
        gong_view_guard_backoff_ms=as_int(
            visual.get("gong_view_guard_backoff_ms") if isinstance(visual, dict) else None, 350
        ),
        gong_view_guard_max_actions=as_int(
            visual.get("gong_view_guard_max_actions") if isinstance(visual, dict) else None, 8
        ),
        qrcode_scan_stop_area=as_float(
            visual.get("qrcode_scan_stop_area") if isinstance(visual, dict) else None, 12000.0
        ),
        qrcode_scan_stop_area_ratio=as_float(
            visual.get("qrcode_scan_stop_area_ratio") if isinstance(visual, dict) else None, 0.008
        ),
        qrcode_approach_step_ms=as_int(
            visual.get("qrcode_approach_step_ms") if isinstance(visual, dict) else None, 550
        ),
        pillar_commit_enabled=(
            get_nested(thresholds, "visual_servo", "pillar_commit_enabled", default=False) is True
        ),
        pillar_align_deadband_px=as_float(
            visual.get("pillar_align_deadband_px") if isinstance(visual, dict) else None, 0.0
        ),
        pillar_align_confirm_frames=as_int(
            visual.get("pillar_align_confirm_frames") if isinstance(visual, dict) else None, 1
        ),
        pillar_commit_far_ms=as_int(visual.get("pillar_commit_far_ms") if isinstance(visual, dict) else None, 550),
        pillar_commit_mid_ms=as_int(visual.get("pillar_commit_mid_ms") if isinstance(visual, dict) else None, 420),
        pillar_commit_near_ms=as_int(visual.get("pillar_commit_near_ms") if isinstance(visual, dict) else None, 220),
        pillar_commit_far_distance_cm=as_float(
            visual.get("pillar_commit_far_distance_cm") if isinstance(visual, dict) else None, 65.0
        ),
        pillar_commit_near_distance_cm=as_float(
            visual.get("pillar_commit_near_distance_cm") if isinstance(visual, dict) else None, 48.0
        ),
        pillar_commit_distance_margin_cm=as_float(
            visual.get("pillar_commit_distance_margin_cm") if isinstance(visual, dict) else None, 5.0
        ),
        gong_blind_commit_enabled=(
            get_nested(thresholds, "visual_servo", "gong_blind_commit_enabled", default=True) is not False
        ),
        camera_focal_length_px=as_float(
            get_nested(thresholds, "visual_servo", "camera_focal_length_px"), 0.0
        ),
        qr_code_side_mm=as_float(get_nested(thresholds, "visual_servo", "qr_code_side_mm"), 0.0),
        gong_blind_commit_max_distance_mm=as_float(
            get_nested(thresholds, "visual_servo", "gong_blind_commit_max_distance_mm"), 600.0
        ),
        attack_standoff_chop_mm=as_float(
            get_nested(thresholds, "visual_servo", "attack_standoff_chop_mm"), 250.0
        ),
        attack_standoff_thrust_mm=as_float(
            get_nested(thresholds, "visual_servo", "attack_standoff_thrust_mm"), 120.0
        ),
        calibrated_forward_mm_per_s=as_float(
            get_nested(thresholds, "visual_servo", "calibrated_forward_mm_per_s"), 530.0
        ),
        blind_commit_min_ms=as_int(get_nested(thresholds, "visual_servo", "blind_commit_min_ms"), 150),
        blind_commit_max_ms=as_int(get_nested(thresholds, "visual_servo", "blind_commit_max_ms"), 1200),
        calibrated_forward_profiles=_forward_profiles_from_thresholds(thresholds),
        calibrated_forward_speed_tolerance=as_int(
            get_nested(thresholds, "visual_servo", "calibrated_forward_speed_tolerance"), 7
        ),
        qr_view_step_ms=as_int(visual.get("qr_view_step_ms") if isinstance(visual, dict) else None, 160),
        qr_view_speed=as_int(visual.get("qr_view_speed") if isinstance(visual, dict) else None, 14),
        qr_view_turn=as_int(visual.get("qr_view_turn") if isinstance(visual, dict) else None, 90),
        qr_view_center_deadband_ratio=as_float(
            visual.get("qr_view_center_deadband_ratio") if isinstance(visual, dict) else None,
            0.75,
        ),
        qr_view_tilt_threshold_deg=as_float(
            visual.get("qr_view_tilt_threshold_deg") if isinstance(visual, dict) else None,
            10.0,
        ),
        qr_view_wall_escape_distance_cm=as_float(
            visual.get("qr_view_wall_escape_distance_cm") if isinstance(visual, dict) else None,
            38.0,
        ),
        qr_mismatch_backoff_ms=as_int(
            visual.get("qr_mismatch_backoff_ms") if isinstance(visual, dict) else None,
            550,
        ),
        qr_mismatch_search_step_ms=as_int(
            visual.get("qr_mismatch_search_step_ms") if isinstance(visual, dict) else None,
            260,
        ),
        distance_feature_min_overlap=as_float(
            visual.get("distance_feature_min_overlap") if isinstance(visual, dict) else None, 0.30
        ),
        pillar_bbox_distance_enabled=(
            isinstance(bbox_distance, dict) and bbox_distance.get("enabled") is True
        ),
        pillar_bbox_distance_samples=parse_distance_samples(
            bbox_distance.get("samples_key_to_cm") if isinstance(bbox_distance, dict) else None
        ),
        allow_pillar_forward_steer_without_distance=(
            visual.get("allow_pillar_forward_steer_without_distance") if isinstance(visual, dict) else False
        )
        is True,
    )


def runtime_safety_monitor_enabled(thresholds: dict[str, Any]) -> bool:
    return get_nested(thresholds, "runtime_safety_monitor", "enabled", default=False) is not False


def parse_distance_samples(value: Any) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        text = ",".join(str(item) for item in value)
    else:
        text = str(value)
    samples: list[tuple[float, float]] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            continue
        key_text, distance_text = token.split(":", 1)
        try:
            key = float(key_text.strip())
            distance_cm = float(distance_text.strip())
        except ValueError:
            continue
        if distance_cm > 0:
            samples.append((key, distance_cm))
    return tuple(sorted(samples, key=lambda item: item[0]))


def build_detector_config(system_config: dict[str, Any], thresholds: dict[str, Any]) -> AtlasAclConfig:
    model_name = as_str(get_nested(system_config, "models", "default"), "yolov5n")
    return AtlasAclConfig(
        model=Path(as_str(get_nested(system_config, "models", model_name, "om"), "/root/yolo_board_work/om/yolov5n_best.om")),
        deploy_dir=Path(as_str(get_nested(system_config, "models", "acl_deploy_dir"), "/root/yolo_board_work")),
        imgsz=as_int(get_nested(thresholds, "yolo", "imgsz"), 640),
        conf=as_float(get_nested(thresholds, "yolo", "conf_default"), 0.25),
        conf_pillar=as_float(get_nested(thresholds, "yolo", "conf", "pillar"), 0.25),
        conf_gong=as_float(get_nested(thresholds, "yolo", "conf", "gong"), 0.25),
        conf_qrcode=as_float(get_nested(thresholds, "yolo", "conf", "qrcode"), 0.20),
        conf_label=as_float(get_nested(thresholds, "yolo", "conf", "label"), 0.25),
        iou=as_float(get_nested(thresholds, "yolo", "iou"), 0.45),
    )


def build_perception_bridge(
    system_config: dict[str, Any],
    thresholds: dict[str, Any],
    debug_dir: Path | None = None,
) -> RuntimePerceptionBridge:
    ocr_config = TesseractConfig(
        binary=as_str(get_nested(system_config, "ocr", "binary"), "tesseract"),
        language=as_str(get_nested(system_config, "ocr", "language"), "chi_sim"),
        crop_padding_ratio=as_float(get_nested(thresholds, "ocr", "label_crop_padding_ratio"), 0.12),
        debug_dir=debug_dir,
    )
    return RuntimePerceptionBridge(
        label_ocr=TesseractLabelOcr(ocr_config),
        qr_scanner=OpenCvQrScanner(
            crop_padding_ratio=as_float(get_nested(thresholds, "qr", "crop_padding_ratio"), 0.20),
            debug_dir=debug_dir,
        ),
        ocr_vote_frames=as_int(get_nested(thresholds, "ocr", "vote_frames"), 3),
        ocr_min_vote_ratio=as_float(get_nested(thresholds, "ocr", "min_vote_ratio"), 0.60),
        qr_retry_frames=as_int(get_nested(thresholds, "qr", "retry_frames"), 5),
        qr_settle_frames=as_int(get_nested(thresholds, "qr", "settle_frames"), 1),
    )


def build_task_context(thresholds: dict[str, Any]) -> TaskContext:
    search_step_ms = max(1, as_int(get_nested(thresholds, "visual_servo", "search_step_ms"), 300))
    ninety_turn_ms = max(1, as_int(get_nested(thresholds, "motion", "ninety_turn_equivalent_ms"), 700))
    full_turn_steps = max(1, (4 * ninety_turn_ms + search_step_ms - 1) // search_step_ms)
    return TaskContext(
        hit_judge_delay_frames=as_int(get_nested(thresholds, "hit_judge", "delay_frames"), 5),
        attack_complete_is_terminal=as_bool(get_nested(thresholds, "hit_judge", "attack_complete_is_terminal"), True),
        hit_judge_timeout_frames=as_int(get_nested(thresholds, "hit_judge", "timeout_frames"), 8),
        qr_mismatch_search_extra_settle_ms=as_int(
            get_nested(thresholds, "visual_servo", "qr_mismatch_search_extra_settle_ms"), 0
        ),
        max_pillar_search_steps=as_int(get_nested(thresholds, "visual_servo", "max_pillar_search_steps"), 12),
        max_gong_search_steps=as_int(get_nested(thresholds, "visual_servo", "max_gong_search_steps"), 20),
        max_label_orbit_steps=as_int(get_nested(thresholds, "visual_servo", "max_label_orbit_steps"), 36),
        max_label_orbit_total_steps=as_int(
            get_nested(thresholds, "visual_servo", "max_label_orbit_total_steps"), 120
        ),
        label_gate_force_ocr_steps=as_int(
            get_nested(thresholds, "visual_servo", "label_gate_force_ocr_steps"), 12
        ),
        max_label_orbit_recoveries=as_int(get_nested(thresholds, "visual_servo", "max_label_orbit_recoveries"), 0),
        pillar_recovery_full_turn_steps=full_turn_steps,
        label_ocr_defer_frames=as_int(get_nested(thresholds, "visual_servo", "label_ocr_defer_frames"), 3),
        label_ocr_no_tilt_defer_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_ocr_no_tilt_defer_frames"),
            5,
        ),
        label_ocr_no_tilt_force_after_ready_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_ocr_no_tilt_force_after_ready_frames"),
            10,
        ),
        label_ocr_min_frontality_score=as_float(
            get_nested(thresholds, "visual_servo", "label_ocr_min_frontality_score"),
            0.45,
        ),
        label_ocr_frontality_force_after_ready_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_ocr_frontality_force_after_ready_frames"),
            10,
        ),
        label_ocr_force_after_ready_frames=as_int(
            get_nested(thresholds, "visual_servo", "label_ocr_force_after_ready_frames"),
            12,
        ),
        label_ocr_max_tilt_deg=as_float(get_nested(thresholds, "visual_servo", "label_ocr_max_tilt_deg"), 8.0),
        max_ocr_failures=as_int(get_nested(thresholds, "visual_servo", "max_ocr_failures"), 4),
        max_ocr_angle_recoveries=as_int(get_nested(thresholds, "visual_servo", "max_ocr_angle_recoveries"), 0),
        ocr_recovery_orbit_steps=as_int(get_nested(thresholds, "visual_servo", "ocr_recovery_orbit_steps"), 4),
        max_pillar_approach_steps=as_int(get_nested(thresholds, "visual_servo", "max_pillar_approach_steps"), 36),
        max_gong_approach_steps=as_int(get_nested(thresholds, "visual_servo", "max_gong_approach_steps"), 40),
        max_target_lost_frames=as_int(get_nested(thresholds, "visual_servo", "max_target_lost_frames"), 6),
        fine_align_lost_hold_frames=as_int(
            get_nested(thresholds, "visual_servo", "fine_align_lost_hold_frames"), 3
        ),
        fine_align_lost_probe_enabled=as_bool(
            get_nested(thresholds, "visual_servo", "fine_align_lost_probe_enabled"), True
        ),
        min_target_confirm_frames=as_int(get_nested(thresholds, "visual_servo", "min_target_confirm_frames"), 2),
        gong_confirm_frames_required=as_int(
            get_nested(thresholds, "visual_servo", "gong_confirm_frames_required"),
            as_int(get_nested(thresholds, "visual_servo", "min_target_confirm_frames"), 2),
        ),
        attack_stable_frames_required=as_int(get_nested(thresholds, "visual_servo", "attack_stable_frames_required"), 2),
        qr_mismatch_search_steps=as_int(get_nested(thresholds, "visual_servo", "qr_mismatch_search_steps"), 3),
        qr_mismatch_anchor_release_steps=as_int(
            get_nested(thresholds, "visual_servo", "qr_mismatch_anchor_release_steps"),
            12,
        ),
        qr_reject_reposition_after_rejects=as_int(
            get_nested(thresholds, "visual_servo", "qr_reject_reposition_after_rejects"), 2
        ),
        qr_reject_reposition_forward_ms=as_int(
            get_nested(thresholds, "visual_servo", "qr_reject_reposition_forward_ms"), 0
        ),
        sibling_switch_backoff_ms=as_int(
            get_nested(thresholds, "visual_servo", "sibling_switch_backoff_ms"), 700
        ),
        sibling_switch_min_standoff_cm=as_float(
            get_nested(thresholds, "visual_servo", "sibling_switch_min_standoff_cm"), 60.0
        ),
        sibling_switch_strafe_max_steps=as_int(
            get_nested(thresholds, "visual_servo", "sibling_switch_strafe_max_steps"), 8
        ),
        post_mismatch_standoff_min_gong_height_ratio=as_float(
            get_nested(thresholds, "visual_servo", "post_mismatch_standoff_min_gong_height_ratio"),
            0.20,
        ),
        post_mismatch_standoff_unknown_wall_gong_height_ratio=as_float(
            get_nested(
                thresholds, "visual_servo", "post_mismatch_standoff_unknown_wall_gong_height_ratio"
            ),
            0.45,
        ),
        max_mission_retries=as_int(get_nested(thresholds, "visual_servo", "max_mission_retries"), 0),
        mission_retry_reposition_forward_ms=as_int(
            get_nested(thresholds, "visual_servo", "mission_retry_reposition_forward_ms"), 400
        ),
        max_qr_view_recovery_steps=as_int(
            get_nested(thresholds, "visual_servo", "max_qr_view_recovery_steps"), 0
        ),
        qr_view_recovery_translate_every=as_int(
            get_nested(thresholds, "visual_servo", "qr_view_recovery_translate_every"), 0
        ),
        qr_view_recovery_backward_ms=as_int(
            get_nested(thresholds, "visual_servo", "qr_view_recovery_backward_ms"), 300
        ),
        gong_exclusion_radius_px=as_float(get_nested(thresholds, "visual_servo", "gong_exclusion_radius_px"), 260.0),
        gong_min_conf=as_float(get_nested(thresholds, "visual_servo", "gong_min_conf"), 0.35),
        qrcode_min_conf=as_float(get_nested(thresholds, "visual_servo", "qrcode_min_conf"), 0.25),
        gong_reacquire_confirm_frames=as_int(
            get_nested(thresholds, "visual_servo", "gong_reacquire_confirm_frames"), 2
        ),
        gong_reacquire_after_lost_frames=as_int(
            get_nested(thresholds, "visual_servo", "gong_reacquire_after_lost_frames"), 2
        ),
        anchor_max_age_steps=as_int(get_nested(thresholds, "visual_servo", "anchor_max_age_steps"), 15),
        anchor_max_rotation_deg=as_float(
            get_nested(thresholds, "visual_servo", "anchor_max_rotation_deg"), 30.0
        ),
        wrong_gong_sector_deg=as_float(get_nested(thresholds, "visual_servo", "wrong_gong_sector_deg"), 30.0),
        wrong_gong_sector_bypass_after_steps=as_int(
            get_nested(thresholds, "visual_servo", "wrong_gong_sector_bypass_after_steps"), 5
        ),
        wrong_gong_heading_max_age_steps=as_int(
            get_nested(thresholds, "visual_servo", "wrong_gong_heading_max_age_steps"), 120
        ),
        pixels_per_degree=as_float(get_nested(thresholds, "visual_servo", "pixels_per_degree"), 19.7),
        turn_deg_per_ms=90.0 / float(ninety_turn_ms),
    )


def detection_to_dict(det: Detection, pillar_distance_config: PillarDistanceConfig | None = None) -> dict[str, Any]:
    cx, cy = det.center
    data = {
        "class": det.cls,
        "class_id": det.class_id,
        "confidence": round(det.conf, 4),
        "bbox": [round(v, 2) for v in det.bbox],
        "center": [round(cx, 2), round(cy, 2)],
        "area": round(det.area, 2),
        "frame_w": det.frame_w,
        "frame_h": det.frame_h,
    }
    if det.cls == "pillar" and pillar_distance_config is not None:
        data["distance_estimate"] = estimate_pillar_distance(det, pillar_distance_config).to_dict()
    return data


def distance_to_dict(distance: DistanceObservation | None) -> dict[str, Any] | None:
    return None if distance is None else distance.to_dict()


def motion_settle_settings(thresholds: dict[str, Any]) -> dict[str, object]:
    return {
        "settle_after_motion_s": as_float(get_nested(thresholds, "motion", "settle_after_motion_s"), 1.20),
        "settle_after_stop_s": as_float(get_nested(thresholds, "motion", "settle_after_stop_s"), 0.20),
        "settle_after_voice_s": as_float(get_nested(thresholds, "motion", "settle_after_voice_s"), 0.50),
        "settle_after_short_turn_s": as_float(get_nested(thresholds, "motion", "settle_after_short_turn_s"), 0.30),
        "settle_after_drive_s": as_float(get_nested(thresholds, "motion", "settle_after_drive_s"), 0.45),
        "settle_after_orbit_s": as_float(get_nested(thresholds, "motion", "settle_after_orbit_s"), 0.45),
        "settle_after_large_turn_s": as_float(get_nested(thresholds, "motion", "settle_after_large_turn_s"), 0.75),
        "settle_after_attack_s": as_float(get_nested(thresholds, "motion", "settle_after_attack_s"), 0.80),
        "short_turn_max_ms": as_int(get_nested(thresholds, "motion", "short_turn_max_ms"), 80),
        "ninety_turn_equivalent_ms": as_int(get_nested(thresholds, "motion", "ninety_turn_equivalent_ms"), 700),
        "flush_frames_after_motion": as_int(get_nested(thresholds, "motion", "flush_frames_after_motion"), 3),
    }


def command_settle_delay(command: str | None, thresholds: dict[str, Any]) -> float:
    """Total wait after issuing a command before grabbing the decision frame.

    IMPORTANT: for moving commands this must cover the WHOLE command duration
    plus a settle margin. The settle constants alone were tuned for the old
    <=320 ms steps, where the 3-frame flush incidentally outlasted the tail
    of the motion. With 900 ms orbit arcs that assumption silently broke:
    the next decision frame was captured about one third of the way through
    the arc - motion-blurred and ~0.6 s stale - which caused the orbit to
    skip past the label and made every recentering correction lag one big
    step behind (the "orbit drifts even after calibration" symptom).
    """
    if not command:
        return 0.0
    settings = motion_settle_settings(thresholds)
    kind, duration_ms = command_kind_and_duration_ms(command, thresholds)
    if kind == "stop":
        return float(settings["settle_after_stop_s"])
    if kind == "voice":
        return float(settings["settle_after_voice_s"])
    if kind == "attack":
        return float(settings["settle_after_attack_s"])
    if kind == "turn":
        if duration_ms <= int(settings["short_turn_max_ms"]):
            settle = float(settings["settle_after_short_turn_s"])
        else:
            settle = float(settings["settle_after_large_turn_s"])
    elif kind == "orbit":
        settle = float(settings["settle_after_orbit_s"])
    elif kind == "drive":
        settle = float(settings["settle_after_drive_s"])
    else:
        settle = float(settings["settle_after_drive_s"])
    # The 3-frame flush after the sleep takes roughly 0.10 s at 30 fps and
    # already guarantees the frame postdates the sleep, so credit it here to
    # avoid slowing short commands.
    flush_credit_s = 0.10
    duration_s = max(0.0, duration_ms / 1000.0 - flush_credit_s)
    return max(settle, duration_s + settle * 0.5, duration_s * 0.2 + settle)


def command_kind_and_duration_ms(command: str, thresholds: dict[str, Any]) -> tuple[str, int]:
    if command == "st":
        return "stop", 0
    if command.startswith("vc"):
        return "voice", 0
    if command in {"pk", "cj"}:
        return "attack", 0
    settings = motion_settle_settings(thresholds)
    if command in {"n90", "s90"}:
        return "turn", int(settings["ninety_turn_equivalent_ms"])
    match = re.fullmatch(r"(fw|bw|cw|cc)(\d+)", command)
    if match:
        prefix, ms_text = match.groups()
        kind = "turn" if prefix in {"cw", "cc"} else "drive"
        return kind, int(ms_text)
    match = re.fullmatch(r"mv(-?\d+),(-?\d+),(-?\d+),(\d+)", command)
    if match:
        angle, speed, turn, ms = (int(value) for value in match.groups())
        if speed == 0 and turn != 0:
            return "turn", ms
        normalized_angle = angle % 360
        if speed > 0 and (60 <= normalized_angle <= 150 or 210 <= normalized_angle <= 300):
            # Sideways-dominant translation = orbit/strafe family. This must
            # cover the calibrated pillar-orbit angles (260/100 and their
            # zone-adjusted variants 240/280/80/120), which the old fixed set
            # {45,90,...} missed, misclassifying 900 ms orbit arcs as "drive"
            # with a 0.16 s settle.
            return "orbit", ms
        return "drive", ms
    return "other", 0


def summarize_command_efficiency(commands: list[str], elapsed_s: float, thresholds: dict[str, Any]) -> dict[str, object]:
    totals = {
        "drive_ms": 0,
        "orbit_ms": 0,
        "turn_ms": 0,
        "attack_ms": 0,
        "stop_count": 0,
        "voice_count": 0,
        "other_count": 0,
    }
    counts: dict[str, int] = {}
    for command in commands:
        counts[command] = counts.get(command, 0) + 1
        kind, duration_ms = command_kind_and_duration_ms(command, thresholds)
        if kind == "drive":
            totals["drive_ms"] += duration_ms
        elif kind == "orbit":
            totals["orbit_ms"] += duration_ms
        elif kind == "turn":
            totals["turn_ms"] += duration_ms
        elif kind == "attack":
            totals["attack_ms"] += duration_ms
        elif kind == "stop":
            totals["stop_count"] += 1
        elif kind == "voice":
            totals["voice_count"] += 1
        else:
            totals["other_count"] += 1
    motion_ms = int(totals["drive_ms"] + totals["orbit_ms"] + totals["turn_ms"] + totals["attack_ms"])
    elapsed_ms = max(1.0, float(elapsed_s) * 1000.0)
    turn_ratio = float(totals["turn_ms"]) / max(1.0, float(motion_ms))
    duty_cycle = float(motion_ms) / elapsed_ms
    warnings: list[str] = []
    if duty_cycle < 0.15 and commands:
        warnings.append("low_motion_duty_cycle")
    if turn_ratio > 0.60 and commands:
        warnings.append("high_turn_time_ratio")
    return {
        "elapsed_s": round(float(elapsed_s), 3),
        "motion_ms": motion_ms,
        "drive_ms": int(totals["drive_ms"]),
        "orbit_ms": int(totals["orbit_ms"]),
        "turn_ms": int(totals["turn_ms"]),
        "attack_ms": int(totals["attack_ms"]),
        "motion_duty_cycle": round(duty_cycle, 4),
        "turn_time_ratio": round(turn_ratio, 4),
        "stop_count": int(totals["stop_count"]),
        "voice_count": int(totals["voice_count"]),
        "other_count": int(totals["other_count"]),
        "command_count": len(commands),
        "top_commands": sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:12],
        "warnings": warnings,
    }


def flush_camera_frames(cap: Any, frames: int) -> int:
    if hasattr(cap, "flush"):
        return int(cap.flush(frames))
    flushed = 0
    for _ in range(max(0, int(frames))):
        ok, _ = cap.read()
        if not ok:
            break
        flushed += 1
    return flushed


def configure_camera_capture(cap: Any, cv2: Any, args: argparse.Namespace, settings: dict[str, dict[str, Any]]) -> dict[str, object]:
    requested_fourcc = str(args.fourcc or "MJPG").upper()[:4]
    if len(requested_fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*requested_fourcc))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, as_int(get_nested(settings["system"], "camera", "buffer_size"), 1))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps:
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    return camera_capture_summary(cap, cv2, requested_fourcc)


def camera_capture_summary(cap: Any, cv2: Any, requested_fourcc: str) -> dict[str, object]:
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    return {
        "requested_fourcc": requested_fourcc,
        "actual_fourcc": decode_fourcc(actual_fourcc),
        "width": round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0), 1),
        "height": round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0), 1),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 2),
        "buffer_size": round(float(cap.get(cv2.CAP_PROP_BUFFERSIZE) or 0.0), 1),
    }


class LatestFrameCamera:
    """Continuously drains the camera and exposes only the newest frame."""

    def __init__(self, cap: Any):
        self.cap = cap
        self._condition = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self._frame: Any = None
        self._seq = 0
        self._last_returned_seq = 0
        self._captured_monotonic = 0.0
        self._captured_timestamp = 0.0
        self._last_read_ms = 0.0
        self._read_failures = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="latest-frame-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def read(self, timeout_s: float = 2.0) -> tuple[bool, Any, dict[str, object]]:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while self._seq <= self._last_returned_seq and not self._stop:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            if self._frame is None or self._seq <= self._last_returned_seq:
                return False, None, self.stats()
            frame = self._frame
            seq = self._seq
            self._last_returned_seq = seq
            meta = self.stats()
            meta["capture_seq"] = seq
            meta["capture_age_ms"] = round((time.monotonic() - self._captured_monotonic) * 1000.0, 2)
            meta["capture_timestamp"] = round(self._captured_timestamp, 6)
            return True, frame, meta

    def flush(self, frames: int, timeout_s: float = 0.35) -> int:
        count = max(0, int(frames))
        if count <= 0:
            return 0
        with self._condition:
            start_seq = self._seq
            target_seq = start_seq + count
            deadline = time.monotonic() + max(0.0, float(timeout_s))
            while self._seq < target_seq and not self._stop:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            return max(0, self._seq - start_seq)

    def stats(self) -> dict[str, object]:
        return {
            "capture_mode": "latest_thread",
            "capture_seq_latest": self._seq,
            "capture_read_failures": self._read_failures,
            "capture_last_read_ms": round(self._last_read_ms, 2),
        }

    def _run(self) -> None:
        while True:
            with self._condition:
                if self._stop:
                    return
            start = time.perf_counter()
            ok, frame = self.cap.read()
            read_ms = (time.perf_counter() - start) * 1000.0
            now_mono = time.monotonic()
            now_wall = time.time()
            with self._condition:
                if ok:
                    self._frame = frame
                    self._seq += 1
                    self._captured_monotonic = now_mono
                    self._captured_timestamp = now_wall
                    self._last_read_ms = read_ms
                    self._condition.notify_all()
                else:
                    self._read_failures += 1
                    self._last_read_ms = read_ms
                    self._condition.notify_all()


def decode_fourcc(value: int) -> str:
    chars = [chr((int(value) >> 8 * idx) & 0xFF) for idx in range(4)]
    text = "".join(ch for ch in chars if ch and ch.isprintable())
    return text or str(value)


def write_jsonl(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


def read_boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return None


def run_identity(serial_port: str | None = None) -> dict[str, object]:
    """Identity fields that make overlap analysis unambiguous across boots.

    Board wall clock resets to a stale time on every boot, so wall timestamps
    alone cannot prove or disprove concurrent missions. boot_id + monotonic
    time can: same boot_id with overlapping monotonic intervals is a real
    overlap; different boot_id values are different boots.
    """
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "boot_id": read_boot_id(),
        "monotonic_s": round(time.monotonic(), 3),
        "wall_time": time.time(),
        "serial_port": serial_port,
    }


def acquire_mission_lock(lock_path: Path) -> tuple[bool, object | None, str]:
    """Acquire the global mission lock unless the launcher already holds it.

    run_live_mission.sh takes the same flock and exports
    COMBAT_ROBOT_MISSION_LOCK_HELD=1; the inherited fd keeps the lock for this
    process's lifetime. When launched directly, acquire it here so no start
    path can bypass single-instance UART control.
    """
    if os.environ.get("COMBAT_ROBOT_MISSION_LOCK_HELD") == "1":
        return True, None, "held_by_launcher"
    try:
        import fcntl
    except ImportError:
        return True, None, "flock_unavailable"
    handle = lock_path.open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return False, None, "lock_busy"
    return True, handle, "acquired"


def safe_stop(robot: SerialComm) -> tuple[str | None, str | None]:
    try:
        record = robot.stop()
    except Exception as exc:
        return None, repr(exc)
    return record.command, None


def validate_live_request(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.live and not args.danger_confirmed:
        parser.error(f"{LIVE_CONFIRM_FLAG} is required with --live")
    if args.live and not args.operator_safe_confirmed:
        parser.error(f"{OPERATOR_SAFE_FLAG} is required with --live")
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    if args.save_every <= 0:
        parser.error("--save-every must be positive")


def apply_config_defaults(args: argparse.Namespace, settings: dict[str, dict[str, Any]]) -> None:
    system_config = settings["system"]
    if args.source is None:
        args.source = as_str(get_nested(system_config, "camera", "source"), "/dev/video0")
    if args.width is None:
        args.width = as_int(get_nested(system_config, "camera", "width"), 1920)
    if args.height is None:
        args.height = as_int(get_nested(system_config, "camera", "height"), 1080)
    if args.fps is None:
        args.fps = as_int(get_nested(system_config, "camera", "fps"), 30)
    if args.fourcc is None:
        args.fourcc = as_str(get_nested(system_config, "camera", "fourcc"), "MJPG")


def config_summary(args: argparse.Namespace, settings: dict[str, dict[str, Any]] | None = None) -> dict[str, object]:
    settings = settings or load_runtime_settings(ROOT)
    system_config = settings["system"]
    thresholds = settings["thresholds"]
    detector_config = build_detector_config(system_config, thresholds)
    motion_config = build_motion_config(thresholds)
    task_context = build_task_context(thresholds)
    return {
        "live": args.live,
        "dry_run": not args.live,
        "serial_port": args.serial_port,
        "baud": args.baud,
        "source": args.source,
        "camera": {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "fourcc": args.fourcc,
            "buffer_size": as_int(get_nested(system_config, "camera", "buffer_size"), 1),
        },
        "frames": args.frames,
        "max_seconds": args.max_seconds,
        "out_dir": str(args.out_dir),
        "field": field_summary(system_config),
        "objects": {
            "pillar": pillar_summary(system_config),
        },
        "distance_estimation": distance_summary(system_config),
        "hit_judge": {
            "delay_frames": as_int(get_nested(thresholds, "hit_judge", "delay_frames"), 5),
            "attack_complete_is_terminal": as_bool(get_nested(thresholds, "hit_judge", "attack_complete_is_terminal"), True),
            "timeout_frames": as_int(get_nested(thresholds, "hit_judge", "timeout_frames"), 8),
        },
        "runtime_safety_monitor": {
            "enabled": runtime_safety_monitor_enabled(thresholds),
        },
        "model": str(detector_config.model),
        "class_names": list(detector_config.class_names),
        "imgsz": detector_config.imgsz,
        "motion_settle": motion_settle_settings(thresholds),
        "visual_servo": {
            "center_deadband_px": motion_config.center_deadband_px,
            "turn_step_ms": motion_config.turn_step_ms,
            "min_turn_step_ms": motion_config.min_turn_step_ms,
            "turn_full_offset_ratio": motion_config.turn_full_offset_ratio,
            "forward_step_ms": motion_config.forward_step_ms,
            "fine_forward_step_ms": motion_config.fine_forward_step_ms,
            "search_step_ms": motion_config.search_step_ms,
            "orbit_step_ms": motion_config.orbit_step_ms,
            "orbit_speed": motion_config.orbit_speed,
            "orbit_turn": motion_config.orbit_turn,
            "orbit_forward_bias_deg": motion_config.orbit_forward_bias_deg,
            "orbit_left_angle_deg": motion_config.orbit_left_angle_deg,
            "orbit_right_angle_deg": motion_config.orbit_right_angle_deg,
            "orbit_radius_adjust_deg": motion_config.orbit_radius_adjust_deg,
            "orbit_recenter_deadband_ratio": motion_config.orbit_recenter_deadband_ratio,
            "orbit_recenter_deadband_min_px": motion_config.orbit_recenter_deadband_min_px,
            "orbit_full_step_deg": motion_config.orbit_full_step_deg,
            "blind_orbit_step_scale": motion_config.blind_orbit_step_scale,
            "blind_orbit_half_step_limit": motion_config.blind_orbit_half_step_limit,
            "label_orbit_coarse_after_steps": motion_config.label_orbit_coarse_after_steps,
            "label_orbit_coarse_step_ms": motion_config.label_orbit_coarse_step_ms,
            "label_orbit_coarse_speed": motion_config.label_orbit_coarse_speed,
            "label_refine_orbit_step_ms": motion_config.label_refine_orbit_step_ms,
            "label_refine_orbit_speed": motion_config.label_refine_orbit_speed,
            "label_refine_orbit_turn": motion_config.label_refine_orbit_turn,
            "label_refine_tilt_min_deg": motion_config.label_refine_tilt_min_deg,
            "label_refine_min_step_ms": motion_config.label_refine_min_step_ms,
            "label_refine_tilt_step_gain": motion_config.label_refine_tilt_step_gain,
            "label_refine_flip_confirm_frames": motion_config.label_refine_flip_confirm_frames,
            "label_refine_tilt_clockwise_when_positive": motion_config.label_refine_tilt_clockwise_when_positive,
            "label_backstep_on_loss_enabled": motion_config.label_backstep_on_loss_enabled,
            "label_backstep_recent_steps": motion_config.label_backstep_recent_steps,
            "label_backstep_min_seen_frames": motion_config.label_backstep_min_seen_frames,
            "label_backstep_cooldown_steps": motion_config.label_backstep_cooldown_steps,
            "wall_escape_step_ms": motion_config.wall_escape_step_ms,
            "pillar_stop_area": motion_config.pillar_stop_area,
            "label_fallback_stop_area": motion_config.label_fallback_stop_area,
            "gong_stop_area": motion_config.gong_stop_area,
            "thrust_gong_stop_area": motion_config.thrust_gong_stop_area,
            "gong_stop_area_ratio": motion_config.gong_stop_area_ratio,
            "thrust_gong_stop_area_ratio": motion_config.thrust_gong_stop_area_ratio,
            "max_stop_area_ratio": motion_config.max_stop_area_ratio,
            "label_min_conf": motion_config.label_min_conf,
            "pillar_stop_distance_cm": motion_config.pillar_stop_distance_cm,
            "pillar_standoff_min_cm": motion_config.pillar_standoff_min_cm,
            "pillar_standoff_max_cm": motion_config.pillar_standoff_max_cm,
            "wall_safety_enabled": motion_config.wall_safety_enabled,
            "wall_safety_distance_cm": motion_config.wall_safety_distance_cm,
            "wall_soft_limit_enabled": motion_config.wall_soft_limit_enabled,
            "wall_soft_slow_distance_cm": motion_config.wall_soft_slow_distance_cm,
            "wall_soft_escape_distance_cm": motion_config.wall_soft_escape_distance_cm,
            "wall_soft_forward_cap_ms": motion_config.wall_soft_forward_cap_ms,
            "wall_stale_fallback_enabled": motion_config.wall_stale_fallback_enabled,
            "wall_stale_max_age_frames": motion_config.wall_stale_max_age_frames,
            "wall_stale_forward_decay_cm_per_100ms": motion_config.wall_stale_forward_decay_cm_per_100ms,
            "wall_unknown_forward_cap_after_steps": motion_config.wall_unknown_forward_cap_after_steps,
            "wall_escape_turn_out_enabled": motion_config.wall_escape_turn_out_enabled,
            "wall_escape_blind_backward_budget_ms": motion_config.wall_escape_blind_backward_budget_ms,
            "wall_escape_turn_out_ms": motion_config.wall_escape_turn_out_ms,
            "wall_escape_turn_out_forward_ms": motion_config.wall_escape_turn_out_forward_ms,
            "wall_stale_max_turn_deg": motion_config.wall_stale_max_turn_deg,
            "qr_reject_reposition_after_rejects": task_context.qr_reject_reposition_after_rejects,
            "qr_reject_reposition_forward_ms": task_context.qr_reject_reposition_forward_ms,
            "sibling_switch_backoff_ms": task_context.sibling_switch_backoff_ms,
            "sibling_switch_min_standoff_cm": task_context.sibling_switch_min_standoff_cm,
            "sibling_switch_strafe_max_steps": task_context.sibling_switch_strafe_max_steps,
            "post_mismatch_standoff_min_gong_height_ratio": task_context.post_mismatch_standoff_min_gong_height_ratio,
            "max_mission_retries": task_context.max_mission_retries,
            "mission_retry_reposition_forward_ms": task_context.mission_retry_reposition_forward_ms,
            "max_qr_view_recovery_steps": task_context.max_qr_view_recovery_steps,
            "qr_view_recovery_translate_every": task_context.qr_view_recovery_translate_every,
            "qr_view_recovery_backward_ms": task_context.qr_view_recovery_backward_ms,
            "pose_guard_enabled": motion_config.pose_guard_enabled,
            "pose_guard_slow_margin_cm": motion_config.pose_guard_slow_margin_cm,
            "pose_guard_stop_margin_cm": motion_config.pose_guard_stop_margin_cm,
            "pose_guard_robot_radius_cm": motion_config.pose_guard_robot_radius_cm,
            "close_height_ratio": motion_config.close_height_ratio,
            "close_width_ratio": motion_config.close_width_ratio,
            "close_area_ratio": motion_config.close_area_ratio,
            "direction_flip_deadband_ratio": motion_config.direction_flip_deadband_ratio,
            "direction_flip_confirm_frames": motion_config.direction_flip_confirm_frames,
            "distance_trust_max_age_frames": motion_config.distance_trust_max_age_frames,
            "distance_stop_confirm_frames": motion_config.distance_stop_confirm_frames,
            "visual_close_min_cues": motion_config.visual_close_min_cues,
            "visual_close_confirm_frames": motion_config.visual_close_confirm_frames,
            "fine_forward_stable_frames_required": motion_config.fine_forward_stable_frames_required,
            "fine_steer_speed": motion_config.fine_steer_speed,
            "gong_steer_speed": motion_config.gong_steer_speed,
            "fine_steer_turn_max": motion_config.fine_steer_turn_max,
            "align_stale_hold_after": motion_config.align_stale_hold_after,
            "label_refine_tilt_min_frontality": motion_config.label_refine_tilt_min_frontality,
            "label_refine_far_frontality": motion_config.label_refine_far_frontality,
            "fine_steer_max_offset_ratio": motion_config.fine_steer_max_offset_ratio,
            "calibrated_forward_enabled": motion_config.calibrated_forward_enabled,
            "calibrated_forward_angle": motion_config.calibrated_forward_angle,
            "calibrated_forward_speed": motion_config.calibrated_forward_speed,
            "calibrated_forward_turn": motion_config.calibrated_forward_turn,
            "calibrated_forward_reference_speed": motion_config.calibrated_forward_reference_speed,
            "strafe_left_angle": motion_config.strafe_left_angle,
            "strafe_right_angle": motion_config.strafe_right_angle,
            "sibling_strafe_step_ms": motion_config.sibling_strafe_step_ms,
            "sibling_strafe_speed": motion_config.sibling_strafe_speed,
            "fine_turn_control_enabled": motion_config.fine_turn_control_enabled,
            "fine_turn_speed": motion_config.fine_turn_speed,
            "fine_turn_step_ms": motion_config.fine_turn_step_ms,
            "fine_turn_min_turn": motion_config.fine_turn_min_turn,
            "fine_turn_max_turn": motion_config.fine_turn_max_turn,
            "gong_center_deadband_px": motion_config.gong_center_deadband_px,
            "gong_commit_enabled": motion_config.gong_commit_enabled,
            "gong_arc_steer_enabled": motion_config.gong_arc_steer_enabled,
            "gong_align_deadband_px": motion_config.gong_align_deadband_px,
            "gong_align_confirm_frames": motion_config.gong_align_confirm_frames,
            "gong_commit_far_ms": motion_config.gong_commit_far_ms,
            "gong_commit_mid_ms": motion_config.gong_commit_mid_ms,
            "gong_commit_near_ms": motion_config.gong_commit_near_ms,
            "qrcode_scan_stop_area": motion_config.qrcode_scan_stop_area,
            "qrcode_scan_stop_area_ratio": motion_config.qrcode_scan_stop_area_ratio,
            "qrcode_approach_step_ms": motion_config.qrcode_approach_step_ms,
            "pillar_commit_enabled": motion_config.pillar_commit_enabled,
            "pillar_align_deadband_px": motion_config.pillar_align_deadband_px,
            "pillar_align_confirm_frames": motion_config.pillar_align_confirm_frames,
            "pillar_commit_far_ms": motion_config.pillar_commit_far_ms,
            "pillar_commit_mid_ms": motion_config.pillar_commit_mid_ms,
            "pillar_commit_near_ms": motion_config.pillar_commit_near_ms,
            "pillar_commit_far_distance_cm": motion_config.pillar_commit_far_distance_cm,
            "pillar_commit_near_distance_cm": motion_config.pillar_commit_near_distance_cm,
            "pillar_commit_distance_margin_cm": motion_config.pillar_commit_distance_margin_cm,
            "gong_blind_commit_enabled": motion_config.gong_blind_commit_enabled,
            "camera_focal_length_px": motion_config.camera_focal_length_px,
            "qr_code_side_mm": motion_config.qr_code_side_mm,
            "calibrated_forward_profiles": list(motion_config.calibrated_forward_profiles),
            "qr_view_step_ms": motion_config.qr_view_step_ms,
            "qr_view_speed": motion_config.qr_view_speed,
            "qr_view_turn": motion_config.qr_view_turn,
            "qr_view_center_deadband_ratio": motion_config.qr_view_center_deadband_ratio,
            "qr_view_tilt_threshold_deg": motion_config.qr_view_tilt_threshold_deg,
            "qr_view_wall_escape_distance_cm": motion_config.qr_view_wall_escape_distance_cm,
            "qr_mismatch_backoff_ms": motion_config.qr_mismatch_backoff_ms,
            "qr_mismatch_search_step_ms": motion_config.qr_mismatch_search_step_ms,
            "qr_too_close_backoff_ms": motion_config.qr_too_close_backoff_ms,
            "qr_too_close_max_backoffs": motion_config.qr_too_close_max_backoffs,
            "qr_too_close_edge_margin_px": motion_config.qr_too_close_edge_margin_px,
            "qr_too_close_height_ratio": motion_config.qr_too_close_height_ratio,
            "qr_gong_too_close_area_ratio": motion_config.qr_gong_too_close_area_ratio,
            "distance_feature_min_overlap": motion_config.distance_feature_min_overlap,
            "pillar_bbox_distance_enabled": motion_config.pillar_bbox_distance_enabled,
            "pillar_bbox_distance_sample_count": len(motion_config.pillar_bbox_distance_samples),
            "max_forward_steps_without_area_growth": motion_config.max_forward_steps_without_area_growth,
            "min_area_growth_ratio": motion_config.min_area_growth_ratio,
            "max_forward_step_ms": motion_config.max_forward_step_ms,
            "forward_step_growth_ms": motion_config.forward_step_growth_ms,
            "forward_stable_growth_frames": motion_config.forward_stable_growth_frames,
            "allow_pillar_forward_steer_without_distance": motion_config.allow_pillar_forward_steer_without_distance,
            "max_pillar_search_steps": as_int(get_nested(thresholds, "visual_servo", "max_pillar_search_steps"), 12),
            "max_gong_search_steps": as_int(get_nested(thresholds, "visual_servo", "max_gong_search_steps"), 20),
            "max_label_orbit_steps": as_int(get_nested(thresholds, "visual_servo", "max_label_orbit_steps"), 36),
            "max_label_orbit_total_steps": as_int(
                get_nested(thresholds, "visual_servo", "max_label_orbit_total_steps"),
                120,
            ),
            "pillar_recovery_full_turn_steps": build_task_context(thresholds).pillar_recovery_full_turn_steps,
            "max_label_orbit_recoveries": as_int(
                get_nested(thresholds, "visual_servo", "max_label_orbit_recoveries"),
                0,
            ),
            "label_gate_force_ocr_steps": as_int(
                get_nested(thresholds, "visual_servo", "label_gate_force_ocr_steps"),
                12,
            ),
            "label_ocr_defer_frames": as_int(get_nested(thresholds, "visual_servo", "label_ocr_defer_frames"), 3),
            "label_ocr_no_tilt_defer_frames": as_int(
                get_nested(thresholds, "visual_servo", "label_ocr_no_tilt_defer_frames"),
                5,
            ),
            "label_ocr_no_tilt_force_after_ready_frames": as_int(
                get_nested(thresholds, "visual_servo", "label_ocr_no_tilt_force_after_ready_frames"),
                10,
            ),
            "label_ocr_min_frontality_score": as_float(
                get_nested(thresholds, "visual_servo", "label_ocr_min_frontality_score"),
                0.45,
            ),
            "label_ocr_frontality_force_after_ready_frames": as_int(
                get_nested(thresholds, "visual_servo", "label_ocr_frontality_force_after_ready_frames"),
                10,
            ),
            "label_ocr_force_after_ready_frames": as_int(
                get_nested(thresholds, "visual_servo", "label_ocr_force_after_ready_frames"),
                12,
            ),
            "label_ocr_max_tilt_deg": as_float(get_nested(thresholds, "visual_servo", "label_ocr_max_tilt_deg"), 8.0),
            "max_ocr_failures": as_int(get_nested(thresholds, "visual_servo", "max_ocr_failures"), 4),
            "ocr_recovery_orbit_steps": as_int(get_nested(thresholds, "visual_servo", "ocr_recovery_orbit_steps"), 4),
            "max_ocr_angle_recoveries": as_int(
                get_nested(thresholds, "visual_servo", "max_ocr_angle_recoveries"),
                0,
            ),
            "max_pillar_approach_steps": as_int(get_nested(thresholds, "visual_servo", "max_pillar_approach_steps"), 36),
            "max_gong_approach_steps": as_int(get_nested(thresholds, "visual_servo", "max_gong_approach_steps"), 40),
            "max_target_lost_frames": as_int(get_nested(thresholds, "visual_servo", "max_target_lost_frames"), 6),
            "fine_align_lost_hold_frames": as_int(get_nested(thresholds, "visual_servo", "fine_align_lost_hold_frames"), 3),
            "fine_align_lost_probe_enabled": as_bool(get_nested(thresholds, "visual_servo", "fine_align_lost_probe_enabled"), True),
            "min_target_confirm_frames": as_int(get_nested(thresholds, "visual_servo", "min_target_confirm_frames"), 2),
            "gong_confirm_frames_required": as_int(
                get_nested(thresholds, "visual_servo", "gong_confirm_frames_required"),
                as_int(get_nested(thresholds, "visual_servo", "min_target_confirm_frames"), 2),
            ),
            "attack_stable_frames_required": as_int(
                get_nested(thresholds, "visual_servo", "attack_stable_frames_required"),
                2,
            ),
            "qr_mismatch_search_steps": as_int(get_nested(thresholds, "visual_servo", "qr_mismatch_search_steps"), 3),
            "qr_mismatch_anchor_release_steps": as_int(
                get_nested(thresholds, "visual_servo", "qr_mismatch_anchor_release_steps"),
                12,
            ),
            "gong_exclusion_radius_px": as_float(get_nested(thresholds, "visual_servo", "gong_exclusion_radius_px"), 260.0),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--fourcc", default=None)
    parser.add_argument("--frames", type=int, default=3000)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--no-control-frame-view",
        action="store_true",
        help="Disable writing the annotated control-frame snapshot for the debug dashboard.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "phase15_live_mission")
    parser.add_argument("--serial-port", default=default_serial_port())
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--live", action="store_true", help="Open serial and send bounded movement commands")
    parser.add_argument(
        LIVE_CONFIRM_FLAG,
        dest="danger_confirmed",
        action="store_true",
        help="Required with --live because this can move the robot",
    )
    parser.add_argument(
        OPERATOR_SAFE_FLAG,
        dest="operator_safe_confirmed",
        action="store_true",
        help="Required with --live after onsite safety confirmation",
    )
    parser.add_argument("--skip-board-preflight", action="store_true")
    parser.add_argument("--check-config", action="store_true", help="Validate arguments and print configuration only")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    settings = load_runtime_settings(ROOT)
    apply_config_defaults(args, settings)
    validate_live_request(args, parser)

    if args.check_config:
        print(json.dumps(config_summary(args, settings), ensure_ascii=False, sort_keys=True))
        return 0

    if args.live and not args.skip_board_preflight:
        preflight = run_live_readiness_preflight(ROOT, board_checks=True)
        if not preflight.ready:
            print(render_preflight_report(preflight), file=sys.stderr)
            return 2

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for combat mission") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "runtime.jsonl"
    if log_path.exists():
        log_path.unlink()

    lock_path = Path(os.environ.get("COMBAT_ROBOT_MISSION_LOCK", "/tmp/combat_robot_mission.lock"))
    lock_acquired, lock_handle, lock_detail = acquire_mission_lock(lock_path)
    identity = run_identity(serial_port=str(args.serial_port))
    identity["mission_lock_acquired"] = lock_acquired
    identity["mission_lock_detail"] = lock_detail
    identity["mission_lock_path"] = str(lock_path)
    if not lock_acquired:
        write_jsonl(log_path, {"event": "mission_lock_rejected", "timestamp": time.time(), **identity})
        print("combat robot mission already running; refusing duplicate live mission", file=sys.stderr)
        return 7

    write_jsonl(
        log_path,
        {"event": "mission_config", "timestamp": time.time(), "run_identity": identity, **config_summary(args, settings)},
    )

    cap = cv2.VideoCapture(source_value(args.source), cv2.CAP_V4L2)
    camera: LatestFrameCamera | None = None
    camera_actual = configure_camera_capture(cap, cv2, args, settings)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {args.source}")
    camera = LatestFrameCamera(cap)
    camera.start()
    write_jsonl(
        log_path,
        {
            "event": "camera_capture_config",
            "timestamp": time.time(),
            **camera_actual,
        },
    )

    robot = SerialComm(SerialConfig(port=args.serial_port, baud=args.baud, dry_run=not args.live))
    motion = MotionPrimitives(robot, build_motion_config(settings["thresholds"]))
    machine = CombatStateMachine(robot, motion, context=build_task_context(settings["thresholds"]), allow_live=args.live)
    safety = SafetyMonitor(robot, SafetyMonitorConfig(camera_timeout_s=2.0, state_timeout_s=30.0), allow_live=args.live)
    safety_enabled = runtime_safety_monitor_enabled(settings["thresholds"])
    bridge = build_perception_bridge(settings["system"], settings["thresholds"], args.out_dir / "perception_debug")
    pillar_distance_config = build_pillar_distance_config(settings["system"])
    distance_estimator = RuntimeDistanceEstimator(build_runtime_distance_config(settings["system"]))
    infer_times: list[float] = []
    started = time.monotonic()
    exit_code = 0

    try:
        with robot:
            with AtlasAclYoloDetector(build_detector_config(settings["system"], settings["thresholds"])) as detector:
                initial_flushed = flush_camera_frames(camera, 2)
                write_jsonl(
                    log_path,
                    {
                        "event": "camera_initial_latest_flush",
                        "timestamp": time.time(),
                        "flushed_frames": initial_flushed,
                        "capture": camera.stats(),
                    },
                )
                for idx in range(args.frames):
                    now = time.monotonic()
                    if now - started > args.max_seconds:
                        stop_command, stop_error = safe_stop(robot)
                        write_jsonl(
                            log_path,
                            {
                                "event": "mission_timeout",
                                "timestamp": time.time(),
                                "frame": idx,
                                "command": stop_command,
                                "stop_error": stop_error,
                                "elapsed_s": round(now - started, 3),
                            },
                        )
                        exit_code = 3
                        break

                    ok, frame, capture_meta = camera.read()
                    now = time.monotonic()
                    if not ok:
                        stop_command, stop_error = safe_stop(robot)
                        try:
                            safety_event = safety.check(now)
                            safety_safe = safety_event.safe
                            safety_reason = safety_event.reason
                            safety_command = safety_event.command
                        except Exception as exc:
                            safety_safe = False
                            safety_reason = f"safety check failed: {exc!r}"
                            safety_command = None
                        write_jsonl(
                            log_path,
                            {
                                "event": "camera_read_failed",
                                "timestamp": time.time(),
                                "frame": idx,
                                "safe": safety_safe,
                                "reason": safety_reason,
                                "command": safety_command,
                                "stop_command": stop_command,
                                "stop_error": stop_error,
                                "capture": capture_meta,
                            },
                        )
                        exit_code = 4
                        break

                    start = time.perf_counter()
                    try:
                        detections = detector.detect(frame)
                        infer_ms = (time.perf_counter() - start) * 1000.0
                        infer_times.append(infer_ms)
                        distance = distance_estimator.estimate_if_due(frame, idx)
                        bridge_output = bridge.build_input(machine.state, frame, detections, distance=distance)
                        distance = bridge_output.step_input.distance
                    except Exception as exc:
                        stop_command, stop_error = safe_stop(robot)
                        write_jsonl(
                            log_path,
                            {
                                "event": "perception_exception",
                                "timestamp": time.time(),
                                "frame": idx,
                                "error": repr(exc),
                                "stop_command": stop_command,
                                "stop_error": stop_error,
                            },
                        )
                        exit_code = 7
                        break

                    try:
                        runtime = step_runtime(
                            machine,
                            safety,
                            detections=bridge_output.step_input.detections,
                            distance=bridge_output.step_input.distance,
                            ocr_task=bridge_output.step_input.ocr_task,
                            qr_result=bridge_output.step_input.qr_result,
                            hit=bridge_output.step_input.hit,
                            now=now,
                            safety_enabled=safety_enabled,
                        )
                    except Exception as exc:
                        write_jsonl(
                            log_path,
                            {
                                "event": "runtime_exception",
                                "timestamp": time.time(),
                                "frame": idx,
                                "error": repr(exc),
                            },
                        )
                        try:
                            stop_command, stop_error = safe_stop(robot)
                            write_jsonl(
                                log_path,
                                {
                                    "event": "exception_stop",
                                    "timestamp": time.time(),
                                    "command": stop_command,
                                    "stop_error": stop_error,
                                },
                            )
                        except Exception as stop_exc:
                            write_jsonl(log_path, {"event": "exception_stop_failed", "timestamp": time.time(), "error": repr(stop_exc)})
                        exit_code = 5
                        break

                    frame_path = None
                    if idx % args.save_every == 0 or idx == args.frames - 1:
                        frame_path = args.out_dir / f"frame_{idx:04d}.jpg"
                        cv2.imwrite(str(frame_path), frame)

                    state = runtime.state_result
                    if not args.no_control_frame_view:
                        write_control_frame_view(
                            cv2,
                            args.out_dir,
                            frame,
                            detections,
                            idx,
                            capture_meta,
                            state.state.value,
                            state.command,
                            state.reason,
                        )
                    record = {
                        "event": "runtime_step",
                        "frame": idx,
                        "timestamp": time.time(),
                        "source_image": None if frame_path is None else str(frame_path),
                        "capture": capture_meta,
                        "infer_ms": round(infer_ms, 2),
                        "detections": [detection_to_dict(det, pillar_distance_config) for det in detections],
                        "distance": distance_to_dict(distance),
                        "safety": {
                            "safe": runtime.safety.safe,
                            "reason": runtime.safety.reason,
                            "command": runtime.safety.command,
                        },
                        "bridge": {
                            "ocr_attempted": bridge_output.details.ocr_attempted,
                            "qr_attempted": bridge_output.details.qr_attempted,
                            "hit_attempted": bridge_output.details.hit_attempted,
                            "ocr_samples": bridge_output.details.ocr_samples,
                            "qr_attempts": bridge_output.details.qr_attempts,
                            "ocr_error": bridge_output.details.ocr_error,
                            "qr_error": bridge_output.details.qr_error,
                            "hit_error": bridge_output.details.hit_error,
                            "qr_target_class": bridge_output.details.qr_target_class,
                            "qr_target_bbox": bridge_output.details.qr_target_bbox,
                            "qr_raw_text": bridge_output.details.qr_raw_text,
                            "qr_gong_id": bridge_output.details.qr_gong_id,
                            "qr_matched": bridge_output.details.qr_matched,
                            "qr_points_count": bridge_output.details.qr_points_count,
                            "qr_scene_tilt_deg": bridge_output.details.qr_scene_tilt_deg,
                            "label_text_tilt_deg": bridge_output.details.label_text_tilt_deg,
                            "label_frontality_score": bridge_output.details.label_frontality_score,
                            "label_white_aspect_ratio": bridge_output.details.label_white_aspect_ratio,
                            "label_white_fill_ratio": bridge_output.details.label_white_fill_ratio,
                            "label_text_span_ratio": bridge_output.details.label_text_span_ratio,
                            "label_bbox_aspect_ratio": bridge_output.details.label_bbox_aspect_ratio,
                            "label_to_pillar_width_ratio": bridge_output.details.label_to_pillar_width_ratio,
                            "label_offset_in_pillar": bridge_output.details.label_offset_in_pillar,
                            "label_side_color_ratio": bridge_output.details.label_side_color_ratio,
                            "label_side_color_imbalance": bridge_output.details.label_side_color_imbalance,
                            "ocr_last_raw_text": bridge_output.details.ocr_last_raw_text,
                            "ocr_last_normalized_text": bridge_output.details.ocr_last_normalized_text,
                            "ocr_last_position_id": bridge_output.details.ocr_last_position_id,
                            "ocr_last_action_key": bridge_output.details.ocr_last_action_key,
                            "ocr_last_matched": bridge_output.details.ocr_last_matched,
                            "ocr_vote_position_id": bridge_output.details.ocr_vote_position_id,
                            "ocr_vote_action_key": bridge_output.details.ocr_vote_action_key,
                            "ocr_vote_matched": bridge_output.details.ocr_vote_matched,
                            "ocr_crop_path": bridge_output.details.ocr_crop_path,
                            "ocr_variant_paths": list(bridge_output.details.ocr_variant_paths),
                            "ocr_text_path": bridge_output.details.ocr_text_path,
                            "qr_roi_paths": list(bridge_output.details.qr_roi_paths),
                            "qr_variant_paths": list(bridge_output.details.qr_variant_paths),
                        },
                        "state": None
                        if state is None
                        else {
                            "previous": state.previous_state.value,
                            "current": state.state.value,
                            "reason": state.reason,
                            "command": state.command,
                            "context": state.context_snapshot,
                        },
                    }
                    write_jsonl(log_path, record)

                    det_text = ", ".join(f"{det.cls}:{det.conf:.2f}" for det in detections) or "none"
                    distance_text = "distance=none"
                    if distance is not None:
                        if distance.error:
                            distance_text = f"distance_error={distance.error}"
                        elif distance.primary_distance_cm is not None:
                            distance_text = f"distance={distance.primary_distance_type}:{distance.primary_distance_cm:.1f}cm"
                    state_text = "none" if state is None else f"{state.previous_state.value}->{state.state.value}"
                    command = runtime.safety.command if runtime.safety.command else None if state is None else state.command
                    print(
                        f"frame={idx}",
                        f"capture_age={capture_meta.get('capture_age_ms')}ms",
                        f"infer={infer_ms:.2f}ms",
                        f"detections={det_text}",
                        distance_text,
                        f"safety={runtime.safety.safe}:{runtime.safety.reason}",
                        f"state={state_text}",
                        f"command={command}",
                        flush=True,
                    )

                    if machine.state in TERMINAL_STATES:
                        stop_command, stop_error = safe_stop(robot)
                        write_jsonl(
                            log_path,
                            {
                                "event": "mission_terminal",
                                "timestamp": time.time(),
                                "state": machine.state.value,
                                "command": stop_command,
                                "stop_error": stop_error,
                            },
                        )
                        break

                    command_kind, command_duration_ms = command_kind_and_duration_ms(command, settings["thresholds"]) if command else ("none", 0)
                    delay_s = command_settle_delay(command, settings["thresholds"]) if args.live else 0.0
                    # Post-mismatch sibling search steps request extra settle so the
                    # ~4-5 frame camera pipeline lag drains before the next decision
                    # frame; consumed here exactly once per scheduling step.
                    extra_settle_ms = machine.context.consume_extra_settle_ms()
                    if args.live and extra_settle_ms > 0:
                        delay_s += extra_settle_ms / 1000.0
                    if delay_s > 0:
                        time.sleep(delay_s)
                        flushed = flush_camera_frames(
                            camera,
                            as_int(get_nested(settings["thresholds"], "motion", "flush_frames_after_motion"), 3),
                        )
                        distance_estimator.reset()
                        write_jsonl(
                            log_path,
                            {
                                "event": "motion_settle",
                                "timestamp": time.time(),
                                "frame": idx,
                                "command": command,
                                "command_kind": command_kind,
                                "command_duration_ms": command_duration_ms,
                                "delay_s": round(delay_s, 3),
                                "flushed_frames": flushed,
                            },
                        )
                else:
                    stop_command, stop_error = safe_stop(robot)
                    write_jsonl(
                        log_path,
                        {
                            "event": "mission_frame_limit",
                            "timestamp": time.time(),
                            "frames": args.frames,
                            "command": stop_command,
                            "stop_error": stop_error,
                        },
                    )
                    exit_code = 6
    finally:
        if camera is not None:
            camera.stop()
        cap.release()

    elapsed_s = time.monotonic() - started
    avg_ms = sum(infer_times) / len(infer_times) if infer_times else 0.0
    commands = [record.command for record in robot.history]
    command_efficiency = summarize_command_efficiency(commands, elapsed_s, settings["thresholds"])
    write_jsonl(
        log_path,
        {
            "event": "mission_exit_summary",
            "timestamp": time.time(),
            "exit_code": exit_code,
            "state": machine.state.value,
            "commands": commands,
            "avg_infer_ms": round(avg_ms, 2),
            "command_efficiency": command_efficiency,
            "camera": camera.stats() if camera is not None else None,
            "run_identity": run_identity(serial_port=str(args.serial_port)),
        },
    )
    if lock_handle is not None:
        try:
            lock_handle.close()
        except OSError:
            pass
    print("commands:", ", ".join(record.command for record in robot.history))
    print(f"avg_infer_ms={avg_ms:.2f}")
    print("log:", log_path)
    print("combat mission", "LIVE" if args.live else "DRY_RUN", "exit_code", exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
