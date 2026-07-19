#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.control.motion_primitives import MotionPrimitives
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.label_ocr import parse_label_text
from combat_robot.perception.qr_scanner import QR_RETRY_EXHAUSTED, QRResult
from combat_robot.perception.types import Detection
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


FRAME_W = 640
FRAME_H = 480
FOV_DEG = 70.0
FOCAL_PX = FRAME_W / (2.0 * math.tan(math.radians(FOV_DEG) / 2.0))
TERMINAL_STATES = {TaskState.SUCCESS, TaskState.ERROR, TaskState.SAFE_STOP}


@dataclass
class Pose:
    x: float
    y: float
    yaw_rad: float

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.yaw_rad)

    def to_dict(self) -> dict[str, float]:
        return {
            "x_m": round(self.x, 4),
            "y_m": round(self.y, 4),
            "yaw_deg": round(math.degrees(_norm_angle(self.yaw_rad)), 2),
        }


@dataclass(frozen=True)
class WorldObject:
    name: str
    cls: str
    x: float
    y: float
    width_m: float
    height_m: float
    depth_m: float = 0.05
    facing_deg: float = 0.0
    gong_id: int | None = None


@dataclass(frozen=True)
class SimKinematics:
    forward_speed_mps: float = 0.42
    mv_max_speed_mps: float = 0.70
    turn_speed_deg_s: float = 155.0
    mv_turn_max_deg_s: float = 210.0
    mv_lateral_drift_ratio: float = -0.225
    mv_turn_bias_at_reference_speed: float = 40.0
    mv_turn_reference_speed: float = 50.0
    # Board evidence (gong_twitch 2026-07-05): mixing forward speed with a
    # non-zero net turn makes the mecanum chassis slip laterally about half
    # of the forward travel (each mv0,30,~150,210 arc pushed the gong ~150px
    # further right while cw pulses clawed back ~120px). Model this as extra
    # leftward drift proportional to the net commanded turn so uncalibrated
    # steering arcs are punished in simulation the way they are on the floor.
    mv_turn_coupled_drift_ratio: float = -0.28
    mv_turn_coupled_drift_full_turn: float = 150.0
    # Board-measured calibrated pillar orbit (MOTION_CALIBRATION_SUMMARY):
    # mv260,24,125,900 sweeps ~45 deg around the pillar with a stable ~30 cm
    # front standoff (pivot ~0.44 m ahead of the robot center) while the
    # heading keeps tracking the pillar. The generic mv kinematics cannot
    # reproduce that coupled behavior (they make the robot self-circle), so
    # commands from this calibrated family are executed as an ideal rotation
    # about the ahead-pivot; radius-adjust angle offsets map to radial drift
    # and turn corrections map to a heading offset from ideal tracking.
    orbit_pivot_ahead_m: float = 0.44
    orbit_deg_per_900ms: float = 45.0
    orbit_radius_adjust_m_per_step: float = 0.08
    # User-measured chassis diameter is about 60 cm. Simulate the occupied
    # footprint instead of letting the center behave like a point robot.
    robot_radius_m: float = 0.30


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    description: str
    seed: int
    max_frames: int = 220
    field_m: float = 2.50
    start_x_m: float = 1.25
    start_y_m: float = 0.35
    start_yaw_deg: float = 90.0
    pillar_x_m: float = 1.25
    pillar_y_m: float = 1.25
    pillar_width_m: float = 0.18
    pillar_depth_m: float = 0.15
    pillar_height_m: float = 0.37
    label_facing_deg: float = 270.0
    target_gong_id: int = 1
    action_key: str = "pk"
    detection_latency_frames: int = 0
    detection_jitter_px: float = 3.0
    pillar_dropout: float = 0.0
    label_dropout: float = 0.0
    gong_dropout: float = 0.0
    qrcode_dropout: float = 0.0
    false_label_rate: float = 0.0
    false_gong_rate: float = 0.0
    distance_mode: str = "reliable"
    label_frontality_required: bool = True
    label_min_frontality_for_ocr: float = 0.45
    qr_requires_centered_view: bool = True
    qr_center_deadband_ratio: float = 0.62
    qr_max_scene_tilt_deg: float = 30.0
    ocr_none_frames: int = 2
    ocr_failures_before_success: int = 0
    qr_none_frames: int = 1
    qr_exhaustions_before_success: int = 0
    qr_mismatch_first: bool = False
    gong1_x_m: float = 0.72
    gong1_y_m: float = 2.08
    gong2_x_m: float = 1.78
    gong2_y_m: float = 2.08
    gong1_facing_deg: float | None = None
    gong2_facing_deg: float | None = None
    gong_facing_deg: float = 270.0
    hit_success_after_attempt: int = 1
    add_decoys: bool = False
    lower_confidence: bool = False
    camera_blur_bursts: tuple[tuple[int, int], ...] = ()
    focus_warmup_frames: int = 0
    focus_warmup_dropout: float = 0.0
    focus_warmup_extra_jitter_px: float = 0.0
    focus_warmup_confidence_penalty: float = 0.0
    distance_dropout_bursts: tuple[tuple[int, int], ...] = ()


@dataclass
class SimCounters:
    ocr_seen_frames: int = 0
    ocr_failures_sent: int = 0
    qr_seen_frames: int = 0
    qr_exhaustions_sent: int = 0
    qr_mismatch_sent: bool = False
    hit_checks: int = 0


@dataclass
class ScenarioRun:
    config: ScenarioConfig
    records: list[dict[str, Any]]
    final_state: str
    success: bool
    command_counts: dict[str, int]
    state_counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.config.name,
            "description": self.config.description,
            "success": self.success,
            "final_state": self.final_state,
            "frames": len(self.records),
            "command_counts": self.command_counts,
            "state_counts": self.state_counts,
            "warnings": self.warnings,
            "final_context": self.records[-1].get("context", {}) if self.records else {},
            "final_pose": self.records[-1].get("pose_after", {}) if self.records else {},
        }


def load_phase15_helpers():
    spec = importlib.util.spec_from_file_location("phase15_combat_live_mission", ROOT / "scripts" / "phase15_combat_live_mission.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load phase15_combat_live_mission.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_default_scenarios() -> list[ScenarioConfig]:
    return [
        ScenarioConfig(
            name="nominal_visible_label",
            description="Start south of the center pillar, label visible, reliable distance, target gong 1.",
            seed=1701,
        ),
        ScenarioConfig(
            name="label_behind_requires_orbit",
            description="The label faces north, so the robot must orbit the slim pillar before OCR can succeed.",
            seed=1702,
            label_facing_deg=90.0,
            max_frames=260,
        ),
        ScenarioConfig(
            name="far_start_camera_latency",
            description="Longer approach, 4-frame camera latency, moderate detection jitter.",
            seed=1703,
            start_y_m=0.12,
            detection_latency_frames=4,
            detection_jitter_px=8.0,
            max_frames=260,
        ),
        ScenarioConfig(
            name="untrusted_close_distance",
            description="Distance model falsely reports close pillar but red feature does not overlap YOLO target.",
            seed=1704,
            distance_mode="wrong_close_no_overlap",
            detection_jitter_px=5.0,
        ),
        ScenarioConfig(
            name="wall_safety_near_wall",
            description="Robot starts near the left wall and must avoid driving into a wall during search/approach.",
            seed=1705,
            start_x_m=0.28,
            start_y_m=0.34,
            start_yaw_deg=75.0,
            max_frames=240,
        ),
        ScenarioConfig(
            name="qr_mismatch_then_correct",
            description="First decoded QR belongs to the wrong gong; cooldown should force continued search.",
            seed=1706,
            qr_mismatch_first=True,
            max_frames=280,
        ),
        ScenarioConfig(
            name="gong_reflection_dropout",
            description="Gong and QR detections intermittently drop out like a reflective target under poor exposure.",
            seed=1707,
            gong_dropout=0.30,
            qrcode_dropout=0.22,
            detection_jitter_px=7.0,
            max_frames=280,
        ),
        ScenarioConfig(
            name="label_ocr_retry",
            description="OCR returns uncertain results twice, then succeeds after relocking the label.",
            seed=1708,
            ocr_failures_before_success=2,
            label_dropout=0.08,
            max_frames=280,
        ),
        ScenarioConfig(
            name="target_loss_hold",
            description="Short detector loss bursts verify hold behavior instead of immediate turn oscillation.",
            seed=1709,
            pillar_dropout=0.12,
            gong_dropout=0.12,
            camera_blur_bursts=((35, 39), (95, 101), (145, 151)),
            max_frames=280,
        ),
        ScenarioConfig(
            name="slow_focus_start_no_distance",
            description="Camera starts out of focus and the pillar distance estimate is unavailable; visual close cues must still finish the task.",
            seed=1713,
            start_y_m=0.18,
            focus_warmup_frames=24,
            focus_warmup_dropout=0.70,
            focus_warmup_extra_jitter_px=18.0,
            focus_warmup_confidence_penalty=0.22,
            distance_mode="none",
            max_frames=520,
        ),
        ScenarioConfig(
            name="focus_pulses_backside_label",
            description="Back-side label, camera latency, focus pulses, and distance dropouts during orbit and gong search.",
            seed=1714,
            start_x_m=0.42,
            start_y_m=0.22,
            start_yaw_deg=58.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            action_key="cj",
            detection_latency_frames=5,
            detection_jitter_px=9.0,
            pillar_dropout=0.10,
            label_dropout=0.16,
            gong_dropout=0.18,
            qrcode_dropout=0.18,
            focus_warmup_frames=18,
            focus_warmup_dropout=0.55,
            focus_warmup_extra_jitter_px=16.0,
            focus_warmup_confidence_penalty=0.18,
            camera_blur_bursts=((58, 66), (126, 134), (214, 222)),
            distance_dropout_bursts=((0, 80), (128, 160), (216, 250)),
            max_frames=1500,
        ),
        ScenarioConfig(
            name="distance_blind_reflective_gong",
            description="No pillar distance, reflective gong/QR dropout, lower confidence, and repeated short blur bursts.",
            seed=1715,
            target_gong_id=2,
            action_key="pk",
            detection_latency_frames=4,
            detection_jitter_px=10.0,
            gong_dropout=0.28,
            qrcode_dropout=0.26,
            distance_mode="none",
            lower_confidence=True,
            camera_blur_bursts=((44, 50), (104, 111), (176, 183)),
            max_frames=760,
        ),
        ScenarioConfig(
            name="decoy_false_positive_stress",
            description="Adds white paper and round decoys that may occasionally appear as false label/gong detections.",
            seed=1710,
            add_decoys=True,
            false_label_rate=0.10,
            false_gong_rate=0.08,
            lower_confidence=True,
            max_frames=280,
        ),
        ScenarioConfig(
            name="complex_board_rehearsal",
            description=(
                "Combined board rehearsal: corner start, wall proximity, back-side label orbit, OCR retry, "
                "first QR mismatch, decoys, camera latency, and reflective gong dropout."
            ),
            seed=1712,
            start_x_m=0.38,
            start_y_m=0.18,
            start_yaw_deg=62.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            action_key="cj",
            detection_latency_frames=4,
            detection_jitter_px=9.0,
            pillar_dropout=0.08,
            label_dropout=0.12,
            gong_dropout=0.20,
            qrcode_dropout=0.18,
            false_label_rate=0.06,
            false_gong_rate=0.06,
            ocr_failures_before_success=1,
            qr_mismatch_first=True,
            add_decoys=True,
            lower_confidence=True,
            camera_blur_bursts=((42, 46), (118, 122)),
            max_frames=900,
        ),
        ScenarioConfig(
            name="severe_noise_timeout",
            description="High latency, dropout, stale distance and low confidence. This is expected to expose failure modes.",
            seed=1711,
            detection_latency_frames=6,
            detection_jitter_px=14.0,
            pillar_dropout=0.22,
            label_dropout=0.35,
            gong_dropout=0.35,
            qrcode_dropout=0.30,
            distance_mode="stale",
            lower_confidence=True,
            max_frames=300,
        ),
        ScenarioConfig(
            name="same_side_gongs_small_angle",
            description=(
                "Both wall-mounted gongs on the north wall only 0.42 m apart; the first QR scanned is the wrong "
                "gong, so the machine must reject it and lock the angularly-close sibling instead "
                "of spinning inside its own wrong-bearing sector."
            ),
            seed=77,
            max_frames=420,
            target_gong_id=2,
            qr_mismatch_first=True,
            gong1_x_m=1.02,
            gong1_y_m=2.38,
            gong2_x_m=1.44,
            gong2_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_facing_deg=270.0,
            detection_latency_frames=1,
            gong_dropout=0.08,
        ),
        ScenarioConfig(
            name="adjacent_wall_gongs_corner_pressure",
            description=(
                "Gong 1 is mounted on the north wall and gong 2 on the east wall near the corner. "
                "The robot must search across wall faces and avoid driving straight into the boundary "
                "while centering the target QR."
            ),
            seed=82,
            max_frames=760,
            start_x_m=0.55,
            start_y_m=0.55,
            start_yaw_deg=58.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            action_key="cj",
            qr_mismatch_first=True,
            gong1_x_m=0.78,
            gong1_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_x_m=2.36,
            gong2_y_m=1.72,
            gong2_facing_deg=180.0,
            detection_latency_frames=4,
            detection_jitter_px=11.0,
            gong_dropout=0.18,
            qrcode_dropout=0.20,
            distance_dropout_bursts=((0, 70), (180, 220)),
        ),
        ScenarioConfig(
            name="opposite_wall_gongs_search_turnaround",
            description=(
                "The two wall-mounted gongs are on opposite north/south walls. The first visible QR "
                "can be the wrong wall, so search must turn away and continue without relocking the "
                "same boundary target."
            ),
            seed=83,
            max_frames=780,
            start_x_m=0.55,
            start_y_m=0.55,
            start_yaw_deg=70.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            qr_mismatch_first=True,
            gong1_x_m=0.82,
            gong1_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_x_m=1.86,
            gong2_y_m=0.14,
            gong2_facing_deg=90.0,
            detection_latency_frames=3,
            detection_jitter_px=9.0,
            gong_dropout=0.12,
            qrcode_dropout=0.16,
        ),
        ScenarioConfig(
            name="same_wall_corner_gong_no_rush",
            description=(
                "Both gongs are mounted on the north wall, with the target near a corner. This stresses "
                "near-wall QR alignment and should warn if a forward command rushes into the wall band."
            ),
            seed=84,
            max_frames=720,
            start_x_m=0.55,
            start_y_m=0.55,
            start_yaw_deg=64.0,
            target_gong_id=1,
            gong1_x_m=0.30,
            gong1_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_x_m=1.70,
            gong2_y_m=2.38,
            gong2_facing_deg=270.0,
            detection_latency_frames=4,
            detection_jitter_px=10.0,
            gong_dropout=0.14,
            qrcode_dropout=0.18,
        ),
        ScenarioConfig(
            name="flickering_label_yellow_pillar",
            description=(
                "Low-contrast label on a yellow pillar: label detections flicker heavily and OCR "
                "needs several attempts. The orbit/OCR loop must stay bounded instead of circling "
                "the pillar indefinitely."
            ),
            seed=78,
            max_frames=560,
            label_facing_deg=90.0,
            label_dropout=0.45,
            lower_confidence=True,
            ocr_failures_before_success=3,
            detection_latency_frames=1,
        ),
        ScenarioConfig(
            name="flat_label_oblique_frontality_gate",
            description=(
                "The label is flat on the south face of the pillar, but the robot first sees it from "
                "a steep oblique angle. OCR should wait for a frontal label view instead of accepting "
                "a merely centered YOLO label box."
            ),
            seed=79,
            max_frames=520,
            start_x_m=2.06,
            start_y_m=0.90,
            start_yaw_deg=158.0,
            label_facing_deg=270.0,
            detection_latency_frames=3,
            detection_jitter_px=10.0,
            label_dropout=0.10,
            focus_warmup_frames=12,
            focus_warmup_dropout=0.35,
            focus_warmup_extra_jitter_px=10.0,
            ocr_failures_before_success=1,
        ),
        ScenarioConfig(
            name="oblique_gong_qr_wall_alignment",
            description=(
                "The target gong is near the wall and initially oblique. The QR should only decode "
                "after the view is centered and approximately frontal, while pose guard prevents "
                "wall-hugging alignment."
            ),
            seed=80,
            max_frames=620,
            start_x_m=0.42,
            start_y_m=0.42,
            start_yaw_deg=48.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            gong1_x_m=1.05,
            gong1_y_m=2.12,
            gong2_x_m=2.02,
            gong2_y_m=2.03,
            detection_latency_frames=4,
            detection_jitter_px=11.0,
            gong_dropout=0.18,
            qrcode_dropout=0.20,
            qr_none_frames=2,
            qr_exhaustions_before_success=1,
            camera_blur_bursts=((70, 76), (150, 158), (230, 236)),
            distance_dropout_bursts=((0, 45), (170, 205)),
        ),
        ScenarioConfig(
            name="board_log_combo_label_qr_wall_regression",
            description=(
                "Regression rehearsal for the board logs: side/back label, camera delay and focus "
                "pulses, wrong first QR, close same-wall gongs, intermittent QR decode, distance "
                "dropouts, and decoys."
            ),
            seed=81,
            max_frames=760,
            start_x_m=0.32,
            start_y_m=0.54,
            start_yaw_deg=42.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            qr_mismatch_first=True,
            gong1_x_m=1.08,
            gong1_y_m=2.08,
            gong2_x_m=1.52,
            gong2_y_m=2.08,
            detection_latency_frames=5,
            detection_jitter_px=13.0,
            pillar_dropout=0.12,
            label_dropout=0.26,
            gong_dropout=0.24,
            qrcode_dropout=0.24,
            false_label_rate=0.08,
            false_gong_rate=0.08,
            add_decoys=True,
            lower_confidence=True,
            focus_warmup_frames=20,
            focus_warmup_dropout=0.55,
            focus_warmup_extra_jitter_px=16.0,
            focus_warmup_confidence_penalty=0.18,
            ocr_failures_before_success=2,
            qr_none_frames=2,
            qr_exhaustions_before_success=1,
            camera_blur_bursts=((54, 62), (128, 138), (250, 260), (390, 398)),
            distance_dropout_bursts=((0, 70), (135, 170), (240, 285)),
        ),
        ScenarioConfig(
            name="complex_mixed_wall_field_rehearsal",
            description=(
                "High-complexity field rehearsal: side/back label, two wall-mounted gongs on different "
                "walls near boundaries, wrong first QR, decoys, focus warmup, blur bursts, detector "
                "dropout, and distance dropouts in one run."
            ),
            seed=85,
            max_frames=980,
            start_x_m=1.95,
            start_y_m=0.52,
            start_yaw_deg=142.0,
            label_facing_deg=90.0,
            target_gong_id=2,
            action_key="cj",
            qr_mismatch_first=True,
            gong1_x_m=0.58,
            gong1_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_x_m=2.36,
            gong2_y_m=0.86,
            gong2_facing_deg=180.0,
            detection_latency_frames=5,
            detection_jitter_px=13.0,
            pillar_dropout=0.10,
            label_dropout=0.28,
            gong_dropout=0.24,
            qrcode_dropout=0.26,
            false_label_rate=0.09,
            false_gong_rate=0.09,
            add_decoys=True,
            lower_confidence=True,
            focus_warmup_frames=22,
            focus_warmup_dropout=0.55,
            focus_warmup_extra_jitter_px=17.0,
            focus_warmup_confidence_penalty=0.18,
            ocr_failures_before_success=2,
            qr_none_frames=2,
            qr_exhaustions_before_success=1,
            camera_blur_bursts=((38, 46), (118, 130), (244, 254), (390, 404), (560, 572)),
            distance_dropout_bursts=((0, 80), (150, 190), (280, 330), (470, 520)),
        ),
    ]


def run_scenarios(
    scenarios: Iterable[ScenarioConfig],
    *,
    max_frames_override: int | None = None,
    quiet: bool = False,
    blind_commit_calibrated: bool = False,
) -> list[ScenarioRun]:
    phase15 = load_phase15_helpers()
    settings = phase15.load_runtime_settings(ROOT)
    motion_config = phase15.build_motion_config(settings["thresholds"])
    # The pose-guard bbox-range anchor must use THIS simulator's synthetic
    # camera focal, not the board-calibrated one (689 px vs ~457 px would
    # overestimate every range by ~1.5x and trip the guard constantly).
    # The simulator synthesizes bbox heights from CENTER-to-center distance,
    # so the board-side camera-setback/pillar-half offset must be zeroed too.
    motion_config = replace(motion_config, pose_guard_focal_px=FOCAL_PX, pose_guard_range_offset_cm=0.0)
    if blind_commit_calibrated:
        motion_config = blind_commit_calibrated_config(motion_config)
    results: list[ScenarioRun] = []
    for scenario in scenarios:
        config = replace(scenario, max_frames=max_frames_override) if max_frames_override else scenario
        run = run_one_scenario(config, phase15, motion_config)
        results.append(run)
        if not quiet:
            status = "PASS" if run.success else "FAIL"
            print(f"{status} {run.config.name}: final={run.final_state}, frames={len(run.records)}")
    return results


def run_one_scenario(config: ScenarioConfig, phase15_module, motion_config) -> ScenarioRun:
    rng = random.Random(config.seed)
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, motion_config)
    context = phase15_module.build_task_context(phase15_module.load_runtime_settings(ROOT)["thresholds"])
    machine = CombatStateMachine(robot, motion, context=context)
    pose = Pose(config.start_x_m, config.start_y_m, math.radians(config.start_yaw_deg))
    pose_history: list[Pose] = [pose.copy()]
    objects = make_world_objects(config)
    counters = SimCounters()
    records: list[dict[str, Any]] = []
    kin = SimKinematics()

    for frame_index in range(config.max_frames):
        delayed_pose = pose_history[max(0, len(pose_history) - 1 - max(0, config.detection_latency_frames))]
        detections = project_detections(config, delayed_pose, objects, rng, frame_index)
        distance = make_distance_observation(config, pose, delayed_pose, detections, frame_index)
        ocr_task = make_ocr_task(config, counters, machine.state, distance)
        qr_result = attach_qr_points(make_qr_result(config, counters, machine.state, detections, distance), detections)
        hit = make_hit_result(config, counters, machine.state)

        step_input = StateStepInput(detections=detections, distance=distance, ocr_task=ocr_task, qr_result=qr_result, hit=hit)
        pose_before = pose.copy()
        result = machine.step(step_input)
        pose = apply_command(
            pose,
            result.command,
            config.field_m,
            kin,
            orbit_center=(config.pillar_x_m, config.pillar_y_m),
        )
        world_clamp = world_constraint_flags(pose, config, kin)
        pose = clamp_pose_to_world(pose, config, kin)
        pose_history.append(pose.copy())

        records.append(
            {
                "frame": frame_index,
                "previous_state": result.previous_state.value,
                "state": result.state.value,
                "reason": result.reason,
                "motion": motion_to_dict(result.motion),
                "command": result.command,
                "pose_before": pose_before.to_dict(),
                "pose_after": pose.to_dict(),
                "detections": [detection_to_dict(det) for det in detections],
                "distance": distance.to_dict() if distance else None,
                "ocr": task_to_dict(ocr_task),
                "qr": qr_to_dict(qr_result),
                "hit": hit,
                "context": result.context_snapshot,
                "nearest_wall_cm": round(nearest_wall_cm(pose, config.field_m), 1),
                "world_clamp": world_clamp,
            }
        )
        if result.state in TERMINAL_STATES:
            break

    warnings = analyze_run(config, records)
    command_counts = Counter(record["command"] or "(none)" for record in records)
    state_counts = Counter(record["state"] for record in records)
    final_state = records[-1]["state"] if records else machine.state.value
    return ScenarioRun(
        config=config,
        records=records,
        final_state=final_state,
        success=final_state == TaskState.SUCCESS.value,
        command_counts=dict(command_counts),
        state_counts=dict(state_counts),
        warnings=warnings,
    )


def make_world_objects(config: ScenarioConfig) -> list[WorldObject]:
    pillar = WorldObject(
        name="pillar",
        cls="pillar",
        x=config.pillar_x_m,
        y=config.pillar_y_m,
        width_m=config.pillar_width_m,
        depth_m=config.pillar_depth_m,
        height_m=config.pillar_height_m,
        facing_deg=0.0,
    )
    label = WorldObject(
        name="label",
        cls="label",
        x=config.pillar_x_m,
        y=config.pillar_y_m,
        width_m=0.13,
        depth_m=0.01,
        height_m=0.09,
        facing_deg=config.label_facing_deg,
    )
    gong1 = WorldObject(
        "gong1", "gong", config.gong1_x_m, config.gong1_y_m, 0.28, 0.28, 0.05,
        facing_deg=gong_facing_deg(config, 1), gong_id=1,
    )
    gong2 = WorldObject(
        "gong2", "gong", config.gong2_x_m, config.gong2_y_m, 0.28, 0.28, 0.05,
        facing_deg=gong_facing_deg(config, 2), gong_id=2,
    )
    objects = [pillar, label, gong1, gong2]
    if config.add_decoys:
        objects.extend(
            [
                WorldObject("white_paper_decoy", "paper", 2.16, 1.50, 0.18, 0.12, 0.01, facing_deg=210.0),
                WorldObject("round_decoy", "round", 0.38, 1.88, 0.22, 0.22, 0.05, facing_deg=250.0),
            ]
        )
    return objects


def gong_facing_deg(config: ScenarioConfig, gong_id: int) -> float:
    if gong_id == 1 and config.gong1_facing_deg is not None:
        return float(config.gong1_facing_deg)
    if gong_id == 2 and config.gong2_facing_deg is not None:
        return float(config.gong2_facing_deg)
    return float(config.gong_facing_deg)


def gong_specs(config: ScenarioConfig) -> tuple[tuple[float, float, float, int], tuple[float, float, float, int]]:
    return (
        (config.gong1_x_m, config.gong1_y_m, gong_facing_deg(config, 1), 1),
        (config.gong2_x_m, config.gong2_y_m, gong_facing_deg(config, 2), 2),
    )


def project_detections(
    config: ScenarioConfig,
    pose: Pose,
    objects: list[WorldObject],
    rng: random.Random,
    frame_index: int,
) -> list[Detection]:
    if any(start <= frame_index <= end for start, end in config.camera_blur_bursts):
        return []

    detections: list[Detection] = []
    for obj in objects:
        det = project_object(config, pose, obj, rng, frame_index)
        if det is not None:
            detections.append(det)
            if obj.cls == "gong":
                qr = project_qrcode(config, pose, obj, rng, frame_index)
                if qr is not None:
                    detections.append(qr)

    detections.extend(project_decoy_false_positives(config, pose, objects, rng, frame_index))
    return sorted(detections, key=lambda det: (det.cls, -det.area))


def project_object(config: ScenarioConfig, pose: Pose, obj: WorldObject, rng: random.Random, frame_index: int) -> Detection | None:
    if obj.cls == "label" and not surface_faces_robot(obj, pose, max_angle_deg=72.0):
        return None
    gong_incidence = 0.0
    if obj.cls == "gong":
        gong_incidence = abs(signed_surface_view_angle_deg(obj.facing_deg, obj.x, obj.y, pose))
        if gong_incidence > 88.0:
            return None
    if obj.cls in {"paper", "round"}:
        return None

    focus = focus_degradation_strength(config, frame_index)
    dropout = {
        "pillar": config.pillar_dropout,
        "label": config.label_dropout,
        "gong": config.gong_dropout,
    }.get(obj.cls, 0.0)
    dropout = min(0.98, dropout + config.focus_warmup_dropout * focus)
    if rng.random() < dropout:
        return None

    projected = project_bbox(pose, obj.x, obj.y, obj.width_m, obj.height_m, rng, effective_detection_jitter_px(config, focus))
    if projected is None:
        return None

    x1, y1, x2, y2, angle_norm, distance_m = projected
    base_conf = 0.90
    if config.lower_confidence:
        base_conf -= 0.16
    base_conf -= config.focus_warmup_confidence_penalty * focus
    if obj.cls == "gong":
        base_conf -= min(0.24, gong_incidence / 90.0 * 0.22)
    edge_penalty = min(0.25, abs(angle_norm) * 0.16)
    distance_penalty = 0.10 if distance_m > 1.6 else 0.0
    conf = max(0.10, min(0.98, base_conf - edge_penalty - distance_penalty + rng.uniform(-0.05, 0.04)))
    class_id = {"pillar": 0, "label": 1, "gong": 2}.get(obj.cls)
    return Detection(obj.cls, (x1, y1, x2, y2), conf, FRAME_W, FRAME_H, class_id).clipped()


def project_qrcode(config: ScenarioConfig, pose: Pose, gong: WorldObject, rng: random.Random, frame_index: int) -> Detection | None:
    focus = focus_degradation_strength(config, frame_index)
    dropout = min(0.98, config.qrcode_dropout + config.focus_warmup_dropout * focus)
    if rng.random() < dropout:
        return None
    incidence = abs(signed_surface_view_angle_deg(gong.facing_deg, gong.x, gong.y, pose))
    if incidence > 82.0:
        return None
    foreshorten = max(0.28, math.cos(math.radians(min(82.0, incidence))))
    projected = project_bbox(
        pose,
        gong.x,
        gong.y,
        gong.width_m * 0.28 * foreshorten,
        gong.height_m * 0.28,
        rng,
        effective_detection_jitter_px(config, focus) * 0.6,
    )
    if projected is None:
        return None
    x1, y1, x2, y2, angle_norm, distance_m = projected
    if distance_m > 1.65:
        return None
    conf = max(
        0.16,
        min(
            0.92,
            0.82 - config.focus_warmup_confidence_penalty * focus - abs(angle_norm) * 0.15 + rng.uniform(-0.05, 0.03),
        ),
    )
    return Detection("qrcode", (x1, y1, x2, y2), conf, FRAME_W, FRAME_H).clipped()


def project_decoy_false_positives(
    config: ScenarioConfig,
    pose: Pose,
    objects: list[WorldObject],
    rng: random.Random,
    frame_index: int,
) -> list[Detection]:
    detections: list[Detection] = []
    jitter_px = effective_detection_jitter_px(config, focus_degradation_strength(config, frame_index))
    if config.false_label_rate > 0.0 and rng.random() < config.false_label_rate:
        paper = next((obj for obj in objects if obj.cls == "paper"), None)
        if paper is not None:
            projected = project_bbox(pose, paper.x, paper.y, paper.width_m, paper.height_m, rng, jitter_px)
            if projected is not None:
                x1, y1, x2, y2, _, _ = projected
                detections.append(Detection("label", (x1, y1, x2, y2), 0.33, FRAME_W, FRAME_H, 1).clipped())
    if config.false_gong_rate > 0.0 and rng.random() < config.false_gong_rate:
        round_obj = next((obj for obj in objects if obj.cls == "round"), None)
        if round_obj is not None:
            projected = project_bbox(pose, round_obj.x, round_obj.y, round_obj.width_m, round_obj.height_m, rng, jitter_px)
            if projected is not None:
                x1, y1, x2, y2, _, _ = projected
                detections.append(Detection("gong", (x1, y1, x2, y2), 0.31, FRAME_W, FRAME_H, 2).clipped())
    return detections


def focus_degradation_strength(config: ScenarioConfig, frame_index: int) -> float:
    frames = max(0, int(config.focus_warmup_frames))
    if frames <= 0 or frame_index >= frames:
        return 0.0
    return max(0.0, min(1.0, 1.0 - frame_index / max(1.0, float(frames))))


def effective_detection_jitter_px(config: ScenarioConfig, focus: float) -> float:
    return max(0.0, config.detection_jitter_px + config.focus_warmup_extra_jitter_px * focus)


def project_bbox(
    pose: Pose,
    x: float,
    y: float,
    width_m: float,
    height_m: float,
    rng: random.Random,
    jitter_px: float,
) -> tuple[float, float, float, float, float, float] | None:
    dx = x - pose.x
    dy = y - pose.y
    heading_x = math.cos(pose.yaw_rad)
    heading_y = math.sin(pose.yaw_rad)
    right_x = math.sin(pose.yaw_rad)
    right_y = -math.cos(pose.yaw_rad)
    forward = dx * heading_x + dy * heading_y
    lateral = dx * right_x + dy * right_y
    if forward <= 0.06:
        return None
    angle = math.atan2(lateral, forward)
    half_fov = math.radians(FOV_DEG) / 2.0
    if abs(angle) > half_fov * 1.08:
        return None
    distance_m = math.hypot(dx, dy)
    apparent_w = max(4.0, width_m * FOCAL_PX / max(0.08, forward))
    apparent_h = max(4.0, height_m * FOCAL_PX / max(0.08, forward))
    center_x = FRAME_W / 2.0 + (angle / half_fov) * (FRAME_W / 2.0)
    center_y = FRAME_H * 0.56 - min(70.0, apparent_h * 0.08)
    center_x += rng.uniform(-jitter_px, jitter_px)
    center_y += rng.uniform(-jitter_px, jitter_px)
    x1 = center_x - apparent_w / 2.0
    x2 = center_x + apparent_w / 2.0
    y1 = center_y - apparent_h / 2.0
    y2 = center_y + apparent_h / 2.0
    return x1, y1, x2, y2, angle / half_fov, distance_m


def surface_faces_robot(obj: WorldObject, pose: Pose, max_angle_deg: float) -> bool:
    normal = math.radians(obj.facing_deg)
    to_robot = math.atan2(pose.y - obj.y, pose.x - obj.x)
    return abs(_angle_diff(to_robot, normal)) <= math.radians(max_angle_deg)


def make_distance_observation(
    config: ScenarioConfig,
    pose: Pose,
    perception_pose: Pose,
    detections: list[Detection],
    frame_index: int,
) -> DistanceObservation | None:
    if any(start <= frame_index <= end for start, end in config.distance_dropout_bursts):
        return None
    wall_cm = ray_wall_distance_cm(pose, config.field_m)
    pillar = max((det for det in detections if det.cls == "pillar"), key=lambda det: det.area, default=None)
    features = distance_features_from_detection(pillar)
    features.update(perception_geometry_features(config, perception_pose, detections))
    dx = config.pillar_x_m - pose.x
    dy = config.pillar_y_m - pose.y
    actual_pillar_cm = max(5.0, (math.hypot(dx, dy) - max(config.pillar_width_m, config.pillar_depth_m) / 2.0) * 100.0)

    if config.distance_mode == "none":
        return DistanceObservation(
            primary_distance_type="wall_distance_cm",
            primary_distance_cm=wall_cm,
            estimates={"wall_distance_cm": wall_cm},
            features=features,
            frame_index=frame_index,
        )
    if config.distance_mode == "stale":
        return DistanceObservation(
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=actual_pillar_cm,
            estimates={"pillar_distance_cm": actual_pillar_cm, "wall_distance_cm": wall_cm},
            features=features,
            frame_index=max(0, frame_index - 8),
            age_frames=8,
        )
    if config.distance_mode == "wrong_close_no_overlap":
        wrong_features = dict(features)
        wrong_features.update({"red_bbox_x": 0.0, "red_bbox_y": 0.0, "red_bbox_w": 20.0, "red_bbox_h": 20.0})
        return DistanceObservation(
            primary_distance_type="pillar_distance_cm",
            primary_distance_cm=38.0,
            estimates={"pillar_distance_cm": 38.0, "wall_distance_cm": wall_cm},
            features=wrong_features,
            frame_index=frame_index,
            age_frames=0,
        )
    return DistanceObservation(
        primary_distance_type="pillar_distance_cm" if pillar is not None else "wall_distance_cm",
        primary_distance_cm=actual_pillar_cm if pillar is not None else wall_cm,
        estimates={"pillar_distance_cm": actual_pillar_cm, "wall_distance_cm": wall_cm},
        features=features,
        frame_index=frame_index,
        age_frames=0,
    )


def distance_features_from_detection(det: Detection | None) -> dict[str, float]:
    if det is None:
        return {}
    return {
        "red_bbox_x": det.x1,
        "red_bbox_y": det.y1,
        "red_bbox_w": det.width,
        "red_bbox_h": det.height,
    }


def perception_geometry_features(config: ScenarioConfig, pose: Pose, detections: list[Detection]) -> dict[str, float]:
    features: dict[str, float] = {}
    label = max((det for det in detections if det.cls == "label"), key=lambda det: det.area, default=None)
    if label is not None:
        signed = signed_surface_view_angle_deg(config.label_facing_deg, config.pillar_x_m, config.pillar_y_m, pose)
        incidence = abs(signed)
        frontality = frontality_score_from_incidence_deg(incidence)
        features.update(
            {
                "label_frontality_score": round(frontality, 3),
                "label_white_frame_score": round(frontality, 3),
                "label_text_tilt_deg": round(max(-26.0, min(26.0, signed * 0.36)), 2),
                "label_white_aspect_ratio": round(max(0.45, 1.55 * math.cos(math.radians(min(78.0, incidence)))), 3),
                "label_text_span_ratio": round(max(0.12, 0.70 * frontality), 3),
                "sim_label_view_incidence_deg": round(incidence, 2),
            }
        )

    target = max(
        (det for det in detections if det.cls in {"qrcode", "gong"}),
        key=lambda det: det.area,
        default=None,
    )
    if target is not None:
        gx, gy, facing, _gong_id = nearest_visible_gong_spec(config, pose)
        signed = signed_surface_view_angle_deg(facing, gx, gy, pose)
        features.update(
            {
                "black_white_boundary_angle_deg": round(max(-30.0, min(30.0, signed * 0.42)), 2),
                "sim_qr_view_incidence_deg": round(abs(signed), 2),
            }
        )
    return features


def signed_surface_view_angle_deg(facing_deg: float, obj_x: float, obj_y: float, pose: Pose) -> float:
    normal = math.radians(facing_deg)
    to_robot = math.atan2(pose.y - obj_y, pose.x - obj_x)
    return math.degrees(_angle_diff(to_robot, normal))


def frontality_score_from_incidence_deg(incidence_deg: float) -> float:
    visible_limit = math.cos(math.radians(72.0))
    c = math.cos(math.radians(min(89.0, max(0.0, incidence_deg))))
    return max(0.0, min(1.0, (c - visible_limit) / max(0.001, 1.0 - visible_limit)))


def nearest_visible_gong_position(config: ScenarioConfig, pose: Pose) -> tuple[float, float]:
    x, y, _facing, _gong_id = nearest_visible_gong_spec(config, pose)
    return x, y


def nearest_visible_gong_spec(config: ScenarioConfig, pose: Pose) -> tuple[float, float, float, int]:
    heading = pose.yaw_rad
    return min(
        gong_specs(config),
        key=lambda spec: abs(_angle_diff(math.atan2(spec[1] - pose.y, spec[0] - pose.x), heading)),
    )


def make_ocr_task(
    config: ScenarioConfig,
    counters: SimCounters,
    state: TaskState,
    distance: DistanceObservation | None,
):
    if state != TaskState.OCR_LABEL:
        counters.ocr_seen_frames = 0
        return None
    if config.label_frontality_required:
        features = distance.features if distance is not None else {}
        try:
            score = float(features.get("label_frontality_score"))
        except (TypeError, ValueError):
            score = None
        try:
            tilt = abs(float(features.get("label_text_tilt_deg")))
        except (TypeError, ValueError):
            tilt = None
        if score is not None and score < float(config.label_min_frontality_for_ocr):
            counters.ocr_seen_frames += 1
            if counters.ocr_seen_frames <= config.ocr_none_frames:
                return None
            counters.ocr_seen_frames = 0
            counters.ocr_failures_sent += 1
            return parse_label_text("oblique unreadable label")
        if tilt is not None and tilt > 12.0:
            counters.ocr_seen_frames += 1
            if counters.ocr_seen_frames <= config.ocr_none_frames:
                return None
            counters.ocr_seen_frames = 0
            counters.ocr_failures_sent += 1
            return parse_label_text("tilted unreadable label")
    counters.ocr_seen_frames += 1
    if counters.ocr_seen_frames <= config.ocr_none_frames:
        return None
    counters.ocr_seen_frames = 0
    if counters.ocr_failures_sent < config.ocr_failures_before_success:
        counters.ocr_failures_sent += 1
        return parse_label_text("uncertain text")
    return parse_label_text(f"gong{config.target_gong_id} {config.action_key}")


def make_qr_result(
    config: ScenarioConfig,
    counters: SimCounters,
    state: TaskState,
    detections: list[Detection],
    distance: DistanceObservation | None,
) -> QRResult | None:
    if state != TaskState.SCAN_QR:
        counters.qr_seen_frames = 0
        return None
    if config.qr_requires_centered_view:
        qrcode = max((det for det in detections if det.cls == "qrcode"), key=lambda det: det.area, default=None)
        if qrcode is None:
            return None
        offset_ratio = abs(qrcode.center[0] - qrcode.frame_w / 2.0) / max(1.0, qrcode.frame_w / 2.0)
        features = distance.features if distance is not None else {}
        try:
            tilt = abs(float(features.get("black_white_boundary_angle_deg")))
        except (TypeError, ValueError):
            tilt = 0.0
        if offset_ratio > max(0.05, float(config.qr_center_deadband_ratio)):
            return None
        if tilt > max(1.0, float(config.qr_max_scene_tilt_deg)):
            return None
    counters.qr_seen_frames += 1
    if counters.qr_seen_frames <= config.qr_none_frames:
        return None
    counters.qr_seen_frames = 0
    if counters.qr_exhaustions_sent < config.qr_exhaustions_before_success:
        counters.qr_exhaustions_sent += 1
        return QRResult(QR_RETRY_EXHAUSTED, None, False)
    if config.qr_mismatch_first and not counters.qr_mismatch_sent:
        counters.qr_mismatch_sent = True
        wrong = 2 if config.target_gong_id == 1 else 1
        return QRResult(f"GONG{wrong}", wrong, True)
    return QRResult(f"GONG{config.target_gong_id}", config.target_gong_id, True)


def attach_qr_points(qr_result: QRResult | None, detections: list[Detection]) -> QRResult | None:
    """Synthesize QR corner points from the projected qrcode bbox.

    A real decode always returns the quad corners; the simulator previously
    dropped them, which silently disabled the QR-metric blind commit in every
    simulated mission. The projected qrcode is square in world space, so the
    bbox corners are a faithful stand-in (modulo jitter)."""
    if qr_result is None or not qr_result.points == ():
        return qr_result
    if qr_result.gong_id is None:
        return qr_result
    qrcode = next((det for det in detections if det.cls == "qrcode"), None)
    if qrcode is None:
        return qr_result
    points = (
        (qrcode.x1, qrcode.y1),
        (qrcode.x2, qrcode.y1),
        (qrcode.x2, qrcode.y2),
        (qrcode.x1, qrcode.y2),
    )
    return QRResult(qr_result.raw_text, qr_result.gong_id, qr_result.matched, points)


# World-space QR side used by project_qrcode: gong 0.28 m * 0.28 = 78.4 mm.
SIM_QR_SIDE_MM = 0.28 * 0.28 * 1000.0
# Simulated straight speed for the calibrated profile mv347,50: 0.70 * 50%.
SIM_FORWARD_MM_PER_S = 0.70 * 0.5 * 1000.0


def blind_commit_calibrated_config(motion_config):
    """Return a motion config with focal/QR-side/speed calibration values
    that are consistent with the simulator's own projection geometry, so the
    QR-metric blind commit can be exercised end-to-end in simulation."""
    return replace(
        motion_config,
        camera_focal_length_px=FOCAL_PX,
        qr_code_side_mm=SIM_QR_SIDE_MM,
        calibrated_forward_mm_per_s=SIM_FORWARD_MM_PER_S,
    )


def make_hit_result(config: ScenarioConfig, counters: SimCounters, state: TaskState) -> bool | None:
    if state != TaskState.HIT_JUDGE:
        return None
    counters.hit_checks += 1
    return counters.hit_checks >= max(1, config.hit_success_after_attempt)


def _apply_calibrated_orbit(
    pose: Pose,
    angle: int,
    speed: int,
    turn: int,
    seconds: float,
    field_m: float,
    kin: SimKinematics,
    orbit_center: tuple[float, float] | None = None,
) -> Pose | None:
    """Execute a calibrated pillar-orbit command as an ideal pivot rotation.

    Matches the board measurement: the robot revolves about the known pillar
    center when the scenario provides it, sweeping orbit_deg_per_900ms per
    900 ms and keeping heading tied to that center. A fallback ahead-pivot is
    kept for unit-level command tests that do not know the world geometry.
    Returns None when the command is not from the calibrated orbit family
    (angle sectors around 260/100 at orbit speed), letting the generic mv
    model handle it."""
    clockwise_family = 230 <= angle <= 300
    counter_family = 60 <= angle <= 130
    if not (clockwise_family or counter_family):
        return None
    if not (20 <= speed <= 30):
        return None
    sweep_deg = kin.orbit_deg_per_900ms * (seconds / 0.9)
    if sweep_deg <= 0:
        return pose
    # In world math coordinates ccw yaw is positive; the clockwise orbit
    # family revolves clockwise around the pivot.
    phi = math.radians(sweep_deg) * (-1.0 if clockwise_family else 1.0)
    if orbit_center is None:
        pivot_x = pose.x + math.cos(pose.yaw_rad) * kin.orbit_pivot_ahead_m
        pivot_y = pose.y + math.sin(pose.yaw_rad) * kin.orbit_pivot_ahead_m
    else:
        pivot_x, pivot_y = orbit_center
    rel_x = pose.x - pivot_x
    rel_y = pose.y - pivot_y
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    new_rel_x = rel_x * cos_phi - rel_y * sin_phi
    new_rel_y = rel_x * sin_phi + rel_y * cos_phi
    pose.x = pivot_x + new_rel_x
    pose.y = pivot_y + new_rel_y
    pose.yaw_rad = _norm_angle(pose.yaw_rad + phi)
    # Standoff-zone radius adjustment: the +/-20 deg translation-angle offset
    # drifts the radius. Base angles are 260 (cw) and 100 (ccw); an angle
    # toward "too_close" moves outward, toward "too_far" moves inward.
    base_angle = 260 if clockwise_family else 100
    delta = angle - base_angle
    outward = (-delta if clockwise_family else delta) / 20.0
    radial = max(-1.5, min(1.5, outward)) * kin.orbit_radius_adjust_m_per_step * (seconds / 0.9)
    if abs(radial) > 1e-6:
        away_x = pose.x - pivot_x
        away_y = pose.y - pivot_y
        norm = math.hypot(away_x, away_y) or 1.0
        pose.x += away_x / norm * radial
        pose.y += away_y / norm * radial
    # Offset-feedback turn correction on top of the base 125 shows up as a
    # heading offset from ideal pivot tracking.
    base_turn = 125.0 if clockwise_family else -125.0
    extra_turn = float(turn) - base_turn
    extra_yaw_deg = -(extra_turn / 1000.0) * kin.mv_turn_max_deg_s * seconds
    pose.yaw_rad = _norm_angle(pose.yaw_rad + math.radians(extra_yaw_deg))
    return clamp_pose(pose, field_m, kin.robot_radius_m)


def apply_command(
    pose: Pose,
    command: str | None,
    field_m: float,
    kin: SimKinematics,
    orbit_center: tuple[float, float] | None = None,
) -> Pose:
    new_pose = pose.copy()
    if not command:
        return new_pose
    if command in {"st", "pk", "cj"} or command.startswith("vc"):
        return new_pose
    if command == "s90":
        new_pose.yaw_rad = _norm_angle(new_pose.yaw_rad - math.radians(90.0))
        return new_pose
    if command == "n90":
        new_pose.yaw_rad = _norm_angle(new_pose.yaw_rad + math.radians(90.0))
        return new_pose
    match = re.fullmatch(r"(fw|bw)(\d+)", command)
    if match:
        sign = 1.0 if match.group(1) == "fw" else -1.0
        seconds = int(match.group(2)) / 1000.0
        move_along_heading(new_pose, sign * kin.forward_speed_mps * seconds)
        return clamp_pose(new_pose, field_m, kin.robot_radius_m)
    match = re.fullmatch(r"(cw|cc)(\d+)", command)
    if match:
        seconds = int(match.group(2)) / 1000.0
        direction = -1.0 if match.group(1) == "cw" else 1.0
        new_pose.yaw_rad = _norm_angle(new_pose.yaw_rad + direction * math.radians(kin.turn_speed_deg_s) * seconds)
        return new_pose
    match = re.fullmatch(r"mv(-?\d+),(-?\d+),(-?\d+),(\d+)", command)
    if match:
        angle = int(match.group(1)) % 360
        speed = max(0, min(100, int(match.group(2))))
        turn = max(-1000, min(1000, int(match.group(3))))
        seconds = int(match.group(4)) / 1000.0
        orbit_pose = _apply_calibrated_orbit(new_pose, angle, speed, turn, seconds, field_m, kin, orbit_center)
        if orbit_pose is not None:
            return orbit_pose
        local_forward = math.cos(math.radians(angle))
        reference = max(1e-6, float(kin.mv_turn_reference_speed))
        turn_bias = kin.mv_turn_bias_at_reference_speed * (float(speed) / reference)
        net_turn = float(turn) + turn_bias
        coupled_drift = 0.0
        if local_forward > 0.5:
            # The measured turn-coupled slip evidence comes from forward
            # steering arcs (angle ~0); orbit/strafe angles were not observed
            # to misbehave, so the penalty only applies to forward-dominant
            # commands.
            coupled_drift = kin.mv_turn_coupled_drift_ratio * min(
                1.0, abs(net_turn) / max(1.0, kin.mv_turn_coupled_drift_full_turn)
            )
        # Board calibration on 2026-07-05 measured mv90 as left and mv270 as
        # right, with a persistent left drift during nominal forward motion
        # plus extra turn-coupled slip (see SimKinematics).
        local_right = -math.sin(math.radians(angle)) + kin.mv_lateral_drift_ratio + coupled_drift
        distance = kin.mv_max_speed_mps * (speed / 100.0) * seconds
        heading_x = math.cos(new_pose.yaw_rad)
        heading_y = math.sin(new_pose.yaw_rad)
        right_x = math.sin(new_pose.yaw_rad)
        right_y = -math.cos(new_pose.yaw_rad)
        new_pose.x += distance * (local_forward * heading_x + local_right * right_x)
        new_pose.y += distance * (local_forward * heading_y + local_right * right_y)
        # Positive turn is treated as clockwise; the measured bias lets
        # mv347,50,-40 behave as a straight calibrated forward command.
        new_pose.yaw_rad = _norm_angle(
            new_pose.yaw_rad - ((turn + turn_bias) / 1000.0) * math.radians(kin.mv_turn_max_deg_s) * seconds
        )
        return clamp_pose(new_pose, field_m, kin.robot_radius_m)
    return new_pose


def move_along_heading(pose: Pose, distance_m: float) -> None:
    pose.x += math.cos(pose.yaw_rad) * distance_m
    pose.y += math.sin(pose.yaw_rad) * distance_m


def clamp_pose(pose: Pose, field_m: float, margin_m: float) -> Pose:
    pose.x = min(max(pose.x, margin_m), field_m - margin_m)
    pose.y = min(max(pose.y, margin_m), field_m - margin_m)
    return pose


def world_constraint_flags(pose: Pose, config: ScenarioConfig, kin: SimKinematics) -> dict[str, bool]:
    wall = (
        pose.x < kin.robot_radius_m
        or pose.y < kin.robot_radius_m
        or pose.x > config.field_m - kin.robot_radius_m
        or pose.y > config.field_m - kin.robot_radius_m
    )
    pillar_radius = max(config.pillar_width_m, config.pillar_depth_m) / 2.0
    pillar = math.hypot(pose.x - config.pillar_x_m, pose.y - config.pillar_y_m) < (kin.robot_radius_m + pillar_radius)
    return {"wall": wall, "pillar": pillar}


def clamp_pose_to_world(pose: Pose, config: ScenarioConfig, kin: SimKinematics) -> Pose:
    clamp_pose(pose, config.field_m, kin.robot_radius_m)
    min_pillar_radius = kin.robot_radius_m + max(config.pillar_width_m, config.pillar_depth_m) / 2.0
    dx = pose.x - config.pillar_x_m
    dy = pose.y - config.pillar_y_m
    dist = math.hypot(dx, dy)
    if dist < min_pillar_radius:
        if dist < 1e-6:
            dx, dy, dist = 0.0, -1.0, 1.0
        pose.x = config.pillar_x_m + dx / dist * min_pillar_radius
        pose.y = config.pillar_y_m + dy / dist * min_pillar_radius
        clamp_pose(pose, config.field_m, kin.robot_radius_m)
    return pose


def ray_wall_distance_cm(pose: Pose, field_m: float) -> float:
    dx = math.cos(pose.yaw_rad)
    dy = math.sin(pose.yaw_rad)
    candidates: list[float] = []
    if abs(dx) > 1e-6:
        for wall_x in (0.0, field_m):
            t = (wall_x - pose.x) / dx
            if t > 0:
                y_at = pose.y + dy * t
                if 0.0 <= y_at <= field_m:
                    candidates.append(t)
    if abs(dy) > 1e-6:
        for wall_y in (0.0, field_m):
            t = (wall_y - pose.y) / dy
            if t > 0:
                x_at = pose.x + dx * t
                if 0.0 <= x_at <= field_m:
                    candidates.append(t)
    if not candidates:
        return 999.0
    return min(candidates) * 100.0


def nearest_wall_cm(pose: Pose, field_m: float) -> float:
    return min(pose.x, pose.y, field_m - pose.x, field_m - pose.y) * 100.0


def detection_to_dict(det: Detection) -> dict[str, Any]:
    cx, cy = det.center
    return {
        "class": det.cls,
        "class_id": det.class_id,
        "confidence": round(det.conf, 4),
        "bbox": [round(v, 2) for v in det.bbox],
        "center": [round(cx, 2), round(cy, 2)],
        "area": round(det.area, 2),
    }


def motion_to_dict(motion) -> dict[str, Any] | None:
    if motion is None:
        return None
    return {
        "action": motion.action.value,
        "reason": motion.reason,
        "command": motion.command,
        "target_cls": motion.target_cls,
        "offset_px": None if motion.offset_px is None else round(float(motion.offset_px), 2),
        "area": None if motion.area is None else round(float(motion.area), 2),
    }


def task_to_dict(task) -> dict[str, Any] | None:
    if task is None:
        return None
    return {
        "raw_text": task.raw_text,
        "normalized_text": task.normalized_text,
        "position_id": task.position_id,
        "action_key": task.action_key,
        "action_command": task.action_command,
        "matched": task.matched,
    }


def qr_to_dict(qr: QRResult | None) -> dict[str, Any] | None:
    if qr is None:
        return None
    return {"raw_text": qr.raw_text, "gong_id": qr.gong_id, "matched": qr.matched}


def command_has_forward_component(command: str | None) -> bool:
    if not command:
        return False
    if re.fullmatch(r"fw\d+", command):
        return True
    match = re.fullmatch(r"mv(-?\d+),(-?\d+),(-?\d+),(\d+)", command)
    if not match:
        return False
    angle = int(match.group(1)) % 360
    speed = int(match.group(2))
    if speed <= 0:
        return False
    return math.cos(math.radians(angle)) > 0.45


def analyze_run(config: ScenarioConfig, records: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    if not records:
        return ["no records produced"]
    commands = [record.get("command") for record in records if record.get("command")]
    if config.name != "severe_noise_timeout" and records[-1]["state"] != TaskState.SUCCESS.value:
        warnings.append("did not reach SUCCESS; inspect timeline and final context")
    sim_robot_radius_cm = SimKinematics().robot_radius_m * 100.0
    if any(float(record["nearest_wall_cm"]) - sim_robot_radius_cm < 8.0 for record in records):
        warnings.append("robot body came within 8 cm of a wall in simulation")
    if any((record.get("world_clamp") or {}).get("wall") for record in records):
        warnings.append("simulator clamped pose at the wall boundary")
    if any((record.get("world_clamp") or {}).get("pillar") for record in records):
        warnings.append("simulator clamped pose at the pillar footprint")
    if any(
        math.hypot(
            record["pose_after"]["x_m"] - config.pillar_x_m,
            record["pose_after"]["y_m"] - config.pillar_y_m,
        )
        < (0.16 + max(config.pillar_width_m, config.pillar_depth_m) / 2.0)
        for record in records
    ):
        warnings.append("robot body overlaps the pillar footprint in simulation")
    for record in records:
        if record["state"] not in {
            TaskState.APPROACH_GONG.value,
            TaskState.FINE_ALIGN.value,
            TaskState.SCAN_QR.value,
        }:
            continue
        if command_has_forward_component(record.get("command")) and float(record["nearest_wall_cm"]) < sim_robot_radius_cm + 15.0:
            warnings.append("forward gong/QR command entered the near-wall band (<15 cm body clearance)")
            break
    for record in records:
        features = ((record.get("distance") or {}).get("features") or {})
        ocr = record.get("ocr") or {}
        if ocr.get("matched") and float(features.get("label_frontality_score", 1.0)) < config.label_min_frontality_for_ocr:
            warnings.append("OCR succeeded while simulated label frontality was below threshold")
            break
    for record in records:
        features = ((record.get("distance") or {}).get("features") or {})
        qr = record.get("qr") or {}
        if not qr.get("matched"):
            continue
        qrcode = next((det for det in record.get("detections", []) if det.get("class") == "qrcode"), None)
        offset_ratio = 0.0
        if qrcode is not None:
            bbox = qrcode.get("bbox") or [0, 0, 0, 0]
            center_x = (float(bbox[0]) + float(bbox[2])) / 2.0
            offset_ratio = abs(center_x - FRAME_W / 2.0) / max(1.0, FRAME_W / 2.0)
        tilt = abs(float(features.get("black_white_boundary_angle_deg", 0.0)))
        if offset_ratio > config.qr_center_deadband_ratio or tilt > config.qr_max_scene_tilt_deg:
            warnings.append("QR matched while simulated QR view was off-center or oblique")
            break
    if sum(1 for cmd in commands if str(cmd).startswith(("cw", "cc"))) > max(10, len(records) * 0.45):
        warnings.append("high turn-command ratio; likely oscillation/search stall")
    if any(record["state"] == TaskState.APPROACH_PILLAR.value and record["command"] == "st" for record in records):
        stop_reasons = {record["reason"] for record in records if record["command"] == "st"}
        if any("wall safety" in reason for reason in stop_reasons):
            warnings.append("pillar approach stopped by wall safety")
    if records[-1]["state"] == TaskState.ERROR.value:
        last_error = records[-1].get("context", {}).get("last_error")
        if last_error:
            warnings.append(f"terminal error: {last_error}")
    return warnings


def write_outputs(results: list[ScenarioRun], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    html_path = output_dir / "index.html"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump([run.summary_dict() for run in results], handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    for run in results:
        path = output_dir / f"{run.config.name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in run.records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    html_path.write_text(render_html(results), encoding="utf-8")
    return {"summary": summary_path, "html": html_path}


def render_html(results: list[ScenarioRun]) -> str:
    generated = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = "\n".join(render_summary_row(run) for run in results)
    sections = "\n".join(render_scenario_section(run) for run in results)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Combat Robot Visual Simulator</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 0; color: #17202a; background: #f5f7fa; }}
    header {{ padding: 20px 28px; background: #ffffff; border-bottom: 1px solid #d9e1ea; }}
    main {{ padding: 18px 28px 40px; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    h2 {{ margin: 26px 0 8px; font-size: 20px; }}
    h3 {{ margin: 18px 0 8px; font-size: 16px; }}
    table {{ border-collapse: collapse; width: 100%; background: #ffffff; }}
    th, td {{ border: 1px solid #d9e1ea; padding: 7px 8px; font-size: 13px; vertical-align: top; }}
    th {{ background: #eef3f8; text-align: left; }}
    code {{ background: #eef3f8; padding: 1px 4px; border-radius: 4px; }}
    .ok {{ color: #0b6b35; font-weight: 700; }}
    .bad {{ color: #a32121; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: minmax(340px, 560px) minmax(360px, 1fr); gap: 16px; align-items: start; }}
    .panel {{ background: #ffffff; border: 1px solid #d9e1ea; border-radius: 8px; padding: 12px; }}
    .small {{ color: #5f6b77; font-size: 12px; }}
    .warn {{ color: #8a4b00; }}
    svg {{ max-width: 100%; height: auto; background: #fbfcfd; border: 1px solid #d9e1ea; }}
    details {{ margin-top: 12px; }}
    summary {{ cursor: pointer; font-weight: 700; }}
  </style>
</head>
<body>
<header>
  <h1>Combat Robot Visual Simulator</h1>
  <div class="small">Generated {html.escape(generated)}. Field: 2.50 m x 2.50 m. Pillar: 18 cm x 15 cm x 37 cm. Control code is the live state machine running with dry-run serial.</div>
</header>
<main>
  <h2>Scenario Summary</h2>
  <table>
    <thead><tr><th>Scenario</th><th>Status</th><th>Final State</th><th>Frames</th><th>Main Commands</th><th>Warnings</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
  {sections}
</main>
</body>
</html>
"""


def render_summary_row(run: ScenarioRun) -> str:
    status = '<span class="ok">PASS</span>' if run.success else '<span class="bad">FAIL</span>'
    command_text = ", ".join(f"{html.escape(k)}:{v}" for k, v in sorted(run.command_counts.items(), key=lambda item: -item[1])[:6])
    warnings = "<br>".join(html.escape(item) for item in run.warnings) or '<span class="small">none</span>'
    return (
        "<tr>"
        f"<td><code>{html.escape(run.config.name)}</code><br><span class=\"small\">{html.escape(run.config.description)}</span></td>"
        f"<td>{status}</td><td>{html.escape(run.final_state)}</td><td>{len(run.records)}</td>"
        f"<td>{command_text}</td><td class=\"warn\">{warnings}</td></tr>"
    )


def render_scenario_section(run: ScenarioRun) -> str:
    timeline_rows = "\n".join(render_timeline_row(record) for record in run.records)
    state_counts = ", ".join(f"{html.escape(k)}={v}" for k, v in sorted(run.state_counts.items()))
    warnings = "<br>".join(html.escape(item) for item in run.warnings) or "none"
    return f"""
  <section>
    <h2>{html.escape(run.config.name)}</h2>
    <div class="grid">
      <div class="panel">
        {render_field_svg(run)}
      </div>
      <div class="panel">
        <h3>Run Notes</h3>
        <p>{html.escape(run.config.description)}</p>
        <p><strong>Final:</strong> {html.escape(run.final_state)}. <strong>Frames:</strong> {len(run.records)}. <strong>State counts:</strong> {state_counts}</p>
        <p class="warn"><strong>Warnings:</strong><br>{warnings}</p>
        <details open>
          <summary>Timeline</summary>
          <table>
            <thead><tr><th>Frame</th><th>State</th><th>Reason</th><th>Command</th><th>Detections</th><th>Pose</th></tr></thead>
            <tbody>{timeline_rows}</tbody>
          </table>
        </details>
      </div>
    </div>
  </section>
"""


def render_timeline_row(record: dict[str, Any]) -> str:
    detections = html.escape(", ".join(
        f"{det['class']}:{det['confidence']:.2f}@{int(det['area'])}" for det in record.get("detections", [])[:5]
    ))
    features = ((record.get("distance") or {}).get("features") or {})
    metric_parts = []
    for key, label in (
        ("label_frontality_score", "front"),
        ("label_text_tilt_deg", "lt"),
        ("sim_label_view_incidence_deg", "lview"),
        ("black_white_boundary_angle_deg", "qrtilt"),
        ("sim_qr_view_incidence_deg", "qview"),
    ):
        if key in features:
            try:
                metric_parts.append(f"{label}={float(features[key]):.2f}")
            except (TypeError, ValueError):
                metric_parts.append(f"{label}={html.escape(str(features[key]))}")
    if metric_parts:
        detections = f"{detections}<br><span class=\"small\">{' '.join(metric_parts)}</span>"
    motion = record.get("motion") or {}
    motion_text = f"{motion.get('action', '')} {motion.get('reason', '')}".strip()
    pose = record.get("pose_after", {})
    pose_text = f"x={pose.get('x_m')}, y={pose.get('y_m')}, yaw={pose.get('yaw_deg')}"
    return (
        "<tr>"
        f"<td>{record['frame']}</td><td>{html.escape(record['state'])}</td>"
        f"<td>{html.escape(record['reason'])}<br><span class=\"small\">{html.escape(motion_text)}</span></td><td><code>{html.escape(str(record.get('command')))}</code></td>"
        f"<td>{detections}</td><td>{html.escape(pose_text)}</td></tr>"
    )


def render_field_svg(run: ScenarioRun) -> str:
    field = run.config.field_m
    size = 520.0
    pad = 26.0
    scale = size / field
    objects = make_world_objects(run.config)
    points = []
    for record in run.records:
        pose = record["pose_after"]
        points.append((pad + pose["x_m"] * scale, pad + (field - pose["y_m"]) * scale))
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    object_svg = "\n".join(render_object_svg(obj, field, pad, scale) for obj in objects)
    start = run.records[0]["pose_before"] if run.records else {"x_m": run.config.start_x_m, "y_m": run.config.start_y_m, "yaw_deg": run.config.start_yaw_deg}
    end = run.records[-1]["pose_after"] if run.records else start
    return f"""
<svg viewBox="0 0 {size + pad * 2:.0f} {size + pad * 2:.0f}" role="img" aria-label="top-down scenario path">
  <rect x="{pad}" y="{pad}" width="{size}" height="{size}" fill="#ffffff" stroke="#25364a" stroke-width="2"/>
  <text x="{pad}" y="18" font-size="12">2.50 m x 2.50 m field</text>
  {object_svg}
  <polyline points="{polyline}" fill="none" stroke="#1c6dd0" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
  {render_robot_marker(start, field, pad, scale, "#0b6b35", "S")}
  {render_robot_marker(end, field, pad, scale, "#a32121", "E")}
</svg>
"""


def render_object_svg(obj: WorldObject, field_m: float, pad: float, scale: float) -> str:
    x = pad + obj.x * scale
    y = pad + (field_m - obj.y) * scale
    if obj.cls == "pillar":
        w = obj.width_m * scale
        h = obj.depth_m * scale
        return f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#c9412f" stroke="#7a1e14"/><text x="{x + 12:.1f}" y="{y - 10:.1f}" font-size="12">pillar</text>'
    if obj.cls == "label":
        angle = math.radians(obj.facing_deg)
        x2 = x + math.cos(angle) * 28.0
        y2 = y - math.sin(angle) * 28.0
        return f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#f0b429" stroke-width="5"/><text x="{x2 + 4:.1f}" y="{y2:.1f}" font-size="12">label face</text>'
    if obj.cls == "gong":
        r = obj.width_m * scale / 2.0
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#d6a142" stroke="#5d3b0b" stroke-width="2"/><text x="{x - 16:.1f}" y="{y + 4:.1f}" font-size="12">gong{obj.gong_id}</text>'
    fill = "#d4dde8" if obj.cls == "paper" else "#9fb1c7"
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{max(7.0, obj.width_m * scale / 2):.1f}" fill="{fill}" stroke="#65758a"/><text x="{x + 10:.1f}" y="{y:.1f}" font-size="11">{html.escape(obj.name)}</text>'


def render_robot_marker(pose: dict[str, float], field_m: float, pad: float, scale: float, color: str, label: str) -> str:
    x = pad + pose["x_m"] * scale
    y = pad + (field_m - pose["y_m"]) * scale
    yaw = math.radians(pose["yaw_deg"])
    tip = (x + math.cos(yaw) * 14.0, y - math.sin(yaw) * 14.0)
    left = (x + math.cos(yaw + 2.5) * 9.0, y - math.sin(yaw + 2.5) * 9.0)
    right = (x + math.cos(yaw - 2.5) * 9.0, y - math.sin(yaw - 2.5) * 9.0)
    points = f"{tip[0]:.1f},{tip[1]:.1f} {left[0]:.1f},{left[1]:.1f} {right[0]:.1f},{right[1]:.1f}"
    return f'<polygon points="{points}" fill="{color}"/><text x="{x + 8:.1f}" y="{y + 14:.1f}" font-size="12" fill="{color}">{label}</text>'


def _norm_angle(angle: float) -> float:
    return (angle + math.pi * 2.0) % (math.pi * 2.0)


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dry-run visual simulations against the live combat state machine.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory. Defaults to logs/visual_simulator/<timestamp>.")
    parser.add_argument("--scenario", action="append", help="Scenario name to run. May be repeated.")
    parser.add_argument("--max-frames", type=int, default=None, help="Override max frames for each scenario.")
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--quiet", action="store_true", help="Only print output paths.")
    parser.add_argument(
        "--blind-commit-calibrated",
        action="store_true",
        help="Run with focal/QR-side calibration values matching the simulator geometry, enabling the QR-metric blind commit end-to-end.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scenarios = build_default_scenarios()
    if args.list:
        for scenario in scenarios:
            print(f"{scenario.name}: {scenario.description}")
        return 0
    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [scenario for scenario in scenarios if scenario.name in wanted]
        missing = wanted - {scenario.name for scenario in scenarios}
        if missing:
            print(f"unknown scenarios: {', '.join(sorted(missing))}", file=sys.stderr)
            return 2
    output_dir = args.out_dir or ROOT / "logs" / "visual_simulator" / time.strftime("%Y%m%d_%H%M%S")
    results = run_scenarios(
        scenarios,
        max_frames_override=args.max_frames,
        quiet=args.quiet,
        blind_commit_calibrated=args.blind_commit_calibrated,
    )
    paths = write_outputs(results, output_dir)
    print(f"summary: {paths['summary']}")
    print(f"html: {paths['html']}")
    failed = [run.config.name for run in results if not run.success and run.config.name != "severe_noise_timeout"]
    if failed:
        print("non-success scenarios:", ", ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
