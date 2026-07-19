from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from combat_robot.control.motion_primitives import MotionAction, MotionDecision, MotionPrimitives
from combat_robot.control.serial_comm import CommandRecord, SerialComm
from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.label_ocr import LabelTask
from combat_robot.perception.qr_scanner import QR_RETRY_EXHAUSTED, QRResult
from combat_robot.perception.types import Detection

from .context import TaskContext
from .single_state import SingleState, decide_single_state


class TaskState(str, Enum):
    INIT = "init"
    SEARCH_PILLAR = "search_pillar"
    APPROACH_PILLAR = "approach_pillar"
    CIRCLE_SEARCH_LABEL = "circle_search_label"
    LABEL_LOCK = "label_lock"
    OCR_LABEL = "ocr_label"
    TASK_CONFIRMED = "task_confirmed"
    SEARCH_GONG = "search_gong"
    APPROACH_GONG = "approach_gong"
    SCAN_QR = "scan_qr"
    FINE_ALIGN = "fine_align"
    EXECUTE_ATTACK = "execute_attack"
    HIT_JUDGE = "hit_judge"
    RETRY_ADJUST = "retry_adjust"
    SUCCESS = "success"
    ERROR = "error"
    SAFE_STOP = "safe_stop"


@dataclass(frozen=True)
class StateStepInput:
    detections: Sequence[Detection] = ()
    distance: DistanceObservation | None = None
    ocr_task: LabelTask | None = None
    qr_result: QRResult | None = None
    hit: bool | None = None


@dataclass(frozen=True)
class StateStepResult:
    previous_state: TaskState
    state: TaskState
    reason: str
    motion: MotionDecision | None = None
    command: str | None = None
    context_snapshot: dict[str, object] = field(default_factory=dict)


class CombatStateMachine:
    """Dry-run first task state machine.

    The constructor refuses a live SerialComm unless `allow_live=True` is
    supplied explicitly. This keeps Phase 4 dry-run tests from accidentally
    moving the robot.
    """

    def __init__(
        self,
        robot: SerialComm,
        motion: MotionPrimitives,
        context: TaskContext | None = None,
        allow_live: bool = False,
    ):
        if not robot.config.dry_run and not allow_live:
            raise RuntimeError("CombatStateMachine refuses live serial unless allow_live=True")
        self.robot = robot
        self.motion = motion
        self.context = context or TaskContext()
        self.state = TaskState.INIT

    def step(self, step_input: StateStepInput | None = None) -> StateStepResult:
        data = step_input or StateStepInput()
        self.context.begin_step()
        result = self._step_inner(data)
        self._audit_forward_guard(data, result)
        return result

    def _step_inner(self, data: StateStepInput) -> StateStepResult:
        previous = self.state

        if self.state == TaskState.INIT:
            self.state = TaskState.SEARCH_PILLAR
            return self._result(previous, "init complete")

        if self.state == TaskState.SEARCH_PILLAR:
            has_pillar_target = _has_pillar_search_target(data.detections, self.motion.config.label_min_conf)
            if not has_pillar_target and self._search_limit_reached("pillar"):
                self.context.last_error = "pillar not found within bounded search"
                return self._fail_or_retry(previous, data.distance)
            if not has_pillar_target:
                self.context.pillar_seen_frames = 0
                self.context.pillar_search_steps += 1
                direction = _recovery_search_direction(
                    self.context.pillar_last_offset_px,
                    self.motion.config.center_deadband_px,
                    self.context.pillar_search_steps,
                    recovering=self.context.pillar_lost_frames > 0,
                    default="right",
                    full_turn_steps=self.context.pillar_recovery_full_turn_steps,
                ) if self.context.pillar_lost_frames > 0 else "right"
                motion = self.motion.search_step(direction, distance=data.distance)
                return self._result(previous, "search pillar", motion)
            single = decide_single_state(SingleState.SEARCH_PILLAR, data.detections, self.motion, distance=data.distance)
            if single.selected_target in {"pillar", "label"}:
                self.context.pillar_last_offset_px = single.motion.offset_px
                self.context.pillar_search_steps = 0
                self.context.pillar_seen_frames += 1
                required_seen_frames = (
                    1
                    if self.context.pillar_lost_frames > 0
                    else max(1, self.context.min_target_confirm_frames)
                )
                if self.context.pillar_seen_frames >= required_seen_frames:
                    self.context.pillar_seen_frames = 0
                    self.context.pillar_approach_steps = 0
                    self.context.pillar_lost_frames = 0
                    self.state = TaskState.APPROACH_PILLAR
                    return self._result(previous, "search pillar", single.motion)
                record = self.robot.stop()
                return self._result(previous, "pillar candidate, confirming detection", single.motion, command=record)

        if self.state == TaskState.APPROACH_PILLAR:
            if not _has_pillar_search_target(data.detections, self.motion.config.label_min_conf):
                self.context.pillar_lost_frames += 1
                if self.context.pillar_lost_frames <= self.context.max_target_lost_frames:
                    self.context.pillar_approach_steps += 1
                    if self._approach_limit_reached("pillar"):
                        self.context.last_error = "pillar approach exceeded bounded steps"
                        return self._fail_or_retry(previous, data.distance)
                    self.state = TaskState.APPROACH_PILLAR
                    if _should_sweep_toward_last_offset(
                        self.context.pillar_last_offset_px,
                        self.motion.config.center_deadband_px,
                        self.context.pillar_lost_frames,
                    ):
                        direction = _search_direction_from_offset(
                            self.context.pillar_last_offset_px,
                            self.motion.config.center_deadband_px,
                        )
                        motion = self.motion.search_step(direction, distance=data.distance)
                        return self._result(previous, "approach pillar target briefly lost, sweep toward last seen side", motion)
                    record = self.robot.stop()
                    return self._result(previous, "approach pillar target temporarily lost, hold", command=record)
                self.context.pillar_approach_steps = 0
                self.context.pillar_search_steps = 0
                self.state = TaskState.SEARCH_PILLAR
                record = self.motion.bounded_backward(self.motion.config.wall_escape_step_ms)
                return self._result(previous, "pillar target lost, back off before resume search", command=record)

            single = decide_single_state(SingleState.APPROACH_PILLAR, data.detections, self.motion, distance=data.distance)
            if single.selected_target in {"pillar", "label"}:
                self.context.pillar_lost_frames = 0
                self.context.pillar_last_offset_px = single.motion.offset_px
            else:
                self.context.pillar_lost_frames += 1

            if single.selected_target is None and single.next_hint == "search_pillar":
                if self.context.pillar_lost_frames <= self.context.max_target_lost_frames:
                    self.context.pillar_approach_steps += 1
                    if self._approach_limit_reached("pillar"):
                        self.context.last_error = "pillar approach exceeded bounded steps"
                        return self._fail_or_retry(previous, data.distance)
                    self.state = TaskState.APPROACH_PILLAR
                    record = self.robot.stop()
                    return self._result(previous, "approach pillar target temporarily lost, hold", command=record)
                self.context.pillar_approach_steps = 0
                self.state = TaskState.SEARCH_PILLAR
                return self._result(previous, "pillar target lost, resume search", single.motion)

            label_target = _pick_highest_confidence(data.detections, "label", min_conf=self.motion.config.label_min_conf)
            if label_target is not None and self._label_ready_for_ocr_now(label_target, data.distance):
                self.context.pillar_approach_steps = 0
                self.context.label_orbit_steps = 0
                self.context.label_lost_frames = 0
                self.state = TaskState.OCR_LABEL
                record = self.robot.stop()
                return self._result(previous, "label crop ready during pillar approach", single.motion, command=record)

            if self._pillar_orbit_entry_reached(single.motion, data.distance):
                self.context.pillar_approach_steps = 0
                self.context.label_lost_frames = 0
                self.context.label_orbit_steps = 0
                self.state = TaskState.CIRCLE_SEARCH_LABEL
                return self._result(previous, "pillar reached orbit standoff, start label search", single.motion)

            if single.next_hint == "approach_pillar":
                if _counts_for_approach_limit(single.motion):
                    self.context.pillar_approach_steps += 1
                    if self._approach_limit_reached("pillar"):
                        self.context.last_error = "pillar approach exceeded bounded steps"
                        return self._fail_or_retry(previous, data.distance)
            else:
                self.context.pillar_approach_steps = 0
            self.state = _state_from_hint(single.next_hint, TaskState.APPROACH_PILLAR)
            return self._result(previous, "approach pillar", single.motion)

        if self.state == TaskState.CIRCLE_SEARCH_LABEL:
            label_target = _pick_highest_confidence(data.detections, "label", min_conf=self.motion.config.label_min_conf)
            pillar_target = _pick_largest(data.detections, "pillar")
            if self.context.ocr_recovery_orbit_remaining > 0:
                self.context.ocr_recovery_orbit_remaining -= 1
                self._note_label_orbit_step()
                self.state = TaskState.CIRCLE_SEARCH_LABEL
                motion = (
                    self.motion.orbit_around_pillar(
                        pillar_target,
                        clockwise=self.context.label_orbit_clockwise,
                        distance=data.distance,
                        coarse=self._label_orbit_coarse_active(),
                    )
                    if pillar_target is not None
                    else self.motion.blind_orbit_search(
                        clockwise=self.context.label_orbit_clockwise,
                        distance=data.distance,
                        coarse=self._label_orbit_coarse_active(),
                    )
                )
                return self._result(previous, "ocr recovery: keep changing label viewing angle", motion)

            if label_target is None:
                self.context.label_ready_frames = 0
            else:
                self.context.label_visible_streak += 1
                self.context.label_last_visible_streak = self.context.label_visible_streak
                self.context.label_last_seen_step = self.context.step_index
                min_seen = max(1, int(self.motion.config.label_backstep_min_seen_frames))
                if self.context.label_visible_streak >= min_seen:
                    self.context.label_backstep_used = False

            if label_target is None:
                backstep = self._label_loss_backstep_motion(pillar_target, data)
                if backstep is not None:
                    self.context.label_lost_frames += 1
                    self._note_label_orbit_step()
                    self.state = TaskState.CIRCLE_SEARCH_LABEL
                    return self._result(previous, "label just lost, reversed half-step to recover it", backstep)
                self.context.label_visible_streak = 0

            if label_target is None and pillar_target is None and self.context.label_lost_frames + 1 <= self.context.max_target_lost_frames:
                self.context.label_lost_frames += 1
                self._note_label_orbit_step()
                if self._label_orbit_limit_reached():
                    if self.context.label_orbit_recoveries < max(0, self.context.max_label_orbit_recoveries):
                        self.context.label_orbit_recoveries += 1
                        self.context.label_orbit_steps = 0
                        self.context.label_orbit_total_steps = 0
                        self.context.label_lost_frames = 0
                        self.context.pillar_seen_frames = 0
                        self.context.pillar_search_steps = 0
                        self.context.label_orbit_clockwise = not self.context.label_orbit_clockwise
                        self.state = TaskState.SEARCH_PILLAR
                        record = self.motion.bounded_backward(self.motion.config.wall_escape_step_ms)
                        return self._result(previous, "label orbit recovery: back off and reverse orbit", command=record)
                    self.context.last_error = "label not found within bounded orbit search"
                    return self._fail_or_retry(previous, data.distance)
                self.state = TaskState.CIRCLE_SEARCH_LABEL
                motion = self.motion.blind_orbit_search(
                    clockwise=self.context.label_orbit_clockwise,
                    distance=data.distance,
                    coarse=self._label_orbit_coarse_active(),
                )
                return self._result(previous, "label orbit target briefly lost, continue blind orbit", motion)

            if label_target is not None:
                gate_reason = self._label_ocr_gate_reason(label_target, data.distance)
                if gate_reason is None:
                    self.context.label_orbit_steps = 0
                    self.context.label_lost_frames = 0
                    self.state = TaskState.OCR_LABEL
                    record = self.robot.stop()
                    return self._result(previous, "label crop ready for OCR", command=record)
                self.context.label_lost_frames = 0
                self._note_label_orbit_step()
                self.state = TaskState.CIRCLE_SEARCH_LABEL
                motion = self._label_view_refinement_motion(pillar_target, data)
                return self._result(previous, gate_reason, motion)

            single = decide_single_state(
                SingleState.CIRCLE_SEARCH_LABEL,
                data.detections,
                self.motion,
                clockwise=self.context.label_orbit_clockwise,
                distance=data.distance,
                label_orbit_coarse=self._label_orbit_coarse_active(),
            )
            if single.selected_target == "label":
                self.context.label_orbit_steps = 0
                self.context.label_lost_frames = 0
            else:
                if single.selected_target == "pillar":
                    self.context.pillar_last_offset_px = single.motion.offset_px
                    self.context.label_lost_frames = 0
                else:
                    self.context.label_lost_frames += 1
                self._note_label_orbit_step()
                if self._label_orbit_limit_reached():
                    if self.context.label_orbit_recoveries < max(0, self.context.max_label_orbit_recoveries):
                        self.context.label_orbit_recoveries += 1
                        self.context.label_orbit_steps = 0
                        self.context.label_orbit_total_steps = 0
                        self.context.label_lost_frames = 0
                        self.context.pillar_seen_frames = 0
                        self.context.pillar_search_steps = 0
                        self.context.label_orbit_clockwise = not self.context.label_orbit_clockwise
                        self.state = TaskState.SEARCH_PILLAR
                        record = self.motion.bounded_backward(self.motion.config.wall_escape_step_ms)
                        return self._result(previous, "label orbit recovery: back off and reverse orbit", command=record)
                    self.context.last_error = "label not found within bounded orbit search"
                    return self._fail_or_retry(previous, data.distance)
                if (
                    single.selected_target is None
                    and self.context.label_lost_frames <= self.context.max_target_lost_frames
                ):
                    self.state = TaskState.CIRCLE_SEARCH_LABEL
                    motion = self.motion.blind_orbit_search(
                        clockwise=self.context.label_orbit_clockwise,
                        distance=data.distance,
                        coarse=self._label_orbit_coarse_active(),
                    )
                    return self._result(previous, "label orbit target briefly lost, continue blind orbit", motion)
            self.state = _state_from_hint(single.next_hint, TaskState.CIRCLE_SEARCH_LABEL)
            return self._result(previous, "circle search label", single.motion)

        if self.state == TaskState.LABEL_LOCK:
            single = decide_single_state(SingleState.LABEL_LOCK, data.detections, self.motion, distance=data.distance)
            if single.selected_target == "label":
                self.context.label_lost_frames = 0
            else:
                self.context.label_lost_frames += 1
                if self.context.label_lost_frames <= self.context.max_target_lost_frames:
                    self.state = TaskState.LABEL_LOCK
                    record = self.robot.stop()
                    return self._result(previous, "label temporarily lost, hold", command=record)

            label_gate_reason = None
            label_target = _pick_highest_confidence(
                data.detections,
                "label",
                min_conf=self.motion.config.label_min_conf,
            )
            if single.selected_target == "label" and label_target is not None:
                label_gate_reason = self._label_ocr_gate_reason(label_target, data.distance)

            if single.selected_target == "label" and label_gate_reason is None and _label_ready_for_ocr(
                data.detections,
                self.motion.config.label_min_conf,
                self.motion.config.center_deadband_px,
            ):
                self.state = TaskState.OCR_LABEL
                record = self.robot.stop()
                return self._result(previous, "label crop ready for OCR", single.motion, command=record)

            if single.next_hint == "ocr_label" and single.motion.action == MotionAction.LOCKED:
                if label_gate_reason is not None:
                    self.state = TaskState.LABEL_LOCK
                    pillar_target = _pick_largest(data.detections, "pillar")
                    motion = self._label_view_refinement_motion(pillar_target, data)
                    return self._result(previous, label_gate_reason, motion)
                self.state = TaskState.OCR_LABEL
            else:
                self.state = TaskState.LABEL_LOCK if single.selected_target == "label" else TaskState.CIRCLE_SEARCH_LABEL
            return self._result(previous, "label lock", single.motion)

        if self.state == TaskState.OCR_LABEL:
            if data.ocr_task is None:
                self.state = TaskState.OCR_LABEL
                return self._result(previous, "ocr collecting frames")
            if data.ocr_task is not None and data.ocr_task.matched and data.ocr_task.position_id and data.ocr_task.action_key:
                self.context.set_task(data.ocr_task.position_id, data.ocr_task.action_key, data.ocr_task.action_command or data.ocr_task.action_key)
                record = None
                if not self.context.voice_command_sent:
                    record = self.robot.voice(self.context.target_gong_id, self.context.action_key)
                    self.context.voice_command_sent = True
                self.context.ocr_failures = 0
                self.context.ocr_recovery_orbit_remaining = 0
                self.state = TaskState.TASK_CONFIRMED
                return self._result(previous, "ocr task confirmed", command=record)
            self.context.ocr_failures += 1
            if self._ocr_angle_recovery_available():
                self.context.ocr_angle_recoveries += 1
                self.context.ocr_failures = 0
                self.context.label_lost_frames = 0
                self._note_label_orbit_step()
                self.context.label_ready_frames = 0
                self.context.ocr_recovery_orbit_remaining = max(0, int(self.context.ocr_recovery_orbit_steps) - 1)
                self.state = TaskState.CIRCLE_SEARCH_LABEL
                motion = self._ocr_view_recovery_motion(data)
                return self._result(previous, "ocr uncertain, adjust label viewing angle", motion)
            if self._ocr_limit_reached():
                self.context.last_error = "ocr failed within bounded attempts"
                return self._fail_or_retry(previous, data.distance)
            self.context.label_lost_frames = 0
            self.state = TaskState.LABEL_LOCK
            record = self.robot.stop()
            return self._result(previous, "ocr uncertain, relock label", command=record)

        if self.state == TaskState.TASK_CONFIRMED:
            self.state = TaskState.SEARCH_GONG
            return self._result(previous, "task stored, search gong")

        if self.state == TaskState.SEARCH_GONG:
            probe = self._retry_wall_probe_step(previous, data)
            if probe is not None:
                return probe
            sibling_reposition = self._sibling_reposition_step(previous, data)
            if sibling_reposition is not None:
                return sibling_reposition
            if self.context.pending_qr_reject_turn_command:
                command = self.context.pending_qr_reject_turn_command
                self.context.pending_qr_reject_turn_command = None
                self.context.gong_seen_frames = 0
                record = self.robot.send_text(command)
                self.motion.note_external_rotation(90.0, clockwise=(command == "s90"))
                self.context.schedule_extra_settle_ms(self.context.qr_mismatch_search_extra_settle_ms)
                return self._result(previous, "qr mismatch recovery: turn away after backoff", command=record)
            if self.context.pending_qr_reject_forward_ms > 0:
                reposition_ms = int(self.context.pending_qr_reject_forward_ms)
                self.context.pending_qr_reject_forward_ms = 0
                self.context.gong_seen_frames = 0
                motion = self.motion.commit_straight(
                    reposition_ms,
                    distance=data.distance,
                    reason=f"qr mismatch reposition: calibrated drive {reposition_ms}ms to a new vantage",
                )
                return self._result(previous, "qr mismatch recovery: reposition drive to new vantage", motion)
            release_mismatch_anchor = (
                self.context.qr_mismatch_follow_search_direction
                and self.context.gong_search_steps >= max(0, int(self.context.qr_mismatch_anchor_release_steps))
            )
            search_detections = _detections_for_gong_search(
                data.detections,
                self.context,
                self.motion.config.center_deadband_px,
                ignore_excluded_anchors=release_mismatch_anchor,
            )
            if self.context.qr_confirmed:
                reacquire_detections = _detections_for_confirmed_gong_reacquire(data.detections, self.context)
                fine = decide_single_state(
                    SingleState.FINE_ALIGN,
                    reacquire_detections,
                    self.motion,
                    distance=data.distance,
                    attack_stop_area=self._attack_gong_stop_area(),
                    attack_stop_area_ratio=self._attack_gong_stop_area_ratio(),
                )
                if fine.selected_target == "gong":
                    self.context.gong_search_steps = 0
                    self.context.gong_seen_frames = 0
                    return self._handle_fine_align_decision(
                        previous,
                        reacquire_detections,
                        fine,
                        distance=data.distance,
                        reason_prefix="confirmed gong reacquired",
                    )
            if not _has_gong_search_target(search_detections) and self._search_limit_reached("gong"):
                self.context.last_error = "gong not found within bounded search"
                return self._fail_or_retry(previous, data.distance)
            if self.context.qr_confirmed and not _has_gong_search_target(search_detections):
                self.context.gong_seen_frames = 0
                self.context.gong_search_steps += 1
                motion = self._search_for_confirmed_gong(data.distance)
                return self._result(previous, "search confirmed gong toward last seen side", motion)
            if self.context.qr_mismatch_suppress_steps > 0:
                self.context.qr_mismatch_suppress_steps -= 1
                self.context.gong_seen_frames = 0
                if self.context.qr_mismatch_suppress_steps == 0:
                    self.context.gong_search_steps = 0
                direction = self.context.qr_mismatch_search_direction if self.context.qr_mismatch_search_direction in {"left", "right"} else "right"
                motion = self.motion.qr_mismatch_search_step(direction, distance=data.distance)
                self.context.schedule_extra_settle_ms(self.context.qr_mismatch_search_extra_settle_ms)
                return self._result(previous, "qr mismatch cooldown, keep searching away", motion)
            single = decide_single_state(SingleState.SEARCH_GONG, search_detections, self.motion, distance=data.distance)
            if single.selected_target == "gong":
                self.context.update_gong_candidate_anchor(_selected_gong_anchor(search_detections))
                self.context.gong_search_steps = 0
                self.context.gong_seen_frames += 1
                if self.context.gong_seen_frames >= max(1, self.context.gong_confirm_frames_required):
                    standoff = self._post_mismatch_standoff_restore(previous, search_detections, data)
                    if standoff is not None:
                        return standoff
                    self.context.gong_seen_frames = 0
                    self.context.gong_approach_steps = 0
                    self.context.gong_lost_frames = 0
                    self.state = TaskState.APPROACH_GONG
                    return self._result(previous, "search gong", single.motion)
                record = self.robot.stop()
                return self._result(previous, "gong candidate, confirming detection", single.motion, command=record)
            if single.selected_target == "qrcode":
                self.context.update_gong_candidate_anchor(_selected_qrcode_or_gong_anchor(search_detections))
                self.context.gong_search_steps = 0
                self.context.gong_lost_frames = 0
                self.context.gong_seen_frames = 0
                self.state = _state_from_hint(single.next_hint, TaskState.SEARCH_GONG)
                return self._result(previous, "search gong", single.motion)
            self.context.gong_seen_frames = 0
            self.context.gong_search_steps += 1
            if self._stale_gong_candidate_reached():
                self.context.clear_gong_candidate_anchor()
            if self.context.qr_mismatch_follow_search_direction:
                direction = (
                    self.context.qr_mismatch_search_direction
                    if self.context.qr_mismatch_search_direction in {"left", "right"}
                    else "right"
                )
                motion = self.motion.qr_mismatch_search_step(direction, distance=data.distance)
                self.context.schedule_extra_settle_ms(self.context.qr_mismatch_search_extra_settle_ms)
                return self._result(previous, "qr mismatch follow-through search direction", motion)
            return self._result(previous, "search gong", single.motion)

        if self.state == TaskState.APPROACH_GONG:
            locked_detections = _detections_for_candidate_gong(data.detections, self.context)
            has_target_now = _has_gong_search_target(locked_detections)
            hold = self._gong_reacquire_hold(previous, has_target_now, "approach gong")
            if hold is not None:
                return hold
            single = decide_single_state(SingleState.APPROACH_GONG, locked_detections, self.motion, distance=data.distance)
            if single.selected_target in {"gong", "qrcode"}:
                self.context.gong_lost_frames = 0
                self.context.gong_reacquire_seen_frames = 0
                self.context.update_gong_candidate_anchor(
                    _selected_qrcode_or_gong_anchor(locked_detections, prefer=single.selected_target)
                )
            else:
                if self.context.gong_lost_frames == 0:
                    self.motion.note_gong_target_lost()
                self.context.gong_lost_frames += 1
                self.context.gong_reacquire_seen_frames = 0

            if single.selected_target is None and single.next_hint == "search_gong":
                if self.context.gong_lost_frames <= self.context.max_target_lost_frames:
                    self.context.gong_approach_steps += 1
                    if self._approach_limit_reached("gong"):
                        self.context.last_error = "gong approach exceeded bounded steps"
                        return self._fail_or_retry(previous, data.distance)
                    self.state = TaskState.APPROACH_GONG
                    record = self.robot.stop()
                    return self._result(previous, "approach gong target temporarily lost, hold", command=record)
                self.context.gong_approach_steps = 0
                self.context.clear_gong_candidate_anchor()
                self.state = TaskState.SEARCH_GONG
                return self._result(previous, "gong target lost, resume search", single.motion)

            if single.next_hint == "approach_gong":
                if _counts_for_gong_step(single.motion):
                    self.context.gong_approach_steps += 1
                    if self._approach_limit_reached("gong"):
                        self.context.last_error = "gong approach exceeded bounded steps"
                        return self._fail_or_retry(previous, data.distance)
            else:
                self.context.gong_approach_steps = 0
            self.state = _state_from_hint(single.next_hint, TaskState.APPROACH_GONG)
            return self._result(previous, "approach gong", single.motion)

        if self.state == TaskState.SCAN_QR:
            if data.qr_result is not None and data.qr_result.raw_text == QR_RETRY_EXHAUSTED:
                backoff = self._qr_too_close_backoff(previous, data)
                if backoff is not None:
                    return backoff
                if self._qr_view_recovery_limit_reached():
                    self.context.last_error = "qr view recovery exceeded bounded steps"
                    return self._fail_or_retry(previous, data.distance)
                self.state = TaskState.SCAN_QR
                motion = self._qr_view_recovery_motion(data)
                return self._result(previous, "qr retry exhausted, adjust qr viewing angle", motion)
            if data.qr_result is None or not data.qr_result.matched or data.qr_result.gong_id is None:
                backoff = self._qr_too_close_backoff(previous, data)
                if backoff is not None:
                    return backoff
                if self._qr_view_recovery_limit_reached():
                    self.context.last_error = "qr view recovery exceeded bounded steps"
                    return self._fail_or_retry(previous, data.distance)
                self.state = TaskState.SCAN_QR
                motion = self._qr_view_recovery_motion(data)
                return self._result(previous, "qr not decoded, adjust qr viewing angle", motion)
            self.context.qr_too_close_backoffs = 0
            # Prefer the candidate anchor: it is the gong the robot actually
            # approached and scanned. Guessing "largest gong in frame" first
            # mislabels the SIBLING as the rejected one whenever two gongs
            # share the frame (same-side gongs), poisoning the exclusion
            # memory and the sibling switch.
            qr_anchor = self.context.gong_candidate_anchor or _confirmed_gong_anchor(data.detections)
            if self.context.confirm_qr(data.qr_result.gong_id, qr_anchor):
                self._update_qr_metric_distance(data.qr_result)
                self.context.attack_stable_frames = 0
                locked_detections = _detections_for_confirmed_gong(data.detections, self.context)
                blind = self._maybe_blind_commit(previous, data, locked_detections)
                if blind is not None:
                    return blind
                fine = decide_single_state(
                    SingleState.FINE_ALIGN,
                    locked_detections,
                    self.motion,
                    distance=data.distance,
                    attack_stop_area=self._attack_gong_stop_area(),
                    attack_stop_area_ratio=self._attack_gong_stop_area_ratio(),
                )
                if fine.selected_target == "gong":
                    return self._handle_fine_align_decision(
                        previous,
                        locked_detections,
                        fine,
                        distance=data.distance,
                        reason_prefix="qr matched target, immediate fine align",
                    )
                self.state = TaskState.FINE_ALIGN
                return self._result(previous, "qr matched target")
            sibling = self._switch_to_sibling_gong(previous, data, rejected_anchor=qr_anchor)
            if sibling is not None:
                return sibling
            self.state = TaskState.SEARCH_GONG
            record = self._reject_current_gong_and_turn_away(data, anchor_override=qr_anchor)
            return self._result(previous, "qr mismatch, exclude gong and turn away", command=record)

        if self.state == TaskState.FINE_ALIGN:
            locked_detections, anchor_reseated = _detections_for_confirmed_gong_with_reseat(
                data.detections, self.context
            )
            has_gong_now = any(det.cls == "gong" for det in locked_detections)
            hold = self._gong_reacquire_hold(previous, has_gong_now, "fine align")
            if hold is not None:
                return hold
            blind = self._maybe_blind_commit(previous, data, locked_detections)
            if blind is not None:
                return blind
            single = decide_single_state(
                SingleState.FINE_ALIGN,
                locked_detections,
                self.motion,
                distance=data.distance,
                attack_stop_area=self._attack_gong_stop_area(),
                attack_stop_area_ratio=self._attack_gong_stop_area_ratio(),
            )
            return self._handle_fine_align_decision(
                previous,
                locked_detections,
                single,
                distance=data.distance,
                reason_prefix=(
                    "fine align (anchor re-seated after frame sweep)"
                    if anchor_reseated
                    else "fine align"
                ),
            )

        if self.state == TaskState.EXECUTE_ATTACK:
            if not self.context.ready_to_attack:
                self.context.last_error = "attack rejected before task and qr confirmation"
                return self._fail_or_retry(previous, data.distance)
            self.context.attack_attempts += 1
            record = self.robot.attack(self.context.action_command or self.context.action_key or "")
            self.context.hit_judge_wait_remaining = max(0, self.context.hit_judge_delay_frames)
            self.context.hit_judge_none_frames = 0
            self.state = TaskState.HIT_JUDGE
            return self._result(previous, "attack command issued, waiting hit judgement", command=record)

        if self.state == TaskState.HIT_JUDGE:
            if self.context.hit_judge_wait_remaining > 0:
                self.context.hit_judge_wait_remaining -= 1
                return self._result(previous, "waiting for attack motion before hit judgement")
            if data.hit is True:
                self._enter_mission_success()
                record = self.robot.stop()
                return self._result(previous, "hit confirmed", command=record)
            terminal_on_complete = bool(self.context.attack_complete_is_terminal)
            if data.hit is False:
                self.context.hit_judge_none_frames = 0
                if self.context.attack_attempts >= self.context.max_attack_attempts:
                    if terminal_on_complete:
                        # Only two gongs exist and the wrong one was already
                        # excluded by QR: the attack was executed on the
                        # confirmed target. A conservative visual hit judge
                        # must not send the mission back to gong search.
                        self._enter_mission_success()
                        record = self.robot.stop()
                        return self._result(
                            previous,
                            "attack attempts exhausted on confirmed gong, mission complete",
                            command=record,
                        )
                    self.context.last_error = "max attack attempts reached"
                    return self._fail_or_retry(previous, data.distance)
                self.state = TaskState.RETRY_ADJUST
                return self._result(previous, "hit failed, retry adjust")
            # hit is None: the judge produced no verdict (e.g. the
            # before-attack frame was never captured). The old behavior
            # waited forever; bound the wait and treat a silent judge as
            # mission-complete when the terminal semantics are enabled.
            self.context.hit_judge_none_frames += 1
            timeout = max(1, int(self.context.hit_judge_timeout_frames))
            if terminal_on_complete and self.context.hit_judge_none_frames >= timeout:
                self._enter_mission_success()
                record = self.robot.stop()
                return self._result(
                    previous,
                    "hit judgement unavailable after attack, mission complete",
                    command=record,
                )
            return self._result(previous, "waiting hit judgement")

        if self.state == TaskState.RETRY_ADJUST:
            record = self.motion.bounded_backward(200, guaranteed_clear=True)
            self.state = TaskState.FINE_ALIGN
            return self._result(previous, "retry adjust backward", command=record)

        if self.state == TaskState.SUCCESS:
            record = self.robot.stop()
            return self._result(previous, "success hold stop", command=record)

        if self.state in {TaskState.ERROR, TaskState.SAFE_STOP}:
            record = self.robot.stop()
            return self._result(previous, "safe stop", command=record)

        raise ValueError(f"unsupported state: {self.state}")

    def _result(
        self,
        previous: TaskState,
        reason: str,
        motion: MotionDecision | None = None,
        command: CommandRecord | None = None,
    ) -> StateStepResult:
        issued_command = command.command if command else motion.command if motion else None
        self.context.note_command(issued_command)
        return StateStepResult(
            previous_state=previous,
            state=self.state,
            reason=reason,
            motion=motion,
            command=issued_command,
            context_snapshot={
                "target_gong_id": self.context.target_gong_id,
                "action_key": self.context.action_key,
                "action_command": self.context.action_command,
                "voice_command_sent": self.context.voice_command_sent,
                "qr_confirmed": self.context.qr_confirmed,
                "confirmed_gong_id": self.context.confirmed_gong_id,
                "gong_candidate_anchor": self.context.gong_candidate_anchor,
                "confirmed_gong_anchor": self.context.confirmed_gong_anchor,
                "excluded_gong_ids": sorted(self.context.excluded_gong_ids),
                "excluded_gong_anchors": self.context.excluded_gong_anchors,
                "attack_attempts": self.context.attack_attempts,
                "hit_judge_wait_remaining": self.context.hit_judge_wait_remaining,
                "pillar_search_steps": self.context.pillar_search_steps,
                "gong_search_steps": self.context.gong_search_steps,
                "label_orbit_steps": self.context.label_orbit_steps,
                "label_orbit_recoveries": self.context.label_orbit_recoveries,
                "label_orbit_clockwise": self.context.label_orbit_clockwise,
                "label_ready_frames": self.context.label_ready_frames,
                "label_visible_streak": self.context.label_visible_streak,
                "label_last_visible_streak": self.context.label_last_visible_streak,
                "ocr_failures": self.context.ocr_failures,
                "ocr_angle_recoveries": self.context.ocr_angle_recoveries,
                "ocr_recovery_orbit_remaining": self.context.ocr_recovery_orbit_remaining,
                "pillar_approach_steps": self.context.pillar_approach_steps,
                "gong_approach_steps": self.context.gong_approach_steps,
                "pillar_lost_frames": self.context.pillar_lost_frames,
                "gong_lost_frames": self.context.gong_lost_frames,
                "label_lost_frames": self.context.label_lost_frames,
                "pillar_last_offset_px": self.context.pillar_last_offset_px,
                "gong_last_offset_px": self.context.gong_last_offset_px,
                "pillar_seen_frames": self.context.pillar_seen_frames,
                "gong_seen_frames": self.context.gong_seen_frames,
                "attack_stable_frames": self.context.attack_stable_frames,
                "qr_mismatch_suppress_steps": self.context.qr_mismatch_suppress_steps,
                "qr_mismatch_search_direction": self.context.qr_mismatch_search_direction,
                "qr_mismatch_follow_search_direction": self.context.qr_mismatch_follow_search_direction,
                "pending_qr_reject_turn_command": self.context.pending_qr_reject_turn_command,
                "qr_view_recovery_steps": self.context.qr_view_recovery_steps,
                "qr_view_clockwise": self.context.qr_view_clockwise,
                "estimated_heading_deg": round(self.context.estimated_heading_deg, 2),
                "wrong_gong_headings": [round(h, 1) for h, _step in self.context.wrong_gong_headings],
                "gong_reacquire_seen_frames": self.context.gong_reacquire_seen_frames,
                "last_qr_distance_mm": self.context.last_qr_distance_mm,
                "blind_commit_done": self.context.blind_commit_done,
                "forward_guard_trips": self.context.forward_guard_trips,
                "last_forward_guard_reason": self.context.last_forward_guard_reason,
                "max_target_lost_frames": self.context.max_target_lost_frames,
                "last_error": self.context.last_error,
            },
        )

    def _handle_fine_align_decision(
        self,
        previous: TaskState,
        locked_detections: Sequence[Detection],
        single,
        distance: DistanceObservation | None = None,
        reason_prefix: str = "fine align",
    ) -> StateStepResult:
        if single.selected_target == "gong":
            self.context.gong_lost_frames = 0
            self.context.gong_reacquire_seen_frames = 0
            self.context.gong_last_offset_px = single.motion.offset_px
            anchor = _selected_gong_anchor(locked_detections)
            self.context.update_confirmed_gong_anchor(anchor)
            self.context.update_gong_candidate_anchor(anchor)
        else:
            if self.context.gong_lost_frames == 0:
                self.motion.note_gong_target_lost()
            self.context.gong_lost_frames += 1
            self.context.gong_reacquire_seen_frames = 0
            self.context.attack_stable_frames = 0

        if single.selected_target is None and single.next_hint == "search_gong":
            if self.context.gong_lost_frames <= self.context.max_target_lost_frames:
                self.context.gong_approach_steps += 1
                if self._approach_limit_reached("gong"):
                    self.context.last_error = "gong fine alignment exceeded bounded steps"
                    return self._fail_or_retry(previous, distance)
                self.state = TaskState.FINE_ALIGN
                hold_frames = max(0, int(self.context.fine_align_lost_hold_frames))
                if (
                    self.context.fine_align_lost_probe_enabled
                    and self.context.gong_lost_frames > hold_frames
                ):
                    # The first holds let a laggy camera pipeline deliver a
                    # fresh frame (the cheapest recovery when frames are
                    # stale). If the target is STILL gone after that, it
                    # exited the frame on the side of the last observed
                    # offset -- one short bounded turn toward that side
                    # re-frames it, instead of holding until the lost budget
                    # dumps us all the way back to search-with-spins.
                    motion = self.motion.nudge_turn_toward_side(
                        float(self.context.gong_last_offset_px or 0.0),
                        "fine align target lost, bounded reacquire turn toward last seen side",
                    )
                    return self._result(previous, motion.reason, motion)
                record = self.robot.stop()
                return self._result(previous, "fine align target temporarily lost, hold", command=record)
            self.context.gong_approach_steps = 0
            self.context.gong_seen_frames = 0
            self.state = TaskState.SEARCH_GONG
            if self.context.qr_confirmed:
                motion = self._search_for_confirmed_gong(distance)
                return self._result(previous, "confirmed gong target lost, resume search with confirmation", motion)
            self.context.clear_gong_confirmation()
            return self._result(previous, "gong target lost, resume search", single.motion)

        if single.next_hint == "execute_attack":
            self.context.attack_stable_frames += 1
            if self.context.attack_stable_frames < max(1, self.context.attack_stable_frames_required):
                self.state = TaskState.FINE_ALIGN
                return self._result(previous, "attack gate: waiting for stable aligned frames", single.motion)
            self.context.attack_stable_frames = 0
            self.context.gong_approach_steps = 0
            self.state = TaskState.EXECUTE_ATTACK
            return self._result(previous, reason_prefix, single.motion)

        self.context.attack_stable_frames = 0
        if single.next_hint == "fine_align":
            if _is_forward_gate_wait(single.motion) or _is_gong_commit_gate_wait(single.motion):
                self.state = TaskState.FINE_ALIGN
                return self._result(previous, f"{reason_prefix} forward gate wait", single.motion)
            if _counts_for_gong_step(single.motion):
                self.context.gong_approach_steps += 1
                if self._approach_limit_reached("gong"):
                    self.context.last_error = "gong fine alignment exceeded bounded steps"
                    return self._fail_or_retry(previous, distance)
        else:
            self.context.gong_approach_steps = 0
        self.state = _state_from_hint(single.next_hint, TaskState.FINE_ALIGN)
        return self._result(previous, reason_prefix, single.motion)

    def _gong_reacquire_hold(
        self,
        previous: TaskState,
        has_target_now: bool,
        phase_name: str,
    ) -> StateStepResult | None:
        """After the gong was lost, require consecutive sightings before any
        motion resumes. A single-frame ghost may not drive the chassis."""
        if not has_target_now or self.context.gong_lost_frames <= 0:
            return None
        if self.context.gong_lost_frames <= max(0, int(self.context.gong_reacquire_after_lost_frames)):
            # Brief flicker: resume tracking without the confirmation hold.
            self.context.gong_lost_frames = 0
            self.context.gong_reacquire_seen_frames = 0
            return None
        self.context.gong_reacquire_seen_frames += 1
        required = max(1, int(self.context.gong_reacquire_confirm_frames))
        if self.context.gong_reacquire_seen_frames >= required:
            self.context.gong_lost_frames = 0
            self.context.gong_reacquire_seen_frames = 0
            return None
        record = self.robot.stop()
        return self._result(
            previous,
            f"{phase_name}: target reacquired, confirming before motion "
            f"({self.context.gong_reacquire_seen_frames}/{required})",
            command=record,
        )

    def _update_qr_metric_distance(self, qr_result) -> None:
        distance_mm = _qr_metric_distance_mm(
            qr_result,
            self.motion.config.camera_focal_length_px,
            self.motion.config.qr_code_side_mm,
        )
        if distance_mm is not None:
            self.context.last_qr_distance_mm = float(distance_mm)
            self.context.last_qr_distance_step = self.context.step_index

    def _maybe_blind_commit(
        self,
        previous: TaskState,
        data: StateStepInput,
        locked_detections: Sequence[Detection],
    ) -> StateStepResult | None:
        """Final short-range commit from a QR-metric distance.

        The last centimeters are where the camera is least useful (huge
        reflective bbox, focus hunting), while the QR side length gives a
        metric distance and the straight profile is calibrated. When both
        calibrations exist, drive the remaining distance open-loop once and
        go straight to the attack. Disabled automatically while the focal
        length or QR side length is uncalibrated (zero)."""
        config = self.motion.config
        if not config.gong_blind_commit_enabled:
            return None
        if config.camera_focal_length_px <= 0 or config.qr_code_side_mm <= 0:
            return None
        if not self.context.qr_confirmed or self.context.blind_commit_done:
            return None
        if self.context.last_qr_distance_mm is None or self.context.last_qr_distance_step is None:
            return None
        if self.context.step_index - self.context.last_qr_distance_step > max(1, self.context.qr_distance_max_age_steps):
            return None
        distance_mm = float(self.context.last_qr_distance_mm)
        if distance_mm > max(100.0, float(config.gong_blind_commit_max_distance_mm)):
            return None
        gong = _pick_largest(locked_detections, "gong") or _pick_largest(locked_detections, "qrcode")
        if gong is None:
            return None
        offset = gong.center[0] - (gong.frame_w / 2.0)
        deadband = max(8.0, float(config.gong_align_deadband_px))
        if abs(offset) > deadband:
            return None
        standoff_mm = self._attack_standoff_mm()
        speed_mm_per_s = max(50.0, float(config.calibrated_forward_mm_per_s))
        commit_ms = int(round(max(0.0, distance_mm - standoff_mm) / speed_mm_per_s * 1000.0))
        self.context.blind_commit_done = True
        if commit_ms < max(50, int(config.blind_commit_min_ms)):
            # Already inside attack range: no drive needed.
            self.state = TaskState.EXECUTE_ATTACK
            record = self.robot.stop()
            return self._result(previous, "blind commit skipped: already within attack standoff", command=record)
        commit_ms = min(commit_ms, max(200, int(config.blind_commit_max_ms)))
        motion = self.motion.commit_straight(
            commit_ms,
            distance=data.distance,
            reason=f"blind commit {commit_ms}ms from qr distance {distance_mm:.0f}mm",
            ignore_wall_soft=True,
        )
        self.state = TaskState.EXECUTE_ATTACK
        return self._result(previous, "qr distance blind commit, then attack", motion)

    def _attack_standoff_mm(self) -> float:
        action = (self.context.action_command or self.context.action_key or "").lower()
        if action in {"cj", "thrust"}:
            return max(0.0, float(self.motion.config.attack_standoff_thrust_mm))
        return max(0.0, float(self.motion.config.attack_standoff_chop_mm))

    def _pillar_orbit_entry_reached(
        self,
        motion: MotionDecision,
        distance: DistanceObservation | None,
    ) -> bool:
        if motion.target_cls not in {"pillar", "label"}:
            return False
        if _motion_target_reached(motion):
            return True
        if motion.action != MotionAction.ERROR:
            return False
        if "forward progress did not increase target area" not in motion.reason:
            return False

        pillar_cm = distance.pillar_distance_cm if distance is not None else None
        if pillar_cm is not None and pillar_cm <= max(
            float(self.motion.config.pillar_stop_distance_cm),
            float(self.motion.config.pillar_standoff_max_cm),
        ):
            return True

        if motion.area is None:
            return False
        stop_area = (
            float(self.motion.config.pillar_stop_area)
            if motion.target_cls == "pillar"
            else float(self.motion.config.label_fallback_stop_area)
        )
        return float(motion.area) >= stop_area

    def _audit_forward_guard(self, data: StateStepInput, result: StateStepResult) -> None:
        """Log-only invariant: forward motion in a gong phase must be backed
        by a qualifying gong/qrcode detection in the very frame that produced
        it. The structural fixes should keep this counter at zero; any trip
        in the runtime log means a code path regressed."""
        gong_states = {
            TaskState.SEARCH_GONG,
            TaskState.APPROACH_GONG,
            TaskState.SCAN_QR,
            TaskState.FINE_ALIGN,
        }
        if result.previous_state not in gong_states and result.state not in gong_states:
            return
        if not _is_forward_type_command(result.command):
            return
        qualifying = any(
            det.cls in {"gong", "qrcode"} and _passes_gong_conf_gate(det, self.context)
            for det in data.detections
        )
        if qualifying:
            return
        self.context.forward_guard_trips += 1
        self.context.last_forward_guard_reason = (
            f"step {self.context.step_index}: forward command {result.command!r} "
            f"in {result.previous_state.value}->{result.state.value} without current-frame gong/qrcode"
        )

    def _search_for_confirmed_gong(self, distance: DistanceObservation | None = None) -> MotionDecision:
        direction = _search_direction_from_offset(
            self.context.gong_last_offset_px,
            self.motion.config.center_deadband_px,
            default="right",
        )
        return self.motion.search_step(direction, distance=distance)

    def _switch_to_sibling_gong(
        self,
        previous: TaskState,
        data: StateStepInput,
        rejected_anchor: tuple[float, float] | None,
    ) -> StateStepResult | None:
        """On QR mismatch, if ANOTHER gong is visible in the very same frame,
        bind it as the new candidate immediately instead of backing off and
        turning away.

        This is the same-side-gongs case: both gongs sit on one wall with a
        small angular separation, so bearing-sector memory cannot tell them
        apart and the turn-away + full re-search used to end in an endless
        reject/re-lock spin. Pixel separation inside one frame is the one
        signal that reliably distinguishes them - use it while it exists."""
        if rejected_anchor is None:
            return None
        min_separation = max(80.0, float(self.context.gong_exclusion_radius_px) * 0.45)
        best: Detection | None = None
        best_distance = 0.0
        for det in data.detections:
            if det.cls != "gong" or not _passes_gong_conf_gate(det, self.context):
                continue
            dx = det.center[0] - rejected_anchor[0]
            dy = det.center[1] - rejected_anchor[1]
            separation = (dx * dx + dy * dy) ** 0.5
            if separation < min_separation:
                continue
            if _near_excluded_anchor(det, self.context):
                continue
            if separation > best_distance:
                best = det
                best_distance = separation
        if best is None:
            return None
        # Record the rejection memory as usual, but keep the search bound to
        # the sibling: fresh pixel anchor, no cooldown, no turn-away.
        self.context.exclude_gong_anchor(rejected_anchor)
        self.context.update_gong_candidate_anchor(best.center)
        self.context.qr_mismatch_suppress_steps = 0
        self.context.pending_qr_reject_turn_command = None
        self.context.pending_qr_reject_forward_ms = 0
        self.context.post_mismatch_standoff_pending = False
        self.context.gong_seen_frames = max(0, self.context.gong_confirm_frames_required - 1)
        self.context.gong_lost_frames = 0
        self.context.gong_approach_steps = 0
        self.context.sector_starved_steps = 0
        self.state = TaskState.SEARCH_GONG
        offset = best.center[0] - (best.frame_w / 2.0)
        self.context.gong_last_offset_px = offset
        # Same-wall geometry: the robot stands at QR-scan range (~30-40 cm)
        # in front of the REJECTED gong. Turning toward the sibling and
        # driving forward from here approaches almost parallel to the wall,
        # clips the wall, and arrives at a QR incidence that in-place
        # rotation can never fix (board symptom 2026-07-07). Schedule a
        # bounded frontal reposition instead: back off the wall, then strafe
        # (still facing the wall) until the sibling is centered, and only
        # then run the normal straight-on approach.
        wall_cm = data.distance.wall_distance_cm if data.distance is not None else None
        min_standoff = max(0.0, float(self.context.sibling_switch_min_standoff_cm))
        backoff_ms = max(0, int(self.context.sibling_switch_backoff_ms))
        if wall_cm is not None and float(wall_cm) >= min_standoff:
            backoff_ms = 0
        self.context.pending_sibling_backoff_ms = backoff_ms
        self.context.pending_sibling_strafe_steps = max(
            0, int(self.context.sibling_switch_strafe_max_steps)
        )
        self.context.sibling_strafe_direction = "right" if offset >= 0 else "left"
        reason_prefix = (
            f"qr mismatch: sibling gong visible {best_distance:.0f}px away, "
        )
        reposition = self._sibling_reposition_step(previous, data, reason_prefix=reason_prefix)
        if reposition is not None:
            return reposition
        # Already far enough from the wall AND the sibling is already close
        # to the frame center: keep the legacy direct switch.
        motion = self.motion.align_to_center(best)
        return self._result(
            previous,
            f"qr mismatch: sibling gong visible {best_distance:.0f}px away, switch candidate directly",
            motion,
        )

    def _post_mismatch_standoff_restore(
        self,
        previous: TaskState,
        search_detections: Sequence[Detection],
        data: StateStepInput,
    ) -> StateStepResult | None:
        """One bounded backward before approaching a gong re-locked right
        after a QR-mismatch turn-away, when the robot is still inside the
        gong-wall band.

        Same-wall sibling gongs: after the bw + 90 deg turn the sibling is
        typically re-found from a pose whose straight-line approach runs
        almost parallel to the wall; the board robot clipped the wall and
        ended at an undecodable oblique QR view (2026-07-07). Restoring
        standoff first flattens the approach angle and gives the SCAN_QR
        view recovery room to work. Fires at most once per reject, and only
        when the front wall reads close/unknown AND the re-found gong is
        already looming large (a small/far gong means the approach has
        plenty of room to align)."""
        ctx = self.context
        if not ctx.post_mismatch_standoff_pending:
            return None
        if ctx.qr_confirmed:
            # Confirmed-gong reacquire near the wall is normal attack-range
            # behavior; the restore is only for post-reject re-locks.
            ctx.post_mismatch_standoff_pending = False
            return None
        ctx.post_mismatch_standoff_pending = False
        backoff_ms = max(0, int(ctx.sibling_switch_backoff_ms))
        if backoff_ms <= 0:
            return None
        wall_cm = data.distance.wall_distance_cm if data.distance is not None else None
        min_standoff = max(0.0, float(ctx.sibling_switch_min_standoff_cm))
        if wall_cm is not None and float(wall_cm) >= min_standoff:
            return None
        gong = _pick_largest(search_detections, "gong")
        if gong is None:
            return None
        min_height_ratio = max(0.0, float(ctx.post_mismatch_standoff_min_gong_height_ratio))
        if wall_cm is None:
            # No wall estimate: only a near-filling gong proves the robot is
            # actually inside the wall band; distant re-locks must not pay
            # a blind backward.
            min_height_ratio = max(
                min_height_ratio,
                float(ctx.post_mismatch_standoff_unknown_wall_gong_height_ratio),
            )
        if gong.height < min_height_ratio * float(gong.frame_h):
            return None
        # Keep the lock pre-credited: the candidate anchor stays bound and
        # the next sighting transitions to APPROACH_GONG as usual.
        ctx.gong_seen_frames = max(0, ctx.gong_confirm_frames_required - 1)
        record = self.motion.bounded_backward(backoff_ms)
        return self._result(
            previous,
            "post-mismatch standoff restore: back off gong wall before approaching re-locked gong",
            command=record,
        )

    def _sibling_reposition_step(
        self,
        previous: TaskState,
        data: StateStepInput,
        reason_prefix: str = "",
    ) -> StateStepResult | None:
        """Bounded frontal reposition after a same-wall sibling switch.

        Phase 1: one bounded backward off the gong wall (rear clearance is
        geometrically guaranteed -- the robot just scanned a QR nose-close to
        the gong wall of a 250 cm field). Phase 2: wall-facing strafe steps
        until the sibling gong is roughly centered, so the follow-up approach
        and QR scan are frontal instead of wall-parallel. Returns None when
        nothing is pending or the reposition is complete/aborted, letting the
        normal SEARCH_GONG lock take over in the same frame."""
        ctx = self.context
        if ctx.pending_sibling_backoff_ms <= 0 and ctx.pending_sibling_strafe_steps <= 0:
            return None
        locked = _detections_for_candidate_gong(data.detections, ctx)
        target = _pick_largest(locked, "gong") or _pick_largest(locked, "qrcode")
        if target is not None:
            ctx.update_gong_candidate_anchor(target.center)
            ctx.gong_last_offset_px = target.center[0] - (target.frame_w / 2.0)
        if ctx.pending_sibling_backoff_ms > 0:
            step_ms = int(ctx.pending_sibling_backoff_ms)
            ctx.pending_sibling_backoff_ms = 0
            record = self.motion.bounded_backward(step_ms, guaranteed_clear=True)
            return self._result(
                previous,
                f"{reason_prefix}sibling reposition: back off gong wall {step_ms}ms before frontal approach",
                command=record,
            )
        if target is None:
            # Sibling dropped out mid-reposition: abort the strafe plan and
            # let the normal bounded search take over (no blind strafing).
            ctx.pending_sibling_strafe_steps = 0
            ctx.sibling_strafe_direction = None
            return None
        offset = target.center[0] - (target.frame_w / 2.0)
        deadband = max(20.0, float(self.motion.config.center_deadband_px) * 1.5)
        if abs(offset) <= deadband:
            # Frontal enough: hand off to the normal lock/approach this frame.
            ctx.pending_sibling_strafe_steps = 0
            ctx.sibling_strafe_direction = None
            return None
        direction = "right" if offset > 0 else "left"
        ctx.sibling_strafe_direction = direction
        ctx.pending_sibling_strafe_steps -= 1
        if ctx.pending_sibling_strafe_steps <= 0:
            ctx.sibling_strafe_direction = None
        motion = self.motion.sibling_strafe_step(direction, distance=data.distance)
        if "wall" in motion.reason:
            # The primitive yielded to the wall guard; surface that instead
            # of mislabeling the escape as a strafe in the runtime log.
            return self._result(
                previous,
                f"{reason_prefix}sibling reposition: {motion.reason}",
                motion,
            )
        return self._result(
            previous,
            f"{reason_prefix}sibling reposition: strafe {direction} to face sibling gong head-on",
            motion,
        )

    def _note_repeat_reject(self, gong_id: int) -> int:
        if self.context.last_rejected_gong_id == gong_id:
            self.context.same_gong_reject_count += 1
        else:
            self.context.last_rejected_gong_id = gong_id
            self.context.same_gong_reject_count = 1
        return self.context.same_gong_reject_count

    def _reject_current_gong_and_turn_away(
        self,
        data: StateStepInput,
        anchor_override: tuple[float, float] | None = None,
    ) -> CommandRecord:
        anchor = anchor_override or _confirmed_gong_anchor(data.detections) or self.context.gong_candidate_anchor
        self.context.exclude_gong_anchor(anchor)
        self.context.clear_gong_candidate_anchor()
        if (
            self.context.qr_mismatch_follow_search_direction
            and self.context.qr_mismatch_search_direction in {"left", "right"}
        ):
            direction = self.context.qr_mismatch_search_direction
            turn_command = "s90" if direction == "right" else "n90"
        else:
            turn_command = self._qr_mismatch_turn_command(anchor, data.detections)
            direction = "right" if turn_command == "s90" else "left"
        self.context.qr_mismatch_search_direction = direction
        self.context.qr_mismatch_follow_search_direction = True
        repeats = 0
        if self.context.confirmed_gong_id is not None:
            repeats = self._note_repeat_reject(int(self.context.confirmed_gong_id)) - 1
        self.context.qr_mismatch_suppress_steps = max(
            1,
            self.context.qr_mismatch_search_steps,
            self._qr_mismatch_suppress_steps_for_detections(data.detections),
        ) * (1 + min(2, max(0, repeats)))
        self.context.gong_seen_frames = 0
        self.context.gong_lost_frames = 0
        self.context.gong_approach_steps = 0
        self.context.pending_qr_reject_turn_command = turn_command
        # Arm the post-mismatch standoff restore: if the NEXT gong candidate
        # is re-locked while the robot is still near the gong wall (typical
        # for same-wall sibling gongs after a 90 deg turn-away), one bounded
        # backward runs before the approach so the drive toward the sibling
        # is not almost parallel to the wall (board symptom 2026-07-07).
        self.context.post_mismatch_standoff_pending = True
        # Same gong rejected repeatedly: a longer cooldown alone still relocks
        # the same wrong gong when the correct one is not visible from this
        # pose (board log boot_0c3b198d frames 175-243: a ~15-step
        # approach/scan/reject cycle at 30-40 cm wall). Schedule a real
        # relocation: backoff -> pending 90 deg turn -> calibrated straight
        # drive to a genuinely new vantage before searching again.
        reposition_ms = max(0, int(self.context.qr_reject_reposition_forward_ms))
        if (
            reposition_ms > 0
            and self.context.same_gong_reject_count >= max(1, int(self.context.qr_reject_reposition_after_rejects))
        ):
            self.context.pending_qr_reject_forward_ms = reposition_ms
        backoff_ms = max(300, int(self.motion.config.wall_escape_step_ms), int(self.motion.config.qr_mismatch_backoff_ms))
        return self.motion.bounded_backward(backoff_ms)

    def _qr_mismatch_turn_command(
        self,
        anchor: tuple[float, float] | None,
        detections: Sequence[Detection],
    ) -> str:
        if anchor is None:
            return "s90"
        frame_w = max([det.frame_w for det in detections], default=640)
        if anchor[0] < frame_w / 2.0:
            return "s90"
        return "n90"

    def _qr_mismatch_suppress_steps_for_detections(self, detections: Sequence[Detection]) -> int:
        base = max(1, self.context.qr_mismatch_search_steps)
        best_ratio = 0.0
        for det in detections:
            if det.cls not in {"gong", "qrcode"}:
                continue
            frame_area = max(1.0, float(det.frame_w * det.frame_h))
            best_ratio = max(best_ratio, det.area / frame_area)
        if best_ratio >= 0.12:
            return base + 4
        if best_ratio >= 0.06:
            return base + 2
        return base

    def _retry_wall_probe_step(self, previous: TaskState, data: StateStepInput) -> StateStepResult | None:
        """Mission-retry relocation based on fresh front-wall readings."""
        step = int(self.context.retry_probe_step)
        if step < 0:
            return None
        if step < 4:
            wall = data.distance.wall_distance_cm if data.distance is not None else None
            self.context.retry_probe_walls.append(-1.0 if wall is None else float(wall))
            self.context.retry_probe_step = step + 1
            if step == 3:
                walls = self.context.retry_probe_walls
                best = max(range(4), key=lambda i: walls[i])
                if walls[best] <= 0:
                    self.context.retry_probe_step = -1
                    self.context.pending_qr_reject_forward_ms = 0
                    record = self.robot.stop()
                    return self._result(
                        previous, "retry relocation aborted: no wall readings", command=record
                    )
                self.context.retry_probe_extra_turns = best
                travel_cm = max(0.0, min(walls[best] - 60.0, 130.0))
                if travel_cm >= 30.0:
                    rate_cm_s = max(
                        1e-3, float(self.motion.config.calibrated_forward_mm_per_s) / 10.0
                    )
                    scaled_ms = int(round(travel_cm / rate_cm_s * 1000.0))
                    self.context.pending_qr_reject_forward_ms = max(
                        int(self.context.pending_qr_reject_forward_ms), scaled_ms
                    )
            self.context.gong_seen_frames = 0
            record = self.robot.send_text("s90")
            self.motion.note_external_rotation(90.0, clockwise=True)
            return self._result(
                previous,
                f"retry relocation: wall probe {step + 1}/4 (front={self.context.retry_probe_walls[-1]:.0f}cm)",
                command=record,
            )
        if self.context.retry_probe_extra_turns > 0:
            self.context.retry_probe_extra_turns -= 1
            self.context.gong_seen_frames = 0
            record = self.robot.send_text("s90")
            self.motion.note_external_rotation(90.0, clockwise=True)
            return self._result(
                previous, "retry relocation: turning to the farthest probed heading", command=record
            )
        self.context.retry_probe_step = -1
        return None

    def _enter_mission_success(self) -> None:
        """Terminal success: clear every pending recovery so nothing can pull
        the machine back into sibling reposition / reject turns / re-search
        after the mission is over."""
        c = self.context
        c.pending_qr_reject_turn_command = None
        c.pending_qr_reject_forward_ms = 0
        c.pending_sibling_backoff_ms = 0
        c.pending_sibling_strafe_steps = 0
        c.sibling_strafe_direction = None
        c.post_mismatch_standoff_pending = False
        c.qr_mismatch_suppress_steps = 0
        c.retry_probe_step = 0
        c.retry_probe_walls = []
        c.retry_probe_extra_turns = 0
        c.hit_judge_none_frames = 0
        self.state = TaskState.SUCCESS

    def _fail_or_retry(self, previous: TaskState, distance: DistanceObservation | None = None) -> StateStepResult:
        """Bounded mission-level recovery instead of a terminal ERROR.

        Cross-seed sweep evidence: the dominant failure mode is a bounded
        search/approach limit tripping once (e.g. a full-turn pillar search
        at an unlucky pose under heavy dropout) and permanently ending the
        mission. When retries remain: reset the exhausted counters, take one
        wall-checked calibrated reposition drive so the retry does not
        replay the exact failure from the exact pose, and re-enter the
        earliest state consistent with confirmed progress. Task knowledge
        (stored OCR task, QR confirmation) is never discarded."""
        reason = self.context.last_error or "bounded limit reached"
        max_retries = max(0, int(self.context.max_mission_retries))
        if self.context.mission_retries_used >= max_retries:
            self.state = TaskState.ERROR
            record = self.robot.stop()
            return self._result(previous, reason, command=record)
        self.context.mission_retries_used += 1
        self._reset_bounded_counters()
        self.state = TaskState.SEARCH_GONG if self.context.task_confirmed else TaskState.SEARCH_PILLAR
        note = (
            f"mission retry {self.context.mission_retries_used}/{max_retries} "
            f"after '{reason}': reposition then re-search"
        )
        reposition_ms = max(0, int(self.context.mission_retry_reposition_forward_ms))
        gong_phase = previous in {
            TaskState.SEARCH_GONG,
            TaskState.APPROACH_GONG,
            TaskState.SCAN_QR,
            TaskState.FINE_ALIGN,
            TaskState.EXECUTE_ATTACK,
            TaskState.HIT_JUDGE,
        }
        if reposition_ms > 0 and gong_phase:
            self.context.retry_probe_step = 0
            self.context.retry_probe_walls = []
            self.context.retry_probe_extra_turns = 0
            self.context.pending_qr_reject_forward_ms = reposition_ms
            record = self.motion.bounded_backward(reposition_ms, guaranteed_clear=True)
            return self._result(
                previous,
                f"{note} (backward, then wall-probe relocation into open field)",
                command=record,
            )
        if reposition_ms > 0:
            motion = self.motion.commit_straight(reposition_ms, distance=distance, reason=note)
            return self._result(previous, note, motion)
        record = self.robot.stop()
        return self._result(previous, note, command=record)

    def _reset_bounded_counters(self) -> None:
        c = self.context
        c.pillar_search_steps = 0
        c.gong_search_steps = 0
        c.pillar_approach_steps = 0
        c.gong_approach_steps = 0
        c.pillar_seen_frames = 0
        c.gong_seen_frames = 0
        c.pillar_lost_frames = 0
        c.gong_lost_frames = 0
        c.label_lost_frames = 0
        c.label_orbit_steps = 0
        c.label_orbit_total_steps = 0
        c.label_orbit_recoveries = 0
        c.label_gate_fail_streak = 0
        c.label_ready_frames = 0
        c.ocr_failures = 0
        c.ocr_angle_recoveries = 0
        c.ocr_recovery_orbit_remaining = 0
        c.attack_attempts = 0
        c.attack_stable_frames = 0
        c.qr_view_recovery_steps = 0
        c.qr_too_close_backoffs = 0
        c.qr_mismatch_suppress_steps = 0
        c.pending_qr_reject_turn_command = None
        c.pending_qr_reject_forward_ms = 0
        c.pending_sibling_backoff_ms = 0
        c.pending_sibling_strafe_steps = 0
        c.sibling_strafe_direction = None
        c.post_mismatch_standoff_pending = False
        c.sector_starved_steps = 0

    def _search_limit_reached(self, target: str) -> bool:
        if target == "pillar":
            limit = self.context.max_pillar_search_steps
            return limit > 0 and self.context.pillar_search_steps >= limit
        if target == "gong":
            limit = self.context.max_gong_search_steps
            return limit > 0 and self.context.gong_search_steps >= limit
        return False

    def _note_label_orbit_step(self) -> None:
        self.context.label_orbit_steps += 1
        self.context.label_orbit_total_steps += 1

    def _label_orbit_limit_reached(self) -> bool:
        if self.context.label_orbit_total_steps >= max(1, int(self.context.max_label_orbit_total_steps)):
            # Glimpse-proof bound: per-leg steps reset on every label
            # sighting, so a flickering label (yellow pillar) could circle
            # forever. The total counter only resets on recovery/confirm.
            return True
        limit = self.context.max_label_orbit_steps
        return limit > 0 and self.context.label_orbit_steps >= limit

    def _label_orbit_coarse_active(self) -> bool:
        threshold = max(0, int(self.motion.config.label_orbit_coarse_after_steps))
        return threshold > 0 and self.context.label_orbit_steps >= threshold

    def _ocr_limit_reached(self) -> bool:
        limit = self.context.max_ocr_failures
        return limit > 0 and self.context.ocr_failures >= limit

    def _ocr_angle_recovery_available(self) -> bool:
        limit = self.context.max_ocr_angle_recoveries
        return limit > 0 and self.context.ocr_angle_recoveries < limit

    def _approach_limit_reached(self, target: str) -> bool:
        if target == "pillar":
            limit = self.context.max_pillar_approach_steps
            return limit > 0 and self.context.pillar_approach_steps >= limit
        if target == "gong":
            limit = self.context.max_gong_approach_steps
            return limit > 0 and self.context.gong_approach_steps >= limit
        return False

    def _attack_gong_stop_area(self) -> float:
        action = (self.context.action_command or self.context.action_key or "").lower()
        if action in {"cj", "thrust"}:
            return max(float(self.motion.config.gong_stop_area), float(self.motion.config.thrust_gong_stop_area))
        return float(self.motion.config.gong_stop_area)

    def _attack_gong_stop_area_ratio(self) -> float | None:
        action = (self.context.action_command or self.context.action_key or "").lower()
        if action in {"cj", "thrust"} and self.motion.config.thrust_gong_stop_area_ratio > 0:
            return float(self.motion.config.thrust_gong_stop_area_ratio)
        if self.motion.config.gong_stop_area_ratio > 0:
            return float(self.motion.config.gong_stop_area_ratio)
        return None

    def _stale_gong_candidate_reached(self) -> bool:
        if self.context.gong_candidate_anchor is None:
            return False
        limit = max(3, self.context.min_target_confirm_frames + 1)
        return self.context.gong_search_steps >= limit

    def _ocr_view_recovery_motion(self, data: StateStepInput) -> MotionDecision:
        """Pick the recovery motion after an uncertain OCR read.

        Board symptom (2026-07-07 handoff, known risk #2): the old logic
        alternated the recovery direction on every second recovery
        regardless of the view, while the follow-up
        ``ocr_recovery_orbit_remaining`` coarse steps kept the established
        orbit direction. From a side view this produced the "wiggle around
        the side angle" oscillation: one step out, the next steps back,
        never escaping the side-view basin. The pre-OCR refine path was
        already fixed to be frontality-driven and direction-stable; this
        applies the same policy to the post-OCR-failure path.

        Direction and step size now derive from WHY the OCR failed, using
        the same calibrated frontality bands as
        ``_label_view_refinement_motion`` (frontal ~1.0, 60 deg ~0.24):

        - Side-view basin (strong oblique, or frontality < far gate): the
          failure is the viewing angle. Keep the established orbit
          direction and take the full calibrated orbit step; the caller's
          follow-up coarse steps stay active (they use the same direction)
          so the whole burst punches through the basin.
        - Mid band (far gate <= frontality < tilt gate): still an angle
          problem, but a full multi-step sweep would overshoot the frontal
          window. One refine step in the established direction; follow-up
          coarse steps are cancelled and the normal gate/refine loop takes
          over on the next frame.
        - Near-frontal (frontality >= tilt gate): the angle is fine and
          the failure is image quality (blur/contrast/lighting). A small
          alternating dither samples both sides of the frontal window
          without leaving it; follow-up coarse steps are cancelled, so the
          alternation can never fight a same-direction burst.
        - Frontality unknown: conservative same-direction refine step with
          no follow-up, so the recovery cannot oscillate.
        """
        config = self.motion.config
        label = _pick_highest_confidence(data.detections, "label", min_conf=config.label_min_conf)
        if label is not None:
            self.context.pillar_last_offset_px = label.center[0] - (label.frame_w / 2.0)

        frontality = _label_frontality_score(data.distance)
        far_gate = float(getattr(config, "label_refine_far_frontality", 0.0) or 0.0)
        tilt_gate = float(getattr(config, "label_refine_tilt_min_frontality", 0.0) or 0.0)
        refine_step_ms = max(60, int(config.label_refine_orbit_step_ms or config.orbit_step_ms // 2))

        recovery_clockwise = self.context.label_orbit_clockwise
        step_ms = refine_step_ms
        side_view_basin = _label_strong_oblique(data.distance) or (
            frontality is not None and far_gate > 0.0 and frontality < far_gate
        )
        if side_view_basin:
            # Full calibrated step in the established direction; keep the
            # scheduled follow-up coarse steps to escape the basin.
            step_ms = max(60, int(config.orbit_step_ms))
        else:
            # Outside the basin a multi-step coarse sweep overshoots the
            # frontal window; one bounded step per recovery is enough.
            self.context.ocr_recovery_orbit_remaining = 0
            near_frontal = frontality is not None and (tilt_gate <= 0.0 or frontality >= tilt_gate)
            if near_frontal and self.context.ocr_angle_recoveries % 2 == 0:
                # Image-quality failure at a good angle: dither around the
                # frontal window instead of walking away from it. This is
                # the only case that may reverse, and it never coexists
                # with follow-up same-direction steps.
                recovery_clockwise = not recovery_clockwise
        pillar = _pick_largest(data.detections, "pillar")
        if pillar is not None:
            return self.motion.orbit_around_pillar(
                pillar,
                clockwise=recovery_clockwise,
                distance=data.distance,
                refine=True,
                step_ms_override=step_ms,
            )
        return self.motion.blind_orbit_search(
            clockwise=recovery_clockwise,
            distance=data.distance,
            refine=True,
            step_ms_override=step_ms,
        )

    def _label_ready_for_ocr_now(
        self,
        label: Detection | None,
        distance: DistanceObservation | None,
    ) -> bool:
        return label is not None and self._label_ocr_gate_reason(label, distance) is None

    def _label_ocr_gate_reason(
        self,
        label: Detection,
        distance: DistanceObservation | None,
    ) -> str | None:
        reason = self._label_ocr_gate_reason_inner(label, distance)
        if reason is None:
            self.context.label_gate_fail_streak = 0
            return None
        if _label_strong_oblique(distance):
            self.context.label_gate_fail_streak = 0
            return reason
        # Anti-starvation: a low-contrast label (e.g. on the yellow pillar)
        # can keep the geometry/defer/tilt gates failing indefinitely while
        # the label itself stays visible. After enough consecutive gate
        # failures, attempt OCR anyway. Strong side views are excluded above:
        # forcing OCR there wastes time and can reverse away from the frontal
        # window.
        self.context.label_gate_fail_streak += 1
        force_after = max(1, int(self.context.label_gate_force_ocr_steps))
        if self.context.label_gate_fail_streak >= force_after:
            self.context.label_gate_fail_streak = 0
            return None
        return reason

    def _label_ocr_gate_reason_inner(
        self,
        label: Detection,
        distance: DistanceObservation | None,
    ) -> str | None:
        if not _label_crop_geometry_ready(label, self.motion.config.center_deadband_px):
            self.context.label_ready_frames = 0
            return "label visible but crop/view is not stable enough, continue orbit"

        self.context.label_ready_frames += 1
        defer = max(0, int(self.context.label_ocr_defer_frames))
        if self.context.label_ready_frames <= defer:
            return "label visible, defer OCR while seeking a more frontal view"

        if _label_strong_oblique(distance):
            return "label strongly oblique, continue orbit for frontal OCR"

        frontality = _label_frontality_score(distance)
        min_frontality = max(0.0, float(self.context.label_ocr_min_frontality_score))
        frontality_is_good = frontality is not None and frontality >= min_frontality
        if frontality is not None and not frontality_is_good:
            force_after = max(
                defer + 1,
                int(self.context.label_ocr_frontality_force_after_ready_frames),
            )
            if self.context.label_ready_frames < force_after:
                return f"label white frame not frontal enough ({frontality:.2f}), continue orbit for frontal OCR"

        tilt = _label_text_tilt_deg(distance)
        if tilt is None:
            if frontality_is_good:
                return None
            if frontality is None:
                return None
            no_tilt_defer = max(
                defer,
                int(self.context.label_ocr_no_tilt_defer_frames),
            )
            no_tilt_force_after = max(
                no_tilt_defer + 1,
                int(self.context.label_ocr_no_tilt_force_after_ready_frames),
            )
            if self.context.label_ready_frames <= no_tilt_defer:
                return "label tilt unavailable, continue orbit for a more frontal OCR view"
            if self.context.label_ready_frames < no_tilt_force_after:
                return "label tilt still unavailable, continue short frontal search"
            return None
        max_tilt = max(0.0, float(self.context.label_ocr_max_tilt_deg))
        force_after = max(defer + 1, int(self.context.label_ocr_force_after_ready_frames))
        if tilt is not None and abs(tilt) > max_tilt and self.context.label_ready_frames < force_after:
            return f"label text tilted ({tilt:.1f} deg), continue orbit for frontal OCR"
        return None

    def _label_view_refinement_motion(
        self,
        pillar: Detection | None,
        data: StateStepInput,
    ) -> MotionDecision:
        clockwise = self.context.label_orbit_clockwise
        step_ms_override: int | None = None
        config = self.motion.config
        label = _pick_highest_confidence(data.detections, "label", min_conf=self.motion.config.label_min_conf)
        if label is not None and _label_needs_geometry_recenter(label, self.motion.config.center_deadband_px):
            return self.motion.recenter_visible_target(label, "label crop geometry recenter before OCR")

        def same_direction_refine(step_ms: int | None) -> MotionDecision:
            self.context.label_refine_pending_clockwise = None
            self.context.label_refine_flip_seen_frames = 0
            if pillar is not None:
                return self.motion.orbit_around_pillar(
                    pillar,
                    clockwise=clockwise,
                    distance=data.distance,
                    coarse=False,
                    refine=True,
                    step_ms_override=step_ms,
                )
            return self.motion.blind_orbit_search(
                clockwise=clockwise,
                distance=data.distance,
                coarse=False,
                refine=True,
                step_ms_override=step_ms,
            )

        refine_step_ms = max(
            60,
            int(config.label_refine_orbit_step_ms or config.orbit_step_ms // 2),
        )
        if _label_strong_oblique(data.distance):
            return same_direction_refine(refine_step_ms)
        frontality = _label_frontality_score(data.distance)
        tilt_min_frontality = float(getattr(config, "label_refine_tilt_min_frontality", 0.0) or 0.0)
        if frontality is not None and tilt_min_frontality > 0.0 and frontality < tilt_min_frontality:
            # Side/near-side view (calibrated: frontal ~1.0, 60 deg ~0.24;
            # field feedback: around 40 deg can still look geometrically
            # plausible): the text-tilt sign is unreliable here. Keep the
            # known orbit direction instead of reversing around a side view.
            # Below the far threshold, take the full calibrated step to punch
            # through the side-view basin.
            far_gate = float(getattr(config, "label_refine_far_frontality", 0.0) or 0.0)
            if far_gate > 0.0 and frontality < far_gate:
                return same_direction_refine(max(60, int(config.orbit_step_ms)))
            else:
                return same_direction_refine(refine_step_ms)
        tilt = _label_text_tilt_deg(data.distance)
        max_ocr_tilt = max(0.0, float(self.context.label_ocr_max_tilt_deg))
        if tilt is not None and abs(tilt) > max_ocr_tilt:
            # OCR still considers this not frontal enough. Do not let the
            # tilt sign reverse the established orbit direction; on side
            # views the sign flips easily and causes left/right oscillation.
            return same_direction_refine(refine_step_ms)
        if tilt is not None and abs(tilt) >= max(0.5, float(config.label_refine_tilt_min_deg)):
            # Only use tilt direction for a near-frontal, OCR-tolerable view.
            # Wider side views are handled above by continuing the established
            # orbit direction through the side-view basin.
            positive_is_cw = bool(config.label_refine_tilt_clockwise_when_positive)
            desired_clockwise = (tilt > 0.0) == positive_is_cw
            if desired_clockwise != self.context.label_orbit_clockwise:
                if self.context.label_refine_pending_clockwise != desired_clockwise:
                    self.context.label_refine_pending_clockwise = desired_clockwise
                    self.context.label_refine_flip_seen_frames = 1
                else:
                    self.context.label_refine_flip_seen_frames += 1
                required = max(1, int(config.label_refine_flip_confirm_frames))
                if self.context.label_refine_flip_seen_frames < required:
                    record = self.robot.stop()
                    return MotionDecision(
                        MotionAction.STOP,
                        "label tilt direction changed, wait one frame to confirm before reversing refine",
                        record.command,
                    )
            else:
                self.context.label_refine_pending_clockwise = None
                self.context.label_refine_flip_seen_frames = 0
            clockwise = desired_clockwise
            self.context.label_orbit_clockwise = clockwise
            self.context.label_refine_pending_clockwise = None
            self.context.label_refine_flip_seen_frames = 0
            # Proportional step: the full orbit step covers orbit_full_step_deg,
            # so ms-per-degree = orbit_step_ms / orbit_full_step_deg.
            ms_per_deg = float(config.orbit_step_ms) / max(1.0, float(config.orbit_full_step_deg))
            gain = max(0.1, min(1.0, float(config.label_refine_tilt_step_gain)))
            refine_cap = max(60, int(config.label_refine_orbit_step_ms or config.orbit_step_ms))
            step_ms_override = int(
                max(
                    max(50, int(config.label_refine_min_step_ms)),
                    min(refine_cap, round(abs(tilt) * ms_per_deg * gain)),
                )
            )
        if pillar is not None:
            return self.motion.orbit_around_pillar(
                pillar,
                clockwise=clockwise,
                distance=data.distance,
                coarse=False,
                refine=True,
                step_ms_override=step_ms_override,
            )
        return self.motion.blind_orbit_search(
            clockwise=clockwise,
            distance=data.distance,
            coarse=False,
            refine=True,
            step_ms_override=step_ms_override,
        )

    def _label_loss_backstep_motion(
        self,
        pillar: Detection | None,
        data: StateStepInput,
    ) -> MotionDecision | None:
        """One reversed half-step right after the label disappeared mid-orbit.

        With big orbit steps the most common way to lose the label is to
        step PAST its frontal window; orbiting further (the old behavior)
        guarantees a full extra revolution. Stepping back once in the
        opposite direction recovers the overshoot; if the loss was a mere
        detection dropout the label is still inside the field of view and is
        simply re-acquired."""
        config = self.motion.config
        if not bool(config.label_backstep_on_loss_enabled):
            return None
        if self.context.label_backstep_used or self.context.label_last_seen_step is None:
            return None
        recent = max(1, int(config.label_backstep_recent_steps))
        if self.context.step_index - self.context.label_last_seen_step > recent:
            return None
        min_seen = max(1, int(config.label_backstep_min_seen_frames))
        if self.context.label_last_visible_streak < min_seen:
            return None
        cooldown = max(0, int(config.label_backstep_cooldown_steps))
        if (
            self.context.label_backstep_last_step is not None
            and self.context.step_index - self.context.label_backstep_last_step <= cooldown
        ):
            return None
        self.context.label_backstep_used = True
        self.context.label_backstep_last_step = self.context.step_index
        self.context.label_visible_streak = 0
        self.context.label_orbit_clockwise = not self.context.label_orbit_clockwise
        step_ms = max(60, int(config.label_refine_orbit_step_ms or config.orbit_step_ms // 2))
        if pillar is not None:
            return self.motion.orbit_around_pillar(
                pillar,
                clockwise=self.context.label_orbit_clockwise,
                distance=data.distance,
                coarse=False,
                refine=True,
                step_ms_override=step_ms,
                allow_recenter=False,
            )
        return self.motion.blind_orbit_search(
            clockwise=self.context.label_orbit_clockwise,
            distance=data.distance,
            coarse=False,
            refine=True,
            step_ms_override=step_ms,
        )

    def _qr_too_close_backoff(self, previous: TaskState, data: StateStepInput) -> StateStepResult | None:
        """Back up when the QR cannot decode because the robot is too close.

        Field symptom: right at the gong the code is clipped by the frame or
        fills it entirely, so decoding keeps failing while every recovery
        motion (rotate/strafe) keeps the same too-short distance. A short,
        bounded backward step restores a full view of the code."""
        config = self.motion.config
        if self.context.qr_too_close_backoffs >= max(0, int(config.qr_too_close_max_backoffs)):
            return None
        margin = max(1.0, float(config.qr_too_close_edge_margin_px))
        big_ratio = max(0.2, float(config.qr_too_close_height_ratio))
        reason: str | None = None
        qr = _pick_largest(data.detections, "qrcode")
        if qr is not None:
            clipped = (
                qr.x1 <= margin
                or qr.y1 <= margin
                or qr.x2 >= qr.frame_w - margin
                or qr.y2 >= qr.frame_h - margin
            )
            fills = qr.height >= big_ratio * qr.frame_h or qr.width >= big_ratio * qr.frame_w
            if clipped:
                reason = "qrcode clipped at frame edge"
            elif fills:
                reason = "qrcode fills the frame"
        else:
            gong = _pick_largest(data.detections, "gong")
            if gong is not None:
                frame_area = max(1.0, float(gong.frame_w * gong.frame_h))
                if gong.area >= max(0.2, float(config.qr_gong_too_close_area_ratio)) * frame_area:
                    reason = "gong fills the frame with no decodable qr"
        if reason is None:
            return None
        self.context.qr_too_close_backoffs += 1
        step_ms = max(100, int(config.qr_too_close_backoff_ms))
        record = self.motion.bounded_backward(step_ms, guaranteed_clear=True)
        self.state = TaskState.SCAN_QR
        return self._result(
            previous,
            f"qr too close ({reason}), back up {step_ms}ms to fit the code in frame "
            f"({self.context.qr_too_close_backoffs}/{int(config.qr_too_close_max_backoffs)})",
            command=record,
        )

    def _qr_view_recovery_limit_reached(self) -> bool:
        limit = max(0, int(self.context.max_qr_view_recovery_steps))
        return limit > 0 and self.context.qr_view_recovery_steps >= limit

    def _qr_view_recovery_motion(self, data: StateStepInput) -> MotionDecision:
        target = _pick_largest(data.detections, "qrcode") or _pick_largest(data.detections, "gong")
        self.context.qr_view_recovery_steps += 1
        tilt_deg = _qr_scene_tilt_deg(data.distance)
        if tilt_deg is not None and abs(tilt_deg) >= max(1.0, float(self.motion.config.qr_view_tilt_threshold_deg)):
            self.context.qr_view_clockwise = tilt_deg > 0.0
        elif self.context.qr_view_recovery_steps > 0 and self.context.qr_view_recovery_steps % 8 == 0:
            self.context.qr_view_clockwise = not self.context.qr_view_clockwise

        if target is not None:
            self.context.update_gong_candidate_anchor(_selected_qrcode_or_gong_anchor(data.detections, prefer=target.cls))
            self.context.gong_last_offset_px = target.center[0] - (target.frame_w / 2.0)
            return self.motion.qr_view_adjust(
                target,
                clockwise=self.context.qr_view_clockwise,
                distance=data.distance,
            )
        translate_every = max(0, int(self.context.qr_view_recovery_translate_every))
        if translate_every > 0 and self.context.qr_view_recovery_steps > 0:
            phase = self.context.qr_view_recovery_steps % (2 * translate_every)
            if phase == translate_every:
                record = self.motion.bounded_backward(
                    max(100, int(self.context.qr_view_recovery_backward_ms)),
                    guaranteed_clear=True,
                )
                return MotionDecision(
                    MotionAction.BACKWARD,
                    "qr view recovery: back out to widen view (facing gong wall)",
                    record.command,
                )
            if phase == 0:
                return self.motion.blind_lateral_probe(
                    clockwise=self.context.qr_view_clockwise,
                    distance=data.distance,
                    reason="qr view recovery: lateral probe toward wall normal",
                )
        return self._search_for_confirmed_gong(data.distance)


def _state_from_hint(hint: str, default: TaskState) -> TaskState:
    mapping = {
        "search_pillar": TaskState.SEARCH_PILLAR,
        "stay_search_pillar": TaskState.SEARCH_PILLAR,
        "approach_pillar": TaskState.APPROACH_PILLAR,
        "circle_search_label": TaskState.CIRCLE_SEARCH_LABEL,
        "label_lock": TaskState.LABEL_LOCK,
        "ocr_label": TaskState.OCR_LABEL,
        "task_confirmed": TaskState.TASK_CONFIRMED,
        "search_gong": TaskState.SEARCH_GONG,
        "stay_search_gong": TaskState.SEARCH_GONG,
        "approach_gong": TaskState.APPROACH_GONG,
        "scan_qr": TaskState.SCAN_QR,
        "fine_align": TaskState.FINE_ALIGN,
        "execute_attack": TaskState.EXECUTE_ATTACK,
    }
    return mapping.get(hint, default)


def _has_gong_search_target(detections: Sequence[Detection]) -> bool:
    return any(det.cls in {"gong", "qrcode"} for det in detections)


def _has_pillar_search_target(detections: Sequence[Detection], label_min_conf: float) -> bool:
    return any(det.cls == "pillar" or (det.cls == "label" and det.conf >= label_min_conf) for det in detections)


def _is_forward_gate_wait(motion: MotionDecision) -> bool:
    return motion.action == MotionAction.STOP and "forward gate waiting" in motion.reason


def _is_gong_commit_gate_wait(motion: MotionDecision) -> bool:
    return motion.action == MotionAction.STOP and "gong commit gate" in motion.reason


def _motion_target_reached(motion: MotionDecision) -> bool:
    if motion.action == MotionAction.LOCKED:
        return True
    if motion.action != MotionAction.STOP:
        return False
    return (
        "target reached stop area" in motion.reason
        or "distance reached stop threshold" in motion.reason
    )


def _counts_for_approach_limit(motion: MotionDecision) -> bool:
    return motion.action in {MotionAction.FORWARD, MotionAction.BACKWARD, MotionAction.APPROACH_ARC}


def _counts_for_gong_step(motion: MotionDecision) -> bool:
    """Gong-phase budgets also count pure alignment turns; otherwise a
    jittering target could keep the robot spinning in place forever without
    ever consuming the bounded approach budget."""
    return motion.action in {
        MotionAction.FORWARD,
        MotionAction.BACKWARD,
        MotionAction.APPROACH_ARC,
        MotionAction.TURN_LEFT,
        MotionAction.TURN_RIGHT,
    }


_FORWARD_MV_RE = re.compile(r"mv(-?\d+),(-?\d+),(-?\d+),(\d+)$")


def _is_forward_type_command(command: str | None) -> bool:
    if not command:
        return False
    if command.startswith("fw"):
        return True
    match = _FORWARD_MV_RE.fullmatch(command)
    if match:
        angle = int(match.group(1)) % 360
        speed = int(match.group(2))
        if speed <= 0:
            return False
        # Forward component test: orbit/strafe angles (>= ~72 deg away from
        # dead ahead) are not treated as forward commits.
        return math.cos(math.radians(angle)) > 0.30
    return False


def _passes_gong_conf_gate(det: Detection, context: TaskContext) -> bool:
    if det.cls == "gong":
        return det.conf >= max(0.0, float(context.gong_min_conf))
    if det.cls == "qrcode":
        return det.conf >= max(0.0, float(context.qrcode_min_conf))
    return True


def _apply_gong_conf_gate(detections: Sequence[Detection], context: TaskContext) -> list[Detection]:
    return [det for det in detections if _passes_gong_conf_gate(det, context)]


def _qr_metric_distance_mm(qr_result, focal_length_px: float, qr_side_mm: float) -> float | None:
    if qr_result is None or focal_length_px <= 0 or qr_side_mm <= 0:
        return None
    points = getattr(qr_result, "points", None) or ()
    if len(points) < 4:
        return None
    side_px = _qr_mean_side_px(points)
    if side_px is None or side_px < 4.0:
        return None
    return float(focal_length_px) * float(qr_side_mm) / float(side_px)


def _qr_mean_side_px(points: Sequence[tuple[float, float]]) -> float | None:
    try:
        quad = [(float(x), float(y)) for x, y in points[:4]]
    except (TypeError, ValueError):
        return None
    if len(quad) < 4:
        return None
    sides = []
    for index in range(4):
        x1, y1 = quad[index]
        x2, y2 = quad[(index + 1) % 4]
        sides.append(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    if not sides:
        return None
    return sum(sides) / len(sides)


def _search_direction_from_offset(
    offset_px: float | None,
    center_deadband_px: float,
    default: str = "right",
) -> str:
    if offset_px is None or abs(offset_px) <= center_deadband_px:
        return default
    return "left" if offset_px < 0 else "right"


def _recovery_search_direction(
    offset_px: float | None,
    center_deadband_px: float,
    search_steps: int,
    recovering: bool = True,
    default: str = "right",
    full_turn_steps: int = 24,
) -> str:
    base = _search_direction_from_offset(offset_px, center_deadband_px, default=default)
    if not recovering:
        return base
    # After a close-range loss, the old offset may be stale, but reversing too
    # early just oscillates in one sector. Sweep roughly one full turn first,
    # then keep the reverse sweep until the bounded search exits or reacquires.
    if search_steps > max(1, int(full_turn_steps)):
        return _opposite_direction(base)
    return base


def _opposite_direction(direction: str) -> str:
    return "right" if direction == "left" else "left"


def _qr_scene_tilt_deg(distance: DistanceObservation | None) -> float | None:
    if distance is None:
        return None
    features = distance.features or {}
    keys = (
        "wall_floor_line_angle_deg",
        "floor_wall_line_angle_deg",
        "black_white_boundary_angle_deg",
        "black_board_line_angle_deg",
        "board_center_line_angle_deg",
        "center_white_line_angle_deg",
        "wall_line_angle_deg",
    )
    for key in keys:
        try:
            return float(features[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _should_sweep_toward_last_offset(
    offset_px: float | None,
    center_deadband_px: float,
    lost_frames: int,
) -> bool:
    if lost_frames < 2 or lost_frames > 3 or offset_px is None:
        return False
    return abs(offset_px) >= max(center_deadband_px * 1.5, center_deadband_px + 20.0)


def _label_ready_for_ocr(
    detections: Sequence[Detection],
    label_min_conf: float,
    center_deadband_px: float,
) -> bool:
    label = _pick_highest_confidence(detections, "label", min_conf=label_min_conf)
    if label is None:
        return False
    return _label_crop_geometry_ready(label, center_deadband_px)


def _label_crop_geometry_ready(label: Detection, center_deadband_px: float) -> bool:
    frame_area = max(1.0, float(label.frame_w * label.frame_h))
    min_area = max(800.0, frame_area * 0.003)
    if label.area < min_area:
        return False

    edge_margin = max(6.0, min(label.frame_w, label.frame_h) * 0.015)
    badly_clipped = (
        label.x1 <= edge_margin
        or label.y1 <= edge_margin
        or label.x2 >= label.frame_w - edge_margin
        or label.y2 >= label.frame_h - edge_margin
    )
    if badly_clipped:
        return False

    offset = abs(label.center[0] - (label.frame_w / 2.0))
    max_offset = max(float(center_deadband_px) * 2.0, float(label.frame_w) * 0.18)
    return offset <= max_offset


def _label_needs_geometry_recenter(label: Detection, center_deadband_px: float) -> bool:
    frame_area = max(1.0, float(label.frame_w * label.frame_h))
    min_area = max(800.0, frame_area * 0.003)
    if label.area < min_area:
        return False

    edge_margin = max(6.0, min(label.frame_w, label.frame_h) * 0.015)
    clipped_left = label.x1 <= edge_margin
    clipped_right = label.x2 >= label.frame_w - edge_margin
    if clipped_left != clipped_right:
        return True

    offset = abs(label.center[0] - (label.frame_w / 2.0))
    max_offset = max(float(center_deadband_px) * 2.0, float(label.frame_w) * 0.18)
    return offset > max_offset


def _label_text_tilt_deg(distance: DistanceObservation | None) -> float | None:
    if distance is None:
        return None
    features = distance.features or {}
    for key in ("label_text_tilt_deg", "label_line_angle_deg", "label_angle_deg"):
        try:
            return float(features[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _label_frontality_score(distance: DistanceObservation | None) -> float | None:
    if distance is None:
        return None
    features = distance.features or {}
    for key in ("label_frontality_score", "label_white_frame_score"):
        try:
            return float(features[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _distance_feature_float(distance: DistanceObservation | None, key: str) -> float | None:
    if distance is None:
        return None
    try:
        return float((distance.features or {})[key])
    except (KeyError, TypeError, ValueError):
        return None


def _label_strong_oblique(distance: DistanceObservation | None) -> bool:
    """Reject side views that should keep orbiting instead of forcing OCR."""
    side_ratio = _distance_feature_float(distance, "label_side_color_ratio")
    width_ratio = _distance_feature_float(distance, "label_to_pillar_width_ratio")
    offset = _distance_feature_float(distance, "label_offset_in_pillar")
    bbox_aspect = _distance_feature_float(distance, "label_bbox_aspect_ratio")
    white_aspect = _distance_feature_float(distance, "label_white_aspect_ratio")

    if side_ratio is not None and side_ratio >= 1.05:
        return True

    votes = 0
    if side_ratio is not None and side_ratio >= 0.70:
        votes += 1
    if width_ratio is not None and width_ratio <= 0.30:
        votes += 1
    if offset is not None and abs(offset) >= 0.65:
        votes += 1
    aspect = bbox_aspect if bbox_aspect is not None else white_aspect
    if aspect is not None and aspect <= 0.42:
        votes += 1
    return votes >= 2


def _confirmed_gong_anchor(detections: Sequence[Detection]) -> tuple[float, float] | None:
    qrcode = _pick_largest(detections, "qrcode")
    if qrcode is not None:
        gong = _pick_nearest_to_point(detections, "gong", qrcode.center)
        if gong is not None:
            return gong.center
        return qrcode.center
    gong = _pick_nearest_to_frame_center(detections, "gong")
    if gong is not None:
        return gong.center
    return None


def _detections_for_confirmed_gong(detections: Sequence[Detection], context: TaskContext) -> list[Detection]:
    detections = _apply_gong_conf_gate(detections, context)
    if not context.qr_confirmed or context.confirmed_gong_anchor is None:
        return list(detections)
    return _detections_for_gong_anchor(
        detections,
        context.confirmed_gong_anchor,
        context.confirmed_gong_anchor_max_distance_px,
    )


def _detections_for_confirmed_gong_with_reseat(
    detections: Sequence[Detection], context: TaskContext
) -> tuple[list[Detection], bool]:
    """Strict confirmed-gong filter with a single-candidate wide fallback.

    The 2026-07-07 board run logged 22x "fine align target temporarily lost,
    hold" WITH a big gong plainly in frame: after a turn, buffered frames
    sweep the gong hundreds of px per frame (still ~400 px/frame during 4
    frames of `st`), instantly leaving the 180 px anchor tolerance, so real
    detections were rejected as ghosts and the anchor went stale. When the
    strict filter rejects everything but EXACTLY ONE conf-gated gong is
    visible, accept it through the wide reacquire tolerance and let the
    caller re-seat the anchor on it. Requiring a single candidate keeps
    same-wall sibling gongs from hijacking the anchor: with two gongs in
    frame this falls back to the strict behavior (hold)."""
    strict = _detections_for_confirmed_gong(detections, context)
    if any(det.cls == "gong" for det in strict):
        return strict, False
    if not context.qr_confirmed or context.confirmed_gong_anchor is None:
        return strict, False
    gated = _apply_gong_conf_gate(detections, context)
    if sum(1 for det in gated if det.cls == "gong") != 1:
        return strict, False
    wide = _detections_for_confirmed_gong_reacquire(detections, context)
    if any(det.cls == "gong" for det in wide):
        return wide, True
    return strict, False


def _detections_for_confirmed_gong_reacquire(detections: Sequence[Detection], context: TaskContext) -> list[Detection]:
    detections = _apply_gong_conf_gate(detections, context)
    if not context.qr_confirmed or context.confirmed_gong_anchor is None:
        return list(detections)
    frame_span = max(
        [min(det.frame_w, det.frame_h) for det in detections],
        default=640,
    )
    max_distance = max(context.confirmed_gong_anchor_max_distance_px, frame_span * 0.85)
    return _detections_for_gong_anchor(
        detections,
        context.confirmed_gong_anchor,
        max_distance,
    )


def _detections_for_candidate_gong(detections: Sequence[Detection], context: TaskContext) -> list[Detection]:
    detections = _apply_gong_conf_gate(detections, context)
    if context.gong_candidate_anchor is None:
        return _filter_excluded_gong_anchors(detections, context)
    anchored = _detections_for_gong_anchor(
        detections,
        context.gong_candidate_anchor,
        context.gong_candidate_anchor_max_distance_px,
    )
    if _has_gong_search_target(anchored):
        return anchored
    # No fallback to the full frame here on purpose. The previous fallback
    # let any gong/qrcode anywhere in the image (including single-frame
    # false positives) instantly drive the approach when the anchored target
    # dropped out. Losing the anchored target now reads as "target lost";
    # SEARCH_GONG re-locks a new candidate with its own confirmation frames.
    return [det for det in detections if det.cls not in {"gong", "qrcode"}]


def _detections_for_gong_search(
    detections: Sequence[Detection],
    context: TaskContext,
    center_deadband_px: float,
    *,
    ignore_excluded_anchors: bool = False,
) -> list[Detection]:
    detections = _apply_gong_conf_gate(detections, context)
    anchor_bound = context.gong_candidate_anchor is not None
    search_detections = (
        _detections_for_candidate_gong(detections, context)
        if anchor_bound
        else list(detections) if ignore_excluded_anchors else _filter_excluded_gong_anchors(detections, context)
    )
    max_qr_offset_px = max(float(center_deadband_px) * 1.5, 100.0)
    apply_sector = not ignore_excluded_anchors and not anchor_bound
    bypass_sector = (
        apply_sector
        and context.sector_starved_steps >= max(1, int(context.wrong_gong_sector_bypass_after_steps))
    )
    filtered: list[Detection] = []
    sector_dropped: list[Detection] = []
    for det in search_detections:
        if det.cls in {"gong", "qrcode"} and apply_sector and not bypass_sector:
            # Bearing-sector memory: pixel anchors die as soon as the robot
            # turns away, but the commanded-heading estimate keeps pointing
            # at the rejected gong. Candidates inside a rejected sector are
            # skipped until the sector expires or a QR proves otherwise.
            offset_px = det.center[0] - det.frame_w / 2.0
            if context.bearing_is_near_wrong_gong(offset_px):
                sector_dropped.append(det)
                continue
        if det.cls != "qrcode":
            filtered.append(det)
            continue
        if abs(det.center[0] - det.frame_w / 2.0) <= max_qr_offset_px:
            filtered.append(det)
    if apply_sector:
        has_target_after = any(det.cls in {"gong", "qrcode"} for det in filtered)
        dropped_target = any(det.cls in {"gong", "qrcode"} for det in sector_dropped)
        if not has_target_after and dropped_target:
            # Everything got eaten by the sector: two gongs on the same side
            # with a small angular separation cannot be told apart by
            # bearing. Count starvation; past the threshold the sector turns
            # into a preference: return the suspect farthest in bearing from
            # the rejected heading and let the QR re-check arbitrate.
            context.sector_starved_steps += 1
            if bypass_sector or context.sector_starved_steps >= max(
                1, int(context.wrong_gong_sector_bypass_after_steps)
            ):
                best = _farthest_from_wrong_bearing(sector_dropped, context)
                if best is not None:
                    filtered.append(best)
        else:
            context.sector_starved_steps = 0
    return filtered


def _near_excluded_anchor(det: Detection, context: TaskContext) -> bool:
    if not context.excluded_gong_anchors:
        return False
    radius_sq = max(1.0, float(context.gong_exclusion_radius_px)) ** 2
    cx, cy = det.center
    for ax, ay in context.excluded_gong_anchors:
        if (cx - ax) ** 2 + (cy - ay) ** 2 <= radius_sq:
            return True
    return False


def _farthest_from_wrong_bearing(candidates: Sequence[Detection], context: TaskContext) -> Detection | None:
    gongs = [det for det in candidates if det.cls == "gong"]
    pool = gongs or [det for det in candidates if det.cls == "qrcode"]
    if not pool:
        return None

    def sector_distance(det: Detection) -> float:
        offset_px = det.center[0] - det.frame_w / 2.0
        return context.bearing_distance_to_wrong_gong(offset_px)

    return max(pool, key=sector_distance)


def _filter_excluded_gong_anchors(detections: Sequence[Detection], context: TaskContext) -> list[Detection]:
    if not context.excluded_gong_anchors:
        return list(detections)
    filtered: list[Detection] = []
    for det in detections:
        if det.cls in {"gong", "qrcode"} and _is_near_excluded_gong_anchor(det, context):
            continue
        filtered.append(det)
    return filtered


def _is_near_excluded_gong_anchor(det: Detection, context: TaskContext) -> bool:
    cx, cy = det.center
    for anchor_x, anchor_y in context.excluded_gong_anchors:
        radius = max(float(context.gong_exclusion_radius_px), det.width * 0.9, det.height * 0.9)
        if (cx - anchor_x) ** 2 + (cy - anchor_y) ** 2 <= radius**2:
            return True
    return False


def _detections_for_gong_anchor(
    detections: Sequence[Detection],
    anchor: tuple[float, float],
    max_distance_px: float,
) -> list[Detection]:
    gongs = [det for det in detections if det.cls == "gong"]
    qrcodes = [det for det in detections if det.cls == "qrcode"]
    passthrough = [det for det in detections if det.cls not in {"gong", "qrcode"}]
    if not gongs and not qrcodes:
        return list(detections)
    anchor_x, anchor_y = anchor
    max_distance = float(max_distance_px)

    selected_gong: Detection | None = None
    if gongs:
        nearest_gong = min(gongs, key=lambda det: _center_distance_sq(det, anchor_x, anchor_y))
        gong_max_distance = max(max_distance, nearest_gong.width * 0.9, nearest_gong.height * 0.9)
        if _center_distance(nearest_gong, anchor_x, anchor_y) <= gong_max_distance:
            selected_gong = nearest_gong

    selected_qrcodes: list[Detection] = []
    if selected_gong is not None:
        gong_x, gong_y = selected_gong.center
        qr_max_distance = max(max_distance * 0.9, selected_gong.width * 0.75, selected_gong.height * 0.75)
        selected_qrcodes = [
            qrcode
            for qrcode in qrcodes
            if _center_distance(qrcode, gong_x, gong_y) <= qr_max_distance
            or _center_distance(qrcode, anchor_x, anchor_y) <= max_distance
        ]
        return passthrough + [selected_gong] + selected_qrcodes

    if qrcodes:
        nearest_qrcode = min(qrcodes, key=lambda det: _center_distance_sq(det, anchor_x, anchor_y))
        if _center_distance(nearest_qrcode, anchor_x, anchor_y) <= max_distance:
            return passthrough + [nearest_qrcode]

    return passthrough


def _selected_qrcode_or_gong_anchor(
    detections: Sequence[Detection],
    prefer: str | None = None,
) -> tuple[float, float] | None:
    if prefer == "qrcode":
        qrcode = _pick_largest(detections, "qrcode")
        if qrcode is not None:
            return qrcode.center
        return _selected_gong_anchor(detections)
    if prefer == "gong":
        return _selected_gong_anchor(detections)

    qrcode = _pick_largest(detections, "qrcode")
    if qrcode is not None:
        return qrcode.center
    return _selected_gong_anchor(detections)


def _selected_gong_anchor(detections: Sequence[Detection]) -> tuple[float, float] | None:
    gong = _pick_largest(detections, "gong")
    return gong.center if gong is not None else None


def _pick_largest(detections: Sequence[Detection], cls: str) -> Detection | None:
    candidates = [det for det in detections if det.cls == cls]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.area)


def _pick_highest_confidence(detections: Sequence[Detection], cls: str, min_conf: float = 0.0) -> Detection | None:
    candidates = [det for det in detections if det.cls == cls and det.conf >= min_conf]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.conf)


def _pick_nearest_to_frame_center(detections: Sequence[Detection], cls: str) -> Detection | None:
    candidates = [det for det in detections if det.cls == cls]
    if not candidates:
        return None
    return min(candidates, key=lambda det: (det.center[0] - det.frame_w / 2.0) ** 2 + (det.center[1] - det.frame_h / 2.0) ** 2)


def _pick_nearest_to_point(detections: Sequence[Detection], cls: str, point: tuple[float, float]) -> Detection | None:
    candidates = [det for det in detections if det.cls == cls]
    if not candidates:
        return None
    x, y = point
    return min(candidates, key=lambda det: _center_distance_sq(det, x, y))


def _center_distance(det: Detection, x: float, y: float) -> float:
    return _center_distance_sq(det, x, y) ** 0.5


def _center_distance_sq(det: Detection, x: float, y: float) -> float:
    cx, cy = det.center
    return (cx - x) ** 2 + (cy - y) ** 2
