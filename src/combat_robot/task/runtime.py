from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.label_ocr import LabelTask
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection
from combat_robot.safety.safety_monitor import SafetyEvent, SafetyMonitor

from .state_machine import CombatStateMachine, StateStepInput, StateStepResult, TaskState


@dataclass(frozen=True)
class RuntimeStepResult:
    safety: SafetyEvent
    state_result: StateStepResult | None


def step_runtime(
    machine: CombatStateMachine,
    safety: SafetyMonitor,
    detections: Sequence[Detection] = (),
    distance: DistanceObservation | None = None,
    ocr_task: LabelTask | None = None,
    qr_result: QRResult | None = None,
    hit: bool | None = None,
    now: float | None = None,
    safety_enabled: bool = True,
) -> RuntimeStepResult:
    """Run one dry-run runtime tick with safety gating."""

    safety.record_frame(now)
    safety.record_state(machine.state.value, now)
    if safety_enabled:
        safety_event = safety.check(now)
        if not safety_event.safe:
            machine.state = TaskState.SAFE_STOP
            return RuntimeStepResult(safety_event, None)
    else:
        safety_event = SafetyEvent(True, "disabled")

    state_result = machine.step(
        StateStepInput(
            detections=detections,
            distance=distance,
            ocr_task=ocr_task,
            qr_result=qr_result,
            hit=hit,
        )
    )
    safety.record_state(machine.state.value, now)
    return RuntimeStepResult(safety_event, state_result)
