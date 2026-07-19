from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from combat_robot.control.motion_primitives import MotionPrimitives, VisualServoConfig
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.perception.label_ocr import parse_label_text
from combat_robot.perception.qr_scanner import QRResult
from combat_robot.perception.types import Detection

from .context import TaskContext
from .state_machine import CombatStateMachine, StateStepInput, TaskState


@dataclass(frozen=True)
class ScenarioStep:
    name: str
    step_input: StateStepInput = field(default_factory=StateStepInput)
    expected_state: TaskState | None = None


@dataclass(frozen=True)
class ScenarioRecord:
    index: int
    name: str
    previous_state: str
    state: str
    reason: str
    command: str | None
    context: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "previous_state": self.previous_state,
            "state": self.state,
            "reason": self.reason,
            "command": self.command,
            "context": self.context,
        }


@dataclass(frozen=True)
class ScenarioRun:
    name: str
    final_state: str
    records: list[ScenarioRecord]
    commands: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "final_state": self.final_state,
            "commands": list(self.commands),
            "records": [record.to_dict() for record in self.records],
        }


def run_state_scenario(
    name: str,
    steps: Iterable[ScenarioStep],
    context: TaskContext | None = None,
    motion_config: VisualServoConfig | None = None,
) -> ScenarioRun:
    robot = SerialComm(SerialConfig(dry_run=True))
    motion = MotionPrimitives(robot, motion_config or _scenario_motion_config())
    scenario_context = context if context is not None else TaskContext(label_ocr_defer_frames=0)
    machine = CombatStateMachine(robot, motion, context=scenario_context)

    records: list[ScenarioRecord] = []
    for index, step in enumerate(steps):
        result = machine.step(step.step_input)
        if step.expected_state is not None and result.state != step.expected_state:
            raise AssertionError(
                f"{name}:{index}:{step.name}: expected {step.expected_state.value}, got {result.state.value}"
            )
        records.append(
            ScenarioRecord(
                index=index,
                name=step.name,
                previous_state=result.previous_state.value,
                state=result.state.value,
                reason=result.reason,
                command=result.command,
                context=result.context_snapshot,
            )
        )

    return ScenarioRun(
        name=name,
        final_state=machine.state.value,
        records=records,
        commands=[record.command for record in robot.history],
    )


def built_in_scenario(name: str) -> list[ScenarioStep]:
    scenarios = built_in_scenarios()
    try:
        return scenarios[name]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name!r}; choose one of: {', '.join(sorted(scenarios))}") from exc


def built_in_scenarios() -> dict[str, list[ScenarioStep]]:
    return {
        "success_chop_gong1": _success_steps(target=1, action_text="pk", qr=1, hit=True),
        "qr_mismatch_then_success": _qr_mismatch_steps(),
        "hit_retry_then_success": _hit_retry_steps(),
        "hit_fail_to_error": _hit_fail_to_error_steps(),
    }


def render_scenario_run(run: ScenarioRun) -> str:
    lines = [
        f"Scenario: {run.name}",
        f"- final state: {run.final_state}",
        f"- commands: {', '.join(run.commands) if run.commands else 'none'}",
        "- records:",
    ]
    for record in run.records:
        command = record.command if record.command is not None else "none"
        lines.append(
            f"  {record.index:02d} {record.name}: "
            f"{record.previous_state} -> {record.state}; command={command}; reason={record.reason}"
        )
    return "\n".join(lines)


def det(cls: str, bbox: Sequence[float], conf: float = 0.9) -> Detection:
    return Detection(cls=cls, bbox=tuple(bbox), conf=conf, frame_w=640, frame_h=480)


def _scenario_motion_config() -> VisualServoConfig:
    return VisualServoConfig(
        center_deadband_px=40,
        pillar_stop_area=20000,
        gong_stop_area=20000,
        thrust_gong_stop_area=240000,
    )


def _success_prefix(target: int, action_text: str) -> list[ScenarioStep]:
    return [
        ScenarioStep("init", expected_state=TaskState.SEARCH_PILLAR),
        ScenarioStep(
            "see centered pillar candidate",
            StateStepInput(detections=[_pillar_far()]),
            TaskState.SEARCH_PILLAR,
        ),
        ScenarioStep(
            "confirm centered pillar",
            StateStepInput(detections=[_pillar_far()]),
            TaskState.APPROACH_PILLAR,
        ),
        ScenarioStep(
            "approach pillar while far",
            StateStepInput(detections=[_pillar_far()]),
            TaskState.APPROACH_PILLAR,
        ),
        ScenarioStep(
            "pillar observation distance reached",
            StateStepInput(detections=[_pillar_near()]),
            TaskState.CIRCLE_SEARCH_LABEL,
        ),
        ScenarioStep(
            "find label while circling pillar",
            StateStepInput(detections=[_pillar_near(), _label_centered()]),
            TaskState.OCR_LABEL,
        ),
        ScenarioStep(
            "lock label centered",
            StateStepInput(detections=[_label_centered()]),
            TaskState.OCR_LABEL,
        ),
        ScenarioStep(
            "ocr confirms task",
            StateStepInput(ocr_task=parse_label_text(f"GONG{target} {action_text}")),
            TaskState.TASK_CONFIRMED,
        ),
        ScenarioStep("start gong search", expected_state=TaskState.SEARCH_GONG),
        ScenarioStep(
            "see centered gong candidate",
            StateStepInput(detections=[_gong_far()]),
            TaskState.SEARCH_GONG,
        ),
        ScenarioStep(
            "confirm centered gong",
            StateStepInput(detections=[_gong_far()]),
            TaskState.APPROACH_GONG,
        ),
        ScenarioStep(
            "approach gong while far",
            StateStepInput(detections=[_gong_far()]),
            TaskState.APPROACH_GONG,
        ),
        ScenarioStep(
            "gong qr distance reached",
            StateStepInput(detections=[_gong_near()]),
            TaskState.SCAN_QR,
        ),
    ]


def _success_steps(target: int, action_text: str, qr: int, hit: bool) -> list[ScenarioStep]:
    steps = _success_prefix(target, action_text)
    attack_gong = _attack_gong_for_action(action_text)
    steps.extend(
        [
            ScenarioStep(
                "qr matches target",
                StateStepInput(qr_result=QRResult(f"GONG{qr}", qr, True)),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align attack distance first stable frame",
                StateStepInput(detections=[attack_gong]),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align attack distance confirmed",
                StateStepInput(detections=[attack_gong]),
                TaskState.EXECUTE_ATTACK,
            ),
            ScenarioStep("execute attack", expected_state=TaskState.HIT_JUDGE),
            ScenarioStep("hit judgement", StateStepInput(hit=hit), TaskState.SUCCESS if hit else TaskState.RETRY_ADJUST),
        ]
    )
    return steps


def _qr_mismatch_steps() -> list[ScenarioStep]:
    steps = _success_prefix(target=2, action_text="cj")
    attack_gong = _attack_gong_for_action("cj")
    steps.extend(
        [
            ScenarioStep(
                "qr mismatches target",
                StateStepInput(qr_result=QRResult("GONG1", 1, True)),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "qr mismatch turn away after backoff",
                StateStepInput(detections=[_gong_far()]),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "qr mismatch cooldown 1",
                StateStepInput(detections=[_gong_far()]),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "qr mismatch cooldown 2",
                StateStepInput(detections=[_gong_far()]),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "qr mismatch cooldown 3",
                StateStepInput(detections=[_gong_far()]),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "find next gong candidate",
                StateStepInput(detections=[_gong_far_right()]),
                TaskState.SEARCH_GONG,
            ),
            ScenarioStep(
                "confirm next gong",
                StateStepInput(detections=[_gong_far_right()]),
                TaskState.APPROACH_GONG,
            ),
            ScenarioStep(
                "align next gong while near",
                StateStepInput(detections=[_gong_near_right()]),
                TaskState.APPROACH_GONG,
            ),
            ScenarioStep(
                "next gong qr distance reached",
                StateStepInput(detections=[_gong_near_right_centered()]),
                TaskState.SCAN_QR,
            ),
            ScenarioStep(
                "qr matches target",
                StateStepInput(qr_result=QRResult("GONG2", 2, True)),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align attack distance first stable frame",
                StateStepInput(detections=[attack_gong]),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align attack distance confirmed",
                StateStepInput(detections=[attack_gong]),
                TaskState.EXECUTE_ATTACK,
            ),
            ScenarioStep("execute attack", expected_state=TaskState.HIT_JUDGE),
            ScenarioStep("hit judgement", StateStepInput(hit=True), TaskState.SUCCESS),
        ]
    )
    return steps


def _hit_retry_steps() -> list[ScenarioStep]:
    steps = _success_steps(target=1, action_text="pk", qr=1, hit=False)
    steps.extend(
        [
            ScenarioStep("retry adjust backward", expected_state=TaskState.FINE_ALIGN),
            ScenarioStep(
                "fine align after retry first stable frame",
                StateStepInput(detections=[_gong_near()]),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align after retry confirmed",
                StateStepInput(detections=[_gong_near()]),
                TaskState.EXECUTE_ATTACK,
            ),
            ScenarioStep("execute retry attack", expected_state=TaskState.HIT_JUDGE),
            ScenarioStep("second hit judgement", StateStepInput(hit=True), TaskState.SUCCESS),
        ]
    )
    return steps


def _hit_fail_to_error_steps() -> list[ScenarioStep]:
    steps = _success_steps(target=1, action_text="pk", qr=1, hit=False)
    steps.extend(
        [
            ScenarioStep("retry adjust backward", expected_state=TaskState.FINE_ALIGN),
            ScenarioStep(
                "fine align after first retry first stable frame",
                StateStepInput(detections=[_gong_near()]),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align after first retry confirmed",
                StateStepInput(detections=[_gong_near()]),
                TaskState.EXECUTE_ATTACK,
            ),
            ScenarioStep("execute second attack", expected_state=TaskState.HIT_JUDGE),
            ScenarioStep("second hit failure", StateStepInput(hit=False), TaskState.RETRY_ADJUST),
            ScenarioStep("second retry adjust backward", expected_state=TaskState.FINE_ALIGN),
            ScenarioStep(
                "fine align after second retry first stable frame",
                StateStepInput(detections=[_gong_near()]),
                TaskState.FINE_ALIGN,
            ),
            ScenarioStep(
                "fine align after second retry confirmed",
                StateStepInput(detections=[_gong_near()]),
                TaskState.EXECUTE_ATTACK,
            ),
            ScenarioStep("execute third attack", expected_state=TaskState.HIT_JUDGE),
            ScenarioStep("third hit failure reaches limit", StateStepInput(hit=False), TaskState.ERROR),
        ]
    )
    return steps


def _pillar_far() -> Detection:
    return det("pillar", (290, 150, 350, 350))


def _pillar_near() -> Detection:
    return det("pillar", (230, 80, 410, 360))


def _label_centered() -> Detection:
    return det("label", (280, 150, 360, 230))


def _gong_far() -> Detection:
    return det("gong", (290, 160, 350, 300))


def _gong_near() -> Detection:
    return det("gong", (220, 100, 420, 340))


def _gong_far_right() -> Detection:
    return det("gong", (565, 160, 625, 300))


def _gong_near_right() -> Detection:
    return det("gong", (500, 100, 620, 340))


def _gong_near_right_centered() -> Detection:
    return det("gong", (260, 100, 460, 340))


def _gong_thrust_close() -> Detection:
    return det("gong", (20, 20, 620, 460))


def _attack_gong_for_action(action_text: str) -> Detection:
    return _gong_thrust_close() if action_text in {"cj", "thrust", "刺击", "刺杀"} else _gong_near()
