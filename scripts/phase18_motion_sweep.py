#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def load_simulator():
    spec = importlib.util.spec_from_file_location("phase17_visual_simulator", SCRIPTS / "phase17_visual_simulator.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load phase17_visual_simulator.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sim = load_simulator()


STARTS = (
    ("south_center", 1.25, 0.22),
    ("southwest_corner", 0.32, 0.24),
    ("southeast_corner", 2.18, 0.24),
    ("west_mid", 0.24, 1.05),
    ("east_mid", 2.26, 1.05),
    ("northwest_high", 0.44, 1.88),
    ("northeast_high", 2.04, 1.88),
    ("near_south_wall", 1.78, 0.18),
)


def build_sweep_scenarios(count: int = 48, seed: int = 260703) -> list[Any]:
    rng = random.Random(seed)
    scenarios: list[Any] = []
    for index in range(max(1, count)):
        start_name, sx, sy = STARTS[index % len(STARTS)]
        sx = _clamp(sx + rng.uniform(-0.08, 0.08), 0.18, 2.32)
        sy = _clamp(sy + rng.uniform(-0.08, 0.08), 0.18, 2.32)
        yaw_to_pillar = math.degrees(math.atan2(1.25 - sy, 1.25 - sx)) % 360.0
        yaw = (yaw_to_pillar + rng.uniform(-42.0, 42.0)) % 360.0
        target_gong = 1 if index % 2 == 0 else 2
        stress = index % 4
        latency = (0, 2, 4, 5)[stress]
        jitter = (3.0, 6.0, 9.0, 12.0)[stress]
        dropout_scale = (0.0, 0.08, 0.14, 0.20)[stress]
        distance_mode = ("reliable", "reliable", "wrong_close_no_overlap", "stale")[stress]
        label_facing = (270.0, 90.0, 0.0, 180.0)[(index // 2) % 4]
        ocr_failures = 1 if index % 5 == 0 else 0
        qr_mismatch = index % 6 == 0
        qr_exhaustions = 1 if index % 11 == 0 else 0
        blur_start = 50 + (index % 9) * 17
        blur = ((blur_start, blur_start + 3),) if stress >= 2 else ()
        focus_frames = (0, 0, 10, 18)[stress]
        focus_dropout = (0.0, 0.0, 0.28, 0.42)[stress]
        focus_jitter = (0.0, 0.0, 7.0, 12.0)[stress]
        focus_penalty = (0.0, 0.0, 0.10, 0.16)[stress]
        distance_dropouts = ((blur_start + 7, blur_start + 13),) if stress >= 3 else ()

        scenarios.append(
            sim.ScenarioConfig(
                name=f"sweep_{index:03d}_{start_name}_t{target_gong}_l{latency}",
                description=(
                    f"Sweep case {index}: start={start_name}, target={target_gong}, "
                    f"label_facing={label_facing:g}, latency={latency}, stress={stress}."
                ),
                seed=seed + index * 31,
                start_x_m=sx,
                start_y_m=sy,
                start_yaw_deg=yaw,
                label_facing_deg=label_facing,
                target_gong_id=target_gong,
                action_key="pk" if index % 3 else "cj",
                detection_latency_frames=latency,
                detection_jitter_px=jitter,
                pillar_dropout=dropout_scale * 0.75,
                label_dropout=dropout_scale,
                gong_dropout=dropout_scale,
                qrcode_dropout=dropout_scale,
                false_label_rate=0.04 if stress >= 2 else 0.0,
                false_gong_rate=0.05 if stress >= 2 else 0.0,
                distance_mode=distance_mode,
                ocr_failures_before_success=ocr_failures,
                qr_exhaustions_before_success=qr_exhaustions,
                qr_mismatch_first=qr_mismatch,
                add_decoys=stress >= 2,
                lower_confidence=stress >= 2,
                camera_blur_bursts=blur,
                focus_warmup_frames=focus_frames,
                focus_warmup_dropout=focus_dropout,
                focus_warmup_extra_jitter_px=focus_jitter,
                focus_warmup_confidence_penalty=focus_penalty,
                distance_dropout_bursts=distance_dropouts,
                max_frames=(720, 900, 1100, 1500)[stress],
            )
        )
    return scenarios


def run_sweep(
    count: int,
    seed: int,
    output_dir: Path,
    failure_reports: int = 8,
    max_frames: int | None = None,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_sweep_scenarios(count=count, seed=seed)
    runs = sim.run_scenarios(scenarios, quiet=True, max_frames_override=max_frames)
    rows = [summarize_run(run) for run in runs]
    (output_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "index.html").write_text(render_html(rows), encoding="utf-8")
    failures = [run for run in runs if not run.success]
    if failures and failure_reports > 0:
        reports_dir = output_dir / "failure_reports"
        for run in failures[:failure_reports]:
            sim.write_outputs([run], reports_dir / run.config.name)
    return rows


def summarize_run(run) -> dict[str, Any]:
    commands = [record.get("command") for record in run.records if record.get("command")]
    turn_count = sum(1 for command in commands if str(command).startswith(("cw", "cc")))
    move_count = sum(1 for command in commands if str(command).startswith(("fw", "bw", "mv")))
    stop_count = sum(1 for command in commands if command == "st")
    min_wall = min((record.get("nearest_wall_cm", 999.0) for record in run.records), default=999.0)
    final_context = run.records[-1].get("context", {}) if run.records else {}
    return {
        "name": run.config.name,
        "success": run.success,
        "final_state": run.final_state,
        "frames": len(run.records),
        "turn_ratio": round(turn_count / max(1, len(commands)), 3),
        "move_count": move_count,
        "turn_count": turn_count,
        "stop_count": stop_count,
        "min_wall_cm": round(min_wall, 1),
        "warnings": run.warnings,
        "last_error": final_context.get("last_error"),
        "target_gong_id": run.config.target_gong_id,
        "start": {
            "x_m": round(run.config.start_x_m, 3),
            "y_m": round(run.config.start_y_m, 3),
            "yaw_deg": round(run.config.start_yaw_deg, 1),
        },
        "label_facing_deg": run.config.label_facing_deg,
        "latency_frames": run.config.detection_latency_frames,
        "jitter_px": run.config.detection_jitter_px,
        "distance_mode": run.config.distance_mode,
        "dropouts": {
            "pillar": run.config.pillar_dropout,
            "label": run.config.label_dropout,
            "gong": run.config.gong_dropout,
            "qrcode": run.config.qrcode_dropout,
        },
        "state_counts": run.state_counts,
        "command_counts": run.command_counts,
    }


def render_html(rows: list[dict[str, Any]]) -> str:
    success_count = sum(1 for row in rows if row["success"])
    frames = [row["frames"] for row in rows if row["success"]]
    median_frames = statistics.median(frames) if frames else 0
    table = "\n".join(render_row(row) for row in rows)
    generated = time.strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Combat Robot Motion Sweep</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 0; background: #f5f7fa; color: #17202a; }}
    header, main {{ padding: 18px 24px; }}
    header {{ background: #fff; border-bottom: 1px solid #d9e1ea; }}
    h1 {{ margin: 0 0 8px; font-size: 22px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; }}
    th, td {{ border: 1px solid #d9e1ea; padding: 6px 7px; font-size: 12px; vertical-align: top; }}
    th {{ background: #eef3f8; text-align: left; }}
    .ok {{ color: #0b6b35; font-weight: 700; }}
    .bad {{ color: #a32121; font-weight: 700; }}
    .warn {{ color: #8a4b00; }}
    code {{ background: #eef3f8; padding: 1px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
<header>
  <h1>Combat Robot Motion Sweep</h1>
  <div>Generated {html.escape(generated)}. Success {success_count}/{len(rows)}. Median success frames: {median_frames}.</div>
</header>
<main>
  <table>
    <thead>
      <tr><th>Case</th><th>Status</th><th>Frames</th><th>Start</th><th>Stress</th><th>Motion</th><th>Final / Warnings</th></tr>
    </thead>
    <tbody>{table}</tbody>
  </table>
</main>
</body>
</html>
"""


def render_row(row: dict[str, Any]) -> str:
    status = '<span class="ok">PASS</span>' if row["success"] else '<span class="bad">FAIL</span>'
    warnings = "<br>".join(html.escape(item) for item in row["warnings"]) or "none"
    start = row["start"]
    return (
        "<tr>"
        f"<td><code>{html.escape(row['name'])}</code><br>target={row['target_gong_id']} label={row['label_facing_deg']}</td>"
        f"<td>{status}<br>{html.escape(row['final_state'])}</td>"
        f"<td>{row['frames']}</td>"
        f"<td>x={start['x_m']} y={start['y_m']} yaw={start['yaw_deg']}</td>"
        f"<td>lat={row['latency_frames']} jitter={row['jitter_px']}<br>dist={html.escape(row['distance_mode'])}</td>"
        f"<td>turn={row['turn_count']} move={row['move_count']} stop={row['stop_count']}<br>turn_ratio={row['turn_ratio']} min_wall={row['min_wall_cm']}cm</td>"
        f"<td class=\"warn\">last_error={html.escape(str(row['last_error']))}<br>{warnings}</td>"
        "</tr>"
    )


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run randomized dry-run motion sweep scenarios.")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=260703)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "motion_sweep" / time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--failure-reports", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=None, help="Override max frames for every generated scenario.")
    parser.add_argument("--fail-on-failure", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = run_sweep(
        args.count,
        args.seed,
        args.out_dir,
        failure_reports=args.failure_reports,
        max_frames=args.max_frames,
    )
    success = sum(1 for row in rows if row["success"])
    print(f"motion sweep: {success}/{len(rows)} success")
    print(f"summary: {args.out_dir / 'summary.json'}")
    print(f"html: {args.out_dir / 'index.html'}")
    if args.fail_on_failure and success != len(rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
