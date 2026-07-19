#!/usr/bin/env python3
from __future__ import annotations

import argparse
import functools
import html
import json
import math
import random
import sys
import threading
import time
import webbrowser
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import phase17_visual_simulator as sim

from combat_robot.control.motion_primitives import MotionPrimitives
from combat_robot.control.serial_comm import SerialComm, SerialConfig
from combat_robot.task.state_machine import CombatStateMachine, StateStepInput, TaskState


TERMINAL_STATES = {TaskState.SUCCESS, TaskState.ERROR, TaskState.SAFE_STOP}


class LiveHandler(SimpleHTTPRequestHandler):
    payload_lock = threading.Lock()
    payload: dict[str, Any] = {}

    @classmethod
    def set_payload(cls, payload: dict[str, Any]) -> None:
        with cls.payload_lock:
            cls.payload = payload

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/live_state.json":
            with self.payload_lock:
                body = json.dumps(self.payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:
        return


class LiveSimulation:
    def __init__(
        self,
        config: sim.ScenarioConfig,
        output_dir: Path,
        max_frames: int | None = None,
        *,
        blind_commit_calibrated: bool = False,
    ):
        self.config = config if max_frames is None else sim.replace(config, max_frames=max_frames)
        self.output_dir = output_dir
        self.phase15 = sim.load_phase15_helpers()
        self.settings = self.phase15.load_runtime_settings(ROOT)
        self.motion_config = self.phase15.build_motion_config(self.settings["thresholds"])
        self.motion_config = sim.replace(
            self.motion_config,
            pose_guard_focal_px=sim.FOCAL_PX,
            pose_guard_range_offset_cm=0.0,
        )
        if blind_commit_calibrated:
            self.motion_config = sim.blind_commit_calibrated_config(self.motion_config)
        self.run_index = 0
        self.reset()

    def reset(self) -> None:
        self.rng = random.Random(self.config.seed + self.run_index * 9973)
        self.robot = SerialComm(SerialConfig(dry_run=True))
        self.motion = MotionPrimitives(self.robot, self.motion_config)
        context = self.phase15.build_task_context(self.settings["thresholds"])
        self.machine = CombatStateMachine(self.robot, self.motion, context=context)
        self.pose = sim.Pose(self.config.start_x_m, self.config.start_y_m, math.radians(self.config.start_yaw_deg))
        self.pose_history = [self.pose.copy()]
        self.objects = sim.make_world_objects(self.config)
        self.counters = sim.SimCounters()
        self.records: list[dict[str, Any]] = []
        self.frame_index = 0
        self.started_at = time.time()
        self.finished = False
        self.final_state: str | None = None
        self.warnings: list[str] = []

    def step(self) -> dict[str, Any]:
        if self.finished:
            return self.payload()

        delayed_index = max(0, len(self.pose_history) - 1 - max(0, self.config.detection_latency_frames))
        delayed_pose = self.pose_history[delayed_index]
        detections = sim.project_detections(self.config, delayed_pose, self.objects, self.rng, self.frame_index)
        distance = sim.make_distance_observation(self.config, self.pose, delayed_pose, detections, self.frame_index)
        ocr_task = sim.make_ocr_task(self.config, self.counters, self.machine.state, distance)
        qr_result = sim.make_qr_result(self.config, self.counters, self.machine.state, detections, distance)
        hit = sim.make_hit_result(self.config, self.counters, self.machine.state)

        step_input = StateStepInput(detections=detections, distance=distance, ocr_task=ocr_task, qr_result=qr_result, hit=hit)
        pose_before = self.pose.copy()
        result = self.machine.step(step_input)
        self.pose = sim.apply_command(self.pose, result.command, self.config.field_m, sim.SimKinematics())
        self.pose_history.append(self.pose.copy())

        record = {
            "frame": self.frame_index,
            "previous_state": result.previous_state.value,
            "state": result.state.value,
            "reason": result.reason,
            "motion": sim.motion_to_dict(result.motion),
            "command": result.command,
            "pose_before": pose_before.to_dict(),
            "pose_after": self.pose.to_dict(),
            "detections": [sim.detection_to_dict(det) for det in detections],
            "distance": distance.to_dict() if distance else None,
            "ocr": sim.task_to_dict(ocr_task),
            "qr": sim.qr_to_dict(qr_result),
            "hit": hit,
            "context": result.context_snapshot,
            "nearest_wall_cm": round(sim.nearest_wall_cm(self.pose, self.config.field_m), 1),
        }
        self.records.append(record)
        self.frame_index += 1

        if result.state in TERMINAL_STATES or self.frame_index >= self.config.max_frames:
            self.finished = True
            self.final_state = record["state"]
            self.warnings = sim.analyze_run(self.config, self.records)
        return self.payload()

    def payload(self) -> dict[str, Any]:
        command_counts = Counter(record["command"] or "(none)" for record in self.records)
        state_counts = Counter(record["state"] for record in self.records)
        latest = self.records[-1] if self.records else None
        return {
            "run_index": self.run_index,
            "running": not self.finished,
            "success": latest is not None and latest["state"] == TaskState.SUCCESS.value,
            "scenario": {
                "name": self.config.name,
                "description": self.config.description,
                "max_frames": self.config.max_frames,
                "field_m": self.config.field_m,
                "detection_latency_frames": self.config.detection_latency_frames,
                "pillar_dropout": self.config.pillar_dropout,
                "label_dropout": self.config.label_dropout,
                "gong_dropout": self.config.gong_dropout,
                "qrcode_dropout": self.config.qrcode_dropout,
            },
            "frame": self.frame_index,
            "elapsed_s": round(time.time() - self.started_at, 2),
            "latest": latest,
            "records": self.records[-180:],
            "objects": [object_to_dict(obj) for obj in self.objects],
            "command_counts": dict(command_counts),
            "state_counts": dict(state_counts),
            "warnings": self.warnings,
            "final_state": self.final_state,
        }

    def write_payload(self, payload: dict[str, Any]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        LiveHandler.set_payload(payload)

        if payload["latest"] is not None:
            with (self.output_dir / "live_frames.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload["latest"], ensure_ascii=False, sort_keys=True) + "\n")


def object_to_dict(obj: sim.WorldObject) -> dict[str, Any]:
    return {
        "name": obj.name,
        "cls": obj.cls,
        "x": obj.x,
        "y": obj.y,
        "width_m": obj.width_m,
        "height_m": obj.height_m,
        "depth_m": obj.depth_m,
        "facing_deg": obj.facing_deg,
        "gong_id": obj.gong_id,
    }


def write_live_html(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(render_live_html(), encoding="utf-8")


def render_live_html() -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Combat Robot Realtime Simulator</title>
  <style>
    :root {{ color-scheme: light; --line:#d6dee8; --text:#18212b; --muted:#5f6b78; --ok:#0b6b35; --bad:#9f2424; --blue:#1f6fd1; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Arial, "Microsoft YaHei", sans-serif; color: var(--text); background: #f5f7fa; }}
    header {{ height: 64px; display: flex; align-items: center; gap: 18px; padding: 0 20px; background: #fff; border-bottom: 1px solid var(--line); }}
    h1 {{ font-size: 18px; margin: 0; font-weight: 700; }}
    main {{ padding: 16px 20px 28px; }}
    .status {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; color: var(--muted); font-size: 13px; }}
    .pill {{ border: 1px solid var(--line); background: #fff; padding: 5px 8px; border-radius: 6px; }}
    .ok {{ color: var(--ok); font-weight: 700; }}
    .bad {{ color: var(--bad); font-weight: 700; }}
    .layout {{ display: grid; grid-template-columns: minmax(380px, 0.95fr) minmax(420px, 1.05fr); gap: 14px; align-items: start; }}
    .panel {{ background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 12px; }}
    .panel h2 {{ margin: 0 0 10px; font-size: 15px; }}
    canvas {{ width: 100%; height: auto; display: block; background: #fbfcfd; border: 1px solid var(--line); border-radius: 6px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px; }}
    .metric {{ border: 1px solid var(--line); border-radius: 6px; padding: 8px; min-height: 56px; }}
    .metric .label {{ color: var(--muted); font-size: 12px; }}
    .metric .value {{ margin-top: 4px; font-size: 18px; font-weight: 700; overflow-wrap: anywhere; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 6px 5px; font-size: 12px; text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 700; }}
    code {{ background: #eef3f8; padding: 1px 4px; border-radius: 4px; }}
    .two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }}
    .warn {{ color: #8a4b00; font-size: 13px; }}
    @media (max-width: 980px) {{ .layout, .two {{ grid-template-columns: 1fr; }} .metrics {{ grid-template-columns: 1fr 1fr; }} }}
  </style>
</head>
<body>
<header>
  <h1>Combat Robot Realtime Simulator</h1>
  <div class="status" id="status"></div>
</header>
<main>
  <div class="layout">
    <section class="panel">
      <h2>Field</h2>
      <canvas id="field" width="640" height="640"></canvas>
    </section>
    <section class="panel">
      <h2>Camera</h2>
      <canvas id="camera" width="640" height="480"></canvas>
    </section>
  </div>
  <div class="two">
    <section class="panel">
      <h2>State</h2>
      <div class="metrics">
        <div class="metric"><div class="label">Frame</div><div class="value" id="frame">-</div></div>
        <div class="metric"><div class="label">State</div><div class="value" id="state">-</div></div>
        <div class="metric"><div class="label">Command</div><div class="value" id="command">-</div></div>
        <div class="metric"><div class="label">Pose</div><div class="value" id="pose">-</div></div>
        <div class="metric"><div class="label">Nearest Wall</div><div class="value" id="wall">-</div></div>
        <div class="metric"><div class="label">Run</div><div class="value" id="run">-</div></div>
      </div>
      <div id="reason"></div>
      <div class="warn" id="warnings"></div>
    </section>
    <section class="panel">
      <h2>Timeline</h2>
      <table>
        <thead><tr><th>Frame</th><th>State</th><th>Command</th><th>Detections</th></tr></thead>
        <tbody id="timeline"></tbody>
      </table>
    </section>
  </div>
</main>
<script>
const field = document.getElementById('field');
const fctx = field.getContext('2d');
const camera = document.getElementById('camera');
const cctx = camera.getContext('2d');
const colors = {{ pillar:'#c9412f', label:'#f0b429', gong:'#d09a35', qrcode:'#1f6fd1', paper:'#98a6b7', round:'#8796aa' }};

function sx(x, fieldM) {{ return 50 + x * (540 / fieldM); }}
function sy(y, fieldM) {{ return 590 - y * (540 / fieldM); }}

function drawField(data) {{
  const latest = data.latest;
  const fieldM = data.scenario.field_m || 2.5;
  fctx.clearRect(0, 0, field.width, field.height);
  fctx.fillStyle = '#ffffff';
  fctx.fillRect(50, 50, 540, 540);
  fctx.strokeStyle = '#25364a';
  fctx.lineWidth = 2;
  fctx.strokeRect(50, 50, 540, 540);
  fctx.strokeStyle = '#edf1f5';
  fctx.lineWidth = 1;
  for (let i = 1; i < 5; i++) {{
    const p = 50 + i * 108;
    fctx.beginPath(); fctx.moveTo(p, 50); fctx.lineTo(p, 590); fctx.stroke();
    fctx.beginPath(); fctx.moveTo(50, p); fctx.lineTo(590, p); fctx.stroke();
  }}
  for (const obj of data.objects || []) drawObject(obj, fieldM);
  const records = data.records || [];
  if (records.length > 1) {{
    fctx.strokeStyle = '#1f6fd1';
    fctx.lineWidth = 3;
    fctx.beginPath();
    records.forEach((r, idx) => {{
      const p = r.pose_after;
      const x = sx(p.x_m, fieldM), y = sy(p.y_m, fieldM);
      if (idx === 0) fctx.moveTo(x, y); else fctx.lineTo(x, y);
    }});
    fctx.stroke();
  }}
  if (latest) drawRobot(latest.pose_after, fieldM, latest.state === 'success' ? '#0b6b35' : '#a32121');
}}

function drawObject(obj, fieldM) {{
  const x = sx(obj.x, fieldM), y = sy(obj.y, fieldM);
  const scale = 540 / fieldM;
  fctx.save();
  if (obj.cls === 'pillar') {{
    fctx.fillStyle = colors.pillar;
    fctx.strokeStyle = '#7a1e14';
    fctx.fillRect(x - obj.width_m * scale / 2, y - obj.depth_m * scale / 2, obj.width_m * scale, obj.depth_m * scale);
    fctx.strokeRect(x - obj.width_m * scale / 2, y - obj.depth_m * scale / 2, obj.width_m * scale, obj.depth_m * scale);
    label('pillar', x + 14, y - 12);
  }} else if (obj.cls === 'label') {{
    const rad = obj.facing_deg * Math.PI / 180;
    fctx.strokeStyle = colors.label;
    fctx.lineWidth = 6;
    fctx.beginPath(); fctx.moveTo(x, y); fctx.lineTo(x + Math.cos(rad) * 32, y - Math.sin(rad) * 32); fctx.stroke();
    label('label', x + Math.cos(rad) * 36, y - Math.sin(rad) * 36);
  }} else if (obj.cls === 'gong') {{
    fctx.fillStyle = colors.gong;
    fctx.strokeStyle = '#5d3b0b';
    fctx.lineWidth = 2;
    fctx.beginPath(); fctx.arc(x, y, obj.width_m * scale / 2, 0, Math.PI * 2); fctx.fill(); fctx.stroke();
    label('gong' + obj.gong_id, x - 18, y + 4);
  }} else {{
    fctx.fillStyle = colors[obj.cls] || '#9aa8b8';
    fctx.beginPath(); fctx.arc(x, y, Math.max(8, obj.width_m * scale / 2), 0, Math.PI * 2); fctx.fill();
    label(obj.name, x + 10, y);
  }}
  fctx.restore();
}}

function drawRobot(pose, fieldM, color) {{
  const x = sx(pose.x_m, fieldM), y = sy(pose.y_m, fieldM);
  const yaw = pose.yaw_deg * Math.PI / 180;
  const tip = [x + Math.cos(yaw) * 18, y - Math.sin(yaw) * 18];
  const left = [x + Math.cos(yaw + 2.45) * 12, y - Math.sin(yaw + 2.45) * 12];
  const right = [x + Math.cos(yaw - 2.45) * 12, y - Math.sin(yaw - 2.45) * 12];
  fctx.fillStyle = color;
  fctx.beginPath(); fctx.moveTo(tip[0], tip[1]); fctx.lineTo(left[0], left[1]); fctx.lineTo(right[0], right[1]); fctx.closePath(); fctx.fill();
}}

function label(text, x, y) {{
  fctx.fillStyle = '#17202a';
  fctx.font = '12px Arial';
  fctx.fillText(text, x, y);
}}

function drawCamera(data) {{
  const latest = data.latest;
  cctx.clearRect(0, 0, camera.width, camera.height);
  cctx.fillStyle = '#111821';
  cctx.fillRect(0, 0, camera.width, camera.height);
  cctx.strokeStyle = '#465466';
  cctx.lineWidth = 1;
  cctx.beginPath(); cctx.moveTo(320, 0); cctx.lineTo(320, 480); cctx.stroke();
  if (!latest) return;
  for (const det of latest.detections || []) {{
    const b = det.bbox;
    cctx.strokeStyle = colors[det.class] || '#ffffff';
    cctx.lineWidth = 2;
    cctx.strokeRect(b[0], b[1], Math.max(1, b[2] - b[0]), Math.max(1, b[3] - b[1]));
    cctx.fillStyle = cctx.strokeStyle;
    cctx.font = '13px Arial';
    cctx.fillText(`${{det.class}} ${{Number(det.confidence).toFixed(2)}}`, b[0] + 3, Math.max(14, b[1] - 4));
  }}
}}

function updateText(data) {{
  const latest = data.latest || {{}};
  const pose = latest.pose_after || {{}};
  const status = data.running ? '<span class="pill">RUNNING</span>' : (data.success ? '<span class="pill ok">SUCCESS</span>' : '<span class="pill bad">STOPPED</span>');
  document.getElementById('status').innerHTML = `${{status}}<span class="pill">${{data.scenario.name}}</span><span class="pill">elapsed ${{data.elapsed_s}}s</span><span class="pill">latency ${{data.scenario.detection_latency_frames}} frames</span>`;
  document.getElementById('frame').textContent = data.frame;
  document.getElementById('state').textContent = latest.state || '-';
  document.getElementById('command').textContent = latest.command || '(none)';
  document.getElementById('pose').textContent = pose.x_m === undefined ? '-' : `x=${{pose.x_m}} y=${{pose.y_m}} yaw=${{pose.yaw_deg}}`;
  document.getElementById('wall').textContent = latest.nearest_wall_cm === undefined ? '-' : `${{latest.nearest_wall_cm}} cm`;
  document.getElementById('run').textContent = data.run_index;
  const motion = latest.motion || {{}};
  document.getElementById('reason').innerHTML = `<code>${{escapeHtml(latest.reason || '')}}</code><br><span style="color:#5f6b78">${{escapeHtml(motion.action || '')}} ${{escapeHtml(motion.reason || '')}}</span>`;
  document.getElementById('warnings').textContent = (data.warnings || []).join(' | ');
}}

function updateTimeline(data) {{
  const rows = (data.records || []).slice(-24).reverse().map(r => {{
    const dets = (r.detections || []).slice(0, 4).map(d => `${{d.class}}:${{Number(d.confidence).toFixed(2)}}`).join(', ');
    return `<tr><td>${{r.frame}}</td><td>${{escapeHtml(r.state)}}</td><td><code>${{escapeHtml(r.command || '(none)')}}</code></td><td>${{escapeHtml(dets)}}</td></tr>`;
  }}).join('');
  document.getElementById('timeline').innerHTML = rows;
}}

function escapeHtml(value) {{
  return String(value).replace(/[&<>"']/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}}[ch]));
}}

async function refresh() {{
  try {{
    const response = await fetch('live_state.json?ts=' + Date.now(), {{ cache: 'no-store' }});
    const data = await response.json();
    drawField(data);
    drawCamera(data);
    updateText(data);
    updateTimeline(data);
  }} catch (error) {{
    document.getElementById('status').innerHTML = '<span class="pill bad">waiting for simulator</span>';
  }}
}}

setInterval(refresh, 180);
refresh();
</script>
</body>
</html>
"""


def serve_directory(output_dir: Path, host: str, port: int) -> ThreadingHTTPServer:
    handler = functools.partial(LiveHandler, directory=str(output_dir))
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def choose_scenario(name: str) -> sim.ScenarioConfig:
    scenarios = {scenario.name: scenario for scenario in sim.build_default_scenarios()}
    if name not in scenarios:
        raise SystemExit(f"unknown scenario: {name}. available: {', '.join(sorted(scenarios))}")
    return scenarios[name]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a live browser visualization of the dry-run combat simulator.")
    parser.add_argument("--scenario", default="label_behind_requires_orbit", help="Scenario name from phase17_visual_simulator.py.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "visual_simulator_live" / "latest")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--loop", action="store_true", help="Restart the scenario after terminal state.")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically.")
    parser.add_argument(
        "--blind-commit-calibrated",
        action="store_true",
        help="Use the same QR metric blind-commit calibration as the offline simulator.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = choose_scenario(args.scenario)
    output_dir = args.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_live_html(output_dir)

    live = LiveSimulation(
        config,
        output_dir,
        max_frames=args.max_frames,
        blind_commit_calibrated=args.blind_commit_calibrated,
    )
    live.write_payload(live.payload())
    server = serve_directory(output_dir, args.host, args.port)
    url = f"http://{args.host}:{server.server_port}/index.html"
    print(f"Realtime simulator: {url}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    if not args.no_open:
        webbrowser.open(url)

    frame_delay = 1.0 / max(0.5, args.fps)
    try:
        while True:
            payload = live.step()
            live.write_payload(payload)
            if live.finished:
                if not args.loop:
                    break
                time.sleep(max(1.0, frame_delay * 6.0))
                live.run_index += 1
                live.reset()
                live.write_payload(live.payload())
            time.sleep(frame_delay)
    except KeyboardInterrupt:
        return 130
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
