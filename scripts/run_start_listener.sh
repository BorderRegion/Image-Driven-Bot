#!/usr/bin/env bash
set -euo pipefail

cd /opt/combat_robot

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # shellcheck disable=SC1091
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

ports="${COMBAT_ROBOT_START_PORTS:-${COMBAT_ROBOT_START_PORT:-/dev/ttyAMA0}}"
extra_args=()
if [ "${COMBAT_ROBOT_ALLOW_CONSOLE_PORTS:-1}" = "1" ]; then
  extra_args+=(--allow-console-ports)
fi

exec env PYTHONPATH=src python3 scripts/phase14_start_signal_daemon.py \
  --root /opt/combat_robot \
  --ports "${ports}" \
  --baud "${COMBAT_ROBOT_START_BAUD:-115200}" \
  --out-dir /opt/combat_robot/logs/start_listener \
  --once \
  --reset-input-on-open \
  --heartbeat-on-open \
  --heartbeat-command "${COMBAT_ROBOT_HEARTBEAT_COMMAND:-??}" \
  --heartbeat-interval-s "${COMBAT_ROBOT_HEARTBEAT_INTERVAL_S:-2.0}" \
  --heartbeat-timeout-s "${COMBAT_ROBOT_HEARTBEAT_TIMEOUT_S:-2.0}" \
  --heartbeat-max-missed "${COMBAT_ROBOT_HEARTBEAT_MAX_MISSED:-3}" \
  --start-on-heartbeat-ok \
  --startup-drain-s "${COMBAT_ROBOT_STARTUP_DRAIN_S:-4.0}" \
  --ignore-start-window-s "${COMBAT_ROBOT_IGNORE_START_WINDOW_S:-0.0}" \
  "${extra_args[@]}" \
  --mission-command "${COMBAT_ROBOT_MISSION_COMMAND:-/opt/combat_robot/scripts/run_live_mission.sh}"
