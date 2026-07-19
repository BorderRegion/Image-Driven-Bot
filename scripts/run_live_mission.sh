#!/usr/bin/env bash
set -euo pipefail

cd /opt/combat_robot

LOCK_FILE="${COMBAT_ROBOT_MISSION_LOCK:-/tmp/combat_robot_mission.lock}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "combat robot mission already running; skip duplicate start" >&2
  exit 0
fi
# Tell phase15 the launcher already holds the flock via inherited fd 9.
export COMBAT_ROBOT_MISSION_LOCK_HELD=1
export COMBAT_ROBOT_MISSION_LOCK="${LOCK_FILE}"

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # shellcheck disable=SC1091
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

boot_id="$(cat /proc/sys/kernel/random/boot_id 2>/dev/null | cut -c1-8 || true)"
if [ -z "${boot_id}" ]; then
  boot_id="unknown"
fi
uptime_cs="$(awk '{ printf("%010d", $1 * 100) }' /proc/uptime 2>/dev/null || true)"
if [ -z "${uptime_cs}" ]; then
  uptime_cs="$(date +%s)"
fi
run_id="${COMBAT_ROBOT_RUN_ID:-boot_${boot_id}_mono_${uptime_cs}_pid_$$}"
out_dir="${COMBAT_ROBOT_MISSION_OUT_DIR:-/opt/combat_robot/logs/phase15_live_mission/${run_id}}"

exec env PYTHONPATH=src python3 scripts/phase15_combat_live_mission.py \
  --live \
  --i-understand-this-can-move-robot \
  --operator-confirms-robot-is-safe \
  --source "${COMBAT_ROBOT_CAMERA_SOURCE:-/dev/video0}" \
  --width "${COMBAT_ROBOT_CAMERA_WIDTH:-1280}" \
  --height "${COMBAT_ROBOT_CAMERA_HEIGHT:-720}" \
  --fps "${COMBAT_ROBOT_CAMERA_FPS:-30}" \
  --fourcc "${COMBAT_ROBOT_CAMERA_FOURCC:-MJPG}" \
  --frames "${COMBAT_ROBOT_MISSION_FRAMES:-3000}" \
  --max-seconds "${COMBAT_ROBOT_MISSION_MAX_SECONDS:-900}" \
  --save-every "${COMBAT_ROBOT_MISSION_SAVE_EVERY:-3}" \
  --out-dir "${out_dir}"
