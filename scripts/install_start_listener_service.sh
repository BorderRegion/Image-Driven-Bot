#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/opt/combat_robot}"
SERVICE_NAME="combat-robot-start-listener.service"

install -m 0644 "$ROOT/systemd/$SERVICE_NAME" "/etc/systemd/system/$SERVICE_NAME"
chmod +x "$ROOT/scripts/run_start_listener.sh"
systemctl disable --now serial-getty@ttyAMA0.service || true
systemctl mask serial-getty@ttyAMA0.service || true
systemctl daemon-reload
systemctl enable "$SERVICE_NAME"

echo "$SERVICE_NAME enabled for next boot"
echo "serial-getty@ttyAMA0.service disabled and masked"
echo "To start now: systemctl start $SERVICE_NAME"
echo "To inspect logs: journalctl -u $SERVICE_NAME -f"
