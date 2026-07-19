#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/opt/combat_robot}"

install -m 0644 "$ROOT/systemd/combat-robot-debug-dashboard.service" /etc/systemd/system/combat-robot-debug-dashboard.service
install -m 0644 "$ROOT/systemd/combat-robot-scope-wifi.service" /etc/systemd/system/combat-robot-scope-wifi.service
install -m 0644 "$ROOT/systemd/combat-robot-usb-debug-net.service" /etc/systemd/system/combat-robot-usb-debug-net.service
install -m 0644 "$ROOT/systemd/combat-robot-ethernet-debug-net.service" /etc/systemd/system/combat-robot-ethernet-debug-net.service
install -m 0644 "$ROOT/systemd/combat-robot-ethernet-debug-net.timer" /etc/systemd/system/combat-robot-ethernet-debug-net.timer
chmod +x "$ROOT/scripts/phase19_debug_dashboard.py"
chmod +x "$ROOT/scripts/setup_scope_wifi.sh"
chmod +x "$ROOT/scripts/setup_usb_debug_net.sh"
chmod +x "$ROOT/scripts/setup_ethernet_debug_net.sh"

systemctl daemon-reload
systemctl enable combat-robot-debug-dashboard.service
systemctl enable combat-robot-scope-wifi.service
systemctl enable combat-robot-usb-debug-net.service
systemctl enable combat-robot-ethernet-debug-net.service
systemctl enable combat-robot-ethernet-debug-net.timer
systemctl restart combat-robot-debug-dashboard.service
systemctl restart combat-robot-scope-wifi.service || true
systemctl restart combat-robot-usb-debug-net.service || true
systemctl restart combat-robot-ethernet-debug-net.service || true
systemctl restart combat-robot-ethernet-debug-net.timer || true

echo "debug dashboard enabled: http://<board-ip>:10032"
echo "scope wifi service enabled; inspect with: journalctl -u combat-robot-scope-wifi.service -n 50 --no-pager"
echo "usb debug network enabled; try: http://192.168.0.2:10032 when USB gadget is connected"
echo "ethernet direct debug address enabled; try: http://192.168.100.2:10032 with PC set to 192.168.100.1/24"
