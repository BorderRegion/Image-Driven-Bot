#!/usr/bin/env bash
set -euo pipefail

IFACE="${COMBAT_ROBOT_USB_DEBUG_IFACE:-usb0}"
ADDR_CIDR="${COMBAT_ROBOT_USB_DEBUG_ADDR_CIDR:-192.168.0.2/24}"
DHCP_RANGE="${COMBAT_ROBOT_USB_DEBUG_DHCP_RANGE:-192.168.0.10,192.168.0.30,12h}"
DNSMASQ_CONF="${COMBAT_ROBOT_USB_DEBUG_DNSMASQ_CONF:-/run/combat_robot_usb_debug_dnsmasq.conf}"
DNSMASQ_PID="${COMBAT_ROBOT_USB_DEBUG_DNSMASQ_PID:-/run/combat_robot_usb_debug_dnsmasq.pid}"

log() {
  echo "[usb-debug-net] $*"
}

if [ ! -e "/sys/class/net/${IFACE}" ]; then
  log "${IFACE} not found; USB gadget/debug network is not available"
  exit 0
fi

ip link set "${IFACE}" up || true
if ! ip -o -4 addr show dev "${IFACE}" | grep -q "${ADDR_CIDR%/*}/"; then
  ip addr flush dev "${IFACE}" || true
  ip addr add "${ADDR_CIDR}" dev "${IFACE}"
fi

log "${IFACE} configured at ${ADDR_CIDR}"
log "debug dashboard URL on USB network: http://${ADDR_CIDR%/*}:10032"

if command -v dnsmasq >/dev/null 2>&1; then
  if [ -f "${DNSMASQ_PID}" ]; then
    kill "$(cat "${DNSMASQ_PID}")" 2>/dev/null || true
    rm -f "${DNSMASQ_PID}"
  fi
  cat >"${DNSMASQ_CONF}" <<EOF
interface=${IFACE}
bind-interfaces
dhcp-range=${DHCP_RANGE}
dhcp-option=3
dhcp-option=6
EOF
  if dnsmasq --conf-file="${DNSMASQ_CONF}" --pid-file="${DNSMASQ_PID}"; then
    log "DHCP enabled on ${IFACE}: ${DHCP_RANGE}"
  else
    log "failed to start dnsmasq on ${IFACE}; static PC IP 192.168.0.1/24 is still usable"
  fi
else
  log "dnsmasq not found; set PC USB adapter static IP to 192.168.0.1/24"
fi
