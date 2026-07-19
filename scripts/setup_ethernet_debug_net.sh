#!/usr/bin/env bash
set -euo pipefail

IFACE="${COMBAT_ROBOT_ETH_DEBUG_IFACE:-}"
ADDR_CIDR="${COMBAT_ROBOT_ETH_DEBUG_ADDR_CIDR:-192.168.100.2/24}"
USB_ADDR_CIDR="${COMBAT_ROBOT_USB_DEBUG_ADDR_CIDR:-192.168.0.2/24}"

log() {
  echo "[ethernet-debug-net] $*"
}

choose_iface() {
  if [ -n "${IFACE}" ] && [ -e "/sys/class/net/${IFACE}" ]; then
    echo "${IFACE}"
    return 0
  fi
  for candidate in eth0 eth1; do
    if [ -e "/sys/class/net/${candidate}" ] && [ "$(cat "/sys/class/net/${candidate}/carrier" 2>/dev/null || echo 0)" = "1" ]; then
      echo "${candidate}"
      return 0
    fi
  done
  for candidate in eth0 eth1; do
    if [ -e "/sys/class/net/${candidate}" ]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

target_iface="$(choose_iface || true)"
if [ -z "${target_iface}" ]; then
  log "no eth0/eth1 interface found; ethernet debug address not configured"
  exit 0
fi

ip link set "${target_iface}" up || true

for candidate in eth0 eth1; do
  if [ -e "/sys/class/net/${candidate}" ] && [ "${candidate}" != "${target_iface}" ]; then
    ip addr del "${ADDR_CIDR}" dev "${candidate}" 2>/dev/null || true
  fi
  if [ -e "/sys/class/net/${candidate}" ]; then
    # Keep the USB debug address only on usb0. If it lands on an Ethernet
    # interface it creates a confusing route conflict for direct cable tests.
    ip addr del "${USB_ADDR_CIDR}" dev "${candidate}" 2>/dev/null || true
  fi
done

if ! ip -o -4 addr show dev "${target_iface}" | grep -q "${ADDR_CIDR%/*}/"; then
  ip addr add "${ADDR_CIDR}" dev "${target_iface}" || true
fi

log "${target_iface} debug address configured at ${ADDR_CIDR}"
log "direct cable dashboard URL: http://${ADDR_CIDR%/*}:10032"

if command -v arping >/dev/null 2>&1; then
  arping -q -c 2 -A -I "${target_iface}" "${ADDR_CIDR%/*}" 2>/dev/null || true
  arping -q -c 2 -U -I "${target_iface}" "${ADDR_CIDR%/*}" 2>/dev/null || true
fi
