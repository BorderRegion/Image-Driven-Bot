#!/usr/bin/env bash
set -euo pipefail

SSID="${SCOPE_WIFI_SSID:-scope}"
PASSWORD="${SCOPE_WIFI_PASSWORD:-}"
ADDR_CIDR="${SCOPE_WIFI_ADDR_CIDR:-10.32.0.1/24}"
DHCP_RANGE="${SCOPE_WIFI_DHCP_RANGE:-10.32.0.20,10.32.0.120,12h}"
IFACE="${SCOPE_WIFI_IFACE:-}"
CON_NAME="${SCOPE_WIFI_CONNECTION:-scope}"

if [ -z "${PASSWORD}" ]; then
  echo "SCOPE_WIFI_PASSWORD must be set" >&2
  exit 2
fi

log() {
  echo "[scope-wifi] $*"
}

find_wireless_iface() {
  if [ -n "${IFACE}" ] && [ -e "/sys/class/net/${IFACE}" ]; then
    echo "${IFACE}"
    return 0
  fi
  for path in /sys/class/net/*; do
    [ -e "${path}" ] || continue
    name="$(basename "${path}")"
    if [ -d "${path}/wireless" ] || [[ "${name}" == wl* ]]; then
      echo "${name}"
      return 0
    fi
  done
  return 1
}

iface="$(find_wireless_iface || true)"
if [ -z "${iface}" ]; then
  log "no wireless interface found; USB WiFi may lack a kernel driver"
  log "scope hotspot not started"
  exit 0
fi

log "using interface ${iface}"

if command -v hostapd >/dev/null 2>&1 && command -v dnsmasq >/dev/null 2>&1; then
  hostapd_conf="/run/combat_robot_scope_hostapd.conf"
  dnsmasq_conf="/run/combat_robot_scope_dnsmasq.conf"
  hostapd_pid="/run/combat_robot_scope_hostapd.pid"
  dnsmasq_pid="/run/combat_robot_scope_dnsmasq.pid"

  if [ -f "${hostapd_pid}" ]; then
    kill "$(cat "${hostapd_pid}")" 2>/dev/null || true
    rm -f "${hostapd_pid}"
  fi
  if [ -f "${dnsmasq_pid}" ]; then
    kill "$(cat "${dnsmasq_pid}")" 2>/dev/null || true
    rm -f "${dnsmasq_pid}"
  fi

  ip link set "${iface}" down || true
  ip addr flush dev "${iface}" || true
  ip addr add "${ADDR_CIDR}" dev "${iface}"
  ip link set "${iface}" up

  cat >"${hostapd_conf}" <<EOF
interface=${iface}
driver=nl80211
ssid=${SSID}
hw_mode=g
channel=6
wmm_enabled=1
auth_algs=1
wpa=2
wpa_passphrase=${PASSWORD}
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
EOF

  cat >"${dnsmasq_conf}" <<EOF
interface=${iface}
bind-interfaces
dhcp-range=${DHCP_RANGE}
EOF

  dnsmasq --conf-file="${dnsmasq_conf}" --pid-file="${dnsmasq_pid}"
  hostapd -B -P "${hostapd_pid}" "${hostapd_conf}"
  log "scope hotspot started via hostapd on ${ADDR_CIDR}"
  exit 0
fi

if command -v nmcli >/dev/null 2>&1; then
  nmcli radio wifi on || true
  nmcli device set "${iface}" managed yes || true
  nmcli connection delete "${CON_NAME}" >/dev/null 2>&1 || true
  nmcli connection add type wifi ifname "${iface}" con-name "${CON_NAME}" autoconnect yes ssid "${SSID}" >/dev/null
  nmcli connection modify "${CON_NAME}" \
    802-11-wireless.mode ap \
    802-11-wireless.band bg \
    802-11-wireless.channel 6 \
    wifi-sec.key-mgmt wpa-psk \
    wifi-sec.psk "${PASSWORD}" \
    ipv4.addresses "${ADDR_CIDR}" \
    ipv4.method shared \
    ipv6.method ignore
  if nmcli connection up "${CON_NAME}"; then
    log "scope hotspot started via NetworkManager on ${ADDR_CIDR}"
  else
    log "NetworkManager failed to start AP; driver may not support AP mode"
  fi
  exit 0
fi

log "neither hostapd nor nmcli is available; cannot start scope hotspot"
exit 0
