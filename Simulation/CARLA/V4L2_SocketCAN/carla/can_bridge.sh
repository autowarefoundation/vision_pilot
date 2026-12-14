#!/usr/bin/env bash
#
# Carry a SocketCAN interface between the VisionPilot host and the CARLA host over UDP
# (cannelloni). Run it on BOTH hosts, each pointing at the other one:
#   VisionPilot host:  ./can_bridge.sh -r <carla-host-ip>   (or client/run.sh)
#   CARLA host:        ./can_bridge.sh -r <visionpilot-host-ip>   (or carla/run.sh -h <ip>)
# then run can_bridge.py on the CARLA host (run.sh starts it).
#
# Usage: ./can_bridge.sh -r remote-ip [-i vcan0] [-p port] [-t timeout_us]
#
# Needs: cannelloni (https://github.com/mguentner/cannelloni), sudo for the vcan
# interface, UDP <port> open both ways. Debug with can-utils: candump -td vcan0
#
set -euo pipefail

REMOTE=""
IFACE="vcan0"
PORT=20000
TIMEOUT_US=1000   # cannelloni batches frames for up to this long; keep small for control latency

while getopts "r:i:p:t:" opt; do
  case "$opt" in
    r) REMOTE="$OPTARG" ;;
    i) IFACE="$OPTARG" ;;
    p) PORT="$OPTARG" ;;
    t) TIMEOUT_US="$OPTARG" ;;
    *) grep '^# Usage' "$0"; exit 1 ;;
  esac
done

if [[ -z "$REMOTE" ]]; then
  grep '^# Usage' "$0"
  exit 1
fi

if ! command -v cannelloni >/dev/null 2>&1; then
  echo "[can-bridge] cannelloni not found (build it from https://github.com/mguentner/cannelloni)" >&2
  exit 1
fi

# 1. Make sure the virtual CAN interface exists and is up
if ! ip link show "$IFACE" >/dev/null 2>&1; then
  echo "[can-bridge] $IFACE not found, creating it (sudo required)..."
  sudo modprobe vcan
  sudo ip link add dev "$IFACE" type vcan
fi
if ! ip link show "$IFACE" | grep -q ',UP'; then
  sudo ip link set up "$IFACE"
fi

echo "[can-bridge] ${IFACE}  <->  udp://${REMOTE}:${PORT}"

# 2. Run the tunnel; restart if it exits
while true; do
  cannelloni -I "$IFACE" -R "$REMOTE" -r "$PORT" -l "$PORT" -t "$TIMEOUT_US" || true
  echo "[can-bridge] cannelloni exited, restarting in 2 s (Ctrl+C to stop)..."
  sleep 2
done
