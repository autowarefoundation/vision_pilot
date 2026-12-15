#!/usr/bin/env bash
#
# VisionPilot host side of the CARLA link. Runs, against the same CARLA host:
#   1. video: MJPEG stream from v4l2_streamer.py  ->  local v4l2loopback device
#   2. CAN:   local vcan interface  <->  CARLA host over UDP (cannelloni)
# The CARLA host runs carla/run.sh (spawn script, streamer, can_bridge.py) and its own
# cannelloni (carla/run.sh -h <this-host-ip>).
#
# Usage: ./run.sh [-h carla-host] [-p stream_port] [-d video_nr] [-W width -H height] [-f fps]
#                 [-i can_iface] [-c can_port] [-t can_timeout_us]
#   -h IP  CARLA host for both video and CAN (also --carla-host IP / --carla-host=IP;
#          default 192.168.100.130)
#   then set  source.v4l2_device = /dev/video<video_nr>  in vision_pilot.conf
#
# Needs: gst-launch-1.0 (gstreamer1.0-tools, -plugins-base, -plugins-good), v4l2loopback,
#        cannelloni, sudo (only to create /dev/video<nr> and the vcan interface).
#        UDP <can_port> open both ways. Debug CAN with can-utils: candump -td vcan0
# Stop:  Ctrl+C stops both.
#
set -euo pipefail
# Job control: each background loop gets its own process group, so cleanup() can stop
# a whole loop (shell + gst-launch / cannelloni) with one signal.
set -m

CARLA_HOST="192.168.100.130"
STREAM_PORT=5000
VIDEO_NR=10
WIDTH=""
HEIGHT=""
FPS=""
CAN_IFACE="vcan0"
CAN_PORT=20000
CAN_TIMEOUT_US=1000   # cannelloni batches frames for up to this long; keep small for control latency

usage() { sed -n '/^# Usage/,/^#   then/p' "$0"; exit 1; }

# getopts has no long options: rewrite --carla-host[=]IP to -h IP first.
args=()
while (( $# )); do
  case "$1" in
    --carla-host)
      (( $# >= 2 )) || { echo "[run] $1 needs the CARLA host IP" >&2; exit 1; }
      args+=(-h "$2"); shift 2 ;;
    --carla-host=*) args+=(-h "${1#*=}"); shift ;;
    --help) usage ;;
    *) args+=("$1"); shift ;;
  esac
done
set -- ${args[@]+"${args[@]}"}

while getopts "h:p:d:W:H:f:i:c:t:" opt; do
  case "$opt" in
    h) CARLA_HOST="$OPTARG" ;;
    p) STREAM_PORT="$OPTARG" ;;
    d) VIDEO_NR="$OPTARG" ;;
    W) WIDTH="$OPTARG" ;;
    H) HEIGHT="$OPTARG" ;;
    f) FPS="$OPTARG" ;;
    i) CAN_IFACE="$OPTARG" ;;
    c) CAN_PORT="$OPTARG" ;;
    t) CAN_TIMEOUT_US="$OPTARG" ;;
    *) usage ;;
  esac
done

DEVICE="/dev/video${VIDEO_NR}"

for tool in gst-launch-1.0 cannelloni; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "[run] $tool not found (see Needs: in $0)" >&2
    exit 1
  fi
done

# --- Setup (foreground, so a sudo password prompt works) -----------------------

# 1. v4l2loopback device
if [[ ! -e "$DEVICE" ]]; then
  echo "[run] $DEVICE not found, loading v4l2loopback (sudo required)..."
  if lsmod | grep -q '^v4l2loopback'; then
    echo "[run] v4l2loopback is loaded but $DEVICE is missing; unload it first:" >&2
    echo "      sudo modprobe -r v4l2loopback" >&2
    exit 1
  fi
  sudo modprobe v4l2loopback video_nr="$VIDEO_NR" card_label="CARLA" exclusive_caps=1
  sleep 1
fi

# 2. vcan interface
if ! ip link show "$CAN_IFACE" >/dev/null 2>&1; then
  echo "[run] $CAN_IFACE not found, creating it (sudo required)..."
  sudo modprobe vcan
  sudo ip link add dev "$CAN_IFACE" type vcan
fi
if ! ip link show "$CAN_IFACE" | grep -q ',UP'; then
  sudo ip link set up "$CAN_IFACE"
fi

# --- Run --------------------------------------------------------------------------

CAPS="video/x-raw,format=YUY2"
CONVERT="videoconvert"
if [[ -n "$WIDTH" && -n "$HEIGHT" ]]; then
  CONVERT="$CONVERT ! videoscale"
  CAPS="$CAPS,width=$WIDTH,height=$HEIGHT"
fi
if [[ -n "$FPS" ]]; then
  CONVERT="$CONVERT ! videorate"
  CAPS="$CAPS,framerate=${FPS}/1"
fi

video_pid=""
can_pid=""

cleanup() {
  trap - INT TERM EXIT
  echo "[run] stopping..."
  for pid in "$can_pid" "$video_pid"; do
    [[ -n "$pid" ]] && kill -INT -- "-$pid" 2>/dev/null || true
  done
  # Give gst-launch -e time to send EOS, then force.
  for _ in 1 2 3 4 5; do
    { [[ -n "$video_pid" ]] && kill -0 "$video_pid" 2>/dev/null; } || \
      { [[ -n "$can_pid" ]] && kill -0 "$can_pid" 2>/dev/null; } || break
    sleep 1
  done
  for pid in "$can_pid" "$video_pid"; do
    [[ -n "$pid" ]] && kill -TERM -- "-$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

# Each loop exits on INT/TERM (the trap runs once the current child has exited);
# otherwise it restarts its child, e.g. when the CARLA side restarts.

echo "[run] video: tcp://${CARLA_HOST}:${STREAM_PORT}  ->  ${DEVICE}"
(
  trap 'exit 0' INT TERM
  while true; do
    # shellcheck disable=SC2086
    gst-launch-1.0 -e tcpclientsrc host="$CARLA_HOST" port="$STREAM_PORT" \
      ! multipartdemux ! jpegdec ! $CONVERT ! "$CAPS" \
      ! v4l2sink device="$DEVICE" sync=false || true
    echo "[run] video stream ended, reconnecting in 2 s..."
    sleep 2
  done
) &
video_pid=$!

echo "[run] CAN:   ${CAN_IFACE}  <->  udp://${CARLA_HOST}:${CAN_PORT}"
(
  trap 'exit 0' INT TERM
  while true; do
    cannelloni -I "$CAN_IFACE" -R "$CARLA_HOST" -r "$CAN_PORT" -l "$CAN_PORT" \
      -t "$CAN_TIMEOUT_US" || true
    echo "[run] cannelloni exited, restarting in 2 s..."
    sleep 2
  done
) &
can_pid=$!

echo "[run] running (Ctrl+C to stop)"
wait
