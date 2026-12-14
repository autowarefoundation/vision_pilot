#!/usr/bin/env bash
#
# Receive the MJPEG stream from carla_v4l2_streamer.py (running on the CARLA host)
# and publish it to a local v4l2loopback device for VisionPilot.
#
# Usage: ./v4l2_bridge.sh [-h carla-host] [-p port] [-d video_nr] [-W width -H height] [-f fps]
#   then set  source.v4l2_device = /dev/video<video_nr>  in vision_pilot.conf
#
set -euo pipefail

CARLA_HOST="192.168.100.130"
STREAM_PORT=5000
VIDEO_NR=10
WIDTH=""
HEIGHT=""
FPS=""

while getopts "h:p:d:W:H:f:" opt; do
  case "$opt" in
    h) CARLA_HOST="$OPTARG" ;;
    p) STREAM_PORT="$OPTARG" ;;
    d) VIDEO_NR="$OPTARG" ;;
    W) WIDTH="$OPTARG" ;;
    H) HEIGHT="$OPTARG" ;;
    f) FPS="$OPTARG" ;;
    *) grep '^# Usage' "$0"; exit 1 ;;
  esac
done

DEVICE="/dev/video${VIDEO_NR}"

# 1. Make sure the loopback device exists
if [[ ! -e "$DEVICE" ]]; then
  echo "[bridge] $DEVICE not found, loading v4l2loopback (sudo required)..."
  if lsmod | grep -q '^v4l2loopback'; then
    echo "[bridge] v4l2loopback is loaded but $DEVICE is missing; unload it first:"
    echo "         sudo modprobe -r v4l2loopback"
    exit 1
  fi
  sudo modprobe v4l2loopback video_nr="$VIDEO_NR" card_label="CARLA" exclusive_caps=1
  sleep 1
fi

# 2. Build optional scale/rate caps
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

echo "[bridge] tcp://${CARLA_HOST}:${STREAM_PORT}  ->  ${DEVICE}"

# 3. Run the pipeline; reconnect if the CARLA streamer restarts
while true; do
  # shellcheck disable=SC2086
  gst-launch-1.0 -e tcpclientsrc host="$CARLA_HOST" port="$STREAM_PORT" \
    ! multipartdemux ! jpegdec ! $CONVERT ! "$CAPS" \
    ! v4l2sink device="$DEVICE" sync=false || true
  echo "[bridge] stream ended, reconnecting in 2 s (Ctrl+C to stop)..."
  sleep 2
done
