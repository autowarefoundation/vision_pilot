#!/usr/bin/env bash
# Run on the CARLA host: spawn the ego + sensors (config_carla.py), wait until the
# hero and its camera exist, then start the MJPEG streamer (v4l2_streamer.py).
#
# Usage: ./run.sh [config_carla.py args...]
#   e.g. ./run.sh -m Town04_Opt --no-autopilot
# Env:   CARLA_PORT (2000), STREAM_PORT (5000), HERO (hero), CAMERA (main_cam),
#        WAIT_SECS (180, max wait for the hero; map loads can be slow), PYTHON (python3),
#        CAN_CHANNEL (vcan0; can_bridge.py starts only if this interface exists,
#        see can_bridge.sh)
#
# View:  gst-launch-1.0 tcpclientsrc host=<carla-host> port=5000 ! multipartdemux \
#          ! jpegdec ! videoconvert ! autovideosink sync=false
# Stop:  Ctrl+C (both processes get SIGINT so CARLA actors are destroyed cleanly).
set -euo pipefail
# Job control: without it bash starts background jobs with SIGINT ignored, so Python
# would never see our SIGINT. Each job also gets its own process group, so Ctrl+C
# reaches only this script and cleanup() stops the children in order.
set -m

cd "$(dirname "$(readlink -f "$0")")"

CARLA_PORT="${CARLA_PORT:-2000}"
STREAM_PORT="${STREAM_PORT:-5000}"
HERO="${HERO:-hero}"
CAMERA="${CAMERA:-main_cam}"
WAIT_SECS="${WAIT_SECS:-180}"
PYTHON="${PYTHON:-python3}"
CAN_CHANNEL="${CAN_CHANNEL:-vcan0}"

config_pid=""
streamer_pid=""
can_pid=""

cleanup() {
    trap - INT TERM EXIT
    # SIGINT, never SIGKILL: config_carla.py destroys its actors and restores async mode.
    # The CAN bridge and streamer go first, before their hero/camera are destroyed.
    for pid in "$can_pid" "$streamer_pid" "$config_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill -INT "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup INT TERM EXIT

echo "[run] starting config_carla.py --port $CARLA_PORT $*"
"$PYTHON" config_carla.py --port "$CARLA_PORT" "$@" &
config_pid=$!

echo "[run] waiting up to ${WAIT_SECS}s for $HERO/$CAMERA ..."
deadline=$((SECONDS + WAIT_SECS))
until "$PYTHON" - "$CARLA_PORT" "$HERO" "$CAMERA" <<'EOF' 2>/dev/null
import sys, carla
port, hero_role, cam_role = int(sys.argv[1]), sys.argv[2], sys.argv[3]
c = carla.Client("localhost", port)
c.set_timeout(5.0)
w = c.get_world()
w.wait_for_tick(5.0)  # actor list is empty until the first snapshot arrives
actors = w.get_actors()
hero = next((v for v in actors.filter("vehicle.*")
             if v.attributes.get("role_name") == hero_role), None)
ok = hero is not None and any(
    s.parent is not None and s.parent.id == hero.id
    and s.attributes.get("role_name") == cam_role
    for s in actors.filter("sensor.camera.rgb"))
sys.exit(0 if ok else 1)
EOF
do
    if ! kill -0 "$config_pid" 2>/dev/null; then
        echo "[run] config_carla.py exited before the hero appeared" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "[run] timed out waiting for $HERO/$CAMERA" >&2
        exit 1
    fi
    sleep 2
done

echo "[run] starting streamer on tcp/$STREAM_PORT"
"$PYTHON" v4l2_streamer.py --carla-port "$CARLA_PORT" --port "$STREAM_PORT" \
    --hero "$HERO" --camera "$CAMERA" &
streamer_pid=$!

if ip link show "$CAN_CHANNEL" >/dev/null 2>&1; then
    echo "[run] starting CAN bridge on $CAN_CHANNEL"
    "$PYTHON" can_bridge.py --carla-port "$CARLA_PORT" --hero "$HERO" \
        --channel "$CAN_CHANNEL" &
    can_pid=$!
else
    echo "[run] $CAN_CHANNEL not found; CAN bridge not started (run can_bridge.sh first)" >&2
fi

# Exit (and clean up the other one) as soon as either process stops.
wait -n "$config_pid" "$streamer_pid" ${can_pid:+"$can_pid"} || true
echo "[run] a process exited, shutting down"
