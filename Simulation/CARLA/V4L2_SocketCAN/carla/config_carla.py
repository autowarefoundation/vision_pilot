#!/usr/bin/env python3
"""Spawn the VisionPilot ego + sensors in CARLA (no ROS 2) and feed the camera to V4L2.

Pure CARLA PythonAPI. Needs the `carla` wheel matching the server (CARLA 1.0) and, for
the V4L2 feed, gst-launch-1.0 plus a v4l2loopback device. The CARLA server does not
need --ros2.

Everything is read from the rig JSON (default: config/carla_1.0.json next to this
script); command-line options override it:
  * "client": {"host", "port", "autopilot"}          CARLA server and ego autopilot
  * "v4l2":   {"device", "camera", "jpeg_quality"}   camera -> v4l2loopback as MJPEG
              (omit the section or leave "device" empty to disable the feed)
  * "map", "type", "id", "spawn_index", "sensors", "npc_vehicles"   the scenario
SPAWN_INDEX / CARLA_MAP env override "spawn_index" / "map".

This client spawns the camera, so listen() receives its frames (on CARLA 1.0 a second
client does not). It also drives the clock in synchronous mode: keep it running.
"""

import argparse
import json
import logging
import math
import os
import random
import shutil
import signal
import subprocess
import threading
import time

import carla

RIG_FILE = "carla_1.0.json"
DEFAULT_MAP = "Town04_Opt"  # CARLA 1.0 ships Town01-07 only as layered *_Opt maps
FIXED_DELTA_SECONDS = 0.1   # must match sensor_tick in the sensor JSON


def _find_config_dir():
    """Nearest ancestor `config/` holding the rig JSON."""
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(d, "config")
        if os.path.isfile(os.path.join(cand, RIG_FILE)):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


CONFIG_DIR = _find_config_dir()

# FRAMES counts frames per sensor when --count-frames is given (debug aid).
FRAMES = {}


class V4l2Feeder:
    """Pipes BGRA camera frames into a v4l2loopback device as MJPEG via GStreamer.

    put() runs on CARLA's sensor thread and only keeps the newest frame; a writer
    thread feeds gst-launch, so a slow consumer drops frames instead of blocking CARLA.
    """

    def __init__(self, device, width, height, fps, quality):
        gst = shutil.which("gst-launch-1.0")
        if gst is None:
            raise FileNotFoundError(
                "gst-launch-1.0 not found (apt install gstreamer1.0-tools "
                "gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad)"
            )
        self._size = width * height * 4
        cmd = [
            gst, "-q",
            "fdsrc", "fd=0", "blocksize={}".format(self._size), "!",
            "rawvideoparse", "width={}".format(width), "height={}".format(height),
            "format=bgra", "framerate={}/1".format(fps), "!",
            "videoconvert", "!",
            "jpegenc", "quality={}".format(quality), "!",
            "v4l2sink", "device={}".format(device), "sync=false",
        ]
        logging.info("V4L2 feed: %s", " ".join(cmd))
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._cv = threading.Condition()
        self._frame = None
        self._running = True
        self.written = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, image):
        data = bytes(image.raw_data)  # copy: CARLA may reuse the buffer after the callback
        if len(data) != self._size:
            logging.warning("V4L2 feed: frame is %d bytes, expected %d; skipped", len(data), self._size)
            return
        with self._cv:
            if self._frame is not None:
                self.dropped += 1
            self._frame = data
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._frame is not None or not self._running)
                if not self._running:
                    return
                data, self._frame = self._frame, None
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
                self.written += 1
            except (BrokenPipeError, OSError):
                logging.error("GStreamer exited (code %s); V4L2 feed stopped", self._proc.poll())
                return

    def close(self):
        with self._cv:
            self._running = False
            self._cv.notify()
        self._thread.join(timeout=2.0)
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
        logging.info("V4L2 feed closed: %d frames written, %d dropped", self.written, self.dropped)


def _make_v4l2_feeder(device, camera_id, quality, sensors_config):
    """V4l2Feeder for camera_id, sized from its rig JSON attributes."""
    cam = next((s for s in sensors_config if s.get("id") == camera_id), None)
    if cam is None:
        raise ValueError("V4L2 camera '{}' not in the rig JSON sensors".format(camera_id))
    attrs = cam.get("attributes", {})
    width, height = int(attrs["image_size_x"]), int(attrs["image_size_y"])
    fps = int(round(1.0 / FIXED_DELTA_SECONDS))
    return V4l2Feeder(device, width, height, fps, quality)


def _check_versions(client):
    client_ver = client.get_client_version()
    server_ver = client.get_server_version()
    if client_ver.split("-")[0] != server_ver.split("-")[0]:
        logging.warning(
            "CARLA PythonAPI %s != server %s — API calls may segfault; install the matching "
            "wheel from $CARLA_ROOT/PythonAPI/carla/dist",
            client_ver,
            server_ver,
        )
    else:
        logging.info("CARLA client/server version %s", server_ver)
    return server_ver


def _find_blueprint(bp_library, bp_id, kind):
    """filter()[0] with a readable error."""
    if not bp_id:
        raise ValueError("{} entry in the rig JSON has no \"type\"".format(kind))
    matches = bp_library.filter(bp_id)
    if not matches:
        prefix = bp_id.split(".")[0] + ".*"
        raise ValueError(
            "No {} blueprint matches '{}'. Available: {}".format(
                kind, bp_id, ", ".join(sorted(b.id for b in bp_library.filter(prefix)))
            )
        )
    return matches[0]


def _set_attr(bp, key, value):
    """set_attribute that warns instead of raising when an attribute does not exist."""
    if bp.has_attribute(key):
        bp.set_attribute(key, str(value))
    else:
        logging.warning("%s has no attribute '%s' in this CARLA version, skipping", bp.id, key)


def _setup_vehicle(world, config):
    logging.debug("Spawning vehicle: {}".format(config.get("type")))

    bp_library = world.get_blueprint_library()
    map_ = world.get_map()

    bp = _find_blueprint(bp_library, config.get("type"), "vehicle")
    _set_attr(bp, "role_name", config.get("id"))

    spawn_points = map_.get_spawn_points()
    for i in range(len(spawn_points)):
        waypt = map_.get_waypoint(spawn_points[i].location)
        logging.debug(
            "Spawn Point {}: road {} lane {} section {}".format(
                i, waypt.road_id, waypt.lane_id, waypt.section_id
            )
        )

    # Priority: SPAWN_INDEX env > "spawn_index" in the rig JSON > 0.
    default_idx = int(config.get("spawn_index", 0))
    idx = int(os.environ.get("SPAWN_INDEX", default_idx))
    if not 0 <= idx < len(spawn_points):
        raise IndexError(
            "SPAWN_INDEX {} out of range: map {} has {} spawn points (valid 0..{})".format(
                idx, map_.name, len(spawn_points), len(spawn_points) - 1
            )
        )
    logging.info(
        "map %s: using spawn index %d (rig default %d; override with SPAWN_INDEX)",
        map_.name,
        idx,
        default_idx,
    )
    spawn_pt = spawn_points[idx]

    return world.spawn_actor(bp, spawn_pt, attach_to=None), idx


def _setup_sensors(world, vehicle, sensors_config, count_frames=False, listeners=None):
    """Spawn sensors; listeners maps sensor id -> extra callback(data). Returns (sensors, listening)."""
    bp_library = world.get_blueprint_library()
    listeners = listeners or {}

    sensors = []
    listening = []
    for sensor in sensors_config:
        logging.debug("Spawning sensor: {}".format(sensor))

        bp = _find_blueprint(bp_library, sensor.get("type"), "sensor")
        _set_attr(bp, "role_name", sensor.get("id"))
        for key, value in sensor.get("attributes", {}).items():
            _set_attr(bp, str(key), value)

        wp = carla.Transform(
            location=carla.Location(
                x=sensor["spawn_point"]["x"],
                y=-sensor["spawn_point"]["y"],
                z=sensor["spawn_point"]["z"],
            ),
            rotation=carla.Rotation(
                roll=sensor["spawn_point"]["roll"],
                pitch=-sensor["spawn_point"]["pitch"],
                yaw=-sensor["spawn_point"]["yaw"],
            ),
        )

        actor = world.spawn_actor(bp, wp, attach_to=vehicle)
        sensors.append(actor)

        # A sensor takes a single listen() callback, so combine frame counting
        # (debug) and any extra listener (e.g. the V4L2 feed) into one.
        sid = sensor.get("id")
        callbacks = []
        if count_frames:
            callbacks.append(lambda data, sid=sid: FRAMES.__setitem__(sid, FRAMES.get(sid, 0) + 1))
        if sid in listeners:
            callbacks.append(listeners[sid])
        if callbacks:
            def _dispatch(data, cbs=tuple(callbacks)):
                for cb in cbs:
                    cb(data)
            actor.listen(_dispatch)
            listening.append(actor)

    missing = set(listeners) - {s.get("id") for s in sensors_config}
    if missing:
        logging.warning("no sensor with id %s; listener not attached", ", ".join(sorted(missing)))
    return sensors, listening


def _follow_vehicle(world, vehicle, spectator):
    vehicle_transform = vehicle.get_transform()
    location = vehicle_transform.location
    rotation = vehicle_transform.rotation

    # Compute offset behind the vehicle in its local frame
    offset_distance = 6.0  # meters behind the vehicle
    height = 2.5  # meters above

    yaw_rad = math.radians(rotation.yaw)

    dx = -offset_distance * math.cos(yaw_rad)
    dy = -offset_distance * math.sin(yaw_rad)

    offset_location = carla.Location(x=location.x + dx, y=location.y + dy, z=location.z + height)

    spectator.set_transform(carla.Transform(offset_location, rotation))


def _setup_npc_traffic(world, traffic_manager, config, hero_spawn_index):
    bp_library = world.get_blueprint_library()
    map_ = world.get_map()
    spawn_points = map_.get_spawn_points()

    npc_vehicles = []
    for npc in config.get("npc_vehicles", []):
        count = npc.get("count", 1)
        for _ in range(count):
            bp_filter = npc.get("type", "vehicle.*")
            candidates = bp_library.filter(bp_filter)
            if not candidates:
                logging.warning("No blueprint matches '%s', skipping", bp_filter)
                continue
            bp = random.choice(candidates)
            if bp.has_attribute("color"):
                color = random.choice(bp.get_attribute("color").recommended_values)
                bp.set_attribute("color", color)

            idx = npc.get("spawn_index")
            if idx is not None:
                if not 0 <= idx < len(spawn_points):
                    logging.warning("npc spawn_index %d out of range, skipping", idx)
                    continue
                spawn_pt = spawn_points[idx]
            else:
                # avoid the hero's spawn point
                free = [p for i, p in enumerate(spawn_points) if i != hero_spawn_index]
                spawn_pt = random.choice(free)

            actor = world.try_spawn_actor(bp, spawn_pt)
            if actor is None:
                logging.warning("Failed to spawn NPC (spawn point likely occupied)")
                continue

            if npc.get("autopilot", True):
                actor.set_autopilot(True, traffic_manager.get_port())

            npc_vehicles.append(actor)

    logging.info("Spawned %d NPC vehicles", len(npc_vehicles))
    return npc_vehicles


def _load_rig(path_arg):
    rig_file = path_arg or (os.path.join(CONFIG_DIR, RIG_FILE) if CONFIG_DIR else "")
    if not rig_file:
        raise FileNotFoundError(
            "No config/{} found above {}; pass -f".format(
                RIG_FILE, os.path.dirname(os.path.abspath(__file__)))
        )
    logging.info("Rig JSON: %s", rig_file)
    with open(rig_file) as f:
        return json.load(f)


def main(args):

    world = None
    vehicle = None
    sensors = []
    listening = []
    v4l2_feeder = None
    npc_vehicles = []
    traffic_manager = None
    original_settings = None

    try:
        config = _load_rig(args.file)

        # Command line overrides the rig JSON, which overrides the built-in defaults.
        client_cfg = config.get("client", {})
        v4l2_cfg = config.get("v4l2", {})
        host = args.host if args.host is not None else client_cfg.get("host", "localhost")
        port = args.port if args.port is not None else int(client_cfg.get("port", 2000))
        autopilot = (args.autopilot if args.autopilot is not None
                     else bool(client_cfg.get("autopilot", False)))
        v4l2_device = args.v4l2 if args.v4l2 is not None else v4l2_cfg.get("device", "")
        v4l2_camera = args.v4l2_camera or v4l2_cfg.get("camera", "main_cam")
        jpeg_quality = (args.jpeg_quality if args.jpeg_quality is not None
                        else int(v4l2_cfg.get("jpeg_quality", 90)))

        logging.info("Connecting to server %s:%s", host, port)
        client = carla.Client(host, port)
        client.set_timeout(120.0)  # 1.0 map loads (World Partition / _Opt) can be slow
        _check_versions(client)

        map_name = args.map or os.environ.get("CARLA_MAP") or config.get("map") or DEFAULT_MAP
        current = client.get_world().get_map().name.split("/")[-1]
        if current != map_name:
            available = [m.split("/")[-1] for m in client.get_available_maps()]
            if map_name not in available:
                raise ValueError(
                    "Map '{}' not on this server. Available: {}".format(
                        map_name, ", ".join(sorted(available))
                    )
                )
            logging.info("Loading map %s (current: %s)", map_name, current)
            client.load_world(map_name)
        else:
            logging.info("Map %s already loaded", current)

        world = client.get_world()

        # Synchronous mode: this client explicitly drives the sim clock via world.tick(),
        # so each step advances by exactly fixed_delta_seconds.
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager()
        traffic_manager.set_synchronous_mode(True)

        vehicle, hero_idx = _setup_vehicle(world, config)

        listeners = {}
        if v4l2_device:
            v4l2_feeder = _make_v4l2_feeder(
                v4l2_device, v4l2_camera, jpeg_quality, config.get("sensors", []))
            listeners[v4l2_camera] = v4l2_feeder.put
        else:
            logging.info("V4L2 feed disabled (no \"v4l2\".\"device\" in the rig JSON / --v4l2)")
        sensors, listening = _setup_sensors(
            world, vehicle, config.get("sensors", []), args.count_frames, listeners
        )

        # Spawn additional vehicles
        npc_vehicles = _setup_npc_traffic(world, traffic_manager, config, hero_idx)

        world.tick()  # initial tick to settle the world before autopilot/spectator setup

        if autopilot:
            vehicle.set_autopilot(True, traffic_manager.get_port())
            logging.info("Ego autopilot ON")

        spectator = world.get_spectator()

        logging.info("Running... (Ctrl+C to stop)")

        TARGET_HZ = 10.0
        TARGET_PERIOD = 1.0 / TARGET_HZ

        t_end = time.time() + args.duration if args.duration else None
        while t_end is None or time.time() < t_end:
            loop_start = time.time()

            world.tick()  # advances sim by exactly fixed_delta_seconds; blocks until the
            # server has finished the step (including sensor captures)
            _follow_vehicle(world, vehicle, spectator)

            elapsed = time.time() - loop_start
            sleep_time = TARGET_PERIOD - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        if t_end is not None:
            loc = vehicle.get_location()
            logging.info("frames per sensor: %s; ego at (%.1f, %.1f)", FRAMES, loc.x, loc.y)

    except KeyboardInterrupt:
        print("\nCancelled by user. Bye!")

    finally:
        # Block further KeyboardInterrupts during cleanup
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        try:
            if original_settings and world is not None:
                logging.info("Restoring original settings")
                world.apply_settings(original_settings)
            if traffic_manager is not None:
                traffic_manager.set_synchronous_mode(False)

            for sensor in sensors:
                if sensor.is_alive:
                    logging.debug("Destroying sensor: {}".format(sensor.type_id))
                    if sensor in listening:
                        sensor.stop()
                    sensor.destroy()

            if v4l2_feeder is not None:
                v4l2_feeder.close()

            for npc in npc_vehicles:
                if npc.is_alive:
                    npc.destroy()

            if vehicle is not None and vehicle.is_alive:
                logging.debug("Destroying vehicle: {}".format(vehicle.type_id))
                vehicle.destroy()

        finally:
            # Re-enable KeyboardInterrupt handling
            signal.signal(signal.SIGINT, signal.default_int_handler)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(
        description="CARLA 1.0 ego + sensors without ROS 2; camera -> V4L2 (settings from rig JSON)")
    argparser.add_argument("-f", "--file", default="",
                           help="rig JSON (default: config/{} next to this script)".format(RIG_FILE))
    argparser.add_argument("--host", default=None,
                           help="CARLA server IP (overrides \"client\".\"host\"; default localhost)")
    argparser.add_argument("--port", type=int, default=None,
                           help="CARLA RPC port (overrides \"client\".\"port\"; default 2000)")
    argparser.add_argument("-a", "--autopilot", action=argparse.BooleanOptionalAction, default=None,
                           help="ego autopilot on/off (overrides \"client\".\"autopilot\")")
    argparser.add_argument("-m", "--map", default="",
                           help="map to load (default: env CARLA_MAP, else the rig JSON \"map\", "
                                "else {})".format(DEFAULT_MAP))
    argparser.add_argument("--v4l2", metavar="DEVICE", default=None,
                           help="v4l2loopback device, e.g. /dev/video9; \"\" disables "
                                "(overrides \"v4l2\".\"device\")")
    argparser.add_argument("--v4l2-camera", default=None,
                           help="sensor id to feed (overrides \"v4l2\".\"camera\"; default main_cam)")
    argparser.add_argument("--jpeg-quality", type=int, default=None,
                           help="MJPEG quality (overrides \"v4l2\".\"jpeg_quality\"; default 90)")
    argparser.add_argument("--duration", type=float, default=0.0,
                           help="stop after N seconds (0 = run forever)")
    argparser.add_argument("--count-frames", action="store_true",
                           help="also count frames per sensor and log them at the end (debug)")
    argparser.add_argument("-v", "--verbose", action="store_true", dest="debug",
                           help="print debug information")

    args = argparser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format="%(levelname)s: %(message)s", level=log_level)

    main(args)