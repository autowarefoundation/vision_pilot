#!/usr/bin/env python3
"""Run on the CARLA host. Streams the hero's main_cam as MJPEG (multipart) over TCP."""
import argparse
import socket
import threading

import carla
import cv2
import numpy as np

BOUNDARY = b"ThisRandomString"  # GStreamer multipartdemux default boundary


class LatestFrame:
    """Holds only the newest JPEG; slow clients skip frames instead of queueing."""
    def __init__(self):
        self._cv = threading.Condition()
        self._jpg = None
        self._seq = 0

    def put(self, jpg):
        with self._cv:
            self._jpg, self._seq = jpg, self._seq + 1
            self._cv.notify_all()

    def wait_next(self, last_seq):
        with self._cv:
            self._cv.wait_for(lambda: self._seq != last_seq)
            return self._jpg, self._seq


def find_camera(world, hero_role, cam_role):
    actors = world.get_actors()
    hero = next((v for v in actors.filter("vehicle.*")
                 if v.attributes.get("role_name") == hero_role), None)
    if hero is None:
        raise RuntimeError(f"no vehicle with role_name={hero_role}")
    for s in actors.filter("sensor.camera.rgb"):
        if s.parent is not None and s.parent.id == hero.id \
                and s.attributes.get("role_name") == cam_role:
            return s
    raise RuntimeError(f"no camera role_name={cam_role} attached to {hero_role}")


def serve_client(conn, latest):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    seq = 0
    try:
        while True:
            jpg, seq = latest.wait_next(seq)
            header = (b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n"
                      b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
            conn.sendall(header + jpg + b"\r\n")
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carla-port", type=int, default=2000)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--hero", default="hero")
    ap.add_argument("--camera", default="main_cam")
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()

    client = carla.Client("localhost", args.carla_port)
    client.set_timeout(10.0)
    world = client.get_world()
    # A fresh client's actor list is empty until it receives its first world
    # snapshot (in synchronous mode that is the next tick from config_carla.py).
    # Wait for it; never call world.tick() here, the spawn script owns the clock.
    world.wait_for_tick(30.0)
    camera = find_camera(world, args.hero, args.camera)
    print(f"Streaming {camera.type_id} id={camera.id} "
          f"{camera.attributes['image_size_x']}x{camera.attributes['image_size_y']}")

    latest = LatestFrame()
    params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]

    def on_image(image):
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(bgra[:, :, :3]), params)  # BGR
        if ok:
            latest.put(jpg.tobytes())

    camera.listen(on_image)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    print(f"Waiting for receiver on tcp/{args.port}")
    try:
        while True:
            conn, addr = srv.accept()
            print(f"Receiver connected: {addr}")
            threading.Thread(target=serve_client, args=(conn, latest), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        srv.close()


if __name__ == "__main__":
    main()