#!/usr/bin/env python3
"""Run on the CARLA host. Bridges VisionPilot's Lincoln MKZ drive-by-wire CAN frames
(Dataspeed DBW layout) on a SocketCAN interface to the hero vehicle, and reports its
speed back.

  0x060 BrakeCmd     \
  0x062 ThrottleCmd   >  VisionPilot -> here -> hero.apply_ackermann_control()
  0x064 SteeringCmd  /   (one control per cycle, applied when the SteeringCmd arrives)
  0x065 SteeringReport   here -> VisionPilot, once per simulation tick (speed)

Signal layouts come from VisionPilot/config/vehicle.dbc. The CAN link to the VisionPilot
host is carried over UDP by cannelloni (see can_bridge.sh). This client never ticks the
world; config_carla.py owns the clock. Run the ego with autopilot off.

Needs: pip install python-can cantools, plus the carla wheel matching the server.
"""
import argparse
import logging
import math
import os
import threading
import time

import can
import cantools
import carla

DEFAULT_DBC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "VisionPilot", "config", "vehicle.dbc"))

# Must match VisionPilot modules/sensing/vehicle_interface/src/can_interface.cpp
STEERING_RATIO = 14.8        # steering-wheel angle / tyre angle (Lincoln MKZ)
ACCEL_FULL_THROTTLE = 4.0    # m/s² at ThrottleCmd.PCMD = 1.0
DECEL_FULL_BRAKE = 8.0       # m/s² at BrakeCmd.PCMD = 1.0

# Same target-speed rule as ROS2/src/carla_control_publisher (speed + a * 2 s, jerk 10)
SPEED_HORIZON_S = 2.0
JERK = 10.0
WATCHDOG_S = 0.3             # no fresh SteeringCmd for this long -> stop the car
MAX_REPORT_KPH = 655.35      # SteeringReport.SPEED range


def find_hero(world, role):
    hero = next((v for v in world.get_actors().filter("vehicle.*")
                 if v.attributes.get("role_name") == role), None)
    if hero is None:
        raise RuntimeError(f"no vehicle with role_name={role}")
    return hero


def stop_control():
    return carla.VehicleAckermannControl(steer=0.0, steer_speed=0.0, speed=0.0,
                                         acceleration=DECEL_FULL_BRAKE, jerk=JERK)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--channel", default="vcan0", help="SocketCAN interface (default vcan0)")
    ap.add_argument("--dbc", default=DEFAULT_DBC, help=f"DBC file (default {DEFAULT_DBC})")
    ap.add_argument("--host", default="localhost", help="CARLA server (default localhost)")
    ap.add_argument("--carla-port", type=int, default=2000)
    ap.add_argument("--hero", default="hero", help="role_name of the ego vehicle")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(format="%(levelname)s: %(message)s",
                        level=logging.DEBUG if args.verbose else logging.INFO)

    db = cantools.database.load_file(args.dbc)
    brake_msg = db.get_message_by_name("BrakeCmd")
    throttle_msg = db.get_message_by_name("ThrottleCmd")
    steer_msg = db.get_message_by_name("SteeringCmd")
    report_msg = db.get_message_by_name("SteeringReport")
    cmd_msgs = {m.frame_id: m for m in (brake_msg, throttle_msg, steer_msg)}

    bus = can.Bus(interface="socketcan", channel=args.channel,
                  can_filters=[{"can_id": i, "can_mask": 0x7FF, "extended": False} for i in cmd_msgs])

    client = carla.Client(args.host, args.carla_port)
    client.set_timeout(10.0)
    world = client.get_world()
    # Actor list is empty until the first snapshot; never call world.tick() here.
    world.wait_for_tick(30.0)
    hero = find_hero(world, args.hero)
    logging.info("CAN %s <-> %s id=%d (DBC %s)", args.channel, hero.type_id, hero.id, args.dbc)

    lock = threading.Lock()
    state = {"speed": 0.0, "steer_deg": 0.0, "engaged": False}

    def on_tick(snapshot):
        actor = snapshot.find(hero.id)
        if actor is None:
            return
        speed = actor.get_velocity().length()
        with lock:
            state["speed"] = speed
            steer_deg, engaged = state["steer_deg"], state["engaged"]
        data = report_msg.encode({
            "ANGLE": steer_deg, "CMD": steer_deg,   # CARLA has no wheel-angle sensor: echo command
            "SPEED": min(speed * 3.6, MAX_REPORT_KPH), "TORQUE": 0.0,
            "ENABLED": int(engaged), "OVERRIDE": 0, "DRIVER": 0, "FLTWDC": 0,
            "FLTBUS1": 0, "FLTBUS2": 0, "FLTCAL": 0, "FLTCON": 0,
        })
        try:
            bus.send(can.Message(arbitration_id=report_msg.frame_id, data=data, is_extended_id=False))
        except can.CanError as e:
            logging.warning("SteeringReport send failed: %s", e)

    tick_id = world.on_tick(on_tick)

    throttle = brake = 0.0
    last_count = None
    last_cmd = None
    try:
        hero.apply_ackermann_control(stop_control())   # hold still until VisionPilot drives
        while True:
            frame = bus.recv(timeout=0.05)
            now = time.monotonic()
            if frame is not None and len(frame.data) == 8 and frame.arbitration_id in cmd_msgs:
                sig = cmd_msgs[frame.arbitration_id].decode(frame.data, decode_choices=False)
                if frame.arbitration_id == brake_msg.frame_id:
                    brake = sig["PCMD"] if sig["EN"] else 0.0
                elif frame.arbitration_id == throttle_msg.frame_id:
                    throttle = sig["PCMD"] if sig["EN"] else 0.0
                elif sig["EN"] and sig["COUNT"] != last_count:   # SteeringCmd closes the cycle
                    last_count = sig["COUNT"]
                    accel = throttle * ACCEL_FULL_THROTTLE - brake * DECEL_FULL_BRAKE
                    with lock:
                        speed = state["speed"]
                        state["steer_deg"] = sig["SCMD"]
                        if not state["engaged"]:
                            logging.info("VisionPilot commands received: engaged")
                        state["engaged"] = True
                    hero.apply_ackermann_control(carla.VehicleAckermannControl(
                        steer=math.radians(sig["SCMD"] / STEERING_RATIO),   # tyre angle, rad
                        steer_speed=0.0,
                        speed=max(0.0, speed + accel * SPEED_HORIZON_S),
                        acceleration=accel,
                        jerk=JERK))
                    last_cmd = now
                    logging.debug("steer=%.1f deg(wheel) accel=%+.2f m/s2", sig["SCMD"], accel)

            if last_cmd is not None and (now - last_cmd) > WATCHDOG_S:
                logging.warning("no SteeringCmd for %.2f s: stopping", now - last_cmd)
                hero.apply_ackermann_control(stop_control())
                last_cmd = None
                last_count = None
                with lock:
                    state["engaged"] = False
    except KeyboardInterrupt:
        pass
    finally:
        world.remove_on_tick(tick_id)
        try:
            hero.apply_ackermann_control(stop_control())
        except RuntimeError:
            pass
        bus.shutdown()


if __name__ == "__main__":
    main()
