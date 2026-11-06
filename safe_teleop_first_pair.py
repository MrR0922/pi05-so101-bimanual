#!/usr/bin/env python3
"""SO-101 teleoperation with nearest-equivalent angle wrapping.

This prevents an encoder value such as +257 degrees from commanding a follower
at -103 degrees to travel a full revolution, since those values are equivalent.
"""

from __future__ import annotations

import argparse
import time

from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader


LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120747-if00"
FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00"
LEADER_ID = "so101_leader_1"
FOLLOWER_ID = "so101_follower_1"
ANGLE_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
FPS = 30


def nearest_equivalent(target: float, current: float) -> float:
    """Return target +/- N*360 that is closest to current."""
    return current + ((target - current + 180.0) % 360.0 - 180.0)


def force_disable_torque(robot: SOFollower) -> None:
    """Best-effort per-motor shutdown, including after a bulk-write failure."""
    bus = robot.bus
    if not bus.is_connected:
        bus.connect()
    for motor in bus.motors:
        try:
            bus.write("Torque_Enable", motor, 0, num_retry=10)
        except Exception as exc:  # Continue so one bad motor does not block the rest.
            print(f"WARNING: failed to disable {motor}: {exc}")
    try:
        print("Final torque state:", bus.sync_read("Torque_Enable", num_retry=5))
    finally:
        bus.disconnect(False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe wrapped SO-101 teleoperation")
    parser.add_argument("--fps", type=int, default=FPS, choices=range(1, 101), metavar="1-100")
    args = parser.parse_args()

    leader = SOLeader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID))
    follower = SOFollower(
        SO101FollowerConfig(
            port=FOLLOWER_PORT,
            id=FOLLOWER_ID,
            max_relative_target=10.0,
        )
    )

    leader.connect()
    follower.connect()
    period = 1.0 / args.fps
    print(f"Safe wrapped teleoperation running at {args.fps} Hz. Press Ctrl-C to stop.")

    try:
        while True:
            started = time.perf_counter()
            observation = follower.get_observation()
            action = leader.get_action()

            for joint in ANGLE_JOINTS:
                key = f"{joint}.pos"
                action[key] = nearest_equivalent(action[key], observation[key])

            follower.send_action(action)
            remaining = period - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("Stopping at user request.")
    except (ConnectionError, RuntimeError) as exc:
        # A missing status packet means we can no longer guarantee safe motion.
        # Stop immediately and let the shutdown path disable every motor.
        print(f"COMMUNICATION FAULT — stopping immediately: {exc}")
    finally:
        try:
            leader.disconnect()
        finally:
            try:
                follower.disconnect()
            except Exception as exc:
                print(f"Normal follower disconnect failed: {exc}")
                force_disable_torque(follower)


if __name__ == "__main__":
    main()
