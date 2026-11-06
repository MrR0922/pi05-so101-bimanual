#!/usr/bin/env python3
"""Safely teleoperate two SO-101 pairs while previewing connected RGB cameras."""

from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

from safe_teleop_first_pair import ANGLE_JOINTS, force_disable_torque, nearest_equivalent


PAIRS = (
    {
        "name": "pair_1",
        "leader_port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120747-if00",
        "follower_port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00",
        "leader_id": "so101_leader_1",
        "follower_id": "so101_follower_1",
    },
    {
        "name": "pair_2",
        "leader_port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5121181-if00",
        "follower_port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00",
        "leader_id": "so101_leader_2",
        "follower_id": "so101_follower_2",
    },
)

CAMERAS = (
    ("scene", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0"),
    ("left_wrist", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0"),
    ("right_wrist", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0"),
)


def camera_preview(stop: threading.Event) -> None:
    captures: list[tuple[str, cv2.VideoCapture]] = []
    try:
        for name, path in CAMERAS:
            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera {name}: {path}")
            captures.append((name, cap))

        while not stop.is_set():
            panels = []
            for name, cap in captures:
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((360, 480, 3), dtype=np.uint8)
                    cv2.putText(frame, "NO FRAME", (130, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    frame = cv2.resize(frame, (480, 360))
                    frame = cv2.flip(frame, 0)
                    frame = cv2.flip(frame, 1)
                cv2.putText(frame, name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                panels.append(frame)

            cv2.imshow("SO-101 dual teleop — RGB channels (q to stop)", np.hstack(panels))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop.set()
    except Exception as exc:
        print(f"CAMERA FAULT — stopping both robot pairs: {exc}")
        stop.set()
    finally:
        for _, cap in captures:
            cap.release()
        cv2.destroyAllWindows()


def wrap_action(action: dict[str, float], observation: dict[str, float]) -> None:
    for joint in ANGLE_JOINTS:
        key = f"{joint}.pos"
        action[key] = nearest_equivalent(action[key], observation[key])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=int, default=30, choices=range(1, 61), metavar="1-60")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    leaders: list[SOLeader] = []
    followers: list[SOFollower] = []
    stop = threading.Event()
    preview_thread: threading.Thread | None = None

    try:
        for pair in PAIRS:
            leader = SOLeader(SO101LeaderConfig(port=pair["leader_port"], id=pair["leader_id"]))
            follower = SOFollower(
                SO101FollowerConfig(
                    port=pair["follower_port"],
                    id=pair["follower_id"],
                    max_relative_target=10.0,
                )
            )
            leader.connect()
            follower.connect()
            leaders.append(leader)
            followers.append(follower)

        if not args.no_preview:
            preview_thread = threading.Thread(target=camera_preview, args=(stop,), name="rgb-preview")
            preview_thread.start()

        period = 1.0 / args.fps
        print(f"Dual-pair teleoperation running at {args.fps} Hz. Press Ctrl-C or q in the preview to stop.")
        while not stop.is_set():
            started = time.perf_counter()
            observations = [follower.get_observation() for follower in followers]
            actions = [leader.get_action() for leader in leaders]
            for action, observation in zip(actions, observations, strict=True):
                wrap_action(action, observation)
            for follower, action in zip(followers, actions, strict=True):
                follower.send_action(action)
            remaining = period - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("Stopping both pairs at user request.")
    except (ConnectionError, RuntimeError) as exc:
        print(f"ROBOT COMMUNICATION FAULT — stopping both pairs immediately: {exc}")
    finally:
        stop.set()
        if preview_thread is not None:
            preview_thread.join(timeout=3)
        for leader in leaders:
            try:
                leader.disconnect()
            except Exception as exc:
                print(f"Leader disconnect warning: {exc}")
        for follower in followers:
            try:
                follower.disconnect()
            except Exception as exc:
                print(f"Follower disconnect warning: {exc}")
                force_disable_torque(follower)


if __name__ == "__main__":
    main()
