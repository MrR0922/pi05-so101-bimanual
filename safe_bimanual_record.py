#!/usr/bin/env python3
"""Record safe bimanual SO-101 demonstrations in standard LeRobot format."""

from __future__ import annotations

import cv2

from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.robots.bi_so_follower.bi_so_follower import BiSOFollower
from lerobot.scripts import lerobot_record
from lerobot.teleoperators.bi_so_leader.bi_so_leader import BiSOLeader


ANGLE_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def canonical_angle(value: float) -> float:
    """Represent a circular joint in [-180, 180) for safe control and clean data."""
    return (float(value) + 180.0) % 360.0 - 180.0


_original_get_action = BiSOLeader.get_action


def safe_get_action(self: BiSOLeader) -> dict[str, float]:
    action = _original_get_action(self)
    for side in ("left", "right"):
        for joint in ANGLE_JOINTS:
            key = f"{side}_{joint}.pos"
            action[key] = canonical_angle(action[key])
    return action


_original_send_action = BiSOFollower.send_action


def safe_send_action(self: BiSOFollower, action: dict[str, float]) -> dict[str, float]:
    # Defense in depth: actions are already canonicalized before being recorded.
    safe_action = dict(action)
    for side in ("left", "right"):
        for joint in ANGLE_JOINTS:
            key = f"{side}_{joint}.pos"
            safe_action[key] = canonical_angle(safe_action[key])
    return _original_send_action(self, safe_action)


_original_postprocess_image = OpenCVCamera._postprocess_image


def flip_camera(self: OpenCVCamera, image):
    frame = _original_postprocess_image(self, image)
    frame = cv2.flip(frame, 0)
    return cv2.flip(frame, 1)


def main() -> None:
    BiSOLeader.get_action = safe_get_action
    BiSOFollower.send_action = safe_send_action
    OpenCVCamera._postprocess_image = flip_camera
    lerobot_record.main()


if __name__ == "__main__":
    main()
