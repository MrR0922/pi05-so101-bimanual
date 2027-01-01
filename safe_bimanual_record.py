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

_original_log_say = lerobot_record.log_say
_current_episode_number = 0


def collection_log_say(text: str, *args, **kwargs):
    """Add explicit operator prompts without changing LeRobot's save semantics."""
    global _current_episode_number
    if text.startswith("Recording episode "):
        zero_based = int(text.rsplit(" ", 1)[-1])
        _current_episode_number = zero_based + 1
        print("\n" + "=" * 72, flush=True)
        print(f"[正在录制] 第 {_current_episode_number} 段已开始", flush=True)
        print("n / 右方向键：完成本段，进入不记录的桌面整理阶段", flush=True)
        print("r / 左方向键：标记本段丢弃，进入整理阶段；整理后按 n 重新录", flush=True)
        print("q / Esc：保存当前已经录到的部分并结束整个会话", flush=True)
        print("Ctrl+C：紧急中止；当前尚未保存的部分不作为有效 episode", flush=True)
        print("=" * 72, flush=True)
    elif text == "Reset the environment":
        print("\n" + "=" * 72, flush=True)
        print(f"[本段完成] 第 {_current_episode_number} 段已停止录制", flush=True)
        print("现在可以整理桌面；整理过程不会写入数据集。", flush=True)
        print(f"准备好后按 n 或右方向键：保存第 {_current_episode_number} 段并开始第 {_current_episode_number + 1} 段", flush=True)
        print("按 r 或左方向键：丢弃并重新录制本段", flush=True)
        print("按 q 或 Esc：保存当前已完成段并结束整个采集会话", flush=True)
        print("按 Ctrl+C：紧急中止会话", flush=True)
        print("=" * 72, flush=True)
    elif text == "Re-record episode":
        print(f"\n[已丢弃] 第 {_current_episode_number} 段未保存，即将重新录制。", flush=True)
    elif text == "Stop recording":
        print(f"\n[会话结束] 正在写盘并执行安全断开；已完成 {_current_episode_number} 段流程。", flush=True)
    return _original_log_say(text, *args, **kwargs)


def flip_camera(self: OpenCVCamera, image):
    frame = _original_postprocess_image(self, image)
    frame = cv2.flip(frame, 0)
    return cv2.flip(frame, 1)


def main() -> None:
    BiSOLeader.get_action = safe_get_action
    BiSOFollower.send_action = safe_send_action
    OpenCVCamera._postprocess_image = flip_camera
    lerobot_record.log_say = collection_log_say
    lerobot_record.main()


if __name__ == "__main__":
    main()
