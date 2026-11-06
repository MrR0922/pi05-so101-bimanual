#!/usr/bin/env python3
"""Read real bimanual observations and run PI0.5 without commanding motors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig


JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ACTION_NAMES = tuple(f"{side}_{joint}.pos" for side in ("left", "right") for joint in JOINTS)
CAMERAS = {
    "scene": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0",
    "left_wrist": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0",
    "right_wrist": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0",
}
LEFT_FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00"
RIGHT_FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00"


def read_arm(port: str, arm_id: str, calibration_dir: Path) -> dict[str, float]:
    """Read positions directly from the motor bus; never configure or command it."""
    arm = SOFollower(
        SOFollowerRobotConfig(
            port=port,
            id=arm_id,
            calibration_dir=calibration_dir,
            use_degrees=True,
        )
    )
    try:
        arm.bus.connect()
        return arm.bus.sync_read("Present_Position", num_retry=2)
    finally:
        if arm.bus.is_connected:
            # False is deliberate: preserve the pre-existing torque state.
            arm.bus.disconnect(disable_torque=False)


def make_arm(port: str, arm_id: str, calibration_dir: Path) -> SOFollower:
    return SOFollower(
        SOFollowerRobotConfig(
            port=port,
            id=arm_id,
            calibration_dir=calibration_dir,
            use_degrees=True,
        )
    )


def execute_bounded_action(
    predicted_action: np.ndarray,
    calibration_dir: Path,
    max_angle_step: float,
    max_gripper_step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one bounded target and always disable torque afterward."""
    arms = (
        make_arm(
            LEFT_FOLLOWER_PORT,
            "bimanual_follower_left",
            calibration_dir,
        ),
        make_arm(
            RIGHT_FOLLOWER_PORT,
            "bimanual_follower_right",
            calibration_dir,
        ),
    )
    try:
        for arm in arms:
            arm.bus.connect()

        current_by_arm = [arm.bus.sync_read("Present_Position", num_retry=2) for arm in arms]
        current = np.asarray(
            [value for values in current_by_arm for value in (values[joint] for joint in JOINTS)],
            dtype=np.float32,
        )
        limits = np.asarray(
            [max_gripper_step if name.endswith("gripper.pos") else max_angle_step for name in ACTION_NAMES],
            dtype=np.float32,
        )
        target = current + np.clip(predicted_action - current, -limits, limits)

        # Neutralize any stale goal before torque is enabled.
        for arm, values in zip(arms, current_by_arm, strict=True):
            arm.bus.sync_write("Goal_Position", values)
        for arm in arms:
            arm.bus.enable_torque(num_retry=2)

        left_target = dict(zip(JOINTS, map(float, target[:6]), strict=True))
        right_target = dict(zip(JOINTS, map(float, target[6:]), strict=True))
        arms[0].bus.sync_write("Goal_Position", left_target)
        arms[1].bus.sync_write("Goal_Position", right_target)
        time.sleep(0.8)

        feedback_by_arm = [arm.bus.sync_read("Present_Position", num_retry=2) for arm in arms]
        feedback = np.asarray(
            [value for values in feedback_by_arm for value in (values[joint] for joint in JOINTS)],
            dtype=np.float32,
        )
        return current, target, feedback
    finally:
        for arm in arms:
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=True)


def read_camera(path: str, warmup_s: float = 4.5) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {path}")
    frame = None
    ok = False
    try:
        # These wrist cameras initially produce almost fully saturated frames.
        # Keep the stream open until auto-exposure converges, matching video preview/recording.
        deadline = time.monotonic() + warmup_s
        while time.monotonic() < deadline:
            ok, frame = cap.read()
        # Always fetch one final frame after the warm-up deadline.
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot read camera {path}")
    finally:
        cap.release()
    if frame.shape != (480, 640, 3):
        raise RuntimeError(f"Unexpected frame shape from {path}: {frame.shape}")
    # Match safe_bimanual_record.py exactly: BGR->RGB, then flip vertically and horizontally.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.flip(cv2.flip(rgb, 0), 1)
    preview_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb, preview_bgr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints/pi05_so101_bimanual_step_030000",
    )
    parser.add_argument("--execute-one-step", action="store_true")
    parser.add_argument("--max-angle-step", type=float, default=1.0)
    parser.add_argument("--max-gripper-step", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "runtime_checks/20261105_real_pi05",
    )
    parser.add_argument(
        "--task",
        default=(
            "Use the left gripper to move the blue test tube rack to the right while "
            "the right gripper places the white test tube into the rack."
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    left = read_arm(
        LEFT_FOLLOWER_PORT,
        "bimanual_follower_left",
        Path(__file__).parent / "calibration/robots",
    )
    right = read_arm(
        RIGHT_FOLLOWER_PORT,
        "bimanual_follower_right",
        Path(__file__).parent / "calibration/robots",
    )
    state = np.asarray([*(left[j] for j in JOINTS), *(right[j] for j in JOINTS)], dtype=np.float32)

    images: dict[str, np.ndarray] = {}
    for name, path in CAMERAS.items():
        images[name], preview = read_camera(path)
        cv2.imwrite(str(args.output_dir / f"{name}_rot180.jpg"), preview)

    observation = {
        "observation.state": state,
        **{f"observation.images.{name}": image for name, image in images.items()},
    }

    cfg = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
    policy = PI05Policy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True).eval()
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=str(args.checkpoint))
    policy.reset()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    action = predict_action(
        observation,
        policy,
        torch.device("cuda"),
        preprocessor,
        postprocessor,
        use_amp=False,
        task=args.task,
        robot_type="bi_so_follower",
    ).squeeze(0).detach().cpu().numpy()
    torch.cuda.synchronize()
    latency_s = time.perf_counter() - start
    delta = action - state

    result = {
        "dry_run": True,
        "motors_commanded": False,
        "checkpoint": str(args.checkpoint.resolve()),
        "task": args.task,
        "state": dict(zip(ACTION_NAMES, map(float, state), strict=True)),
        "predicted_first_action": dict(zip(ACTION_NAMES, map(float, action), strict=True)),
        "delta_from_current": dict(zip(ACTION_NAMES, map(float, delta), strict=True)),
        "max_abs_delta": float(np.abs(delta).max()),
        "latency_s": latency_s,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
        "camera_paths": CAMERAS,
    }
    if args.execute_one_step:
        before, target, feedback = execute_bounded_action(
            action,
            Path(__file__).parent / "calibration/robots",
            args.max_angle_step,
            args.max_gripper_step,
        )
        result.update(
            {
                "dry_run": False,
                "motors_commanded": True,
                "execution_limits": {
                    "angle_degrees": args.max_angle_step,
                    "gripper_units": args.max_gripper_step,
                },
                "state_immediately_before_command": dict(
                    zip(ACTION_NAMES, map(float, before), strict=True)
                ),
                "bounded_target": dict(zip(ACTION_NAMES, map(float, target), strict=True)),
                "feedback_after_0_8_s": dict(zip(ACTION_NAMES, map(float, feedback), strict=True)),
                "commanded_delta": dict(zip(ACTION_NAMES, map(float, target - before), strict=True)),
                "measured_delta": dict(zip(ACTION_NAMES, map(float, feedback - before), strict=True)),
            }
        )
    output = args.output_dir / "dry_run_result.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved report to {output}")


if __name__ == "__main__":
    main()
