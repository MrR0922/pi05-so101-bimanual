#!/usr/bin/env python3
"""Execute exactly one PI0.5 action chunk, clamped to calibrated motor ranges."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

from real_pi05_dry_run import ACTION_NAMES, CAMERAS, JOINTS, make_arm, read_camera
from real_pi05_rollout import LEFT_PORT, RIGHT_PORT, TASK, read_state, write_target


ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints/pi05_so101_bimanual_step_005000"
OUTPUT_DIR = ROOT / "runtime_checks/20261106_step005000_legacy_one_chunk"


def calibrated_limits() -> tuple[np.ndarray, np.ndarray]:
    lows = []
    highs = []
    for filename in ("bimanual_follower_left.json", "bimanual_follower_right.json"):
        calibration = json.loads((ROOT / "calibration/robots" / filename).read_text())
        for joint in JOINTS:
            if joint == "gripper":
                lows.append(0.0)
                highs.append(100.0)
            else:
                low_raw = calibration[joint]["range_min"]
                high_raw = calibration[joint]["range_max"]
                midpoint = (low_raw + high_raw) / 2
                lows.append((low_raw - midpoint) * 360 / 4095)
                highs.append((high_raw - midpoint) * 360 / 4095)
    return np.asarray(lows, dtype=np.float32), np.asarray(highs, dtype=np.float32)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading model with motor torque off...", flush=True)
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    policy = PI05Policy.from_pretrained(CHECKPOINT, config=cfg, local_files_only=True).eval()
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=str(CHECKPOINT))

    calibration_dir = ROOT / "calibration/robots"
    arms = (
        make_arm(LEFT_PORT, "bimanual_follower_left", calibration_dir),
        make_arm(RIGHT_PORT, "bimanual_follower_right", calibration_dir),
    )
    torque_enabled = False
    records = []
    try:
        for arm in arms:
            arm.bus.connect()
        observed_state = read_state(arms)
        images = {}
        for name, path in CAMERAS.items():
            images[name], _preview = read_camera(path)
        observation = {
            "observation.state": observed_state.copy(),
            **{f"observation.images.{name}": image for name, image in images.items()},
        }
        with torch.inference_mode():
            batch = prepare_observation_for_inference(
                observation, torch.device("cuda"), TASK, "bi_so_follower"
            )
            batch = preprocessor(batch)
            infer_start = time.perf_counter()
            chunk = policy.predict_action_chunk(batch)
            chunk = postprocessor(chunk).squeeze(0).detach().cpu().numpy()
            inference_s = time.perf_counter() - infer_start

        if chunk.shape != (50, 12) or not np.isfinite(chunk).all():
            raise RuntimeError(f"Invalid action chunk: shape={chunk.shape}")
        low, high = calibrated_limits()
        clamped = np.clip(chunk, low, high)
        pre_execute_state = read_state(arms)
        state_drift = float(np.abs(pre_execute_state - observed_state).max())
        path = np.vstack([pre_execute_state, clamped])
        max_step_jump = float(np.abs(np.diff(path, axis=0)).max())
        if state_drift > 5.0:
            raise RuntimeError(f"State drifted {state_drift:.3f} before execution")
        if max_step_jump > 45.0:
            raise RuntimeError(f"Refusing abnormal consecutive target jump {max_step_jump:.3f}")
        print(
            f"Plan ready: inference={inference_s:.3f}s state_drift={state_drift:.3f} "
            f"max_step_jump={max_step_jump:.3f} clamped_values={int((chunk != clamped).sum())}",
            flush=True,
        )

        # Neutralize stale stored goals before enabling torque.
        write_target(arms, pre_execute_state)
        for arm in arms:
            arm.bus.enable_torque(num_retry=2)
        torque_enabled = True
        start = time.monotonic()
        for index, target in enumerate(clamped):
            deadline = start + index / 30.0
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            write_target(arms, target)
            feedback = read_state(arms)
            records.append(
                {
                    "index": index,
                    "time_s": time.monotonic() - start,
                    "raw_target": chunk[index].tolist(),
                    "clamped_target": target.tolist(),
                    "feedback": feedback.tolist(),
                }
            )
        time.sleep(0.25)
        final_feedback = read_state(arms)
        result = {
            "completed": True,
            "inference_s": inference_s,
            "state_drift": state_drift,
            "max_step_jump": max_step_jump,
            "calibrated_min": dict(zip(ACTION_NAMES, map(float, low), strict=True)),
            "calibrated_max": dict(zip(ACTION_NAMES, map(float, high), strict=True)),
            "initial_state": dict(zip(ACTION_NAMES, map(float, pre_execute_state), strict=True)),
            "final_feedback": dict(zip(ACTION_NAMES, map(float, final_feedback), strict=True)),
            "records": records,
        }
        (OUTPUT_DIR / "one_chunk.json").write_text(json.dumps(result, indent=2) + "\n")
        print("One action chunk completed", flush=True)
    finally:
        for arm in arms:
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=True)
        print(f"Torque disabled (had_been_enabled={torque_enabled})", flush=True)


if __name__ == "__main__":
    main()
