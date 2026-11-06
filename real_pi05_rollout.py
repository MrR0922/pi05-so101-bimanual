#!/usr/bin/env python3
"""Safety-bounded low-speed PI0.5 rollout for the real bimanual SO-101."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

from real_pi05_dry_run import ACTION_NAMES, CAMERAS, JOINTS, make_arm, read_camera


TASK = (
    "Use the left gripper to move the blue test tube rack to the right while "
    "the right gripper places the white test tube into the rack."
)
LEFT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00"
RIGHT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00"


class StopRequested:
    value = False


def read_state(arms) -> np.ndarray:
    readings = [arm.bus.sync_read("Present_Position", num_retry=2) for arm in arms]
    return np.asarray(
        [value for reading in readings for value in (reading[joint] for joint in JOINTS)],
        dtype=np.float32,
    )


def write_target(arms, target: np.ndarray) -> None:
    arms[0].bus.sync_write("Goal_Position", dict(zip(JOINTS, map(float, target[:6]), strict=True)))
    arms[1].bus.sync_write("Goal_Position", dict(zip(JOINTS, map(float, target[6:]), strict=True)))


def capture_observation(state: np.ndarray, frame_dir: Path, plan_index: int) -> dict:
    images = {}
    for name, path in CAMERAS.items():
        rgb, preview = read_camera(path)
        images[name] = rgb
        import cv2

        cv2.imwrite(str(frame_dir / f"plan_{plan_index:03d}_{name}.jpg"), preview)
    return {
        "observation.state": state.copy(),
        **{f"observation.images.{name}": image for name, image in images.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints/pi05_so101_bimanual_step_030000",
    )
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--control-hz", type=float, default=5.0)
    parser.add_argument("--actions-per-plan", type=int, default=5)
    parser.add_argument("--max-angle-step", type=float, default=0.5)
    parser.add_argument("--max-gripper-step", type=float, default=0.5)
    parser.add_argument("--max-total-excursion", type=float, default=15.0)
    parser.add_argument("--max-tracking-error", type=float, default=5.0)
    parser.add_argument("--max-command-lead", type=float, default=1.0)
    parser.add_argument("--task", default=TASK)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "runtime_checks/20261105_rollout_01",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = args.output_dir / "frames"
    frame_dir.mkdir(exist_ok=True)

    stats = json.loads(
        (Path(__file__).parent / "datasets_merged/so101_bimanual_train/meta/stats.json").read_text()
    )["action"]
    dataset_min = np.asarray(stats["min"], dtype=np.float32)
    dataset_max = np.asarray(stats["max"], dtype=np.float32)
    step_limits = np.asarray(
        [args.max_gripper_step if name.endswith("gripper.pos") else args.max_angle_step for name in ACTION_NAMES],
        dtype=np.float32,
    )

    print("Loading PI0.5 checkpoint before enabling motor torque...", flush=True)
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
    policy = PI05Policy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True).eval()
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=str(args.checkpoint))
    policy.reset()

    calibration_dir = Path(__file__).parent / "calibration/robots"
    arms = (
        make_arm(LEFT_PORT, "bimanual_follower_left", calibration_dir),
        make_arm(RIGHT_PORT, "bimanual_follower_right", calibration_dir),
    )
    records = []
    started_at = None
    stop_reason = "duration_complete"

    def request_stop(signum, _frame):
        StopRequested.value = True
        print(f"Stop signal {signum} received", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        for arm in arms:
            arm.bus.connect()
        initial = read_state(arms)
        # If startup is marginally outside the dataset envelope, include that
        # exact startup value so the first command still obeys the per-tick ramp.
        lower = np.maximum(np.minimum(dataset_min, initial), initial - args.max_total_excursion)
        upper = np.minimum(np.maximum(dataset_max, initial), initial + args.max_total_excursion)

        # Prevent an old stored goal from being applied when torque comes on.
        write_target(arms, initial)
        for arm in arms:
            arm.bus.enable_torque(num_retry=2)
        print("Torque enabled at neutralized current positions; rollout starting", flush=True)

        started_at = time.monotonic()
        plan_index = 0
        tick_index = 0
        commanded = initial.copy()
        while time.monotonic() - started_at < args.duration_s and not StopRequested.value:
            state = read_state(arms)
            observation = capture_observation(state, frame_dir, plan_index)
            if time.monotonic() - started_at >= args.duration_s or StopRequested.value:
                break
            with torch.inference_mode():
                batch = prepare_observation_for_inference(
                    observation, torch.device("cuda"), args.task, "bi_so_follower"
                )
                batch = preprocessor(batch)
                inference_start = time.perf_counter()
                chunk = policy.predict_action_chunk(batch)
                chunk = postprocessor(chunk).squeeze(0).detach().cpu().numpy()
                inference_s = time.perf_counter() - inference_start
            if not np.isfinite(chunk).all():
                raise RuntimeError("Policy returned non-finite actions")
            print(
                f"plan={plan_index} t={time.monotonic()-started_at:.1f}s inference={inference_s:.3f}s",
                flush=True,
            )

            for raw_target in chunk[: args.actions_per_plan]:
                if StopRequested.value or time.monotonic() - started_at >= args.duration_s:
                    break
                tick_start = time.monotonic()
                current = read_state(arms)
                # Ramp from the last commanded target, not the latest feedback. This
                # crosses servo deadband while the tracking-error watchdog bounds lag.
                lag = np.abs(commanded - current)
                advance = lag < args.max_command_lead
                bounded = commanded.copy()
                bounded[advance] += np.clip(
                    raw_target[advance] - commanded[advance],
                    -step_limits[advance],
                    step_limits[advance],
                )
                bounded = np.clip(bounded, lower, upper)
                pre_error = np.abs(commanded - current)
                if pre_error.max() > args.max_tracking_error:
                    stop_reason = f"precommand_tracking_error_{pre_error.max():.3f}"
                    StopRequested.value = True
                    print(f"EMERGENCY STOP: {stop_reason}", flush=True)
                    break
                write_target(arms, bounded)
                commanded = bounded

                remaining = 1.0 / args.control_hz - (time.monotonic() - tick_start)
                if remaining > 0:
                    time.sleep(remaining)
                feedback = read_state(arms)
                tracking_error = np.abs(bounded - feedback)
                records.append(
                    {
                        "tick": tick_index,
                        "time_s": time.monotonic() - started_at,
                        "current": current.tolist(),
                        "raw_target": raw_target.tolist(),
                        "bounded_target": bounded.tolist(),
                        "feedback": feedback.tolist(),
                        "max_tracking_error": float(tracking_error.max()),
                    }
                )
                if tracking_error.max() > args.max_tracking_error:
                    stop_reason = f"tracking_error_{tracking_error.max():.3f}"
                    StopRequested.value = True
                    print(f"EMERGENCY STOP: {stop_reason}", flush=True)
                    break
                tick_index += 1
            plan_index += 1
    except Exception as exc:
        stop_reason = f"exception_{type(exc).__name__}: {exc}"
        raise
    finally:
        for arm in arms:
            if arm.bus.is_connected:
                try:
                    arm.bus.disconnect(disable_torque=True)
                except Exception as exc:
                    print(f"WARNING: torque-disable/disconnect failed: {exc}", flush=True)
        summary = {
            "stop_reason": stop_reason,
            "duration_s": None if started_at is None else time.monotonic() - started_at,
            "ticks": len(records),
            "task": args.task,
            "limits": {
                "angle_step": args.max_angle_step,
                "gripper_step": args.max_gripper_step,
                "total_excursion": args.max_total_excursion,
                "tracking_error": args.max_tracking_error,
                "command_lead": args.max_command_lead,
            },
            "records": records,
        }
        (args.output_dir / "rollout.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"Torque disabled. stop_reason={stop_reason} ticks={len(records)}", flush=True)


if __name__ == "__main__":
    main()
