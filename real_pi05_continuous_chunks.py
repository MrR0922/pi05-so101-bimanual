#!/usr/bin/env python3
"""Continuously replan and execute PI0.5 chunks until visual task completion."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

from real_pi05_dry_run import ACTION_NAMES, CAMERAS, make_arm
from real_pi05_one_chunk import calibrated_limits
from real_pi05_rollout import LEFT_PORT, RIGHT_PORT, TASK, read_state, write_target


ROOT = Path(__file__).parent
OUT = ROOT / "runtime_checks/colored_tubes_step030000_continuous_20261110_retry1"
STOP = False
MAX_CHUNKS = 50
ACTIONS_PER_CHUNK = 50
MODEL_HZ = 30.0
CONTROL_HZ = float(os.environ.get("PI05_CONTROL_HZ", "30"))


def upsample_targets(state: np.ndarray, targets: np.ndarray, control_hz: float) -> np.ndarray:
    """Interpolate model-rate targets without changing the chunk's duration."""
    ratio = control_hz / MODEL_HZ
    steps_per_action = round(ratio)
    if control_hz < MODEL_HZ or not np.isclose(ratio, steps_per_action):
        raise ValueError(
            f"control_hz must be an integer multiple of {MODEL_HZ:g} Hz, got {control_hz:g}"
        )
    if steps_per_action == 1:
        return targets
    previous = np.vstack([state, targets[:-1]])
    fractions = np.arange(1, steps_per_action + 1, dtype=np.float32) / steps_per_action
    interpolated = previous[:, None, :] + fractions[None, :, None] * (targets - previous)[:, None, :]
    return interpolated.reshape(-1, targets.shape[-1])


def stop_requested(_signum, _frame):
    global STOP
    STOP = True


def open_cameras():
    caps = {}
    for name, path in CAMERAS.items():
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {name}: {path}")
        caps[name] = cap
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        for cap in caps.values():
            if not cap.read()[0]:
                raise RuntimeError("Camera warmup read failed")
    return caps


def capture(caps, chunk_index: int):
    images = {}
    previews = {}
    for name, cap in caps.items():
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Camera read failed: {name}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.flip(rgb, -1)
        images[name] = rgb
        previews[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(OUT / f"chunk_{chunk_index:03d}_{name}.jpg"), previews[name])
    return images, previews


def show_live_preview(previews, chunk_index: int) -> bool:
    """Show the latest planning frames without adding USB reads to the control loop."""
    panels = []
    for name in ("scene", "left_wrist", "right_wrist"):
        frame = previews[name]
        panel = cv2.resize(frame, (426, 320), interpolation=cv2.INTER_AREA)
        cv2.putText(
            panel,
            f"{name}  plan={chunk_index + 1}/{MAX_CHUNKS}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel)
    cv2.imshow("PI0.5 live cameras - q/Esc to stop", np.hstack(panels))
    return cv2.waitKey(1) & 0xFF in (ord("q"), 27)


def blue_components(scene_bgr):
    hsv = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 70, 40), (145, 255, 255))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    components = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area >= 50:
            components.append({"bbox": [x, y, w, h], "area": area, "centroid": centroids[i].tolist()})
    return sorted(components, key=lambda value: value["area"], reverse=True)


def visual_success(components) -> bool:
    if not components or components[0]["area"] < 3000:
        return False
    rack = components[0]
    rack_center = np.asarray(rack["centroid"])
    rack_moved_right = rack_center[0] >= 260
    cap_near_rack = any(
        50 <= item["area"] <= 1500
        and np.linalg.norm(np.asarray(item["centroid"]) - rack_center) <= 100
        for item in components[1:]
    )
    # If the cap overlaps the rack it can merge into the large component.
    cap_merged = len(components) == 1 and rack["area"] >= 8500
    return bool(rack_moved_right and (cap_near_rack or cap_merged))


def main() -> None:
    global STOP
    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    low, high = calibrated_limits()
    records = []
    stop_reason = "unknown"

    print("Loading model while torque is off...", flush=True)
    checkpoint = ROOT / "checkpoints/pi05_colored_tubes_step_030000"
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    policy = PI05Policy.from_pretrained(checkpoint, config=cfg, local_files_only=True).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(checkpoint))
    print("Opening and warming persistent cameras for 5 seconds...", flush=True)
    caps = open_cameras()
    cv2.namedWindow("PI0.5 live cameras - q/Esc to stop", cv2.WINDOW_NORMAL)

    calibration = ROOT / "calibration/robots"
    arms = (
        make_arm(LEFT_PORT, "bimanual_follower_left", calibration),
        make_arm(RIGHT_PORT, "bimanual_follower_right", calibration),
    )
    try:
        for arm in arms:
            arm.bus.connect()
        current = read_state(arms)
        write_target(arms, current)
        for arm in arms:
            arm.bus.sync_write("Torque_Enable", {motor: 1 for motor in arm.bus.motors})
            arm.bus.sync_write("Lock", {motor: 1 for motor in arm.bus.motors})
        for arm in arms:
            torque_state = arm.bus.sync_read("Torque_Enable", num_retry=10)
            if any(value != 1 for value in torque_state.values()):
                raise RuntimeError(f"Torque enable verification failed: {torque_state}")
        print(
            f"Continuous execution started; model={MODEL_HZ:g}Hz control={CONTROL_HZ:g}Hz "
            "(duration-preserving interpolation); torque stays enabled between chunks",
            flush=True,
        )

        for chunk_index in range(MAX_CHUNKS):
            if STOP:
                stop_reason = "signal"
                break
            state = read_state(arms)
            images, previews = capture(caps, chunk_index)
            observation = {
                "observation.state": state.copy(),
                **{f"observation.images.{name}": value for name, value in images.items()},
            }
            with torch.inference_mode():
                batch = prepare_observation_for_inference(
                    observation, torch.device("cuda"), TASK, "bi_so_follower"
                )
                batch = pre(batch)
                started = time.perf_counter()
                actions = post(policy.predict_action_chunk(batch)).squeeze(0).detach().cpu().numpy()
                inference_s = time.perf_counter() - started
            if actions.shape != (50, 12) or not np.isfinite(actions).all():
                raise RuntimeError("Invalid policy action chunk")
            targets = np.clip(actions, low, high)
            max_jump = float(np.abs(np.diff(np.vstack([state, targets]), axis=0)).max())
            if max_jump > 45.0:
                raise RuntimeError(f"Abnormal action jump {max_jump:.3f}")
            control_targets = upsample_targets(state, targets[:ACTIONS_PER_CHUNK], CONTROL_HZ)
            max_control_jump = float(
                np.abs(np.diff(np.vstack([state, control_targets]), axis=0)).max()
            )
            chunk_start = time.monotonic()
            feedback = state
            preview_stride = max(1, round(CONTROL_HZ / 30.0))
            for index, target in enumerate(control_targets):
                if STOP:
                    break
                deadline = chunk_start + index / CONTROL_HZ
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                write_target(arms, target)
                feedback = read_state(arms)
                if index % preview_stride == 0 and show_live_preview(previews, chunk_index):
                    STOP = True
                    stop_reason = "operator_preview_stop"
                    break

            temperatures = [arm.bus.sync_read("Present_Temperature", num_retry=2) for arm in arms]
            max_temp = max(value for side in temperatures for value in side.values())
            components = blue_components(previews["scene"])
            # Color proximity is not sufficient to prove insertion/release; keep
            # executing and require post-run visual confirmation by the operator.
            complete = False
            record = {
                "chunk": chunk_index,
                "inference_s": inference_s,
                "max_jump": max_jump,
                "max_control_jump": max_control_jump,
                "model_hz": MODEL_HZ,
                "control_hz": CONTROL_HZ,
                "model_actions": ACTIONS_PER_CHUNK,
                "control_actions": len(control_targets),
                "clamped_values": int((actions != targets).sum()),
                "state": state.tolist(),
                "feedback": feedback.tolist(),
                "max_temperature_c": max_temp,
                "blue_components": components,
                "visual_success": complete,
            }
            records.append(record)
            (OUT / "progress.json").write_text(json.dumps(records, indent=2) + "\n")
            print(
                f"chunk={chunk_index} inference={inference_s:.3f}s model_jump={max_jump:.2f} "
                f"control_jump={max_control_jump:.2f} control_steps={len(control_targets)} "
                f"clamped={record['clamped_values']} temp={max_temp} success={complete}",
                flush=True,
            )
            if max_temp >= 65:
                stop_reason = f"temperature_{max_temp}"
                break
            if complete:
                stop_reason = "visual_task_complete"
                break
        else:
            stop_reason = f"max_chunks_{MAX_CHUNKS}"
    except Exception as exc:
        stop_reason = f"exception_{type(exc).__name__}: {exc}"
        raise
    finally:
        for arm in arms:
            if arm.bus.is_connected:
                try:
                    arm.bus.sync_write("Torque_Enable", {motor: 0 for motor in arm.bus.motors})
                    arm.bus.sync_write("Lock", {motor: 0 for motor in arm.bus.motors})
                    torque_state = arm.bus.sync_read("Torque_Enable", num_retry=10)
                    if any(value != 0 for value in torque_state.values()):
                        print(f"WARNING: torque disable verification failed: {torque_state}", flush=True)
                except Exception as exc:
                    print(f"WARNING: explicit torque disable failed: {exc}", flush=True)
                finally:
                    arm.bus.disconnect(disable_torque=False)
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()
        (OUT / "summary.json").write_text(
            json.dumps({"stop_reason": stop_reason, "chunks": len(records)}, indent=2) + "\n"
        )
        print(f"Stopped: {stop_reason}; torque disabled", flush=True)


if __name__ == "__main__":
    main()
