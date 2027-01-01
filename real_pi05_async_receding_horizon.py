#!/usr/bin/env python3
"""Asynchronous receding-horizon PI0.5 control for the real bimanual SO-101.

Model inference runs in one background worker.  The main thread is the only
owner of cameras and motor buses and continues the current trajectory at the
control rate while the next plan is inferred.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

from real_pi05_dry_run import ACTION_NAMES, CAMERAS, make_arm
from real_pi05_one_chunk import calibrated_limits
from real_pi05_rollout import LEFT_PORT, RIGHT_PORT, read_state, write_target


ROOT = Path(__file__).parent
EXPECTED_CHUNK_SHAPE = (50, 12)


@dataclass(frozen=True)
class InferenceRequest:
    request_id: int
    control_tick: int
    captured_at: float
    observation: dict


@dataclass(frozen=True)
class InferenceResult:
    request_id: int
    control_tick: int
    captured_at: float
    finished_at: float
    actions: np.ndarray | None
    error: str | None = None

    @property
    def inference_latency_s(self) -> float:
        return self.finished_at - self.captured_at


class LatestSlot:
    """Thread-safe single slot: a new pending value replaces the old one."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=1)

    def put_latest(self, value) -> None:
        try:
            self._queue.put_nowait(value)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put_nowait(value)

    def get(self, timeout: float | None = None):
        return self._queue.get(timeout=timeout)

    def get_nowait(self):
        return self._queue.get_nowait()


class InferenceWorker:
    """Exactly one inference may run; pending requests use latest-only policy."""

    def __init__(self, infer: Callable[[dict], np.ndarray]) -> None:
        self._infer = infer
        self._requests = LatestSlot()
        self._results = LatestSlot()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pi05-inference", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, request: InferenceRequest) -> None:
        self._requests.put_latest(request)

    def get_result(self, timeout: float | None = None) -> InferenceResult:
        return self._results.get(timeout=timeout)

    def get_result_nowait(self) -> InferenceResult:
        return self._results.get_nowait()

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._requests.put_latest(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            print("WARNING: inference worker did not stop before timeout", flush=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                request = self._requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                break
            try:
                actions = self._infer(request.observation)
                result = InferenceResult(
                    request.request_id,
                    request.control_tick,
                    request.captured_at,
                    time.monotonic(),
                    actions,
                )
            except Exception as exc:  # Propagate safely to the motor-owning thread.
                result = InferenceResult(
                    request.request_id,
                    request.control_tick,
                    request.captured_at,
                    time.monotonic(),
                    None,
                    f"{type(exc).__name__}: {exc}",
                )
            self._results.put_latest(result)


def latency_action_offset(captured_at: float, received_at: float, control_hz: float) -> int:
    """Map observation age to the first still-current action in its chunk."""
    return max(0, int(math.floor(max(0.0, received_at - captured_at) * control_hz)))


def cosine_blend(old_targets: np.ndarray, new_targets: np.ndarray, steps: int) -> np.ndarray:
    """Blend old and new absolute joint targets, reaching the new plan at the window end."""
    new_targets = np.asarray(new_targets, dtype=np.float32).copy()
    old_targets = np.asarray(old_targets, dtype=np.float32)
    count = min(steps, len(old_targets), len(new_targets))
    if count <= 0:
        return new_targets
    for index in range(count):
        # alpha is strictly positive on the first step and exactly one on the last.
        progress = (index + 1) / count
        alpha = 0.5 - 0.5 * math.cos(math.pi * progress)
        new_targets[index] = (1.0 - alpha) * old_targets[index] + alpha * new_targets[index]
    return new_targets


def startup_blend(initial_state: np.ndarray, new_targets: np.ndarray, steps: int) -> np.ndarray:
    """Ease from the measured startup pose into the first latency-aligned plan."""
    initial_state = np.asarray(initial_state, dtype=np.float32)
    new_targets = np.asarray(new_targets, dtype=np.float32)
    if initial_state.shape != (EXPECTED_CHUNK_SHAPE[1],):
        raise ValueError(f"Invalid initial state shape: {initial_state.shape}")
    old_targets = np.repeat(initial_state[None, :], len(new_targets), axis=0)
    return cosine_blend(old_targets, new_targets, steps)


def insert_midpoints(targets: np.ndarray) -> np.ndarray:
    """Double trajectory rate by inserting one midpoint between adjacent targets."""
    targets = np.asarray(targets, dtype=np.float32)
    if len(targets) < 2:
        return targets.copy()
    expanded = np.empty((len(targets) * 2 - 1, targets.shape[1]), dtype=np.float32)
    expanded[0::2] = targets
    expanded[1::2] = (targets[:-1] + targets[1:]) * 0.5
    return expanded


def validate_and_align_chunk(
    result: InferenceResult,
    received_at: float,
    control_hz: float,
    low: np.ndarray,
    high: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    if result.error is not None:
        raise RuntimeError(f"Inference request {result.request_id} failed: {result.error}")
    actions = np.asarray(result.actions)
    if actions.shape != EXPECTED_CHUNK_SHAPE or not np.isfinite(actions).all():
        raise RuntimeError(f"Invalid action chunk: shape={actions.shape}")
    offset = latency_action_offset(result.captured_at, received_at, control_hz)
    if offset >= len(actions):
        raise RuntimeError(f"Inference result expired: offset={offset}, chunk={len(actions)}")
    clamped = np.clip(actions, low, high).astype(np.float32, copy=False)
    return clamped[offset:], offset, int(np.count_nonzero(actions != clamped))


def open_cameras() -> dict[str, cv2.VideoCapture]:
    caps: dict[str, cv2.VideoCapture] = {}
    try:
        for name, path in CAMERAS.items():
            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Cannot open {name}: {path}")
            caps[name] = cap
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            for name, cap in caps.items():
                if not cap.read()[0]:
                    raise RuntimeError(f"Camera warmup failed: {name}")
        return caps
    except Exception:
        for cap in caps.values():
            cap.release()
        raise


def capture_observation(
    caps: dict[str, cv2.VideoCapture], state: np.ndarray, retries: int
) -> tuple[dict | None, dict[str, np.ndarray] | None, str | None]:
    """Read all cameras in the control thread, retrying transient dropped frames."""
    images: dict[str, np.ndarray] = {}
    previews: dict[str, np.ndarray] = {}
    for name, cap in caps.items():
        frame = None
        for _attempt in range(retries + 1):
            ok, candidate = cap.read()
            if ok and candidate is not None and candidate.shape == (480, 640, 3):
                frame = candidate
                break
            time.sleep(0.002)
        if frame is None:
            return None, None, f"camera_drop_{name}"
        rotated_bgr = cv2.flip(frame, -1)
        previews[name] = rotated_bgr
        images[name] = cv2.cvtColor(rotated_bgr, cv2.COLOR_BGR2RGB)
    observation = {
        "observation.state": state.copy(),
        **{f"observation.images.{name}": image for name, image in images.items()},
    }
    return observation, previews, None


def show_preview(previews: dict[str, np.ndarray], plan_count: int, max_plans: int) -> bool:
    panels = []
    for name in ("scene", "left_wrist", "right_wrist"):
        panel = cv2.resize(previews[name], (426, 320), interpolation=cv2.INTER_AREA)
        cv2.putText(
            panel,
            f"{name} plans={plan_count}/{max_plans}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel)
    cv2.imshow("PI0.5 async receding horizon - q/Esc to stop", np.hstack(panels))
    return cv2.waitKey(1) & 0xFF in (ord("q"), 27)


def make_infer_function(checkpoint: Path, task: str) -> Callable[[dict], np.ndarray]:
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    policy = PI05Policy.from_pretrained(checkpoint, config=cfg, local_files_only=True).eval()
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=str(checkpoint))
    policy.reset()

    def infer(observation: dict) -> np.ndarray:
        with torch.inference_mode():
            batch = prepare_observation_for_inference(
                observation, torch.device("cuda"), task, "bi_so_follower"
            )
            batch = preprocessor(batch)
            return (
                postprocessor(policy.predict_action_chunk(batch))
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
            )

    return infer


def verify_torque_off(calibration_dir: Path) -> bool:
    """Fresh, read-only post-shutdown verification; never claims success on read failure."""
    checks = []
    for label, port, arm_id in (
        ("left", LEFT_PORT, "bimanual_follower_left"),
        ("right", RIGHT_PORT, "bimanual_follower_right"),
    ):
        arm = make_arm(port, arm_id, calibration_dir)
        try:
            arm.bus.connect()
            values = arm.bus.sync_read("Torque_Enable", num_retry=10)
            off = all(value == 0 for value in values.values())
            checks.append(off)
            print(f"Post-shutdown torque check {label}: {values} all_zero={off}", flush=True)
        except Exception as exc:
            checks.append(False)
            print(f"WARNING: unable to verify {label} torque state: {exc}", flush=True)
        finally:
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)
    return all(checks)


def enable_torque_verified(arm) -> dict[str, int]:
    """Enable all motors with sync writes, then verify every motor by readback.

    Some STS3215 units are configured with Response_Status_Level=1 and do not
    reliably acknowledge addressed write instructions even when the register
    update succeeds. A sync write followed by a sync read avoids treating a
    missing write acknowledgement as a failed command while preserving the
    safety invariant that control starts only when all motors report enabled.
    """
    values = {motor: 1 for motor in arm.bus.motors}
    arm.bus.sync_write("Torque_Enable", values)
    arm.bus.sync_write("Lock", values)
    enabled = arm.bus.sync_read("Torque_Enable", num_retry=10)
    if any(value != 1 for value in enabled.values()):
        raise RuntimeError(f"Torque enable verification failed: {enabled}")
    return enabled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/pi05_so101_bimanual_step_030000",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runtime_checks/20261107_step030000_async_receding_horizon",
    )
    parser.add_argument("--max-plans", type=int, default=50)
    parser.add_argument(
        "--task",
        default="Place the colored test tubes from the table into the test tube rack.",
    )
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds; 0 disables time limit")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument(
        "--model-hz",
        type=float,
        default=30.0,
        help="Native action rate used only for inference-latency alignment",
    )
    parser.add_argument(
        "--interpolate-midpoints",
        action="store_true",
        help="Insert one midpoint between model actions (30 Hz model -> 60 Hz control)",
    )
    parser.add_argument("--replan-steps", type=int, default=8)
    parser.add_argument("--blend-steps", type=int, default=15)
    parser.add_argument("--max-tracking-error", type=float, default=15.0)
    parser.add_argument(
        "--max-jump",
        type=float,
        default=45.0,
        help="Maximum accepted plan or per-tick command jump in degrees",
    )
    parser.add_argument(
        "--max-step-ratio",
        type=float,
        default=1.0,
        help="Maximum fraction of the model-to-command delta applied per control tick",
    )
    parser.add_argument(
        "--max-joint-step",
        type=float,
        default=0.0,
        help="Maximum commanded joint change in degrees per tick; 0 disables",
    )
    parser.add_argument(
        "--max-gripper-step",
        type=float,
        default=0.0,
        help="Maximum commanded gripper-position change per tick; 0 disables",
    )
    parser.add_argument("--temperature-limit", type=int, default=65)
    parser.add_argument("--temperature-check-steps", type=int, default=15)
    parser.add_argument("--camera-retries", type=int, default=3)
    args = parser.parse_args()
    if args.control_hz <= 0 or args.model_hz <= 0 or args.max_plans <= 0 or args.replan_steps <= 0:
        parser.error("control-hz, model-hz, max-plans, and replan-steps must be positive")
    if not 0 <= args.blend_steps <= 50:
        parser.error("blend-steps must be in [0, 50]; 0 disables blending")
    if not 0.0 < args.max_step_ratio <= 1.0:
        parser.error("max-step-ratio must be in (0, 1]")
    if args.max_joint_step < 0.0 or args.max_gripper_step < 0.0:
        parser.error("max-joint-step and max-gripper-step must be non-negative")
    if args.max_jump <= 0.0:
        parser.error("max-jump must be positive")
    if args.temperature_check_steps <= 0 or args.camera_retries < 0:
        parser.error("invalid temperature-check-steps or camera-retries")
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    stop_reason = "unknown"
    records = []
    low, high = calibrated_limits()
    step_limits = np.full(EXPECTED_CHUNK_SHAPE[1], args.max_joint_step, dtype=np.float32)
    step_limits[[5, 11]] = args.max_gripper_step
    calibration_dir = ROOT / "calibration/robots"

    def request_stop(signum, _frame) -> None:
        stop_event.set()
        print(f"Stop signal {signum} received", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print("Loading 30000-step PI0.5 while torque is off...", flush=True)
    infer = make_infer_function(args.checkpoint, args.task)
    worker = InferenceWorker(infer)
    worker.start()
    caps: dict[str, cv2.VideoCapture] = {}
    arms = (
        make_arm(LEFT_PORT, "bimanual_follower_left", calibration_dir),
        make_arm(RIGHT_PORT, "bimanual_follower_right", calibration_dir),
    )
    plans_submitted = 0
    plans_applied = 0
    dropped_camera_frames = 0
    last_previews = None
    active_plan = np.empty((0, 12), dtype=np.float32)
    plan_cursor = 0
    last_command = None
    started_at = None

    try:
        caps = open_cameras()
        cv2.namedWindow("PI0.5 async receding horizon - q/Esc to stop", cv2.WINDOW_NORMAL)
        for arm in arms:
            arm.bus.connect()
        initial_state = read_state(arms)

        # Prime one plan before torque is enabled. Camera access remains in this thread.
        observation, last_previews, camera_error = capture_observation(
            caps, initial_state, args.camera_retries
        )
        if observation is None:
            raise RuntimeError(f"Initial observation failed: {camera_error}")
        worker.submit(InferenceRequest(0, 0, time.monotonic(), observation))
        plans_submitted = 1
        initial_result = worker.get_result(timeout=30.0)
        # Discard a cold-start result while torque is still off, then observe
        # again. Never execute actions based on the stale warmup image.
        if time.monotonic() - initial_result.captured_at >= 50 / args.model_hz:
            print("Cold-start plan expired; refreshing observation after warmup", flush=True)
            observation, last_previews, camera_error = capture_observation(
                caps, read_state(arms), args.camera_retries
            )
            if observation is None:
                raise RuntimeError(f"Post-warmup observation failed: {camera_error}")
            worker.submit(InferenceRequest(1, 0, time.monotonic(), observation))
            plans_submitted += 1
            initial_result = worker.get_result(timeout=30.0)
        active_plan, offset, clamped_count = validate_and_align_chunk(
            initial_result, time.monotonic(), args.model_hz, low, high
        )
        if args.interpolate_midpoints:
            active_plan = insert_midpoints(active_plan)
        if len(active_plan) == 0:
            raise RuntimeError("Initial inference returned no current actions")
        # There is no previous model trajectory on startup. Treat the measured
        # pose as a stationary old trajectory and ease into the aligned plan so
        # action[offset] is never applied as an abrupt first command.
        active_plan = startup_blend(initial_state, active_plan, args.blend_steps)
        startup_first_jump = float(np.abs(active_plan[0] - initial_state).max())
        max_jump = float(np.abs(np.diff(np.vstack([initial_state, active_plan]), axis=0)).max())
        if max_jump > args.max_jump:
            raise RuntimeError(
                f"Initial plan jump {max_jump:.3f} exceeds {args.max_jump:.3f} degrees"
            )
        plans_applied = 1
        records.append(
            {
                "event": "initial_plan_applied",
                "offset": offset,
                "blend_steps": min(args.blend_steps, len(active_plan)),
                "startup_first_jump": startup_first_jump,
                "max_jump": max_jump,
                "clamped_values": clamped_count,
            }
        )
        last_command = initial_state.copy()
        write_target(arms, initial_state)
        for arm in arms:
            enable_torque_verified(arm)
        started_at = time.monotonic()
        print(
            f"Async control started: initial_offset={offset} "
            f"startup_first_jump={startup_first_jump:.3f} "
            f"initial_clamped={clamped_count}",
            flush=True,
        )

        tick = 0
        last_request_tick = 0
        next_deadline = started_at
        while not stop_event.is_set():
            now = time.monotonic()
            if args.duration > 0 and now - started_at >= args.duration:
                stop_reason = "duration_complete"
                break

            # Consume at most the newest completed result; the worker itself is serial.
            newest_result = None
            while True:
                try:
                    newest_result = worker.get_result_nowait()
                except queue.Empty:
                    break
            if newest_result is not None:
                if newest_result.error is not None:
                    raise RuntimeError(
                        f"Inference request {newest_result.request_id} failed: "
                        f"{newest_result.error}"
                    )
                prospective_offset = latency_action_offset(
                    newest_result.captured_at, now, args.model_hz
                )
                if prospective_offset >= EXPECTED_CHUNK_SHAPE[0]:
                    records.append(
                        {
                            "event": "plan_expired",
                            "request_id": newest_result.request_id,
                            "tick": tick,
                            "offset": prospective_offset,
                        }
                    )
                    print(
                        f"WARNING: dropping expired plan {newest_result.request_id} "
                        f"at offset {prospective_offset}",
                        flush=True,
                    )
                else:
                    aligned, offset, clamped_count = validate_and_align_chunk(
                        newest_result, now, args.model_hz, low, high
                    )
                    if args.interpolate_midpoints:
                        aligned = insert_midpoints(aligned)
                    internal_jump = float(np.abs(np.diff(aligned, axis=0)).max())
                    if internal_jump > args.max_jump:
                        raise RuntimeError(
                            f"New plan internal jump {internal_jump:.3f} exceeds "
                            f"{args.max_jump:.3f} degrees"
                        )
                    old_remaining = active_plan[plan_cursor:]
                    candidate = cosine_blend(old_remaining, aligned, args.blend_steps)
                    candidate_jump = float(
                        np.abs(np.diff(np.vstack([last_command, candidate]), axis=0)).max()
                    )
                    if candidate_jump > args.max_jump:
                        raise RuntimeError(
                            f"Blended plan jump {candidate_jump:.3f} exceeds "
                            f"{args.max_jump:.3f} degrees"
                        )
                    active_plan = candidate
                    plan_cursor = 0
                    plans_applied += 1
                    records.append(
                        {
                            "event": "plan_applied",
                            "request_id": newest_result.request_id,
                            "tick": tick,
                            "latency_s": newest_result.inference_latency_s,
                            "offset": offset,
                            "blend_steps": min(
                                args.blend_steps, len(old_remaining), len(aligned)
                            ),
                            "max_jump": candidate_jump,
                            "clamped_values": clamped_count,
                        }
                    )

            current = read_state(arms)
            tracking_errors = np.abs(last_command - current)
            tracking_error = float(tracking_errors.max())
            if tracking_error > args.max_tracking_error:
                worst_index = int(tracking_errors.argmax())
                records.append(
                    {
                        "event": "tracking_error_stop",
                        "tick": tick,
                        "worst_joint": ACTION_NAMES[worst_index],
                        "worst_error": tracking_error,
                        "per_joint_error": dict(
                            zip(ACTION_NAMES, map(float, tracking_errors), strict=True)
                        ),
                        "last_command": dict(
                            zip(ACTION_NAMES, map(float, last_command), strict=True)
                        ),
                        "measured_state": dict(
                            zip(ACTION_NAMES, map(float, current), strict=True)
                        ),
                    }
                )
                stop_reason = f"tracking_error_{tracking_error:.3f}"
                break
            holding_for_plan = plan_cursor >= len(active_plan)
            if holding_for_plan and plans_submitted <= plans_applied:
                stop_reason = (
                    f"max_plans_{args.max_plans}"
                    if plans_submitted >= args.max_plans
                    else "active_plan_exhausted_without_pending_inference"
                )
                break

            # In execute-N-then-observe mode the aligned action chunk can end
            # while the next inference request is still running. Hold the last
            # safe command until that pending result arrives instead of stopping
            # or advancing beyond the available trajectory.
            model_target = last_command if holding_for_plan else active_plan[plan_cursor]
            if not np.isfinite(model_target).all():
                raise RuntimeError("Non-finite target reached control thread")
            raw_command_jump = float(np.abs(model_target - last_command).max())
            requested_delta = args.max_step_ratio * (model_target - last_command)
            if args.max_joint_step > 0.0 or args.max_gripper_step > 0.0:
                active_limits = np.where(step_limits > 0.0, step_limits, np.inf)
                requested_delta = np.clip(requested_delta, -active_limits, active_limits)
            target = last_command + requested_delta
            command_jump = float(np.abs(target - last_command).max())
            if command_jump > args.max_jump:
                raise RuntimeError(
                    f"Per-tick command jump {command_jump:.3f} exceeds "
                    f"{args.max_jump:.3f} degrees"
                )
            write_target(arms, target)
            last_command = target.copy()
            if not holding_for_plan:
                plan_cursor += 1

            if tick % args.temperature_check_steps == 0:
                temperatures = [
                    arm.bus.sync_read("Present_Temperature", num_retry=2) for arm in arms
                ]
                max_temperature = max(v for side in temperatures for v in side.values())
                if max_temperature >= args.temperature_limit:
                    stop_reason = f"temperature_{max_temperature}"
                    break
            else:
                max_temperature = None

            # Only this main/control thread reads VideoCapture objects.
            if (
                plans_submitted < args.max_plans
                and tick - last_request_tick >= args.replan_steps
            ):
                # Refresh proprioception immediately before the camera set so the
                # submitted multimodal observation is internally time-consistent.
                observation_state = read_state(arms)
                observation, previews, camera_error = capture_observation(
                    caps, observation_state, args.camera_retries
                )
                if observation is not None:
                    last_previews = previews
                    worker.submit(
                        InferenceRequest(plans_submitted, tick, time.monotonic(), observation)
                    )
                    plans_submitted += 1
                    last_request_tick = tick
                else:
                    dropped_camera_frames += 1
                    print(f"WARNING: {camera_error}; keeping current plan", flush=True)

            if last_previews is not None and show_preview(
                last_previews, plans_applied, args.max_plans
            ):
                stop_reason = "operator_preview_stop"
                break

            records.append(
                {
                    "event": "control_tick",
                    "tick": tick,
                    "plan_cursor": plan_cursor,
                    "holding_for_plan": holding_for_plan,
                    "tracking_error": tracking_error,
                    "raw_command_jump": raw_command_jump,
                    "command_jump": command_jump,
                    "max_temperature_c": max_temperature,
                }
            )
            tick += 1
            if plans_submitted >= args.max_plans and plans_applied >= args.max_plans:
                # Execute the last accepted plan to its end, then stop cleanly.
                if plan_cursor >= len(active_plan):
                    stop_reason = f"max_plans_{args.max_plans}"
                    break
            next_deadline += 1.0 / args.control_hz
            delay = next_deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                # Do not burst commands to catch up after camera/serial latency.
                next_deadline = time.monotonic()

        if stop_reason == "unknown":
            stop_reason = "signal"
    except Exception as exc:
        stop_reason = f"exception_{type(exc).__name__}: {exc}"
        raise
    finally:
        stop_event.set()
        worker.close()
        for arm in arms:
            if arm.bus.is_connected:
                try:
                    arm.bus.sync_write("Torque_Enable", {motor: 0 for motor in arm.bus.motors})
                    arm.bus.sync_write("Lock", {motor: 0 for motor in arm.bus.motors})
                    state = arm.bus.sync_read("Torque_Enable", num_retry=10)
                    if any(value != 0 for value in state.values()):
                        print(f"WARNING: in-session torque disable verification failed: {state}")
                except Exception as exc:
                    print(f"WARNING: explicit torque disable failed: {exc}", flush=True)
                    try:
                        arm.bus.disconnect(disable_torque=True)
                    except Exception as fallback_exc:
                        print(f"WARNING: fallback torque disable failed: {fallback_exc}", flush=True)
                finally:
                    if arm.bus.is_connected:
                        arm.bus.disconnect(disable_torque=False)
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()
        torque_verified_off = verify_torque_off(calibration_dir)
        summary = {
            "stop_reason": stop_reason,
            "duration_s": None if started_at is None else time.monotonic() - started_at,
            "plans_submitted": plans_submitted,
            "plans_applied": plans_applied,
            "control_ticks": sum(r["event"] == "control_tick" for r in records),
            "dropped_camera_observations": dropped_camera_frames,
            "torque_verified_off_12_of_12": torque_verified_off,
            "checkpoint": str(args.checkpoint.resolve()),
            "parameters": vars(args) | {"checkpoint": str(args.checkpoint), "output": str(args.output)},
        }
        (args.output / "events.json").write_text(json.dumps(records, indent=2) + "\n")
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"Stopped: {stop_reason}; post-shutdown torque_all_zero={torque_verified_off}",
            flush=True,
        )


if __name__ == "__main__":
    main()
