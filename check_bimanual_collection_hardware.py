#!/usr/bin/env python3
"""Pre/post-flight checks for manual bimanual SO-101 data collection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

from leader_start_bounds import bounded_start_position


PROJECT = Path(__file__).resolve().parent
CALIBRATION = PROJECT / "runtime_calibration"

ARMS = (
    (
        "left",
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5121181-if00",
        "collection_leader_left",
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00",
        "collection_follower_left",
    ),
    (
        "right",
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120747-if00",
        "collection_leader_right",
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00",
        "collection_follower_right",
    ),
)

CAMERAS = (
    (
        "left_wrist",
        "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0",
    ),
    (
        "scene",
        "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0",
    ),
    (
        "right_wrist",
        "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0",
    ),
)


def check_arms(*, check_leaders: bool) -> None:
    all_disabled = True
    for side, leader_port, leader_id, follower_port, follower_id in ARMS:
        print(f"HARDWARE_CHECK {side}...", flush=True)
        leader = None
        follower = SOFollower(
            SO101FollowerConfig(
                port=follower_port,
                id=follower_id,
                calibration_dir=CALIBRATION / "robots",
            )
        )
        try:
            if check_leaders:
                leader = SOLeader(
                    SO101LeaderConfig(
                        port=leader_port,
                        id=leader_id,
                        calibration_dir=CALIBRATION / "teleoperators",
                    )
                )
                # Do not call leader.connect(): configure() rewrites Operating_Mode
                # even when already in position mode, potentially reinitialising
                # the servo's turn reference before this diagnostic can inspect it.
                leader.bus.connect()
                leader.bus.sync_write('Torque_Enable', {m: 0 for m in leader.bus.motors})
                if not leader.bus.is_calibrated:
                    raise RuntimeError(f'{side} 主臂硬件校准与文件不一致，停止启动')
                for motor in leader.bus.motors:
                    torque = leader.bus.read('Torque_Enable', motor, num_retry=2)
                    status = leader.bus.read('Status', motor, normalize=False, num_retry=2)
                    mode = leader.bus.read('Operating_Mode', motor, normalize=False, num_retry=2)
                    raw = leader.bus.read('Present_Position', motor, normalize=False, num_retry=2)
                    if torque != 0 or status != 0 or mode != 0:
                        raise RuntimeError(f'{side} 主臂 {motor} 状态异常：torque={torque}, status={status}, mode={mode}')
                    bounded_start_position(leader, motor, raw, side)

            follower.bus.connect()
            for motor in follower.bus.motors:
                follower.bus.write("Torque_Enable", motor, 0, num_retry=20)

            torque = follower.bus.sync_read("Torque_Enable", num_retry=20)
            positions = follower.bus.sync_read(
                "Present_Position", normalize=False, num_retry=20
            )
            side_ok = (
                len(torque) == 6
                and len(positions) == 6
                and all(int(value) == 0 for value in torque.values())
            )
            all_disabled &= side_ok
            if not side_ok:
                raise RuntimeError(f"{side} follower safety check failed: {torque}")
            print(f"HARDWARE_OK {side}: leader=6 follower=6 torque_disabled=6/6", flush=True)
        finally:
            if leader is not None:
                try:
                    if leader.bus.is_connected:
                        leader.bus.disconnect(disable_torque=False)
                except Exception as exc:
                    print(side, "leader disconnect warning:", exc, flush=True)
            try:
                if follower.bus.is_connected:
                    follower.bus.disconnect(False)
            except Exception as exc:
                print(side, "follower disconnect warning:", exc, flush=True)

    print("ALL_12_DISABLED", all_disabled, flush=True)
    if not all_disabled:
        raise RuntimeError("Not all follower motors were verified torque-disabled")


def _check_cameras_once(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    captures: list[tuple[str, cv2.VideoCapture]] = []
    counts = {name: 0 for name, _ in CAMERAS}
    last_frames: dict[str, np.ndarray] = {}
    formats: dict[str, str] = {}
    try:
        for name, path in CAMERAS:
            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {name}: {path}")
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            formats[name] = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
            captures.append((name, cap))

        time.sleep(2)
        deadline = time.monotonic() + 15
        while min(counts.values()) < 60 and time.monotonic() < deadline:
            for name, cap in captures:
                ok, frame = cap.read()
                if ok and frame is not None and frame.shape[:2] == (480, 640):
                    if counts[name] < 60:
                        counts[name] += 1
                    last_frames[name] = frame

        print("CAMERA_COUNTS", counts, flush=True)
        print("CAMERA_FORMATS", formats, flush=True)
        if min(counts.values()) < 60:
            raise RuntimeError(f"Camera preflight failed: {counts}")

        panels = []
        for name, _ in CAMERAS:
            frame = cv2.flip(last_frames[name], -1)
            cv2.putText(frame, name, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            panels.append(frame)
        montage_path = output_dir / "montage_180.jpg"
        if not cv2.imwrite(str(montage_path), np.hstack(panels)):
            raise RuntimeError(f"Could not write {montage_path}")
        (output_dir / "result.json").write_text(
            json.dumps(
                {
                    "success": True,
                    "counts": counts,
                    "formats": formats,
                    "montage": str(montage_path),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("CAMERA_MONTAGE", montage_path, flush=True)
    finally:
        for _, cap in captures:
            cap.release()


def check_cameras(output_dir: Path, attempts: int = 3) -> None:
    """Retry the whole concurrent test after a transient UVC re-enumeration."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        missing = [path for _, path in CAMERAS if not Path(path).exists()]
        if missing:
            print(f"CAMERA_WAIT attempt={attempt} missing={missing}", flush=True)
            deadline = time.monotonic() + 10
            while missing and time.monotonic() < deadline:
                time.sleep(0.5)
                missing = [path for _, path in CAMERAS if not Path(path).exists()]
        try:
            print(f"CAMERA_PREFLIGHT_ATTEMPT {attempt}/{attempts}", flush=True)
            _check_cameras_once(output_dir)
            return
        except Exception as exc:
            last_error = exc
            print(f"CAMERA_PREFLIGHT_RETRY {attempt}/{attempts}: {exc}", flush=True)
            if attempt < attempts:
                # A UVC reset changes /dev/videoN while the by-path symlink is recreated.
                # All handles were released by _check_cameras_once; allow udev to settle.
                time.sleep(3)
    raise RuntimeError(f"Camera preflight failed after {attempts} attempts") from last_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--postflight", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    check_arms(check_leaders=not args.postflight)
    if not args.postflight:
        if args.output_dir is None:
            parser.error("--output-dir is required for preflight")
        check_cameras(args.output_dir)
        print("PREFLIGHT_OK", flush=True)
    else:
        print("POSTFLIGHT_OK", flush=True)


if __name__ == "__main__":
    main()
