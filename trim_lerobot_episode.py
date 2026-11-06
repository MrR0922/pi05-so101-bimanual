#!/usr/bin/env python3
"""Copy a frame interval from one single-episode LeRobot dataset to another."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset


AUTO_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source-repo-id", required=True)
    parser.add_argument("--destination-repo-id", required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True, help="Exclusive end frame")
    args = parser.parse_args()

    if args.destination.exists():
        raise FileExistsError(f"Destination already exists: {args.destination}")
    if args.start_frame < 0 or args.end_frame <= args.start_frame:
        raise ValueError("Invalid frame interval")

    source = LeRobotDataset(args.source_repo_id, root=args.source, episodes=[0])
    if args.end_frame > len(source):
        raise ValueError(f"End frame {args.end_frame} exceeds source length {len(source)}")

    destination = LeRobotDataset.create(
        repo_id=args.destination_repo_id,
        fps=source.fps,
        root=args.destination,
        robot_type=source.meta.robot_type,
        features=source.features,
        use_videos=True,
        streaming_encoding=True,
        encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="fast", crf=30, g=2),
    )

    try:
        for index in range(args.start_frame, args.end_frame):
            item = source[index]
            frame = {"task": item["task"]}
            for key, value in item.items():
                if key == "task" or key in AUTO_FEATURES:
                    continue
                array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
                if key in source.meta.camera_keys:
                    array = np.clip(array.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                frame[key] = array
            destination.add_frame(frame)
        destination.save_episode()
    finally:
        destination.finalize()

    print(
        f"Saved {args.end_frame - args.start_frame} frames "
        f"({(args.end_frame - args.start_frame) / source.fps:.2f}s) to {args.destination}"
    )


if __name__ == "__main__":
    main()
