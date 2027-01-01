#!/usr/bin/env python3
"""Select one or more source intervals into a new multi-episode LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset


AUTO_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


@dataclass(frozen=True)
class Interval:
    source_episode_index: int
    start_frame: int
    end_frame: int
    output_episode_index: int


def parse_intervals(rows: list[dict], fps: int) -> list[Interval]:
    intervals = []
    for position, row in enumerate(rows):
        source_ep = int(row.get("source_episode_index", 0))
        output_ep = int(row.get("output_episode_index", position))
        has_frames = "start_frame" in row or "end_frame" in row
        has_seconds = "start_s" in row or "end_s" in row
        if has_frames == has_seconds:
            raise ValueError(
                f"Interval {position}: provide exactly one complete frame pair or second pair"
            )
        if has_frames:
            if "start_frame" not in row or "end_frame" not in row:
                raise ValueError(f"Interval {position}: incomplete frame bounds")
            start, end = int(row["start_frame"]), int(row["end_frame"])
        else:
            if "start_s" not in row or "end_s" not in row:
                raise ValueError(f"Interval {position}: incomplete second bounds")
            start = round(float(row["start_s"]) * fps)
            end = round(float(row["end_s"]) * fps)
        if source_ep < 0 or output_ep < 0 or start < 0 or end <= start:
            raise ValueError(f"Interval {position}: invalid bounds or episode index")
        intervals.append(Interval(source_ep, start, end, output_ep))
    output_indices = [item.output_episode_index for item in intervals]
    if sorted(output_indices) != list(range(len(intervals))):
        raise ValueError("output_episode_index values must be unique and contiguous from 0")
    return sorted(intervals, key=lambda item: item.output_episode_index)


def copy_frame(item: dict, source: LeRobotDataset) -> dict:
    frame = {"task": item["task"]}
    for key, value in item.items():
        if key == "task" or key in AUTO_FEATURES:
            continue
        array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        if key in source.meta.camera_keys:
            array = np.clip(array.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        else:
            expected_shape = tuple(source.meta.features[key].get("shape", ()))
            if array.shape == () and expected_shape == (1,):
                array = array.reshape(1)
        frame[key] = array
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source-repo-id", required=True)
    parser.add_argument("--destination-repo-id", required=True)
    parser.add_argument("--intervals-json", type=Path, help="JSON list, or object with an intervals list")
    parser.add_argument("--source-episode-index", type=int, default=0)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int, help="Exclusive end frame")
    args = parser.parse_args()

    if args.destination.exists():
        raise FileExistsError(f"Destination already exists: {args.destination}")
    metadata = LeRobotDataset(args.source_repo_id, root=args.source)
    if args.intervals_json:
        if args.start_frame is not None or args.end_frame is not None:
            raise ValueError("Do not combine --intervals-json with legacy frame bounds")
        payload = json.loads(args.intervals_json.read_text(encoding="utf-8"))
        rows = payload.get("intervals") if isinstance(payload, dict) else payload
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Interval manifest must contain a non-empty list of objects")
    else:
        if args.start_frame is None or args.end_frame is None:
            raise ValueError("Legacy mode requires --start-frame and --end-frame")
        rows = [{
            "source_episode_index": args.source_episode_index,
            "start_frame": args.start_frame,
            "end_frame": args.end_frame,
            "output_episode_index": 0,
        }]
    intervals = parse_intervals(rows, metadata.fps)

    destination = LeRobotDataset.create(
        repo_id=args.destination_repo_id,
        fps=metadata.fps,
        root=args.destination,
        robot_type=metadata.meta.robot_type,
        features=metadata.features,
        use_videos=True,
        streaming_encoding=True,
        encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="fast", crf=30, g=2),
    )

    try:
        provenance_intervals = []
        for interval in intervals:
            source = LeRobotDataset(
                args.source_repo_id, root=args.source, episodes=[interval.source_episode_index]
            )
            if interval.end_frame > len(source):
                raise ValueError(
                    f"Episode {interval.source_episode_index} has {len(source)} frames, "
                    f"requested end_frame={interval.end_frame}"
                )
            for index in range(interval.start_frame, interval.end_frame):
                destination.add_frame(copy_frame(source[index], source))
            destination.save_episode()
            provenance_intervals.append({
                "output_episode_index": interval.output_episode_index,
                "source_episode_index": interval.source_episode_index,
                "start_frame": interval.start_frame,
                "end_frame_exclusive": interval.end_frame,
                "frames": interval.end_frame - interval.start_frame,
                "start_s": interval.start_frame / metadata.fps,
                "end_s_exclusive": interval.end_frame / metadata.fps,
            })
    finally:
        destination.finalize()

    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()),
        "source_repo_id": args.source_repo_id,
        "destination_repo_id": args.destination_repo_id,
        "fps": metadata.fps,
        "interval_semantics": "start inclusive, end exclusive; frames outside intervals omitted",
        "source_unchanged": True,
        "intervals": provenance_intervals,
    }
    (args.destination / "split_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total_frames = sum(item.end_frame - item.start_frame for item in intervals)
    print(f"Saved {len(intervals)} episodes / {total_frames} frames to {args.destination}")


if __name__ == "__main__":
    main()
