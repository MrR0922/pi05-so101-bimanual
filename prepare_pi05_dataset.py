#!/usr/bin/env python3
"""Prepare leakage-free LeRobot train/validation datasets for PI0.5.

The source dataset is never modified. A labeled working copy is created first,
then LeRobot's split_dataset rewrites metadata and recomputes per-split stats.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lerobot.datasets import LeRobotDataset, modify_tasks, split_dataset


DEFAULT_TASK = (
    "Use the left gripper to move the blue test tube rack to the right, "
    "and use the right gripper to place the white test tube into the rack."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default=DEFAULT_TASK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    labeled = output / "labeled_full"
    splits_root = output / "splits"

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source}")

    output.mkdir(parents=True)
    shutil.copytree(source, labeled)

    dataset = LeRobotDataset("local/so101_bimanual_pi05_labeled", root=labeled)
    if dataset.meta.total_episodes != 99:
        raise ValueError(f"Expected 99 episodes, found {dataset.meta.total_episodes}")

    modify_tasks(dataset, new_task=args.task)

    # Episodes 97 and 98 are two segments from the same original demonstration;
    # keeping the final ten episodes together prevents source leakage.
    train_episodes = list(range(89))
    val_episodes = list(range(89, 99))
    result = split_dataset(
        dataset,
        {"train": train_episodes, "val": val_episodes},
        output_dir=splits_root,
    )

    manifest = {
        "source": str(source),
        "task": args.task,
        "split_policy": "episodes 0..88 train; episodes 89..98 validation",
        "train_source_episodes": train_episodes,
        "val_source_episodes": val_episodes,
        "related_source_episodes_kept_together": [97, 98],
        "train_episodes": result["train"].meta.total_episodes,
        "train_frames": result["train"].meta.total_frames,
        "val_episodes": result["val"].meta.total_episodes,
        "val_frames": result["val"].meta.total_frames,
        "normalization": "Each split has independently recomputed metadata stats; use only train/meta/stats.json for training.",
    }
    (output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
