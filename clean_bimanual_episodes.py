#!/usr/bin/env python3
"""Detect and trim stationary prefixes/suffixes from SO-101 episodes."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def motion_interval(
    action: np.ndarray,
    threshold: float,
    window: int,
    min_active: int,
    padding: int,
) -> tuple[int, int]:
    """Return [start, end) around sustained command changes."""
    if len(action) < 2:
        raise ValueError("Episode has fewer than two frames")
    speed = np.max(np.abs(np.diff(action, axis=0)), axis=1)
    moving = speed > threshold
    counts = np.convolve(moving.astype(np.int16), np.ones(window, dtype=np.int16), mode="same")
    sustained = np.flatnonzero(counts >= min_active)
    if not len(sustained):
        raise ValueError("No sustained motion detected")
    # diff index i describes the transition from frame i to i+1.
    start = max(0, int(sustained[0]) - padding)
    end = min(len(action), int(sustained[-1]) + 2 + padding)
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("datasets"))
    parser.add_argument("--destination-root", type=Path, default=Path("datasets_clean"))
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--min-active", type=int, default=3)
    parser.add_argument("--padding", type=int, default=10)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--report-name", default="trim_report.csv")
    args = parser.parse_args()

    args.destination_root.mkdir(parents=True, exist_ok=True)
    report_path = args.destination_root / args.report_name
    rows: list[dict[str, int | float | str]] = []

    for episode in range(args.first, args.last + 1):
        name = f"bimanual_episode_{episode:03d}"
        source = args.source_root / name
        parquet = source / "data/chunk-000/file-000.parquet"
        if not parquet.exists():
            raise FileNotFoundError(parquet)
        data = pd.read_parquet(parquet, columns=["action"])
        action = np.stack(data["action"].to_numpy())
        start, end = motion_interval(
            action, args.threshold, args.window, args.min_active, args.padding
        )
        row = {
            "episode": episode,
            "source_frames": len(action),
            "start_frame": start,
            "end_frame_exclusive": end,
            "clean_frames": end - start,
            "removed_start_frames": start,
            "removed_end_frames": len(action) - end,
            "clean_seconds": round((end - start) / 30.0, 3),
            "status": "analyzed" if args.analyze_only else "pending",
        }
        rows.append(row)

        if not args.analyze_only:
            destination = args.destination_root / name
            if destination.exists():
                row["status"] = "exists"
                print(f"[{episode:03d}] exists, skipping: {destination}", flush=True)
                continue
            command = [
                sys.executable,
                str(Path(__file__).with_name("trim_lerobot_episode.py")),
                "--source", str(source),
                "--destination", str(destination),
                "--source-repo-id", f"local/{name}",
                "--destination-repo-id", f"local/{name}_clean",
                "--start-frame", str(start),
                "--end-frame", str(end),
            ]
            print(
                f"[{episode:03d}] {len(action)} -> {end-start} frames "
                f"(remove {start} start, {len(action)-end} end)",
                flush=True,
            )
            subprocess.run(command, check=True)
            row["status"] = "cleaned"

        with report_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
