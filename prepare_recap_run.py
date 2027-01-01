#!/usr/bin/env python3
"""Read-only dataset audit and fail-closed RECAP run manifest preparation."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def prepare(
    dataset: Path,
    output: Path,
    outcomes: Path | None,
    seed: int = 20261112,
    all_success=False,
    validation_episodes: list[int] | None = None,
):
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    info_bytes = (dataset / "meta/info.json").read_bytes()
    info = json.loads(info_bytes)
    rows = []
    for path in sorted((dataset / "meta/episodes").rglob("*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    rows.sort(key=lambda r: int(r["episode_index"]))
    ids = [int(r["episode_index"]) for r in rows]
    if ids != list(range(info["total_episodes"])):
        raise ValueError("Episode metadata is incomplete or duplicated.")
    lengths = {int(r["episode_index"]): int(r["length"]) for r in rows}
    if sum(lengths.values()) != info["total_frames"]:
        raise ValueError("Episode lengths do not match total_frames.")
    labels_path = dataset / "color_order_training_labels.json"
    labels_bytes = labels_path.read_bytes()
    labels = {int(r["episode_index"]): r for r in json.loads(labels_bytes)["episodes"]}
    if sorted(labels) != ids:
        raise ValueError("Color labels do not cover all episodes.")
    # Keep each instruction represented in train; validation can share its instruction.
    counts = Counter(labels[i]["instruction"] for i in ids)
    if validation_episodes is None:
        shuffled = ids.copy()
        random.Random(seed).shuffle(shuffled)
        validation = []
        for i in shuffled:
            task = labels[i]["instruction"]
            if counts[task] > 1 and len(validation) < max(1, round(len(ids) * 0.1)):
                validation.append(i)
                counts[task] -= 1
    else:
        validation = sorted(int(i) for i in validation_episodes)
        if len(validation) != len(set(validation)) or not set(validation).issubset(ids):
            raise ValueError("Explicit validation episode indices are duplicated or invalid.")
        train_counts = Counter(labels[i]["instruction"] for i in ids if i not in set(validation))
        missing_tasks = sorted({labels[i]["instruction"] for i in validation if train_counts[labels[i]["instruction"]] == 0})
        if missing_tasks:
            raise ValueError(f"Validation contains tasks absent from training: {missing_tasks}")
    if not validation:
        raise ValueError("Cannot construct a held-out split retaining training task coverage.")
    training = sorted(set(ids) - set(validation))
    # Compute exact vector statistics using training frames only, including quantiles.
    arrays = {"action": [], "observation.state": []}
    actual_lengths = Counter()
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", *arrays])
        episodes = np.asarray(table["episode_index"])
        actual_lengths.update(int(x) for x in episodes)
        mask = np.isin(episodes, training)
        for key in arrays:
            arrays[key].append(np.asarray(table[key].to_pylist(), dtype=np.float64)[mask])
    if dict(actual_lengths) != lengths:
        raise ValueError("Actual frame counts differ from episode metadata.")
    stats = {}
    for key, chunks in arrays.items():
        values = np.concatenate(chunks)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {key}")
        stats[key] = {
            "min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
            "count": [len(values)],
        }
        for q in [1, 10, 50, 90, 99]:
            stats[key][f"q{q:02d}"] = np.percentile(values, q, axis=0).tolist()
    from lerobot.datasets.compute_stats import aggregate_stats

    episode_stats = []
    for row in rows:
        if int(row["episode_index"]) not in training:
            continue
        entry = {}
        for key, value in row.items():
            if key.startswith("stats/"):
                # Newly added boolean features may have null per-episode stats
                # in legacy/source episodes (for example, expert episodes
                # extended with an all-false DAgger intervention field).
                # Ignore those entries; other episodes provide the aggregate.
                if value is None:
                    continue
                feature, statistic = key[len("stats/"):].rsplit("/", 1)
                stat_array = np.asarray(value)
                if stat_array.ndim == 0:
                    stat_array = np.atleast_1d(stat_array)
                entry.setdefault(feature, {})[statistic] = stat_array
        episode_stats.append(entry)
    aggregated = aggregate_stats(episode_stats)
    all_stats = {key: {k: v.tolist() for k, v in value.items()} for key, value in aggregated.items()}
    all_stats.update(stats)
    if all_success and outcomes is not None:
        raise ValueError("Choose either explicit outcomes or user-confirmed all_success.")
    supplied = ({str(i): {"outcome": "success"} for i in ids} if all_success else
                ({} if outcomes is None else json.loads(outcomes.read_text())["episodes"]))
    annotations = []
    for i in ids:
        annotation = supplied.get(str(i), {})
        outcome = annotation.get("outcome", "unknown")
        if outcome not in {"success", "failure", "unknown"}:
            raise ValueError(f"Invalid outcome for episode {i}: {outcome}")
        annotations.append({
            "episode_index": i, "length": lengths[i], "outcome": outcome,
            "split": "train" if i in training else "validation",
            "task": labels[i]["instruction"], "intervention_ranges": [],
        })
    missing = [r["episode_index"] for r in annotations if r["outcome"] == "unknown"]
    horizon = max(lengths[i] for i in training)
    oversized = [i for i in validation if lengths[i] > horizon]
    manifest = {
        "schema_version": 1, "stage": "offline_recap_on_pi05",
        "status": "blocked_missing_outcomes" if missing else "data_ready",
        "dataset_root": str(dataset.resolve()), "total_frames": info["total_frames"],
        "dataset_info_sha256": hashlib.sha256(info_bytes).hexdigest(),
        "color_labels_sha256": hashlib.sha256(labels_bytes).hexdigest(),
        "outcomes_source": ("User explicitly confirmed all 60 episodes successful on 2026-11-12"
                            if all_success else (None if outcomes is None else str(outcomes.resolve()))),
        "train_episodes": training, "validation_episodes": sorted(validation), "seed": seed,
        "missing_outcomes": missing, "episodes": annotations,
        "algorithm": {
            "value_bins": 201, "critic_objective": "monte_carlo_cross_entropy",
            "discount": 1.0, "lookahead_steps": 50, "fps": info["fps"],
            "positive_fraction": 0.3, "positive_fraction_reason": "offline demonstration stage, Appendix F",
            "advantage_dropout": 0.3, "max_episode_steps": horizon,
            "failure_penalty": horizon, "return_scale": 2 * horizon - 1,
        },
        "warnings": [
            "Outcome labels must be verified independently of color order.",
            "Single instruction permutations can be scarce; split is not an OOD-order benchmark.",
            "Vector stats are exact train-only; image stats aggregate only training episode metadata.",
            "Do not launch actor until critic validation and advantage sidecar checks pass.",
        ],
        "validation_exceeds_training_horizon": oversized,
        "actor_initialization": "lerobot/pi05_base",
    }
    output.mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "train_vector_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (output / "train_stats.json").write_text(json.dumps(all_stats, indent=2) + "\n")
    (output / "outcomes_template.json").write_text(json.dumps({
        "episodes": {str(i): {"outcome": "unknown"} for i in ids}
    }, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--all-success", action="store_true", help="Only with explicit human confirmation.")
    args = parser.parse_args()
    manifest = prepare(args.dataset, args.output, args.outcomes, all_success=args.all_success)
    print(json.dumps({k: manifest[k] for k in ["status", "total_frames", "train_episodes", "validation_episodes", "missing_outcomes"]}, indent=2))
