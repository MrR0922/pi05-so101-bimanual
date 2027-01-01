#!/usr/bin/env python3
"""Build a fresh combined expert+DAgger dataset and RECAP manifest.

The source datasets are read-only. Output paths must not already exist.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, merge_datasets, modify_features
from prepare_recap_run import prepare


def read_outcomes(path: Path) -> dict[int, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {int(row["episode_index"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate episode outcome in {path}")
    return result


def read_labels(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["episodes"]
    rows.sort(key=lambda row: int(row["episode_index"]))
    if [int(row["episode_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError(f"Color labels are incomplete or non-contiguous in {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--dagger", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--expert-all-success-confirmed",
        action="store_true",
        help="Use only after the operator explicitly confirmed every expert episode succeeded.",
    )
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    combined_root = run_root / "dataset"
    expert_intervention_root = run_root / "expert_with_intervention"
    preflight_root = run_root / "preflight"
    for path in (combined_root, expert_intervention_root, preflight_root):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    expert = LeRobotDataset("local/expert", root=args.expert, video_backend="pyav")
    dagger = LeRobotDataset("local/dagger", root=args.dagger, video_backend="pyav")
    if expert.meta.fps != dagger.meta.fps or expert.meta.robot_type != dagger.meta.robot_type:
        raise ValueError("Expert and DAgger datasets must have matching FPS and robot type.")
    expert_labels = read_labels(args.expert / "color_order_training_labels.json")
    dagger_labels = read_labels(args.dagger / "color_order_training_labels.json")
    expert_outcomes_path = args.expert / "meta/recap_episode_outcomes.jsonl"
    if expert_outcomes_path.exists():
        expert_outcomes = read_outcomes(expert_outcomes_path)
    elif args.expert_all_success_confirmed:
        expert_outcomes = {
            i: {
                "episode_index": i,
                "success": True,
                "terminated": True,
                "truncated": False,
                "reason": "user_confirmed_all_expert_episodes_successful",
                "frames": int(expert.meta.episodes[i]["length"]),
                "intervention_frames": 0,
            }
            for i in range(expert.meta.total_episodes)
        }
    else:
        raise FileNotFoundError(
            f"Missing explicit expert outcomes: {expert_outcomes_path}. "
            "Pass --expert-all-success-confirmed only if the user confirmed every expert episode."
        )
    dagger_outcomes = read_outcomes(args.dagger / "meta/recap_episode_outcomes.jsonl")
    if len(expert_labels) != expert.meta.total_episodes or len(dagger_labels) != dagger.meta.total_episodes:
        raise ValueError("Label counts do not match dataset episode counts.")
    if set(expert_outcomes) != set(range(expert.meta.total_episodes)):
        raise ValueError("Expert outcome sidecar does not cover every episode.")
    if set(dagger_outcomes) != set(range(dagger.meta.total_episodes)):
        raise ValueError("DAgger outcome sidecar does not cover every episode.")

    # The expert set predates the DAgger `intervention` feature. Add an explicit
    # all-false feature so LeRobot can merge both datasets without losing DAgger flags.
    intervention_info = dagger.meta.features.get("intervention")
    if not intervention_info or intervention_info.get("dtype") != "bool":
        raise ValueError("Expected a boolean DAgger intervention feature.")
    expert_with_intervention = modify_features(
        expert,
        add_features={
            "intervention": (
                np.zeros((len(expert), *intervention_info["shape"]), dtype=np.bool_),
                intervention_info,
            )
        },
        output_dir=expert_intervention_root,
        repo_id="local/expert_with_intervention",
    )

    merged = merge_datasets(
        [expert_with_intervention, dagger],
        output_repo_id="local/so101_recap_expert_plus_dagger",
        output_dir=combined_root,
        concatenate_videos=False,
        concatenate_data=False,
    )
    expert_count = expert.meta.total_episodes
    expected_episodes = expert_count + dagger.meta.total_episodes
    if merged.meta.total_episodes != expected_episodes:
        raise ValueError(f"Merged episode count {merged.meta.total_episodes} != {expected_episodes}")
    intervention_counts = np.zeros(expected_episodes, dtype=np.int64)
    for parquet_path in sorted((combined_root / "data").rglob("*.parquet")):
        table = pq.read_table(parquet_path, columns=["episode_index", "intervention"])
        episode_indices = np.asarray(table["episode_index"])
        values = np.asarray(table["intervention"].to_pylist(), dtype=np.bool_)
        if values.ndim > 1:
            values = values.reshape(len(values), -1).any(axis=1)
        intervention_counts += np.bincount(
            episode_indices[values], minlength=expected_episodes
        )

    combined_labels = []
    outcome_rows = []
    outcome_manifest = {"episodes": {}}
    for offset, rows, outcomes, source_name, source_root in (
        (0, expert_labels, expert_outcomes, "expert", args.expert),
        (expert_count, dagger_labels, dagger_outcomes, "dagger", args.dagger),
    ):
        for source_index, source_label in enumerate(rows):
            output_index = offset + source_index
            label = dict(source_label)
            label["episode_index"] = output_index
            label["source_dataset"] = source_name
            label["source_episode_index"] = source_index
            combined_labels.append(label)

            outcome = outcomes[source_index]
            success = outcome.get("success")
            if type(success) is not bool:
                raise ValueError(f"Episode {source_name}:{source_index} has unknown outcome.")
            if int(outcome.get("frames", -1)) != int(merged.meta.episodes[output_index]["length"]):
                raise ValueError(f"Frame count mismatch for {source_name}:{source_index} after merge.")
            expected_interventions = 0 if source_name == "expert" else int(outcome["intervention_frames"])
            if expected_interventions != int(intervention_counts[output_index]):
                raise ValueError(
                    f"Intervention count mismatch for {source_name}:{source_index}: "
                    f"sidecar={expected_interventions}, data={int(intervention_counts[output_index])}"
                )
            row = {
                "episode_index": output_index,
                "success": success,
                "terminated": True,
                "truncated": False,
                "reason": "user_confirmed_success" if source_name == "expert" else outcome.get("reason", "operator_label"),
                "frames": int(outcome["frames"]),
                "intervention_frames": expected_interventions,
                "source_dataset": source_name,
                "source_episode_index": source_index,
            }
            outcome_rows.append(row)
            outcome_manifest["episodes"][str(output_index)] = {
                "outcome": "success" if success else "failure",
                "source_dataset": source_name,
                "source_episode_index": source_index,
            }

    for output_index, label in enumerate(combined_labels):
        expected_task = label["instruction"]
        actual_tasks = merged.meta.episodes[output_index]["tasks"]
        if expected_task not in actual_tasks:
            raise ValueError(
                f"Task mismatch at merged episode {output_index}: "
                f"expected={expected_task!r}, actual={actual_tasks!r}"
            )

    (combined_root / "color_order_training_labels.json").write_text(
        json.dumps(
            {
                "source_datasets": [str(args.expert.resolve()), str(args.dagger.resolve())],
                "episodes": combined_labels,
                "status": "combined_expert_plus_full_dagger",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (combined_root / "meta/recap_episode_outcomes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outcome_rows),
        encoding="utf-8",
    )
    outcomes_path = run_root / "outcomes.json"
    outcomes_path.write_text(json.dumps(outcome_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_task_counts = Counter(label["instruction"] for label in combined_labels)
    candidate_validation = list(range(expert_count))
    random.Random(20261118).shuffle(candidate_validation)
    target_validation_count = max(1, round(len(combined_labels) * 0.1))
    validation_episodes = []
    remaining_task_counts = all_task_counts.copy()
    for episode_index in candidate_validation:
        task = combined_labels[episode_index]["instruction"]
        if remaining_task_counts[task] > 1 and len(validation_episodes) < target_validation_count:
            validation_episodes.append(episode_index)
            remaining_task_counts[task] -= 1
    if not validation_episodes:
        raise ValueError("Could not construct a held-out expert-only validation set.")

    manifest = prepare(
        combined_root,
        preflight_root,
        outcomes_path,
        seed=20261118,
        validation_episodes=validation_episodes,
    )
    manifest["algorithm"]["positive_fraction"] = 0.4
    manifest["algorithm"]["positive_fraction_reason"] = "DAgger post-training round; RECAP appendix F default"
    manifest["stage"] = "offline_recap_on_pi05_expert_plus_dagger_round1"
    manifest["actor_initialization"] = "/opt/data/models/pi05_base"
    manifest["critic_initialization"] = "/opt/data/private/so101_recap_20261112/critic/critic_best.pt"
    manifest["dagger_episode_indices"] = list(range(expert_count, expected_episodes))
    manifest["validation_policy"] = "held out expert episodes only; all 60 DAgger episodes remain in training"
    (preflight_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    intervention_frames = sum(row["intervention_frames"] for row in outcome_rows)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "episodes": merged.meta.total_episodes,
                "frames": merged.meta.total_frames,
                "expert_episodes": expert_count,
                "dagger_episodes": dagger.meta.total_episodes,
                "dagger_successes": sum(row["success"] for row in outcome_rows[expert_count:]),
                "dagger_failures": sum(not row["success"] for row in outcome_rows[expert_count:]),
                "intervention_frames": intervention_frames,
                "train_episodes": len(manifest["train_episodes"]),
                "validation_episodes": len(manifest["validation_episodes"]),
                "all_dagger_in_training": all(
                    i in manifest["train_episodes"]
                    for i in range(expert_count, expected_episodes)
                ),
                "validation_source": "expert-only",
                "positive_fraction": manifest["algorithm"]["positive_fraction"],
                "dataset": str(combined_root),
                "manifest": str(preflight_root / "manifest.json"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
