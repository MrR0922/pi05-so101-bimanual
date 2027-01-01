#!/usr/bin/env bash
set -euo pipefail

# Independent source snapshot; never edits the currently running SFT checkout.
RUN_ROOT=${RECAP_RUN_ROOT:-/opt/data/private/so101_recap_20261112}
PYTHON_ROOT=/opt/data/src/lerobot-pi05/.venv/bin
export PYTHONPATH="$RUN_ROOT/source/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/opt/data/pi05-runtime-cache/huggingface
export HF_DATASETS_CACHE=/opt/data/pi05-runtime-cache/hf-datasets
export TMPDIR=/opt/data/pi05-runtime-cache/tmp
export HF_HUB_OFFLINE=1
SIDECAR=${RECAP_LABELS_PATH:-"$RUN_ROOT/critic/advantage_labels.json"}
DATASET=${RECAP_DATASET_ROOT:-/opt/data/private/so101_four_tubes_into_rack_20261110_231037_order_labeled}
MODEL=${RECAP_ACTOR_INIT:-/opt/data/models/pi05_base}
# The prepared run manifest is authoritative, including for an already-running
# parent shell whose exported initialization predates a configuration update.
if [ -s "$RUN_ROOT/preflight/manifest.json" ]; then
  MODEL=$("$PYTHON_ROOT/python" - "$RUN_ROOT/preflight/manifest.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    print(json.load(stream)["actor_initialization"])
PY
)
fi
echo "RECAP_ACTOR_INITIALIZATION=$MODEL"
OUTPUT=${RECAP_ACTOR_OUTPUT:-$RUN_ROOT/actor}
STEPS=${RECAP_ACTOR_STEPS:-30000}
SAVE_FREQ=${RECAP_ACTOR_SAVE_FREQ:-5000}

if [ -e "$OUTPUT" ]; then
  echo "Refusing to overwrite actor output: $OUTPUT" >&2
  exit 2
fi
TRAIN_EPISODES=$("$PYTHON_ROOT/python" - "$SIDECAR" <<'PY'
import json, sys
from pathlib import Path
from lerobot.rl.recap.labels import RecapLabelLookup
lookup = RecapLabelLookup(Path(sys.argv[1]))
print(json.dumps(lookup.document['train_episodes']))
PY
)
cd "$RUN_ROOT/source"
exec "$PYTHON_ROOT/torchrun" --standalone --nproc-per-node=8 -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/so101_four_tubes_order_labeled \
  --dataset.root="$DATASET" --dataset.episodes="$TRAIN_EPISODES" \
  --dataset.video_backend=pyav --dataset.eval_split=0.0 \
  --recap_labels_path="$SIDECAR" \
  --policy.type=pi05 --policy.pretrained_path="$MODEL" \
  --policy.push_to_hub=false --policy.device=cuda --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true \
  --rename_map='{"observation.images.scene":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}' \
  --batch_size=1 --steps="$STEPS" --num_workers=4 --optimizer.lr=2.5e-5 \
  --parallelism.dp_shard=8 --accelerator.mixed_precision=bf16 \
  --accelerator.fsdp.wrap_modules='["JointDecoderLayerPair","SiglipEncoderLayer"]' \
  --accelerator.fsdp.reshard_after_forward=true --checkpoint_format=safetensors_dcp \
  --save_freq="$SAVE_FREQ" --eval_steps=0 --log_freq=50 \
  --output_dir="$OUTPUT" --job_name=pi05_recap_offline_20261112 --wandb.enable=false
