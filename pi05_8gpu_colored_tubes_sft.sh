#!/usr/bin/env bash
set -euo pipefail

# Full-parameter SFT of the unmodified LeRobot PI05Policy on the 53-episode
# colored-test-tube dataset. This job is intentionally separate from the older
# 99-episode bimanual training run and from all RECAP experiments.
LEROBOT_ROOT=/opt/data/src/lerobot-pi05
DATASET_ROOT=/opt/data/private/so101_colored_tubes_language_varied_20261109
PERSISTENT_ROOT=/opt/data/private/so101_pi05_fyp_backup_20261104
PERSISTENT_MODEL_ROOT="$PERSISTENT_ROOT/models/pi05_base"
MODEL_CACHE_ROOT=/opt/data/pi05-runtime-model
MODEL_ROOT="$MODEL_CACHE_ROOT/pi05_base"
OUTPUT_ROOT=${OUTPUT_ROOT:-/opt/data/private/so101_pi05_training_outputs/pi05_colored_tubes_full_sft_20261109}

RUNTIME_CACHE=/opt/data/pi05-runtime-cache
export HF_HOME="$RUNTIME_CACHE/huggingface"
export HF_DATASETS_CACHE="$RUNTIME_CACHE/hf-datasets"
export TMPDIR="$RUNTIME_CACHE/tmp"
export HF_HUB_OFFLINE=1

mkdir -p "$HF_HOME/hub" "$HF_DATASETS_CACHE" "$TMPDIR"
if [ ! -d "$HF_HOME/hub/models--google--paligemma-3b-pt-224" ]; then
  cp -a "$PERSISTENT_ROOT/hf-cache/hub/models--google--paligemma-3b-pt-224" "$HF_HOME/hub/"
fi

# Stage the immutable base checkpoint on node-local storage once. The persistent
# copy remains authoritative and is never modified.
mkdir -p "$MODEL_CACHE_ROOT"
if [ ! -f "$MODEL_ROOT/model.safetensors" ]; then
  model_stage=$(mktemp -d "$MODEL_CACHE_ROOT/.pi05_base.XXXXXX")
  cp -a "$PERSISTENT_MODEL_ROOT/." "$model_stage/"
  mv "$model_stage" "$MODEL_ROOT"
fi

gpu_count=$(nvidia-smi -L | wc -l)
if [ "$gpu_count" -ne 8 ]; then
  echo "Refusing to start: expected 8 GPUs, found $gpu_count." >&2
  exit 2
fi

if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
  echo "Refusing to start: colored-tubes dataset is missing at $DATASET_ROOT." >&2
  exit 3
fi

if [ ! -d "$HF_HOME/hub/models--google--paligemma-3b-pt-224" ]; then
  echo "Refusing to start: PaliGemma tokenizer cache is missing." >&2
  exit 4
fi

if [ -e "$OUTPUT_ROOT" ] && [ -n "$(find "$OUTPUT_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_ROOT" >&2
  exit 5
fi

cd "$LEROBOT_ROOT"

exec .venv/bin/torchrun --standalone --nproc-per-node=8 .venv/bin/lerobot-train \
  --dataset.repo_id=local/so101_colored_tubes_language_varied \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=pyav \
  --dataset.eval_split=0.0 \
  --policy.type=pi05 \
  --policy.pretrained_path="$MODEL_ROOT" \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true \
  --rename_map='{"observation.images.scene":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}' \
  --batch_size=1 \
  --steps=30000 \
  --num_workers=4 \
  --optimizer.lr=2.5e-5 \
  --parallelism.dp_shard=8 \
  --accelerator.mixed_precision=bf16 \
  --accelerator.fsdp.wrap_modules='["JointDecoderLayerPair","SiglipEncoderLayer"]' \
  --accelerator.fsdp.reshard_after_forward=true \
  --checkpoint_format=safetensors_dcp \
  --save_freq=10000 \
  --eval_steps=0 \
  --log_freq=50 \
  --output_dir="$OUTPUT_ROOT" \
  --job_name=pi05_colored_tubes_full_sft_20261109 \
  --wandb.enable=false
