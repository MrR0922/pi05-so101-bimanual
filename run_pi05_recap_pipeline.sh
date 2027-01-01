#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=${RECAP_RUN_ROOT:-/opt/data/private/so101_recap_20261112}
BIN=/opt/data/src/lerobot-pi05/.venv/bin
export RECAP_RUN_ROOT="$RUN_ROOT"
export PYTHONPATH="$RUN_ROOT/source/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/opt/data/pi05-runtime-cache/huggingface
export HF_DATASETS_CACHE=/opt/data/pi05-runtime-cache/hf-datasets
export TMPDIR=/opt/data/pi05-runtime-cache/tmp
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4

trap 'echo "RECAP_PIPELINE_FAILED line=$LINENO" >&2' ERR
cd "$RUN_ROOT/source"
echo "RECAP_STAGE critic_features_and_training"
"$BIN/python" -u -m lerobot.scripts.lerobot_recap_offline \
  --manifest "$RUN_ROOT/preflight/confirmed/manifest.json" \
  --model /opt/data/pi05-runtime-model/pi05_base \
  --output "$RUN_ROOT/critic" --steps=5000 --batch-size=32 --feature-batch-size=4

echo "RECAP_STAGE actor_fsdp_smoke"
RECAP_ACTOR_OUTPUT="$RUN_ROOT/actor_smoke" RECAP_ACTOR_STEPS=2 RECAP_ACTOR_SAVE_FREQ=1 \
  bash "$RUN_ROOT/pi05_recap_8gpu_actor.sh"

echo "RECAP_STAGE actor_optimizer_resume_smoke"
"$BIN/torchrun" --standalone --nproc-per-node=8 -m lerobot.scripts.lerobot_train \
  --config_path="$RUN_ROOT/actor_smoke/checkpoints/000002/pretrained_model/train_config.json" \
  --resume=true --steps=3
test -s "$RUN_ROOT/actor_smoke/checkpoints/000003/pretrained_model/model.safetensors"

echo "RECAP_STAGE actor_full_training"
bash "$RUN_ROOT/pi05_recap_8gpu_actor.sh"
echo "RECAP_PIPELINE_COMPLETE"
