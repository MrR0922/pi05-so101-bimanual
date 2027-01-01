#!/usr/bin/env bash
set -euo pipefail
RUN_ROOT=/opt/data/private/so101_recap_dagger_round1_20261118
BIN=/opt/data/src/lerobot-pi05/.venv/bin
export PYTHONPATH="$RUN_ROOT/source/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/opt/data/pi05-runtime-cache/huggingface
export HF_DATASETS_CACHE=/opt/data/pi05-runtime-cache/hf-datasets
export TMPDIR=/opt/data/pi05-runtime-cache/tmp
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
cd "$RUN_ROOT/source"
exec "$BIN/torchrun" --standalone --nproc-per-node=8 -m lerobot.scripts.lerobot_train \
  --config_path="$RUN_ROOT/actor/checkpoints/030000/pretrained_model/train_config.json" \
  --resume=true --steps=45000
