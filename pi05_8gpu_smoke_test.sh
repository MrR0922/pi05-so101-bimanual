#!/usr/bin/env bash
set -euo pipefail

# Two-step test for forward/backward, DCP + safetensors save, and later resume.
# This intentionally uses the same FSDP topology as the full run.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FULL_SCRIPT="$SCRIPT_DIR/pi05_8gpu_full_sft.sh"

sed \
  -e 's|OUTPUT_ROOT=/opt/data/private/so101_pi05_training_outputs/pi05_so101_bimanual_full_sft|OUTPUT_ROOT=/opt/data/private/so101_pi05_training_outputs/pi05_so101_bimanual_fsdp_smoke_v6|' \
  -e 's/--steps=30000/--steps=2/' \
  -e 's/--save_freq=5000/--save_freq=1/' \
  -e 's/--log_freq=50/--log_freq=1/' \
  -e 's/--job_name=pi05_so101_bimanual_full_sft/--job_name=pi05_so101_bimanual_fsdp_smoke/' \
  "$FULL_SCRIPT" | bash
