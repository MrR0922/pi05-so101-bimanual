# PI05 8-GPU FSDP smoke-test status (2026-11-04)

## Node and environment

- SSH: private training server (address intentionally omitted)
- Host: `interactive98004`
- GPUs: 8 x RTX 4090
- Container memory limit: 137,371,844,608 bytes (~128 GiB)
- LeRobot commit: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`
- Environment: `/opt/data/src/lerobot-pi05/.venv`
- Persistent backup: `/opt/data/private/so101_pi05_fyp_backup_20261104`

## Verified

- Persistent base weights and offline PaliGemma tokenizer load correctly.
- Training split opens as 89 episodes / 49,358 frames.
- PI05 has 4,143,404,816 trainable parameters; all parameters are trainable.
- Full-training flags are active: no PEFT/LoRA, `freeze_vision_encoder=false`,
  `train_expert_only=false`, BF16 and gradient checkpointing enabled.
- Initial checkpoint loading must be serialized across ranks. Concurrent loading exceeded the
  128 GiB host-memory limit; serialized loading completed on all eight ranks with ~30 GiB observed
  after two ranks had loaded.
- The concrete FSDP wrap class names in this commit are
  `_PiGemmaDecoderLayerBase` and `SiglipEncoderLayer` (not `GemmaDecoderLayer`).
- With the corrected names, FSDP2 preparation succeeds and reports the effective batch size as 8.

## Current blocker

The first forward pass fails before completing step 0:

```text
RuntimeError: aten.mul.Tensor got mixed torch.Tensor and DTensor
```

The failing operation is `PiGemmaRMSNorm.forward()` in `pi_gemma.py`. PI05's
`compute_layer_complete()` manually calls submodules inside each decoder layer rather than calling
the wrapped decoder layer itself. This bypasses FSDP2's per-module pre-forward all-gather hook, so
the activation remains a regular Tensor while the sharded normalization parameter is a DTensor.

No valid training checkpoint was generated. Do not start the 30,000-step run yet.

## Required next implementation

Make the coupled PaliGemma/expert decoder computation FSDP-aware. The safe design is a real module
whose `forward()` owns each paired decoder block, so FSDP hooks execute before its parameters are
used; then choose that module as the wrap unit. A root-only 4B-parameter wrap is not assumed safe on
24 GiB cards and must not be used without a memory-checked smoke test. After the change, repeat:

1. two optimizer steps;
2. DCP + safetensors checkpoint save;
3. resume for at least one additional step;
4. exported inference-weight load.

## Update: JointDecoderLayerPair FSDP2 port (2026-11-05)

- Ported `JointDecoderLayerPair`, non-owning layer views, legacy checkpoint-key remapping, and
  PI05 FSDP wrap declarations (`JointDecoderLayerPair`, `SiglipEncoderLayer`).
- Switched sharded PI05 runs from its internal checkpoint calls to FSDP2-aware activation
  checkpoint wrappers, avoiding BF16/FP32 recomputation metadata mismatches.
- An 8-GPU, two-step full-parameter smoke run completed successfully. Loss was 0.188 then 0.138;
  peak per-rank GPU memory reported 9.30 GiB then 12.33 GiB.
- Checkpoints 000001 and 000002 contain gathered safetensors plus DCP model and optimizer shards.
- `000002/pretrained_model` strictly reloads all keys as a 4,143,404,816-parameter PI05 policy.
- Fixed the PaliGemma optimizer-name mismatch at the model boundary. The unused duplicate
  `lm_head.weight` is now a non-owning linear view of the canonical `embed_tokens.weight`, so
  FSDP2 registers and optimizes one tensor while logits projection remains functional.
- The base checkpoint strictly loads all 811 applicable keys. The canonical model contains
  3,616,757,520 trainable parameters; the removed 526,647,296 entries were the duplicate output
  head, which never participated in PI05's flow-matching training path and had no Adam state.
- FSDP2 optimizer restore now uses DCP metadata to load every saved Adam state strictly while
  allowing parameters that have never received a gradient to keep empty lazy state. A two-GPU
  sparse-gradient save/resume test restored the expected two parameter states and checkpoint LR.
- Full eight-GPU resume from checkpoint `000002` succeeded: data resumed at sample 16 and step 3
  completed with loss 0.120, gradient norm 2.189, LR 2.5e-06, and 11.12 GiB peak per-rank GPU
  memory. The validation used `save_checkpoint=false`, so the original checkpoints were unchanged.
- Validation log:
  `/opt/data/private/so101_pi05_training_outputs/pi05_so101_bimanual_fsdp_smoke_v6/resume_final_v4_20261105.log`.
