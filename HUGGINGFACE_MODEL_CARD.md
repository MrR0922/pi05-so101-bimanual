---
library_name: lerobot
license: gemma
base_model: lerobot/pi05_base
tags:
  - lerobot
  - robotics
  - pi05
  - so101
  - bimanual
  - behavior-cloning
  - fsdp2
---

# π0.5 for bimanual SO-101 test-tube storage

This repository contains full-parameter supervised fine-tuning / behavior-cloning checkpoints of [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) for a dual SO-101 manipulation task.

The repository is private by default. The model depends on the PaliGemma tokenizer; users must independently accept the applicable Gemma/PaliGemma terms and obtain access to [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224).

## Task instruction

> Use the left gripper to move the blue test tube rack to the right, and use the right gripper to place the white test tube into the rack.

The left arm first moves the blue rack toward the right side while the right arm places a white test tube into the rack.

## Checkpoints

| Revision | Training step | Status |
|---|---:|---|
| `step-005000` | 5,000 | Complete LeRobot pretrained-model export |
| `step-020000` | 20,000 | Complete LeRobot pretrained-model export |
| `step-030000` | 30,000 | Complete final LeRobot pretrained-model export |

Each revision is independently loadable and includes the policy configuration, preprocessing/postprocessing configuration and statistics, tokenizer files, training configuration, and `model.safetensors`.

## Dataset

The private dataset is LeRobot v3.0 data collected at 30 FPS with two SO-101 Followers.

- Source dataset after non-destructive cleaning: 99 complete episodes, 54,579 frames (about 30.3 minutes).
- Training split: 89 complete episodes, 49,358 frames.
- Validation split: 10 complete episodes, 5,221 frames.
- Episodes 97 and 98 are two valid segments split from the same source episode and were kept in the same split to prevent leakage.
- Normalization statistics were computed from the training split only.
- Image augmentation was disabled for this run.
- The dataset itself is not distributed with these weights.

### Observations

- `observation.state`: 12 joint values; six left-arm values followed by six right-arm values.
- `observation.images.scene`: 640×480 RGB scene camera.
- `observation.images.left_wrist`: 640×480 RGB left wrist camera.
- `observation.images.right_wrist`: 640×480 RGB right wrist camera.
- Images were rotated 180° during collection; inference must preserve the same orientation.

Per-arm joint order:

1. `shoulder_pan.pos`
2. `shoulder_lift.pos`
3. `elbow_flex.pos`
4. `wrist_flex.pos`
5. `wrist_roll.pos`
6. `gripper.pos`

### Actions

The action is a 12-dimensional **absolute target joint position**, not a delta. Left-arm values precede right-arm values in the same order as the state. The LeRobot π0.5 implementation pads the 12-dimensional action internally; the pretrained architecture dimensions were not changed.

## Training method

- Method: full-parameter supervised fine-tuning / behavior cloning.
- No LoRA or other PEFT method (`use_peft=false`).
- Vision encoder trainable (`freeze_vision_encoder=false`).
- Full model trainable rather than expert-only (`train_expert_only=false`).
- Base model: `lerobot/pi05_base`, revision `22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0`.
- PaliGemma tokenizer: `google/paligemma-3b-pt-224`.
- LeRobot commit: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`, with the FSDP2 patch published in the companion code repository.
- Hardware: one node, 8× NVIDIA RTX 4090.
- Distributed strategy: FSDP2, `dp_shard=8`.
- FSDP wrap units: `JointDecoderLayerPair` and `SiglipEncoderLayer`.
- Precision: BF16.
- Gradient checkpointing: enabled.
- Reshard after forward: enabled.
- CPU offload: disabled.
- Compile: disabled.
- Per-GPU batch size: 1.
- Gradient accumulation: 1.
- Effective global batch size: 8.
- Steps: 30,000.
- Action chunk size: 50.
- Number of inference flow-matching steps: 10.
- Seed: 1000.
- EMA: disabled.

### Optimization

- Optimizer: AdamW.
- Peak learning rate: `2.5e-5`.
- Betas: `(0.9, 0.95)`.
- Epsilon: `1e-8`.
- Weight decay: `0.01`.
- Gradient clipping norm: `1.0`.
- Schedule: cosine decay with 1,000 warmup steps.
- Decay horizon: 30,000 steps.
- Final scheduled learning rate: `2.5e-6`.
- Checkpoints saved every 5,000 steps using sharded safetensors DCP and exported to standard LeRobot pretrained-model folders.

## Camera feature mapping

Training renamed the dataset features as follows:

| Dataset key | π0.5 input key |
|---|---|
| `observation.images.scene` | `observation.images.base_0_rgb` |
| `observation.images.left_wrist` | `observation.images.left_wrist_0_rgb` |
| `observation.images.right_wrist` | `observation.images.right_wrist_0_rgb` |

## Loading

Download one checkpoint directory and load it as a normal LeRobot pretrained policy:

```python
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

repo_id = "TylerRen66/pi05-so101-bimanual-tube-storage"
revision = "step-030000"
config = PreTrainedConfig.from_pretrained(repo_id, revision=revision)
policy = PI05Policy.from_pretrained(
    repo_id,
    config=config,
    revision=revision,
).eval()
preprocessor, postprocessor = make_pre_post_processors(
    config,
    pretrained_path=repo_id,
    pretrained_revision=revision,
)
```

## Evaluation status and limitations

- These checkpoints have been exercised on the real dual-arm setup, but no controlled multi-seed success-rate benchmark has yet been completed. No formal success metric is claimed.
- The validation split was reserved at episode level, but the training command used `eval_steps=0`; validation loss was not evaluated during this run.
- The data covers one task, one robot setup, one camera layout, and a limited set of object appearances. Generalization outside that setup is unverified.
- Device identity matters. During testing, the correct model mapping was serial `5CE5120741` for the left arm and `5CE5120890` for the right arm. Other systems must establish their own mapping rather than copying device paths blindly.
- Real-robot execution can damage hardware or the workspace. Use calibrated bounds, temperature limits, an accessible emergency stop, and a torque-disable `finally` path.

## Companion code

Training, data-preparation, camera-preview, dry-run, and real-rollout scripts are published in the companion GitHub repository: `MrR0922/so101-bimanual-pi05`.

