# SO-101 Bimanual π0.5 Fine-tuning and Rollout

## CA1 collaboration

Start with [CA1 project brief](docs/CA1_COLLABORATION.md) for current scope, verified results, dataset links and suggested slide division. The sections below describe the initial white-tube experiment; later colored-tube and DAgger work is documented separately in the brief. Do not treat historical checkpoints or launch scripts as interchangeable.

Training and real-robot inference code for full-parameter behavior-cloning fine-tuning of LeRobot π0.5 on a dual SO-101 test-tube storage task.

The matching private Hugging Face model repository is `TylerRen66/pi05-so101-bimanual-tube-storage`, with `step-005000`, `step-020000`, and `step-030000` revisions.

## Task

> Use the left gripper to move the blue test tube rack to the right, and use the right gripper to place the white test tube into the rack.

The policy consumes one 12-dimensional bimanual joint state and three RGB observations (`scene`, `left_wrist`, and `right_wrist`) and predicts a chunk of 50 absolute joint-position targets.

## Published files

### Training

- `pi05_8gpu_full_sft.sh`: eight-GPU FSDP2 full-parameter SFT/BC launch script.
- `pi05_8gpu_smoke_test.sh`: short distributed smoke-test wrapper.
- `test_fsdp2_sparse_resume.py`: distributed-checkpoint optimizer resume regression test.
- `patches/lerobot-pi05-fsdp2.patch`: the LeRobot changes used for FSDP2 wrapping and DCP restore compatibility.

### Real-robot inference

- `real_pi05_dry_run.py`: camera/state acquisition and model forward pass without commanding motors.
- `real_pi05_one_chunk.py`: one action-chunk test.
- `real_pi05_rollout.py`: bounded real-robot rollout.
- `real_pi05_continuous_chunks.py`: repeated visual replanning with direct 30 Hz action execution.
- `preview_pi05_live_cameras.py`: live three-camera preview.

### Data preparation and recording

- `prepare_pi05_dataset.py`: task relabeling and episode-level train/validation split.
- `clean_bimanual_episodes.py` and `trim_lerobot_episode.py`: non-destructive episode cleaning tools.
- `safe_bimanual_record.py` and `safe_dual_teleop_with_rgb.py`: dual-arm recording and teleoperation utilities.

## Environment

The run used LeRobot commit `5aa74557f84c54d4b458f8b9643c5aa2982acfed` plus the included patch. Install LeRobot with its π dependencies, apply the patch, and accept the gated PaliGemma tokenizer terms before training.

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 5aa74557f84c54d4b458f8b9643c5aa2982acfed
git apply /path/to/patches/lerobot-pi05-fsdp2.patch
pip install -e ".[pi]"
```

Training was run on one node with eight RTX 4090 GPUs using BF16 and FSDP2 parameter/gradient/optimizer sharding. See the model card and `pi05_8gpu_full_sft.sh` for the complete hyperparameters.

## Safety

The real-robot scripts command physical hardware. Verify serial-number-to-arm mapping, camera mapping, calibration bounds, workspace clearance, emergency-stop access, and torque-disable behavior before execution. Start with `real_pi05_dry_run.py`; do not assume the example device paths match another robot.

## Data and weights

The demonstration dataset is not included in this repository. Model weights are hosted separately on Hugging Face and remain private by default. Use of the weights is subject to the upstream Gemma/PaliGemma terms.

