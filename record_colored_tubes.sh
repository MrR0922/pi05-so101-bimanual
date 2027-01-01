#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT=/home/tyler/Documents/ChatGPT/fyp
PYTHON=/home/tyler/anaconda3/envs/lerobot/bin/python
ENV_BIN=/home/tyler/anaconda3/envs/lerobot/bin
TASK='Place all four colored test tubes on the table into the blue test tube rack.'
CURRENT_DATASET_FILE="$PROJECT/datasets_raw/.current_four_tubes_into_rack_collection"
record_prefix=so101_four_tubes_into_rack
task_description='Record only the four-tube-to-rack task; tabletop resets remain unrecorded.'

new_session=0
while (( $# )); do
  case "$1" in
    --new-session) new_session=1 ;;
    --take-out)
      TASK='Take the colored test tubes out of the blue test tube rack and place them on the table.'
      CURRENT_DATASET_FILE="$PROJECT/datasets_raw/.current_tubes_out_of_rack_collection"
      record_prefix=so101_tubes_out_of_rack
      task_description='只录制从蓝色试管架取出试管并放到桌面的动作；把试管放回架中的复位过程不录制。'
      ;;
    *) echo "Usage: $0 [--new-session] [--take-out]" >&2; exit 2 ;;
  esac
  shift
done

cd "$PROJECT"
export PATH="$ENV_BIN:$PATH"

run_ts=$(date +%Y%m%d_%H%M%S)
check_root="$PROJECT/runtime_checks/${run_ts}_manual_record_preflight"

if (( new_session )) || [[ ! -s "$CURRENT_DATASET_FILE" ]]; then
  record_name="${record_prefix}_${run_ts}"
  record_root="$PROJECT/datasets_raw/$record_name"
  mkdir -p "$PROJECT/datasets_raw"
  printf '%s\n' "$record_root" > "$CURRENT_DATASET_FILE"
else
  IFS= read -r record_root < "$CURRENT_DATASET_FILE"
  case "$record_root" in
    "$PROJECT"/datasets_raw/"${record_prefix}"_*) ;;
    *)
      echo "Refusing unsafe current dataset path: $record_root" >&2
      echo "Use --new-session to create a clean collection." >&2
      exit 2
      ;;
  esac
  record_name=$(basename "$record_root")
fi

resume_args=()
existing_episodes=0
if [[ -f "$record_root/meta/info.json" ]]; then
  existing_episodes=$(
    "$PYTHON" - "$record_root/meta/info.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    info = json.load(stream)
print(int(info.get("total_episodes", 0)))
PY
  )
  resume_args+=(--resume=true)
elif [[ -e "$record_root" ]]; then
  echo "Dataset directory exists without meta/info.json: $record_root" >&2
  echo "It will not be overwritten. Use --new-session." >&2
  exit 2
fi

next_episode=$((existing_episodes + 1))
echo "CURRENT_DATASET: $record_root"
echo "SAVED_EPISODES: $existing_episodes"
echo "NEXT_EPISODE: $next_episode"
echo "TASK: $TASK"
echo "$task_description"
record_started=0

shutdown_check() {
  local original_status=$?
  trap - EXIT INT TERM
  if (( record_started )); then
    echo
    echo "Running mandatory follower torque shutdown verification..."
    if ! "$PYTHON" "$PROJECT/check_bimanual_collection_hardware.py" --postflight; then
      echo "DANGER: postflight could not verify ALL_12_DISABLED=True." >&2
      echo "Cut power to both Followers before touching the robot." >&2
      exit 3
    fi
  fi
  exit "$original_status"
}
trap shutdown_check EXIT INT TERM

echo "Preflight: four serial devices, 12 torque states, and three cameras..."
"$PYTHON" "$PROJECT/check_bimanual_collection_hardware.py" --output-dir "$check_root"

echo
echo "Inspect this image before moving the arms:"
echo "  $check_root/montage_180.jpg"
echo "Confirm that the labels and orientation are correct."
echo "KEYS DURING RECORDING:"
echo "  n / Right Arrow : finish this episode and enter the unrecorded reset phase"
echo "  r / Left Arrow  : mark this episode for discard; press n after reset to re-record it"
echo "  q / Escape      : save frames recorded so far and end the session"
echo "  Ctrl-C          : emergency abort; unfinished episode is not treated as valid"
read -r -s -n 1 -p "Press any key to connect the robot and start episode $next_episode; Ctrl-C cancels: "
echo

record_started=1
"$PYTHON" "$PROJECT/safe_bimanual_record.py" \
  --robot.type=bi_so_follower \
  --robot.id=collection_follower \
  --robot.calibration_dir="$PROJECT/runtime_calibration/robots" \
  --robot.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00 \
  --robot.left_arm_config.max_relative_target=10 \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00 \
  --robot.right_arm_config.max_relative_target=10 \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.cameras='{scene: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --teleop.type=bi_so_leader \
  --teleop.id=collection_leader \
  --teleop.calibration_dir="$PROJECT/runtime_calibration/teleoperators" \
  --teleop.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5121181-if00 \
  --teleop.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120747-if00 \
  --dataset.repo_id="local/$record_name" \
  --dataset.root="$record_root" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.fps=30 \
  --dataset.episode_time_s=300 \
  --dataset.reset_time_s=86400 \
  --dataset.num_episodes=100 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.rgb_encoder.vcodec=h264 \
  --dataset.rgb_encoder.preset=fast \
  --dataset.rgb_encoder.crf=30 \
  --dataset.rgb_encoder.g=2 \
  --display_data=true \
  --display_mode=rerun \
  --play_sounds=false \
  "${resume_args[@]}"

echo "Recording command finished: $record_root"
