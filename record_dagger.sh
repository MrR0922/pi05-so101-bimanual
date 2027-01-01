#!/usr/bin/env bash
# DAgger / RaC (human-in-the-loop) data collection for the SO-101 bimanual rig.
#
# Runs the trained PI0.5 policy on the robot. You watch; when the policy makes a
# mistake you take over with the leader arms, and every takeover frame is tagged
# ``intervention=True`` so the offline training step can re-label those frames
# with the expert (human) actions.
#
# Usage:
#   ./record_dagger.sh
#   ./record_dagger.sh --new-session
#   ./record_dagger.sh --episodes N
#
#   --new-session         Start a fresh dataset (default: resume a valid same-task session, or create one if none exists).
#   --episodes N          Complete task attempts to collect this session (default 20).
#   --inference sync|rtc  Inference backend (default rtc). Use ``sync`` for a
#                         first smoke test: it surfaces policy errors loudly.
#   --rtc-exec-horizon N  RTC execution horizon (default 10).
#   --record-autonomous   Record full task attempts (default).
#   --corrections-only    Use the previous correction-window recording mode.
#   --display             Stream to Rerun (requires a rerun server).
#
# Keyboard controls during recording (corrections-only mode):
#   space : pause/resume policy execution (AUTONOMOUS <-> PAUSED)
#   tab   : start correction (PAUSED -> CORRECTING, you drive via the leader)
#           / end correction (CORRECTING -> PAUSED, same episode continues)
#   s/f   : while paused, save the task as success/failure, respectively
#   enter : upload dataset to the Hub on demand
#   esc   : stop the recording session
#
# Workflow: robot starts AUTONOMOUS. On a mistake: space, then tab, drive the
# correction with the leader arms, then tab (saves the correction episode), then
# space to resume the policy. At task end pause, then S/F to save the episode.
#
# NOTE: recorded datasets carry an extra ``intervention`` bool column. Make sure
# your downstream trim/relabel/prepare_pi05_dataset scripts tolerate it before
# mixing DAgger data with your plain teleop data.

set -Eeuo pipefail

PROJECT=/home/tyler/Documents/ChatGPT/fyp
PYTHON=/home/tyler/anaconda3/envs/lerobot/bin/python
ENV_BIN=/home/tyler/anaconda3/envs/lerobot/bin
TASK="${DAGGER_TASK:-Place all colored test tubes into the test tube rack.}"
CHECKPOINT="${DAGGER_CHECKPOINT:-$PROJECT/checkpoints/pi05_recap_color_order_step_030000}"
CURRENT_DATASET_FILE="$PROJECT/datasets_raw/.current_dagger_collection"
CALIBRATION_DIR="$PROJECT/runtime_calibration"

# Camera key fix: bi_so_follower emits scene/left_wrist/right_wrist, but the
# checkpoint expects base_0_rgb/left_wrist_0_rgb/right_wrist_0_rgb.
RENAME_MAP='{"observation.images.scene": "observation.images.base_0_rgb", "observation.images.left_wrist": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist": "observation.images.right_wrist_0_rgb"}'

NUM_EPISODES=20
INFERENCE_TYPE=rtc
RTC_EXEC_HORIZON=10
RECORD_AUTONOMOUS=true
DISPLAY=false
new_session=0

while (( $# > 0 )); do
  case "$1" in
    --new-session) new_session=1 ;;
    --episodes) NUM_EPISODES="$2"; shift ;;
    --inference) INFERENCE_TYPE="$2"; shift ;;
    --rtc-exec-horizon) RTC_EXEC_HORIZON="$2"; shift ;;
    --record-autonomous) RECORD_AUTONOMOUS=true ;;
    --corrections-only) RECORD_AUTONOMOUS=false ;;
    --display) DISPLAY=true ;;
    *)
      echo "未知参数：$1" >&2
      echo "用法：$0 [--new-session] [--episodes N] [--corrections-only] [--inference sync|rtc] [--rtc-exec-horizon N] [--display]" >&2
      exit 2
      ;;
  esac
  shift
done

case "$INFERENCE_TYPE" in
  sync|rtc) ;;
  *)
    echo "--inference 只能是 sync 或 rtc，当前为 '$INFERENCE_TYPE'" >&2
    exit 2
    ;;
esac

cd "$PROJECT"
export PATH="$ENV_BIN:$PATH"
if [[ "$RECORD_AUTONOMOUS" == true ]]; then
  export DAGGER_FULL_EPISODES=1
  recording_mode=full_task_v1
else
  export DAGGER_FULL_EPISODES=0
  recording_mode=corrections_only
fi

run_ts=$(date +%Y%m%d_%H%M%S)
check_root="$PROJECT/runtime_checks/${run_ts}_dagger_preflight"

# --- Session / dataset naming (mirrors record_colored_tubes.sh) ---
# Reuse only a complete session with the same task; otherwise start a fresh one.
reuse_session=0
if (( new_session == 0 )) && [[ -s "$CURRENT_DATASET_FILE" ]]; then
  IFS= read -r record_root < "$CURRENT_DATASET_FILE"
  case "$record_root" in
    "$PROJECT"/datasets_raw/rollout_so101_dagger_colored_tubes_*) ;;
    *)
      echo "当前数据集路径不符合预期，拒绝使用：$record_root" >&2
      echo "请检查 $CURRENT_DATASET_FILE，或用 --new-session 新建采集会话。" >&2
      exit 2
      ;;
  esac
  if [[ -f "$record_root/meta/info.json" && -f "$record_root/meta/tasks.parquet" ]] && \
    "$PYTHON" - "$record_root/meta/tasks.parquet" "$TASK" "$recording_mode" <<'PY'
import json
import sys
from pathlib import Path
import pandas as pd

task_table = pd.read_parquet(sys.argv[1])
# LeRobot v3 stores task text in the named index; older exports use a column.
if "task" in task_table.columns:
    task_values = task_table["task"]
elif task_table.index.name == "task":
    task_values = task_table.index
else:
    raise ValueError("任务表缺少 task 字段/索引，拒绝自动续录")
tasks = set(task_values.astype(str).tolist())
marker = Path(sys.argv[1]).parent.parent / 'dagger_recording_mode.json'
mode = json.loads(marker.read_text())['mode'] if marker.exists() else 'corrections_only'
sys.exit(0 if tasks == {sys.argv[2]} and mode == sys.argv[3] else 1)
PY
  then
    reuse_session=1
  else
    echo "当前续录目录缺少元数据，或任务/录制模式不匹配：$record_root" >&2
    echo "已停止，不会自动换文件夹。确认要另录任务时，请显式使用 --new-session。" >&2
    exit 2
  fi
fi

if (( reuse_session == 0 )); then
  record_name="rollout_so101_dagger_colored_tubes_${run_ts}"
  record_root="$PROJECT/datasets_raw/$record_name"
  mkdir -p "$PROJECT/datasets_raw"
else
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
  echo "目录已存在但缺少 meta/info.json：$record_root" >&2
  echo "不会覆盖此目录，请用 --new-session 新建会话。" >&2
  exit 2
fi

echo "当前数据集：$record_root"
echo "已保存 episode：$existing_episodes 段"
echo "下一段：第 $((existing_episodes + 1)) 段（从 1 开始计数）"
if [[ "$RECORD_AUTONOMOUS" == true ]]; then
  echo "本次目标：新增 $NUM_EPISODES 段完整任务（自主执行 + 人工接管）"
else
  echo "本次目标：新增 $NUM_EPISODES 段人工纠正"
fi
echo "推理模式：$INFERENCE_TYPE"
echo "模型权重：$CHECKPOINT"
echo "任务指令：$TASK"

record_started=0
shutdown_check() {
  local original_status=$?
  trap - EXIT INT TERM
  if (( record_started )); then
    echo
    echo "正在检查两台从臂是否已关闭扭矩……"
    if ! "$PYTHON" "$PROJECT/check_bimanual_collection_hardware.py" --postflight; then
      echo "警告：无法确认全部 12 个电机已关闭扭矩。" >&2
      echo "请先断开两台从臂的电源，再接触机械臂。" >&2
      exit 3
    fi
  fi
  exit "$original_status"
}
trap shutdown_check EXIT INT TERM

echo "启动前检查：主臂、从臂的 12 个电机和三路相机……"
"$PYTHON" "$PROJECT/check_bimanual_collection_hardware.py" --output-dir "$check_root"

echo
echo "运动前请检查下面的相机预览："
echo "  $check_root/montage_180.jpg"
echo "请确认左右标签和图像方向正确。"
echo
echo "DAgger 按键说明（请保持本终端获得焦点）："
echo "  空格  ：暂停 / 继续模型自动执行"
echo "  Tab   ：暂停后开始人工接管；再次按下结束接管"
if [[ "$RECORD_AUTONOMOUS" == true ]]; then
  echo "          当前为完整任务模式，Tab 不切段；暂停期间不录制。"
  echo "  S / F ：暂停后按 S 成功保存 / F 失败保存整段任务。"
  echo "          保存后保持暂停；整理场景后按空格开始下一段。"
else
  echo "          结束接管时保存本段；仅记录人工接管片段。"
fi
echo "  Enter ：请求上传数据集到 Hugging Face"
echo "  Esc   ：结束本次采集"
if [[ "$RECORD_AUTONOMOUS" == true ]]; then
  echo "          未用 S/F 结束的片段保存为未完成，不能当作成功或失败。"
fi
echo
echo "操作流程：模型自动执行 → 空格暂停 → Tab 接管 → 移动主臂纠正"
echo "          → Tab 结束接管 → 空格继续模型。"
if [[ "$RECORD_AUTONOMOUS" == true ]]; then
  echo "整段完成：先暂停 → S 成功 / F 失败保存 → 整理场景 → 空格录下一段。"
fi
if [[ "${DAGGER_AUTO_START:-0}" != 1 ]]; then
  read -r -s -n 1 -p "按任意键连接机械臂并启动；Ctrl-C 取消："
fi
echo

inference_args=(--inference.type="$INFERENCE_TYPE")
if [[ "$INFERENCE_TYPE" == "rtc" ]]; then
  inference_args+=(--inference.rtc.execution_horizon="$RTC_EXEC_HORIZON")
fi

record_started=1
export DAGGER_CURRENT_DATASET_FILE="$CURRENT_DATASET_FILE"
export DAGGER_EXPECTED_DATASET_ROOT="$record_root"
"$PYTHON" "$PROJECT/dagger_zh.py" \
  --strategy.type=dagger \
  --strategy.input_device=keyboard \
  --strategy.num_episodes="$NUM_EPISODES" \
  --strategy.record_autonomous="$RECORD_AUTONOMOUS" \
  --policy.path="$CHECKPOINT" \
  --rename_map="$RENAME_MAP" \
  "${inference_args[@]}" \
  --robot.type=bi_so_follower \
  --robot.id=collection_follower \
  --robot.calibration_dir="$CALIBRATION_DIR/robots" \
  --robot.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00 \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: YUYV, rotation: 180}}' \
  --robot.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120890-if00 \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: YUYV, rotation: 180}}' \
  --robot.cameras='{scene: {type: opencv, index_or_path: /dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG, rotation: 180}}' \
  --teleop.type=bi_so_leader \
  --teleop.id=collection_leader \
  --teleop.calibration_dir="$CALIBRATION_DIR/teleoperators" \
  --teleop.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5121181-if00 \
  --teleop.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120747-if00 \
  --dataset.repo_id="local/$record_name" \
  --dataset.root="$record_root" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.fps=30 \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.rgb_encoder.vcodec=h264 \
  --dataset.rgb_encoder.preset=fast \
  --dataset.rgb_encoder.crf=30 \
  --dataset.rgb_encoder.g=2 \
  --display_data="$DISPLAY" \
  --display_mode=rerun \
  --play_sounds=false \
  "${resume_args[@]}"

echo "DAgger 采集结束，数据集路径：$record_root"
