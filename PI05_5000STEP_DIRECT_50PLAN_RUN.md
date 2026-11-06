# π0.5 直接动作块：50次视觉规划执行说明

## 运行目标

- 当前脚本模型：`checkpoints/pi05_so101_bimanual_step_005000`
- 视觉规划次数：50
- 每次规划输出并执行：50步 × 12维目标关节位置
- 总模型动作步数：2500
- 动作播放频率：30 Hz，与训练数据30 FPS一致
- 任务指令：左夹爪把蓝色试管架向右移动，右夹爪把白色试管放入架中

## 控制方式

本实验不使用渐进控制器：

- 不进行每周期0.5°或1°的增量限幅；
- 不限制相对启动姿态的总行程；
- 每次推理产生的50步目标关节位置按30 Hz顺序直接写入电机；
- 动作是绝对目标关节位置，不是位置增量。

仍保留以下底线检查：

- 目标裁剪到左右机械臂标定硬范围；
- 输出必须为有限值，形状必须为`(50, 12)`；
- 相邻目标最大跳变超过45°时拒绝执行；
- 电机温度达到65°C时停止；
- `SIGINT`、异常和正常结束都会关闭两臂扭矩；
- 三路图像保持与采集数据一致的180°旋转。

## 相机映射

- `scene`：`/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0`
- `left_wrist`：`/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0`
- `right_wrist`：`/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0`

脚本使用`/dev/v4l/by-path/`稳定路径，避免`/dev/videoN`重枚举导致通道变化。

## 机械臂映射

- 数据集/模型前6维（`left_*`）→ Follower序列号`5CE5120741`
- 数据集/模型后6维（`right_*`）→ Follower序列号`5CE5120890`

该映射来自原始`safe_bimanual_record.py`采集命令，推理必须与采集保持一致。

完整设备映射：

| 数据槽位 | 物理机械臂 | Follower序列号 | 当前节点 | 标定文件 |
|---|---|---|---|---|
| `left_*`（前6维） | 左臂 | `5CE5120741` | `/dev/ttyACM0` | `bimanual_follower_left.json` |
| `right_*`（后6维） | 右臂 | `5CE5120890` | `/dev/ttyACM2` | `bimanual_follower_right.json` |

## 2026-11-06 左右映射问题与修正

### 发现的问题

早期推理脚本错误配置为：

- `left_*` → `5CE5120890`；
- `right_*` → `5CE5120741`。

这会造成两个问题：

1. 模型前6维和后6维被发送到相反的物理机械臂；
2. `bimanual_follower_left.json`和`bimanual_follower_right.json`被应用到错误设备。

因此修正前的模型动作不符合训练演示，相关真实执行结果不能用于评价5000-step或30000-step模型质量。

### 根因证据

本机`~/.bash_history`中的原始数据采集命令明确记录：

```text
--robot.left_arm_config.port=...5CE5120741...
--robot.right_arm_config.port=...5CE5120890...
--robot.left_arm_config.cameras=...usb-0:1.1...
--robot.right_arm_config.cameras=...usb-0:3.2...
--robot.cameras.scene=...usb-0:3.3...
```

这与训练数据的字段顺序完全对应：

```text
action/state[0:6]  = left_*
action/state[6:12] = right_*
```

### 现场身份测试

修正前对脚本“左臂”执行`shoulder_pan +15°`时，实际移动的是物理右臂，证明原推理端口反了。

修正后只连接`5CE5120741`并使用左臂标定执行相同测试：

```text
shoulder_pan: 1.71° → 16.71°
实测到达: 12.09°
返回实测: 6.11°
```

现场应确认移动的是物理左臂。测试结束后已关闭扭矩。

### 已修改文件

- `real_pi05_dry_run.py`
  - 左Follower改为`5CE5120741`；
  - 右Follower改为`5CE5120890`；
  - 固定三路相机最终映射。
- `real_pi05_rollout.py`
  - `LEFT_PORT`改为`5CE5120741`；
  - `RIGHT_PORT`改为`5CE5120890`。
- `real_pi05_one_chunk.py`
  - 通过`real_pi05_rollout.py`自动使用修正后的机械臂映射。
- `real_pi05_continuous_chunks.py`
  - 通过`real_pi05_rollout.py`自动使用修正后的机械臂映射；
  - 保持30 Hz直接执行完整50步；
  - 提供三相机实时窗口，`q`或`Esc`请求停止。
- `preview_pi05_live_cameras.py`
  - 仅显示三路相机，不连接或控制机械臂，用于运行前确认通道。

### 后续运行要求

每次真实模型测试前必须依次确认：

1. 纯相机预览中的`scene`、`left_wrist`、`right_wrist`标签正确；
2. `0741`为物理左Follower，`0890`为物理右Follower；
3. 两臂启动前扭矩状态可控；
4. 使用新的独立输出目录，不覆盖旧实验；
5. 只有修正映射后的运行才可用于比较5000-step与30000-step checkpoint。

## 执行脚本

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/tyler/anaconda3/envs/lerobot/bin/python \
/home/tyler/Documents/ChatGPT/fyp/real_pi05_continuous_chunks.py
```

## 输出目录

当前下一次有效运行应使用新的独立目录。修正前目录保留作故障溯源，不作为模型效果结论。

主要文件：

- `chunk_NNN_scene.jpg`：每次规划前的全局画面；
- `chunk_NNN_left_wrist.jpg`、`chunk_NNN_right_wrist.jpg`：腕部画面；
- `progress.json`：每次推理、目标裁剪、温度与关节反馈；
- `summary.json`：最终停止原因和已完成规划数。
