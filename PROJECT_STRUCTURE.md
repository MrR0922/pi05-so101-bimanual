# FYP 项目目录分类

更新时间：2026-11-06

本文件是项目根目录的导航索引。当前真实机械臂脚本之间存在同目录导入，并且通过脚本所在目录定位 `checkpoints/`、`calibration/` 与 `runtime_checks/`，因此暂不物理移动这些关键文件。

## 1. 当前主线入口

| 类别 | 文件或目录 | 用途 |
|---|---|---|
| 连续真实推理 | `real_pi05_continuous_chunks.py` | 当前 π0.5 双臂连续视觉规划入口；30 Hz、每次 50 步 |
| 基础 rollout | `real_pi05_rollout.py` | 加载 checkpoint、连接双臂并执行 rollout |
| 单动作块测试 | `real_pi05_one_chunk.py` | 单个 action chunk 的真实执行测试 |
| 无动作检查 | `real_pi05_dry_run.py` | 读取相机和机械臂并做模型前向，不主动执行动作 |
| 实时相机预览 | `preview_pi05_live_cameras.py` | 使用当前 π0.5 相机映射显示实时画面 |
| 模型权重 | `checkpoints/` | 本地 5000、20000、30000-step checkpoint |
| 电机校准 | `calibration/` | 左右 Follower 的 LeRobot 校准文件 |
| 推理记录 | `runtime_checks/` | 每轮真实测试的图像、进度和总结 |

当前硬件映射：

- 模型左臂：序列号 `5CE5120741`。
- 模型右臂：序列号 `5CE5120890`。
- 相机：scene USB 3.3、left wrist USB 1.1、right wrist USB 3.2。

## 2. 根目录脚本分类

### 真实机器人推理（保持同目录）

- `real_pi05_continuous_chunks.py`
- `real_pi05_rollout.py`
- `real_pi05_one_chunk.py`
- `real_pi05_dry_run.py`
- `preview_pi05_live_cameras.py`

这些文件互相导入，且当前直接依赖根目录中的模型和校准路径，不应单独移动。

### 数据采集与遥操作（保持同目录）

- `safe_bimanual_record.py`
- `safe_dual_teleop_with_rgb.py`
- `safe_teleop_first_pair.py`
- `safe_teleop_second_pair.py`
- `preview_rgb_cameras.py`
- `preview_wrist_cameras.py`

### 数据清理与训练集准备

- `clean_bimanual_episodes.py`
- `trim_lerobot_episode.py`
- `prepare_pi05_dataset.py`

### 服务器训练与恢复验证

- `pi05_8gpu_full_sft.sh`
- `pi05_8gpu_smoke_test.sh`
- `test_fsdp2_sparse_resume.py`
- `download_pi05_step005000.sftp`

## 3. 数据目录

| 目录 | 约占用 | 分类 |
|---|---:|---|
| `datasets/` | 1.3 GB | 原始逐 episode 数据和不完整采集记录；保留，不覆盖 |
| `datasets_clean/` | 395 MB | 清理后的逐 episode 数据 |
| `datasets_merged/` | 1.6 GB | 合并数据、episode 83 拆分结果与 π0.5 训练划分 |

当前正式来源是 `datasets_merged/so101_bimanual_train/`，共 99 个 episode。π0.5 标注和划分产物位于 `datasets_merged/so101_bimanual_pi05/`。

## 4. 模型与执行记录

### Checkpoint（约 28 GB）

- `checkpoints/pi05_so101_bimanual_step_005000/`
- `checkpoints/pi05_so101_bimanual_step_020000/`
- `checkpoints/pi05_so101_bimanual_step_030000/`

### Runtime checks（约 63 MB）

- `runtime_checks/20261105_*`：早期 dry-run、单 chunk 与连续测试。
- `runtime_checks/20261106_step005000_*`：5000-step 模型测试。
- `runtime_checks/20261106_step030000_*`：30000-step 模型测试。
- 名称含 `correct_all_mappings`：左右机械臂及相机映射修正后的有效对照记录。
- 名称不含该标记的旧真实执行结果不能用于公平比较模型效果。

## 5. 相机与硬件验证产物

| 目录 | 约占用 | 用途 |
|---|---:|---|
| `camera_mapping/` | 240 KB | 相机身份映射检查 |
| `camera_previews/` | 140 KB | 单/多相机预览截图 |
| `camera_previews_dual/` | 300 KB | 双腕部相机预览 |
| `calibration/` | 28 KB | 机械臂校准数据，不应移动或删除 |

## 6. 文档

- `PI05_5000STEP_DIRECT_50PLAN_RUN.md`：真实执行方案、左右映射修正和运行要求。
- `PI05_8GPU_SMOKE_STATUS_20261104.md`：8 卡 FSDP smoke test 状态。
- `SO-101 遥操作.md`：SO-101 遥操作说明。
- `LingBot-VLA-v2_RoboTwin_CUDA_RL_PostTraining_Guide.md`：另一条 VLA/RoboTwin 调研记录，不属于当前 π0.5 主线。

## 7. 上游代码与实验性工程

| 目录 | 约占用 | 用途 |
|---|---:|---|
| `upstream-robodojo/` | 67 GB | RoboDojo 上游代码/资产 |
| `upstream-robotwin/` | 9.2 GB | RoboTwin 上游代码/资产 |
| `upstream-xpolicylab/` | 167 MB | XPolicyLab 上游代码 |
| `upstream-rlinf/` | 34 MB | RLinf 上游代码 |
| `robotwin-cloud-image/` | 612 KB | RoboTwin 云镜像相关内容 |
| `so101-high-success/` | 80 KB | SO-101 高成功率实验内容 |
| `work/` | 1.1 MB | 临时工作区/实验产物 |

这些目录不属于当前 π0.5 真实推理的运行时依赖，但未确认其完整用途前不删除。

## 8. 环境、缓存与工具目录

| 目录 | 约占用 | 处理建议 |
|---|---:|---|
| `.envs/` | 32 GB | 项目内 Python/训练环境；体积大，但删除前必须确认是否仍在使用 |
| `.tools/` | 15 MB | 项目工具依赖 |
| `.cache/` | 112 KB | 小型缓存 |
| `.codex_tmp/` | 16 KB | Codex 临时内容 |
| `__pycache__/` | 100 KB | Python 字节码缓存，可重建 |
| `.aws/` | 未计 | 可能包含凭据或配置；不要提交、复制或公开 |

## 9. 整理边界

- 不删除或覆盖 `datasets*` 中的任何原始数据。
- 不移动 `checkpoints/`、`calibration/`、`runtime_checks/`，除非同步修改并验证全部脚本路径。
- 不拆开 `real_pi05_*` 文件；它们存在直接导入关系。
- 不拆开 `safe_teleop_first_pair.py`、`safe_teleop_second_pair.py` 与 `safe_dual_teleop_with_rgb.py`。
- 不把 `.aws/`、模型权重、原始数据或真实运行图像提交到公开仓库。
- 后续若要做物理目录重构，应先将 Python 脚本包化并把所有路径改为显式配置，再做 dry-run 和真实设备验证。
