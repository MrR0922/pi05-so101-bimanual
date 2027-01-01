# π0.5 上的 RECAP：论文对齐记录

依据：[π₀.₆*：a VLA That Learns From Experience](https://www.pi.website/download/pistar06.pdf)，第四、五节与附录 F。

## 当前状态

基座仍为 LeRobot `pi05_base`。新增的是 RECAP 算法路径，不是把架构升级成 π0.6。服务器当前颜色顺序训练仍是独立的普通 SFT；本次修改仅在本地 `/home/tyler/lerobot`，未替换正在运行的代码或 checkpoint。

| 项目 | 原有实现（兼容保留） | 新增论文路径 |
| --- | --- | --- |
| critic 目标 | 单步 TD + target critic | 全 episode Monte Carlo return，无 bootstrap |
| critic loss | 标量 MSE | 201 个 [-1,0] bins，离散 return 的交叉熵（Eq.1） |
| value 推理 | 标量 head | softmax 概率乘 bin 支撑值的期望 |
| reward | 默认 0 / +1 / -16 | 每步 -1、成功终止 0、失败终止 -Cfail（Eq.5） |
| advantage | 单步、折扣、tanh | N 步奖励和 + V(t+N) - V(t)，无折扣；默认 N=50 |
| 标签 | 固定阈值，可信数据改写 advantage | 按任务训练数据分位数标定，严格 A>阈值；仅人工纠正强制 positive |
| conditioning | 始终加入 | 训练时 30% 省略，部署时 0% 省略 |

旧 `compute_advantage_batch` / `critic_step` 是 legacy TD 接口，不是论文路径。旧标量 critic 的默认 head 和 checkpoint 结构保留；新增 `PI05DistributionalValueCritic` 使用 201-bin head，不能直接恢复旧标量 head 的 optimizer。

## 使用接口

```python
from lerobot.rl.recap import (
    RecapPaperConfig, episode_targets, episode_advantages,
    calibrate_threshold, advantage_labels, PI05DistributionalValueCritic,
    PI05RecapTrainer, make_pi05_recap_pre_post_processors,
)

cfg = RecapPaperConfig(max_episode_steps=task_horizon, failure_penalty=task_failure_penalty)
rewards, returns = episode_targets(episode_length, success=verified_success, config=cfg)
# 在完整 episode 内计算，values 来自已训练 critic 的期望输出。
advantages = episode_advantages(rewards, values, cfg.lookahead_steps)
# 按任务汇总训练集 autonomous advantages；不使用验证集，也不先强制修改纠正帧。
threshold = calibrate_threshold(task_train_advantages, cfg.positive_fraction)
labels = advantage_labels(advantages, threshold, interventions=intervention_mask)

# critic.forward 返回 logits；MC 更新不需要 target critic。
critic = PI05DistributionalValueCritic(hidden_dim=prefix_hidden_dim)
stats = PI05RecapTrainer.monte_carlo_critic_step(
    critic=critic, optimizer=critic_optimizer,
    prefix_embeddings=embeddings, prefix_mask=mask,
    empirical_returns=batch_returns, max_grad_norm=1.0,
)
# actor 使用 task + recap_advantage_label，再 tokenization，再标准 flow-matching loss。
train_pre, train_post = make_pi05_recap_pre_post_processors(policy_config, dataset_stats, training=True)
eval_pre, eval_post = make_pi05_recap_pre_post_processors(policy_config, dataset_stats, training=False)
# 部署的 complementary data 必须显式提供 recap_advantage_label=["positive", ...]。
```

片段长度必须包含终止观测。episode_targets/episode_advantages 每次只处理一条完整 episode，绝不能把多个 episode 拼起来后计算。未知 outcome、未完成或截断的 rollout 不应被擅自标成失败；必须先确定终止语义。颜色顺序标签不代表成功标签。

task_horizon、Cfail 和 return_scale 必须由训练 split 确定并保存，验证集和部署复用。同任务所有 episode 共用尺度。本实现显式采用 `scale = max_episode_steps - 1 + Cfail`，保证最长失败 return 也在 [-1,0]，保留时间顺序；这是对论文“按任务最大长度归一化”的工程具体化，不声称复现其未公开的精确尺度。Cfail 至少为任务 horizon。

后训练 positive_fraction 默认 0.4，对应论文附录 F 的常用设定；离线预训练可设 0.3。阈值相同值较多时，严格 A>阈值不保证恰好 40%；需记录实际比例。演示数据不再一律强制 positive，人工纠正仅覆盖标签，不修改原始 advantage。

当前数据 30 Hz，50 步为约 1.67 秒；论文系统为 50 Hz，50 步为 1 秒。保留 N=50 是动作块尺度适配，不是物理时长完全相同。要做时长消融可显式设 N=30，必须记录而非悄悄更改数据 FPS。

## 尚未复现和下一阶段

- critic 架构仍为冻结 π0.5 prefix + Transformer 查询头；论文是独立的约 670M Gemma 3 VLM，另有 web-data co-training。本次没有加载该模型或实现 web 混合训练。
- π0.5 actor 保留标准 flow-matching 更新；未复现 π0.6 Gemma 3 4B、860M expert、FAST 联合目标、KI stop-gradient 和高层语言输出。
- 新增 `python -m lerobot.scripts.lerobot_recap_offline`：完整 episode 的冻结前缀特征提取、201-bin critic 训练、固定验证集 CE、逐帧 value/advantage/标签导出。为控制缓存容量，前缀按 mask 加权池化为 32 tokens；这是当前 critic 适配的额外差异。此入口要求每条数据的真实 outcome，拒绝把未知标成成功。
- actor 已接入 `--recap_labels_path`：检查数据指纹和固定训练 split，使用 sidecar 中训练集归一化统计，并按原始 global frame index 连接标签。训练时 30% 省略条件；保存的 processor 推理默认 positive，且无随机 dropout。CLI 与数据连接已有 CPU 测试，尚未进行新入口的真实 GPU 训练验证。
- 后续需加入可信 success/failure 和 intervention 标注，按完整 episode 划分训练/验证集；critic 验证后导出 value / advantage / 标签 sidecar。
- Algorithm 1 每轮从固定预训练策略和预训练 critic 初始化，在累计数据上重训，而非默认沿用上一轮 optimizer。尚需 orchestration 和保存恢复验证。
- 2026-11-12 用户明确确认全部 60 条 episode 成功，已记录标注来源。数据共 102483 帧；54 条训练、6 条验证，验证 episode 为 4、28、40、41、45、55。仅训练集 vector 精确统计、image episode 聚合统计已生成。普通 SFT 已收到 SIGINT 并退出，原 5k/10k/15k/20k checkpoint 保留。

## 2026-11-12 实际启动

服务器连接信息不随公开仓库发布；请通过私下授权渠道获取当前节点。

- 持久目录 `/opt/data/private/so101_recap_20261112`，独立源码 `source/src`；通过 PYTHONPATH 使用原 `.venv` 依赖，不修改旧 SFT 源码。
- 成功标签与固定划分：`preflight/confirmed/manifest.json`；训练归一化：同目录 `train_stats.json`。
- GPU smoke 已通过：真实三路视频及 π0.5 提取出 `[4,32,2048]` 特征，critic backward/optimizer step 成功，保存恢复后输出严格一致。
- 后台流水线已启动，启动时 shell PID 447618、critic 阶段 PID 447619。当前阶段为全 episode 特征提取；不能将其描述成 actor 已经开始训练。
- 日志 `/opt/data/private/so101_recap_20261112/pipeline.log`。
- 流程：特征提取 → critic 5000 次更新 → 固定验证集 CE 优于均匀 logits 基线 → per-task 阈值和逐帧优势导出 → actor FSDP2 两步 smoke → DCP optimizer 恢复到第 3 步 → 从原始 pi05_base 正式训练 30000 步。任一失败即阻止后续阶段。
- actor：8 GPU、每卡 batch 1、全参 BF16、LR 2.5e-5、activation checkpointing、每 5000 步保存。actor smoke 与正式训练目录独立。
- 仅成功演示支持当前离线阶段；未收集本轮自主成功/失败及纠正数据，不能宣称完成论文的在线自我改进循环。
- critic CE 基线检查只是最低数值门槛，并不证明 value/advantage 的语义准确，也不保证真机成功率。最终需要检查价值曲线并做原 SFT 与 RECAP 的同条件真机评测。

## 验证

本地使用现有 lerobot 环境运行：

```bash
cd /home/tyler/lerobot
/home/tyler/anaconda3/envs/lerobot/bin/python -m pytest \
  tests/rl/test_recap.py tests/rl/test_recap_integration.py tests/rl/test_recap_paper.py -q
```

覆盖旧接口兼容、Monte Carlo 数值目标、成功/失败排序、终止边界、分布式输出 CE、期望值、分位数阈值、纠正标记、dropout 两端行为，以及实际 critic optimizer 更新。这里“分布式输出”指 categorical distribution，不代表已验证多 GPU FSDP 训练。
