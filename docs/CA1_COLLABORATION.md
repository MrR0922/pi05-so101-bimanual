# CA1 项目协作入口

## 项目与范围

基于 LeRobot PyTorch π0.5 的 SO-101 双臂视觉语言动作模型后训练与真实机器人部署。
两台 follower、两台 leader、三路 RGB 相机（scene、left_wrist、right_wrist）；状态和动作各12维，左6维在前。动作是绝对关节目标，不是增量。身体关节使用度，夹爪采用0–100归一化量。

初期任务为左臂移动蓝色试管架、右臂放入白色试管；后续扩展为不同颜色试管收纳，按左右手颜色顺序标注，以及取出试管实验。不同阶段的数据和权重不能混称为同一次训练。

## 已完成的工程工作

1. 场景与数据：双臂遥操作、三相机180°旋转一致性、完整episode采集、非破坏性裁剪、语言与成功/失败标注、逐帧人工接管标签和文件完整性检查。
2. 训练：以原始 `lerobot/pi05_base` 为起点，全参数 Flow Matching 后训练，无LoRA；8卡4090、BF16、gradient checkpointing、FSDP2。`JointDecoderLayerPair` 联合包装耦合decoder，配合 `SiglipEncoderLayer`，并处理DCP优化器恢复共享权重别名问题。历史示范+DAgger轮次已完成30k及续练45k；不是当前每个实验都已完成。
3. 部署：真实双臂异步动作块规划、可选过渡融合与插值、稳定设备身份、校准边界和扭矩关闭检查。模型每次预测50步；模型重规划频率与电机执行频率不是同一概念。
4. DAgger：模型自主和人工接管记录在同一完整任务轨迹中，`intervention`逐帧标记，S/F标注整段结局。不是只录人工片段，也不是所有模型动作都当专家监督。
5. RECAP改编：π0.5冻结前缀提取特征、分类价值模型、Monte Carlo回报、50步advantage和advantage-conditioned actor。这里不是论文独立多任务Vpre，也不能称为已完整复现π0.6。

## 最新60段DAgger：已核实的结果

2026-12-24文件级审计：60段，119,688帧，30FPS，约66.49分钟；57段操作者标记成功，第18、24、27段标记失败，无未完成段。
人工接管27,169帧，约22.70%。三路视频各完整解码119,688帧；12维动作/状态无非有限值，索引、时间戳、视频范围及接管计数检查通过。

重要：57/60是采集结局标签，**不是无人干预策略成功率**。尚未逐段视觉复核全部任务、独立测量相机/动作物理同步或完成标准化闭环成功率评测。第12段由用户看末帧后确认成功，仍保留相机异常出处。

## 代码阅读顺序

- 采集：`MANUAL_DATA_COLLECTION.md`、`record_colored_tubes.sh`、`safe_bimanual_record.py`。
- DAgger：`DAGGER_FULL_EPISODE_RECORDING.md`、`record_dagger.sh`、`dagger_full_episodes.py`、`dagger_safe_handover.py`、`leader_start_bounds.py`。
- 训练：`prepare_recap_dagger_round1.py`、`prepare_recap_run.py`、`pi05_recap_8gpu_actor.sh`、`run_pi05_recap_dagger_round1.sh`、`RECAP_PAPER_ALIGNMENT.md`。
- 推理：`ASYNC_RECEDING_HORIZON.md`、`real_pi05_async_receding_horizon.py`、`real_pi05_dry_run.py`。
- 初期LeRobot改造：`patches/lerobot-pi05-fsdp2.patch`。此补丁不应被视为所有后续本地RECAP源码的完整发布。

脚本包含本机路径及历史训练目录，需要按实际环境调整；不保证克隆后直接运行。真机使用前必须检查校准和相机映射，不能跳过保护。

## 资料链接

- 项目：https://github.com/MrR0922/pi05-so101-bimanual
- 早期专家数据：https://huggingface.co/datasets/TylerRen66/so101-four-tubes-color-order
- 早期DAgger数据：https://huggingface.co/datasets/TylerRen66/so101-dagger-colored-tubes
- 模型：https://huggingface.co/TylerRen66/pi05-so101-bimanual-tube-storage （权限及revision以Hub为准）
- 本次新增60段不能默认视为已上传至上述早期数据仓库。
- 已有研究汇报PPT：`reports/so101_project_20261126/output/SO101_pi05_项目研究汇报_20261126.pptx`。这是历史草稿，最新数字以本说明为准，不是最终CA1。

## 建议CA1分工

- Tyler：硬件与数据、训练配置、真实部署问题、现场演示和实测数据。
- Partner：任务动机、相关工作、系统流程图、实验对比设计和汇报排版。
- 共同确认：评估协议、失败案例、贡献边界、引用与下一阶段计划。

建议顺序：任务与动机 → 系统与数据 → π0.5/Flow Matching → FSDP2训练 → 真机推理 → DAgger/RECAP → 已验证结果与局限 → 下一阶段。
没有实测的成功率、延迟、算法增益不要填估算值。

## 协作方式

克隆仓库后为PPT工作新建分支，例如 `ca1/slides`，通过PR合并。原始数据、权重、校准、密钥、服务器地址和运行日志不上传Git；共享数据需单独确认访问权限。
