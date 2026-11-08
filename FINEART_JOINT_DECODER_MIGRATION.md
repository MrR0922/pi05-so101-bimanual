# FineART-VLA 与 JointDecoderLayerPair 迁移说明

> 状态快照：2026-11-08（Asia/Shanghai）  
> 本文记录源码、Git 与本机验证证据；FineART 的多 GPU FSDP2/DCP 训练仍待服务器验证。  
> **最重要的边界：现有无语言输出 π0.5 基线和 FineART 语言实验必须继续使用两个独立 worktree、分支、环境和输出目录。**

## 1. 当前两套代码的身份

| 用途 | worktree | 分支 / HEAD | 工作区状态 | 定位 |
|---|---|---|---|---|
| 已训练并用于真机的无语言输出 π0.5 | `/home/tyler/lerobot` | `main` / `5aa74557f84c54d4b458f8b9643c5aa2982acfed` | 有 4 个未提交文件 | **稳定基线，只做动作 flow matching** |
| FineART 语言实验 | `/home/tyler/lerobot-fineart` | `codex/fineart-pi05` / `bedee50c` | clean，较 `origin/main` ahead 3 | LeRobot 0.7.1 + FineART语言/FSDP迁移 |

`/home/tyler/lerobot` 的 4 个本地修改是：

- `src/lerobot/distributed/checkpoint.py`
- `src/lerobot/policies/pi05/__init__.py`
- `src/lerobot/policies/pi05/modeling_pi05.py`
- `src/lerobot/scripts/lerobot_train.py`

这些修改以及项目中的 `patches/lerobot-pi05-fsdp2.patch` 构成现有 8×4090 动作基线的 FSDP2/DCP 适配。它们目前不是 `5aa74557` 的提交内容；`git blame` 将相关行显示为 `Not Committed Yet`。不要把“HEAD 是 `5aa74557`”误写成“纯上游 `5aa74557`”。准确说法应是：

> LeRobot `5aa74557` + 项目本地 FSDP2/JointDecoder/DCP 补丁。

FineART 的上游引入点为：

- PR：[`huggingface/lerobot#4184`](https://github.com/huggingface/lerobot/pull/4184)
- 合并提交：`11f9967b2a936aeccdff1a7c70ff206d81aa48b2`
- 标题：`feat: add FineART-VLA policy built on pi0.5 (#4184)`
- 当前 FineART HEAD `d490e472` 包含该提交（`git merge-base --is-ancestor 11f9967 HEAD` 返回成功）。

特别说明：在上游所有可见历史中，`git log --all -S'JointDecoderLayerPair'` 没有找到提交。**因此不能声称 `JointDecoderLayerPair` 来自 FineART PR #4184。** 本项目是在动作基线中为解决 FSDP2 包装问题而加入它；后续若迁入 FineART，必须形成独立、可审查的迁移提交。

本轮迁移已形成三个独立提交：

1. `3b675326 refactor(pi05): add FSDP-visible joint decoder pairs`
2. `246fcd9e fix(fineart): stream legacy checkpoints into BF16 models`
3. `bedee50c test(pi05): verify canonical language-head gradients`

这些提交只存在于 FineART worktree；没有写入或清理 `/home/tyler/lerobot` 的动作基线脏工作区。

## 2. 为什么需要 JointDecoderLayerPair

### 2.1 π0.5 的联合 decoder 不是普通的逐层调用

π0.5 同时维护两个 decoder 流：

1. PaliGemma/VLM prefix 流；
2. Gemma action-expert suffix 流。

每个深度位置都会取一层 PaliGemma 和一层 action expert，`compute_layer_complete()` 手工完成：

- 两支分别 LayerNorm、Q/K/V 投影；
- 把两支 token 沿序列维拼接后做联合 attention；
- 再按 prefix/suffix 长度切回两支；
- 各自执行输出投影、残差、MLP 和第二次残差。

原实现的循环大致是：

```python
for layers in zip(paligemma_layers, gemma_expert_layers, strict=True):
    inputs_embeds = compute_layer_complete(..., layers=layers, ...)
```

这里调用的是自由函数，而不是被 FSDP2 包装层模块自身的 `forward()`。

### 2.2 FSDP2 失败的根因

FSDP2/fully_shard 依赖被包装模块的 pre-forward hook，在真正读取参数之前 all-gather DTensor 分片。原循环虽然能找到两侧 decoder layer，却直接读取其子模块参数；被包装 decoder layer 的 `forward()` 没有被调用，hook 也就不会触发。

已观察到的首个错误是：

```text
RuntimeError: aten.mul.Tensor got mixed torch.Tensor and DTensor
```

出错位置是 `PiGemmaRMSNorm.forward()`：普通 activation Tensor 遇到了仍处于分片状态的 DTensor 参数。这不是 flow matching 数学本身的问题，而是“FSDP 包装边界”和“实际参数使用边界”不一致。

### 2.3 Pair 模块如何修复边界

本地补丁把同一深度的两层放进一个真实模块：

```python
class JointDecoderLayerPair(nn.Module):
    def __init__(self, paligemma_layer, expert_layer):
        self.paligemma_layer = paligemma_layer
        self.expert_layer = expert_layer

    def forward(self, inputs_embeds, attention_mask, position_ids, adarms_cond, rotary_emb):
        return compute_layer_complete(
            ...,
            layers=(self.paligemma_layer, self.expert_layer),
            ...,
        )
```

训练时循环改为调用 `joint_layer(...)`。FSDP2 包装 `JointDecoderLayerPair` 后，pre-forward hook 会在 `compute_layer_complete()` 使用这一对层的参数前执行。一个 pair 同时拥有两侧参数，也符合 π0.5 联合 attention 的真实计算单元。

`PI05Policy._fsdp_wrap_modules` 同时声明：

```python
["JointDecoderLayerPair", "SiglipEncoderLayer"]
```

前者分片联合 decoder，后者分片视觉编码器。根模块单独包装不足以证明 24 GB 卡可运行，因此不作为替代方案。

## 3. 模块树与参数键为什么改变

### 3.1 唯一参数所有者

旧模块树分别注册：

```text
paligemma.model.language_model.layers.N.*
gemma_expert.model.layers.N.*
```

新模块树把参数唯一注册到：

```text
joint_layers.N.paligemma_layer.*
joint_layers.N.expert_layer.*
```

`_JointLayerView` 只为 Transformers 的单支 prefix/suffix 路径提供可迭代、可切片视图。它故意不注册/枚举参数，避免同一个 Parameter 在多个模块路径下拥有两个 FQN。也就是说：

- 联合训练路径：通过 `joint_layers` 调用真实 pair；
- 单独 prefix 推理：仍可遍历 PaliGemma 的 `model.layers` 视图；
- 单独 expert 推理：仍可遍历 expert 的 `model.layers` 视图；
- state dict/FSDP/optimizer：只认 `joint_layers` 下的唯一所有者。

### 3.2 权重键映射

下表中的键省略最外层可能存在的 `model.` 前缀；OpenPI 原始权重加载后还会由 LeRobot loader 加上该前缀。

| 旧键 / OpenPI兼容键 | Pair 模块下的新键 | 说明 |
|---|---|---|
| `paligemma_with_expert.paligemma.model.language_model.layers.{N}.{rest}` | `paligemma_with_expert.joint_layers.{N}.paligemma_layer.{rest}` | VLM decoder 第 N 层 |
| `paligemma_with_expert.gemma_expert.model.layers.{N}.{rest}` | `paligemma_with_expert.joint_layers.{N}.expert_layer.{rest}` | action expert 第 N 层 |
| `paligemma_with_expert.paligemma.lm_head.weight` | `paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight` | 基线中把共享输出头归一到唯一 embedding 所有者 |

现有 `_fix_pytorch_state_dict_keys()` 在加载旧权重时完成前两类映射。对 `lm_head.weight`，基线补丁复制到 canonical `embed_tokens.weight` 后 `continue`，不再额外注册一份输出头参数。

**FineART 注意事项：** 上游 FineART 需要实际训练和调用 `lm_head`。本迁移选择让 `_SharedLinearView` 读取 canonical `embed_tokens.weight`，因此语言logits和文本CE仍会把梯度写入唯一embedding参数，而DCP只看到一个FQN。本机单元测试已验证 `lm_head.weight is embed_tokens.weight`，且语言头反向后canonical embedding梯度非零；多GPU optimizer/DCP round-trip仍需服务器验证。

本次 FineART 迁移遵循：

1. 只迁移 decoder pair 的 FSDP 可见 forward 边界；
2. 保留 FineART 的语言头计算与梯度语义，但统一到唯一参数所有者；
3. 本机验证参数identity和梯度，多GPU继续测试DCP保存恢复；
4. 不用动作基线的“该 head 不参与 flow loss”假设解释 FineART。

## 4. Forward 等价性：能说什么，不能说什么

对动作基线补丁，Pair 的 `forward()` 仍调用同一个 `compute_layer_complete()`，输入次序、两层对象、attention mask、position IDs、AdaRMS 条件和 rotary embedding 均保持不变。非 FSDP、关闭额外随机性的条件下，设计目标是结构重包装而非数学改写。

但必须区分三层结论：

- **代码级等价意图：已确认。** Pair 只是把自由函数调用包到真实 `nn.Module.forward()`。
- **动作基线分布式可用性：已验证。** 8 GPU 两步训练、DCP 保存、严格权重加载、恢复后再训练一步已有日志记录。
- **FineART 数值等价性：尚未验证。** FineART PR #4184 扩展了 `compute_layer_complete()`，加入 knowledge insulation、prefix no-grad、可替换 attention/norm backend、FP32 joint attention 等 hook。迁移后的 Pair 必须完整转发这些关键字；遗漏任何一个都可能改变梯度或数值。

因此 FineART 的 Pair 不能只复制基线的五参数签名。它至少需要覆盖当前上游联合层接口：

```text
fp32_attention
knowledge_insulation
suppress_prefix_grads
attention_fn
norm_backend
```

具体实现方式可以是 Pair 保存这些策略，或 `forward()` 显式接收并原样传递；在验证完成前本文不指定哪一种为最终方案。

## 5. DCP 优化器恢复与共享权重 alias

### 5.1 两类不同问题

现有补丁处理了两个容易混淆的问题：

1. **稀疏 Adam 状态**：Adam 的状态按第一次获得梯度时懒创建；DCP/FSDP2 的加载模板可能比 checkpoint 中实际保存的状态更“密”，导致缺键。
2. **共享权重 FQN 不一致**：PaliGemma 的 `lm_head.weight` 和 `embed_tokens.weight` 可能是同一 Parameter 的别名。FSDP2 转为 DTensor 后，保存和恢复阶段若选择了不同 FQN，优化器状态会对不上。

`_load_sparse_fsdp2_optimizer()` 读取 DCP metadata，只为 checkpoint 实际存在的 Adam 状态保留模板，同时严格拒绝 checkpoint 中模型不认识的状态名；加载后恢复当前 optimizer parameter-group 成员。这解决第一类问题。

动作基线用 `_SharedLinearView` 让 `lm_head` 读取 canonical embedding 权重但不注册第二个参数 FQN，从模块边界消除第二类 alias。该设计在动作基线合理，因为普通 π0.5 只用语言 embedding 条件化 flow action，未训练文本 CE。

### 5.2 为什么 FineART 必须重新验证

FineART 确实计算文本 CE 并自回归调用 `lm_head`，且配置支持语言头专用学习率。是否保留共享、拆成两个参数，直接影响：

- 文本 loss 的梯度落到哪个 Parameter；
- `get_optim_params()` 的语言头分组；
- DCP metadata 的 FQN；
- 从 `lerobot/pi05_base`、动作基线 checkpoint、FineART native checkpoint 三种来源加载时的 strict key 集；
- 导出后的自回归生成结果。

所以 FineART 迁移必须先打印并断言 parameter identity/FQN，再做 DCP round-trip；不能把动作基线已通过的 alias 测试自动视为 FineART 已通过。

## 6. 文件归属边界

### 6.1 继续只属于无语言动作基线

以下内容目前只属于 `/home/tyler/lerobot`：

- `JointDecoderLayerPair`、`_JointLayerView`、`_SharedLinearView` 的现有实现；
- stock `PI05Policy._fsdp_wrap_modules` 的本地声明；
- PI05 FSDP2 activation-checkpointing 切换；
- serialized pretrained load；
- `_load_sparse_fsdp2_optimizer()`；
- 项目补丁 `patches/lerobot-pi05-fsdp2.patch`；
- 已训练的 5k/20k/30k **动作 checkpoint**。

这些 checkpoint 不应改名为 FineART，也不能因为内部存在 PaliGemma/lm_head 就宣称可输出子任务语言。

### 6.2 已属于 FineART 上游

以下由 PR #4184 引入并已存在 `/home/tyler/lerobot-fineart`：

- `src/lerobot/policies/fineart_vla/`
- `docs/source/fineart_vla.mdx`
- `docs/source/policy_fineart_vla_README.md`
- `src/lerobot/configs/recipes/subtask_joint.yaml`
- FineART 配置、processor、text/FAST/flow loss、AR language generation；
- stock PI05 中供 FineART 子类使用、默认保持普通 PI05 行为的 hooks；
- FineART tests 和依赖 extras。

### 6.3 当前迁移提交与最终归属

`codex/fineart-pi05` 已将迁移拆成三个可审查提交。范围只包含：

- 为上游 `PaliGemmaWithExpertModel` 增加通用 pair 包装边界；
- stock PI05/FineART 各自准确的 FSDP wrap 声明；
- 必要的 legacy/native state-dict 映射；
- FSDP2 + FineART checkpoint/optimizer 回归测试；
- 本文或对应上游文档更新。

不要把 `/home/tyler/lerobot` 的脏工作区直接 merge、复制整个文件或提交到 FineART 分支。应按逻辑小块移植，保留上游 0.7.1 对 `compute_layer_complete()` 和 FineART loader 的变化。

## 7. 已验证事实与待验证项目

### 7.1 动作基线已经验证

证据记录于 `PI05_8GPU_SMOKE_STATUS_20261104.md`：

- 8×RTX 4090、全参数、BF16、FSDP2；
- 两步 smoke run 完成，loss 为 0.188、0.138；
- 峰值每卡显存记录为 9.30 GiB、12.33 GiB；
- DCP model/optimizer 和 gathered safetensors 均保存；
- `000002/pretrained_model` strict reload；
- 两 GPU sparse optimizer save/resume 回归通过；
- 八 GPU 从 `000002` 恢复，数据从 sample 16 继续并完成 step 3；
- 恢复步 loss 0.120、gradient norm 2.189、LR `2.5e-06`。

这些是**现有动作基线补丁**的验证，不是 FineART 的验证。

### 7.2 FineART 迁移必须完成的验证清单

- [x] 记录迁移前后精确 commit、diff 和所有未提交文件。
- [ ] CPU 构造 stock PI05 与 FineART，不下载/加载大权重也能完成模块树检查。
- [x] 断言每个 decoder Parameter 只有一个注册 FQN。
- [x] 断言 pair 数量等于 PaliGemma 与 expert decoder 深度，且两侧深度一致。
- [ ] 对 OpenPI `pi05_base` 做 strict key conversion/load；记录 missing/unexpected keys 为零或逐项解释。
- [x] 对现有 30k 动作 checkpoint 做只读strict流式加载；812/812键匹配，原权重未改，且它仍不是语言checkpoint。
- [ ] stock PI05 在同输入、同 noise、eval 模式下比较迁移前后 action tensor（max/mean abs error）。
- [ ] FineART 在关闭 text/FAST/KI 扩展时，与 stock PI05 做 action parity。
- [x] 验证共享lm_head反向会更新canonical embedding；完整FineART loss与多GPU optimizer group仍待训练smoke。
- [x] AR接口在真实30k动作权重上完成4-token探针；由于无子任务监督，token不具有语义可信度。保存/恢复token一致性待语言checkpoint。
- [ ] 单 GPU forward/backward；检查 finite loss/grad。
- [ ] 两 GPU FSDP2 两步 smoke；检查参数确实按 pair 分片，而非 root-only fallback。
- [ ] DCP model + optimizer 保存，恢复后至少再训练一步。
- [ ] 检查 DCP metadata 中 `lm_head`/`embed_tokens` FQN，并验证 parameter identity 符合设计。
- [ ] 导出标准 `pretrained_model`，新进程 strict reload。
- [ ] 8×4090 短训练，记录峰值显存、loss、grad norm、文本 loss、flow loss。
- [ ] 语言与动作离线评估通过后，才讨论真机；本文阶段禁止真机运行。

## 8. 安全的查看、运行与回滚命令

### 8.1 只读确认身份

```bash
git -C /home/tyler/lerobot status --short --branch
git -C /home/tyler/lerobot rev-parse HEAD
git -C /home/tyler/lerobot diff --stat

git -C /home/tyler/lerobot-fineart status --short --branch
git -C /home/tyler/lerobot-fineart rev-parse HEAD
git -C /home/tyler/lerobot-fineart merge-base --is-ancestor 11f9967 HEAD
```

### 8.2 明确选择哪套代码

无语言动作基线（现有推理/复现）：

```bash
cd /home/tyler/lerobot
git status --short --branch
```

FineART 研发（语言实验）：

```bash
cd /home/tyler/lerobot-fineart
git status --short --branch
git branch --show-current
```

运行任何 Python 前应打印：

```bash
python -c 'import lerobot; print(lerobot.__file__)'
```

路径必须与预期 worktree 环境一致。建议两个环境分别命名，并为训练输出使用完全不同的根目录，例如：

```text
/opt/data/private/so101_pi05_training_outputs/       # 现有动作基线
/opt/data/private/so101_fineart_language_outputs/    # FineART，仅将来使用
```

### 8.3 建议的 Git 提交流程

在 FineART worktree 中迁移时：

```bash
git -C /home/tyler/lerobot-fineart switch codex/fineart-pi05
git -C /home/tyler/lerobot-fineart status --short
git -C /home/tyler/lerobot-fineart diff --check
```

建议至少拆成三个提交：

1. `refactor(pi05): add FSDP-visible joint decoder pair`
2. `fix(checkpoint): make FineART FSDP2 state restore alias-safe`
3. `test(fineart): cover FSDP2 save-resume and language head`

不要使用会抹掉基线未提交改动的 `git reset --hard`、`git checkout -- .` 或 `git clean -fd`。

### 8.4 回滚原则

- FineART 每一步先提交，再用 `git revert <commit>` 做可审计回滚。
- 不在 `/home/tyler/lerobot` 上做 FineART 实验。
- 不删除已有 5k/20k/30k checkpoint，不原地转换。
- 若迁移 smoke 失败，停止 FineART 分支实验即可；稳定动作基线 worktree 和权重不受影响。
- 若需要临时比较某个提交，新增 worktree，而不是切换或清洗现有基线。

示例：

```bash
git -C /home/tyler/lerobot-fineart revert <fineart-migration-commit>
```

## 9. 主要风险

1. **把动作权重误标为语言权重。** 现有 30k checkpoint 没有 subtask 文本监督，不能输出可信的 semantic subtask。
2. **直接复制旧文件覆盖新上游。** 会丢失 PR #4184 的 KI、attention/norm backend、native loader、语言生成与 optimizer grouping。
3. **LM head alias 处理错误。** 可能训练到错误 Parameter、DCP 恢复失败，或文本生成在恢复后变化。
4. **FSDP hook 再次绕过。** 只改变模块树、不通过 pair 的 `forward()`，仍会出现 Tensor/DTensor 混用。
5. **activation checkpoint 边界不匹配。** 基线曾因内部 checkpoint 与 FSDP2 reshard/mixed precision 重算边界不同而需要切换到 FSDP2-aware activation checkpointing；FineART 也必须重新测。
6. **只测 flow、不测语言。** FineART 即便 action parity 通过，也可能 text loss、AR cache 或 tokenizer/recipe 错误。
7. **版本混用。** 基线 `5aa74557 + patch` 与 FineART 0.7.1 的配置、Transformers 版本和 checkpoint loader 不同，不能共享未锁定的环境。
8. **把上游 PR 测试当成本项目验证。** PR #4184 的测试证明其上游实现范围；不证明本地 Pair/FSDP2 迁移或 8×4090 已通过。

## 10. 本机验证结果（2026-11-08）

- 专项测试：`23 passed, 1 deselected`。被跳过项是官方FP32双大模型数值等价测试，本机12 GB无法容纳，不代表BF16失败。
- 真实30k动作checkpoint：strict流式加载成功，812/812张量全部映射；额外兼容 Transformers 5.22 将 `vision_tower.vision_model.*` 扁平为 `vision_tower.*` 的键变化。
- BF16 resident：7.731 GiB；动作前向峰值7.858 GiB；语言API峰值7.857 GiB；释放后0.009 GiB。
- 动作探针输出形状`[1, 50, 12]`且全部finite。
- `JointDecoderLayerPair`的pre-forward hook测试确认每一层pair实际被调用一次，不是只改模块树。
- 30k权重没有子任务文本监督；语言API生成的token仅证明路径可执行，不代表模型能可靠解释当前动作。

## 11. 当前结论

- `JointDecoderLayerPair` 解决的是 π0.5 联合 decoder 的 **FSDP2 all-gather 包装边界**，不是语言能力本身。
- 现有动作基线已经用该设计完成 8 GPU smoke、DCP 保存/恢复和正式训练；它必须保持可复现、不可与语言实验混淆。
- FineART PR #4184 已在独立 0.7.1 worktree 中提供语言监督和生成能力，但上游提交本身没有本项目的 `JointDecoderLayerPair`。
- Pair、低显存流式加载和语言头梯度测试已分别提交，FineART worktree当前clean。
- 截至本文快照，**本机BF16加载/动作/语言接口已验证；多GPU FSDP2、DCP optimizer round-trip和带子任务标注的语言训练尚未验证**，因此还不能开始正式语言训练。

