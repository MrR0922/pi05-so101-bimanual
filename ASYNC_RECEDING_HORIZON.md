# PI0.5 异步滚动时域推理

`real_pi05_async_receding_horizon.py` 是独立的新推理入口，不覆盖原来的
`real_pi05_continuous_chunks.py`。默认使用本机30000-step checkpoint、30 Hz控制、
50步动作块，以及已经核实的左右臂和三相机映射。

## 为什么这样做

原同步脚本先推理完整动作块，再完整执行50步，下一次视觉推理只能在动作块结束后开始。
异步版本由控制主线程持续执行当前轨迹，单独的后台worker提前计算下一条轨迹：

1. 控制线程每隔默认8步采集一次完整状态和三路图像。
2. 请求进入容量为1的latest-only队列。模型同一时刻最多执行一次推理；如果推理期间又产生多个
   请求，只保留最新的待处理请求。
3. 控制线程不等待模型，继续以30 Hz执行当前绝对关节目标。
4. 新50步chunk返回后，按“从观测采集到结果接收”的实际时间乘控制频率计算过时步数，跳过已经
   过时的动作。如果整个chunk都已经过期，则丢弃该结果并继续已有轨迹。不会通过提高控制频率来
   伪造时间对齐，也不改变模型内部动作维度。
5. 对齐后的新计划与当前旧计划未来部分在默认15步内做余弦融合。实际窗口受新旧轨迹剩余长度限制。融合的是绝对关节目标，窗口末端
   完全进入新计划。

首次推理同样需要延迟对齐：例如模型返回时观测已经过去约23个控制周期，就从chunk的第23步开始。
但启动时还没有旧模型轨迹，因此脚本会把实测`initial_state`重复成一条静止旧轨迹，再用同一个
`--blend-steps`余弦窗口进入首计划。这样不会把`action[offset]`作为第一条突变指令直接下发，窗口
末端仍会完整进入模型的绝对关节目标。

相机只能由控制主线程读取。后台worker只接收已经复制好的观测，不接触`VideoCapture`。单次相机
丢帧会有限重试；重试仍失败时丢弃本次规划请求，继续执行已有安全轨迹，而不是立刻异常退出。

## 默认运行参数

```bash
/home/tyler/anaconda3/envs/lerobot/bin/python \
  /home/tyler/Documents/ChatGPT/fyp/real_pi05_async_receding_horizon.py \
  --checkpoint /home/tyler/Documents/ChatGPT/fyp/checkpoints/pi05_so101_bimanual_step_030000 \
  --output /home/tyler/Documents/ChatGPT/fyp/runtime_checks/async_trial \
  --max-plans 50 \
  --control-hz 30 \
  --replan-steps 8 \
  --blend-steps 15
```

`--duration`默认为0，表示不用时间限制；可设置秒数作为额外停止条件。`--replan-steps`建议保持
8至10；`--blend-steps`当前默认15，可在10至15之间调整。更短的重规划间隔会增加观测复制和队列替换，更长的融合窗口会
更平滑但响应更慢。

## 安全边界

- 模型输出必须是有限的`(50, 12)`，保持左臂6维在前、右臂6维在后。
- 所有绝对目标裁剪到两臂校准范围。
- 初始计划、融合计划和实际逐步指令均检查45度最大跳变。
- 每个控制步检查实际反馈与上一目标的最大跟踪误差，默认15度/夹爪单位。
- 默认每15步读取温度；任一电机达到65°C立即停止。
- `SIGINT`、`SIGTERM`、窗口`q`/`Esc`和异常均进入`finally`关闭扭矩。
- 关闭后重新建立只读连接，逐个读取左右臂12个`Torque_Enable`；读取失败或任一非零时日志会诚实
  报告`torque_all_zero=False`，不会宣称已安全关闭。
- `SIGKILL`、主机断电、USB总线完全失效仍无法由Python保证关闭扭矩，真实测试必须有人在机械臂
  旁准备物理急停。

## 无硬件测试

`test_async_receding_horizon.py`不连接机械臂或相机，覆盖：

- 推理延迟到动作offset的换算；
- 余弦融合的连续性和窗口末端收敛；
- 首次启动融合显著减小第一步跳变，且默认跟踪误差阈值不会被计划本身立即触发；
- latest-only单槽队列覆盖行为；
- worker串行推理且只执行最新待处理请求。

运行：

```bash
/home/tyler/anaconda3/envs/lerobot/bin/python -m unittest -v test_async_receding_horizon.py
```
