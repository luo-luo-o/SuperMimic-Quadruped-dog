# HTD-45H 训练与部署仿真对齐

两端启动前选择相同的环境变量。训练端在原有 dog 训练或评估命令前设置，ROS 端在容器内设置。默认保持原策略基线（`DOG_PROFILE=baseline`）。配置仅影响 mjlab 的 dog 执行器及 ROS MuJoCo 后端，单独读取 XML 的工具不会自动执行 Python 响应模型。

```bash
export DOG_PROFILE=servo
export DOG_DELAY_MS=100      # 单一总延迟（ms），训练默认 100 ms（0.1 s = 20 子步）；也支持区间如 50,100
```

| `DOG_PROFILE` | 行为 |
| --- | --- |
| `baseline` | 沿用原位置控制，忽略 `DOG_DELAY_MS` |
| `timing` | 仅注入单一总延迟（训练侧使用 mjlab 原生 `DelayBuffer` 与 `action_delay_substeps`） |
| `servo` | 总延迟后叠加量化、启动阈值、局部一阶响应（K、T）和目标变化速率上限 |

## 延迟与零点约定

- **单一总延迟**：不再拆分为推理/通信/舵机三段，统一使用 `DOG_DELAY_MS`（允许 `[0, 1000]` ms，单值或 `min,max` 区间，按 5 ms 物理子步向上取整）。默认训练值 `100 ms`（`0.1 s`，20 个物理子步）。训练侧由框架原生 `dr.action_delay_substeps` 与 `DelayBuffer`（`delay_hold_prob=1.0`）处理并写入世界模型 `xi`；ROS 仿真侧复用同款回填语义队列，单元测试确认两端在连续步进与局部复位下逐子步一致（误差 `< 1e-6`）。历史 445 ms 记录在 500 ms 指令时长下测得，保留为追溯字段，不作默认训练值。
- **双零点隔离**：URDF 与 MJCF 保持训练零点不动（髋无侧摆、大腿竖直、小腿膝轴至足端球心连线竖直向下）。实物跪姿零位（12 舵机 500 unit，大腿竖直、小腿**本体**水平朝前，对应 URDF 模型角 −74.5° / −1.30 rad）及方向符号全部由 `dog_controller.calibration` 换算。实机机械边界与安全限位沿用 [HTD-45H 标定文档](README.md) 保持待复核状态（CSV 空白 / JSON `null`）。
- **物理与执行器参数**：保留 CAD 刚体与默认位置执行器（`kp=40`、`kv=1`、力矩上限 `2.2 Nm`）。相对变化量按 `0.257142857°/unit` 量化，达到 `4 unit` 才更新，覆盖 `3 unit` 死区；以复位角为工作点采用 `K=0.70`、`T=0.10 s`，目标角速度限制 `333.33°/s`。暂未模拟上行反馈过期、回差、通信抖动或固件内部插值。策略动作历史仍保存原始输出。

## 同步与验证命令

训练仓库的 `src/supermimic/robots/htd45h.py` 为响应代码源，ROS 仓库 `docs/htd45h` 下的 `parameters.json` 和 `joints.csv` 为数据源。更新时同步到 `src/dog_controller/dog_controller/`、`src/dog_sim/dog_sim/` 与 `supermimic-quadruped/src/supermimic/robots/`。两仓库可独立运行。

```bash
python3 tests/check_training_alignment.py ../supermimic-quadruped
docker compose config --quiet
DOG_SIM_VIEWER=false ./docker/sim.sh --build bash
# 容器内
python3 -m unittest discover -s tests -v
python3 tests/ros_smoke.py
python3 tests/htd45h_probe.py
DOG_DELAY_MS=0 python3 tests/htd45h_probe.py
# 训练仓库 Python 环境内
python3 -m pytest tests/test_dog_port.py tests/test_htd45h.py -q
```

## 默认片段回归与验收记录

- **测试环境**：Windows + WSL2 Ubuntu，ROS 2 Humble Compose `sim` 容器，`dog-v2`，CPU ONNX Runtime；训练侧使用 WSL Python 3.12 及 `.venv/lib/python3.12/site-packages`。
- **通过项**：
  - 跨仓库对齐校验 `check_training_alignment.py` 通过（URDF、MJCF、`joints.csv`、`parameters.json`、`htd45h.py`）。
  - ROS 单元测试 13/13 通过（含标定偏置 −74.5°、URDF 纯 NumPy 运动学一致性、单一总延迟、实物关节接口、遥控航向保持）。
  - ROS 多节点冒烟测试 `ros_smoke.py` 通过：独立进程 `dog_policy` + `dog_sim` 在 `lockstep` 模式下完成播放、暂停、重播，101 帧关节轨迹与进程内 `Episode` **逐帧一致（`max_diff = 0.00e+00`）**；验证 `/cmd_vel -> dog_policy -> /joint_commands -> dog_sim` 遥控链路及 `free_run` 模式。
  - 训练侧 `pytest` 13/13 通过（`test_dog_port.py` 11 项 + `test_htd45h.py` 2 项，覆盖原生 `DelayBuffer + Servo` 与 ROS 响应逐子步对齐）。
- **未验证项**：完整 GPU 强化学习重训、全动作库回归、实机舵机协议与安全限位闭环测试。

默认片段（100 帧）在 `dog-v2` 下的关节跟踪 RMSE（相对下一参考帧，末帧重复）与独立 CPU 推理计时（预热 100 次、统计 2000 次，本次 P50/P95/P99 为 1.144 / 1.819 / 3.070 ms）：

| 注入总延迟 | `baseline`（rad） | `timing`（rad） | `servo`（rad） | 完成帧数 |
| --- | ---: | ---: | ---: | ---: |
| 0 ms（0 子步） | 0.056778 | 0.056778 | 0.147975 | 100/100 |
| 100 ms（20 子步，默认训练值） | 0.056778 | 0.123930 | 0.172672 | 100/100 |

### 资产 SHA-256

```text
ef7b0e3c3c6500ffe3bc3707caf3122a9068dd0e879f24dbb0090d4c9f2fbd9f  src/dog_controller/model/dog/dog.urdf
925ff6cd6e7a75cb45fd369c45f970ef687056976c13fe598303b1a68e4bb1ed  src/dog_sim/model/dog.xml
416db9c22b7df22ee0579455df71cbdbe457f261824343aaa57d816c6797f90a  ../supermimic-quadruped/src/supermimic/robots/assets/dog/dog.xml
911a0ef53585a138ecb63308061f9eb591076310809af21910380ed4d1e2f42e  policies/deploy/dog-v2/policy.onnx
001a26d9f1e8a19c536f2893a7867d43f94aeee2e5f32843d4b2d741764ea1b1  motions/dog/ai4a_D1_ex03_KAN02_012_s20.npz
8ab7f4c8b189499c7805ab55dcef838dfd4c24be4d46bd5670fbd5909b5e01b3  docs/htd45h/parameters.json
fea16b4b59b302329047f5bcd6bec9145384fadb5f409ee3fbb7fb9992149524  docs/htd45h/joints.csv
```

## 2026-12-29 · 物理时钟与世界模型对照

训练仓库从 `4f9e1e7` 分支。只改变 dog 的 servo 执行链及显式启用的 WM 训练路径。保持 actor 的 420 维历史、340 维目标与 12 维动作，动作历史和变化惩罚仍取干净输出。沿用 5 ms 物理步、20 ms 策略周期、8 步监督窗口和 32 步想象。

* **B0**（`a08b48b`）：参考初态最后一次 reset 后绑定回合延迟。mjlab 复位时全批刷新 ctrl，只返回当前响应或复位关节角。首次物理步才用首令回填。无前序指令时属于冷启动，不能代表实机已站稳的保持指令。时钟依赖锁定版 mjlab 的 `_sim_step_counter`，升级时复测。
* **B1**：拟合时输入 `(mean(ctrl[0:4]) - HOME) / 0.25`。回放保存每控制步前的工作点、已接受位移、输出、有效标记及四子步 ctrl。180–220 ms 最多回查 11 条带噪命令，扣除编码器偏置，按每行延迟在物理子步索引。预测从窗口起点重建，只使用历史与逐步给出的动作。量化使用直通梯度，阈值反传采用平滑门控，前向保留硬阈值、限速和一阶响应。8192 × 1000 行的额外 84 个 FP32 与两个布尔标记约占 2.58 GiB，未含反传缓存。
* **开关**：`DOG_PROFILE=servo DOG_DELAY_MS=180,220`，另设 `DOG_WM_INPUT=raw`（默认，B0）或 `DOG_WM_INPUT=servo`（B1，需启用域随机化）。Colab 同名参数为 `--dog-profile servo --dog-delay-ms 180,220 --dog-wm-input servo`，队列字段为 `dog_wm_input`。对照各用独立新 run_name，从零训练。缺少 wm_input 的旧检查点按 raw 处理，跨模式续训会被拒绝。

### 复现与范围

本机 WSL，RTX 4070 Laptop 8 GiB，Python 3.12.3，PyTorch 2.14.1+cu130，mjlab 1.6.0，MuJoCo 3.16.0，Warp 1.18.0。使用已有依赖。

```bash
export PYTHONPATH=src:$PWD/.venv/lib/python3.12/site-packages OMP_NUM_THREADS=2
python3 -m pytest tests/test_servo_transition.py tests/test_delay_clock.py tests/test_htd45h.py tests/test_dog_port.py tests/test_imagination.py tests/test_world_model.py -q -rs
python3 -u scripts/probe_servo_wm.py
```

两环境旧路径与 B0 的本地对照使用第一条 idle 片段，关闭初态与动作噪声，第二行每步超时。100 个控制步，旧路径含首次复位共 501 次响应推进，首目标全零；B0 共 400 次，复位推进 0 次。另用单环境参考核对每 1、3、7 步的邻行复位，覆盖延迟 36、40、44 子步。混合延迟测试逐一验证 36–44 子步的硬前向和脉冲梯度。

短拟合脚本使用 train 中 idle、walk 各一段，固定种子 0，32 个环境从片首起步，关闭初态扰动，保留带噪随机下发和域随机化，禁用根姿态终止以检查长窗口。每组同初始化、同一批次做 64 次更新，batch 128。最后 8 个环境独立留作开环验证，连续预跑至少 11 帧后取 128 个窗口，另取冷启动窗口核验控制重建。仅作诊断，无独立动作泛化结论。接触指标按足端球底距地面不超过 1 mm 判断，未测力。完整结果写入 `out/servo_probe/metrics.json`。

资产 SHA-256 如下。

```text
b5349fb4595c0f784a3d019dfa82a499136b1f9b8c8fbbcd6f9e7266b9522e00  ai4a_D1_001_KAN01_001_s0.npz
3ffd07195170ea29f3ee19f4406749cde854093ad0accb3ecab4297297c34d38  ai4a_D1_004_KAN01_001_s0.npz
416db9c22b7df22ee0579455df71cbdbe457f261824343aaa57d816c6797f90a  dog.xml
8ab7f4c8b189499c7805ab55dcef838dfd4c24be4d46bd5670fbd5909b5e01b3  htd45h_parameters.json
```

### 短回放结果

对照各列均按 B0 / B1 排列，数值越小越好。每一行是相同验证窗口对应时刻的误差。

| 步 | NSE | 偏航绝对误差 rad | 根线速度误差 m/s | 足端几何接触不一致率 |
|---:|---:|---:|---:|---:|
| 1 | 0.00668 / 0.00685 | 0.00153 / 0.00151 | 0.03423 / 0.03519 | 2.15% / 2.54% |
| 4 | 0.04283 / 0.04541 | 0.00864 / 0.00835 | 0.07765 / 0.08003 | 20.51% / 25.78% |
| 8 | 0.09876 / 0.11382 | 0.01561 / 0.01381 | 0.07891 / 0.08709 | 43.55% / 48.63% |
| 12 | 0.15390 / 0.18847 | 0.01859 / 0.01660 | 0.07395 / 0.08020 | 49.22% / 53.71% |
| 16 | 0.21666 / 0.27921 | 0.02163 / 0.01879 | 0.06733 / 0.07224 | 51.37% / 56.45% |
| 24 | 0.40540 / 0.55930 | 0.03180 / 0.02556 | 0.07862 / 0.08325 | 55.86% / 56.64% |
| 32 | 0.65225 / 0.93466 | 0.03540 / 0.02965 | 0.06862 / 0.07652 | 56.05% / 56.25% |

100 次邻行复位的实际延迟与回放首行标注全部一致。首帧及连续窗口各 128 个，32 步逐子步重建最大误差 0 rad。B1 完成一次 H32 策略与价值网络更新，短测峰值预留显存 0.543 GiB。21 项测试通过，缺 LAFAN1 数据跳过 2 项。执行器转移额外通过 AOT eager 整图前向和梯度对照，短拟合本身关闭编译。

B1 第 32 步偏航误差降低约 16.2%，但 NSE 增加约 43.3%，速度误差也上升。暂保留 B0 为默认。该小样本没有证明 B1 改善闭环漂移或跌倒率。尚未验证全规模编译训练、同预算策略对照、62 条 holdout、实机保持启动或实机闭环。部署权重未变。
