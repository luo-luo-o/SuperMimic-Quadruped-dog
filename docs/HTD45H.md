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
