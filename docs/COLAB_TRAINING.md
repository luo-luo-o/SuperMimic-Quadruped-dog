# Google Colab 云端训练流程规范（`dog` 模型）

本规范定义了在 **Google Colab** 上训练 `SuperMimic-Quadruped-dog`（`robot=dog`）的标准目录、显卡预设、断点续训、评测验收以及回流到 `dog-ros` 部署的完整操作流程。

## 1. 仓库分工与资产边界

| 位置 | 职责 | 资产流向 |
| --- | --- | --- |
| `SuperMimic-Quadruped-dog`（本仓库，`dog/my-dog` 分支） | 动作重定向、完整动作库、Colab GPU 训练与全量/留出评测 | 本地打包 `dog_npz.tar` 上传至私有 GitHub Release 或 Google Drive；Colab 拉取代码训练 |
| 私有 GitHub Release（`luo-luo-o/dog-colab-artifacts`，推荐免 OAuth）或 Google Drive（`MyDrive/supermimic/`） | 持久化存放数据包、训练日志、Checkpoint 与评测 JSON | Colab 通过 Secret Token（免 OAuth 全自动）或 Drive 挂载读取并回传 |
| `dog-ros`（ROS 2 Humble 部署仓） | ONNX 导出验证、MuJoCo CPU 仿真、键盘遥控与实物控制接口 | 本地拉回 `ckpt_latest.pt`，导出 `policy.onnx` 并复跑回归 |

**硬性约束**：
- 训练期间**不改动** `dog` 的 12 关节名称、轴向、顺序及角度单位（详见 `src/supermimic/robots/dog.py` 与 `dog-ros` 的 `AGENTS.md`）。
- 仅将最终验收通过的 ONNX 策略与清单同步到 `dog-ros`，不把完整动作库或 180 MB+ 的 PyTorch Checkpoint 提交进 `dog-ros`。

---

## 2. Google Drive 标准目录规范

在 Google Drive 根目录建立固定目录 `MyDrive/supermimic/`（Colab 挂载路径 `/content/drive/MyDrive/supermimic`）：

```text
MyDrive/supermimic/
├── dog_npz.tar                         # 本地打包的 dog 动作库（462 条 .npz + manifest.csv 等，排除 preview/）
├── dog_npz.tar.sha256                  # SHA-256 校验文件（训练脚本开机自动校验）
├── supermimic_dog_colab_train.ipynb    # 标准一键训练 Notebook（从 scripts/colab/ 上传）
├── warp_cache/                         # WARP_CACHE_PATH 持久化目录（避免重编译 Warp 内核）
└── logs/
    └── <run_name>/
        ├── config.json                 # 训练完整配置
        ├── ckpt_latest.pt              # 最新完整 Checkpoint（~182 MB，支持 --resume）
        ├── ckpt_0002000.pt ...         # 按 checkpoint_interval 保存的历史快照
        ├── train_colab.log             # 实时流式落盘的完整终端日志
        ├── colab_run_meta.json         # 自动记录的提交哈希、GPU、数据与权重 SHA-256
        ├── benchmark_ckpt_latest_holdout.json  # 留出集评测明细
        └── tb/                         # TensorBoard 事件文件
```

当前已上传基线数据信息（2026-12-27 实测核对）：
- 归档文件：`dog_npz.tar`（`94,849,536` 字节，约 `90.46 MB`）
- 校验摘要：`f9f32e52c7bc02c6ebb5bdae0c8cc1efaedb90a332d248ce711cd05f07ad874d`
- 内容统计：466 个文件（462 条 `.npz` + `manifest.csv` / `clips.yaml` / `feasibility.json` / `report.md`）

### 免 Google OAuth 全自动模式（私有 GitHub Release + Colab Secrets，推荐过夜/定时任务）

当需要全自动定时检测并过夜训练、避免每次新建 Colab 运行时弹出 Google Drive OAuth 授权确认窗时，使用 `--storage github`：

- 私有仓库：`luo-luo-o/dog-colab-artifacts`（`private=true`）
- 数据集与脚本 Release：`dataset-dog-v1`（含 `dog_npz.tar`、`dog_npz.tar.sha256`、`run_colab_train.py`、`supermimic_dog_colab_train.ipynb`）
- 每次训练产物 Release：`run-<run_name>`（训练期间每 2,000 步后台自动同步 `ckpt_*.pt`、`ckpt_latest.pt` 与 `train_colab.log`，结束时同步最终权重与 `colab_run_meta.json`，下次同名重跑自动拉取 `ckpt_latest.pt` 续训）
- 凭据配置：在 GitHub 创建单仓 Fine-grained PAT（仅授权 `luo-luo-o/dog-colab-artifacts` 的 `Contents: Read and write`），一次性粘贴到 Colab 左侧栏 **Secret（钥匙图标）**，名称填 `DOG_ARTIFACT_GH_TOKEN`，打开「笔记本访问权限」。脚本通过环境变量读取 Token，**不在命令行、日志或元数据中打印 Token**。
- 配套无人值守 Agent 巡检、抢卡、队列续训与收尾提示词模板见：[COLAB_AGENT_PROMPT.md](COLAB_AGENT_PROMPT.md)。

---

## 3. 显卡选型与超参预设

`scripts/colab/run_colab_train.py` 内置了以下预设（默认 `--preset auto` 根据 `nvidia-smi` 自动选择）：

| 预设名 | 适用显卡（显存） | `num_envs` | `wm_batch` | `policy_batch` | `--tf32` | 定位与建议 |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| `h100` | H100 (80 GiB) | 20480 | 10240 | 20480 | 开 | 官方满配（~72 GiB），适合一次性跑满 50k 步 |
| `a100-80g` | A100 (80 GiB) | 20480 | 10240 | 20480 | 开 | 官方满配，适合完整训练 |
| `a100-40g` | A100 (40 GiB) | 8192 | 4096 | 8192 | 开 | 完整训练高性价比档位 |
| `g4` | Colab G4 GPU | 8192 | 4096 | 8192 | 开 | 中高并行完整训练 |
| `l4` | L4 (24 GiB) | 4096 | 4096 | 4096 | 开 | 中规模试训、超参探索、Planner 训练 |
| `t4-smoke` | T4 (15 GiB) | 1024 | 1024 | 1024 | 关 | **仅限短步数冒烟测试（≤ 1000 步）** |

> **重要保护规则**：Colab 在 L4 等热门卡缺货时会自动回退到 T4（页面左下角提示「所选的 GPU 类型不可用。您现在已连接到 T4」）。T4 无 TF32，实测 `1024` 环境下稳态仅 **`1.1 it/s`**（跑满 5 万步需约 12.6 小时）。因此 `run_colab_train.py` 默认拦截在 T4 上运行超过 `1000` 步的任务；确需放行必须显式传入 `--allow-t4-long-run`。

### 实测基线（2026-12-27，Colab Pro）
- **宿主机环境**：NVIDIA Driver `580.82.07`（支持 CUDA `13.0`），可直接零修改运行 `uv sync --frozen`（耗时 **34 秒**），加载 `torch 2.14.1+cu130`、`warp-lang 1.18.0`、`mujoco 3.16.0`、`mujoco-warp 3.16.0`、`mjlab 1.6.0`。
- **回退节点 T4 高 RAM 实测**（`num_envs=1024`，`batch=1024`）：
  - 首次 Warp JIT 编译约 2.5 分钟；命中缓存后重载每模块仅 `0.5 ~ 1.7 ms`；
  - 稳态吞吐 `1.1 it/s`，峰值显存 `4.0 GiB`；
  - 150 步训练 → `--resume` 续训至 200 步 → 62 条 `holdout` 评测全通（`failed 0`，`mean norm return 0.5231`）。

---

## 4. 标准操作流程（SOP）

### 步骤 1：本地打包与校验动作库（仅在动作库更新时执行）

在本地训练仓库根目录执行：

```bash
python scripts/colab/pack_dog_dataset.py --robot dog
```

脚本会在 `out/colab/` 生成：
- `out/colab/dog_npz.tar`
- `out/colab/dog_npz.tar.sha256`

如仅需复核已有压缩包完整性：

```bash
python scripts/colab/pack_dog_dataset.py --robot dog --verify-only
```

### 步骤 2：上传最新数据与 Notebook 到 Google Drive

将以下文件上传（或覆盖）到 `MyDrive/supermimic/`：
- `out/colab/dog_npz.tar`
- `out/colab/dog_npz.tar.sha256`
- `scripts/colab/supermimic_dog_colab_train.ipynb`（更新 Notebook 模板后可用 `python scripts/colab/build_notebook.py` 重新生成）

### 步骤 3：打开 Notebook 并选择 GPU 运行时

1. 在 Google Drive 中用 **Google Colaboratory** 打开 `MyDrive/supermimic/supermimic_dog_colab_train.ipynb`。
2. 点击 **代码执行程序 → 更改运行时类型**，选择目标显卡（L4 / A100 / H100 / G4），点击保存。
3. 运行 **Cell 1**，确认 `nvidia-smi` 输出的实际 GPU 型号符合预期（注意检查是否被回退为 T4），并完成 Google Drive 授权挂载。
4. 运行 **Cell 2**，自动克隆/更新 `dog/my-dog` 分支并安装依赖（驱动 ≥ CUDA 13 走 `uv sync --frozen`，否则自动回退到对应的 `cu12x` 栈），同时打印核心库版本校验结果。

### 步骤 4：分段训练与断连自动续训

在 **Cell 3** 中设置实验名与步数后运行：
- 建议命名规范：`dog_<gpu>_<date>_<tag>`（例如 `dog_a100_20261227_v3`）。
- 推荐分段参数：`--max-hours 3.5`、`--checkpoint-interval 2000`。
- **断连或超时后恢复**：重新连接新运行时，依次重跑 Cell 1 → Cell 2 → Cell 3（**保持 `RUN_NAME` 不变**）。`run_colab_train.py` 会自动检测 Drive 中的 `logs/<RUN_NAME>/ckpt_latest.pt` 并附加 `--resume`，同时复用 Drive 中的 `warp_cache/` 跳过 Warp 编译。
- **注意事项**：Replay Buffer 不写入 Checkpoint，每次 `--resume` 需重新经过 `warmup_iterations=40` 填充缓冲区；因此单段尽量持续 2~4 小时，避免过于频繁地重启。

### 步骤 5：评测、记录与立即释放算力

1. 训练完成后（或通过 **Cell 4** 单独运行 `--eval-only`），核对：
   - `holdout` 失败数（`failed` 应为 `0`）、`mean norm return`、`step-weighted` 及漂移指标；
   - `MyDrive/supermimic/logs/<RUN_NAME>/colab_run_meta.json` 中的 `source_revision`、`dataset.archive_sha256` 与 `checkpoint_sha256`。
2. **必须执行**：点击 Colab 右上角连接菜单 → **「断开连接并删除运行时」**，确认资源面板无活动会话，避免空闲持续扣除计算单元。

---

## 5. 回流到 `dog-ros` 导出 ONNX 与回归验收

1. 从 Google Drive 下载目标运行目录中的 `ckpt_latest.pt`（及 `colab_run_meta.json`、`benchmark_ckpt_latest_holdout.json`）到本地训练仓库的 `logs/<RUN_NAME>/`。
2. 在本地使用 `dog-ros` 的导出脚本验证并导出 ONNX（请先确认 `dog-ros` 中目标策略版本号，避免覆盖现役版本）：

```bash
python tools/export_initial_policy.py /path/to/supermimic-quadruped \
  --checkpoint /path/to/supermimic-quadruped/logs/<RUN_NAME>/ckpt_latest.pt
```

3. 将导出的 `policy.onnx` 与 `manifest.json` 放入 `dog-ros/policies/deploy/<version>/`，在 `dog-ros` 仿真容器内按 `AGENTS.md` 执行完整验收并记录资产哈希与指标到 `dog-ros/docs/experiments.md`：

```bash
./docker/sim.sh bash
ros2 run dog_policy policy check <version>
python3 -m unittest discover -s tests -v
python3 tests/ros_smoke.py
python3 docs/experiment_data/benchmark_workspace.py --policy-version <version>
```

---

## 6. 常见故障排查

| 现象 | 原因 | 处理方式 |
| --- | --- | --- |
| 左下角提示「所选 GPU 不可用，已连接到 T4」 | 当前时段 L4/A100 节点容量不足 | 断开运行时换时段重试，或改选 G4 / 其他可用高端卡；切勿用 T4 跑长训 |
| 报错 `Detected Tesla T4 fallback with total_iterations > 1000` | 脚本防误烧保护生效 | 按上条切换更高档 GPU；若仅做 T4 连通性测试请把 `TOTAL_ITERATIONS` 调至 `≤ 1000` |
| 报 `dataset checksum mismatch` | Drive 上传中断或文件损坏 | 本地重跑 `pack_dog_dataset.py` 并重新上传 `dog_npz.tar` 与 `.sha256` |
| 切换节点后报 CUDA 驱动不足 | 分配到旧驱动（< R580 / CUDA 12.x） | Cell 2 已内置 CUDA 12 自动回退分支；如失败请核对 `nvidia-smi` 输出的最高 CUDA 版本 |
| 弹窗「会话太多」 | 旧运行时未彻底释放 | 点击「管理会话」终止旧会话后重新连接 |
