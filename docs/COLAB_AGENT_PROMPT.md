# Google Colab 无人值守自动训练 Agent 提示词模板

本文沉淀了一套经过多轮实战验证的 **免 Google OAuth · 零键入 · 严格成本保护 · 队列自动续训** Colab GPU 训练 Agent 提示词模板，配套 [COLAB_TRAINING.md](COLAB_TRAINING.md) 与 `scripts/colab/run_colab_train.py` 使用。

> **安全提醒**：下述模板已做脱敏处理。使用前请将尖括号占位符（如 `<COLAB_NOTEBOOK_URL>`、`<OWNER>/<ARTIFACTS_REPO>`）替换为你自己的配置；**切勿将 GitHub PAT、个人邮箱或私有 Notebook 链接直接提交到公开仓库**。

---

## 1. 使用前置条件（一次性准备）

1. **私有产物仓库**：创建私有 GitHub 仓库 `<OWNER>/<ARTIFACTS_REPO>`，在 Release `dataset-dog-v1` 上传数据集归档（含 `.sha256`）、最新版 `run_colab_train.py` 以及任务队列 `colab_queue.json`。
2. **Colab Secret（免 OAuth）**：在 Colab 左侧栏「Secret（钥匙图标）」添加单仓 Fine-grained PAT（仅授权 `<OWNER>/<ARTIFACTS_REPO>` 的 `Contents: Read and write`），命名为 `DOG_ARTIFACT_GH_TOKEN` 并开启笔记本访问权限。
3. **零键入固定入口 Cell**：在 Notebook 中预先固定一个无须手工改代码的入口 Cell，负责打印 `nvidia-smi`、读取 Secret、拉取训练仓库指定分支并调用 `run_colab_train.py` 消费 `colab_queue.json`（自动跳过已上传最终 `colab_run_meta.json` + `ckpt_latest.pt` 的任务，未完成任务自动拉取 `ckpt_latest.pt` 断点续训）。
4. **队列 `colab_queue.json` 示例**：

```json
{
  "repo_url": "https://github.com/<OWNER>/<TRAIN_REPO>.git",
  "branch": "<TRAIN_BRANCH>",
  "runs": [
    {
      "run_name": "<RUN_NAME_A>",
      "env": {
        "DOG_PROFILE": "servo",
        "DOG_DELAY_MS": "180,220",
        "DOG_WM_INPUT": "raw"
      },
      "total_iterations": 10000,
      "eval_holdout": true
    },
    {
      "run_name": "<RUN_NAME_B>",
      "env": {
        "DOG_PROFILE": "servo",
        "DOG_DELAY_MS": "180,220",
        "DOG_WM_INPUT": "servo"
      },
      "total_iterations": 10000,
      "eval_holdout": true
    }
  ]
}
```

---

## 2. 主提示词模板：小时级定时抢卡与全自动队列训练

适用于绑定到定时调度任务（如每小时触发一次、`silentWhenIdle=true`），自动抢占目标 GPU、运行队列、断点续训并在全部完成后严格收尾：

```markdown
【定时巡检（免 Google OAuth · 零键入全自动版）：在 Google Colab 的 G4 / A100 上完成队列训练（<RUN_NAME_LIST>，各 <TOTAL_ITER> iter + 留出评测），并自动下载、导出与校验】

一、前置安全与进度检查：
1. 仅使用既定浏览器后端，只操作代理自有（owner="cindy"）的 Colab 标签页（<COLAB_NOTEBOOK_URL>，若未打开则新开该链接）；绝不触碰用户自有标签页，绝不切换浏览器后端。同一标签页不要并行调用两次 snapshot（后者会覆盖交互 ref）。
2. 查询私有仓库 <OWNER>/<ARTIFACTS_REPO> 的 Releases：
   - 核对 `dataset-dog-v1/colab_queue.json` 摘要与训练分支 `<TRAIN_BRANCH>` 提交是否为预期 `<EXPECTED_COMMIT>`；
   - 核对各目标版本 `run-<RUN_NAME>` 的资产列表：
     - 若队列全部版本均已齐备 `ckpt_0010000.pt`（或目标终步权重）、`ckpt_latest.pt`、`train_colab.log`、`colab_run_meta.json`，直接跳到第 9 步执行收尾；
     - 若本任务自己的训练正在进行中，绝不重复开卡，改按最新日志进度估算剩余时间并设置一次性延后回看任务。

二、GPU 抢卡与严格成本保护（每轮对允许卡型各仅试连 1 次）：
3. 无活跃训练时，先确认 `#top-toolbar` 为「重新连接 / 连接」（无残留计费运行时），再依次尝试「G4 GPU」与「A100 GPU」：
   - 点击 `#top-toolbar` 的「其他连接选项」→「更改运行时类型」→ 选择 G4（或 A100）→ 保存，点击连接并观察 `colab-status-bar`（每次最多等待约 85 秒）。
   - 注意：选 G4 时 Colab 有时会自动分配到真 A100，检查 `colab-status-bar` 与 `nvidia-smi` 只要是真 G4 或 A100 即视为成功。
4. 成本保护红线：
   - 若提示不可用、超时或回退到 **L4 / T4**，**立刻**点击「其他连接选项」→「断开连接并删除运行时」→ 点击确认弹窗，并 snapshot `#top-toolbar` 确认恢复为「重新连接 / 点击即可连接」（零计费）。
   - 绝不使用 H100，也绝不在 L4 / T4 上运行长训。
5. 若本轮允许卡型均不可用：确认已断开并删除运行时，保持静默（不发送打扰通知），等待下一小时。

三、成功连上 G4 / A100 后的零键入执行流程：
6. 先暂停本小时定时巡检任务（`schedule_pause`），避免训练期间下小时重复触发。
7. **零键入直接点击入口 Cell（`<ENTRY_CELL_SELECTOR>`）的「运行单元」按钮**（不要向 Monaco 编辑器键入代码）：
   - 核对输出确认 `nvidia-smi` 为真 G4 / A100、Secret 加载成功、`[QUEUE]` 按预期跳过已完成任务并启动目标版本、无 OOM 且进入稳定步进。
   - 若 Secret 缺失、鉴权失败（401/403）、版本不符或报错退出，立刻断开并删除运行时，确认零计费后通知用户原因。
8. 确认进入稳定步进后：
   - 通知用户已抢到卡、显卡型号、当前版本与预计完成时间；
   - 创建一次性延后回看任务（见下文第 3 节模板），在首批 checkpoint 或预计完成前自动复核，本轮结束。

四、全部完成后严格按序收尾：
9. 收尾必须逐项核验（**绝不仅凭 `colab_run_meta.json` 判完成**）：
   a) 核对所有目标 Release 均齐备最终 `ckpt_<TOTAL_ITER>.pt`、`ckpt_latest.pt`、`train_colab.log`、`colab_run_meta.json`；
   b) **立刻在 Colab 右上角「其他连接选项」→「断开连接并删除运行时」并确认弹窗，snapshot `#top-toolbar` 确认恢复为未连接（零计费）**；
   c) 下载产物到本地日志目录并核对 SHA-256（注意保护已有完整日志，避免被 0 步 resume 覆盖）：
      `gh release download run-<RUN_NAME> -R <OWNER>/<ARTIFACTS_REPO> -p "ckpt_latest.pt" -p "train_colab.log" -p "colab_run_meta.json" -D "<LOCAL_LOG_DIR>/<RUN_NAME>" --clobber`
   d) 核验 `train_colab.log` 真实迭代步数、留出评测结果、`source_revision`、关键环境变量、GPU 型号、有效 batch size 与文件 SHA-256；
   e) 导出并逐帧校验部署模型（`policy.onnx` + `manifest.json`，`atol=1e-5, rtol=1e-4`），放入独立新版本目录（**绝不覆盖现有基线版本与 `active` 指针**）；
   f) 在仿真容器内运行 `ros2 run dog_policy policy check <DEPLOY_VERSION>` 验证通过；
   g) 删除本任务对应的小时定时巡检任务与残余一次性回看任务（勿动其他无关任务）；
   h) 向用户汇报：与基线版本的训练及留出评测指标对比表、本地 `.pt` / `.onnx` 完整路径与 SHA-256、零计费复核结果及未验证项。
```

---

## 3. 配套提示词模板：一次性延后回看 / 接力收尾

训练成功启动后，由 Agent 自行创建一次性定时任务用于无人值守跟进（不另抢卡，只跟进/收尾/异常恢复）：

```markdown
【一次性回看/收尾任务 · 当前阶段：<RUN_NAME> 在 <GPU_MODEL> 上训练中（最近进度 <LAST_ITER> iter，<IT_PER_SEC> it/s），原小时任务 id: <HOURLY_SCHEDULE_ID>（已暂停）】

本回看只跟进与收尾，不另抢卡；若断连或报错则恢复原小时任务 <HOURLY_SCHEDULE_ID>。

1. 查询 <OWNER>/<ARTIFACTS_REPO> 目标 Release 的资产与更新时间，并核对训练分支 `<TRAIN_BRANCH>` 提交为 `<EXPECTED_COMMIT>`。
2. 仅用代理自有 Colab 标签页串行 snapshot `colab-status-bar` 与 `#top-toolbar`（不要并行两次 snapshot；长输出优先下载 GitHub Release 中的 `train_colab.log` 查看，不依赖浏览器截断文本）。
3. 分情况处理：
   - **仍在正常训练 / 评测 / 上传中**：绝不打断！下载最新 `train_colab.log` 查看迭代步数、实测速度与显存，估算剩余时间，静默创建下一次一次性回看（临近完成约 10–15 分钟复核）；
   - **多任务队列刚完成前一个版本并自动接续下一个版本**：**绝不断开运行时！** 先下载存档已完成版本的产物并核验指标，通知用户阶段结果，再为下一版本创建一次性回看；
   - **异常（断连 / OOM / 报错退出）**：确认或立刻执行「断开连接并删除运行时」并 snapshot `#top-toolbar` 确认零计费；检查 Release 已保存的最新 checkpoint；恢复原小时任务（`schedule_resume`）以便下小时自动续训，并通知用户原因与已保存步数；
   - **队列全部完成且资产齐全**：按主提示词第 9 步执行完整收尾（立刻断开零计费 → 下载校验 → 导出验证 ONNX → 容器 `policy check` → 删除小时任务 → 汇总汇报）。
```

---

## 4. 实战避坑清单（来自多轮 A100/G4 长训总结）

1. **绝不向 Colab Monaco 编辑器键入代码**：动态改参数统一通过私有 Release 里的 `colab_queue.json` 驱动，Colab 端永远只点击固定入口 Cell 的「运行单元」按钮，稳定性远高于 DOM 键入。
2. **用 GitHub Release 日志替代浏览器输出抓取**：Colab 页面 Cell 输出快照通常在 ~30,000 字符截断；验证最终 `it 10000`、环境变量配置与 62 条 holdout 明细时，直接 `gh release download ... -p "train_colab.log" -p "colab_run_meta.json"`。
3. **显存与并发安全边界**：在 Colab A100 80 GB 上，`num_envs=20480` 建环境阶段容易触发容器内存/显存 OOM；推荐使用 `a100-80g` 稳妥配置（`num_envs=12288, wm_batch=8192, policy_batch=12288, --tf32`，峰值显存约 `43–48 GiB`，稳态约 `2.0–2.1 it/s`）。
4. **选 G4 时识别 Colab 自动分配的 A100**：Colab 选择 G4 后有时会直接分配 A100 80 GB，状态栏和 `nvidia-smi` 只要命中允许卡型列表（G4 / A100）即放行，不要误杀。
5. **同页不并行 snapshot，遇 `STALE_REF` 必重拍**：点击保存、弹窗确认或菜单项前若返回 `STALE_REF`，重新 snapshot 获取最新 ref 再点击。
6. **区分“完成”与“仅存在 meta”**：断点续训或提前中断可能残留旧文件，必须同时核对终步权重 `ckpt_<TOTAL_ITER>.pt`、`ckpt_latest.pt` 与 `train_colab.log` 末尾的真实迭代数和评测输出。
7. **永远以 `#top-toolbar` 复核零计费**：每次放弃回退卡或训练收尾后，必须看到工具栏恢复为「重新连接 / 点击即可连接」或菜单显示「连接到托管的运行时」才算真正释放算力。
