"""生成标准 Google Colab 训练 Notebook（scripts/colab/supermimic_dog_colab_train.ipynb）。"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "scripts" / "colab" / "supermimic_dog_colab_train.ipynb"


def _lines(text: str) -> list[str]:
    rows = [line + "\n" for line in text.strip().splitlines()]
    if rows:
        rows[-1] = rows[-1].rstrip("\n")
    return rows


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def build_notebook(out_path: Path = DEFAULT_OUT) -> Path:
    cells = [
        md_cell(
            """# SuperMimic-Quadruped (`dog`) — Google Colab 标准训练 Notebook（免 OAuth 全自动版）

配套规范见仓库 [`docs/COLAB_TRAINING.md`](https://github.com/luo-luo-o/SuperMimic-Quadruped-dog/blob/dog/my-dog/docs/COLAB_TRAINING.md)。

### 运行前检查
1. 菜单栏 **代码执行程序 (Runtime) → 更改运行时类型 (Change runtime type)** 选择目标 GPU（推荐 **G4 / A100 / L4 / H100**；T4 仅用于短步数冒烟测试）。
2. 默认使用 **私有 GitHub Release 模式（零 Google OAuth 弹窗，支持夜间全自动）**：在左侧栏 **Secret（钥匙图标）** 中添加名为 `DOG_ARTIFACT_GH_TOKEN` 的单仓 Fine-grained PAT（仅授权 `luo-luo-o/dog-colab-artifacts` 的 `Contents: Read and write`），并打开 **笔记本访问权限**。
3. 训练或评测结束后，务必在右上角点击 **断开连接并删除运行时**，避免空闲消耗计算单元。"""
        ),
        code_cell(
            """# Cell 1: 检查 GPU / 驱动 / 磁盘并校验存储凭据（github 模式全程免 Google OAuth）
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

STORAGE_MODE = "github"                 # "github"（免 OAuth，推荐）或 "drive"
GH_REPO = "luo-luo-o/dog-colab-artifacts"
GH_DATASET_TAG = "dataset-dog-v1"
GH_SECRET_NAME = "DOG_ARTIFACT_GH_TOKEN"

smi = subprocess.check_output(["nvidia-smi"], text=True)
print(smi)

m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi)
if m:
    print(f"Detected max CUDA version: {m.group(1)}.{m.group(2)}")
print("CPU cores:", os.cpu_count())
print(subprocess.check_output(["df", "-h", "/content"], text=True))

if STORAGE_MODE == "github":
    from google.colab import userdata

    token = (userdata.get(GH_SECRET_NAME) or "").strip()
    if not token:
        raise RuntimeError(
            f"未读取到 Colab Secret `{GH_SECRET_NAME}`。"
            "请在 Colab 左侧「Secret（钥匙图标）」添加该密钥并开启「笔记本访问权限」。"
        )
    print(f"[OK] Colab Secret `{GH_SECRET_NAME}` loaded (length={len(token)})")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{GH_REPO}/releases/tags/{GH_DATASET_TAG}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "supermimic-colab-check",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    assets = [f"{a['name']} ({a['size'] / 1024 / 1024:.2f} MiB)" for a in rel.get("assets", [])]
    print(f"[OK] Connected to private release {GH_REPO}@{GH_DATASET_TAG}: {assets}")
else:
    from google.colab import drive

    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/supermimic")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    print("Drive root contents:", [p.name for p in sorted(DRIVE_ROOT.iterdir())])"""
        ),
        code_cell(
            """# Cell 2: 同步代码仓库并安装锁定依赖（实时流式输出，自动适配 CUDA 13 / CUDA 12）
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/luo-luo-o/SuperMimic-Quadruped-dog.git"
BRANCH = "dog/my-dog"
REPO_DIR = Path("/content/SuperMimic-Quadruped-dog")


def run_live(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


if not REPO_DIR.exists():
    run_live(["git", "clone", "-b", BRANCH, "--depth", "1", REPO_URL, str(REPO_DIR)])
else:
    run_live(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])

if shutil.which("uv") is None:
    run_live(["pip", "install", "-q", "uv"])

smi = subprocess.check_output(["nvidia-smi"], text=True)
m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi)
cuda_major, cuda_minor = (int(m.group(1)), int(m.group(2))) if m else (12, 4)

if cuda_major >= 13:
    print(f"==> Driver supports CUDA {cuda_major}.{cuda_minor}, running `uv sync --frozen`...")
    run_live(["uv", "sync", "--frozen"], cwd=REPO_DIR)
else:
    cu_tag = "cu128" if cuda_minor >= 8 else ("cu126" if cuda_minor >= 6 else "cu124")
    torch_index = f"https://download.pytorch.org/whl/{cu_tag}"
    print(f"==> Driver supports CUDA {cuda_major}.{cuda_minor} (<13), falling back to {torch_index}...")
    run_live(["uv", "venv", "--python", "3.12", ".venv"], cwd=REPO_DIR)
    py = str(REPO_DIR / ".venv" / "bin" / "python")
    run_live(["uv", "pip", "install", "--python", py, "torch", "--index-url", torch_index], cwd=REPO_DIR)
    run_live(
        [
            "uv", "pip", "install", "--python", py,
            "--extra-index-url", "https://pypi.nvidia.com/",
            "warp-lang>=1.15.0", "mujoco~=3.16.0", "mujoco-warp~=3.16.0",
            "mjlab @ git+https://github.com/mujocolab/mjlab@8bb2bc9e187797689ec82c78c35019afd2fd0376",
            "numpy", "scipy>=1.15", "tensorboard>=2.20.0", "tyro>=1.0.1",
            "huggingface-hub>=0.30", "pandas", "pyarrow", "tqdm", "pyyaml>=6.0",
            "onnx>=1.16", "onnxruntime>=1.17", "pillow",
        ],
        cwd=REPO_DIR,
    )
    run_live(["uv", "pip", "install", "--python", py, "--no-deps", "-e", "."], cwd=REPO_DIR)

# 快速校验核心运行时栈
run_live(
    [
        str(REPO_DIR / ".venv" / "bin" / "python"),
        "-c",
        (
            "import torch, warp as wp, mujoco, mujoco_warp, mjlab; "
            "from supermimic.robots import get_robot_spec; "
            "p = torch.cuda.get_device_properties(0); wp.init(); s = get_robot_spec('dog'); "
            "print('STACK OK:', torch.__version__, 'cuda='+str(torch.version.cuda), "
            "p.name, f'{p.total_memory/2**30:.2f}GiB', 'warp='+wp.__version__, "
            "'mujoco='+mujoco.__version__, 'dog_nj='+str(s.nj))"
        ),
    ],
    cwd=REPO_DIR,
)"""
        ),
        code_cell(
            """# Cell 3: 启动训练 / 自动断点续训（所有参数集中在此处修改）
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_DIR = Path("/content/SuperMimic-Quadruped-dog")
PY = str(REPO_DIR / ".venv" / "bin" / "python")

# ---- 存储与实验配置 ----
STORAGE_MODE = "github"                 # "github"（免 OAuth，推荐）或 "drive"
GH_REPO = "luo-luo-o/dog-colab-artifacts"
GH_DATASET_TAG = "dataset-dog-v1"
GH_SECRET_NAME = "DOG_ARTIFACT_GH_TOKEN"
DRIVE_ROOT = Path("/content/drive/MyDrive/supermimic")

RUN_NAME = "dog_colab_v1"   # 断连重跑保持同名即自动从 Release/Drive 恢复 ckpt_latest.pt
PRESET = "auto"             # 可选: auto / g4 / a100-40g / a100-80g / l4 / h100 / t4-smoke
DOG_PROFILE = "baseline"    # 可选: baseline / timing / servo
DOG_WM_INPUT = "raw"        # B0 用 raw，B1 用 servo 并设置 DOG_PROFILE = "servo"
DOG_DELAY_MS = ""           # 单一总延迟（ms，如 "100" 或 "50,100"）；留空按 profile 默认值
TOTAL_ITERATIONS = 10000    # 初版建议 10000；完整满训 50000
CHECKPOINT_INTERVAL = 2000  # 每隔多少步自动落盘并回传至私有 Release / Drive
MAX_HOURS = 2.5             # 单段最长运行时长（小时），到期安全存盘退出；<=0 不限时
EVAL_HOLDOUT = True         # 训练结束后自动评测 62 条 holdout 动作

child_env = os.environ.copy()
token = ""
if STORAGE_MODE == "github":
    from google.colab import userdata

    token = (userdata.get(GH_SECRET_NAME) or "").strip()
    if not token:
        raise RuntimeError(f"未读取到 Colab Secret `{GH_SECRET_NAME}`")
    child_env[GH_SECRET_NAME] = token

# 获取最新版 run_colab_train.py（若训练仓库尚未 push，自动从私有 Release 或 Drive 拉取）
runner = REPO_DIR / "scripts" / "colab" / "run_colab_train.py"
if STORAGE_MODE == "github":
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "supermimic-colab-bootstrap",
    }
    req = urllib.request.Request(
        f"https://api.github.com/repos/{GH_REPO}/releases/tags/{GH_DATASET_TAG}",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    asset = next((a for a in rel.get("assets", []) if a.get("name") == "run_colab_train.py"), None)
    if asset is not None:
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        opener = urllib.request.build_opener(_NoRedirect())
        dl_req = urllib.request.Request(
            f"https://api.github.com/repos/{GH_REPO}/releases/assets/{asset['id']}",
            headers={**headers, "Accept": "application/octet-stream"},
        )
        redirect_url = None
        raw = b""
        try:
            with opener.open(dl_req, timeout=60) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                redirect_url = exc.headers.get("Location")
            else:
                raise
        if redirect_url:
            with urllib.request.urlopen(
                urllib.request.Request(redirect_url, headers={"User-Agent": "supermimic-colab-bootstrap"}),
                timeout=60,
            ) as resp:
                raw = resp.read()
        runner.parent.mkdir(parents=True, exist_ok=True)
        runner.write_bytes(raw)
        print(f"[OK] Synced run_colab_train.py from {GH_REPO}@{GH_DATASET_TAG} ({len(raw)} bytes)", flush=True)
elif not runner.is_file():
    drive_runner = DRIVE_ROOT / "run_colab_train.py"
    if not drive_runner.is_file():
        raise FileNotFoundError(f"未找到 {runner} 或 {drive_runner}")
    runner.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(drive_runner, runner)

cmd = [
    PY,
    str(runner),
    "--run-name", RUN_NAME,
    "--robot", "dog",
    "--preset", PRESET,
    "--storage", STORAGE_MODE,
    "--dog-profile", DOG_PROFILE,
    "--dog-wm-input", DOG_WM_INPUT,
    "--total-iterations", str(TOTAL_ITERATIONS),
    "--checkpoint-interval", str(CHECKPOINT_INTERVAL),
    "--max-hours", str(MAX_HOURS),
]
if DOG_DELAY_MS:
    cmd.extend(["--dog-delay-ms", DOG_DELAY_MS])
if STORAGE_MODE == "github":
    cmd.extend(["--gh-repo", GH_REPO, "--gh-dataset-tag", GH_DATASET_TAG, "--gh-token-env", GH_SECRET_NAME])
else:
    cmd.extend(["--drive-root", str(DRIVE_ROOT)])
if EVAL_HOLDOUT:
    cmd.append("--eval-holdout")

print("$", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd,
    cwd=REPO_DIR,
    env=child_env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Training failed with exit code {rc}")"""
        ),
        code_cell(
            """# Cell 4: （可选）单独重跑 Holdout 评测并查看最终元数据
import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/content/SuperMimic-Quadruped-dog")
PY = str(REPO_DIR / ".venv" / "bin" / "python")
STORAGE_MODE = "github"
GH_REPO = "luo-luo-o/dog-colab-artifacts"
GH_DATASET_TAG = "dataset-dog-v1"
GH_SECRET_NAME = "DOG_ARTIFACT_GH_TOKEN"
DRIVE_ROOT = Path("/content/drive/MyDrive/supermimic")
RUN_NAME = "dog_colab_v1"

child_env = os.environ.copy()
cmd = [
    PY,
    "scripts/colab/run_colab_train.py",
    "--run-name", RUN_NAME,
    "--robot", "dog",
    "--preset", "auto",
    "--storage", STORAGE_MODE,
    "--eval-only",
]
if STORAGE_MODE == "github":
    from google.colab import userdata

    child_env[GH_SECRET_NAME] = (userdata.get(GH_SECRET_NAME) or "").strip()
    cmd.extend(["--gh-repo", GH_REPO, "--gh-dataset-tag", GH_DATASET_TAG, "--gh-token-env", GH_SECRET_NAME])
else:
    cmd.extend(["--drive-root", str(DRIVE_ROOT)])

proc = subprocess.Popen(cmd, cwd=REPO_DIR, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Eval failed with exit code {rc}")

meta_file = (DRIVE_ROOT / "logs" if STORAGE_MODE == "drive" else Path("/content/runs")) / RUN_NAME / "colab_run_meta.json"
if meta_file.is_file():
    print("\\n--- colab_run_meta.json ---")
    print(meta_file.read_text(encoding="utf-8"))"""
        ),
        md_cell(
            """### 收尾检查清单
- 确认 `ckpt_latest.pt`、`train_colab.log` 与 `colab_run_meta.json` 已同步至私有 Release（`https://github.com/luo-luo-o/dog-colab-artifacts/releases/tag/run-<RUN_NAME>`）或 Google Drive；
- 在页面右上角下拉菜单点击 **「断开连接并删除运行时」** 释放 GPU 并停止计算单元计费；
- 用 `gh release download run-<RUN_NAME> --repo luo-luo-o/dog-colab-artifacts` 拉回本地训练仓库，按 `docs/COLAB_TRAINING.md` 导出 ONNX 并接入 `dog-ros` 复跑回归。"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] wrote {out_path} ({out_path.stat().st_size} bytes, {len(cells)} cells)")
    return out_path


if __name__ == "__main__":
    build_notebook()
