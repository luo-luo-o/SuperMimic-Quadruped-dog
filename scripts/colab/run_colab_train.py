"""Google Colab 云端训练统一入口：支持 Google Drive 或私有 GitHub Release（免 OAuth）双存储、GPU 预设、实时流式日志、自动断点续训与留出集评测。"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GpuPreset:
    """不同 Colab GPU 档位的推荐并行环境与批大小配置。"""

    name: str
    num_envs: int
    wm_batch_size: int
    policy_batch_size: int
    tf32: bool
    eval_num_envs: int
    notes: str


PRESETS: dict[str, GpuPreset] = {
    "t4-smoke": GpuPreset(
        name="t4-smoke",
        num_envs=1024,
        wm_batch_size=1024,
        policy_batch_size=1024,
        tf32=False,
        eval_num_envs=256,
        notes="Tesla T4 (15 GiB, Turing, 无 TF32)，仅建议用于短步数连通性冒烟测试",
    ),
    "l4": GpuPreset(
        name="l4",
        num_envs=4096,
        wm_batch_size=4096,
        policy_batch_size=4096,
        tf32=True,
        eval_num_envs=512,
        notes="NVIDIA L4 (24 GiB, Ada, 支持 TF32)，适合中规模试训与调参",
    ),
    "a100-40g": GpuPreset(
        name="a100-40g",
        num_envs=8192,
        wm_batch_size=4096,
        policy_batch_size=8192,
        tf32=True,
        eval_num_envs=1024,
        notes="NVIDIA A100 40 GiB (Ampere, 支持 TF32)，适合完整训练",
    ),
    "g4": GpuPreset(
        name="g4",
        num_envs=8192,
        wm_batch_size=4096,
        policy_batch_size=8192,
        tf32=True,
        eval_num_envs=1024,
        notes="Colab G4 GPU，默认采用与 A100-40G 同档的中高并行配置",
    ),
    "a100-80g": GpuPreset(
        name="a100-80g",
        num_envs=12288,
        wm_batch_size=8192,
        policy_batch_size=12288,
        tf32=True,
        eval_num_envs=1024,
        notes="NVIDIA A100 80 GiB，稳妥高并行配置（避免 Colab 容器在 20480 envs 建环境时触发内存/显存 OOM）",
    ),
    "h100": GpuPreset(
        name="h100",
        num_envs=20480,
        wm_batch_size=10240,
        policy_batch_size=20480,
        tf32=True,
        eval_num_envs=1024,
        notes="NVIDIA H100 80 GiB (Hopper, 支持 TF32)，官方满配高效训练",
    ),
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """阻止自动携带 Authorization 跳转至预签名对象存储。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHubReleaseStore:
    """基于 Python 标准库的私有 GitHub Release 资产读写客户端（零额外依赖、不打印 Token）。"""

    def __init__(self, repo: str, token: str) -> None:
        if "/" not in repo:
            raise ValueError(f"invalid --gh-repo (expected owner/repo): {repo}")
        if not token:
            raise ValueError("GitHub token is empty; set Colab Secret / env var before running.")
        self.repo = repo.strip()
        self._token = token.strip()
        self._no_redirect_opener = urllib.request.build_opener(_NoRedirectHandler())

    def _headers(self, accept: str = "application/vnd.github+json") -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "supermimic-colab-runner",
        }

    def _api_request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        retries: int = 3,
    ) -> dict | None:
        url = f"https://api.github.com{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = self._headers()
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    if not raw:
                        return None
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 422):
                    raise
                last_err = exc
                if attempt < retries and exc.code in (429, 500, 502, 503, 504):
                    time.sleep(2 * attempt)
                    continue
                body_preview = exc.read(512).decode("utf-8", errors="replace")
                raise RuntimeError(f"GitHub API {method} {path} failed ({exc.code}): {body_preview}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * attempt)
                    continue
                raise
        raise RuntimeError(f"GitHub API {method} {path} failed: {last_err}")

    def get_release(self, tag: str) -> dict | None:
        quoted = urllib.parse.quote(tag, safe="")
        try:
            return self._api_request("GET", f"/repos/{self.repo}/releases/tags/{quoted}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def ensure_release(self, tag: str, name: str, body: str) -> dict:
        existing = self.get_release(tag)
        if existing is not None:
            return existing
        try:
            created = self._api_request(
                "POST",
                f"/repos/{self.repo}/releases",
                payload={"tag_name": tag, "name": name, "body": body, "draft": False, "prerelease": False},
            )
            assert created is not None
            return created
        except urllib.error.HTTPError as exc:
            if exc.code == 422:
                existing = self.get_release(tag)
                if existing is not None:
                    return existing
            raise

    def download_asset(self, tag: str, asset_name: str, dest: Path) -> bool:
        release = self.get_release(tag)
        if release is None:
            return False
        asset = next((a for a in release.get("assets", []) if a.get("name") == asset_name), None)
        if asset is None:
            return False

        asset_id = asset["id"]
        api_url = f"https://api.github.com/repos/{self.repo}/releases/assets/{asset_id}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_name(f".{dest.name}.part")

        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(
                    api_url,
                    headers=self._headers(accept="application/octet-stream"),
                    method="GET",
                )
                redirect_url: str | None = None
                try:
                    with self._no_redirect_opener.open(req, timeout=60) as resp:
                        with tmp_path.open("wb") as out:
                            while chunk := resp.read(1 << 20):
                                out.write(chunk)
                except urllib.error.HTTPError as exc:
                    if exc.code in (301, 302, 303, 307, 308):
                        redirect_url = exc.headers.get("Location")
                    else:
                        raise

                if redirect_url:
                    dl_req = urllib.request.Request(
                        redirect_url,
                        headers={"User-Agent": "supermimic-colab-runner"},
                        method="GET",
                    )
                    with urllib.request.urlopen(dl_req, timeout=300) as resp:
                        with tmp_path.open("wb") as out:
                            while chunk := resp.read(1 << 20):
                                out.write(chunk)

                tmp_path.replace(dest)
                size_mb = dest.stat().st_size / (1024 * 1024)
                print(
                    f"[GH] downloaded {tag}/{asset_name} -> {dest} ({size_mb:.2f} MiB)",
                    flush=True,
                )
                return True
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                if attempt < 3:
                    print(f"[GH] download retry {attempt}/3 for {asset_name}: {exc}", flush=True)
                    time.sleep(2 * attempt)
                    continue
                raise
        return False

    def upload_asset(
        self,
        tag: str,
        local_path: Path,
        asset_name: str | None = None,
        release_title: str | None = None,
        release_body: str | None = None,
    ) -> dict:
        if not local_path.is_file():
            raise FileNotFoundError(f"cannot upload missing file: {local_path}")
        name = asset_name or local_path.name
        release = self.ensure_release(
            tag=tag,
            name=release_title or tag,
            body=release_body or f"Automated Colab training artifacts for {tag}",
        )
        release_id = release["id"]

        for existing in release.get("assets", []):
            if existing.get("name") == name:
                self._api_request("DELETE", f"/repos/{self.repo}/releases/assets/{existing['id']}")
                break

        file_size = local_path.stat().st_size
        upload_path = f"/repos/{self.repo}/releases/{release_id}/assets?name={urllib.parse.quote(name, safe='')}"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "supermimic-colab-runner",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(file_size),
        }

        last_err: Exception | None = None
        for attempt in range(1, 4):
            conn = http.client.HTTPSConnection("uploads.github.com", timeout=300)
            try:
                conn.putrequest("POST", upload_path)
                for k, v in headers.items():
                    conn.putheader(k, v)
                conn.endheaders()
                with local_path.open("rb") as f:
                    while chunk := f.read(1 << 20):
                        conn.send(chunk)
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                if 200 <= resp.status < 300:
                    size_mb = file_size / (1024 * 1024)
                    print(f"[GH] uploaded {tag}/{name} ({size_mb:.2f} MiB)", flush=True)
                    return json.loads(body) if body else {}
                if resp.status == 422 and attempt < 3:
                    # 并发或上次残留同名资产，重查并删掉后重试
                    refreshed = self.get_release(tag) or {}
                    for existing in refreshed.get("assets", []):
                        if existing.get("name") == name:
                            self._api_request("DELETE", f"/repos/{self.repo}/releases/assets/{existing['id']}")
                            break
                    time.sleep(2 * attempt)
                    continue
                raise RuntimeError(f"GitHub upload {tag}/{name} failed ({resp.status}): {body[:400]}")
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    print(f"[GH] upload retry {attempt}/3 for {name}: {exc}", flush=True)
                    time.sleep(2 * attempt)
                    continue
                raise
            finally:
                conn.close()
        raise RuntimeError(f"GitHub upload {tag}/{name} failed: {last_err}")


class CheckpointSyncWorker:
    """训练期间后台监控 run_dir，新 checkpoint 落盘稳定后自动同步到私有 GitHub Release。"""

    def __init__(self, store: GitHubReleaseStore, run_dir: Path, run_tag: str, run_name: str) -> None:
        self.store = store
        self.run_dir = run_dir
        self.run_tag = run_tag
        self.run_name = run_name
        self._stop = threading.Event()
        self._uploaded: dict[str, tuple[int, int]] = {}
        self._thread = threading.Thread(target=self._loop, name="gh-ckpt-sync", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _stable_sig(self, path: Path) -> tuple[int, int] | None:
        if not path.is_file():
            return None
        st1 = path.stat()
        time.sleep(1.5)
        if not path.is_file():
            return None
        st2 = path.stat()
        if st1.st_size != st2.st_size or st1.st_mtime_ns != st2.st_mtime_ns:
            return None
        return (st2.st_size, st2.st_mtime_ns)

    def _sync_once(self, include_meta: bool = False) -> None:
        candidates = sorted(self.run_dir.glob("ckpt_*.pt"))
        changed_any = False
        for ckpt in candidates:
            sig = self._stable_sig(ckpt)
            if sig is None or self._uploaded.get(ckpt.name) == sig:
                continue
            try:
                self.store.upload_asset(
                    tag=self.run_tag,
                    local_path=ckpt,
                    release_title=f"Colab Run: {self.run_name}",
                    release_body=f"Automated checkpoints and logs for `{self.run_name}`.",
                )
                self._uploaded[ckpt.name] = sig
                changed_any = True
            except Exception as exc:
                print(f"[GH][WARN] background sync failed for {ckpt.name}: {exc}", flush=True)

        log_path = self.run_dir / "train_colab.log"
        if (changed_any or include_meta) and log_path.is_file():
            try:
                self.store.upload_asset(
                    tag=self.run_tag,
                    local_path=log_path,
                    release_title=f"Colab Run: {self.run_name}",
                )
            except Exception as exc:
                print(f"[GH][WARN] log sync failed: {exc}", flush=True)

        if include_meta:
            meta_path = self.run_dir / "colab_run_meta.json"
            if meta_path.is_file():
                self.store.upload_asset(
                    tag=self.run_tag,
                    local_path=meta_path,
                    release_title=f"Colab Run: {self.run_name}",
                )

    def _loop(self) -> None:
        while not self._stop.wait(15.0):
            self._sync_once(include_meta=False)

    def stop_and_flush(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30.0)
        self._sync_once(include_meta=True)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def detect_gpu() -> dict[str, object]:
    """查询当前 NVIDIA GPU 型号、总显存、驱动及支持的最高 CUDA 版本。"""
    smi_full = subprocess.check_output(["nvidia-smi"], text=True)
    m_cuda = re.search(r"CUDA Version:\s*(\d+\.\d+)", smi_full)
    m_drv = re.search(r"Driver Version:\s*([\d.]+)", smi_full)
    csv_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    first_line = csv_out.splitlines()[0]
    gpu_name, mem_mib_str = [part.strip() for part in first_line.split(",", 1)]
    return {
        "name": gpu_name,
        "memory_mib": int(float(mem_mib_str)),
        "driver_version": m_drv.group(1) if m_drv else "unknown",
        "cuda_version": m_cuda.group(1) if m_cuda else "unknown",
    }


def resolve_preset(preset_name: str, gpu_info: dict[str, object]) -> GpuPreset:
    """解析用户指定的预设，或在 auto 模式下按实测 GPU 与显存自动匹配。"""
    if preset_name != "auto":
        return PRESETS[preset_name]

    gpu_name = str(gpu_info["name"]).upper()
    mem_mib = int(gpu_info["memory_mib"])
    if "H100" in gpu_name or "H200" in gpu_name:
        return PRESETS["h100"]
    if "A100" in gpu_name:
        return PRESETS["a100-80g"] if mem_mib >= 70000 else PRESETS["a100-40g"]
    if "L4" in gpu_name and "L40" not in gpu_name:
        return PRESETS["l4"]
    if "T4" in gpu_name:
        return PRESETS["t4-smoke"]
    if mem_mib >= 70000:
        return PRESETS["a100-80g"]
    if mem_mib >= 36000:
        return PRESETS["a100-40g"]
    if mem_mib >= 22000:
        return PRESETS["l4"]
    return PRESETS["t4-smoke"]


def run_stream(cmd: list[str], cwd: Path, env: dict[str, str], log_file: Path | None = None) -> int:
    """以行缓冲方式执行子进程，确保 Colab Notebook 实时回显并同步写入日志文件。"""
    print(f"\n[CMD] {' '.join(cmd)}", flush=True)
    log_handle = None
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_file.open("a", encoding="utf-8")
        log_handle.write(f"\n# {datetime.now(timezone.utc).isoformat()} CMD: {' '.join(cmd)}\n")
        log_handle.flush()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_handle is not None:
                log_handle.write(line)
                log_handle.flush()
        return proc.wait()
    finally:
        if log_handle is not None:
            log_handle.close()


def prepare_dataset(
    robot: str,
    archive_candidates: list[Path],
    verify_sha: bool = True,
    gh_store: GitHubReleaseStore | None = None,
    gh_dataset_tag: str = "dataset-dog-v1",
) -> dict[str, object]:
    """校验并解压动作库到仓库本地高速盘 data/npz/<robot>/；在 github 模式下自动从私有 Release 拉取。"""
    npz_root = REPO_ROOT / "data" / "npz"
    robot_dir = npz_root / robot
    manifest = robot_dir / "manifest.csv"

    archive = next((p for p in archive_candidates if p.is_file()), None)
    if archive is None and not manifest.is_file() and gh_store is not None:
        cache_dir = Path("/content/gh_cache")
        tar_name = f"{robot}_npz.tar"
        sha_name = f"{tar_name}.sha256"
        tar_dest = cache_dir / tar_name
        sha_dest = cache_dir / sha_name
        gh_store.download_asset(gh_dataset_tag, sha_name, sha_dest)
        if not gh_store.download_asset(gh_dataset_tag, tar_name, tar_dest):
            raise FileNotFoundError(
                f"asset {tar_name} not found in {gh_store.repo} release {gh_dataset_tag}"
            )
        archive = tar_dest

    archive_sha = None
    if archive is not None and verify_sha:
        sha_file = archive.with_name(f"{archive.name}.sha256")
        if sha_file.is_file():
            expected = sha_file.read_text(encoding="utf-8").strip().split()[0].lower()
            archive_sha = sha256_file(archive).lower()
            if archive_sha != expected:
                raise ValueError(
                    f"dataset checksum mismatch for {archive}: expected {expected}, got {archive_sha}"
                )
            print(f"[OK] dataset sha256 verified: {archive_sha}", flush=True)
        else:
            archive_sha = sha256_file(archive).lower()
            print(f"[INFO] dataset sha256 (no .sha256 sidecar): {archive_sha}", flush=True)

    if not manifest.is_file():
        if archive is None:
            searched = "\n".join(f"  - {p}" for p in archive_candidates)
            raise FileNotFoundError(
                f"dataset archive {robot}_npz.tar not found. Searched:\n{searched}"
            )
        npz_root.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] extracting {archive} -> {npz_root} ...", flush=True)
        with tarfile.open(archive, "r:*") as tar:
            tar.extractall(npz_root)
    else:
        print(f"[OK] dataset already extracted at {robot_dir}", flush=True)

    if not manifest.is_file():
        raise FileNotFoundError(f"manifest.csv missing after extraction: {manifest}")

    npz_count = len(list(robot_dir.glob("*.npz")))
    print(f"[OK] dataset ready: {npz_count} .npz clips in {robot_dir}", flush=True)
    return {
        "archive": str(archive) if archive else None,
        "archive_sha256": archive_sha,
        "npz_dir": str(robot_dir),
        "npz_count": npz_count,
    }


def git_revision(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Google Colab training, auto-resume, and holdout evaluation runner."
    )
    parser.add_argument("--run-name", required=True, help="experiment directory name under log_root")
    parser.add_argument("--robot", default="dog", help="robot spec name (default: dog)")
    parser.add_argument(
        "--preset",
        default="auto",
        choices=["auto", *PRESETS.keys()],
        help="GPU batch/env preset (default: auto)",
    )
    parser.add_argument(
        "--storage",
        default="auto",
        choices=["auto", "drive", "github"],
        help="artifact storage backend: github (zero-OAuth private Release), drive (Google Drive), or auto",
    )
    parser.add_argument(
        "--gh-repo",
        default="",
        help="private GitHub repo (owner/repo) for dataset and checkpoint Releases",
    )
    parser.add_argument(
        "--gh-token-env",
        default="DOG_ARTIFACT_GH_TOKEN",
        help="env var holding the GitHub PAT (never pass token on CLI)",
    )
    parser.add_argument(
        "--gh-dataset-tag",
        default="dataset-dog-v1",
        help="GitHub Release tag containing <robot>_npz.tar and .sha256",
    )
    parser.add_argument(
        "--gh-run-tag",
        default="",
        help="GitHub Release tag for this run's checkpoints (defaults to run-<run-name>)",
    )
    parser.add_argument(
        "--drive-root",
        type=Path,
        default=Path("/content/drive/MyDrive/supermimic"),
        help="Google Drive root directory for dataset, logs, and Warp cache",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="explicit path to <robot>_npz.tar (overrides default search paths)",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=None,
        help="override log root (defaults to <drive-root>/logs in drive mode, else /content/runs)",
    )
    parser.add_argument(
        "--warp-cache",
        type=Path,
        default=None,
        help="override WARP_CACHE_PATH",
    )
    parser.add_argument("--total-iterations", type=int, default=50_000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=2000)
    parser.add_argument("--max-hours", type=float, default=3.5, help="segment wall-clock cap (<=0 disables)")
    parser.add_argument("--num-envs", type=int, default=None, help="override preset num_envs")
    parser.add_argument("--wm-batch-size", type=int, default=None, help="override preset wm batch size")
    parser.add_argument("--policy-batch-size", type=int, default=None, help="override preset policy batch size")
    parser.add_argument("--no-auto-resume", action="store_true", help="disable auto-resuming existing ckpt_latest.pt")
    parser.add_argument(
        "--dog-profile",
        default="baseline",
        choices=["baseline", "timing", "servo"],
        help="HTD-45H actuator/delay profile exported as DOG_PROFILE (default: baseline)",
    )
    parser.add_argument(
        "--dog-wm-input", choices=["raw", "servo"], default="raw",
        help="World model input: issued action or effective servo control",
    )
    parser.add_argument(
        "--dog-delay-ms",
        default="",
        help="Single total delay in ms (or min,max) exported as DOG_DELAY_MS",
    )
    parser.add_argument("--eval-holdout", action="store_true", help="run holdout benchmark after training")
    parser.add_argument("--eval-only", action="store_true", help="skip training and run holdout benchmark only")
    parser.add_argument(
        "--allow-t4-long-run",
        action="store_true",
        help="allow >1000 iterations on Tesla T4 (blocked by default to avoid wasting Compute Units)",
    )
    parser.add_argument("--skip-sha-verify", action="store_true", help="skip .sha256 archive verification")
    parser.add_argument("--skip-queue", action="store_true", help="internal: execute single run without reading colab_queue.json")
    args = parser.parse_args()

    gpu_info = detect_gpu()
    preset = resolve_preset(args.preset, gpu_info)
    print(
        f"[INFO] GPU: {gpu_info['name']} ({gpu_info['memory_mib']} MiB) | "
        f"Driver {gpu_info['driver_version']} | Max CUDA {gpu_info['cuda_version']}",
        flush=True,
    )
    print(f"[INFO] Selected preset: {preset.name} ({preset.notes})", flush=True)

    # 保护机制：防止在 T4 上无意跑长训练浪费计算单元。
    if (
        not args.eval_only
        and "T4" in str(gpu_info["name"]).upper()
        and args.total_iterations > 1000
        and not args.allow_t4_long_run
    ):
        raise RuntimeError(
            "Detected Tesla T4 fallback with total_iterations > 1000. "
            "T4 has no TF32 (~1.1 it/s at 1024 envs) and is only recommended for short smoke tests. "
            "Switch runtime to L4 / A100 / H100 / G4, reduce --total-iterations <= 1000, "
            "or pass --allow-t4-long-run to override."
        )

    gh_token = os.environ.get(args.gh_token_env, "").strip()
    if args.storage == "auto":
        storage_mode = "github" if (args.gh_repo and gh_token) else "drive"
    else:
        storage_mode = args.storage

    gh_store: GitHubReleaseStore | None = None
    run_tag = args.gh_run_tag or f"run-{args.run_name}"
    if storage_mode == "github":
        if not args.gh_repo:
            raise ValueError("--gh-repo is required when --storage github")
        if not gh_token:
            raise ValueError(
                f"env var {args.gh_token_env} is empty; configure Colab Secret {args.gh_token_env} first."
            )
        gh_store = GitHubReleaseStore(args.gh_repo, gh_token)
        print(
            f"[INFO] Storage: github ({args.gh_repo} | dataset={args.gh_dataset_tag} | run={run_tag})",
            flush=True,
        )
        if not args.eval_only and not args.skip_queue:
            queue_path = Path("/content/gh_cache/colab_queue.json")
            if gh_store.download_asset(args.gh_dataset_tag, "colab_queue.json", queue_path):
                jobs = json.loads(queue_path.read_text(encoding="utf-8"))
                if isinstance(jobs, list) and jobs:
                    print(f"[QUEUE] Loaded {len(jobs)} queued job(s) from {args.gh_dataset_tag}/colab_queue.json", flush=True)
                    for idx, job in enumerate(jobs, 1):
                        j_name = str(job["run_name"])
                        j_tag = str(job.get("gh_run_tag") or f"run-{j_name}")
                        rel = gh_store.get_release(j_tag)
                        assets = {a.get("name") for a in (rel or {}).get("assets", [])}
                        if "colab_run_meta.json" in assets and "ckpt_latest.pt" in assets:
                            print(f"[QUEUE] ({idx}/{len(jobs)}) Skip completed run {j_name} ({j_tag})", flush=True)
                            continue
                        j_cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--skip-queue",
                            "--run-name", j_name,
                            "--robot", str(job.get("robot", args.robot)),
                            "--preset", str(job.get("preset", args.preset)),
                            "--storage", "github",
                            "--gh-repo", args.gh_repo,
                            "--gh-dataset-tag", args.gh_dataset_tag,
                            "--gh-token-env", args.gh_token_env,
                            "--dog-profile", str(job.get("dog_profile", "baseline")),
                            "--dog-wm-input", str(job.get("dog_wm_input", args.dog_wm_input)),
                            "--total-iterations", str(job.get("total_iterations", args.total_iterations)),
                            "--checkpoint-interval", str(job.get("checkpoint_interval", args.checkpoint_interval)),
                            "--max-hours", str(job.get("max_hours", args.max_hours)),
                        ]
                        if job.get("dog_delay_ms") not in (None, ""):
                            j_cmd.extend(["--dog-delay-ms", str(job["dog_delay_ms"])])
                        if job.get("eval_holdout", True):
                            j_cmd.append("--eval-holdout")
                        print(f"\n[QUEUE] ({idx}/{len(jobs)}) Launching {j_name} (profile={job.get('dog_profile')}, delay_ms={job.get('dog_delay_ms')})", flush=True)
                        res = subprocess.run(j_cmd, cwd=REPO_ROOT, env=os.environ.copy())
                        if res.returncode != 0:
                            raise SystemExit(res.returncode)
                    print("\n[QUEUE] All queued jobs finished!", flush=True)
                    return
    else:
        print(f"[INFO] Storage: drive ({args.drive_root})", flush=True)

    drive_mounted = storage_mode == "drive" and args.drive_root.parent.exists()
    log_root = args.log_root or (args.drive_root / "logs" if drive_mounted else Path("/content/runs"))
    warp_cache = args.warp_cache or (
        args.drive_root / "warp_cache" if drive_mounted else Path("/content/.cache/warp")
    )
    log_root.mkdir(parents=True, exist_ok=True)
    warp_cache.mkdir(parents=True, exist_ok=True)

    archive_candidates: list[Path] = []
    if args.archive is not None:
        archive_candidates.append(args.archive)
    archive_candidates.extend(
        [
            Path(f"/content/gh_cache/{args.robot}_npz.tar"),
            Path(f"/content/{args.robot}_npz.tar"),
            args.drive_root / f"{args.robot}_npz.tar",
            args.drive_root / "data" / f"{args.robot}_npz.tar",
            args.drive_root.parent / f"{args.robot}_npz.tar",
        ]
    )
    dataset_info = prepare_dataset(
        args.robot,
        archive_candidates,
        verify_sha=not args.skip_sha_verify,
        gh_store=gh_store,
        gh_dataset_tag=args.gh_dataset_tag,
    )

    venv_bin = REPO_ROOT / ".venv" / "bin"
    sm_train = venv_bin / "sm-train"
    py_exe = venv_bin / "python"
    if not sm_train.is_file():
        raise FileNotFoundError(f"sm-train not found at {sm_train}; run uv sync first.")

    env = os.environ.copy()
    env["WARP_CACHE_PATH"] = str(warp_cache)
    env["MUJOCO_GL"] = "egl"
    env["PYTHONUNBUFFERED"] = "1"
    env["DOG_PROFILE"] = args.dog_profile
    env["DOG_WM_INPUT"] = args.dog_wm_input
    if args.dog_delay_ms.strip():
        env["DOG_DELAY_MS"] = args.dog_delay_ms.strip()
    else:
        env.pop("DOG_DELAY_MS", None)
    print(
        f"[INFO] Dog actuator profile: DOG_WM_INPUT={args.dog_wm_input} DOG_PROFILE={env['DOG_PROFILE']} "
        f"DOG_DELAY_MS={env.get('DOG_DELAY_MS', '(default)')}",
        flush=True,
    )
    # 子进程（sm-train / eval_benchmark）不需要访问 GitHub Token，避免暴露给无关子进程
    env.pop(args.gh_token_env, None)

    run_dir = log_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "train_colab.log"
    ckpt_latest = run_dir / "ckpt_latest.pt"

    if gh_store is not None and not ckpt_latest.is_file() and (not args.no_auto_resume or args.eval_only):
        if gh_store.download_asset(run_tag, "ckpt_latest.pt", ckpt_latest):
            print(f"[INFO] Restored ckpt_latest.pt from GitHub Release {run_tag}", flush=True)

    num_envs = args.num_envs or preset.num_envs
    wm_batch = args.wm_batch_size or preset.wm_batch_size
    pi_batch = args.policy_batch_size or preset.policy_batch_size

    started_at = time.time()
    resumed_from: str | None = None
    sync_worker: CheckpointSyncWorker | None = None
    if gh_store is not None and not args.eval_only:
        sync_worker = CheckpointSyncWorker(gh_store, run_dir, run_tag, args.run_name)
        sync_worker.start()

    try:
        if not args.eval_only:
            cmd = [
                str(sm_train),
                "--run-name",
                args.run_name,
                "--robot",
                args.robot,
                "--log-root",
                str(log_root),
                "--data.npz-dir",
                f"data/npz/{args.robot}",
                "--data.manifest",
                f"data/npz/{args.robot}/manifest.csv",
                "--data.group",
                "train,hard",
                "--env.clip-weight-alpha",
                "0.5",
                "--env.static-bin-factor",
                "0.25",
                "--env.num-envs",
                str(num_envs),
                "--wm-trainer.batch-size",
                str(wm_batch),
                "--policy-trainer.batch-size",
                str(pi_batch),
                "--schedule.total-iterations",
                str(args.total_iterations),
                "--schedule.log-interval",
                str(args.log_interval),
                "--schedule.checkpoint-interval",
                str(args.checkpoint_interval),
                "--schedule.lr-decay-fraction",
                "1.0",
            ]
            if preset.tf32:
                cmd.append("--tf32")
            if args.max_hours is not None and args.max_hours > 0:
                cmd.extend(["--schedule.max-hours", str(args.max_hours)])
            if ckpt_latest.is_file() and not args.no_auto_resume:
                resumed_from = str(ckpt_latest)
                cmd.extend(["--resume", resumed_from])
                print(f"[INFO] Auto-resuming from existing checkpoint: {ckpt_latest}", flush=True)

            rc = run_stream(cmd, cwd=REPO_ROOT, env=env, log_file=log_file)
            if rc != 0:
                raise SystemExit(rc)

        if args.eval_holdout or args.eval_only:
            if not ckpt_latest.is_file():
                raise FileNotFoundError(f"checkpoint not found for evaluation: {ckpt_latest}")
            eval_cmd = [
                str(py_exe),
                "scripts/eval_benchmark.py",
                "--ckpt",
                str(ckpt_latest),
                "--npz-dir",
                f"data/npz/{args.robot}",
                "--manifest",
                f"data/npz/{args.robot}/manifest.csv",
                "--group",
                "holdout",
                "--num-envs",
                str(preset.eval_num_envs),
            ]
            rc = run_stream(eval_cmd, cwd=REPO_ROOT, env=env, log_file=log_file)
            if rc != 0:
                raise SystemExit(rc)

        ckpt_sha = sha256_file(ckpt_latest) if ckpt_latest.is_file() else None
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": args.run_name,
            "robot": args.robot,
            "dog_profile": args.dog_profile,
            "dog_wm_input": args.dog_wm_input,
            "dog_delay_ms": args.dog_delay_ms.strip() or ("100" if args.dog_profile != "baseline" else "0"),
            "storage_mode": storage_mode,
            "gh_repo": args.gh_repo if storage_mode == "github" else None,
            "gh_run_tag": run_tag if storage_mode == "github" else None,
            "source_revision": git_revision(REPO_ROOT),
            "gpu": gpu_info,
            "preset": asdict(preset),
            "effective_sizes": {
                "num_envs": num_envs,
                "wm_batch_size": wm_batch,
                "policy_batch_size": pi_batch,
            },
            "total_iterations": args.total_iterations,
            "max_hours": args.max_hours,
            "resumed_from": resumed_from,
            "dataset": dataset_info,
            "log_root": str(log_root),
            "warp_cache_path": str(warp_cache),
            "checkpoint": str(ckpt_latest) if ckpt_latest.is_file() else None,
            "checkpoint_sha256": ckpt_sha,
            "elapsed_seconds": round(time.time() - started_at, 1),
        }
        meta_path = run_dir / "colab_run_meta.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        if sync_worker is not None:
            sync_worker.stop_and_flush()
        elif gh_store is not None and args.eval_only:
            for artifact in (run_dir / "train_colab.log", run_dir / "colab_run_meta.json"):
                if artifact.is_file():
                    gh_store.upload_asset(tag=run_tag, local_path=artifact, release_title=f"Colab Run: {args.run_name}")

    print("\n================ COLAB RUN SUMMARY ================", flush=True)
    print(f"storage:    {storage_mode}", flush=True)
    if storage_mode == "github":
        print(f"gh_release: https://github.com/{args.gh_repo}/releases/tag/{run_tag}", flush=True)
    print(f"run_dir:    {run_dir}", flush=True)
    print(f"checkpoint: {ckpt_latest}", flush=True)
    print(f"ckpt_sha:   {ckpt_sha}", flush=True)
    print(f"meta_file:  {meta_path}", flush=True)
    print("Reminder: disconnect and delete runtime when finished to stop Compute Unit billing.", flush=True)


if __name__ == "__main__":
    main()
