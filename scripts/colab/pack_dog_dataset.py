"""将本地重定向好的四足动作库打包为 Google Colab / Drive 可上传的归档文件，并生成 SHA-256 校验清单。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import tarfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FILES = ("manifest.csv",)
EXCLUDED_DIRS = {"preview", "__pycache__"}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """流式计算文件的 SHA-256 摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(npz_dir: Path) -> tuple[list[Path], Counter[str], int]:
    """校验动作目录完整性，返回待打包文件列表、分组统计及 .npz 数量。"""
    if not npz_dir.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {npz_dir}")
    for name in REQUIRED_FILES:
        if not (npz_dir / name).is_file():
            raise FileNotFoundError(f"required file missing: {npz_dir / name}")

    group_counts: Counter[str] = Counter()
    with (npz_dir / "manifest.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("keep") == "1":
                group_counts[row.get("group", "unknown")] += 1

    files: list[Path] = []
    for path in sorted(npz_dir.rglob("*")):
        rel = path.relative_to(npz_dir)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        if path.is_file():
            files.append(path)

    npz_count = sum(1 for p in files if p.suffix == ".npz")
    if npz_count == 0:
        raise RuntimeError(f"no .npz clips found under {npz_dir}")
    return files, group_counts, npz_count


def pack_dataset(robot: str, npz_dir: Path, output: Path) -> tuple[Path, Path, str]:
    """将动作目录打包为非压缩 tar（.npz 本身已压缩，非压缩 tar 打包和云端解压最快）。"""
    files, group_counts, npz_count = inspect_dataset(npz_dir)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 归档根目录以机器人名命名（如 dog/manifest.csv, dog/*.npz），解压到 data/npz/ 即对齐仓库结构。
    with tarfile.open(output, "w") as tar:
        for path in files:
            arcname = (Path(robot) / path.relative_to(npz_dir)).as_posix()
            tar.add(path, arcname=arcname, recursive=False)

    digest = sha256_file(output)
    sha_path = output.with_name(f"{output.name}.sha256")
    sha_path.write_text(f"{digest}  {output.name}\n", encoding="utf-8")

    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"[OK] archive:  {output} ({size_mb:.2f} MB)")
    print(f"[OK] checksum: {sha_path}")
    print(f"[OK] sha256:   {digest}")
    print(f"[OK] files:    {len(files)} total ({npz_count} .npz)")
    if group_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(group_counts.items()))
        print(f"[OK] manifest keep=1 groups: {summary} (total={sum(group_counts.values())})")
    return output, sha_path, digest


def verify_archive(archive: Path) -> None:
    """根据同目录下的 .sha256 文件校验归档完整性。"""
    sha_path = archive.with_name(f"{archive.name}.sha256")
    if not archive.is_file():
        raise FileNotFoundError(f"archive not found: {archive}")
    if not sha_path.is_file():
        raise FileNotFoundError(f"checksum file not found: {sha_path}")

    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = sha256_file(archive).lower()
    if actual != expected:
        raise ValueError(f"sha256 mismatch for {archive.name}: expected {expected}, got {actual}")
    print(f"[OK] verified {archive.name}: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack a retargeted quadruped motion dataset for Google Colab / Google Drive."
    )
    parser.add_argument("--robot", default="dog", help="robot name under data/npz/ (default: dog)")
    parser.add_argument(
        "--npz-dir",
        type=Path,
        default=None,
        help="dataset directory (default: data/npz/<robot>)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output tar path (default: out/colab/<robot>_npz.tar)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="only verify an existing archive against its .sha256 file",
    )
    args = parser.parse_args()

    npz_dir = args.npz_dir or (REPO_ROOT / "data" / "npz" / args.robot)
    output = args.output or (REPO_ROOT / "out" / "colab" / f"{args.robot}_npz.tar")

    if args.verify_only:
        verify_archive(output)
        return
    pack_dataset(args.robot, npz_dir, output)


if __name__ == "__main__":
    main()
