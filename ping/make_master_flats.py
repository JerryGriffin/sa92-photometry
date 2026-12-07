#!/usr/bin/env python3
"""从平场 JPG 合成 32-bit float Master Flat FITS（默认 B/、V/ 两个波段）。

与旧版的区别：

1. **内容级去重**：同一张平场被相机/微信重复导出时，文件名不同但字节完全相同
   （本项目 V 波段的 `2026-11-28 174403.jpg` 与 `174410.jpg` 就是同一张）。
   重复帧会让它在 7 帧中值里被计两次票，等效权重翻倍。这里按 SHA-256 去重，
   只使用内存中的副本，**绝不删除磁盘上的任何文件**，重复被跳过时打印 `[警告]`。
2. **0 值像元按无效处理**：旧版 `np.clip(arr, 1.0, 255.0)` 把 0 -> 1，
   再过 gamma=2.2 就变成 0.0039^2.2 ≈ 1.6e-6 的"假信号"，看起来像极暗平场，
   实际是坏点/镜头盖/压缩伪影。现在把 `arr <= 0` 掩成 NaN 并用 `np.nanmedian`。
3. **极端比值诊断**：归一化后统计比值 <0.2 或 >5.0 的像元数，用来判断平场里
   是否混进了亮星、杂物或坏帧（正常渐晕平场应该几乎全部落在 0.5–2 之间）。

用法：
  python ping/make_master_flats.py [--gamma 2.2]
  python ping/make_master_flats.py --flats-dir ./ping --out-dir ./ping

  --flats-dir 是**根目录**，下面必须有 B/ 与 V/ 两个子目录；
  两个参数默认都等于脚本自身所在目录，所以直接运行不需要带任何参数。
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

JPG_SUFFIXES = {".jpg", ".jpeg"}
# 中值叠加按行分块，避免一次性对 (N, 61M) 的整幅立方体做 nanmedian
# （61M 像元打底就是 ~1.5 GB float32，nanmedian 还会再复制一份）。
MEDIAN_CHUNK_ROWS = 256
# 归一化后认为"离谱"的比值区间，仅用于诊断打印
EXTREME_LOW = 0.2
EXTREME_HIGH = 5.0

DEFAULT_DIR = Path(__file__).resolve().parent


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """流式计算文件 SHA-256（25 MB 的平场 JPG 也不会占额外内存）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def list_flat_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"平场目录不存在: {folder}")
    files = sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in JPG_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No JPG files found in {folder}")
    return files


def dedupe_by_content(files: list[Path]) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """按 SHA-256 去重。返回 (唯一文件, [(被跳过的重复文件, 首次出现的文件)])。

    只操作内存中的文件列表，不移动、不删除磁盘上的任何东西。
    """
    seen: dict[str, Path] = {}
    unique: list[Path] = []
    duplicates: list[tuple[Path, Path]] = []
    for path in files:
        digest = sha256_of(path)
        first = seen.get(digest)
        if first is not None:
            duplicates.append((path, first))
            print(
                f"[警告] 跳过重复平场 {path.name}：与 {first.name} 内容完全相同 "
                f"(SHA-256={digest[:16]}…)，同一张只计一票。磁盘文件保留不动。"
            )
            continue
        seen[digest] = path
        unique.append(path)
    return unique, duplicates


def read_linear_frame(path: Path, gamma: float) -> tuple[np.ndarray, int, int]:
    """读一帧平场 JPG → 线性化并归一化到中值 1.0。

    返回 (归一化线性帧, 无效/0 值像元数, 比值离谱像元数)。失效像元为 NaN。
    """
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32)

    # 0 值与非有限值都是"没有光信息"，必须掩成 NaN，不能 clip 成 1.0 再乘 gamma。
    invalid = (~np.isfinite(arr)) | (arr <= 0.0)
    lin = np.where(invalid, np.nan, arr / 255.0).astype(np.float32)
    if gamma != 1.0:
        # NaN 在 power 下自动保持 NaN，不需要额外处理
        lin = np.power(lin, np.float32(gamma))

    med = float(np.nanmedian(lin))
    if not np.isfinite(med) or med <= 0.0:
        raise ValueError(f"{path.name} 线性化后中值为 {med}，无法归一化")
    lin /= np.float32(med)

    finite = np.isfinite(lin)
    n_extreme = int(np.count_nonzero(
        finite & ((lin < EXTREME_LOW) | (lin > EXTREME_HIGH))
    ))
    return lin, int(np.count_nonzero(invalid)), n_extreme


def combine_master_flat(folder: Path, gamma: float) -> tuple[np.ndarray, int, dict]:
    """中值叠加一个波段的平场。返回 (master, 实际参与帧数, 诊断信息)。"""
    files = list_flat_files(folder)
    unique, duplicates = dedupe_by_content(files)
    print(f"[平场] {folder}: 磁盘 {len(files)} 帧 → 去重后 {len(unique)} 帧参与叠加")

    stack: np.ndarray | None = None
    per_frame: list[dict] = []
    for i, path in enumerate(unique):
        lin, n_invalid, n_extreme = read_linear_frame(path, gamma)
        if stack is None:
            stack = np.empty((len(unique),) + lin.shape, dtype=np.float32)
        elif lin.shape != stack.shape[1:]:
            raise ValueError(
                f"{path.name} 尺寸 {lin.shape} 与首帧 {stack.shape[1:]} 不一致"
            )
        stack[i] = lin
        per_frame.append({
            "file": path.name,
            "invalid_px": n_invalid,
            "extreme_px": n_extreme,
        })
        print(
            f"  [{i + 1}/{len(unique)}] {path.name:26s} "
            f"0值/无效={n_invalid:>8d}  比值<{EXTREME_LOW}或>{EXTREME_HIGH}={n_extreme:>8d}"
        )
    assert stack is not None

    # 分块 nanmedian：整幅立方体直接 nanmedian 会在 61M 像元的真实数据上吃掉几 GB 内存。
    h, w = stack.shape[1], stack.shape[2]
    master = np.empty((h, w), dtype=np.float32)
    for r0 in range(0, h, MEDIAN_CHUNK_ROWS):
        r1 = min(r0 + MEDIAN_CHUNK_ROWS, h)
        master[r0:r1] = np.nanmedian(stack[:, r0:r1, :], axis=0)
    del stack

    med = float(np.nanmedian(master))
    if not np.isfinite(med) or med <= 0.0:
        raise ValueError(f"master flat 中值为 {med}，无法归一化")
    master /= np.float32(med)

    finite = np.isfinite(master)
    n_low = int(np.count_nonzero(finite & (master < EXTREME_LOW)))
    n_high = int(np.count_nonzero(finite & (master > EXTREME_HIGH)))
    n_nan = int(np.count_nonzero(~finite))
    total = int(master.size)
    diag = {
        "n_disk": len(files),
        "n_used": len(unique),
        "n_dup": len(duplicates),
        "duplicates": [(str(b.name), str(a.name)) for b, a in duplicates],
        "invalid_px": int(sum(f["invalid_px"] for f in per_frame)),
        "extreme_low_px": n_low,
        "extreme_high_px": n_high,
        "nan_px": n_nan,
        "total_px": total,
        "per_frame": per_frame,
    }
    print(
        f"[诊断] 归一化 master 比值 <{EXTREME_LOW}: {n_low} px "
        f"({100.0 * n_low / max(total, 1):.4f}%), "
        f">{EXTREME_HIGH}: {n_high} px ({100.0 * n_high / max(total, 1):.4f}%), "
        f"NaN: {n_nan} px ({100.0 * n_nan / max(total, 1):.4f}%)"
    )
    if n_low or n_high:
        print(
            f"[警告] 归一化平场存在 {n_low + n_high} 个极端比值像元"
            f"（<{EXTREME_LOW} 或 >{EXTREME_HIGH}），请检查平场里是否混入亮星/杂物/坏帧"
        )
    return master, len(unique), diag


def save_fits(data: np.ndarray, out_path: Path, filt: str, n_frames: int,
              gamma: float, diag: dict | None = None) -> None:
    hdu = fits.PrimaryHDU(data=data)
    hdr = hdu.header
    hdr["IMAGETYP"] = ("MASTER FLAT", "Type of frame")
    hdr["FILTER"] = (filt, "Filter band")
    hdr["NCOMBINE"] = (n_frames, "Number of combined flat frames")
    hdr["GAMMACOR"] = (gamma, "Inverse gamma applied to 8-bit JPG")
    if diag is not None:
        hdr["NFRAMES"] = (int(diag["n_disk"]), "JPG frames found on disk")
        hdr["NDUP"] = (int(diag["n_dup"]), "Identical frames skipped (SHA-256)")
        hdr["NINVALID"] = (int(diag["invalid_px"]), "0-valued/invalid raw pixels masked")
        hdr["LOWRATIO"] = (int(diag["extreme_low_px"]), f"Pixels with normalized flat < {EXTREME_LOW}")
        hdr["HIRATIO"] = (int(diag["extreme_high_px"]), f"Pixels with normalized flat > {EXTREME_HIGH}")
    hdr["HISTORY"] = "Linearized from 8-bit JPG, 0-valued pixels masked as NaN, normalized by median."
    hdr["HISTORY"] = "Identical frames de-duplicated by SHA-256 content hash (no files deleted)."
    hdr["HISTORY"] = "Median-combined with np.nanmedian (chunked along rows)."
    hdu.writeto(out_path, overwrite=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build 32-bit float Master Flat FITS from B/ and V/ folders."
    )
    parser.add_argument("--gamma", type=float, default=2.2,
                        help="Inverse gamma for JPG linearization (default: 2.2)")
    parser.add_argument("--flats-dir", type=Path, default=DEFAULT_DIR,
                        help="平场根目录（其下须有 B/ 与 V/ 子目录，默认: 脚本所在目录）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR,
                        help="MasterFlat_*.fits 输出目录（默认: 脚本所在目录）")
    args = parser.parse_args()

    flats_dir = Path(args.flats_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[路径] 平场根目录: {flats_dir}")
    print(f"[路径] 输出目录  : {out_dir}")

    for filt in ("B", "V"):
        master, n, diag = combine_master_flat(flats_dir / filt, args.gamma)
        out_path = out_dir / f"MasterFlat_{filt}.fits"
        save_fits(master, out_path, filt, n, args.gamma, diag)
        print(
            f"Saved {out_path.name} | shape={master.shape} | N={n} "
            f"(disk {diag['n_disk']}, dup {diag['n_dup']}) | "
            f"min={np.nanmin(master):.4f}, med={np.nanmedian(master):.4f}, "
            f"max={np.nanmax(master):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
