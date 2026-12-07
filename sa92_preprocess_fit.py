#!/usr/bin/env python3
"""
SA92 原始 FITS 亮场全链路预处理：Bias / Dark / Flat 线性定标 → 2×2 binning →
逐帧体检 → Astroalign 对齐 → 局部天光 + 逐帧流量归一化 → Sigma-Clipped 叠加。

与 `sa92_preprocess_stack.py`（JPG 版）的关系
------------------------------------------------
* 本脚本**只**处理 uint16 线性 ADU 的原始 FITS，不做反伽马、不改动 JPG 版脚本；
* 逐帧体检（星数 / FWHM / 椭圆率 / PA 轴向圆统计散度 / 拖线判据）、参考帧选择、
  Astroalign 对齐、局部天光测量、逐帧乘性流量归一化、sigma-clipped 叠加
  全部**直接 import 复用** `sa92_preprocess_stack.py` 里的实现，避免两份口径漂移。

物理口径
--------
1. MasterBias：N 帧 Bias 的逐像元 sigma-clipped median（float32）。
2. 暗电流：dark_current_per_sec = (Dark − MasterBias) / Dark.exptime，
   亮场按自己的 EXPTIME 扣除：raw − MasterBias − dark_current_per_sec · EXPTIME。
3. 平场：现成 MasterFlat 的尺寸（6393×9576）比亮场（6388×9576）高 5 行，
   先按亮场尺寸重采样/裁剪并**重新归一化到中值 1**，低于 --flat-min 的像元置 NaN。
   平场只做乘性形状改正，不影响零点（零点由标准星定标）。
4. 饱和掩膜：在**原始 uint16** 上判定（raw >= --sat-threshold），binning 时取 2×2 any，
   对齐时用最近邻 warp（order=0），最后与"所有帧都无有效数据"的边界并一次。
5. 2×2 binning：先裁到目标尺寸（6388→6384 = 2×3192，9576→4788 = 2×4788，
   默认 --crop-mode center 即上下各裁 2 行），再取 2×2 均值，输出严格 4788×3192，
   与 wcs_B.fits / wcs_V.fits 的 IMAGEW=4788 / IMAGEH=3192 完全一致。

与 JPG 版体检口径的一处**有意偏差**（FITS 专用）
--------------------------------------------------
`estimate_frame_quality()` 在 ±12 px 框里用二阶矩估 FWHM。对 JPG（星像 FWHM≈10 px、
噪声 1.8/255）够用；对本项目 FITS（2.6"/px、FWHM≈5 px、背景 σ≈66 ADU）会因为
"天光残差 δ × Σx²/Σf 直接加到方差"把低信噪比星的方差抬爆，中值 FWHM 被抬到
12.5 px（实测），而亮且未饱和的星只有 5.1 px。因此本脚本：

* 仍然调用 `estimate_frame_quality()` 取星数/背景/检测表（复用）；
* 仍然调用 `measure_shape()` 取椭圆率与 PA 轴向圆统计（复用，取样框缩到 ±8 px）；
* FWHM 改用 `measure_fwhm_core()`（亮/未饱和/孤立星 + r≤5 px 二阶矩）作为
  主口径，并把 `measure_fwhm_cog()`（生长曲线半通量半径×2）与旧口径一起写进
  QC，三者并列便于人工核对 PSF 的"核心 + 强翼"结构。

用法
----
  python ./sa92_preprocess_fit.py --band B \
      --bias-dir ./Asiair_20261205_215858 \
      --dark ./Asiair/Dark_300.0s_Bin1_20261205-215810_40.1deg_0001.fit \
      --lights-dir ./Asiair_20261205_213012 \
      --flat ./ping/MasterFlat_B.fits \
      --out-dir ./dsh_fit --qc-csv ./dsh_fit/qc_B.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import warnings
from pathlib import Path

import astroalign as aa
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from PIL import Image
from skimage.transform import warp as sk_warp

# 逐帧体检 / 对齐 / 叠加的实现全部复用 JPG 版脚本，保持两条链路同一口径。
from sa92_preprocess_stack import (
    TRAIL_ELLIP,
    TRAIL_SCATTER_DEG,
    ascii_safe,
    estimate_flux_scales,
    estimate_frame_quality,
    measure_shape,
)

BIN_FACTOR = 2
# 本项目滤光片轮编号：B = FILTER 2，V = FILTER 3（见原始 FITS 头）
FILTER_BY_BAND = {"B": 2, "V": 3}
DEFAULT_SAT_THRESHOLD = 65000.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SA92 原始 FITS 亮场 Bias/Dark/Flat 线性定标 + 2×2 binning + 对齐叠加"
    )
    p.add_argument("--lights-dir", type=Path, required=True, help="亮场 FITS 所在目录")
    p.add_argument("--flat", type=Path, required=True, help="MasterFlat FITS 路径")
    p.add_argument("--bias-dir", type=Path, required=True, help="Bias FITS 所在目录")
    p.add_argument("--dark", type=Path, required=True, help="Dark FITS 路径（单帧或已合成）")
    p.add_argument("--band", type=str, required=True, help="波段名称 (B / V)")
    p.add_argument("--out-dir", type=Path, default=Path("dsh_fit"), help="输出目录")
    p.add_argument("--pattern", type=str, default="*.fit", help="帧文件通配符（默认 *.fit）")
    p.add_argument("--sat-threshold", type=float, default=DEFAULT_SAT_THRESHOLD,
                   help="原始 uint16 饱和阈值 (默认 65000)")
    p.add_argument("--flat-min", type=float, default=0.2,
                   help="归一化平场有效下限，低于该值置 NaN (默认 0.2)")
    p.add_argument("--bias-sigma", type=float, default=3.0, help="MasterBias 合成 sigma (默认 3.0)")
    p.add_argument("--bias-iters", type=int, default=3, help="MasterBias sigma-clip 迭代次数 (默认 3)")
    p.add_argument("--bias-chunk-rows", type=int, default=512,
                   help="MasterBias 合成的行分块（控制内存，默认 512 行）")
    p.add_argument("--crop-mode", choices=["center", "top", "bottom"], default="center",
                   help="binning 前裁掉多余额外行/列的位置 (默认 center，即上下各半)")
    p.add_argument("--target-shape", type=int, nargs=2, default=(3192, 4788),
                   metavar=("H", "W"),
                   help="binning 后的目标尺寸 (默认 3192 4788，与 wcs_B/V.fits 的 "
                        "IMAGEH/IMAGEW 一致；6388 行会被裁到 6384 再 2×2 平均)")
    p.add_argument("--no-resize-flat", action="store_true",
                   help="禁止自动重采样平场（尺寸不一致时直接报错）")
    p.add_argument("--max-fwhm", type=float, default=12.0,
                   help="单帧最大允许中值 FWHM (像素，默认 12.0)")
    p.add_argument("--min-stars", type=int, default=8, help="单帧最少检测星数 (默认 8)")
    p.add_argument("--max-ellipticity", type=float, default=None,
                   help="单帧允许的最大中值椭圆率；默认 None = 只告警不剔除")
    p.add_argument("--sigma-clip", type=float, default=3.0, help="叠加 sigma-clipping 阈值")
    p.add_argument("--combine", type=str, default="mean", choices=["mean", "median"],
                   help="sigma-clipping 后的叠加方式 (默认 mean)")
    p.add_argument("--scale-frames", action=argparse.BooleanOptionalAction, default=True,
                   help="叠加前按孤立亮星中值流量比做逐帧乘性流量归一化 (默认开启)")
    p.add_argument("--scale-min-stars", type=int, default=5,
                   help="流量归一化至少需要的匹配孤立亮星数 (默认 5)")
    p.add_argument("--scale-range", type=float, nargs=2, default=(0.5, 2.0),
                   metavar=("LO", "HI"), help="逐帧流量比允许范围 (默认 0.5 2.0)")
    p.add_argument("--qc-csv", type=Path, default=None, help="逐帧体检结果 CSV 路径")
    p.add_argument("--check-only", action="store_true",
                   help="只做定标与逐帧体检，不执行对齐叠加")
    p.add_argument("--reuse-calib", action=argparse.BooleanOptionalAction, default=True,
                   help="若输出目录已有输入签名一致的 MasterBias/DarkCurrent 则直接复用")
    p.add_argument("--limit", type=int, default=0,
                   help="调试用：只处理前 N 帧 (0 = 全部)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# 输入清单与缓存签名
# --------------------------------------------------------------------------- #
def list_fits(directory: Path, pattern: str) -> list[Path]:
    if not directory.is_dir():
        raise SystemExit(f"[错误] 目录不存在: {directory}")
    files = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not files:
        raise SystemExit(f"[错误] 在 {directory} 未找到匹配 {pattern} 的 FITS 文件")
    return files


def header_of(path: Path) -> fits.Header:
    with fits.open(path) as hdul:
        return hdul[0].header.copy()


def input_signature(paths: list[Path], extra: str = "") -> str:
    """输入文件的 (名字, 大小, mtime) 哈希：文件没变就能安全复用合成结果。"""
    h = hashlib.sha1()
    for p in sorted(map(Path, paths)):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}|".encode())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def check_kind(path: Path, expect: str) -> None:
    """只做提示：ASIAIR 的 IMAGETYP 有时缺失，不能因为缺键就拒绝处理。"""
    hdr = header_of(path)
    kind = str(hdr.get("IMAGETYP", "")).strip().lower()
    if kind and expect.lower() not in kind:
        print(f"[警告] {path.name} 的 IMAGETYP={kind!r}，期望包含 {expect!r}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# MasterBias / Dark
# --------------------------------------------------------------------------- #
def build_master_bias(
    paths: list[Path], sigma: float, maxiters: int, chunk_rows: int
) -> tuple[np.ndarray, int]:
    """逐像元 sigma-clipped median 合成 MasterBias（float32，按行分块控制内存）。

    9 帧 × 6388 × 9576 的 float32 堆栈是 2.2 GB，一次性做 sigma_clipped_stats
    还会再复制好几份；这里按行分块，单片峰值约 0.5 GB。
    """
    shape = fits.getdata(paths[0]).shape
    stack = np.empty((len(paths), *shape), dtype=np.uint16)
    for i, p in enumerate(paths):
        data = fits.getdata(p)
        if data.shape != shape:
            raise SystemExit(f"[错误] Bias 尺寸不一致: {p.name} {data.shape} != {shape}")
        stack[i] = np.asarray(data, dtype=np.uint16)

    master = np.empty(shape, dtype=np.float32)
    n_rejected = 0
    for y0 in range(0, shape[0], chunk_rows):
        y1 = min(y0 + chunk_rows, shape[0])
        block = stack[:, y0:y1, :].astype(np.float32)
        med = np.median(block, axis=0)
        for _ in range(max(0, maxiters)):
            dev = np.abs(block - med[None, :, :])
            mad = np.median(dev, axis=0)
            # 1.4826·MAD 是 sigma 的稳健估计；下限 1e-3 ADU 防止全平块把阈值压成 0
            thr = np.maximum(sigma * 1.4826 * mad, 1e-3)
            reject = dev > thr[None, :, :]
            n_rejected += int(reject.sum())
            trimmed = np.where(reject, np.nan, block)
            new_med = np.nanmedian(trimmed, axis=0)
            med = np.where(np.isfinite(new_med), new_med, med)
            del dev, mad, reject, trimmed, new_med
        master[y0:y1] = med
        del block, med
    del stack
    return master, n_rejected


def load_or_build_master_bias(
    bias_paths: list[Path], args: argparse.Namespace, out_dir: Path
) -> tuple[np.ndarray, str]:
    sig = input_signature(bias_paths, extra=f"sigma={args.bias_sigma};it={args.bias_iters}")
    cache = out_dir / "MasterBias.fits"
    if args.reuse_calib and cache.exists():
        with fits.open(cache) as hdul:
            if str(hdul[0].header.get("SRCSIG", "")) == sig:
                bias = np.array(hdul[0].data, dtype=np.float32, copy=True)
                print(f"[校准] 复用已有 MasterBias: {cache} (输入签名 {sig})")
                return bias, sig
    print(f"[校准] 合成 MasterBias: {len(bias_paths)} 帧 sigma={args.bias_sigma} "
          f"iters={args.bias_iters}")
    bias, n_rej = build_master_bias(
        bias_paths, args.bias_sigma, args.bias_iters, args.bias_chunk_rows
    )
    print(f"[校准] MasterBias 中值={np.median(bias):.2f} 均值={bias.mean():.3f} "
          f"标准差={bias.std():.3f} ADU，sigma-clip 剔除样本 {n_rej} 个 "
          f"({100.0 * n_rej / (len(bias_paths) * bias.size):.3f}%)")
    hdr = fits.Header()
    hdr["NBIAS"] = (len(bias_paths), "Number of bias frames")
    hdr["BIASEXP"] = (float(header_of(bias_paths[0]).get("EXPTIME", 0.0)), "Bias exposure (s)")
    hdr["SIGCLIP"] = (float(args.bias_sigma), "Sigma used for per-pixel clipping")
    hdr["NITER"] = (int(args.bias_iters), "Sigma-clip iterations")
    hdr["SRCSIG"] = (sig, "Input signature (name/size/mtime hash)")
    hdr["BUNIT"] = ("ADU", "Data unit")
    hdr["HISTORY"] = "Per-pixel sigma-clipped median of bias frames (float32, chunked)"
    fits.PrimaryHDU(data=bias, header=hdr).writeto(cache, overwrite=True)
    print(f"[校准] MasterBias 已保存: {cache}")
    return bias, sig


def load_or_build_dark_current(
    dark_path: Path, master_bias: np.ndarray, bias_sig: str,
    args: argparse.Namespace, out_dir: Path,
) -> np.ndarray:
    hdr = header_of(dark_path)
    dark_exp = float(hdr.get("EXPTIME", 0.0))
    if not np.isfinite(dark_exp) or dark_exp <= 0:
        raise SystemExit(f"[错误] {dark_path.name} 缺少有效 EXPTIME")
    sig = input_signature([dark_path], extra=f"bias={bias_sig};exp={dark_exp}")
    cache = out_dir / "DarkCurrent.fits"
    if args.reuse_calib and cache.exists():
        with fits.open(cache) as hdul:
            if str(hdul[0].header.get("SRCSIG", "")) == sig:
                darkc = np.array(hdul[0].data, dtype=np.float32, copy=True)
                print(f"[校准] 复用已有 DarkCurrent: {cache} (输入签名 {sig})")
                return darkc
    if master_bias.shape != np.shape(fits.getdata(dark_path)):
        raise SystemExit("[错误] Dark 与 MasterBias 尺寸不一致")

    dark = np.array(fits.getdata(dark_path), dtype=np.float32, copy=True)
    check_kind(dark_path, "dark")
    darkc = (dark - master_bias) / dark_exp
    del dark
    med = float(np.median(darkc))
    print(f"[校准] 暗电流 = (Dark − MasterBias) / {dark_exp:.1f}s："
          f"中值={med:.6f} ADU/s，p99={np.percentile(darkc, 99):.6f} ADU/s，"
          f"最大={darkc.max():.4f} ADU/s")
    dh = fits.Header()
    dh["DARKEXP"] = (dark_exp, "Dark frame exposure (s)")
    dh["BIASSUB"] = (True, "Bias subtracted before scaling")
    dh["SRCSIG"] = (sig, "Input signature (name/size/mtime hash)")
    dh["BUNIT"] = ("ADU/s", "Dark current per second")
    dh["HISTORY"] = "(Dark - MasterBias) / DARKEXP, float32"
    fits.PrimaryHDU(data=darkc, header=dh).writeto(cache, overwrite=True)
    print(f"[校准] DarkCurrent 已保存: {cache}")
    return darkc


# --------------------------------------------------------------------------- #
# 平场
# --------------------------------------------------------------------------- #
def prepare_flat(
    flat_path: Path, target_shape: tuple[int, int], flat_min: float, allow_resize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """读入平场 → 匹配亮场尺寸 → 归一化到中值 1 → 无效像元置 NaN。

    与 JPG 版一致的地方：归一化后按 `flat_min` 掩膜，返回 (flat_norm, bad_mask)。
    不一致的地方：本项目的平场只比亮场高 5 行（6393 vs 6388），行方向做一次
    双线性重采样即可，列方向完全同尺寸（9576），不需要整体缩放。
    """
    flat = np.array(fits.getdata(flat_path), dtype=np.float32, copy=True)
    print(f"[平场] 已加载 {flat_path} (尺寸: {flat.shape[1]}x{flat.shape[0]})")
    if not np.all(np.isfinite(flat)):
        n_bad = int((~np.isfinite(flat)).sum())
        print(f"[警告] 平场含 {n_bad} 个非有限像元，已用中值填充后再归一化", file=sys.stderr)
        flat = np.where(np.isfinite(flat), flat, np.nanmedian(flat))

    fh, fw = flat.shape
    th, tw = target_shape
    if (fh, fw) != (th, tw):
        if not allow_resize:
            raise SystemExit(f"[错误] 平场尺寸 {(fh, fw)} 与亮场 {(th, tw)} 不一致")
        ratio_flat, ratio_light = fw / fh, tw / th
        if abs(ratio_flat - ratio_light) / max(ratio_light, 1e-6) > 0.02:
            raise SystemExit(
                f"[错误] 平场 {(fh, fw)} 与亮场 {(th, tw)} 长宽比差异 >2%，无法可靠重采样"
            )
        src = np.ascontiguousarray(flat, dtype=np.float32)
        resample = Image.BILINEAR if (fh != th or fw != tw) else Image.NEAREST
        resized = Image.fromarray(src, mode="F").resize((tw, th), resample=resample)
        flat = np.array(resized, dtype=np.float32, copy=True)
        del src, resized
        if fw == tw:
            print(f"[平场] 尺寸 ({fh}, {fw}) → ({th}, {tw})：仅行方向双线性重采样 "
                  f"(Δh={fh - th} 行)")
        else:
            print(f"[平场] 尺寸 ({fh}, {fw}) → ({th}, {tw})：整体重采样 "
                  f"({fw / tw:.4f}x, {fh / th:.4f}x)")

    valid = np.isfinite(flat) & (flat > 0)
    if valid.sum() == 0:
        raise SystemExit("[错误] 平场没有有效像元")
    med = float(np.median(flat[valid]))
    if med <= 0:
        raise SystemExit(f"[错误] 平场中值非正: {med}")
    flat /= med
    bad = (~np.isfinite(flat)) | (flat < flat_min)
    flat[bad] = np.nan
    print(f"[平场] 重新归一化：中值 {med:.4f} → 1.0；无效像元 "
          f"{int(bad.sum())} ({100.0 * bad.mean():.4f}%) 已置 NaN，有效像元中值="
          f"{np.nanmedian(flat):.4f}")
    return flat, bad


# --------------------------------------------------------------------------- #
# 裁切 + binning
# --------------------------------------------------------------------------- #
def _crop_slices(shape: tuple[int, int], factor: int, mode: str,
                 target_binned: tuple[int, int] | None = None):
    """算出裁到 target_binned×factor 所需要的切片。

    本项目的 WCS（wcs_B.fits / wcs_V.fits）是 4788×3192 的，所以 binning 后的尺寸
    **必须**严格等于它：6388 行虽然已经是偶数，仍要裁掉 4 行到 6384 才能得到 3192。
    """
    h, w = shape[-2], shape[-1]
    if target_binned is None:
        th, tw = h - h % factor, w - w % factor
    else:
        th, tw = target_binned[0] * factor, target_binned[1] * factor
        if th > h or tw > w:
            raise SystemExit(
                f"[错误] 目标 binning 尺寸 {target_binned} 需要 {th}x{tw} 原始像元，"
                f"但输入只有 {h}x{w}"
            )
    dy, dx = h - th, w - tw
    if mode == "top":
        y0, x0 = 0, 0
    elif mode == "bottom":
        y0, x0 = dy, dx
    else:  # center
        y0, x0 = dy // 2, dx // 2
    return (Ellipsis, slice(y0, y0 + th), slice(x0, x0 + tw)), (th, tw), (y0, x0)


def bin_mean(arr: np.ndarray, factor: int = BIN_FACTOR) -> np.ndarray:
    """2×2 均值（NaN 会传播：4 个像元里只要有一个无效，结果就是 NaN）。"""
    h, w = arr.shape
    out = arr.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    return out.astype(np.float32, copy=False)


def bin_any(arr: np.ndarray, factor: int = BIN_FACTOR) -> np.ndarray:
    """2×2 any（饱和/无效掩膜必须"宁可多标"，不能漏）。"""
    h, w = arr.shape
    return arr.reshape(h // factor, factor, w // factor, factor).any(axis=(1, 3))


def block_spread_pct(image: np.ndarray, block: int = 64) -> float:
    """背景大尺度结构的相对起伏 (p99−p1)/中值，用来看平场有没有把渐晕修正过头。"""
    h, w = image.shape
    hb, wb = h // block, w // block
    if hb < 2 or wb < 2:
        return float("nan")
    blocks = image[: hb * block, : wb * block].reshape(hb, block, wb, block)
    med = np.nanmedian(blocks, axis=(1, 3))
    med = med[np.isfinite(med)]
    if med.size == 0:
        return float("nan")
    m = float(np.median(med))
    if m == 0:
        return float("nan")
    return float(100.0 * (np.percentile(med, 99) - np.percentile(med, 1)) / abs(m))


# --------------------------------------------------------------------------- #
# 逐帧线性定标
# --------------------------------------------------------------------------- #
def calibrate_frame(
    raw: np.ndarray,
    exptime: float,
    master_bias: np.ndarray,
    dark_current: np.ndarray,
    flat: np.ndarray,
    sat_threshold: float,
    crop_mode: str,
    target_binned: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """线性定标 + 裁切 + 2×2 binning，返回 (binned, satmask_binned, bad_binned, info)。"""
    sat_raw = np.asarray(raw) >= sat_threshold

    data = np.array(raw, dtype=np.float32, copy=True)
    data -= master_bias
    data -= dark_current * np.float32(exptime)
    data /= flat                    # 平场 NaN 区自动传播为 NaN
    # inf/NaN 一律按无效处理，避免给后续 binning 与叠加注入假流量
    data[~np.isfinite(data)] = np.nan

    bad_full = (~np.isfinite(flat)) | (~np.isfinite(data))
    sl, crop_shape, (y0, x0) = _crop_slices(
        data.shape, BIN_FACTOR, crop_mode, target_binned
    )
    info = {
        "raw_shape": tuple(np.shape(raw)),
        "crop_shape": crop_shape,
        "crop_offset": (int(y0), int(x0)),
        "sat_raw_pixels": int(sat_raw.sum()),
    }

    binned = bin_mean(np.ascontiguousarray(data[sl]))
    sat_b = bin_any(np.ascontiguousarray(sat_raw[sl]))
    bad_b = bin_any(np.ascontiguousarray(bad_full[sl]))
    info["binned_shape"] = binned.shape
    return binned, sat_b, bad_b, info


# --------------------------------------------------------------------------- #
# 逐帧体检用到的稳健测量
#
# `estimate_frame_quality()` / `measure_shape()` 是 JPG 版的口径：在 ±12 px 的大框里
# 用二阶矩估 FWHM，框内天光取外边框中值。对 JPG（星像 FWHM≈10 px、噪声 1.8/255）
# 没问题；但对本项目 FITS 数据（2.6"/px、FWHM≈5 px、背景 σ≈66 ADU）会出现
# **低信噪比星把方差抬爆**的系统性偏差：Δsky·Σx²/Σf 直接加到 σ² 上，
# 中值 FWHM 被抬到 12.5 px（实测），而亮且未饱和的星只有 5.1 px。
#
# 所以这里额外提供两个只给 FITS 链路用的稳健量：
#   * measure_fwhm_core : 只用亮/未饱和/孤立星，小半径 (r≤r_mom) 二阶矩 → 核心 FWHM
#   * measure_fwhm_cog  : 通量生长曲线半通量半径 ×2 → 含翼的等效 FWHM
# 两者一起报，既给出可用于孔径选择的数值，也把"PSF 有很强翼"这件事显式暴露出来。
# 椭圆率/PA 仍走 measure_shape（复用，取样框保持 JPG 版默认 ±12 px，判据不用重标定），
# 但只喂"亮、未饱和、孤立"的星，避免低信噪比星把椭圆率稀释成 0。
# --------------------------------------------------------------------------- #
FWHM_MOM_RADIUS = 5.0   # 核心 FWHM 的二阶矩积分半径
FWHM_MIN_SEP = 25.0     # 孤立性：最近邻星至少这么远（像素）
QC_EDGE_MARGIN = 24     # 体检星离图像边界的最小距离（像素）
QC_SAT_WINDOW = 16      # 判定"星像附近有饱和像元"的窗口半宽（像素）


def select_qc_stars(sources, sat_mask: np.ndarray, shape: tuple[int, int],
                    max_stars: int = 40) -> tuple[list[int], np.ndarray, np.ndarray]:
    """挑"亮、未饱和、孤立、离边界远"的星做 PSF 体检。"""
    xcol = "x_centroid" if "x_centroid" in sources.colnames else "xcentroid"
    ycol = "y_centroid" if "y_centroid" in sources.colnames else "ycentroid"
    xs = np.asarray(sources[xcol], dtype=float)
    ys = np.asarray(sources[ycol], dtype=float)
    if "peak" in sources.colnames:
        rank = np.asarray(sources["peak"], dtype=float)
    elif "flux" in sources.colnames:
        rank = np.asarray(sources["flux"], dtype=float)
    else:
        rank = np.ones(len(xs))
    h, w = shape
    picked: list[int] = []
    for i in np.argsort(rank)[::-1]:
        xi, yi = int(round(xs[i])), int(round(ys[i]))
        if (xi < QC_EDGE_MARGIN or yi < QC_EDGE_MARGIN
                or xi >= w - QC_EDGE_MARGIN or yi >= h - QC_EDGE_MARGIN):
            continue
        if sat_mask[yi - QC_SAT_WINDOW:yi + QC_SAT_WINDOW + 1,
                     xi - QC_SAT_WINDOW:xi + QC_SAT_WINDOW + 1].any():
            continue
        d = np.hypot(xs - xs[i], ys - ys[i])
        d[i] = np.inf
        if d.min() < FWHM_MIN_SEP:
            continue
        picked.append(int(i))
        if len(picked) >= max_stars:
            break
    return picked, xs, ys


def _star_cut(image: np.ndarray, x: float, y: float, r_out: float):
    xi, yi = int(round(x)), int(round(y))
    R = int(np.ceil(r_out))
    if xi < R or yi < R or xi >= image.shape[1] - R or yi >= image.shape[0] - R:
        return None
    cut = np.asarray(image[yi - R:yi + R + 1, xi - R:xi + R + 1], dtype=np.float64)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    return cut, xx, yy, np.hypot(xx, yy), R


def measure_fwhm_core(image: np.ndarray, x: float, y: float,
                      r_mom: float = FWHM_MOM_RADIUS) -> float:
    """小半径二阶矩的核心 FWHM（天空取 r_mom+4 .. r_mom+8 的圆环中值）。"""
    got = _star_cut(image, x, y, r_mom + 8.0)
    if got is None:
        return float("nan")
    cut, xx, yy, rr, _ = got
    ann = (rr >= r_mom + 4.0) & (rr <= r_mom + 8.0)
    if not np.any(ann):
        return float("nan")
    net = cut - float(np.median(cut[ann]))
    m = rr <= r_mom
    total = float(net[m].sum())
    if total <= 0:
        return float("nan")
    cx = float((xx[m] * net[m]).sum() / total)
    cy = float((yy[m] * net[m]).sum() / total)
    var = 0.5 * (float((((xx[m] - cx) ** 2) * net[m]).sum() / total)
                 + float((((yy[m] - cy) ** 2) * net[m]).sum() / total))
    if not np.isfinite(var) or var <= 0:
        return float("nan")
    return float(2.3548 * np.sqrt(var))


def measure_fwhm_cog(image: np.ndarray, x: float, y: float,
                     r_max: float = 14.0) -> float:
    """通量生长曲线的半通量半径 ×2：对"核心 + 强翼"的 PSF 给出等效 FWHM。"""
    got = _star_cut(image, x, y, r_max + 6.0)
    if got is None:
        return float("nan")
    cut, _, _, rr, _ = got
    ann = (rr >= r_max + 2.0) & (rr <= r_max + 6.0)
    if not np.any(ann):
        return float("nan")
    net = cut - float(np.median(cut[ann]))
    radii = np.arange(0.5, r_max + 0.25, 0.25)
    cog = np.array([float(net[rr <= r].sum()) for r in radii])
    if cog[-1] <= 0:
        return float("nan")
    half = 0.5 * float(cog[-1])
    k = int(np.argmax(cog >= half))
    if k == 0:
        return float("nan")
    r_half = float(np.interp(half, [cog[k - 1], cog[k]], [radii[k - 1], radii[k]]))
    return float(2.0 * r_half)


def measure_psf(image: np.ndarray, sources, sat_mask: np.ndarray
                ) -> dict:
    """返回逐帧 PSF 体检字典（核心 FWHM / COG FWHM / 用的星数）。"""
    picked, xs, ys = select_qc_stars(sources, sat_mask, image.shape)
    core = np.array([measure_fwhm_core(image, xs[i], ys[i]) for i in picked])
    cog = np.array([measure_fwhm_cog(image, xs[i], ys[i]) for i in picked])
    out = {
        "n_psf_stars": int(len(picked)),
        "fwhm_core": float(np.nanmedian(core)) if np.isfinite(core).any() else float("nan"),
        "fwhm_cog": float(np.nanmedian(cog)) if np.isfinite(cog).any() else float("nan"),
    }
    return out


def write_qc(path: Path | None, rows: list[dict]) -> None:
    if path is None or not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[体检] 逐帧结果已写出: {path}")


# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    band = args.band.strip().upper()

    light_paths = list_fits(args.lights_dir, args.pattern)
    bias_paths = list_fits(args.bias_dir, args.pattern)
    if args.limit and args.limit > 0:
        light_paths = light_paths[: int(args.limit)]
        print(f"[调试] --limit {args.limit}：只处理 {len(light_paths)} 帧亮场", file=sys.stderr)

    print(f"=== SA92 FITS 预处理：{band} 波段 ===")
    print(f"[输入] 亮场 {len(light_paths)} 帧 ← {args.lights_dir}")
    print(f"[输入] Bias {len(bias_paths)} 帧 ← {args.bias_dir}")
    print(f"[输入] Dark ← {args.dark}")
    print(f"[输入] Flat ← {args.flat}")

    light_exp = float(header_of(light_paths[0]).get("EXPTIME", 0.0))
    expected_filter = FILTER_BY_BAND.get(band)
    frame_meta = []
    for p in light_paths:
        hdr = header_of(p)
        exp = float(hdr.get("EXPTIME", 0.0))
        flt = hdr.get("FILTER", None)
        try:
            flt_num = int(str(flt).strip())
        except (TypeError, ValueError):
            flt_num = None
        if expected_filter is not None and flt_num is not None and flt_num != expected_filter:
            print(f"[警告] {p.name} 的 FILTER={flt!r} 与 {band} 波段期望的 "
                  f"{expected_filter} 不一致", file=sys.stderr)
        if abs(exp - light_exp) > 1e-3:
            print(f"[警告] {p.name} 的 EXPTIME={exp}s 与首帧 {light_exp}s 不同；"
                  f"将按各自的 EXPTIME 扣除暗电流", file=sys.stderr)
        frame_meta.append({"path": p, "exptime": exp, "filter": flt})

    # ---- 校准帧 ----
    master_bias, bias_sig = load_or_build_master_bias(bias_paths, args, args.out_dir)
    dark_current = load_or_build_dark_current(
        args.dark, master_bias, bias_sig, args, args.out_dir
    )

    first_hdr = header_of(light_paths[0])
    first_shape = (int(first_hdr["NAXIS2"]), int(first_hdr["NAXIS1"]))
    flat, bad_flat = prepare_flat(
        args.flat, first_shape, args.flat_min, allow_resize=(not args.no_resize_flat)
    )
    _ = bad_flat  # 平场无效区已经以 NaN 形式进入数据流

    # ---- 逐帧定标 + 体检 ----
    qc_rows: list[dict] = []
    frames: list[np.ndarray] = []
    sat_masks: list[np.ndarray] = []
    frame_names: list[str] = []
    fwhm_list: list[float] = []
    exptimes: list[float] = []
    binned_shape: tuple[int, int] | None = None

    print("\n--- 逐帧线性定标 (Bias/Dark/Flat) + 2×2 binning + 体检 ---")
    for meta in frame_meta:
        path: Path = meta["path"]
        raw = fits.getdata(path)
        binned, sat_b, bad_b, info = calibrate_frame(
            raw, meta["exptime"], master_bias, dark_current, flat,
            args.sat_threshold, args.crop_mode, tuple(args.target_shape),
        )
        del raw
        if binned_shape is None:
            binned_shape = binned.shape
            print(f"[尺寸] 原始 {info['raw_shape'][1]}x{info['raw_shape'][0]} → "
                  f"裁剪偏移 {info['crop_offset']} → {info['crop_shape'][1]}"
                  f"x{info['crop_shape'][0]} → 2×2 均值 → "
                  f"{binned.shape[1]}x{binned.shape[0]}")
        elif binned.shape != binned_shape:
            print(f"[跳过] {path.name}: binning 后尺寸 {binned.shape} 与参考 "
                  f"{binned_shape} 不一致", file=sys.stderr)
            continue

        # 体检用"填了中值"的副本，形状/PA 统计只关心星像本身
        fill = float(np.nanmedian(binned))
        cal_clean = np.where(np.isfinite(binned), binned, fill)
        # 复用 JPG 版的星数/背景/检测表/椭圆率/PA 统计
        n_stars, fwhm_legacy, med_bg, std_bg, sources = estimate_frame_quality(cal_clean)
        bad_binned = sat_b | bad_b
        psf = measure_psf(cal_clean, sources, bad_binned) if sources is not None else {
            "n_psf_stars": 0, "fwhm_core": float("nan"), "fwhm_cog": float("nan")
        }
        fwhm = psf["fwhm_core"] if np.isfinite(psf["fwhm_core"]) else fwhm_legacy
        picked, _, _ = select_qc_stars(sources, bad_binned, cal_clean.shape) \
            if sources is not None else ([], None, None)
        shape_sources = sources[picked] if picked else sources
        ell, pa, pa_std = measure_shape(cal_clean, shape_sources)
        spread = block_spread_pct(np.where(np.isfinite(binned), binned, np.nan))

        keep = (n_stars >= args.min_stars) and np.isfinite(fwhm) and (fwhm <= args.max_fwhm)
        if args.max_ellipticity is not None and np.isfinite(ell) and ell > args.max_ellipticity:
            keep = False
        note = ""
        if not np.isfinite(fwhm):
            note = "FWHM 不可测"
        elif n_stars < args.min_stars:
            note = f"星数<{args.min_stars}"
        elif fwhm > args.max_fwhm:
            note = f"FWHM>{args.max_fwhm:g}px"
        elif not keep:
            note = "椭圆率超限"
        if np.isfinite(ell) and np.isfinite(pa_std) and ell > TRAIL_ELLIP and pa_std < TRAIL_SCATTER_DEG:
            note = (note + "; " if note else "") + "疑似拖线"

        status = "保留" if keep else "剔除"
        print(
            f"[{status}] {path.name[:40]:40s} | 星数={n_stars:4d} | "
            f"FWHM={fwhm:5.2f}px(COG {psf['fwhm_cog']:5.2f}/旧 {fwhm_legacy:5.2f}) | "
            f"背景={med_bg:8.2f}±{std_bg:6.2f} | 天大尺度={spread:5.1f}% | "
            f"饱和={info['sat_raw_pixels']:5d} | 椭圆率={ell:4.2f} "
            f"PA={pa:+6.1f}°(±{pa_std:4.1f}°)" + (f" ← {note}" if note else "")
        )
        qc_rows.append({
            "frame": path.name,
            "n_stars": int(n_stars),
            "n_psf_stars": int(psf["n_psf_stars"]),
            "fwhm_px": round(float(fwhm), 3) if np.isfinite(fwhm) else None,
            "fwhm_cog_px": round(float(psf["fwhm_cog"]), 3)
            if np.isfinite(psf["fwhm_cog"]) else None,
            "fwhm_legacy_px": round(float(fwhm_legacy), 3)
            if np.isfinite(fwhm_legacy) else None,
            "bg_med": round(float(med_bg), 3),
            "bg_std": round(float(std_bg), 3),
            "bg_block_spread_pct": round(spread, 2) if np.isfinite(spread) else None,
            "ellipticity": round(float(ell), 4) if np.isfinite(ell) else None,
            "pa_deg": round(float(pa), 2) if np.isfinite(pa) else None,
            "pa_scatter_deg": round(float(pa_std), 2) if np.isfinite(pa_std) else None,
            "sat_pixels_raw": int(info["sat_raw_pixels"]),
            "sat_pixels_binned": int(sat_b.sum()),
            "sat_pixels_binned_frac_pct": round(100.0 * float(sat_b.mean()), 4),
            "flat_bad_pixels": int(bad_b.sum()),
            "exptime_s": round(float(meta["exptime"]), 3),
            "kept": bool(keep),
            "note": note,
        })
        if keep:
            frames.append(binned)
            sat_masks.append(sat_b | bad_b)
            frame_names.append(path.name)
            fwhm_list.append(float(fwhm))
            exptimes.append(float(meta["exptime"]))
        else:
            del binned, cal_clean

    write_qc(args.qc_csv, qc_rows)

    if not frames:
        print("[错误] 没有通过质量筛选的亮场帧，请放宽 --max-fwhm / --min-stars。",
              file=sys.stderr)
        return 1

    if args.check_only:
        n_bad = sum(1 for r in qc_rows if not r["kept"])
        print(f"\n[体检] 共 {len(qc_rows)} 帧：保留 {len(frames)} 帧，剔除 {n_bad} 帧；"
              f"--check-only 已启用，不执行叠加。")
        return 0

    # 校准帧已经用完，先把三大帧放掉（约 0.7 GB），叠加阶段才有余量做大数组
    del master_bias, dark_current, flat

    # ---- 参考帧与对齐（与 JPG 版完全同一套逻辑）----
    ref_idx = int(np.argmin(fwhm_list))
    ref_img = frames[ref_idx]
    ref_clean = np.nan_to_num(ref_img, nan=float(np.nanmedian(ref_img)))
    print(f"\n[参考帧] 选用 {frame_names[ref_idx]} (FWHM={fwhm_list[ref_idx]:.2f}px)")

    aligned_stack: list[np.ndarray] = []
    aligned_sat: list[np.ndarray] = []
    aligned_valid: list[np.ndarray] = []
    ref_stack_idx: int | None = None
    align_ok: dict[str, bool] = {name: False for name in frame_names}

    for i, (cal, smask, name) in enumerate(zip(frames, sat_masks, frame_names)):
        if i == ref_idx:
            ref_stack_idx = len(aligned_stack)
            aligned_stack.append(cal)
            aligned_sat.append(smask)
            aligned_valid.append(np.isfinite(cal))
            align_ok[name] = True
            continue
        try:
            src_ma = np.ma.MaskedArray(np.nan_to_num(cal, nan=0.0), mask=(~np.isfinite(cal)))
            # 图像与饱和掩膜必须用同一个 transform
            transform, _ = aa.find_transform(np.nan_to_num(cal, nan=0.0), ref_clean)
            aligned, footprint = aa.apply_transform(
                transform, src_ma, ref_clean, propagate_mask=True
            )
            # 掩膜是类别量，必须最近邻 warp（order=3 会把 0/1 插成中间值）
            sat_float = sk_warp(
                np.ascontiguousarray(smask, dtype=np.float32),
                inverse_map=transform.inverse,
                output_shape=ref_clean.shape,
                order=0, mode="constant", cval=0.0, clip=True, preserve_range=True,
            )
            aligned_data = np.array(aligned.data, dtype=np.float32, copy=True)
            valid_mask = (~np.asarray(footprint, dtype=bool)) & np.isfinite(aligned_data)
            aligned_data[~valid_mask] = np.nan
            aligned_stack.append(aligned_data)
            aligned_sat.append((np.asarray(sat_float) > 0.5) & valid_mask)
            aligned_valid.append(valid_mask)
            align_ok[name] = True
            print(f"[对齐] {name[:44]:44s} -> 成功 "
                  f"(Δ=({transform.translation[0]:+.2f}, {transform.translation[1]:+.2f}) px)")
        except Exception as exc:  # noqa: BLE001 - 单帧失败不应中断整批
            print(f"[警告] {name} 对齐失败并跳过: {exc}", file=sys.stderr)

    if not aligned_stack or ref_stack_idx is None:
        print("[错误] 没有可叠加的帧（全部对齐失败）。", file=sys.stderr)
        return 1

    stack_arr = np.stack(aligned_stack, axis=0)
    valid_arr = np.stack(aligned_valid, axis=0)
    sat_union = np.any(np.stack(aligned_sat, axis=0), axis=0) | (~np.any(valid_arr, axis=0))
    del aligned_stack, aligned_sat, aligned_valid
    print(f"[叠加] 实际参与叠加 {stack_arr.shape[0]} 帧，有效像元占比 "
          f"{100.0 * float(np.mean(np.any(valid_arr, axis=0))):.2f}%，"
          f"饱和/无效并集 {int(sat_union.sum())} px")

    ref_bg = float(np.nanmedian(ref_img))
    scales = np.ones(stack_arr.shape[0], dtype=np.float32)
    n_scale_stars = 0
    if args.scale_frames:
        scales, n_scale_stars = estimate_flux_scales(
            stack_arr, valid_arr, ref_stack_idx, fwhm_list[ref_idx], ref_clean,
            scale_range=tuple(args.scale_range), min_stars=args.scale_min_stars,
        )
        if n_scale_stars >= args.scale_min_stars:
            print(f"[流量定标] 用 {n_scale_stars} 颗孤立亮星测中值流量比: "
                  + ", ".join(f"{n[:28]}={s:.4f}" for n, s in zip(frame_names, scales)))
        else:
            print(f"[流量定标] 关闭（可用星数 {n_scale_stars} < {args.scale_min_stars}）")

    # 先减本帧背景 → 乘流量比 → 加回参考帧背景
    for k in range(stack_arr.shape[0]):
        frame_bg = float(np.nanmedian(stack_arr[k][valid_arr[k]]))
        if not np.isfinite(frame_bg):
            frame_bg = ref_bg
        row = stack_arr[k]
        row -= frame_bg
        row *= scales[k]
        row += ref_bg

    masked_stack = np.ma.MaskedArray(
        stack_arr, mask=(~valid_arr) | (~np.isfinite(stack_arr))
    )
    with warnings.catch_warnings():
        # 全无效像元所在列会触发 "Mean of empty slice"/"All-NaN slice"，
        # 结果本来就是 NaN，与 JPG 版行为一致，这里只是不让日志被刷屏。
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_arr, med_arr, _ = sigma_clipped_stats(
            masked_stack, sigma=args.sigma_clip, maxiters=5, axis=0
        )
    combined = med_arr if args.combine == "median" else mean_arr
    stacked = np.ma.filled(
        np.ma.array(combined, mask=np.ma.getmaskarray(combined)), np.nan
    ).astype(np.float32)
    del masked_stack, stack_arr, valid_arr

    out_fits = args.out_dir / f"stacked_{band}.fits"
    out_sat = args.out_dir / f"stacked_{band}_satmask.fits"

    hdr = fits.Header()
    hdr["FILTER"] = (band, "Photometric band")
    hdr["NCOMBINE"] = (len(frame_names), "Number of combined light frames")
    hdr["COMBINE"] = (args.combine.upper(), "Stacking method after sigma clipping")
    hdr["FWHM_MED"] = (round(float(np.median(fwhm_list)), 3), "Median FWHM in binned pixels")
    cog_med = float(np.nanmedian([r["fwhm_cog_px"] for r in qc_rows
                                  if r["fwhm_cog_px"] is not None])) \
        if any(r["fwhm_cog_px"] is not None for r in qc_rows) else float("nan")
    if np.isfinite(cog_med):
        hdr["FWHMCOG"] = (round(cog_med, 3), "Median curve-of-growth FWHM (pixel)")
    hdr["EXPTIME"] = (round(float(np.median(exptimes)), 4), "Median light exposure (s)")
    hdr["BUNIT"] = ("ADU", "Linear ADU after bias/dark/flat, 2x2 mean")
    hdr["CALSTAT"] = ("Bias+Dark+Flat", "Linear calibration applied to raw uint16")
    hdr["BINFACT"] = (BIN_FACTOR, "2x2 mean binning after calibration")
    hdr["CROP"] = (args.crop_mode, "Where extra rows/cols were cropped")
    hdr["SATTHR"] = (float(args.sat_threshold), "Raw ADU saturation threshold")
    hdr["FLATMIN"] = (float(args.flat_min), "Flat validity lower limit")
    hdr["DARKEXP"] = (float(header_of(args.dark).get("EXPTIME", 0.0)), "Dark exposure (s)")
    hdr["FLUXSCL"] = (bool(args.scale_frames and n_scale_stars >= args.scale_min_stars),
                      "Per-frame flux scaling applied")
    hdr["NSCALST"] = (int(n_scale_stars), "Isolated stars used for flux scaling")
    hdr["SIGCLIP"] = (float(args.sigma_clip), "Sigma clipping for the stack")
    for idx, (name, s) in enumerate(zip(frame_names, scales)):
        hdr[f"F{idx}NAME"] = ascii_safe(name)[:52]
        hdr["HISTORY"] = f"frame {idx} flux_scale={float(s):.5f}"
    hdr["HISTORY"] = "raw uint16 -> bias/dark/flat -> 2x2 mean -> align -> sigclip stack"
    hdr["HISTORY"] = "sat mask: raw ADU>=SATTHR, 2x2 any, warp order=0, OR all-invalid"

    fits.PrimaryHDU(data=stacked, header=hdr).writeto(out_fits, overwrite=True)
    fits.PrimaryHDU(data=sat_union.astype(np.uint8), header=hdr).writeto(out_sat, overwrite=True)

    # QC 最终版：补上对齐状态与流量比
    for row in qc_rows:
        name = row["frame"]
        row["aligned"] = bool(align_ok.get(name, False)) if row["kept"] else False
        if name in frame_names:
            row["flux_scale"] = round(float(scales[frame_names.index(name)]), 5)
        else:
            row["flux_scale"] = None
    write_qc(args.qc_csv, qc_rows)

    finite = np.isfinite(stacked)
    _, sk_med, sk_std = sigma_clipped_stats(stacked[finite], sigma=3.0)
    print(f"\n[叠加] 背景中值={sk_med:.3f} ADU，噪声={sk_std:.3f} ADU，"
          f"NaN 像元={int((~finite).sum())} ({100.0 * float(np.mean(~finite)):.3f}%)")
    print(f"[完成] 叠加图像已保存: {out_fits}  形状={stacked.shape[1]}x{stacked.shape[0]}")
    print(f"[完成] 饱和掩膜已保存: {out_sat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
