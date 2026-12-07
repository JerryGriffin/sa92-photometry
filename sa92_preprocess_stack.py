#!/usr/bin/env python3
"""
SA92 亮场 JPG 线性化、平场 FITS 校正、质量筛选、亚像素对齐与 Sigma-Clipped 叠加脚本。
纯命令行工具，适用于 Windows PowerShell (`python` / `py`) 与 Linux/macOS。

本版修掉的几个物理/数值问题（都与"看起来能跑，结论是错的"有关）：

1. **位置角（PA）缠绕**：二阶矩给的 PA 是轴向量，25° 与 −155° 是同一个方向。
   旧代码直接对未折叠的 PA 取 `np.std`，符号一翻就得到 100°+ 的"离散度"，
   真正的系统性拖线（V 波段 PA≈−155°）反而判不出来。现在先折叠到 [−90, 90)，
   再用**倍角**做圆统计（`0.5·deg(√(−2 ln R))`），拖线帧的 scatter 会掉到几度。
2. **局部天光**：星像测光/形状测量原来减整幅图的中值，背景有梯度时椭圆率与
   位置角都被背景斜率污染。改成减每个取样框**外边框**的 sigma-clipped 中值。
3. **重复的 DAOStarFinder 调用**：`estimate_frame_quality()` 里已经检测过一遍，
   `main()` 又用同样参数检测第二遍（一大半的体检时间白花）。现在把 sources
   一起返回，形状测量直接复用。
4. **饱和掩膜的 warp**：`aa.apply_transform` 固定 order=3，会把 0/1 掩膜插值成
   0.2/0.4 这类中间值；而且它把"单帧平移后的边界 footprint"混进饱和掩膜，
   5 帧叠加后边界被越描越宽。现在掩膜用 `skimage.transform.warp(order=0)`，
   边界只在最终 `sat_union` 里用"所有帧都无有效数据"统一并一次。
5. **逐帧乘性流量差**：平场只校正形状，不校正整体透过率/曝光差。叠加前用
   参考帧里的孤立亮星测中值流量比（限制在 [0.5, 2.0]），再做
   `(帧 − 帧背景) × scale + 参考帧背景`。
6. **`raw <= 0`**：`np.clip(raw, 1.0, 255.0)` 把 0 抬高到 1 再线性化，
   等于给坏点/暗角注入假流量。现在按无效像元（NaN）处理。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import astroalign as aa
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from PIL import ExifTags, Image
from skimage.transform import warp as sk_warp

# 局部天光：取样框最外圈几行/列做 sigma-clipped 中值
LOCAL_SKY_BORDER = 3
# 形状测量的取样半宽（±12 px；FWHM≈9 px 时 ±9 已经明显截断星像）
SHAPE_BOX = 12
# 拖线判据
TRAIL_ELLIP = 0.15
TRAIL_SCATTER_DEG = 25.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SA92 亮场 JPG 线性化、平场校正与对齐叠加 (CLI)"
    )
    parser.add_argument(
        "--lights-dir",
        type=Path,
        required=True,
        help="亮场 JPG 所在目录",
    )
    parser.add_argument(
        "--flat",
        type=Path,
        required=True,
        help="已处理的 Master Flat FITS 文件路径",
    )
    parser.add_argument(
        "--band",
        type=str,
        required=True,
        help="波段名称 (例如 B 或 V)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("sa92_output"),
        help="输出目录 (默认: ./sa92_output)",
    )
    parser.add_argument(
        "--gamma",
        type=str,
        default="2.2",
        help="JPG 反伽马线性化模式: 数值 (如 2.2)、srgb 或 1.0 (默认: 2.2)",
    )
    parser.add_argument(
        "--channel",
        type=str,
        default="pil_l",
        choices=["pil_l", "luma", "gray", "r", "g", "b"],
        help="从 RGB JPG 提取单通道方式: pil_l(与平场脚本一致)/luma/gray/r/g/b (默认: pil_l)",
    )
    parser.add_argument(
        "--sat-threshold",
        type=float,
        default=250.0,
        help="原始 8-bit JPG 饱和判定阈值 (默认: 250.0)",
    )
    parser.add_argument(
        "--flat-min",
        type=float,
        default=0.2,
        help="归一化平场有效像素下限，低于该值将掩膜为 NaN (默认: 0.2)",
    )
    parser.add_argument(
        "--no-resize-flat",
        action="store_true",
        help="禁用自动重采样平场（默认当平场与亮场长宽比一致时自动缩放到亮场尺寸）",
    )
    parser.add_argument(
        "--max-ellipticity",
        type=float,
        default=None,
        help="单帧允许的最大中值椭圆率 (0~1)。默认 None = 只告警不剔除；"
             "本项目 V 波段叠加图椭圆率 0.25，若设 0.15 会把 5 帧全剔掉，慎用",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只做逐帧质量体检（星数/FWHM/椭圆率/背景）并打印表格，不叠加",
    )
    parser.add_argument(
        "--qc-csv",
        type=Path,
        default=None,
        help="把逐帧体检结果写到 CSV（可选）",
    )
    parser.add_argument(
        "--max-fwhm",
        type=float,
        default=12.0,
        help="单帧最大允许中值半高全宽 (像素)，超出则剔除 (默认: 12.0)",
    )
    parser.add_argument(
        "--min-stars",
        type=int,
        default=8,
        help="单帧最少检测星点数，少于该值则剔除 (默认: 8)",
    )
    parser.add_argument(
        "--sigma-clip",
        type=float,
        default=3.0,
        help="叠加时 sigma-clipping 阈值 (默认: 3.0)",
    )
    parser.add_argument(
        "--combine",
        type=str,
        default="mean",
        choices=["mean", "median"],
        help="sigma-clipping 后的叠加方式: mean 或 median (默认: mean)",
    )
    parser.add_argument(
        "--scale-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="叠加前按孤立亮星中值流量比做逐帧乘性流量归一化 (默认: 开启；"
             "用 --no-scale-frames 关闭)",
    )
    parser.add_argument(
        "--scale-min-stars",
        type=int,
        default=5,
        help="流量归一化至少需要的匹配孤立亮星数 (默认: 5)",
    )
    parser.add_argument(
        "--scale-range",
        type=float,
        nargs=2,
        default=(0.5, 2.0),
        metavar=("LO", "HI"),
        help="逐帧流量比的允许范围，超出则截断并告警 (默认: 0.5 2.0)",
    )
    return parser.parse_args()


def centroid_cols(table) -> tuple[str, str]:
    xcol = "x_centroid" if "x_centroid" in table.colnames else "xcentroid"
    ycol = "y_centroid" if "y_centroid" in table.colnames else "ycentroid"
    return xcol, ycol


def extract_exif_exposure(img: Image.Image) -> float | None:
    try:
        exif = img.getexif()
        if not exif:
            return None
        for tag_id, value in exif.items():
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            if tag == "ExposureTime":
                return float(value)
    except Exception:
        return None
    return None


def linearize_jpg_array(arr_01: np.ndarray, gamma_mode: str) -> np.ndarray:
    mode = gamma_mode.strip().lower()
    if mode == "srgb":
        linear = np.where(
            arr_01 <= 0.04045,
            arr_01 / 12.92,
            np.power((arr_01 + 0.055) / 1.055, 2.4),
        )
        return linear.astype(np.float32)
    gamma_val = float(mode)
    if gamma_val == 1.0:
        return arr_01.astype(np.float32)
    return np.power(np.clip(arr_01, 0.0, 1.0), gamma_val).astype(np.float32)


def load_light_jpg(
    path: Path, channel: str, gamma_mode: str, sat_threshold: float
) -> tuple[np.ndarray, np.ndarray, float | None]:
    with Image.open(path) as img:
        exptime = extract_exif_exposure(img)
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        if channel == "pil_l":
            raw = np.asarray(img.convert("L"), dtype=np.float32)
        elif channel == "r":
            raw = rgb[:, :, 0]
        elif channel == "g":
            raw = rgb[:, :, 1]
        elif channel == "b":
            raw = rgb[:, :, 2]
        elif channel == "gray":
            raw = np.mean(rgb, axis=2)
        else:  # luma (ITU-R BT.709)
            raw = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    sat_mask = np.any(rgb >= sat_threshold, axis=2)
    # raw <= 0 是"没有信号"（坏点 / 全黑 / 压缩伪影），不是 1/255 的暗信号。
    # 旧代码 clip 到 [1, 255] 会给这些像元注入假流量，压平场前先把它们变成 NaN。
    raw01 = np.where(raw > 0.0, raw / 255.0, np.nan).astype(np.float32)
    linear = linearize_jpg_array(raw01, gamma_mode)
    linear = linear * 255.0
    return linear, sat_mask, exptime


def load_normalized_flat(flat_path: Path, flat_min: float) -> tuple[np.ndarray, np.ndarray]:
    with fits.open(flat_path) as hdul:
        flat = np.array(hdul[0].data, dtype=np.float32, copy=True)

    valid = np.isfinite(flat) & (flat > 0)
    med = float(np.median(flat[valid]))
    if med <= 0:
        raise ValueError(f"平场中值非正: {med}")
    flat_norm = flat / med
    bad_flat = (~np.isfinite(flat_norm)) | (flat_norm < flat_min)
    flat_norm[bad_flat] = np.nan
    return flat_norm, bad_flat


def match_flat_to_shape(
    flat_norm: np.ndarray,
    bad_flat: np.ndarray,
    target_shape: tuple[int, int],
    flat_min: float,
    allow_resize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if flat_norm.shape == target_shape:
        return flat_norm, bad_flat

    fh, fw = flat_norm.shape
    th, tw = target_shape
    if not allow_resize:
        raise ValueError(f"平场尺寸 {flat_norm.shape} 与亮场 {target_shape} 不一致。")

    ratio_flat = fw / fh
    ratio_light = tw / th
    if abs(ratio_flat - ratio_light) / max(ratio_light, 1e-6) > 0.02:
        raise ValueError(
            f"平场尺寸 {flat_norm.shape} 与亮场 {target_shape} 长宽比差异过大，无法自动缩放。"
        )

    fill_val = float(np.nanmedian(flat_norm))
    flat_filled = np.where(np.isfinite(flat_norm), flat_norm, fill_val).astype(np.float32)
    resample_mode = (
        Image.Resampling.BOX if (fh > th and fw > tw) else Image.Resampling.BILINEAR
    )
    resized = np.array(
        Image.fromarray(flat_filled, mode="F").resize((tw, th), resample=resample_mode),
        dtype=np.float32,
        copy=True,
    )
    resized = resized / float(np.median(resized[np.isfinite(resized) & (resized > 0)]))
    new_bad = (~np.isfinite(resized)) | (resized < flat_min)
    resized[new_bad] = np.nan
    print(
        f"[警告] 平场尺寸 ({fh}, {fw}) 与亮场 ({th}, {tw}) 存在约 {fw/tw:.2f}x 比例差异，"
        f"已自动重采样平场至 ({th}, {tw})。"
    )
    return resized, new_bad


def border_pixels(shape: tuple[int, int], border: int = LOCAL_SKY_BORDER) -> np.ndarray:
    """取样框最外圈（上/下/左/右各 border 行/列）的布尔掩膜。"""
    h, w = shape
    b = max(1, min(int(border), max(1, min(h, w) // 3)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True
    return mask


def local_sky(cut: np.ndarray, border: int = LOCAL_SKY_BORDER) -> float:
    """取样框外边框的 sigma-clipped 中值（局部天光）。

    整幅图的 `np.nanmedian(image)` 在有背景梯度/月照/薄云时会把星像周围的
    局部天光估错，二阶矩因此系统性偏大或偏向某个方向。
    """
    vals = cut[border_pixels(cut.shape, border)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    _, med, _ = sigma_clipped_stats(vals, sigma=3.0, maxiters=5)
    if not np.isfinite(med):
        return float(np.median(vals))
    return float(med)


def axial_pa_stats(pas_deg: list[float]) -> tuple[float, float]:
    """把轴向位置角列表折叠到 [−90, 90) 并返回 (折叠后圆均值, 轴向散布角)。

    PA 是**轴向**量：θ 与 θ+180° 等价，−155° 与 +25° 是同一个方向。
    1. 先折叠：((θ + 90) mod 180) − 90 → [−90, 90)
    2. 再用倍角 2θ 做圆统计（把 0°/180° 接缝粘起来）：
       R̄ = |mean(exp(i·2θ))|，圆标准差 = √(−2 ln R̄)（弧度，对应 2θ），
       折算回 θ 只需再乘 1/2。
    这样"所有星像都沿同一轴向拖线"会得到接近 0 的散布，
    而"每颗星方向随机"或"配准残差"会得到几十度。
    """
    arr = np.asarray(pas_deg, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    folded = ((arr + 90.0) % 180.0) - 90.0
    two = np.radians(2.0 * folded)
    s = float(np.mean(np.sin(two)))
    c = float(np.mean(np.cos(two)))
    pa_mean = 0.5 * float(np.degrees(np.arctan2(s, c)))
    # arctan2 半角可能给出 +90，归一化回 [−90, 90)
    pa_mean = ((pa_mean + 90.0) % 180.0) - 90.0
    r_bar = float(np.hypot(s, c))
    if r_bar >= 1.0:
        scatter = 0.0
    else:
        scatter = 0.5 * float(np.degrees(np.sqrt(-2.0 * np.log(max(r_bar, 1e-12)))))
    return pa_mean, scatter


def measure_shape(
    image: np.ndarray, sources, box: int = SHAPE_BOX
) -> tuple[float, float, float]:
    """
    用二阶矩估计星像的中值椭圆率与位置角（轴向）。

    返回 (椭圆率中值, 位置角中值(度, 折叠到 [−90,90)), 位置角轴向散布(度))。
    椭圆率 = 1 − b/a（0 = 圆）。拖线会让它显著变大且 PA 一致；
    配准/旋转残差则 PA 随视场位置变化、散布很大。
    每个取样框减的是**局部**天光（外边框 sigma-clipped 中值），不是整幅图中值。
    """
    if sources is None or len(sources) == 0:
        return float("nan"), float("nan"), float("nan")
    xcol, ycol = centroid_cols(sources)
    h, w = image.shape
    ells: list[float] = []
    pas: list[float] = []
    for row in sources:
        x0 = int(round(row[xcol]))
        y0 = int(round(row[ycol]))
        if x0 - box < 0 or x0 + box + 1 > w or y0 - box < 0 or y0 + box + 1 > h:
            continue
        raw = image[y0 - box: y0 + box + 1, x0 - box: x0 + box + 1]
        if not np.all(np.isfinite(raw)):
            continue
        cut = raw - local_sky(raw)
        cut = np.clip(cut, 0.0, None)
        total = float(cut.sum())
        if total <= 0:
            continue
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        cx = float((xx * cut).sum() / total)
        cy = float((yy * cut).sum() / total)
        vx = float(((xx - cx) ** 2 * cut).sum() / total)
        vy = float(((yy - cy) ** 2 * cut).sum() / total)
        vxy = float(((xx - cx) * (yy - cy) * cut).sum() / total)
        ev, evec = np.linalg.eigh([[vx, vxy], [vxy, vy]])
        if ev[1] <= 0:
            continue
        ells.append(1.0 - np.sqrt(max(ev[0], 1e-6) / ev[1]))
        pas.append(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
        if len(ells) >= 80:
            break
    if not ells:
        return float("nan"), float("nan"), float("nan")
    pa_mean, pa_scatter = axial_pa_stats(pas)
    return float(np.median(ells)), pa_mean, pa_scatter


def estimate_frame_quality(
    image: np.ndarray,
) -> tuple[int, float, float, float, object]:
    """
    单帧体检：星数 / 中值 FWHM / 全局背景与噪声 / **检测表本身**。

    返回 (n_stars, fwhm, med_bg, std_bg, sources)。把 sources 一起返回，
    调用方（main）就不用再跑一遍完全相同的 DAOStarFinder —— 那是纯粹的双倍耗时。
    sources 可能为 None（无星/噪声为 0 的退化身情形）。
    """
    finite_mask = np.isfinite(image)
    _mean_bg, med_bg, std_bg = sigma_clipped_stats(image[finite_mask], sigma=3.0)
    if std_bg <= 0:
        return 0, float("inf"), float(med_bg), float(std_bg), None

    daofind = DAOStarFinder(fwhm=4.0, threshold=6.0 * std_bg)
    sources = daofind(np.nan_to_num(image - med_bg, nan=0.0))
    if sources is None or len(sources) == 0:
        return 0, float("inf"), float(med_bg), float(std_bg), None

    xcol, ycol = centroid_cols(sources)
    fwhms: list[float] = []
    h, w = image.shape
    # 取样框 ±12 px（原 ±9 对 FWHM≈9 px 的星像已明显截断，会把 FWHM 低估）
    box = SHAPE_BOX
    for row in sources:
        x0 = int(round(row[xcol]))
        y0 = int(round(row[ycol]))
        if x0 - box < 0 or x0 + box + 1 > w or y0 - box < 0 or y0 + box + 1 > h:
            continue
        raw = image[y0 - box: y0 + box + 1, x0 - box: x0 + box + 1]
        if not np.all(np.isfinite(raw)):
            continue
        # 同一个局部天光规则：框外边框 sigma-clipped 中值，而不是全局 med_bg
        cut = np.clip(raw - local_sky(raw), 0.0, None)
        total = float(np.sum(cut))
        if total <= 0:
            continue
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        cx = float(np.sum(xx * cut) / total)
        cy = float(np.sum(yy * cut) / total)
        var_x = float(np.sum(((xx - cx) ** 2) * cut) / total)
        var_y = float(np.sum(((yy - cy) ** 2) * cut) / total)
        sigma_eff = np.sqrt(max(0.5 * (var_x + var_y), 0.1))
        fwhm = 2.3548 * sigma_eff
        if 1.2 <= fwhm <= 25.0:
            fwhms.append(fwhm)

    if not fwhms:
        return len(sources), float("inf"), float(med_bg), float(std_bg), sources
    return (len(sources), float(np.median(fwhms)), float(med_bg),
            float(std_bg), sources)


def estimate_flux_scales(
    stack: np.ndarray,
    valid: np.ndarray,
    ref_idx: int,
    fwhm: float,
    ref_clean: np.ndarray,
    scale_range: tuple[float, float] = (0.5, 2.0),
    min_stars: int = 5,
    max_stars: int = 40,
) -> tuple[np.ndarray, int]:
    """
    用参考帧里最亮的孤立星，测每帧相对参考帧的**中值流量比**（乘性透过率/曝光差）。

    返回 (scales, 实际用到的星数)。scales[ref_idx] 恒为 1。
    只做乘性改正（平场已经修好了形状），并且限制在 scale_range 内防止误伤。
    """
    n_frames = stack.shape[0]
    ones = np.ones(n_frames, dtype=np.float32)
    if n_frames < 2:
        return ones, 0

    finite = np.isfinite(ref_clean)
    _m, med, std = sigma_clipped_stats(ref_clean[finite], sigma=3.0)
    if not np.isfinite(std) or std <= 0:
        return ones, 0
    tab = DAOStarFinder(fwhm=max(float(fwhm), 1.5), threshold=20.0 * std)(
        np.nan_to_num(ref_clean - med, nan=0.0)
    )
    if tab is None or len(tab) == 0:
        return ones, 0
    if "flux" in tab.colnames:
        tab.sort("flux")
        tab.reverse()
    xcol, ycol = centroid_cols(tab)
    xs = np.asarray(tab[xcol], dtype=float)
    ys = np.asarray(tab[ycol], dtype=float)

    r_ap = max(3.0, 2.5 * float(fwhm))
    r_in, r_out = r_ap + 3.0, r_ap + 9.0
    ri = int(np.ceil(r_out)) + 1
    h, w = ref_clean.shape

    box_len = 2 * ri + 1
    yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
    rr = np.hypot(xx, yy)
    ap_mask = rr <= r_ap
    ann_mask = (rr >= r_in) & (rr <= r_out)
    if not ap_mask.any() or not ann_mask.any():
        return ones, 0

    all_valid = np.all(valid, axis=0)
    net = np.full((n_frames, len(xs)), np.nan, dtype=np.float64)
    used = np.zeros(len(xs), dtype=bool)
    n_used = 0

    for j in range(len(xs)):
        x0, y0 = int(round(xs[j])), int(round(ys[j]))
        if x0 - ri < 0 or x0 + ri + 1 > w or y0 - ri < 0 or y0 + ri + 1 > h:
            continue
        d = np.hypot(xs - xs[j], ys - ys[j])
        d[j] = np.inf
        if np.min(d) < 3.0 * r_ap:          # 孤立性：邻居至少 3×r_ap
            continue
        if not np.all(all_valid[y0 - ri:y0 + ri + 1, x0 - ri:x0 + ri + 1]):
            continue
        ok = True
        for k in range(n_frames):
            box = stack[k, y0 - ri:y0 + ri + 1, x0 - ri:x0 + ri + 1]
            if box.shape != (box_len, box_len) or not np.all(np.isfinite(box)):
                ok = False
                break
            _, sky_med, _ = sigma_clipped_stats(box[ann_mask], sigma=3.0, maxiters=5)
            if not np.isfinite(sky_med):
                ok = False
                break
            net[k, j] = float(np.sum(box[ap_mask] - sky_med))
        used[j] = ok
        if ok:
            n_used += 1
            if n_used >= max_stars:
                break

    idx = np.where(used)[0]
    if len(idx) < min_stars:
        print(
            f"[警告] 可用于流量定标的孤立亮星只有 {len(idx)} 颗 "
            f"(< {min_stars})，跳过逐帧乘性流量归一化"
        )
        return ones, len(idx)

    ref_net = net[ref_idx, idx]
    positive = np.isfinite(ref_net) & (ref_net > 0)
    lo, hi = float(scale_range[0]), float(scale_range[1])
    scales = ones.copy()
    for k in range(n_frames):
        if k == ref_idx:
            continue
        ratio = np.full(len(idx), np.nan, dtype=np.float64)
        ratio[positive] = net[k, idx][positive] / ref_net[positive]
        good = ratio[np.isfinite(ratio) & (ratio > 0)]
        if good.size < min_stars:
            print(f"[警告] 帧 {k} 只有 {good.size} 颗星可用于流量比，保持 scale=1.0")
            continue
        s = float(np.median(good))
        if not np.isfinite(s) or s <= 0:
            continue
        if s < lo or s > hi:
            print(
                f"[警告] 帧 {k} 中值流量比 {s:.3f} 超出允许范围 [{lo}, {hi}]，已截断"
            )
            s = float(np.clip(s, lo, hi))
        scales[k] = s
    scales[ref_idx] = 1.0
    return scales, len(idx)


def ascii_safe(text: str) -> str:
    """FITS header 只能用可打印 ASCII；文件名里的中文必须转义掉，否则 writeto 直接抛错。"""
    return str(text).encode("ascii", "replace").decode("ascii")


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jpg_files = sorted(
        [
            p
            for p in args.lights_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
        ]
    )
    if not jpg_files:
        print(f"[错误] 在 {args.lights_dir} 未找到任何 JPG 文件。", file=sys.stderr)
        return 1

    flat_norm_raw, bad_flat_raw = load_normalized_flat(args.flat, args.flat_min)
    print(f"[平场] 已加载并归一化 {args.flat} (尺寸: {flat_norm_raw.shape[1]}x{flat_norm_raw.shape[0]})")

    flat_norm: np.ndarray | None = None
    bad_flat: np.ndarray | None = None

    qc_rows: list[dict] = []
    calibrated_frames = []
    sat_masks = []
    frame_names = []
    fwhm_list = []
    exptimes = []

    print("\n--- 逐帧平场校正与质量评估 ---")
    for path in jpg_files:
        linear, sat_mask, exptime = load_light_jpg(
            path, args.channel, args.gamma, args.sat_threshold
        )
        if flat_norm is None:
            flat_norm, bad_flat = match_flat_to_shape(
                flat_norm_raw,
                bad_flat_raw,
                linear.shape,
                args.flat_min,
                allow_resize=(not args.no_resize_flat),
            )
        elif linear.shape != flat_norm.shape:
            print(
                f"[跳过] {path.name}: 尺寸 {linear.shape} 与参考亮场 {flat_norm.shape} 不一致",
                file=sys.stderr,
            )
            continue

        cal = linear / flat_norm
        cal_clean = np.where(np.isfinite(cal), cal, np.nanmedian(cal))
        n_stars, fwhm, med_bg, std_bg, sources = estimate_frame_quality(cal_clean)
        # 复用 estimate_frame_quality 的检测表，不再重复跑一次 DAOStarFinder
        ell, pa, pa_std = measure_shape(cal_clean, sources)

        keep = (n_stars >= args.min_stars) and (fwhm <= args.max_fwhm)
        if args.max_ellipticity is not None and np.isfinite(ell) and ell > args.max_ellipticity:
            keep = False
        status = "保留" if keep else "剔除"
        trail = ""
        if np.isfinite(ell):
            trail = f"椭圆率={ell:4.2f} PA={pa:+6.1f}°(轴向散布±{pa_std:4.1f}°)"
            if ell > TRAIL_ELLIP and pa_std < TRAIL_SCATTER_DEG:
                trail += " ←疑似拖线"
        print(
            f"[{status}] {path.name:28s} | 星数={n_stars:3d} | FWHM={fwhm:5.2f}px | "
            f"背景={med_bg:6.2f}±{std_bg:5.2f} | 饱和像元={int(np.sum(sat_mask))} | {trail}"
        )
        qc_rows.append({
            "frame": path.name, "n_stars": n_stars, "fwhm_px": round(fwhm, 3),
            "bg_med": round(med_bg, 3), "bg_std": round(std_bg, 3),
            "ellipticity": round(ell, 4) if np.isfinite(ell) else None,
            "pa_deg": round(pa, 2) if np.isfinite(pa) else None,
            "pa_scatter_deg": round(pa_std, 2) if np.isfinite(pa_std) else None,
            "sat_pixels": int(np.sum(sat_mask)), "kept": keep,
        })
        if keep:
            calibrated_frames.append(cal)
            sat_masks.append(sat_mask | bad_flat)
            frame_names.append(path.name)
            fwhm_list.append(fwhm)
            if exptime is not None:
                exptimes.append(exptime)

    # 空 qc_rows 时 args.qc_csv 会 IndexError（qc_rows[0].keys()）
    if args.qc_csv is not None and qc_rows:
        import csv as _csv
        args.qc_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.qc_csv, "w", newline="", encoding="utf-8") as fh:
            wr = _csv.DictWriter(fh, fieldnames=list(qc_rows[0].keys()))
            wr.writeheader()
            wr.writerows(qc_rows)
        print(f"[体检] 逐帧结果已写出: {args.qc_csv}")
    elif args.qc_csv is not None:
        print(f"[警告] 没有任何帧完成体检，跳过写出 {args.qc_csv}", file=sys.stderr)

    if args.check_only:
        n_bad = sum(1 for r in qc_rows if not r["kept"])
        n_ell = sum(1 for r in qc_rows if (r["ellipticity"] or 0) > TRAIL_ELLIP)
        n_trail = sum(
            1 for r in qc_rows
            if (r["ellipticity"] or 0) > TRAIL_ELLIP
            and (r["pa_scatter_deg"] or 99) < TRAIL_SCATTER_DEG
        )
        print(f"\n[体检] 共 {len(qc_rows)} 帧：质量不合格 {n_bad} 帧；"
              f"椭圆率>{TRAIL_ELLIP} 的 {n_ell} 帧，"
              f"其中 PA 轴向散布一致（<{TRAIL_SCATTER_DEG:.0f}°，判为拖线）的 {n_trail} 帧；"
              f"--check-only 已启用，不执行叠加。")
        return 0

    if not calibrated_frames:
        print("[错误] 没有通过质量筛选的亮场帧，请放宽 --max-fwhm 或 --min-stars。", file=sys.stderr)
        return 1

    ref_idx = int(np.argmin(fwhm_list))
    ref_img = calibrated_frames[ref_idx]
    ref_clean = np.nan_to_num(ref_img, nan=np.nanmedian(ref_img))
    print(f"\n[参考帧] 选用 {frame_names[ref_idx]} (FWHM={fwhm_list[ref_idx]:.2f}px)")

    aligned_stack = []
    aligned_sat = []
    aligned_valid = []
    ref_stack_idx: int | None = None

    for i, (cal, smask, name) in enumerate(zip(calibrated_frames, sat_masks, frame_names)):
        if i == ref_idx:
            ref_stack_idx = len(aligned_stack)
            aligned_stack.append(cal)
            aligned_sat.append(smask)
            aligned_valid.append(np.isfinite(cal))
            continue
        try:
            src_ma = np.ma.MaskedArray(
                np.nan_to_num(cal, nan=0.0),
                mask=(~np.isfinite(cal)),
            )
            # 只求一次变换：图像与饱和掩膜必须用同一个 transform，
            # 否则掩膜可能与图像错位 1–2 px（原来 register 内部算一次、这里又算一次）。
            transform, _ = aa.find_transform(np.nan_to_num(cal, nan=0.0), ref_clean)
            aligned, footprint = aa.apply_transform(
                transform, src_ma, ref_clean, propagate_mask=True,
            )
            # 饱和掩膜不能用 aa.apply_transform（它固定 order=3，会把 0/1 插值成 0.2/0.4）。
            # 掩膜是类别量，必须最近邻；越界一律按"未饱和"（真正的边界由 valid_arr 统一处理）。
            sat_float = sk_warp(
                np.ascontiguousarray(smask, dtype=np.float32),
                inverse_map=transform.inverse,
                output_shape=ref_clean.shape,
                order=0,
                mode="constant",
                cval=0.0,
                clip=True,
                preserve_range=True,
            )
            aligned_data = np.array(aligned.data, dtype=np.float32, copy=True)
            valid_mask = (~np.asarray(footprint, dtype=bool)) & np.isfinite(aligned_data)
            aligned_data[~valid_mask] = np.nan
            aligned_stack.append(aligned_data)
            # 不要把 ~valid_mask（单帧平移后的边界 footprint）并进饱和掩膜：
            # 那样 5 帧叠加后边界会被越描越宽。边界只在最终 sat_union 里并一次。
            aligned_sat.append((np.asarray(sat_float) > 0.5) & valid_mask)
            aligned_valid.append(valid_mask)
            print(f"[对齐] {name} -> 成功")
        except Exception as exc:
            print(f"[警告] {name} 对齐失败并跳过: {exc}", file=sys.stderr)

    if not aligned_stack or ref_stack_idx is None:
        print("[错误] 没有可叠加的帧（全部对齐失败）。", file=sys.stderr)
        return 1

    stack_arr = np.stack(aligned_stack, axis=0)
    valid_arr = np.stack(aligned_valid, axis=0)
    sat_union = (
        np.any(np.stack(aligned_sat, axis=0), axis=0)
        | (~np.any(valid_arr, axis=0))
    )
    del aligned_stack, aligned_sat, aligned_valid

    ref_bg = float(np.nanmedian(ref_img))

    # ---- 乘性流量归一化（平场只修形状，不修整体透过率/曝光）----
    scales = np.ones(stack_arr.shape[0], dtype=np.float32)
    n_scale_stars = 0
    if args.scale_frames:
        scales, n_scale_stars = estimate_flux_scales(
            stack_arr,
            valid_arr,
            ref_stack_idx,
            fwhm_list[ref_idx],
            ref_clean,
            scale_range=tuple(args.scale_range),
            min_stars=args.scale_min_stars,
        )
        if n_scale_stars >= args.scale_min_stars:
            print(f"[流量定标] 用 {n_scale_stars} 颗孤立亮星测中值流量比: "
                  + ", ".join(f"{n}={s:.4f}" for n, s in zip(frame_names, scales)))
        else:
            print(f"[流量定标] 关闭（可用星数 {n_scale_stars} < {args.scale_min_stars}）")

    # 先减本帧背景，再乘流量比，最后加回参考帧背景（等价于把各帧拉回同一标尺）
    for k in range(stack_arr.shape[0]):
        frame_bg = float(np.nanmedian(stack_arr[k][valid_arr[k]]))
        if not np.isfinite(frame_bg):
            frame_bg = ref_bg
        row = stack_arr[k]
        row -= frame_bg
        row *= scales[k]
        row += ref_bg

    masked_stack = np.ma.MaskedArray(stack_arr, mask=(~valid_arr) | (~np.isfinite(stack_arr)))
    mean_arr, med_arr, _ = sigma_clipped_stats(
        masked_stack, sigma=args.sigma_clip, maxiters=5, axis=0
    )
    combined = med_arr if args.combine == "median" else mean_arr
    # 若某像元在所有帧都无效，掩膜后取到的不是数据，必须落成 NaN
    stacked = np.ma.filled(np.ma.array(combined, mask=np.ma.getmaskarray(combined)),
                           np.nan).astype(np.float32)

    out_fits = args.out_dir / f"stacked_{args.band}.fits"
    out_sat = args.out_dir / f"stacked_{args.band}_satmask.fits"

    hdr = fits.Header()
    hdr["FILTER"] = (args.band, "Photometric band")
    hdr["NCOMBINE"] = (len(stack_arr), "Number of combined light frames")
    hdr["COMBINE"] = (args.combine.upper(), "Stacking method after sigma clipping")
    hdr["GAMMA"] = (args.gamma, "Inverse gamma applied to JPG")
    hdr["CHANNEL"] = (args.channel, "RGB channel extraction mode")
    hdr["FWHM_MED"] = (round(float(np.median(fwhm_list)), 3), "Median FWHM in pixels")
    hdr["FLUXSCL"] = (bool(args.scale_frames and n_scale_stars >= args.scale_min_stars),
                      "Per-frame multiplicative flux scaling applied")
    hdr["NSCALST"] = (int(n_scale_stars), "Isolated stars used for flux scaling")
    if exptimes:
        hdr["EXPTIME"] = (round(float(np.median(exptimes)), 4), "Median frame exposure (s)")
    for idx, (name, s) in enumerate(zip(frame_names, scales)):
        hdr["HISTORY"] = f"frame {idx} ({ascii_safe(name)}) flux scale {float(s):.5f}"
    hdr["HISTORY"] = "Linearized JPG -> Flat calibrated -> Astroalign -> Sigma-clipped stack"
    hdr["HISTORY"] = "Sat masks warped with order=0 (nearest); union OR-ed with all-frames-invalid."

    fits.PrimaryHDU(data=stacked, header=hdr).writeto(out_fits, overwrite=True)
    fits.PrimaryHDU(data=sat_union.astype(np.uint8), header=hdr).writeto(out_sat, overwrite=True)

    print(f"\n[完成] 叠加图像已保存: {out_fits}")
    print(f"[完成] 饱和掩膜已保存: {out_sat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
