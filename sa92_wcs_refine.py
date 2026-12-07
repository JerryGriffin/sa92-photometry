#!/usr/bin/env python3
"""
SA92 WCS 精修：用星表与图像检测星拟合像素级仿射改正，输出可用的 WCS 文件。

背景：astrometry.net 给出的 wcs_B.fits 与当前叠加图有 ~6″ 系统偏移（V 波段 ~1.9″），
      而本地没有 ASTAP / 联网重解条件。这里用 Landolt 星表直接拟合

          p_det = A · p_old + b        （A 为 2×2，b 为 2×1）

      再换算成 FITS 头。注意 FITS 的 CRPIX 是 1-based、像素坐标是 0-based，
      所以要把 CRPIX 先减 1 再代入仿射、最后加回 1：

          CRPIX_new = A·(CRPIX_old − 1) + b + 1
          CD_new    = CD_old · A⁻¹

      精度取决于星表本身（Landolt 位置 ~0.1–0.5″），足以把 6″ 的偏移消掉。

注意：这个 WCS 是"用标准星表拟合出来的"，只用于匹配与定位；
      测光仍在检测星像的质心上做，不构成循环。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from sa92_dao import make_dao
from sa92_photometry import centroid_cols, load_band_data, parse_catalog_skycoords

SIP_KEYS = ("A_ORDER", "B_ORDER", "AP_ORDER", "BP_ORDER",
            "A_DMAX", "B_DMAX", "AP_DMAX", "BP_DMAX")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="用星表精修 SA92 的 WCS（仿射改正）")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--wcs", type=Path, required=True)
    p.add_argument("--catalog", type=Path, default=Path("dsh/landolt2009_sa92_cache.csv"))
    p.add_argument("--out-wcs", type=Path, default=None, help="输出 WCS FITS（默认 <wcs>_refit.fits）")
    p.add_argument("--match-px", type=float, default=25.0, help="初始匹配半径（像素）")
    p.add_argument("--refine-px", type=float, default=6.0, help="粗平移后的紧匹配半径（像素）")
    p.add_argument("--model", choices=["translation", "similarity", "affine"],
                   default="translation",
                   help="改正模型：translation(默认, 只改 CRPIX, 对 SIP 精确) / "
                        "similarity(旋转+尺度+平移) / affine(6 参数)")
    p.add_argument("--detect-threshold", type=float, default=5.0)
    return p.parse_args()


def detect_xy(data: np.ndarray, fwhm: float, nsig: float) -> np.ndarray:
    _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    tab = make_dao(fwhm, nsig * std, relaxed=True)(np.nan_to_num(data - med, nan=0.0))
    if tab is None or len(tab) == 0:
        raise SystemExit("[错误] 未检测到星点")
    xcol, ycol = centroid_cols(tab)
    return np.column_stack([np.asarray(tab[xcol], float), np.asarray(tab[ycol], float)])


def fit_affine(p_src: np.ndarray, p_dst: np.ndarray, similarity: bool) -> np.ndarray:
    """返回 2×3 矩阵 [A | b]，使 p_dst ≈ A·p_src + b。"""
    if similarity:
        # Kabsch：先求旋转+尺度，再求平移
        mu_s, mu_d = p_src.mean(0), p_dst.mean(0)
        s, d = p_src - mu_s, p_dst - mu_d
        h = s.T @ d
        u_, sv, vt = np.linalg.svd(h)
        r = vt.T @ u_.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u_.T
        scale = sv.sum() / (s ** 2).sum()
        a = scale * r
        b = mu_d - a @ mu_s
    else:
        x = np.column_stack([p_src, np.ones(len(p_src))])
        coef, *_ = np.linalg.lstsq(x, p_dst, rcond=None)   # 3×2
        a, b = coef[:2].T, coef[2]
    return np.column_stack([a, b])


def mutual_pairs(p_cat: np.ndarray, det: np.ndarray, radius: float):
    """互为最近邻的配对——比单边最近邻稳得多，可压掉大部分误配。"""
    d = np.hypot(p_cat[:, None, 0] - det[None, :, 0], p_cat[:, None, 1] - det[None, :, 1])
    i_nn = d.argmin(1)          # 每颗星表星 -> 最近的检测星
    j_nn = d.argmin(0)          # 每颗检测星 -> 最近的星表星
    ci, di = [], []
    for i in range(len(p_cat)):
        k = int(i_nn[i])
        if j_nn[k] == i and d[i, k] < radius:
            ci.append(i)
            di.append(k)
    return np.array(ci, int), np.array(di, int)


def ransac_shift(p_cat: np.ndarray, det: np.ndarray, radius: float,
                 vote_px: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    用"候选平移投票"找全局平移（小型 RANSAC）：
    每个互为最近邻的配对给一个候选平移，统计每个候选能对上多少颗星表星，取最多者。
    比中位数稳——中位数会被一半错误配对带偏。
    """
    ci, di = mutual_pairs(p_cat, det, radius)
    if len(ci) < 5:
        raise SystemExit(f"[错误] 互为最近邻只有 {len(ci)} 对")
    cands = det[di] - p_cat[ci]
    best, best_n = None, -1
    for c in cands:
        d = np.hypot(p_cat[:, None, 0] + c[0] - det[None, :, 0],
                     p_cat[:, None, 1] + c[1] - det[None, :, 1])
        n = int((d.min(1) < vote_px).sum())
        if n > best_n:
            best, best_n = c, n
    shift = np.asarray(best, float)
    # 用内点做一次最小二乘精化（只拟合平移）
    d = np.hypot(p_cat[:, None, 0] + shift[0] - det[None, :, 0],
                 p_cat[:, None, 1] + shift[1] - det[None, :, 1])
    j = d.argmin(1)
    inl = d[np.arange(len(p_cat)), j] < vote_px
    if inl.sum() >= 4:
        shift = np.median(det[j[inl]] - p_cat[inl], axis=0)
    return shift, inl, j


def main() -> int:
    args = parse_args()
    data, _, wcs, fwhm = load_band_data(args.image, None, args.wcs)
    h, w = data.shape
    # 像素尺度从 WCS 现算，不再在打印语句里硬编码 2.6"/px（不同解算/精修后会变）。
    pixscale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
    print(f"[WCS] 像素尺度 = {pixscale:.3f}\"/px (proj_plane_pixel_scales)")
    det = detect_xy(data, fwhm, args.detect_threshold)

    cat = pd.read_csv(args.catalog)
    coords = parse_catalog_skycoords(cat)
    px, py = wcs.world_to_pixel(coords)
    good = (np.isfinite(px) & np.isfinite(py) & (px > 10) & (px < w - 10)
            & (py > 10) & (py < h - 10))
    p_cat = np.column_stack([px[good], py[good]])

    # --- 第一段：候选平移投票（小型 RANSAC） ---
    shift, inl, _ = ransac_shift(p_cat, det, args.match_px)
    print(f"[粗匹配] 投出平移 = ({shift[0]:+.2f}, {shift[1]:+.2f}) px"
          f" = ({shift[0] * pixscale:+.1f}\", {shift[1] * pixscale:+.1f}\")，"
          f"内点 {int(inl.sum())}/{len(p_cat)}")

    # --- 第二段：补偿平移后紧半径匹配 ---
    p_cat_s = p_cat + shift
    ci, di = mutual_pairs(p_cat_s, det, args.refine_px)
    if len(ci) < 6:
        print(f"[错误] 平移后只匹配到 {len(ci)} 对。", file=sys.stderr)
        return 1

    m = np.ones(len(ci), bool)
    if args.model == "translation":
        # 纯平移：对 SIP 是**精确**可写的（只改 CRPIX），
        # 本项目实测纯平移残差 0.39 px，与完整仿射（0.30 px）几乎一样。
        for _ in range(5):
            d_now = det[di] - p_cat_s[ci]
            b_s = np.median(d_now[m], axis=0)
            res = np.hypot(*(d_now - b_s).T)
            new = res <= 3.0 * max(np.sqrt(np.mean(res[m] ** 2)), 0.10)
            if np.array_equal(new, m) or new.sum() < 6:
                break
            m = new
        a = np.array([[1.0, 0.0, b_s[0]], [0.0, 1.0, b_s[1]]])
    else:
        for _ in range(5):
            a = fit_affine(p_cat_s[ci][m], det[di][m], args.model == "similarity")
            pred = np.column_stack([p_cat_s[ci], np.ones(len(ci))]) @ a.T
            res = np.hypot(*(det[di] - pred).T)
            rms = np.sqrt(np.mean(res[m] ** 2))
            new = res <= 3.0 * max(rms, 0.10)
            if np.array_equal(new, m) or new.sum() < 6:
                break
            m = new
        a = fit_affine(p_cat_s[ci][m], det[di][m], args.model == "similarity")

    # 总映射 p_det = A·p_old + b_total
    b_total = a[:, 2] + a[:, :2] @ shift
    pred_all = np.column_stack([p_cat[ci], np.ones(len(ci))]) @ np.column_stack([a[:, :2], b_total]).T
    after = np.hypot(*(det[di] - pred_all).T)
    before = np.hypot(*(det[di] - p_cat[ci]).T)

    p_center = np.array([w / 2.0, h / 2.0])
    d_center = (a[:, :2] - np.eye(2)) @ p_center + b_total
    rot = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    scale_ratio = float(np.sqrt(abs(np.linalg.det(a[:, :2]))))

    print(f"[拟合] 匹配 {len(ci)} 对，进入拟合 {int(m.sum())} 对（模型: {args.model}）")
    print(f"  中心位移   = ({d_center[0]:+.3f}, {d_center[1]:+.3f}) px"
          f" = ({d_center[0] * pixscale:+.2f}\", {d_center[1] * pixscale:+.2f}\")")
    if args.model != "translation":
        print(f"  旋转/尺度  = {rot:+.4f}° / {scale_ratio:.6f}")
    print(f"  改前残差   : 中位 {np.median(before):.2f} px（{np.median(before) * pixscale:.1f}\"）")
    print(f"  改后残差   : 中位 {np.median(after[m]):.2f} px（{np.median(after[m]) * pixscale:.1f}\"），"
          f"RMS {np.sqrt(np.mean(after[m] ** 2)):.2f} px")

    # --- 换算成新的 CRPIX / CD ---
    with fits.open(args.wcs) as hdul:
        hdr = hdul[0].header.copy()
    crpix = np.array([hdr["CRPIX1"], hdr["CRPIX2"]], float)
    cd = np.array([[hdr.get("CD1_1", 0.0), hdr.get("CD1_2", 0.0)],
                   [hdr.get("CD2_1", 0.0), hdr.get("CD2_2", 0.0)]], float)
    if not np.any(cd):
        print("[错误] 头文件缺少 CD 矩阵，暂不支持 CDELT 形式。", file=sys.stderr)
        return 1
    had_sip = str(hdr.get("CTYPE1", "")).endswith("SIP") or "A_ORDER" in hdr

    if args.model == "translation":
        new_crpix = crpix + b_total          # 对 SIP 精确
        new_cd = cd
    else:
        # CRPIX 是 1-based、像素坐标是 0-based：先换成 0-based 做仿射，再加回 1
        new_crpix = a[:, :2] @ (crpix - 1.0) + b_total + 1.0
        new_cd = cd @ np.linalg.inv(a[:, :2])
        if had_sip:
            print("[警告] 该 WCS 含 SIP，仿射/相似变换无法精确写入（SIP 以 CRPIX 为基准）；"
                  "建议用 --model translation，或重新解算 WCS。", file=sys.stderr)

    hdr["CRPIX1"] = float(new_crpix[0])
    hdr["CRPIX2"] = float(new_crpix[1])
    hdr["CD1_1"], hdr["CD1_2"] = float(new_cd[0, 0]), float(new_cd[0, 1])
    hdr["CD2_1"], hdr["CD2_2"] = float(new_cd[1, 0]), float(new_cd[1, 1])
    hdr["NAXIS"], hdr["NAXIS1"], hdr["NAXIS2"] = 2, int(hdr.get("NAXIS1", w)), int(hdr.get("NAXIS2", h))
    hdr["WCSFIT"] = (float(np.median(after[m])), "median residual after refit (pixel)")
    hdr["WCSMODEL"] = (args.model, "refit model (translation keeps SIP exact)")
    hdr["HISTORY"] = (f"WCS refit from {args.catalog.name}: {int(m.sum())} stars, "
                      f"model={args.model}, center shift=({d_center[0]:+.2f},{d_center[1]:+.2f}) px")

    out = args.out_wcs or Path(str(args.wcs).replace(".fits", "_refit.fits"))
    fits.PrimaryHDU(header=hdr).writeto(out, overwrite=True)
    print(f"[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
