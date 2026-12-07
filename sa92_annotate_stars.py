#!/usr/bin/env python3
"""
生成 SA92 视场标注图（标出 Landolt 标准星与可供测量的高信噪比未饱和候选星及其编号），
并导出可直接作为 targets.csv 使用的候选星坐标表。
纯命令行工具，不弹窗。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.visualization import ImageNormalize, ZScaleInterval

from sa92_dao import make_dao
from sa92_photometry import centroid_cols, load_band_data, parse_catalog_skycoords

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SA92 视场可测星点与 Landolt 标准星标注图生成 (CLI)"
    )
    parser.add_argument("--image", type=Path, required=True, help="叠加后的 FITS 图像 (如 stacked_V.fits)")
    parser.add_argument("--satmask", type=Path, default=None, help="饱和掩膜 FITS (可选)")
    parser.add_argument("--wcs-fits", type=Path, default=None, help="WCS FITS 文件 (如 wcs_V.fits)")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Landolt 标准星表 CSV (如 landolt2009_sa92_cache.csv)",
    )
    parser.add_argument(
        "--standards-csv",
        type=Path,
        default=None,
        help="已定标的 standards_<band>.csv (可选，用于在图中展示零点后的近似星等)",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("dsh/sa92_finding_chart.png"),
        help="输出标注图 PNG 路径 (默认: ./dsh/sa92_finding_chart.png)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("dsh/measurable_stars.csv"),
        help="输出可测候选星表 CSV (可直接作 targets.csv 使用)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=40,
        help="最多标注多少颗非标准星的未饱和亮星 (默认: 40)",
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=20.0,
        help="候选星最小峰值信噪比 (peak / bg_std，默认: 20.0)",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="使用白底黑星反色显示（默认暗底亮星）",
    )
    return parser.parse_args()


def is_saturated_near(sat_mask: np.ndarray, x: float, y: float, r: int = 4) -> bool:
    h, w = sat_mask.shape
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    return bool(np.any(sat_mask[y0:y1, x0:x1]))


def main() -> int:
    args = parse_args()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    # 图像 / 饱和掩膜 / WCS 的读取口径与其它阶段完全一致：统一走 sa92_photometry.load_band_data，
    # 不再在本脚本里维护第二份 build_wcs（两份口径已经开始漂移：NAXIS 缺失时的兜底不一样）。
    if args.wcs_fits is not None and args.wcs_fits.exists():
        wcs_source = args.wcs_fits
    else:
        if args.wcs_fits is not None:
            print(f"[警告] 指定的 WCS {args.wcs_fits} 不存在，退回用图像自带 WCS",
                  file=sys.stderr)
        wcs_source = args.image
    data, sat_mask, wcs, fwhm_hint = load_band_data(args.image, args.satmask, wcs_source)
    if not wcs.has_celestial:
        raise RuntimeError(f"无法从 {wcs_source} 读取有效的天球 WCS。")

    band = str(fits.getheader(args.image).get("FILTER", "V")).strip()
    h, w = data.shape

    _, bg_med, bg_std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    daofind = make_dao(fwhm_hint, max(5.0, args.min_snr) * bg_std, relaxed=True)
    det = daofind(np.nan_to_num(data - bg_med, nan=0.0))
    if det is None or len(det) == 0:
        print("[错误] 未检测到足够亮的可测星点。", file=sys.stderr)
        return 1

    xcol, ycol = centroid_cols(det)
    det.sort("flux")
    det.reverse()

    # 加载 Landolt 标准星（若有）
    std_records = []
    std_coords_list = []
    if args.catalog is not None and args.catalog.exists():
        cat_df = pd.read_csv(args.catalog)
        cat_coords = parse_catalog_skycoords(cat_df)
        px, py = wcs.world_to_pixel(cat_coords)
        name_col = next((c for c in ["Star", "name", "ID", "id"] if c in cat_df.columns), None)
        mag_col = f"{band}mag" if f"{band}mag" in cat_df.columns else ("Vmag" if "Vmag" in cat_df.columns else None)
        for i in range(len(cat_df)):
            if not (np.isfinite(px[i]) and np.isfinite(py[i])):
                continue
            if 20 <= px[i] <= w - 20 and 20 <= py[i] <= h - 20:
                sname = str(cat_df[name_col].iloc[i]).strip() if name_col else f"STD_{i+1}"
                smag = f" ({mag_col[0]}={cat_df[mag_col].iloc[i]:.2f})" if mag_col and pd.notna(cat_df[mag_col].iloc[i]) else ""
                sat = is_saturated_near(sat_mask, float(px[i]), float(py[i]), r=5)
                std_records.append(
                    {
                        "name": sname,
                        "label": f"{sname}{smag}",
                        "x": float(px[i]),
                        "y": float(py[i]),
                        "ra": float(cat_coords[i].ra.deg),
                        "dec": float(cat_coords[i].dec.deg),
                        "saturated": sat,
                    }
                )
                std_coords_list.append(cat_coords[i])

    # 筛选非标准星的优质可测候选星
    det_sky = wcs.pixel_to_world(det[xcol], det[ycol])
    std_sky = SkyCoord(std_coords_list) if std_coords_list else None

    cand_records = []
    idx_num = 1
    for i, row in enumerate(det):
        x, y = float(row[xcol]), float(row[ycol])
        if x < 25 or x > w - 25 or y < 25 or y > h - 25:
            continue
        if is_saturated_near(sat_mask, x, y, r=5):
            continue
        # 避开与 Landolt 标准星重合的目标（10 角秒内）
        if std_sky is not None and len(std_sky) > 0:
            sep = det_sky[i].separation(std_sky).arcsec
            if np.min(sep) < 10.0:
                continue
        peak_snr = float(row["peak"] / max(bg_std, 1e-6))
        cand_records.append(
            {
                "name": f"T{idx_num}",
                "ra": float(det_sky[i].ra.deg),
                "dec": float(det_sky[i].dec.deg),
                "x": round(x, 2),
                "y": round(y, 2),
                "peak_snr": round(peak_snr, 1),
                "flux": round(float(row["flux"]), 1),
            }
        )
        idx_num += 1
        if len(cand_records) >= args.max_candidates:
            break

    cand_df = pd.DataFrame(cand_records)
    cand_df.to_csv(args.out_csv, index=False)
    print(f"[输出] 已导出 {len(cand_df)} 颗可测候选星至 {args.out_csv}")
    print(f"[信息] 视场内 Landolt 标准星数: {len(std_records)}")

    # 绘图
    fig = plt.figure(figsize=(14, 9.5), dpi=180)
    ax = fig.add_subplot(111, projection=wcs)
    clean_img = np.nan_to_num(data, nan=bg_med)
    norm = ImageNormalize(clean_img, interval=ZScaleInterval())
    cmap = "gray_r" if args.invert else "gray"
    ax.imshow(clean_img, origin="lower", cmap=cmap, norm=norm)

    # 标注 Landolt 标准星 (青色圆圈: 未饱和; 红色叉号圈: 饱和)
    for rec in std_records:
        color = "#ff4d4f" if rec["saturated"] else "#00e5ff"
        tag = f"{rec['label']} [SAT]" if rec["saturated"] else rec["label"]
        circ = plt.Circle((rec["x"], rec["y"]), radius=18, edgecolor=color, facecolor="none", linewidth=1.3)
        ax.add_patch(circ)
        ax.text(
            rec["x"] + 22,
            rec["y"] + 8,
            tag,
            color=color,
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, edgecolor="none"),
        )

    # 标注可测候选星 (亮黄色圆圈 + 编号 T1..TN)
    for rec in cand_records:
        circ = plt.Circle((rec["x"], rec["y"]), radius=14, edgecolor="#ffd60a", facecolor="none", linewidth=1.1)
        ax.add_patch(circ)
        ax.text(
            rec["x"] + 17,
            rec["y"] - 10,
            rec["name"],
            color="#ffd60a",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="black", alpha=0.5, edgecolor="none"),
        )

    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")
    ax.set_title(
        f"SA92 Finding Chart ({band} band) — Cyan: Landolt Standards | Yellow: Measurable Stars (T1..T{len(cand_records)}) | Red: Saturated"
    )
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=180)
    plt.close(fig)
    print(f"[完成] 标注图已保存: {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())