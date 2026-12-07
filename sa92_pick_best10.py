#!/usr/bin/env python3
"""
一站式脚本：
1. 从 SA92 的 B、V 双波段叠加图中筛选 10 颗测光精度最高的未饱和孤立恒星；
2. 自动解析每颗星的真实天文星名（优先 Landolt 标准星编号，其次 SIMBAD 主星名、VizieR Gaia DR3 编号）；
3. 自动完成生长曲线孔径测光与 B/V 零点+色项联合定标；
4. 导出 best10_BV_calibrated.csv，并在 best10_chart_B.png / best10_chart_V.png 上直接标出真实星名与星等。
纯命令行工具，不弹窗。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import astropy.units as u
import matplotlib
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier

from sa92_dao import make_dao
from sa92_noise import DEFAULT_NOISE_FACTOR, flux_variance

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sa92_standards import fit_color_transform, propagate_bv_errors
from sa92_photometry import (
    centroid_cols, choose_aperture, extract_band_mag_and_err,
    fit_zeropoint, load_band_data, measure_positions, mutual_sky_match,
    parse_catalog_skycoords,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="筛选 SA92 最优 10 颗恒星、解析真实星名、定标测量 B/V 星等并标注在图上 (CLI)"
    )
    parser.add_argument("--img-b", type=Path, default=Path("dsh/stacked_B.fits"))
    parser.add_argument("--sat-b", type=Path, default=Path("dsh/stacked_B_satmask.fits"))
    parser.add_argument("--wcs-b", type=Path, default=Path("wcs_B.fits"))
    parser.add_argument("--img-v", type=Path, default=Path("dsh/stacked_V.fits"))
    parser.add_argument("--sat-v", type=Path, default=Path("dsh/stacked_V_satmask.fits"))
    parser.add_argument("--wcs-v", type=Path, default=Path("wcs_V.fits"))
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("dsh/landolt2009_sa92_cache.csv"),
        help="Landolt 标准星表 CSV",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("dsh"))
    parser.add_argument("--top-n", type=int, default=10, help="筛选星数 (默认: 10)")
    parser.add_argument("--min-sep-px", type=float, default=18.0, help="首选最小邻星隔离距离 (像素，默认: 18)")
    parser.add_argument("--margin-px", type=int, default=60, help="图像边界留白 (像素，默认: 60)")
    parser.add_argument("--match-radius-arcsec", type=float, default=10.0, help="标准星匹配半径 (角秒，默认: 10)")
    parser.add_argument("--bv-match-arcsec", type=float, default=5.0,
                        help="B/V 两波段检测星互匹配半径 (角秒，默认: 5.0)")
    parser.add_argument("--noise-factor", type=float, default=DEFAULT_NOISE_FACTOR,
                        help=f"误差模型的乘性超定项 η (默认 {DEFAULT_NOISE_FACTOR}；0 = 旧模型)")
    parser.add_argument("--aperture-rule", default="fwhm", choices=["fwhm", "cog"],
                        help="孔径规则 (默认 fwhm = factor×FWHM + 孔径改正)")
    parser.add_argument("--aperture-factor", type=float, default=2.5)
    parser.add_argument("--color-model", default="auto", choices=["auto", "linear", "quadratic"],
                        help="色项模型形式 (默认 auto)")
    parser.add_argument("--no-name-lookup", action="store_true", help="跳过在线 SIMBAD/Gaia 星名解析")
    return parser.parse_args()


def resolve_star_names(
    coords: SkyCoord,
    cat_df: pd.DataFrame,
    cat_coords: SkyCoord,
    skip_online: bool = False,
) -> list[str]:
    """按 Landolt 本地星表 -> SIMBAD -> VizieR (Gaia DR3) 顺序解析真实恒星名称。"""
    n = len(coords)
    names = [f"Best_{i+1}" for i in range(n)]

    # 1. 优先匹配本地 Landolt 标准星表
    name_col = next((c for c in ["Star", "name", "ID", "id"] if c in cat_df.columns), None)
    if name_col is not None and len(cat_coords) > 0:
        idx_c, sep_c, _ = coords.match_to_catalog_sky(cat_coords)
        for i in range(n):
            if sep_c[i].arcsec <= 6.0:
                raw_name = str(cat_df[name_col].iloc[idx_c[i]]).strip()
                names[i] = f"SA92 {raw_name}" if raw_name.startswith("92 ") else raw_name

    if skip_online:
        return names

    # 2. 对未命名的星查询 SIMBAD 镜像
    sim = None
    for srv in ["simbad.harvard.edu", "simbad.cds.unistra.fr"]:
        try:
            s = Simbad(simbad_server=srv, timeout=15)
            s.ROW_LIMIT = 1
            sim = s
            break
        except Exception:
            continue

    if sim is not None:
        print("[星名] 正在通过 SIMBAD 解析其余恒星名称...")
        warned = False
        for i in range(n):
            if not names[i].startswith("Best_"):
                continue
            try:
                res = sim.query_region(coords[i], radius=5.0 * u.arcsec)
                if res is not None and len(res) > 0:
                    id_col = "main_id" if "main_id" in res.colnames else "MAIN_ID"
                    if id_col in res.colnames:
                        val = str(res[id_col][0]).strip()
                        if val and val.lower() != "nan":
                            names[i] = " ".join(val.split())
            except Exception as exc:
                # 只在第一次真正失败时提示（原来的 `if i == 0` 在首颗星已被
                # Landolt 命名、根本不会进循环时永远不打印）。
                if not warned:
                    warned = True
                    print(f"[警告] SIMBAD 查询失败（{type(exc).__name__}），"
                          f"后续星名可能退化为 Best_n")

    # 3. 仍未命名的暗星查询 VizieR Gaia DR3 (I/355/gaiadr3)
    unresolved = [i for i, nm in enumerate(names) if nm.startswith("Best_")]
    if unresolved:
        print(f"[星名] 还有 {len(unresolved)} 颗星在 SIMBAD 无记录，尝试查询 VizieR Gaia DR3...")
        for srv in ["vizier.cfa.harvard.edu", "vizier.china-vo.org", "vizier.nao.ac.jp", "vizier.idia.ac.za"]:
            try:
                viz = Vizier(columns=["Source", "RAJ2000", "DEJ2000"], row_limit=1, vizier_server=srv, timeout=20)
                viz.VIZIER_SERVER = srv
                for i in list(unresolved):
                    tbls = viz.query_region(coords[i], radius=3.0 * u.arcsec, catalog="I/355/gaiadr3")
                    if tbls and len(tbls[0]) > 0 and "Source" in tbls[0].colnames:
                        names[i] = f"Gaia DR3 {tbls[0]['Source'][0]}"
                break
            except Exception:
                continue

    return names


def has_bad_pixel_near(data: np.ndarray, sat_mask: np.ndarray, x: float, y: float, r: int = 8) -> bool:
    h, w = data.shape
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    return bool(np.any(sat_mask[y0:y1, x0:x1]) or np.any(~np.isfinite(data[y0:y1, x0:x1])))


def _min_neighbor_sep(x: float, y: float, xy: np.ndarray) -> float:
    """到最近邻（排除自身）的像素距离；空表返回 999。"""
    if xy is None or len(xy) == 0:
        return 999.0
    d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    d = d[d > 1e-3]
    return float(np.min(d)) if d.size else 999.0


def filter_candidates(
    det_b, det_v, matched_idx, idx_v,
    data_b, sat_b, data_v, sat_v, sky_v,
    xb_col, yb_col, xv_col, yv_col,
    xy_b_all, xy_v_all,
    xy_b_low, xy_v_low,
    margin_px, max_r_frac, round_lim, sharp_range, min_sep_px, sat_r,
):
    hb, wb = data_b.shape
    hv, wv = data_v.shape
    r_max_b = 0.5 * np.hypot(wb, hb)
    r_max_v = 0.5 * np.hypot(wv, hv)
    out = []
    for ib in matched_idx:
        iv = int(idx_v[ib])
        xb, yb = float(det_b[xb_col][ib]), float(det_b[yb_col][ib])
        xv, yv = float(det_v[xv_col][iv]), float(det_v[yv_col][iv])
        if xb < margin_px or xb > wb - margin_px or yb < margin_px or yb > hb - margin_px:
            continue
        if xv < margin_px or xv > wv - margin_px or yv < margin_px or yv > hv - margin_px:
            continue
        # 视野边缘的星像质量/平坦度都差，B/V 两个波段各自按自己的中心与半径判一遍
        if np.hypot(xb - wb / 2.0, yb - hb / 2.0) > max_r_frac * r_max_b:
            continue
        if np.hypot(xv - wv / 2.0, yv - hv / 2.0) > max_r_frac * r_max_v:
            continue
        if has_bad_pixel_near(data_b, sat_b, xb, yb, r=sat_r) or has_bad_pixel_near(data_v, sat_v, xv, yv, r=sat_r):
            continue
        if abs(float(det_b["roundness1"][ib])) > round_lim or abs(float(det_v["roundness1"][iv])) > round_lim:
            continue
        if abs(float(det_b["roundness2"][ib])) > round_lim or abs(float(det_v["roundness2"][iv])) > round_lim:
            continue
        if not (sharp_range[0] <= float(det_b["sharpness"][ib]) <= sharp_range[1] and sharp_range[0] <= float(det_v["sharpness"][iv]) <= sharp_range[1]):
            continue
        # 孤立性要用“更低阈值”的检测表来算，否则 5σ 表里看不到的暗伴星会把
        # 孔径污染掉，而候选星却因为“min_sep 很大”被误判为孤立。
        min_sep = min(
            _min_neighbor_sep(xb, yb, xy_b_all),
            _min_neighbor_sep(xv, yv, xy_v_all),
            _min_neighbor_sep(xb, yb, xy_b_low),
            _min_neighbor_sep(xv, yv, xy_v_low),
        )
        if min_sep < min_sep_px:
            continue
        out.append((ib, iv, xb, yb, xv, yv, float(sky_v[iv].ra.deg), float(sky_v[iv].dec.deg), min_sep))
    return out


def plot_best_chart(
    data: np.ndarray,
    sat_mask: np.ndarray,
    wcs: WCS,
    band: str,
    best_df: pd.DataFrame,
    cat_df: pd.DataFrame | None,
    out_png: Path,
) -> None:
    h, w = data.shape
    _, bg_med, _ = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    clean_img = np.nan_to_num(data, nan=bg_med)

    fig = plt.figure(figsize=(14, 9.5), dpi=180)
    ax = fig.add_subplot(111, projection=wcs)
    ax.imshow(clean_img, origin="lower", cmap="gray", norm=ImageNormalize(clean_img, interval=ZScaleInterval()))

    if cat_df is not None:
        cat_coords = parse_catalog_skycoords(cat_df)
        px, py = wcs.world_to_pixel(cat_coords)
        name_col = next((c for c in ["Star", "name", "ID", "id"] if c in cat_df.columns), None)
        for i in range(len(cat_df)):
            if not (np.isfinite(px[i]) and np.isfinite(py[i])):
                continue
            if 20 <= px[i] <= w - 20 and 20 <= py[i] <= h - 20:
                sat = has_bad_pixel_near(data, sat_mask, float(px[i]), float(py[i]), r=5)
                color = "#ff4d4f" if sat else "#00e5ff"
                sname = str(cat_df[name_col].iloc[i]).strip() if name_col else f"STD_{i+1}"
                ax.add_patch(plt.Circle((px[i], py[i]), radius=16, edgecolor=color, facecolor="none", linewidth=1.1))
                ax.text(
                    px[i] + 19,
                    py[i] + 6,
                    sname,
                    color=color,
                    fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="black", alpha=0.5, edgecolor="none"),
                )

    x_col, y_col = f"x_{band}", f"y_{band}"
    mag_col, err_col = f"{band}_std", f"{band}_std_err"

    # 标签贪心避让：只有当两个标签在 x 方向也靠得够近（|Δx| <= x_overlap_px）时，
    # 才需要把 y 推开。原来只按全局 y 排序、prev_y 一路下移，
    # 会把图像另一侧本来完全不冲突的标签也压到图外。
    items = [(float(row[x_col]), float(row[y_col]), row) for _, row in best_df.iterrows()]
    items.sort(key=lambda it: -it[1])
    min_dy = 78.0
    x_overlap_px = 450.0
    placed: list[tuple[float, float]] = []
    for x, y, row in items:
        ty = y - 12
        while any(abs(x - px) <= x_overlap_px and abs(ty - py) < min_dy for px, py in placed):
            ty -= min_dy
        placed.append((x, ty))
        label = f"{row['name']}\n{band}={row[mag_col]:.2f}±{row[err_col]:.2f}"
        ax.add_patch(plt.Circle((x, y), radius=22, edgecolor="#ffd60a", facecolor="none", linewidth=1.8))
        ax.annotate(
            label,
            xy=(x, y), xytext=(x + 25, ty),
            color="#ffd60a", fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#ffd60a", lw=0.7, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.7, edgecolor="none"),
        )

    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")
    ax.set_title(
        f"SA92 Best {len(best_df)} Stars ({band} band) — Yellow: Named Measured Targets | Cyan: Landolt Standards | Red: Saturated"
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 若同目录存在精修后的 WCS（*_refit.fits），优先使用——否则用旧 WCS 会整体偏十几角秒
    def _prefer_refit(p: Path) -> Path:
        refit = p.with_name(p.stem + "_refit.fits")
        if refit.exists():
            print(f"[WCS] 使用精修 WCS: {refit}（而不是 {p.name}）")
            return refit
        return p

    args.wcs_b = _prefer_refit(args.wcs_b)
    args.wcs_v = _prefer_refit(args.wcs_v)

    data_b, sat_b, wcs_b, fwhm_b = load_band_data(args.img_b, args.sat_b, args.wcs_b)
    data_v, sat_v, wcs_v, fwhm_v = load_band_data(args.img_v, args.sat_v, args.wcs_v)

    _, med_b, std_b = sigma_clipped_stats(data_b[np.isfinite(data_b)], sigma=3.0)
    _, med_v, std_v = sigma_clipped_stats(data_v[np.isfinite(data_v)], sigma=3.0)

    det_b = make_dao(fwhm_b, 5.0 * std_b, relaxed=True)(np.nan_to_num(data_b - med_b, nan=0.0))
    det_v = make_dao(fwhm_v, 5.0 * std_v, relaxed=True)(np.nan_to_num(data_v - med_v, nan=0.0))
    if det_b is None or det_v is None or len(det_b) == 0 or len(det_v) == 0:
        print("[错误] B 或 V 图像中检测到的星点过少。", file=sys.stderr)
        return 1

    xb_col, yb_col = centroid_cols(det_b)
    xv_col, yv_col = centroid_cols(det_v)
    sky_b = wcs_b.pixel_to_world(det_b[xb_col], det_b[yb_col])
    sky_v = wcs_v.pixel_to_world(det_v[xv_col], det_v[yv_col])

    xy_b_all = np.column_stack([det_b[xb_col], det_b[yb_col]])
    xy_v_all = np.column_stack([det_v[xv_col], det_v[yv_col]])

    # 低阈值（3σ）检测表：只用于孤立性判据。5σ 表里看不到的暗伴星同样会污染孔径，
    # 只看 5σ 表会把"贴着暗星"的候选误判为孤立。
    low_b = make_dao(fwhm_b, 3.0 * std_b, relaxed=True)(np.nan_to_num(data_b - med_b, nan=0.0))
    low_v = make_dao(fwhm_v, 3.0 * std_v, relaxed=True)(np.nan_to_num(data_v - med_v, nan=0.0))

    def _xy_of(tab) -> np.ndarray:
        if tab is None or len(tab) == 0:
            return np.empty((0, 2), dtype=float)
        xc, yc = centroid_cols(tab)
        return np.column_stack([np.asarray(tab[xc], dtype=float),
                                np.asarray(tab[yc], dtype=float)])

    xy_b_low = _xy_of(low_b)
    xy_v_low = _xy_of(low_v)
    print(f"[检测] 低阈值(3σ)检测: B {len(xy_b_low)} 颗, V {len(xy_v_low)} 颗 (仅用于孤立性判据)")

    # B/V 交叉匹配：互为最近邻的一对一匹配，避免多颗 B 星抢同一颗 V 星
    mi_b, mi_v, _ = mutual_sky_match(sky_b, sky_v, args.bv_match_arcsec)
    idx_v = np.full(len(det_b), -1, dtype=int)
    idx_v[mi_b] = mi_v
    matched_idx = mi_b
    print(f"[检测] B 星数={len(det_b)}, V 星数={len(det_v)}, 双波段匹配={len(matched_idx)}"
          f" (半径 {args.bv_match_arcsec}\", 互为最近邻)")

    # 诊断信息仍用单边最近邻，才能看到"差一点没配上"的星（不参与筛选）
    _, sep_diag, _ = sky_b.match_to_catalog_sky(sky_v)
    sep_as = sep_diag.arcsec
    if len(sep_as):
        print(f"[匹配] B→V 单边最近邻角距分位: 50%={np.percentile(sep_as, 50):.2f}\"  "
              f"90%={np.percentile(sep_as, 90):.2f}\"  内数: "
              f"3\"={int((sep_as <= 3).sum())}, 5\"={int((sep_as <= 5).sum())}, 8\"={int((sep_as <= 8).sum())}")

    tiers = [
        ("严格(孤立+高圆度)", 0.85, 0.85, (0.15, 1.15), args.min_sep_px, 8),
        ("适中(放宽孤立距)", 0.92, 1.0, (0.10, 1.30), max(10.0, args.min_sep_px * 0.6), 6),
        ("保底(全视场未饱和)", 0.98, 1.3, (0.05, 1.60), 6.0, 5),
    ]
    candidates = []
    for label, rfrac, rlim, srange, msep, sat_r in tiers:
        candidates = filter_candidates(
            det_b, det_v, matched_idx, idx_v,
            data_b, sat_b, data_v, sat_v, sky_v,
            xb_col, yb_col, xv_col, yv_col,
            xy_b_all, xy_v_all,
            xy_b_low, xy_v_low,
            args.margin_px, rfrac, rlim, srange, msep, sat_r,
        )
        print(f"[筛选] {label}: 合格候选星 = {len(candidates)} 颗")
        if len(candidates) >= args.top_n:
            break

    if not candidates:
        print("[错误] 未找到任何双波段均未饱和的匹配恒星。", file=sys.stderr)
        return 1

    ap_b = choose_aperture(data_b, sat_b, fwhm_b, rule=args.aperture_rule,
                           factor=args.aperture_factor, noise_factor=args.noise_factor)
    ap_v = choose_aperture(data_v, sat_v, fwhm_v, rule=args.aperture_rule,
                           factor=args.aperture_factor, noise_factor=args.noise_factor)
    r_ap_b, apcorr_b = ap_b["r_ap"], ap_b["apcorr"]
    r_ap_v, apcorr_v = ap_v["r_ap"], ap_v["apcorr"]
    print(f"[孔径] B={r_ap_b:.2f}px (校正 {apcorr_b:+.3f} mag), "
          f"V={r_ap_v:.2f}px (校正 {apcorr_v:+.3f} mag)")

    cand_xy_b = np.array([[c[2], c[3]] for c in candidates])
    cand_xy_v = np.array([[c[4], c[5]] for c in candidates])
    cand_phot_b = measure_positions(data_b, sat_b, cand_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor, apcorr_b)
    cand_phot_v = measure_positions(data_v, sat_v, cand_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor, apcorr_v)

    snr_b = cand_phot_b["snr"].to_numpy()
    snr_v = cand_phot_v["snr"].to_numpy()
    comb_snr = 1.0 / np.sqrt(1.0 / np.maximum(snr_b, 1e-3) ** 2 + 1.0 / np.maximum(snr_v, 1e-3) ** 2)
    order = np.argsort(comb_snr)[::-1][: args.top_n]

    if not args.catalog.exists():
        print(f"[错误] 找不到标准星表 {args.catalog}，无法定标星等。", file=sys.stderr)
        return 1
    cat_df = pd.read_csv(args.catalog)
    cat_coords = parse_catalog_skycoords(cat_df)
    cat_b, cat_eb = extract_band_mag_and_err(cat_df, "B")
    cat_v, cat_ev = extract_band_mag_and_err(cat_df, "V")

    # 星表 -> B/V 检测星都走互为最近邻的一对一匹配，并要求同一颗星表星在
    # B、V 两个波段都匹配上（否则会把两颗不同实测星当成同一颗标准星）。
    ci_b, di_b, _ = mutual_sky_match(cat_coords, sky_b, args.match_radius_arcsec)
    ci_v, di_v, _ = mutual_sky_match(cat_coords, sky_v, args.match_radius_arcsec)
    det_b_by_cat = np.full(len(cat_df), -1, dtype=int)
    det_v_by_cat = np.full(len(cat_df), -1, dtype=int)
    det_b_by_cat[ci_b] = di_b
    det_v_by_cat[ci_v] = di_v
    std_ok = ((det_b_by_cat >= 0) & (det_v_by_cat >= 0)
              & np.isfinite(cat_b) & np.isfinite(cat_v))
    print(f"[标准星] 星表 {len(cat_df)} 颗, B/V 双波段互为最近邻且星等齐全 {int(std_ok.sum())} 颗")
    if np.sum(std_ok) < 3:
        print("[错误] B/V 共同匹配到的 Landolt 标准星不足 3 颗，无法联合定标。", file=sys.stderr)
        return 1

    std_xy_b = xy_b_all[det_b_by_cat[std_ok]]
    std_xy_v = xy_v_all[det_v_by_cat[std_ok]]
    s_phot_b = measure_positions(data_b, sat_b, std_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor, apcorr_b)
    s_phot_v = measure_positions(data_v, sat_v, std_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor, apcorr_v)

    good_b = (~s_phot_b["saturated"].to_numpy()) & (s_phot_b["snr"].to_numpy() >= 15.0)
    good_v = (~s_phot_v["saturated"].to_numpy()) & (s_phot_v["snr"].to_numpy() >= 15.0)
    zp_b, zp_eb, _ = fit_zeropoint(cat_b[std_ok], cat_eb[std_ok], s_phot_b["m_inst"].to_numpy(), s_phot_b["m_inst_err"].to_numpy(), good_b)
    zp_v, zp_ev, _ = fit_zeropoint(cat_v[std_ok], cat_ev[std_ok], s_phot_v["m_inst"].to_numpy(), s_phot_v["m_inst_err"].to_numpy(), good_v)

    both_good = good_b & good_v
    model_bv = model_v = None
    if np.sum(both_good) >= 4:
        bv_cat = cat_b[std_ok][both_good] - cat_v[std_ok][both_good]
        bv_inst = s_phot_b["m_inst"].to_numpy()[both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        bv_ierr = np.sqrt(s_phot_b["m_inst_err"].to_numpy()[both_good] ** 2
                          + s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2)
        model_bv = fit_color_transform(bv_inst, bv_cat, bv_ierr, kind=args.color_model)
        print("[色项] " + model_bv.summary().replace("\n", "\n  "))

        v_diff = cat_v[std_ok][both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        v_err = np.sqrt(s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2
                        + cat_ev[std_ok][both_good] ** 2)
        model_v = fit_color_transform(bv_cat, v_diff, v_err, kind="linear")
        print("[V定标] " + model_v.summary().replace("\n", "\n  "))
        use_color_term = True
    else:
        use_color_term = False
        print(f"[定标] 共同未饱和标准星不足 4 颗，采用单波段零点: "
              f"Z_B={zp_b:.4f}±{zp_eb:.4f}, Z_V={zp_v:.4f}±{zp_ev:.4f}")

    # 解析前 10 颗星的真实天文星名
    top_coords = SkyCoord(
        ra=[candidates[k][6] for k in order] * u.deg,
        dec=[candidates[k][7] for k in order] * u.deg,
    )
    resolved_names = resolve_star_names(top_coords, cat_df, cat_coords, skip_online=args.no_name_lookup)

    # 选中星的最终星等/误差：统一走 propagate_bv_errors（二次色项导数、c_v·σ_BV、
    # B/V 共享 m_inst_V 的相关项都在里面处理），不再逐颗手搓误差公式。
    if use_color_term:
        sel_mb = cand_phot_b["m_inst"].to_numpy()[order]
        sel_eb = cand_phot_b["m_inst_err"].to_numpy()[order]
        sel_mv = cand_phot_v["m_inst"].to_numpy()[order]
        sel_ev = cand_phot_v["m_inst_err"].to_numpy()[order]
        bv_sel, bv_err_sel, v_corr_sel, v_err_sel, b_err_sel = propagate_bv_errors(
            model_bv, model_v, sel_mb - sel_mv, sel_eb, sel_ev
        )
        v_val_sel = sel_mv + v_corr_sel
        b_val_sel = v_val_sel + bv_sel

    rows = []
    for pos, (k, star_name) in enumerate(zip(order, resolved_names)):
        rank = pos + 1
        _, _, xb, yb, xv, yv, ra, dec, min_sep = candidates[k]
        mb_inst = float(cand_phot_b["m_inst"].iloc[k])
        eb_inst = float(cand_phot_b["m_inst_err"].iloc[k])
        mv_inst = float(cand_phot_v["m_inst"].iloc[k])
        ev_inst = float(cand_phot_v["m_inst_err"].iloc[k])

        if use_color_term:
            bv_val = float(bv_sel[pos])
            bv_err = float(bv_err_sel[pos])
            v_val = float(v_val_sel[pos])
            v_err_tot = float(v_err_sel[pos])
            b_val = float(b_val_sel[pos])
            b_err_tot = float(b_err_sel[pos])
        else:
            b_val = mb_inst + zp_b
            v_val = mv_inst + zp_v
            bv_val = b_val - v_val
            b_err_tot = float(np.sqrt(eb_inst ** 2 + zp_eb ** 2))
            v_err_tot = float(np.sqrt(ev_inst ** 2 + zp_ev ** 2))
            bv_err = float(np.sqrt(b_err_tot ** 2 + v_err_tot ** 2))

        rows.append(
            {
                "rank_id": f"Best_{rank}",
                "name": star_name,
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "x_B": round(xb, 2),
                "y_B": round(yb, 2),
                "x_V": round(xv, 2),
                "y_V": round(yv, 2),
                "B_std": round(b_val, 4),
                "B_std_err": round(b_err_tot, 4),
                "V_std": round(v_val, 4),
                "V_std_err": round(v_err_tot, 4),
                "BV_color": round(bv_val, 4),
                "BV_color_err": round(bv_err, 4),
                "snr_B": round(float(snr_b[k]), 1),
                "snr_V": round(float(snr_v[k]), 1),
                "min_neighbor_px": round(min_sep, 1),
                "calib_model": "joint BV color term" if use_color_term else "single-band Z",
                "noise_factor": args.noise_factor,
                "aperture_B_px": round(r_ap_b, 2),
                "aperture_V_px": round(r_ap_v, 2),
                "aper_corr_B": round(apcorr_b, 4),
                "aper_corr_V": round(apcorr_v, 4),
            }
        )

    best_df = pd.DataFrame(rows)
    out_csv = args.out_dir / "best10_BV_calibrated.csv"
    best_df.to_csv(out_csv, index=False)
    print(f"\n[完成] 10 颗最优星最终星等已保存至 {out_csv}")
    print(best_df[["rank_id", "name", "ra", "dec", "B_std", "B_std_err", "V_std", "V_std_err", "BV_color"]].to_string(index=False))

    plot_best_chart(data_b, sat_b, wcs_b, "B", best_df, cat_df, args.out_dir / "best10_chart_B.png")
    plot_best_chart(data_v, sat_v, wcs_v, "V", best_df, cat_df, args.out_dir / "best10_chart_V.png")
    print(f"[完成] 标注图已保存: {args.out_dir / 'best10_chart_B.png'} 与 {args.out_dir / 'best10_chart_V.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())