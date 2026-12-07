#!/usr/bin/env python3
"""
SA92 叠加图像 WCS 求解/加载、Landolt (2009) 标准星匹配、生长曲线孔径测光与零点定标脚本。
纯命令行工具，支持单波段零点定标，并导出标准星残差表与目标星测光结果。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import astropy.units as u
import matplotlib
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.wcs import WCS
from astroquery.astrometry_net import AstrometryNet
from astroquery.vizier import Vizier

from sa92_dao import make_dao
from sa92_standards import linearity_report
from sa92_noise import DEFAULT_NOISE_FACTOR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sa92_photometry import (
    centroid_cols, choose_aperture, extract_band_mag_and_err,
    fit_zeropoint, measure_positions, mutual_sky_match, parse_catalog_skycoords,
)


DEFAULT_VIZIER_SERVERS = [
    "vizier.china-vo.org",
    "vizier.nao.ac.jp",
    "vizier.cfa.harvard.edu",
    "vizier.idia.ac.za",
    "vizier.cds.unistra.fr",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SA92 WCS 匹配、生长曲线孔径测光与 Landolt 零点定标 (CLI)"
    )
    parser.add_argument("--image", type=Path, required=True, help="叠加后的 FITS 图像")
    parser.add_argument("--satmask", type=Path, default=None, help="饱和掩膜 FITS (可选)")
    parser.add_argument(
        "--band",
        type=str,
        required=True,
        choices=["U", "B", "V", "R", "I"],
        help="测光波段 (例如 B 或 V)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("sa92_output"),
        help="输出目录 (默认: ./sa92_output)",
    )
    parser.add_argument(
        "--wcs-fits",
        type=Path,
        default=None,
        help="外部已解算 WCS 的 FITS 文件 (若叠加图不含 WCS 时使用)",
    )
    parser.add_argument(
        "--solve-wcs",
        action="store_true",
        help="调用 Astrometry.net 在线求解 WCS (需设置 --astrometry-key 或环境变量 ASTROMETRY_API_KEY)",
    )
    parser.add_argument("--astrometry-key", type=str, default=None, help="Astrometry.net API Key")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="本地 Landolt 标准星表 CSV (需包含 ra, dec 及对应波段星等列，如 Vmag/Bmag 或 V/B-V)",
    )
    parser.add_argument(
        "--vizier-server",
        type=str,
        default=None,
        help="指定 VizieR 镜像站 (默认自动依次尝试 china-vo/nao/cfa/idia/cds)",
    )
    parser.add_argument(
        "--targets-csv",
        type=Path,
        default=None,
        help="待测目标星 CSV (需包含 name 及 ra,dec 或 x,y 列)",
    )
    parser.add_argument(
        "--match-radius-arcsec",
        type=float,
        default=10.0,
        help="星表交叉匹配半径 (角秒，默认: 10.0)",
    )
    parser.add_argument(
        "--aperture-rule",
        type=str,
        default="fwhm",
        choices=["fwhm", "cog"],
        help="孔径规则: fwhm = factor×FWHM 并做孔径改正 (默认)；cog = 旧的 SNR/平台判据",
    )
    parser.add_argument(
        "--aperture-factor",
        type=float,
        default=2.5,
        help="--aperture-rule fwhm 时的倍数 (默认 2.5)",
    )
    parser.add_argument(
        "--aperture-radius",
        type=float,
        default=None,
        help="手动指定测光孔径半径 (像素)；留空则自动通过生长曲线确定",
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=15.0,
        help="参与零点拟合的标准星最小信噪比 (默认: 15.0)",
    )
    parser.add_argument(
        "--noise-factor",
        type=float,
        default=DEFAULT_NOISE_FACTOR,
        help=f"误差模型的乘性超定项 η（σ² 里加 (η·net)²，默认 {DEFAULT_NOISE_FACTOR}；"
             "设 0 恢复旧的理想泊松模型）",
    )
    parser.add_argument(
        "--no-star-ids",
        action="store_true",
        help="不在标准星表里输出 star_id 列",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="保存定标残差与生长曲线诊断图 (PNG，不弹窗)",
    )
    return parser.parse_args()


def build_wcs_from_header(header: fits.Header, img_shape: tuple[int, int]) -> WCS:
    hdr = header.copy()
    h, w = img_shape
    if int(hdr.get("NAXIS", 0)) == 0:
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = int(hdr.get("IMAGEW", w))
        hdr["NAXIS2"] = int(hdr.get("IMAGEH", h))
    img_w = int(hdr.get("IMAGEW", hdr.get("NAXIS1", w)))
    img_h = int(hdr.get("IMAGEH", hdr.get("NAXIS2", h)))
    if (img_w, img_h) != (w, h):
        print(
            f"[警告] WCS 文件记录尺寸 ({img_w}x{img_h}) 与叠加图 ({w}x{h}) 不一致，请确认上传的是否为同一张图。",
            file=sys.stderr,
        )
    return WCS(hdr, naxis=2)


def get_wcs(
    image_path: Path,
    wcs_fits: Path | None,
    solve_wcs: bool,
    api_key: str | None,
    img_shape: tuple[int, int],
) -> WCS:
    if wcs_fits is not None:
        with fits.open(wcs_fits) as hdul:
            w = build_wcs_from_header(hdul[0].header, img_shape)
            if w.has_celestial:
                print(f"[WCS] 已从 {wcs_fits} 读取天球坐标解")
                return w

    with fits.open(image_path) as hdul:
        w = build_wcs_from_header(hdul[0].header, img_shape)
        if w.has_celestial:
            print(f"[WCS] 已从 {image_path} 头文件读取天球坐标解")
            return w

    if not solve_wcs:
        raise RuntimeError(
            "图像不含 WCS，且未提供 --wcs-fits 或 --solve-wcs。请先求解 WCS 后重试。"
        )

    key = api_key or os.environ.get("ASTROMETRY_API_KEY")
    if not key:
        raise RuntimeError("启用 --solve-wcs 需要提供 --astrometry-key 或 ASTROMETRY_API_KEY。")

    print("[WCS] 正在向 Astrometry.net 提交星点表求解 WCS...")
    with fits.open(image_path) as hdul:
        data = np.nan_to_num(np.asarray(hdul[0].data, dtype=np.float32), nan=0.0)
        header = hdul[0].header
    fwhm_hint = float(header.get("FWHM_MED", 4.0))
    _, med, std = sigma_clipped_stats(data, sigma=3.0)
    # 用图像头里的真实 FWHM 和放宽的形状判据：默认 sharpness 下限会丢掉偏胖的亮星。
    sources = make_dao(fwhm_hint, 8.0 * std, relaxed=True)(data - med)
    if sources is None or len(sources) < 10:
        raise RuntimeError("检测到的亮星过少，无法提交 Astrometry.net。")
    sources.sort("flux")
    sources.reverse()
    top = sources[:120]
    xcol, ycol = centroid_cols(top)

    ast = AstrometryNet()
    ast.api_key = key
    wcs_header = ast.solve_from_source_list(
        top[xcol],
        top[ycol],
        data.shape[1],
        data.shape[0],
        solve_timeout=180,
    )
    if not wcs_header:
        raise RuntimeError("Astrometry.net 求解失败。")

    with fits.open(image_path, mode="update") as hdul:
        hdul[0].header.update(wcs_header)
        hdul.flush()
    print("[WCS] 求解成功并已写入 FITS 头文件")
    return build_wcs_from_header(wcs_header, img_shape)


def fetch_landolt_2009(
    center: SkyCoord,
    radius_deg: float,
    cache_path: Path,
    preferred_server: str | None = None,
) -> pd.DataFrame:
    if cache_path.exists():
        print(f"[星表] 使用本地缓存 {cache_path}")
        return pd.read_csv(cache_path)

    servers = (
        [preferred_server] + [s for s in DEFAULT_VIZIER_SERVERS if s != preferred_server]
        if preferred_server
        else list(DEFAULT_VIZIER_SERVERS)
    )

    tables = None
    last_err: Exception | None = None
    for server in servers:
        try:
            print(f"[星表] 正在从 VizieR 镜像 ({server}) 查询 Landolt 2009 (J/AJ/137/4186)...")
            v = Vizier(columns=["*", "+_r"], row_limit=5000, vizier_server=server, timeout=25)
            v.VIZIER_SERVER = server
            tables = v.query_region(center, radius=radius_deg * u.deg, catalog="J/AJ/137/4186")
            if tables:
                print(f"[星表] 镜像 {server} 查询成功")
                break
        except Exception as exc:
            last_err = exc
            print(f"[警告] 镜像 {server} 连接失败 ({type(exc).__name__})，尝试下一个镜像...")

    if not tables:
        raise RuntimeError(
            f"所有 VizieR 镜像均查询失败 ({last_err})，请改用 --catalog 指定本地标准星表 CSV。"
        )

    df = tables[0].to_pandas()
    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low in {"raj2000", "_raj2000", "ra_icrs"} and "ra" not in df.columns:
            rename_map[col] = "ra"
        elif low in {"dej2000", "_dej2000", "dec_icrs"} and "dec" not in df.columns:
            rename_map[col] = "dec"
    df = df.rename(columns=rename_map)

    if "Vmag" in df.columns:
        if "Bmag" not in df.columns and "B-V" in df.columns:
            df["Bmag"] = df["Vmag"] + df["B-V"]
        if "Umag" not in df.columns and "Bmag" in df.columns and "U-B" in df.columns:
            df["Umag"] = df["Bmag"] + df["U-B"]
        if "Rmag" not in df.columns and "V-R" in df.columns:
            df["Rmag"] = df["Vmag"] - df["V-R"]
        if "Imag" not in df.columns and "V-I" in df.columns:
            df["Imag"] = df["Vmag"] - df["V-I"]

    df.to_csv(cache_path, index=False)
    print(f"[星表] 已缓存 {len(df)} 颗标准星至 {cache_path}")
    return df


def check_wcs_alignment(
    det_xy: np.ndarray,
    wcs: WCS,
    cat_coords,
    in_fov: np.ndarray,
    tol_arcsec: float = 8.0,
) -> tuple[float, float, str]:
    """
    用"星表投影 vs 最近检测星"的中位角距检查 WCS 是否与当前叠加图一致。

    返回 (中位角距(角秒), 像素尺度(角秒/像素), 提示字符串)。
    本项目原始 wcs_B.fits 与图像差 ~6″，靠 10″ 匹配半径勉强兜住；这里把这种情况变成显式告警。
    """
    from astropy.wcs.utils import proj_plane_pixel_scales

    scale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
    px, py = wcs.world_to_pixel(cat_coords)
    if in_fov.sum() == 0 or len(det_xy) == 0:
        return float("nan"), scale, ""
    d = np.hypot(px[in_fov][:, None] - det_xy[None, :, 0],
                 py[in_fov][:, None] - det_xy[None, :, 1]).min(1)
    # 星表里总有一些星在本波段根本没被检出，它们的"最近邻"距离是随机的，
    # 直接取中位数会把 WCS 误差淹没。取距离最小的那一半再取中位数。
    k = max(5, len(d) // 2)
    med_as = float(np.median(np.sort(d)[:k]) * scale)
    msg = ""
    if med_as > tol_arcsec:
        msg = (
            f"[警告] WCS 与图像不一致：星表投影到最近检测星的中位角距 {med_as:.1f}\"\n"
            f"        建议先精修：python ./sa92_wcs_refine.py --image <图像> --wcs <该WCS>"
        )
    return med_as, scale, msg


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with fits.open(args.image) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        hdr = hdul[0].header
    fwhm_hint = float(hdr.get("FWHM_MED", 4.0))

    if args.satmask is not None and args.satmask.exists():
        with fits.open(args.satmask) as hdul:
            sat_mask = np.asarray(hdul[0].data, dtype=bool)
    else:
        sat_mask = ~np.isfinite(data)

    h, w = data.shape
    wcs = get_wcs(args.image, args.wcs_fits, args.solve_wcs, args.astrometry_key, (h, w))
    center_sky = wcs.pixel_to_world(w / 2.0, h / 2.0)
    corner_sky = wcs.pixel_to_world(0.0, 0.0)
    fov_radius_deg = float(center_sky.separation(corner_sky).deg) * 1.15

    if args.catalog is not None:
        cat_df = pd.read_csv(args.catalog)
    else:
        cache_csv = args.out_dir / "landolt2009_sa92_cache.csv"
        cat_df = fetch_landolt_2009(
            center_sky, fov_radius_deg, cache_csv, preferred_server=args.vizier_server
        )

    cat_coords = parse_catalog_skycoords(cat_df)

    ra_deg = cat_coords.ra.deg

    dec_deg = cat_coords.dec.deg
    cat_mag, cat_err = extract_band_mag_and_err(cat_df, args.band)
    px, py = wcs.world_to_pixel(cat_coords)
    in_fov = (
        np.isfinite(px)
        & np.isfinite(py)
        & (px >= 15)
        & (px <= w - 15)
        & (py >= 15)
        & (py <= h - 15)
        & np.isfinite(cat_mag)
    )

    _, bg_med, bg_std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    daofind = make_dao(fwhm_hint, 3.5 * bg_std, relaxed=True)
    det = daofind(np.nan_to_num(data - bg_med, nan=0.0))
    if det is None or len(det) == 0:
        print("[错误] 图像中未检测到任何星点。", file=sys.stderr)
        return 1

    xcol, ycol = centroid_cols(det)
    det_xy = np.column_stack([np.asarray(det[xcol], float), np.asarray(det[ycol], float)])
    det_sky = wcs.pixel_to_world(det[xcol], det[ycol])
    fov_indices = np.where(in_fov)[0]
    wcs_med, pixscale, wcs_msg = check_wcs_alignment(det_xy, wcs, cat_coords, in_fov)
    print(
        f"[视场] 中心 ({center_sky.ra.deg:.4f}°, {center_sky.dec.deg:.4f}°), "
        f"落入视场内的标准星数={len(fov_indices)}, 图像检测星数={len(det)} (FWHM≈{fwhm_hint:.2f}px)"
    )
    print(f"[WCS] 星表投影到最近检测星的中位角距 = {wcs_med:.1f}\" ({wcs_med / max(pixscale, 1e-6):.2f} px, 已检出星)")
    if wcs_msg:
        print(wcs_msg, file=sys.stderr)
    if len(fov_indices) == 0:
        print("[错误] 视场内无任何 Landolt 标准星，请检查 WCS 指向。", file=sys.stderr)
        return 1

    fov_coords = cat_coords[fov_indices]
    # 一对一天球匹配：两边互为最近邻才算匹配成功，避免多颗星表星抢同一颗检测星。
    i_fov, matched_det_idx, _ = mutual_sky_match(
        fov_coords, det_sky, args.match_radius_arcsec
    )
    matched_cat_idx = fov_indices[i_fov]
    print(f"[匹配] 共匹配到 {len(matched_cat_idx)} 颗 Landolt {args.band} 波段标准星 (阈值 <= {args.match_radius_arcsec}\")")

    if len(matched_cat_idx) < 2:
        # 诊断仍用单边最近邻：这样才能看到"只差一点"的星，而不是只看到 0 个匹配。
        idx_near, sep_near, _ = fov_coords.match_to_catalog_sky(det_sky)
        order = np.argsort(sep_near.arcsec)
        print("[诊断] 视场内标准星与最近检测星的角距前 5 名:")
        for k in order[:5]:
            ci = fov_indices[k]
            di = idx_near[k]
            print(
                f"  星表({ra_deg[ci]:.4f}, {dec_deg[ci]:.4f}) 投影=({px[ci]:.1f}, {py[ci]:.1f}) "
                f"最近检测=({det[xcol][di]:.1f}, {det[ycol][di]:.1f}) 角距={sep_near[k].arcsec:.2f}\""
            )
        print("[错误] 匹配到的标准星不足 2 颗，请检查 WCS 或增大 --match-radius-arcsec。", file=sys.stderr)
        return 1

    cog_plot = args.out_dir / f"cog_{args.band}.png" if args.plot else None
    if args.aperture_radius is not None:
        r_ap, apcorr = float(args.aperture_radius), 0.0
        print(f"[孔径] 手动指定 r={r_ap:.2f}px（未做孔径改正）")
    else:
        ap_info = choose_aperture(
            data, sat_mask, fwhm_hint,
            rule=args.aperture_rule, factor=args.aperture_factor,
            out_plot=cog_plot, noise_factor=args.noise_factor,
        )
        r_ap, apcorr = ap_info["r_ap"], ap_info["apcorr"]
    r_in = max(r_ap + 4.0, 3.5 * fwhm_hint)
    r_out = max(r_in + 6.0, 5.5 * fwhm_hint)

    std_xy = np.column_stack([det[xcol][matched_det_idx], det[ycol][matched_det_idx]])
    std_phot = measure_positions(data, sat_mask, std_xy, r_ap, r_in, r_out, args.noise_factor, apcorr)
    std_phot["cat_mag"] = cat_mag[matched_cat_idx]
    std_phot["cat_err"] = cat_err[matched_cat_idx]
    name_col = next((c for c in ["Star", "Name", "name", "ID", "id"] if c in cat_df.columns), None)
    if name_col is not None and not args.no_star_ids:
        std_phot["star_id"] = cat_df[name_col].iloc[matched_cat_idx].to_numpy()
    std_phot["ra"] = ra_deg[matched_cat_idx]
    std_phot["dec"] = dec_deg[matched_cat_idx]
    std_phot["r_center_px"] = np.hypot(std_phot["x"] - w / 2.0, std_phot["y"] - h / 2.0)
    std_phot["aper_corr"] = apcorr
    std_phot["aperture_px"] = r_ap

    # 混合判据：孔径内若还落着另一颗星表星，测光会把两颗星的光加在一起，
    # 这种标准星必须从零点拟合里剔除。角距阈值 = r_ap 像素 × 像素尺度。
    blend_arcsec = float(r_ap * pixscale)
    blended = np.zeros(len(matched_cat_idx), dtype=bool)
    if blend_arcsec > 0 and np.isfinite(blend_arcsec):
        # 注意 SkyCoord.search_around_sky 的返回顺序：idx1 对应传入的其它坐标，
        # idx2 才是 self（这里 self 是完整星表）。
        idx_sub, idx_all, _, _ = cat_coords.search_around_sky(
            cat_coords[matched_cat_idx], blend_arcsec * u.arcsec
        )
        for istd, ia in zip(np.atleast_1d(idx_sub), np.atleast_1d(idx_all)):
            if int(ia) != int(matched_cat_idx[istd]):
                blended[int(istd)] = True
    std_phot["blended"] = blended
    if blended.any():
        print(f"[质量] 孔径内有邻星的混合标准星 {int(blended.sum())} 颗，"
              f"已从零点拟合剔除 (角距 < {blend_arcsec:.1f}\")")

    good_std = (~std_phot["saturated"]) & (std_phot["snr"] >= args.min_snr) & (~std_phot["blended"])
    zp, zp_err, used_in_fit = fit_zeropoint(
        std_phot["cat_mag"].to_numpy(),
        std_phot["cat_err"].to_numpy(),
        std_phot["m_inst"].to_numpy(),
        std_phot["m_inst_err"].to_numpy(),
        good_std.to_numpy(),
    )

    std_phot["used_in_fit"] = used_in_fit
    std_phot["cal_mag"] = std_phot["m_inst"] + zp
    std_phot["residual"] = std_phot["cal_mag"] - std_phot["cat_mag"]
    std_csv = args.out_dir / f"standards_{args.band}.csv"
    std_phot.to_csv(std_csv, index=False)

    fit_res = std_phot.loc[used_in_fit, "residual"]
    print(
        f"\n[定标] {args.band} 波段零点 Z = {zp:.4f} ± {zp_err:.4f} mag "
        f"(使用 {int(np.sum(used_in_fit))}/{len(std_phot)} 颗星, "
        f"RMS={np.sqrt(np.mean(fit_res**2)):.4f} mag)"
    )
    print(f"[输出] 标准星明细已保存: {std_csv}")

    if args.plot and np.sum(used_in_fit) >= 3:
        sub = std_phot.loc[used_in_fit]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax1.errorbar(
            sub["cat_mag"], sub["residual"], yerr=sub["m_inst_err"], fmt="o", capsize=3
        )
        ax1.axhline(0.0, color="gray", linestyle="--")
        ax1.set_xlabel(f"Catalog {args.band} (mag)")
        ax1.set_ylabel("Calibrated - Catalog (mag)")
        ax1.set_title("Residual vs. Magnitude (Linearity Check)")

        ax2.errorbar(
            sub["r_center_px"], sub["residual"], yerr=sub["m_inst_err"], fmt="s", capsize=3
        )
        ax2.axhline(0.0, color="gray", linestyle="--")
        ax2.set_xlabel("Distance from Center (px)")
        ax2.set_ylabel("Calibrated - Catalog (mag)")
        ax2.set_title("Residual vs. Field Radius (Flat Check)")
        fig.tight_layout()
        diag_png = args.out_dir / f"calibration_diagnostics_{args.band}.png"
        fig.savefig(diag_png, dpi=150)
        plt.close(fig)
        print(f"[输出] 定标诊断图已保存: {diag_png}")

    # 亮端线性度用的目标亮度：有目标星表就用目标星的实际星等，否则退回最亮标准星。
    lin_target_mags: np.ndarray | None = None
    if args.targets_csv is not None:
        tdf = pd.read_csv(args.targets_csv)
        if {"x", "y"}.issubset(tdf.columns):
            txy = tdf[["x", "y"]].to_numpy(dtype=float)
        elif {"ra", "dec"}.issubset(tdf.columns):
            tcoords = SkyCoord(ra=tdf["ra"].to_numpy() * u.deg, dec=tdf["dec"].to_numpy() * u.deg)
            # 目标也用互为最近邻的一对一匹配，避免两颗目标抢同一颗检测星。
            i_t, i_det, _ = mutual_sky_match(tcoords, det_sky, args.match_radius_arcsec)
            tx, ty = wcs.world_to_pixel(tcoords)
            tx_final = np.asarray(tx, dtype=float).copy()
            ty_final = np.asarray(ty, dtype=float).copy()
            tx_final[i_t] = det[xcol][i_det]
            ty_final[i_t] = det[ycol][i_det]
            txy = np.column_stack([tx_final, ty_final])
            if len(i_t) < len(tdf):
                print(f"[匹配] 目标星 {len(i_t)}/{len(tdf)} 颗匹配到检测星"
                      f"（其余用 WCS 投影坐标）")
        else:
            raise KeyError("targets-csv 必须包含 (ra, dec) 或 (x, y) 列。")

        tphot = measure_positions(data, sat_mask, txy, r_ap, r_in, r_out, args.noise_factor, apcorr)
        if "name" in tdf.columns:
            tphot.insert(0, "name", tdf["name"].to_numpy())
        tphot[f"{args.band}_mag"] = tphot["m_inst"] + zp
        tphot[f"{args.band}_err"] = np.sqrt(tphot["m_inst_err"] ** 2 + zp_err ** 2)
        # 溯源：这批星等用的是"单帧有效零点 + 无消光改正"的模型
        tphot["calib_model"] = "single-band Zeff (no extinction term)"
        tphot["zp_source"] = f"{args.image.name}: Z={zp:.4f}+/-{zp_err:.4f}, N={int(np.sum(used_in_fit))}, noise_factor={args.noise_factor}"
        tgt_csv = args.out_dir / f"targets_{args.band}.csv"
        tphot.to_csv(tgt_csv, index=False)
        print(f"[输出] 目标星测光结果已保存: {tgt_csv}")

        lin_target_mags = tphot[f"{args.band}_mag"].to_numpy(dtype=float)
        lin_target_mags = lin_target_mags[np.isfinite(lin_target_mags)]

    # 亮端线性度：把标准星的 (星等, 残差) 关系外推到目标星的真实亮度上。
    # 只用最亮标准星的外推会低估问题；有目标星时应按目标亮度逐颗检查。
    if lin_target_mags is None or lin_target_mags.size == 0:
        lin_target_mags = np.array([float(np.nanmin(std_phot["cat_mag"]))])
    lin = linearity_report(
        std_phot["cat_mag"].to_numpy(),
        std_phot["residual"].to_numpy(),
        lin_target_mags,
    )
    if lin["flag"] or lin["bright_flag"]:
        detail = []
        if lin["bright_flag"]:
            detail.append(
                f"最亮 {lin['bright_n']} 颗标准星（≤{lin['bright_mag']:.2f}）"
                f"平均残差 {lin['bright_mean_resid']:+.3f} mag"
            )
        if lin["flag"]:
            detail.append(f"外推到目标亮度处最大偏差 {lin['worst']:+.3f} mag")
        print(f"[警告] {args.band} 波段线性度可疑：" + "；".join(detail) +
              "。比这更亮的目标可能系统性偏暗（本项目用 APASS 实测 V 波段约 −0.4 mag/mag）。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())