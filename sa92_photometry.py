#!/usr/bin/env python3
"""SA92 测光公共库：检测、孔径选择、孔径测光、零点/色项拟合。

这些函数原来在 `sa92_photometry_calibrate.py`、`sa92_pick_best10.py`、
`sa92_bv_color_transform.py` 里各有 2–3 份拷贝，口径已经开始漂移（例如星表误差默认值
0.01 vs 0.02、检测阈值 3.5σ vs 5σ）。现在只有这一份定义，其余脚本一律 import。

约定：
  * 计量单位：像素；天球坐标用 astropy。
  * 误差模型见 `sa92_noise.py`（含乘性超定项 η）。
  * 检测器构造见 `sa92_dao.py`（可放宽 sharpness 判据）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.wcs import WCS
from photutils.aperture import (
    ApertureStats,
    CircularAnnulus,
    CircularAperture,
    aperture_photometry,
)

from sa92_dao import make_dao
from sa92_noise import DEFAULT_NOISE_FACTOR, flux_error, flux_variance

# 星表没有误差列时的默认值：Landolt 典型 0.01–0.05，原来用 0.01 偏乐观
DEFAULT_CATALOG_MAG_ERR = 0.03

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402



def detect_sources(data: np.ndarray, fwhm: float, nsig: float = 5.0,
                   relaxed: bool = True):
    """返回 (xy(N,2), DAO 表)。默认放宽形状判据，避免漏掉偏胖的亮星像。"""
    _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    tab = make_dao(fwhm, nsig * std, relaxed=relaxed)(np.nan_to_num(data - med, nan=0.0))
    if tab is None or len(tab) == 0:
        return np.empty((0, 2)), tab
    xcol, ycol = centroid_cols(tab)
    xy = np.column_stack([np.asarray(tab[xcol], float), np.asarray(tab[ycol], float)])
    return xy, tab



def centroid_cols(table) -> tuple[str, str]:
    xcol = "x_centroid" if "x_centroid" in table.colnames else "xcentroid"
    ycol = "y_centroid" if "y_centroid" in table.colnames else "ycentroid"
    return xcol, ycol


def load_band_data(img_path: Path, sat_path: Path | None, wcs_path: Path):
    with fits.open(img_path) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        hdr = hdul[0].header
    fwhm_hint = float(hdr.get("FWHM_MED", 4.0))

    if sat_path is not None and sat_path.exists():
        with fits.open(sat_path) as hdul:
            sat_mask = np.asarray(hdul[0].data, dtype=bool)
    else:
        sat_mask = ~np.isfinite(data)

    h, w = data.shape
    with fits.open(wcs_path) as hdul:
        whdr = hdul[0].header.copy()
    if int(whdr.get("NAXIS", 0)) == 0:
        whdr["NAXIS"] = 2
        whdr["NAXIS1"] = int(whdr.get("IMAGEW", w))
        whdr["NAXIS2"] = int(whdr.get("IMAGEH", h))
    wcs = WCS(whdr, naxis=2)
    return data, sat_mask, wcs, fwhm_hint


def parse_catalog_skycoords(df: pd.DataFrame) -> SkyCoord:
    """
    解析星表的 (ra, dec) 为 SkyCoord。

    数值列按**度**解释；若数值解析失败（例如 "14 22 30.1" 这种字符串），
    退回按 (时, 度) 的 sexagesimal 解析。两条分支返回同一种类型（单个 SkyCoord），
    调用方不需要再区分。
    """
    ra_col = next((c for c in ["ra", "RA", "RAJ2000", "_RAJ2000"] if c in df.columns), None)
    dec_col = next((c for c in ["dec", "DEC", "DEJ2000", "_DEJ2000"] if c in df.columns), None)
    if ra_col is None or dec_col is None:
        raise KeyError(f"星表缺少赤经/赤纬列，现有列: {list(df.columns)}")

    ra_num = pd.to_numeric(df[ra_col], errors="coerce")
    dec_num = pd.to_numeric(df[dec_col], errors="coerce")
    if ra_num.notna().sum() >= max(1, len(df) // 2):
        coords = SkyCoord(
            ra=ra_num.to_numpy(dtype=float) * u.deg,
            dec=dec_num.to_numpy(dtype=float) * u.deg,
        )
        return coords

    coords = SkyCoord(
        df[ra_col].astype(str).str.strip().tolist(),
        df[dec_col].astype(str).str.strip().tolist(),
        unit=(u.hourangle, u.deg),
    )
    return coords


def mutual_sky_match(c1: SkyCoord, c2: SkyCoord, max_arcsec: float):
    """
    互为最近邻的一对一天球匹配。

    单边 `match_to_catalog_sky` 允许多颗星抢同一个对象（星多的波段会"一对多"），
    这里额外要求 i→j 与 j→i 都是最近，并且角距 <= max_arcsec。

    返回 (idx1, idx2, sep_arcsec)，三个数组等长且一一对应。
    """
    n1 = len(np.atleast_1d(c1))
    n2 = len(np.atleast_1d(c2))
    if n1 == 0 or n2 == 0:
        empty_i = np.empty(0, dtype=int)
        return empty_i, empty_i.copy(), np.empty(0, dtype=float)

    idx, sep, _ = c1.match_to_catalog_sky(c2)
    idx_back, _, _ = c2.match_to_catalog_sky(c1)
    ok = (np.asarray(sep.arcsec) <= max_arcsec) & (np.asarray(idx_back)[np.asarray(idx)] == np.arange(n1))
    i1 = np.where(ok)[0]
    i2 = np.asarray(idx)[i1]
    return i1, i2, np.asarray(sep.arcsec)[i1]


def extract_band_mag_and_err(df: pd.DataFrame, band: str) -> tuple[np.ndarray, np.ndarray]:
    df = df.copy()
    if "Vmag" in df.columns:
        vmag = pd.to_numeric(df["Vmag"], errors="coerce")
        if "Bmag" not in df.columns and "B-V" in df.columns:
            df["Bmag"] = vmag + pd.to_numeric(df["B-V"], errors="coerce")
        if "Umag" not in df.columns and "Bmag" in df.columns and "U-B" in df.columns:
            df["Umag"] = pd.to_numeric(df["Bmag"], errors="coerce") + pd.to_numeric(df["U-B"], errors="coerce")
        if "Rmag" not in df.columns and "V-R" in df.columns:
            df["Rmag"] = vmag - pd.to_numeric(df["V-R"], errors="coerce")
        if "Imag" not in df.columns and "V-I" in df.columns:
            df["Imag"] = vmag - pd.to_numeric(df["V-I"], errors="coerce")

    mag_col = f"{band}mag" if f"{band}mag" in df.columns else band
    if mag_col not in df.columns:
        raise KeyError(f"星表中缺少 {mag_col} 或 {band} 列，现有列: {list(df.columns)}")
    mag = pd.to_numeric(df[mag_col], errors="coerce").to_numpy(dtype=float)

    err_candidates = [f"e_{mag_col}", f"e_{band}", f"{band}_err", f"err_{band}"]
    err = np.full_like(mag, DEFAULT_CATALOG_MAG_ERR, dtype=float)
    for ecol in err_candidates:
        if ecol in df.columns:
            parsed = pd.to_numeric(df[ecol], errors="coerce").to_numpy(dtype=float)
            err = np.where(np.isfinite(parsed) & (parsed > 0), parsed, DEFAULT_CATALOG_MAG_ERR)
            break
    return mag, err


def curve_of_growth(
    data: np.ndarray,
    sat_mask: np.ndarray,
    fwhm_hint: float,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    n_stars: int = 15,
    r_max_factor: float = 4.0,
    n_radii: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    用 n_stars 颗亮而孤立的星测生长曲线。

    返回 (radii, med_norm_flux, med_snr)；流量按最大半径归一化。
    孔径选择与孔径改正共用这一条曲线，避免两处各算一套。
    """
    _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    sources = make_dao(fwhm_hint, 15.0 * std, relaxed=True)(np.nan_to_num(data - med, nan=0.0))
    if sources is None or len(sources) == 0:
        return np.array([2.0 * fwhm_hint]), np.array([1.0]), np.array([0.0])

    # DAO 的输出顺序与流量无关：先按 flux 降序，保证选中的是亮星，
    # 而不是视场里恰好先被检出的几颗暗星。
    if "flux" in sources.colnames:
        flux_col = np.asarray(sources["flux"], dtype=float)
        sources = sources[np.argsort(flux_col)[::-1]]

    # 孤立性判据需要更暗的邻居。只把亮星当邻居表，会漏掉亮星旁边的暗星，
    # 而它们恰好落在天空环内，直接污染生长曲线。
    faint = make_dao(fwhm_hint, 4.0 * std, relaxed=True)(
        np.nan_to_num(data - med, nan=0.0)
    )
    if faint is not None and len(faint) > 0:
        fxcol, fycol = centroid_cols(faint)
        neighbor_xy = np.column_stack([
            np.asarray(faint[fxcol], float), np.asarray(faint[fycol], float)
        ])
    else:
        neighbor_xy = np.empty((0, 2), dtype=float)

    xcol, ycol = centroid_cols(sources)
    h, w = data.shape
    r_max = min(45.0, r_max_factor * fwhm_hint)
    isolation = 1.5 * r_max_factor * fwhm_hint      # 天空环外半径
    margin = int(np.ceil(max(6.0 * fwhm_hint, isolation))) + 4
    half = int(np.ceil(r_max))
    good_xy = []
    for row in sources:
        x, y = float(row[xcol]), float(row[ycol])
        if x < margin or x > w - margin or y < margin or y > h - margin:
            continue

        # 整条生长曲线（到 r_max）覆盖的像元都不能饱和/非有限，而不只看中心 5×5。
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - half), min(w, xi + half + 1)
        y0, y1 = max(0, yi - half), min(h, yi + half + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        in_ap = (xx - x) ** 2 + (yy - y) ** 2 <= r_max ** 2
        if np.any(sat_mask[y0:y1, x0:x1][in_ap]) or np.any(
            ~np.isfinite(data[y0:y1, x0:x1][in_ap])
        ):
            continue

        # 邻居表里包含候选星自己：先剔掉最近的那颗（即自己），再判孤立。
        if len(neighbor_xy):
            d = np.hypot(neighbor_xy[:, 0] - x, neighbor_xy[:, 1] - y)
            d[int(np.argmin(d))] = np.inf
            if np.min(d) < isolation:
                continue

        good_xy.append((x, y))
        if len(good_xy) >= n_stars:
            break
    if not good_xy:
        return np.array([2.0 * fwhm_hint]), np.array([1.0]), np.array([0.0])

    radii = np.linspace(max(2.0, 0.8 * fwhm_hint), r_max, n_radii)
    annulus = CircularAnnulus(good_xy, r_in=r_max_factor * fwhm_hint, r_out=1.5 * r_max_factor * fwhm_hint)
    bkg_stats = ApertureStats(data, annulus, sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
    bkg_med = np.asarray(bkg_stats.median, dtype=float)
    bkg_std = np.asarray(bkg_stats.std, dtype=float)
    # 天空环的实际像元面积；再用 1e12 这种"无穷大"占位会把天光误差项低估。
    n_sky = np.asarray(
        getattr(bkg_stats.sum_aper_area, "value", bkg_stats.sum_aper_area), dtype=float
    )

    snr_curves, flux_curves = [], []
    for r in radii:
        ap = CircularAperture(good_xy, r=r)
        phot = aperture_photometry(data, ap)
        area = ap.area
        net = np.asarray(phot["aperture_sum"], dtype=float) - bkg_med * area
        noise = np.sqrt(flux_variance(net, area, bkg_std, n_sky, noise_factor))
        snr_curves.append(np.where(noise > 0, net / noise, 0.0))
        flux_curves.append(net)

    flux_mat = np.array(flux_curves)
    snr_mat = np.array(snr_curves)
    norm_flux = flux_mat / np.maximum(flux_mat[-1:, :], 1e-6)
    return radii, np.nanmedian(norm_flux, axis=1), np.nanmedian(snr_mat, axis=1)


def aperture_correction(radii: np.ndarray, med_norm_flux: np.ndarray,
                        r_ap: float) -> tuple[float, float]:
    """
    孔径改正（mag）：把 r_ap 内测到的流量补到最大半径（≈4×FWHM）的总流量。
    返回 (apcorr, 被截断的比例)。apcorr 直接加到仪器星等上。
    """
    frac = float(np.interp(r_ap, radii, med_norm_flux, left=med_norm_flux[0], right=1.0))
    frac = min(max(frac, 1e-3), 1.0)
    return -2.5 * np.log10(frac), 1.0 - frac


def choose_aperture(
    data: np.ndarray,
    sat_mask: np.ndarray,
    fwhm_hint: float,
    rule: str = "fwhm",
    factor: float = 2.5,
    out_plot: Path | None = None,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
) -> dict:
    """
    统一孔径策略。

    rule="fwhm"（默认）：r_ap = factor×FWHM，两波段用同一规则 → 截断比例一致，
        再按生长曲线做孔径改正；rule="cog"：沿用旧的"SNR 极大 + 0.92 平台"选法。
    """
    radii, norm, snr = curve_of_growth(data, sat_mask, fwhm_hint, noise_factor)
    med_norm_flux, med_snr = norm, snr

    if rule == "cog":
        best_idx = int(np.argmax(med_snr))
        plateau = np.where(med_norm_flux >= 0.92)[0]
        r_ap = float(max(radii[best_idx], radii[plateau[0]])) if len(plateau) else float(radii[best_idx])
    else:
        r_ap = float(min(factor * fwhm_hint, radii[-1]))

    apcorr, truncated = aperture_correction(radii, med_norm_flux, r_ap)

    if out_plot is not None:
        fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
        ax1.plot(radii, med_norm_flux, "o-", color="#1f77b4", label="Normalized Flux")
        ax1.axvline(r_ap, color="#d62728", linestyle="--", label=f"Chosen r={r_ap:.2f}px")
        ax1.axhline(med_norm_flux[np.argmin(np.abs(radii - r_ap))], color="#d62728", alpha=0.3)
        ax1.set_xlabel("Aperture Radius (px)")
        ax1.set_ylabel("Median Normalized Flux", color="#1f77b4")
        ax2 = ax1.twinx()
        ax2.plot(radii, med_snr, "s--", color="#2ca02c", label="Median SNR")
        ax2.set_ylabel("Median SNR", color="#2ca02c")
        ax1.set_title(f"Curve of Growth — rule={rule}, r={r_ap:.2f}px, "
                      f"apcorr={apcorr:+.3f} mag")
        ax1.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_plot, dpi=150)
        plt.close(fig)

    print(f"[孔径] 规则={rule}, r={r_ap:.2f}px ({r_ap / fwhm_hint:.2f}×FWHM), "
          f"截断 {100 * truncated:.1f}% 流量 → 孔径改正 {apcorr:+.3f} mag")
    return {
        "r_ap": r_ap,
        "apcorr": float(apcorr),
        "truncated": float(truncated),
        "rule": rule,
        "radii": radii,
        "norm_flux": med_norm_flux,
        "snr": med_snr,
    }


def find_optimal_aperture_cog(
    data: np.ndarray,
    sat_mask: np.ndarray,
    fwhm_hint: float,
    out_plot: Path | None = None,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
) -> float:
    """兼容旧接口：返回 r_ap（规则仍为 cog）。新代码请用 choose_aperture()。"""
    return choose_aperture(data, sat_mask, fwhm_hint, rule="cog",
                           out_plot=out_plot, noise_factor=noise_factor)["r_ap"]


def measure_positions(
    data: np.ndarray,
    sat_mask: np.ndarray,
    xy: np.ndarray,
    r_ap: float,
    r_in: float,
    r_out: float,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    apcorr: float = 0.0,
    apcorr_err: float = 0.01,
) -> pd.DataFrame:
    ap = CircularAperture(xy, r=r_ap)
    ann = CircularAnnulus(xy, r_in=r_in, r_out=r_out)

    phot = aperture_photometry(data, ap)
    bkg_stats = ApertureStats(data, ann, sigma_clip=SigmaClip(sigma=3.0, maxiters=5))

    raw_sum = np.asarray(phot["aperture_sum"], dtype=float)
    bkg_med = np.asarray(bkg_stats.median, dtype=float)
    bkg_std = np.asarray(bkg_stats.std, dtype=float)
    n_sky_raw = getattr(bkg_stats.sum_aper_area, "value", bkg_stats.sum_aper_area)
    n_sky = np.asarray(n_sky_raw, dtype=float)

    ap_area = ap.area
    net_flux = raw_sum - bkg_med * ap_area
    flux_err = flux_error(net_flux, ap_area, bkg_std, n_sky, noise_factor)
    snr = np.where(flux_err > 0, net_flux / flux_err, 0.0)

    valid_flux = net_flux > 0
    # 孔径改正：把 r_ap 内的流量补到 ~4×FWHM 的总流量（见 choose_aperture）
    m_inst = np.where(valid_flux, -2.5 * np.log10(np.maximum(net_flux, 1e-12)), np.nan) + apcorr
    m_inst_err = np.where(valid_flux & (snr > 0),
                          np.sqrt((1.085736 / np.maximum(snr, 1e-12)) ** 2 + apcorr_err ** 2), np.nan)

    h, w = data.shape
    r_ceil = int(np.ceil(r_ap))
    is_sat = np.zeros(len(xy), dtype=bool)
    for i, (x, y) in enumerate(xy):
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - r_ceil), min(w, xi + r_ceil + 1)
        y0, y1 = max(0, yi - r_ceil), min(h, yi + r_ceil + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        in_ap = (xx - x) ** 2 + (yy - y) ** 2 <= r_ap ** 2
        if np.any(sat_mask[y0:y1, x0:x1][in_ap]) or np.any(~np.isfinite(data[y0:y1, x0:x1][in_ap])):
            is_sat[i] = True

    return pd.DataFrame(
        {
            "x": xy[:, 0],
            "y": xy[:, 1],
            "net_flux": net_flux,
            "flux_err": flux_err,
            "snr": snr,
            "m_inst": m_inst,
            "m_inst_err": m_inst_err,
            "saturated": is_sat,
        }
    )


def fit_zeropoint(
    m_cat: np.ndarray,
    e_cat: np.ndarray,
    m_inst: np.ndarray,
    e_inst: np.ndarray,
    good_mask: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    use = good_mask & np.isfinite(m_cat) & np.isfinite(m_inst) & np.isfinite(e_inst)
    if np.sum(use) < 2:
        raise RuntimeError("有效标准星少于 2 颗，无法拟合零点。")

    diff = m_cat - m_inst
    var = e_cat ** 2 + e_inst ** 2
    weights = np.where(var > 0, 1.0 / var, 1.0)

    mask = use.copy()
    for _ in range(3):
        w = weights[mask]
        d = diff[mask]
        zp = float(np.sum(w * d) / np.sum(w))
        res = diff - zp
        mad = float(np.median(np.abs(res[mask] - np.median(res[mask]))))
        sigma_rob = max(1.4826 * mad, 0.01)
        # 单调收缩：每轮只在上轮的 mask 内剪，避免"剪掉又放回来"的振荡。
        new_mask = mask & (np.abs(res) <= 3.0 * sigma_rob)
        if np.sum(new_mask) < 2 or np.array_equal(new_mask, mask):
            break
        mask = new_mask

    w = weights[mask]
    d = diff[mask]
    zp = float(np.sum(w * d) / np.sum(w))
    scatter = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    zp_err = max(scatter / np.sqrt(len(d)), float(1.0 / np.sqrt(np.sum(w))))
    return zp, zp_err, mask


def robust_linear_fit(x: np.ndarray, y: np.ndarray, yerr: np.ndarray):
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    for _ in range(3):
        if np.sum(mask) < 2:
            raise ValueError(f"有效点只有 {int(np.sum(mask))} 个，无法做线性拟合")
        w = 1.0 / np.maximum(yerr[mask] ** 2, 1e-6)
        b, a = [float(v) for v in np.polyfit(x[mask], y[mask], deg=1, w=np.sqrt(w))]
        res = y - (a + b * x)
        mad = float(np.median(np.abs(res[mask] - np.median(res[mask]))))
        new_mask = mask & (np.abs(res) <= 3.0 * max(1.4826 * mad, 0.01))
        if np.sum(new_mask) < 2 or np.array_equal(new_mask, mask):
            break
        mask = new_mask
    if np.sum(mask) < 2:
        raise ValueError(f"有效点只有 {int(np.sum(mask))} 个，无法做线性拟合")
    w = 1.0 / np.maximum(yerr[mask] ** 2, 1e-6)
    b, a = [float(v) for v in np.polyfit(x[mask], y[mask], deg=1, w=np.sqrt(w))]
    rms = float(np.sqrt(np.mean((y[mask] - (a + b * x[mask])) ** 2)))
    return a, b, rms, mask
