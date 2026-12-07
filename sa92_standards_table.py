#!/usr/bin/env python3
"""
SA92 Landolt 标准星 B/V 联合表生成脚本。

输入：阶段四生成的 dsh/standards_B.csv 与 dsh/standards_V.csv（单波段标准星明细）、
      Landolt 星表缓存、两波段叠加图与 WCS。
输出：dsh/standards_BV.csv      —— 一行一颗 Landolt 标准星，B/V 两波段并列
      dsh/standards_BV_fit.txt  —— 联合色项拟合的系数、样本、RMS 与状态说明

要点：
1. 单波段测光值**直接取自 standards_B.csv / standards_V.csv**，不重新测光，
   与本项目已存档的零点定标严格一致（孔径规则由 --aperture-rule 决定，默认 fwhm=2.5×FWHM）；
2. 视场内每一颗 Landolt 标准星都占一行，未匹配的记录用 status + peak_sky_snr 说明原因，不静默丢弃；
3. 检测列表漏掉的星（DAO 默认 sharpness 判据会剔除较胖的星像）会被"补测"：
   用放宽形状判据的检测 + 峰值信噪比 >= 15 复核，标为 recovered，**不计入本次拟合**；
4. B/V 联合定标模型与 sa92_pick_best10.py 相同（fit_color_transform，auto 判线性/二次）：
       B - V = f(b_inst - v_inst)
       V     = v_inst + g(B - V)
       B     = V + (B - V)
   误差由 propagate_bv_errors 传播（含模型协方差、c_v·σ_BV 与 B/V 相关项）。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats

from sa92_dao import make_dao
from sa92_photometry import (
    DEFAULT_CATALOG_MAG_ERR,
    choose_aperture,
    centroid_cols,
    extract_band_mag_and_err,
    load_band_data,
    measure_positions,
    mutual_sky_match,
    parse_catalog_skycoords,
)
from sa92_standards import fit_color_transform, propagate_bv_errors

STATUS_DOC = """\
status 取值说明:
  used_in_fit  : 双波段均未饱和、SNR>=min_snr 且未被混合/剪切，进入本次联合色项拟合
  clipped      : 双波段合格但被色项拟合的 3σ 剪切剔除（见 fit_clipped 列）
  low_snr      : 至少一个波段 SNR 低于门限
  saturated    : 至少一个波段饱和（或落在饱和/坏像元掩膜上）
  blended      : standards_*.csv 标记为混合星（孔径内有邻星），已从拟合剔除
  recovered    : 阶段四检测列表漏掉，本次用放宽形状判据的检测补测（不计入拟合）
  missing_B    : 在 B 视场内但 B 波段未匹配到（原因看 peak_sky_snr_B）
  missing_V    : 在 V 视场内但 V 波段未匹配到（原因看 peak_sky_snr_V）
  missing_both : 两个视场内都没有匹配到
  no_catalog_mag : 双波段都匹配上，但星表缺少 B 或 V 星等，无法参与拟合
  out_of_field : 两个视场外
  out_of_B_field / out_of_V_field : 只在一个视场内
"""


DEFAULT_WCS_B = Path("wcs_B.fits")
DEFAULT_WCS_V = Path("wcs_V.fits")


def _prefer_refit(p: Path, default: Path) -> Path:
    """默认 WCS（wcs_B.fits / wcs_V.fits）旁边若有 *_refit.fits，优先用精修版。

    与 sa92_pick_best10.py 的 `_prefer_refit` 行为一致。只对默认路径生效：
    显式传入其它 WCS（例如 run_all 传 ./wcs_B_refit.fits）时原样使用。
    """
    p = Path(p)
    if p != Path(default):
        return p
    refit = p.with_name(p.stem + "_refit.fits")
    if refit.exists() and refit != p:
        print(f"[WCS] 使用精修 WCS: {refit}（而不是 {p.name}）")
        return refit
    return p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="由 standards_B/V.csv 生成 SA92 Landolt 标准星 B/V 联合表"
    )
    p.add_argument("--std-b", type=Path, default=Path("dsh/standards_B.csv"))
    p.add_argument("--std-v", type=Path, default=Path("dsh/standards_V.csv"))
    p.add_argument("--img-b", type=Path, default=Path("dsh/stacked_B.fits"))
    p.add_argument("--sat-b", type=Path, default=Path("dsh/stacked_B_satmask.fits"))
    p.add_argument("--wcs-b", type=Path, default=DEFAULT_WCS_B)
    p.add_argument("--img-v", type=Path, default=Path("dsh/stacked_V.fits"))
    p.add_argument("--sat-v", type=Path, default=Path("dsh/stacked_V_satmask.fits"))
    p.add_argument("--wcs-v", type=Path, default=DEFAULT_WCS_V)
    p.add_argument("--catalog", type=Path, default=Path("dsh/landolt2009_sa92_cache.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("dsh"))
    p.add_argument("--min-snr", type=float, default=15.0)
    p.add_argument("--match-arcsec", type=float, default=1.0,
                   help="standard 表与星表按坐标合并的容差")
    p.add_argument("--no-recover", action="store_true",
                   help="关闭对检测列表漏掉的标准星补测")
    p.add_argument("--aperture-rule", default="fwhm", choices=["fwhm", "cog"],
                   help="孔径规则，与阶段四保持一致 (默认 fwhm)")
    p.add_argument("--aperture-factor", type=float, default=2.5)
    p.add_argument("--recover-peak-snr", type=float, default=15.0,
                   help="补测所需的最小峰值信噪比")
    return p.parse_args()


class Band:
    """一个波段的图像/WCS/孔径/统计信息。"""

    def __init__(self, img: Path, sat: Path, wcs: Path, label: str,
                 aperture_rule: str = "fwhm", aperture_factor: float = 2.5):
        self.label = label
        self.aperture_rule = aperture_rule
        self.aperture_factor = aperture_factor
        self._ap = None
        self.data, self.sat_mask, self.wcs, self.fwhm = load_band_data(img, sat, wcs)
        from astropy.wcs.utils import proj_plane_pixel_scales
        self.pixscale = float(np.mean(proj_plane_pixel_scales(self.wcs)) * 3600.0)
        _, self.bg_med, self.bg_std = sigma_clipped_stats(
            self.data[np.isfinite(self.data)], sigma=3.0
        )
        self.h, self.w = self.data.shape
        self._relaxed = None

    @property
    def aperture(self) -> dict:
        if self._ap is None:
            self._ap = choose_aperture(self.data, self.sat_mask, self.fwhm,
                                       rule=self.aperture_rule,
                                       factor=self.aperture_factor)
        return self._ap

    @property
    def r_ap(self) -> float:
        return self.aperture["r_ap"]

    @property
    def apcorr(self) -> float:
        return self.aperture["apcorr"]

    @property
    def annulus(self) -> tuple[float, float]:
        return max(self.r_ap + 4.0, 3.5 * self.fwhm), max(self.r_ap + 10.0, 5.5 * self.fwhm)

    def in_field(self, x: float, y: float) -> bool:
        return bool(np.isfinite(x) and np.isfinite(y)
                    and 15 <= x <= self.w - 15 and 15 <= y <= self.h - 15)

    def peak_snr(self, x: float, y: float, box: int = 5) -> float:
        xi, yi = int(round(x)), int(round(y))
        cut = self.data[max(0, yi - box):yi + box + 1, max(0, xi - box):xi + box + 1]
        if cut.size == 0:
            return float("nan")
        return float((np.nanmax(cut) - self.bg_med) / max(self.bg_std, 1e-6))

    def relaxed_detections(self):
        """放宽 DAO 形状判据的检测列表（用于补测被 sharpness 判据剔除的胖星像）。

        形状判据统一由 sa92_dao.make_dao(..., relaxed=True) 提供，
        不再在本脚本里硬编码 sharpness_range / roundness_range（避免两处口径漂移）。
        """
        if self._relaxed is None:
            tab = make_dao(self.fwhm, 3.5 * self.bg_std, relaxed=True)(
                np.nan_to_num(self.data - self.bg_med, nan=0.0)
            )
            if tab is None or len(tab) == 0:
                self._relaxed = np.empty((0, 2), dtype=float)
            else:
                xcol, ycol = centroid_cols(tab)
                self._relaxed = np.column_stack([
                    np.asarray(tab[xcol], dtype=float),
                    np.asarray(tab[ycol], dtype=float),
                ])
        return self._relaxed

    def measure(self, xy: np.ndarray) -> pd.DataFrame:
        r_in, r_out = self.annulus
        return measure_positions(self.data, self.sat_mask, xy, self.r_ap, r_in, r_out,
                                 apcorr=self.apcorr)


def _link_standards(
    cat_coords: SkyCoord, std_df: pd.DataFrame, max_arcsec: float
) -> tuple[np.ndarray, np.ndarray]:
    """把单波段 standards_*.csv 一对一回连到星表（两边互为最近邻）。

    单边 match_to_catalog_sky 会让两颗星表星抢同一行 standards，同一颗实测星
    被当成两颗标准星塞进拟合。返回 (matched[n_cat], idx[n_cat])。
    """
    std_c = SkyCoord(np.asarray(std_df["ra"], dtype=float) * u.deg,
                     np.asarray(std_df["dec"], dtype=float) * u.deg)
    ci, si, _ = mutual_sky_match(cat_coords, std_c, max_arcsec)
    matched = np.zeros(len(cat_coords), dtype=bool)
    idx = np.zeros(len(cat_coords), dtype=int)
    matched[ci] = True
    idx[ci] = si
    return matched, idx


def _blend_mask(
    std_df: pd.DataFrame, matched: np.ndarray, idx: np.ndarray, n_cat: int
) -> np.ndarray:
    """读取 standards_*.csv 的 blended 标记并对齐到星表行；没有该列则全 False。"""
    out = np.zeros(n_cat, dtype=bool)
    if "blended" not in std_df.columns:
        return out
    raw = std_df["blended"]
    if raw.dtype == bool:
        vals = raw.to_numpy(dtype=bool)
    else:  # CSV 里可能是 True/False/1/0 字符串
        vals = raw.astype(str).str.strip().str.lower().isin(("true", "1", "yes")).to_numpy()
    out[matched] = vals[idx[matched]]
    return out


def main() -> int:
    args = parse_args()
    args.wcs_b = _prefer_refit(args.wcs_b, DEFAULT_WCS_B)
    args.wcs_v = _prefer_refit(args.wcs_v, DEFAULT_WCS_V)
    for p in (args.std_b, args.std_v, args.catalog, args.img_b, args.img_v):
        if not p.exists():
            print(f"[错误] 找不到输入文件 {p}", file=sys.stderr)
            return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cat_df = pd.read_csv(args.catalog)
    cat_coords = parse_catalog_skycoords(cat_df)
    name_col = next((c for c in ["Star", "Name", "name", "ID", "id"] if c in cat_df.columns), None)
    if name_col is None:
        print("[错误] 星表缺少 Star/Name 列。", file=sys.stderr)
        return 1
    # 星表星等/误差统一走公共库：不再假设 "Vmag" / "B-V" 列一定存在。
    cat_v, cat_ev = extract_band_mag_and_err(cat_df, "V")
    cat_b, cat_eb = extract_band_mag_and_err(cat_df, "B")
    cat_bv = cat_b - cat_v

    sb, sv = pd.read_csv(args.std_b), pd.read_csv(args.std_v)
    if len(sb) == 0 or len(sv) == 0:
        print("[错误] standards_B.csv 或 standards_V.csv 为空。", file=sys.stderr)
        return 1
    mb, ib = _link_standards(cat_coords, sb, args.match_arcsec)
    mv, iv = _link_standards(cat_coords, sv, args.match_arcsec)
    print(f"[读取] standards_B.csv {len(sb)} 行 / standards_V.csv {len(sv)} 行; "
          f"按 {args.match_arcsec}\" 互为最近邻回连星表: "
          f"B {int(mb.sum())}, V {int(mv.sum())} / {len(cat_df)} 颗")

    bands = {
        "B": Band(args.img_b, args.sat_b, args.wcs_b, "B", args.aperture_rule, args.aperture_factor),
        "V": Band(args.img_v, args.sat_v, args.wcs_v, "V", args.aperture_rule, args.aperture_factor),
    }
    xy_img = {b: bands[b].wcs.world_to_pixel(cat_coords) for b in bands}
    in_field = {b: np.array([bands[b].in_field(x, y) for x, y in zip(*xy_img[b])]) for b in bands}
    print(f"[视场] B 内 {int(in_field['B'].sum())} 颗, V 内 {int(in_field['V'].sum())} 颗, "
          f"两图都在 {int((in_field['B'] & in_field['V']).sum())} 颗")

    # ---------- 单波段取值 ----------
    snr_b = np.where(mb, sb["snr"].to_numpy()[ib], np.nan)
    snr_v = np.where(mv, sv["snr"].to_numpy()[iv], np.nan)
    sat_b = np.where(mb, sb["saturated"].to_numpy()[ib], True).astype(bool)
    sat_v = np.where(mv, sv["saturated"].to_numpy()[iv], True).astype(bool)
    mib = np.where(mb, sb["m_inst"].to_numpy()[ib], np.nan)
    miv = np.where(mv, sv["m_inst"].to_numpy()[iv], np.nan)
    eib = np.where(mb, sb["m_inst_err"].to_numpy()[ib], np.nan)
    eiv = np.where(mv, sv["m_inst_err"].to_numpy()[iv], np.nan)
    xb = np.where(mb, sb["x"].to_numpy()[ib], np.nan)
    yb = np.where(mb, sb["y"].to_numpy()[ib], np.nan)
    xv = np.where(mv, sv["x"].to_numpy()[iv], np.nan)
    yv = np.where(mv, sv["y"].to_numpy()[iv], np.nan)
    # 混合星（孔径内有邻星）：standards_*.csv 有 blended 列时必须剔除
    blend_b = _blend_mask(sb, mb, ib, len(cat_df))
    blend_v = _blend_mask(sv, mv, iv, len(cat_df))
    blended = blend_b | blend_v

    peak_b = np.array([bands["B"].peak_snr(x, y) if in_field["B"][i] else np.nan
                       for i, (x, y) in enumerate(zip(*xy_img["B"]))])
    peak_v = np.array([bands["V"].peak_snr(x, y) if in_field["V"][i] else np.nan
                       for i, (x, y) in enumerate(zip(*xy_img["V"]))])

    # ---------- 联合定标（样本 = 阶段四的两波段合格标准星） ----------
    both = mb & mv
    good = (both & (~sat_b) & (~sat_v)
            & (snr_b >= args.min_snr) & (snr_v >= args.min_snr)
            & (~blended)
            & np.isfinite(cat_b) & np.isfinite(cat_v))
    if blended.any():
        print(f"[质量] standards_*.csv 标记为 blended 的标准星 {int(blended.sum())} 颗，"
              f"已从联合拟合剔除")
    if good.sum() < 4:
        print(f"[错误] 双波段合格标准星只有 {int(good.sum())} 颗（色项拟合至少需要 4 颗）。",
              file=sys.stderr)
        return 1

    # ---------- 补测阶段四漏掉的标准星 ----------
    recovered: dict[int, dict] = {}
    if not args.no_recover:
        for b in bands:
            band, mm, sm, snr, sat, mi, ei, xx, yy = (
                bands[b], mb if b == "B" else mv, None, snr_b if b == "B" else snr_v,
                sat_b if b == "B" else sat_v, mib if b == "B" else miv,
                eib if b == "B" else eiv, xb if b == "B" else xv, yb if b == "B" else yv,
            )
            pk = peak_b if b == "B" else peak_v
            need = [i for i in range(len(cat_df)) if in_field[b][i] and not mm[i] and pk[i] >= args.recover_peak_snr]
            if not need:
                continue
            det = band.relaxed_detections()
            if len(det) == 0:
                continue
            for i in need:
                x0, y0 = xy_img[b][0][i], xy_img[b][1][i]
                d = np.hypot(det[:, 0] - x0, det[:, 1] - y0)
                j = int(np.argmin(d))
                if d[j] * band.pixscale > 10.0:      # 限制在 10" 内
                    continue
                ph = band.measure(det[j:j + 1]).iloc[0]
                if ph["saturated"] or ph["snr"] < args.min_snr:
                    continue
                recovered.setdefault(i, {})[b] = {
                    "x": float(det[j, 0]), "y": float(det[j, 1]),
                    "m_inst": float(ph["m_inst"]), "m_inst_err": float(ph["m_inst_err"]),
                    "snr": float(ph["snr"]),
                }
                print(f"[补测] {str(cat_df[name_col].iloc[i]).strip()}  {b}: "
                      f"V={cat_v[i]:.2f} -> m_inst={ph['m_inst']:.3f}, SNR={ph['snr']:.1f} "
                      f"(原检测列表漏检)")

    for i, extra in recovered.items():
        for b, v in extra.items():
            if b == "B":
                mib[i], eib[i], snr_b[i], sat_b[i] = v["m_inst"], v["m_inst_err"], v["snr"], False
                xb[i], yb[i] = v["x"], v["y"]
            else:
                miv[i], eiv[i], snr_v[i], sat_v[i] = v["m_inst"], v["m_inst_err"], v["snr"], False
                xv[i], yv[i] = v["x"], v["y"]
    has_b = np.isfinite(mib)
    has_v = np.isfinite(miv)

    # ---------- 联合色项拟合（在补测之后计算，样本仍是 good，补测星不参与） ----------
    # 统一走 sa92_standards.fit_color_transform（加权最小二乘 + 3σ 单调剪切，
    # auto 模式自动判线性/二次），与 sa92_pick_best10.py / sa92_bv_color_transform.py 一致。
    bv_inst = mib - miv
    bv_ierr = np.hypot(eib, eiv)
    bv_cat = cat_b - cat_v
    bv_cat_err = np.hypot(cat_eb, cat_ev)

    # 拟合权重 = 仪器色误差 ⊕ 星表色误差（星表缺误差列时用 DEFAULT_CATALOG_MAG_ERR）
    fit_err_bv = np.hypot(bv_ierr[good], bv_cat_err[good])
    model_bv = fit_color_transform(bv_inst[good], bv_cat[good], fit_err_bv, kind="auto")

    v_diff = cat_v[good] - miv[good]
    v_fit_err = np.hypot(eiv[good], cat_ev[good])
    model_v = fit_color_transform(bv_cat[good], v_diff, v_fit_err, kind="linear")

    # 被 3σ 剪切剔除的星：以前 status="clipped" 是永远走不到的死分支，
    # 现在直接把模型返回的 clipped 掩膜映射回星表行号。
    good_idx = np.where(good)[0]
    clipped = np.zeros(len(cat_df), dtype=bool)
    clipped[good_idx[model_bv.clipped]] = True
    clipped[good_idx[model_v.clipped]] = True
    print(f"[拟合] 色项模型 {model_bv.kind}: 样本 {model_bv.n_used}/{int(good.sum())} 颗, "
          f"3σ 剪切 {int(model_bv.clipped.sum())} 颗; "
          f"V 模型样本 {model_v.n_used}/{int(good.sum())} 颗, 剪切 {int(model_v.clipped.sum())} 颗")

    # ---------- 合成表 ----------
    # B/V 的星等与误差统一走 propagate_bv_errors：二次色项、c_v·σ_BV 与
    # B/V 共享 m_inst_V 的相关项都在里面处理，不再手搓误差公式。
    bv_meas, bv_e, v_corr, v_std_err, b_std_err = propagate_bv_errors(
        model_bv, model_v, bv_inst, eib, eiv
    )
    v_std = miv + v_corr
    b_std = v_std + bv_meas

    rows = []
    for i in range(len(cat_df)):
        rec_band = ",".join(sorted(recovered[i])) if i in recovered else ""
        if not (in_field["B"][i] or in_field["V"][i]):
            status = "out_of_field"
        elif in_field["B"][i] and not in_field["V"][i]:
            status = "out_of_V_field"
        elif in_field["V"][i] and not in_field["B"][i]:
            status = "out_of_B_field"
        elif good[i] and clipped[i]:
            status = "clipped"
        elif good[i]:
            status = "used_in_fit"
        elif both[i] and (sat_b[i] or sat_v[i]):
            status = "saturated"
        elif both[i] and min(snr_b[i], snr_v[i]) < args.min_snr:
            status = "low_snr"
        elif both[i] and blended[i]:
            status = "blended"
        elif both[i]:
            status = "no_catalog_mag"
        elif rec_band:
            status = "recovered"
        elif has_b[i] and not has_v[i]:
            status = "missing_V"
        elif has_v[i] and not has_b[i]:
            status = "missing_B"
        else:
            status = "missing_both"

        fill = bool(has_b[i] and has_v[i] and not sat_b[i] and not sat_v[i])
        rows.append({
            "star": str(cat_df[name_col].iloc[i]).strip(),
            "ra": round(float(cat_coords[i].ra.deg), 6),
            "dec": round(float(cat_coords[i].dec.deg), 6),
            "in_B": bool(in_field["B"][i]),
            "in_V": bool(in_field["V"][i]),
            "cat_V": round(float(cat_v[i]), 4) if np.isfinite(cat_v[i]) else np.nan,
            "cat_B": round(float(cat_b[i]), 4) if np.isfinite(cat_b[i]) else np.nan,
            "cat_BV": round(float(cat_bv[i]), 4) if np.isfinite(cat_bv[i]) else np.nan,
            "x_B": round(float(xb[i]), 2) if has_b[i] else np.nan,
            "y_B": round(float(yb[i]), 2) if has_b[i] else np.nan,
            "x_V": round(float(xv[i]), 2) if has_v[i] else np.nan,
            "y_V": round(float(yv[i]), 2) if has_v[i] else np.nan,
            "peak_sky_snr_B": round(float(peak_b[i]), 1) if np.isfinite(peak_b[i]) else np.nan,
            "peak_sky_snr_V": round(float(peak_v[i]), 1) if np.isfinite(peak_v[i]) else np.nan,
            "m_inst_B": round(float(mib[i]), 4) if has_b[i] else np.nan,
            "m_inst_V": round(float(miv[i]), 4) if has_v[i] else np.nan,
            "snr_B": round(float(snr_b[i]), 1) if has_b[i] else np.nan,
            "snr_V": round(float(snr_v[i]), 1) if has_v[i] else np.nan,
            "sat_B": bool(sat_b[i]) if has_b[i] else None,
            "sat_V": bool(sat_v[i]) if has_v[i] else None,
            "B_std": round(float(b_std[i]), 4) if fill else np.nan,
            "B_std_err": round(float(b_std_err[i]), 4) if fill else np.nan,
            "V_std": round(float(v_std[i]), 4) if fill else np.nan,
            "V_std_err": round(float(v_std_err[i]), 4) if fill else np.nan,
            "BV_color": round(float(bv_meas[i]), 4) if fill else np.nan,
            "BV_color_err": round(float(bv_e[i]), 4) if fill else np.nan,
            "resid_B": round(float(b_std[i] - cat_b[i]), 4) if fill else np.nan,
            "resid_V": round(float(v_std[i] - cat_v[i]), 4) if fill else np.nan,
            "resid_BV": round(float(bv_meas[i] - cat_bv[i]), 4) if fill else np.nan,
            "recovered_band": rec_band,
            "status": status,
            "fit_clipped": bool(good[i] and clipped[i]),
        })

    df = pd.DataFrame(rows)
    order = ["used_in_fit", "clipped", "low_snr", "saturated", "blended", "no_catalog_mag",
             "recovered", "missing_V", "missing_B", "missing_both",
             "out_of_B_field", "out_of_V_field", "out_of_field"]
    df["_o"] = df["status"].map({s: k for k, s in enumerate(order)}).fillna(99)
    df = df.sort_values(["_o", "cat_V"]).drop(columns="_o").reset_index(drop=True)

    used = df[df["status"] == "used_in_fit"]
    rms_B = float(np.sqrt(np.mean(used["resid_B"] ** 2))) if len(used) else float("nan")
    rms_V = float(np.sqrt(np.mean(used["resid_V"] ** 2))) if len(used) else float("nan")
    rms_bv_tab = float(np.sqrt(np.mean(used["resid_BV"] ** 2))) if len(used) else float("nan")

    # B 残差单独做一次 3σ 稳健剪切：联合模型只对 B-V / V 剪切，单颗 B 离群星会把 RMS 拉大。
    # 注意：outlier_B 必须在 df.to_csv() 之前写入，否则列不会出现在 standards_BV.csv 里。
    if len(used) > 3:
        med_B = float(np.median(used["resid_B"]))
        mad_B = 1.4826 * float(np.median(np.abs(used["resid_B"] - med_B)))
        sig_B = max(mad_B, 0.02)
        inl_B = np.abs(used["resid_B"] - med_B) <= 3.0 * sig_B
        rms_B_trim = float(np.sqrt(np.mean(used.loc[inl_B, "resid_B"] ** 2)))
        df["outlier_B"] = np.abs(df["resid_B"] - med_B) > 3.0 * sig_B
    else:
        rms_B_trim, sig_B = rms_B, float("nan")
        df["outlier_B"] = False

    out_csv = args.out_dir / "standards_BV.csv"
    df.to_csv(out_csv, index=False)
    counts = df["status"].value_counts().to_dict()

    lines = [
        "SA92 Landolt 标准星 B/V 联合表 —— 拟合元信息",
        f"生成时间: {datetime.now().isoformat(timespec='seconds')}",
        "数据来源: standards_B.csv + standards_V.csv (阶段四存档, 未重新测光)",
        f"星表: {args.catalog} ({len(cat_df)} 颗)",
        f"图像: {args.img_b} / {args.img_v}",
        f"孔径规则: {args.aperture_rule} (r = {args.aperture_factor}×FWHM)",
        f"孔径: B r={bands['B'].r_ap:.2f}px (FWHM {bands['B'].fwhm:.2f}px), "
        f"V r={bands['V'].r_ap:.2f}px (FWHM {bands['V'].fwhm:.2f}px)",
        "",
        "模型 (fit_color_transform 加权最小二乘 + 3σ 单调剪切, 与 sa92_pick_best10.py 相同):",
        "  B - V = f(b_inst - v_inst)   [auto: 二次项显著(>=3σ)才用二次]",
        *(f"  {ln}" for ln in model_bv.summary().splitlines()),
        "  V = v_inst + g(B - V)        [线性]",
        *(f"  {ln}" for ln in model_v.summary().splitlines()),
        "  B = V + (B - V)",
        "误差传播: propagate_bv_errors (二次色项导数、c_v·σ_BV、B/V 共享 m_inst_V 的相关项均已计入)",
        f"星表误差: e_B/e_V 列优先, 缺列时用默认 {DEFAULT_CATALOG_MAG_ERR:.2f} mag",
        "",
        f"拟合样本: 双波段合格 {int(good.sum())} 颗 (未饱和, SNR_B/V >= {args.min_snr:g}, 非 blended)",
        f"  色项模型实际入拟合 {model_bv.n_used} 颗 (3σ 剪切 {int(model_bv.clipped.sum())} 颗); "
        f"V 模型实际入拟合 {model_v.n_used} 颗 (剪切 {int(model_v.clipped.sum())} 颗)",
        f"  表中 status=clipped: {int((df['status'] == 'clipped').sum())} 颗",
        f"样本残差 RMS: B = {rms_B:.4f} mag, V = {rms_V:.4f} mag, B-V = {rms_bv_tab:.4f} mag",
        f"B 残差 3σ 剪切后 RMS = {rms_B_trim:.4f} mag (σ_rob = {sig_B:.4f}); "
        f"outlier_B 标记 {int(df['outlier_B'].sum())} 颗",
        "",
        "状态统计:",
        *[f"  {k}: {v}" for k, v in counts.items()],
        "",
        STATUS_DOC.rstrip(),
        "",
        "说明:",
        "  * 单波段零点见 standards_B.csv / standards_V.csv（各自的 Z 与 RMS 在那里），",
        "    本表的 B_std/V_std 来自联合色项模型, 两者不可混用。",
        "  * 本表样本 = 阶段四 (3.5σ 检测列表) 的双波段合格星; sa92_pick_best10.py 用 5σ 检测列表,",
        "    样本成员略有不同, 联合系数可相差 ~0.01–0.02，属正常范围。",
        "  * status=clipped 是色项拟合(对 B-V / V)的 3σ 剪切; outlier_B 是 B 残差单独做的",
        "    3σ 稳健剪切, 两者口径不同, 不要混用。",
        "  * recovered 行是用放宽 DAO 形状判据补测的星, 只用于补全表格, 未参与本次拟合;",
        "    若要让它们参与定标, 应回到阶段四重跑并放宽检测判据。",
        "  * peak_sky_snr_* 是在星表位置 11x11 像元内的峰值信噪比, 用来判断",
        "    missing_* 的星究竟是\"视场内太暗\"还是\"被形状判据剔除\"。",
    ]
    fit_txt = args.out_dir / "standards_BV_fit.txt"
    fit_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for ln in model_bv.summary().splitlines():
        print(f"[色项] {ln}")
    for ln in model_v.summary().splitlines():
        print(f"[V定标] {ln}")
    print(f"[样本] 合格 {int(good.sum())} 颗, status=clipped {int((df['status'] == 'clipped').sum())} 颗; "
          f"残差 RMS: B={rms_B:.4f} (3σ 剪切后 {rms_B_trim:.4f}), V={rms_V:.4f}, B-V={rms_bv_tab:.4f}")
    print(f"[状态] {counts}")
    print(f"[输出] {out_csv}\n[输出] {fit_txt}\n")
    show = ["star", "cat_V", "cat_B", "cat_BV", "V_std", "B_std", "BV_color",
            "resid_V", "resid_B", "outlier_B", "status"]
    print(df[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
