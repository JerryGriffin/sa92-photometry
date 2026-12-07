#!/usr/bin/env python3
"""
SA92 大气消光（atmospheric extinction）工具。

项目里原先没有任何消光改正：零点 Z 是在"标准星所在的平均大气质量"下拟合的，
k·X 这一项被整体吸收进了 Z。本模块把这项单独提出来，提供：

  1. 大气质量 X 的计算（时角 / 高度角 / 两种 airmass 公式）；
  2. 消光模型  m_obs = m_above + k·X  与  m_std = m_inst - k·(X - X0) + Z(+色项)；
  3. 零点 Z、消光系数 k、色项 c 的联合加权最小二乘（含二阶消光项）；
  4. 误差传播（用拟合协方差矩阵）；
  5. 诊断：k 在该数据上到底能不能定出来（简并判据）。

公式与推导见 sa92_extinction_guide.md。
纯命令行工具，不弹窗：

  python ./sa92_extinction.py airmass --ra 13.81 --dec -0.26 --utc 2026-11-29T23:30 --lon 114 --lat 22.5
  python ./sa92_extinction.py fov     --wcs ./wcs_B.fits --utc 2026-11-29T23:30 --lon 114 --lat 22.5
  python ./sa92_extinction.py fit     --csv ./dsh/standards_B.csv --inst-col m_inst --cat-col cat_mag --airmass-col airmass
  python ./sa92_extinction.py selftest
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# 0. 常用常数：典型台址的消光系数 (mag / airmass)
#    Bessel (1990) PASP 102, 1181; Landolt (1992) AJ 104, 340 的典型值。
#    实际台址受海拔、气溶胶影响很大，这里只作默认假设，真值必须自己测（见 guide）。
# --------------------------------------------------------------------------
DEFAULT_EXTINCTION = {
    "U": 0.50,
    "B": 0.28,
    "V": 0.16,
    "R": 0.10,
    "I": 0.07,
}


# --------------------------------------------------------------------------
# 1. 时间与大气质量
# --------------------------------------------------------------------------
def julian_date(dt_utc: datetime) -> float:
    """UTC 时刻的儒略日（Meeus, Astronomical Algorithms, 7.1 式）。"""
    if dt_utc.tzinfo is not None:
        dt_utc = dt_utc.astimezone(timezone.utc).replace(tzinfo=None)
    y, m = dt_utc.year, dt_utc.month
    d = (dt_utc.day
         + (dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0) / 24.0)
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return (math.floor(365.25 * (y + 4716))
            + math.floor(30.6001 * (m + 1)) + d + b - 1524.5)


def gmst_deg(jd: float) -> float:
    """格林尼治平恒星时（度），Meeus 12.4 式。"""
    t = (jd - 2451545.0) / 36525.0
    g = (280.46061837 + 360.98564736629 * (jd - 2451545.0)
         + 0.000387933 * t * t - t * t * t / 38710000.0)
    return g % 360.0


def lst_deg(jd: float, lon_deg: float) -> float:
    """地方平恒星时（度）。lon_deg 东经为正。"""
    return (gmst_deg(jd) + lon_deg) % 360.0


def hour_angle_deg(ra_deg: float, lst: float) -> float:
    """时角 H = LST - RA（度，折算到 [-180, 180)）。"""
    return (lst - ra_deg + 180.0) % 360.0 - 180.0


def precess_j2000_to_date(ra_deg: float, dec_deg: float, jd: float
                          ) -> tuple[float, float]:
    """
    J2000 平赤道 → 观测时刻平赤道（IAU 1976 岁差，Meeus 21.2/21.3 式，精度 < 0.01″）。

    必须做这一步：WCS 给的 CRVAL 是 J2000，而我们算时角用的 LST 是"当日平恒星时"，
    两者必须用同一历元。不做岁差，26 年后赤经会差 ~0.36°（≈ 大气质量 0.005）。
    """
    t = (jd - 2451545.0) / 36525.0
    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t ** 3) / 3600.0
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t ** 3) / 3600.0
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t ** 3) / 3600.0

    a0, d0 = math.radians(ra_deg), math.radians(dec_deg)
    a0z = a0 + math.radians(zeta)
    a = math.atan2(math.cos(d0) * math.sin(a0z),
                   math.cos(math.radians(theta)) * math.cos(d0) * math.cos(a0z)
                   - math.sin(math.radians(theta)) * math.sin(d0))
    ra_out = math.degrees(a) + z
    s = (math.sin(math.radians(theta)) * math.cos(d0) * math.cos(a0z)
         + math.cos(math.radians(theta)) * math.sin(d0))
    return ra_out % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, s))))


def altitude_deg(ra_deg: float, dec_deg: float, lst: float, lat_deg: float) -> float:
    """高度角 h：sin h = sinφ·sinδ + cosφ·cosδ·cosH。"""
    h = hour_angle_deg(ra_deg, lst)
    phi, dec, hh = map(math.radians, (lat_deg, dec_deg, h))
    s = (math.sin(phi) * math.sin(dec)
         + math.cos(phi) * math.cos(dec) * math.cos(hh))
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def airmass_secant(alt_deg: float) -> float:
    """平面平行大气近似：X = 1 / sin(h) = sec z。h < 15° 时误差迅速增大。"""
    if alt_deg <= 0:
        return float("inf")
    return 1.0 / math.sin(math.radians(alt_deg))


def airmass_kasten_young(alt_deg: float) -> float:
    """
    Kasten & Young (1989, Applied Optics 28, 4735) 的经验公式，0° < h < 90° 都可用：

        X = 1 / [ sin h + 0.50572·(h + 6.07995)^(-1.6364) ]      (h 以度为单位)

    h=90° 时给出 1.0000，h=30° 时 1.9954，h=0° 时 37.92。
    """
    if alt_deg <= 0:
        return float("inf")
    s = math.sin(math.radians(alt_deg))
    return 1.0 / (s + 0.50572 * (alt_deg + 6.07995) ** -1.6364)


def airmass_from_radec(
    ra_deg: float,
    dec_deg: float,
    jd: float,
    lon_deg: float,
    lat_deg: float,
    model: str = "kasten_young",
    epoch: str = "j2000",
) -> tuple[float, float, float, float]:
    """
    由赤经赤纬 + 时刻 + 台址求 (高度角, 大气质量, 恒星时, 时角)。

    epoch="j2000" 时先把坐标岁差到观测当日（WCS 的 CRVAL 是 J2000）；
    epoch="of_date" 表示传入的已经是当日的平赤道坐标。
    """
    if epoch == "j2000":
        ra_deg, dec_deg = precess_j2000_to_date(ra_deg, dec_deg, jd)
    lst = lst_deg(jd, lon_deg)
    alt = altitude_deg(ra_deg, dec_deg, lst, lat_deg)
    x = airmass_secant(alt) if model == "secant" else airmass_kasten_young(alt)
    return alt, x, lst, hour_angle_deg(ra_deg, lst)


# --------------------------------------------------------------------------
# 2. 消光模型
# --------------------------------------------------------------------------
def above_atmosphere(m_inst: float, x: float, k: float, x_ref: float = 1.0) -> float:
    """把大气内的仪器星等改正到大气外：m_above = m_inst - k·(X - X_ref)。"""
    return m_inst - k * (x - x_ref)


def at_airmass(m_above: float, x: float, k: float, x_ref: float = 1.0) -> float:
    """反向：把大气外星等换算到某个大气质量 X 下的观测值。"""
    return m_above + k * (x - x_ref)


def extinction_term(band: str, x: float, k: float | None = None) -> float:
    """k·X —— 该波段在该大气质量下的消光量（mag）。"""
    kk = DEFAULT_EXTINCTION.get(band.upper(), 0.0) if k is None else k
    return kk * x


# --------------------------------------------------------------------------
# 3. 零点 + 消光系数 + 色项的联合最小二乘
# --------------------------------------------------------------------------
@dataclass
class ExtinctionFit:
    """联合定标结果。模型（已中心化）：

        m_cat - m_inst = Z0 - k·(X - X0) + c·(color - color0) [- k2·(color-color0)·(X-X0)]

    Z0 是"在 (X0, color0) 处"的零点；k 为消光系数，c 为色项。
    """

    z: float
    k: float
    c: float
    z_err: float
    k_err: float
    c_err: float
    x0: float
    color0: float
    x_min: float
    x_max: float
    sigma_x: float
    rms: float
    n_used: int
    n_total: int
    cov: np.ndarray
    cond: float
    corr_zk: float
    with_color_extinction: bool = False
    k2: float = 0.0
    k2_err: float = 0.0
    degenerate: bool = False
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"样本 {self.n_used}/{self.n_total}   大气质量范围 X = {self.x_min:.3f} … {self.x_max:.3f}"
            f"  (σ_X = {self.sigma_x:.4f}, 参考 X0 = {self.x0:.3f})",
            f"零点   Z0 = {self.z:+.4f} ± {self.z_err:.4f} mag   (在 X0, color={self.color0:+.3f} 处)",
            f"消光   k  = {self.k:+.4f} ± {self.k_err:.4f} mag/airmass",
            f"色项   c  = {self.c:+.4f} ± {self.c_err:.4f} mag/mag",
        ]
        if self.with_color_extinction:
            lines.append(f"二阶   k2 = {self.k2:+.4f} ± {self.k2_err:.4f} mag/airmass/mag")
        lines += [
            f"残差   RMS = {self.rms:.4f} mag",
            f"诊断   cond = {self.cond:.1f},  corr(Z,k) = {self.corr_zk:+.3f}",
        ]
        for w in self.warnings:
            lines.append("警告   " + w)
        return "\n".join(lines)


def _design(x: np.ndarray, color: np.ndarray | None, x0: float, color0: float,
            with_color_ext: bool) -> np.ndarray:
    cols = [np.ones_like(x), -(x - x0)]
    if color is not None:
        cols.append(color - color0)
        if with_color_ext:
            cols.append(-(color - color0) * (x - x0))
    return np.column_stack(cols)


def fit_extinction(
    m_inst: np.ndarray,
    m_cat: np.ndarray,
    x: np.ndarray,
    e_inst: np.ndarray | None = None,
    e_cat: np.ndarray | None = None,
    color: np.ndarray | None = None,
    x0: float | None = None,
    color0: float | None = None,
    with_color_extinction: bool = False,
    sigma_clip: float = 3.0,
    max_iters: int = 5,
    min_x_span: float = 0.20,
) -> ExtinctionFit:
    """
    联合求解 (Z0, k, c[, k2])。

    m_inst, m_cat, x, color 为一维等长数组；e_inst/e_cat 为对应 1σ 误差（缺省按 0.02）。
    内部做 sigma 剪切，返回协方差矩阵以便误差传播。
    """
    m_inst = np.asarray(m_inst, float)
    m_cat = np.asarray(m_cat, float)
    x = np.asarray(x, float)
    n = len(m_inst)
    if not (len(m_cat) == len(x) == n):
        raise ValueError("m_inst / m_cat / x 长度不一致")
    if color is not None:
        color = np.asarray(color, float)

    e_inst = np.full(n, 0.02) if e_inst is None else np.asarray(e_inst, float)
    e_cat = np.full(n, 0.02) if e_cat is None else np.asarray(e_cat, float)
    ok = (np.isfinite(m_inst) & np.isfinite(m_cat) & np.isfinite(x)
          & np.isfinite(e_inst) & np.isfinite(e_cat))
    if color is not None:
        ok &= np.isfinite(color)
    if ok.sum() < 4:
        raise ValueError(f"有效样本只有 {int(ok.sum())} 个，无法同时拟合 Z 与 k")

    x_used = x[ok]
    x0 = float(np.mean(x_used)) if x0 is None else float(x0)
    color0 = float(np.mean(color[ok])) if (color is not None and color0 is None) else float(color0 or 0.0)

    y = m_cat - m_inst
    w = 1.0 / np.maximum(e_inst ** 2 + e_cat ** 2, 1e-8)
    mask = ok.copy()
    coef = np.zeros(3 + int(with_color_extinction))
    cov = np.eye(len(coef))

    for _ in range(max_iters):
        rows = np.where(mask)[0]
        a = _design(x[rows], None if color is None else color[rows],
                    x0, color0, with_color_extinction)
        ww = np.sqrt(w[rows])
        ata = a.T @ (a * ww[:, None] ** 2)
        aty = a.T @ (y[rows] * w[rows])
        coef = np.linalg.solve(ata, aty)
        cov = np.linalg.inv(ata)
        res = y - _design(x, None if color is None else color, x0, color0,
                          with_color_extinction) @ coef
        mad = np.median(np.abs(res[mask] - np.median(res[mask])))
        sigma_rob = max(1.4826 * mad, 0.01)
        new_mask = ok & (np.abs(res) <= sigma_clip * sigma_rob)
        if new_mask.sum() < 4 or np.array_equal(new_mask, mask):
            break
        mask = new_mask

    res_used = res[mask]
    rms = float(np.std(res_used, ddof=len(coef))) if len(res_used) > len(coef) else float("nan")
    errs = np.sqrt(np.diag(cov))
    span = float(x_used.max() - x_used.min())
    cond = float(np.linalg.cond(_design(x[mask], None if color is None else color[mask],
                                        x0, color0, with_color_extinction)))
    corr_zk = float(cov[0, 1] / max(errs[0] * errs[1], 1e-12))

    warns = []
    degenerate = span < min_x_span
    if degenerate:
        warns.append(
            f"大气质量跨度只有 {span:.3f}（< {min_x_span}），Z 与 k 严重简并："
            f"σ_k = {errs[1]:.2f} mag/airmass，k 在本数据上不可测。"
        )
    if abs(corr_zk) > 0.9:
        warns.append(f"corr(Z,k) = {corr_zk:+.2f}，零点与消光系数几乎完全反相关。")

    return ExtinctionFit(
        z=float(coef[0]), k=float(coef[1]),
        c=float(coef[2]) if len(coef) > 2 else 0.0,
        z_err=float(errs[0]), k_err=float(errs[1]),
        c_err=float(errs[2]) if len(coef) > 2 else 0.0,
        x0=x0, color0=color0,
        x_min=float(x_used.min()), x_max=float(x_used.max()),
        sigma_x=float(np.std(x_used)),
        rms=rms, n_used=int(mask.sum()), n_total=int(n),
        cov=cov, cond=cond, corr_zk=corr_zk,
        with_color_extinction=with_color_extinction,
        k2=float(coef[3]) if len(coef) > 3 else 0.0,
        k2_err=float(errs[3]) if len(coef) > 3 else 0.0,
        degenerate=degenerate, warnings=warns,
    )


def predicted_mag(
    fit: ExtinctionFit, m_inst: float, x: float,
    color: float | None = None, e_inst: float = 0.0,
) -> tuple[float, float]:
    """
    用拟合结果把一颗星改正到"大气外"（即 Z0 所在的大气质量 X0），并给出 1σ 误差：

        m = m_inst + aᵀθ,   a = (1, -(X-X0), color-color0),  θ = (Z, k, c)
        σ² = σ_inst² + aᵀ·cov·a + rms²

    aᵀ·cov·a 自动包含 σ_Z²、σ_k²、σ_c² 以及它们之间的全部协方差（这正是
    单视场外推时误差会爆掉的地方：σ_k 很大且与 Z 强反相关）。
    """
    dx = x - fit.x0
    npar = fit.cov.shape[0]
    a = np.array([1.0, -dx]) if npar == 2 else np.array(
        [1.0, -dx, 0.0 if color is None else color - fit.color0]
    )
    theta = np.array([fit.z, fit.k]) if npar == 2 else np.array([fit.z, fit.k, fit.c])
    mag = m_inst + float(a @ theta)
    var = float(e_inst) ** 2 + float(a @ fit.cov @ a)
    if np.isfinite(fit.rms):
        var += fit.rms ** 2
    return mag, float(math.sqrt(max(var, 0.0)))


# --------------------------------------------------------------------------
# 4. 命令行
# --------------------------------------------------------------------------
def _parse_utc(s: str) -> datetime:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise SystemExit(f"[错误] 无法解析 UTC 时间: {s}（用 2026-11-29T23:30 这种格式）")


def cmd_airmass(args) -> int:
    dt = _parse_utc(args.utc)
    jd = julian_date(dt)
    alt, x, lst, ha = airmass_from_radec(
        args.ra, args.dec, jd, args.lon, args.lat, args.model
    )
    x_sec = airmass_secant(alt)
    print(f"UTC {dt.isoformat()}  JD = {jd:.5f}")
    print(f"台址 lon={args.lon:.3f}° lat={args.lat:.3f}°")
    print(f"LST = {lst:.4f}° ({lst/15:.4f} h),  H = {ha:+.3f}°")
    print(f"高度角 h = {alt:+.3f}°")
    if alt <= 0:
        print("目标在地平线以下，大气质量无意义。")
        return 1
    print(f"大气质量 X: sec z = {x_sec:.4f}   Kasten-Young = {x:.4f}   (model={args.model})")
    for band in ("U", "B", "V", "R", "I"):
        k = DEFAULT_EXTINCTION[band]
        print(f"  k_{band} = {k:.2f} → 消光量 k·X = {k * x:.3f} mag"
              f"  (相对天顶 {k * (x - 1.0):+.3f} mag)")
    return 0


def cmd_fov(args) -> int:
    """给定一小时刻，算整个视场（四角 + 中心）的大气质量跨度。"""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(args.wcs) as hdul:
        hdr = hdul[0].header.copy()
    if int(hdr.get("NAXIS", 0)) == 0:
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = int(hdr.get("IMAGEW", 4788))
        hdr["NAXIS2"] = int(hdr.get("IMAGEH", 3192))
    w = WCS(hdr, naxis=2)
    nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])

    dt = _parse_utc(args.utc)
    jd = julian_date(dt)
    pts = [(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1), (nx / 2, ny / 2)]
    rows = []
    for i, (px, py) in enumerate(pts):
        ra, dec = w.pixel_to_world_values(px, py)
        alt, x, lst, ha = airmass_from_radec(ra, dec, jd, args.lon, args.lat, args.model)
        rows.append((i, ra, dec, alt, x if alt > 0 else float("nan")))
    print(f"UTC {dt.isoformat()}  台址 lon={args.lon}° lat={args.lat}°  model={args.model}")
    print(f"{'point':>10} {'RA(deg)':>10} {'Dec(deg)':>10} {'alt':>8} {'X':>8}")
    names = ["corner00", "corner10", "corner01", "corner11", "center"]
    for (i, ra, dec, alt, x), nm in zip(rows, names):
        xs_ = f"{x:8.4f}" if np.isfinite(x) else "     ---"
        print(f"{nm:>10} {ra:10.4f} {dec:10.4f} {alt:8.3f} {xs_}")
    xs = np.array([r[4] for r in rows], dtype=float)
    if not np.all(np.isfinite(xs)):
        print("\n警告: 至少一个角点在地平线以下，该时刻不能用于消光分析。")
        return 1
    spread = float(xs.max() - xs.min())
    print(f"\n视场内 X 范围 {xs.min():.4f} … {xs.max():.4f}，跨度 {spread:.4f}")
    for band in ("B", "V"):
        print(f"  由视场位置差异引起的 {band} 星等差 = k·ΔX ≈ "
              f"{DEFAULT_EXTINCTION[band] * spread:.3f} mag（可当作位置相关系统项）")
    return 0


def cmd_fit(args) -> int:
    import pandas as pd

    df = pd.read_csv(args.csv)
    for col in (args.inst_col, args.cat_col, args.airmass_col):
        if col not in df.columns:
            print(f"[错误] {args.csv} 缺少列 {col}；现有列: {list(df.columns)}", file=sys.stderr)
            return 1
    color = df[args.color_col].to_numpy(float) if args.color_col else None
    e_inst = df[args.inst_err_col].to_numpy(float) if args.inst_err_col else None
    e_cat = df[args.cat_err_col].to_numpy(float) if args.cat_err_col else None
    fit = fit_extinction(
        df[args.inst_col].to_numpy(float),
        df[args.cat_col].to_numpy(float),
        df[args.airmass_col].to_numpy(float),
        e_inst=e_inst, e_cat=e_cat, color=color,
        with_color_extinction=args.with_color_extinction,
        sigma_clip=args.sigma_clip,
    )
    print(f"[拟合] {args.csv}")
    print(fit.summary())
    if fit.degenerate:
        print("\n结论: 这批数据只能给「该大气质量下的零点」，不能给消光系数。")
        print("      要把 k_λ 定出来，必须让同一批标准星在不同大气质量（跨度 > 0.5）上被观测。")
    return 0


def cmd_selftest(args) -> int:
    """对着 astropy 与已知数值做自检。"""
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  [{'OK ' if good else 'FAIL'}] {name}: {got:.6f} (期望 {want:.6f} ± {tol})")

    print("1) 儒略日")
    check("J2000.0", julian_date(datetime(2000, 1, 1, 12, 0, 0)), 2451545.0, 1e-6)

    print("2) 平恒星时（Meeus vs astropy）")
    from astropy.time import Time
    import astropy.units as u
    dt = datetime(2026, 11, 29, 23, 30, 0)
    jd = julian_date(dt)
    ours = gmst_deg(jd) / 15.0
    ref = Time(dt, scale="utc").sidereal_time("mean", "greenwich").hour
    check("GMST(h)", ours, ref, 1e-4)

    print("3) 大气质量公式")
    check("secant(90°)", airmass_secant(90.0), 1.0, 1e-9)
    check("KY89(90°)", airmass_kasten_young(90.0), 0.99971, 3e-4)
    check("KY89(30°)=1.9954", airmass_kasten_young(30.0), 1.9954, 2e-3)
    check("KY89(10°)≈5.6", airmass_kasten_young(10.0), 5.60, 0.15)

    print("4) 高度角（含岁差，与 astropy AltAz 对比）")
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    loc = EarthLocation(lat=22.5 * u.deg, lon=114.0 * u.deg)
    t = Time(dt, scale="utc")
    ra, dec = 14.0, 0.5
    alt_ref = SkyCoord(ra * u.deg, dec * u.deg).transform_to(
        AltAz(obstime=t, location=loc)).alt.deg
    ra_p, dec_p = precess_j2000_to_date(ra, dec, jd)
    alt_ours = altitude_deg(ra_p, dec_p, lst_deg(jd, 114.0), 22.5)
    check(f"alt(RA={ra},Dec={dec})", alt_ours, alt_ref, 0.02)
    print(f"        J2000 → 当日: RA {ra:.3f} → {ra_p:.3f}, Dec {dec:.3f} → {dec_p:.3f}")

    print("5) 合成数据：拟合能否还原已知 k / c / 星等")
    rng = np.random.default_rng(7)
    n = 40
    x = rng.uniform(1.0, 1.8, n)
    color = rng.uniform(0.2, 1.4, n)
    k_true, z_true, c_true = 0.25, 20.0, 0.05
    m_cat = z_true + c_true * color + rng.normal(0, 0.01, n)
    m_inst = (m_cat - (z_true + c_true * color) + k_true * (x - 1.0)
              + rng.normal(0, 0.01, n))
    fit = fit_extinction(m_inst, m_cat, x, color=color)
    check("k", fit.k, k_true, 0.02)
    check("c", fit.c, c_true, 0.02)
    mag, sigma = predicted_mag(fit, float(m_inst[0]), float(x[0]), float(color[0]))
    check("预测星等", mag, float(m_cat[0]), 0.05)

    print("6) 简并判定：同一大气质量上的标准星")
    m_inst2 = m_inst - k_true * (x - 1.0) + 0.02 * rng.normal(size=n)
    fit2 = fit_extinction(m_inst2, m_cat, rng.normal(1.2, 0.004, n), color=color)
    print(f"  k = {fit2.k:+.3f} ± {fit2.k_err:.2f}  (真实 0.25，ΣX≈0.02 → k 无法测出)")
    ok &= fit2.degenerate and fit2.k_err > 0.5

    print(f"\n{'全部通过' if ok else '有失败项'}")
    return 0 if ok else 1


def cmd_degeneracy(args) -> int:
    """
    用本项目真实的标准星残差演示：单一视场（大气质量跨度≈0）时 Z 与 k 的简并。
    """
    import pandas as pd

    df = pd.read_csv(args.csv)
    for col in (args.inst_col, args.cat_col):
        if col not in df.columns:
            print(f"[错误] {args.csv} 缺少列 {col}", file=sys.stderr)
            return 1
    ok = df["used_in_fit"].to_numpy(bool) if "used_in_fit" in df.columns else np.ones(len(df), bool)
    d = df[ok]
    x = np.full(len(d), 1.2) + np.linspace(-1, 1, len(d)) * args.fov_half_span
    color = d["cat_BV"].to_numpy(float) if "cat_BV" in d.columns else None
    fit = fit_extinction(
        d[args.inst_col].to_numpy(float), d[args.cat_col].to_numpy(float), x,
        color=color, x0=1.2,
    )
    print(f"[演示] {args.csv} 的 {len(d)} 颗标准星，假设全部落在同一个视场里")
    print(f"      大气质量按 X = 1.2 ± {args.fov_half_span:.4f} 分配"
          f"（3.4° 视场在 X≈1.15 时约 ±0.022，在 X≈1.65 时约 ±0.07）")
    print(fit.summary())
    n = len(d)
    sig = fit.rms if np.isfinite(fit.rms) else 0.1
    print("\n解读:")
    print("  σ_k ≈ σ_res · sqrt(12/N) / (X 跨度)   —— 与大气质量跨度成反比，与样本数开方成反比")
    for span in (0.5, 1.0):
        print(f"  以当前 RMS={sig:.3f}、N={n} 计，若 X 跨度做到 {span:.1f}（如 1.1→{1.1+span:.1f}），"
              f"σ_k ≈ {sig * math.sqrt(12.0 / n) / span:.3f} mag/airmass")
    need = 12.0 * (sig / 0.02) ** 2
    print(f"  要把 σ_k 压到 0.02 且跨度 1.0，需要约 {need:.0f} 颗同等精度的标准星"
          f"（或用多台/多波段联合、把 RMS 降到 {(0.02 / math.sqrt(12.0 / n)):.3f} 以下）")
    return 0


def cmd_effective(args) -> int:
    """
    反解"有效零点 / 有效色项"里吸收掉的一次、二次消光。

    代码里的 fit_zeropoint() 求的是  Z_eff = <m_cat - m_inst>  ，它等于
        Z_eff = Z_zenith - k·X̄
    其中 X̄ 是该帧（视场）的平均大气质量；robust_linear_fit() 求的色项同理
        c_eff = c_phys - k1·X̄
    （k1 = 二阶消光 dk/dcolor）。
    """
    k = args.k if args.k is not None else DEFAULT_EXTINCTION.get(args.band.upper(), 0.28)
    z_zenith = args.zp + k * args.airmass
    print(f"波段 {args.band}   帧平均大气质量 X̄ = {args.airmass:.4f}   k = {k:.3f} mag/airmass")
    print(f"  有效零点  Z_eff      = {args.zp:+.4f} mag   (代码里的 zp / Z_eff)")
    print(f"  大气外零点 Z_zenith  = Z_eff + k·X̄ = {z_zenith:+.4f} mag")
    print(f"  被吸收的一次消光     = -k·X̄ = {-k * args.airmass:+.4f} mag")
    if args.c_eff is not None:
        c_phys = args.c_eff + args.k2 * args.airmass
        print(f"  有效色项  c_eff      = {args.c_eff:+.4f} mag/mag")
        print(f"  物理色项  c_phys     = c_eff + k1·X̄ = {c_phys:+.4f}"
              f"   (k1 = {args.k2:+.3f} mag/airmass/mag)")
        print(f"  被吸收的二次消光     = -k1·X̄ = {-args.k2 * args.airmass:+.4f} mag")

    xs = [float(s) for s in args.target_airmasses.split(",") if s.strip()]
    print("\n跨大气质量使用时的改正量  Δm = -k·(X_t - X̄)，加到 star 的星等上：")
    print(f"  {'X_t':>6} {'X_t-X̄':>8} {'Δm':>9}   备注")
    for xt in xs:
        dm = -k * (xt - args.airmass)
        note = "本帧（无需改正）" if abs(xt - args.airmass) < 1e-6 else ""
        print(f"  {xt:6.3f} {xt - args.airmass:+8.3f} {dm:+9.3f}   {note}")
    print("\n注意: 目标星与标准星同一帧时 Δm≈0；跨夜/换场时把上式加到星等上即可，")
    print("      Z_eff 与 c_eff 保持原值不变——这正是本项目当前的状态。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SA92 大气消光工具（airmass / 零点-消光联合拟合 / 自检）")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("airmass", help="单点大气质量与消光量")
    a.add_argument("--ra", type=float, required=True, help="赤经 (度)")
    a.add_argument("--dec", type=float, required=True, help="赤纬 (度)")
    a.add_argument("--utc", required=True, help="UTC 时刻, 如 2026-11-29T23:30")
    a.add_argument("--lon", type=float, required=True, help="东经 (度)")
    a.add_argument("--lat", type=float, required=True, help="北纬 (度)")
    a.add_argument("--model", choices=["kasten_young", "secant"], default="kasten_young")
    a.set_defaults(func=cmd_airmass)

    f = sub.add_parser("fov", help="视场四角的大气质量跨度")
    f.add_argument("--wcs", type=Path, required=True)
    f.add_argument("--utc", required=True)
    f.add_argument("--lon", type=float, required=True)
    f.add_argument("--lat", type=float, required=True)
    f.add_argument("--model", choices=["kasten_young", "secant"], default="kasten_young")
    f.set_defaults(func=cmd_fov)

    g = sub.add_parser("fit", help="零点 + 消光系数 (+色项) 联合拟合")
    g.add_argument("--csv", type=Path, required=True)
    g.add_argument("--inst-col", default="m_inst")
    g.add_argument("--cat-col", default="cat_mag")
    g.add_argument("--airmass-col", default="airmass")
    g.add_argument("--color-col", default=None)
    g.add_argument("--inst-err-col", default=None)
    g.add_argument("--cat-err-col", default=None)
    g.add_argument("--with-color-extinction", action="store_true", help="加二阶消光项 k2·(color)·(X-X0)")
    g.add_argument("--sigma-clip", type=float, default=3.0)
    g.set_defaults(func=cmd_fit)

    d = sub.add_parser("degeneracy", help="演示单视场下 Z 与 k 的简并")
    d.add_argument("--csv", type=Path, default=Path("dsh/standards_B.csv"))
    d.add_argument("--inst-col", default="m_inst")
    d.add_argument("--cat-col", default="cat_mag")
    d.add_argument("--fov-half-span", type=float, default=0.005)
    d.set_defaults(func=cmd_degeneracy)

    s = sub.add_parser("selftest", help="公式与拟合的自检")
    s.set_defaults(func=cmd_selftest)

    e = sub.add_parser("effective", help="反解有效零点/有效色项里吸收的一次、二次消光")
    e.add_argument("--band", default="B", help="波段（用于取默认 k）")
    e.add_argument("--zp", type=float, required=True,
                   help="代码给出的有效零点 Z_eff（如 fit_zeropoint 的结果）")
    e.add_argument("--airmass", type=float, required=True, help="该帧的平均大气质量 X̄")
    e.add_argument("--k", type=float, default=None, help="一次消光系数（缺省取波段典型值）")
    e.add_argument("--c-eff", type=float, default=None, help="有效色项 c_eff（可选）")
    e.add_argument("--k2", type=float, default=0.03, help="二阶消光系数 k1（可选，默认 0.03）")
    e.add_argument("--target-airmasses", default="1.0,1.1,1.2,1.4,1.6,1.8")
    e.set_defaults(func=cmd_effective)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
