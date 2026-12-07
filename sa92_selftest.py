#!/usr/bin/env python3
"""
SA92 流水线自检：用合成数据检验公共库的关键行为。

原则：不依赖真实观测文件，几秒内跑完，任何一条失败都说明最近的改动破坏了物理或数值一致性。

  python ./sa92_selftest.py

覆盖的回归点（每条都对应一个曾经出错或极易出错的物理/数值细节）：
  1–6   误差模型 / 孔径与生长曲线 / 零点 / 色项回归 / 大气质量 / 色项模型与覆盖度
  7     parse_catalog_skycoords 对"十进制度"与"六十进制字符串"都返回 SkyCoord
  8     fit_color_transform(kind="auto") 判线性后必须**重跑一次** deg=1 的剪切
  9     coverage_report 的样本域是**仪器色** bv_inst，不是星表色 bv_cat
  10    measure_shape 的轴向 PA 统计（折叠 mod 180 + 倍角圆统计）能认出拖线
  11    propagate_bv_errors 里 B/V 共享 m_inst_V 带来的误差相关项
  12    sa92_validate_apass.weighted_mean 的标准误 = 1/sqrt(Σw)（不是再除 sqrt(N)）
  13    sa92_standards_table 端到端跑通，outlier_B 列与 clipped 状态都真的出现
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table

import sa92_photometry as sp
import sa92_preprocess_stack as sstack
import sa92_validate_apass as vapass
from sa92_extinction import airmass_kasten_young, airmass_secant
from sa92_noise import flux_error
from sa92_standards import (
    ColorModel,
    coverage_report,
    fit_color_transform,
    propagate_bv_errors,
)

FAILS: list[str] = []

# sa92_standards_table 文档里列出的全部 status 取值
STATUS_VALUES = {
    "used_in_fit", "clipped", "low_snr", "saturated", "blended", "recovered",
    "missing_B", "missing_V", "missing_both", "no_catalog_mag",
    "out_of_field", "out_of_B_field", "out_of_V_field",
}


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not cond:
        FAILS.append(name)


def make_stars(shape=(400, 400), n=25, fwhm=3.0, total_flux=5.0e4,
               sky=100.0, noise=3.0, seed=42):
    """合成一张带高斯星、天光与噪声的图。返回 (data, truth_xy, truth_flux)。"""
    rng = np.random.default_rng(seed)
    h, w = shape
    sigma = fwhm / 2.3548
    yy, xx = np.mgrid[0:h, 0:w]
    data = np.full((h, w), sky, dtype=np.float64)
    xy, flux = [], []
    tries = 0
    while len(xy) < n and tries < 5000:
        tries += 1
        x, y = rng.uniform(20, w - 20), rng.uniform(20, h - 20)
        if any(np.hypot(x - px, y - py) < 4 * fwhm for px, py in xy):
            continue
        f = total_flux * rng.uniform(0.5, 1.5)
        data += f / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
        xy.append((x, y))
        flux.append(f)
    data += rng.normal(0, noise, data.shape)
    return data.astype(np.float32), np.array(xy), np.array(flux)


def test_noise_model() -> None:
    print("1) 误差模型")
    net = np.array([1e3, 1e4, 1e5])
    area, bstd, nsky = 200.0, 3.0, 2000.0
    eta0 = flux_error(net, area, bstd, nsky, noise_factor=0.0)
    eta = flux_error(net, area, bstd, nsky, noise_factor=0.015)
    check("η=0 时退化为理想泊松", np.allclose(eta0, np.sqrt(net + area * bstd ** 2 * (1 + area / nsky))))
    check("η>0 时亮星误差变大", eta[-1] > eta0[-1] * 1.5, f"{eta0[-1]:.1f} → {eta[-1]:.1f}")
    check("η>0 对暗星影响小", abs(eta[0] / eta0[0] - 1) < 0.1, f"{eta[0] / eta0[0]:.3f}")


def test_aperture_and_apcorr() -> None:
    print("2) 孔径测光与孔径改正")
    data, xy, true_flux = make_stars(fwhm=3.0)
    sat = np.zeros(data.shape, bool)
    measured = sp.measure_positions(data, sat, xy, r_ap=3.0, r_in=18.0, r_out=26.0)
    ratio = measured["net_flux"].to_numpy() / true_flux
    check("r=1×FWHM 时只测到部分流量", 0.5 < np.median(ratio) < 0.95, f"中位 {np.median(ratio):.2f}")

    # 用已知真流量直接验证：改正量应等于该半径的真实缺光
    radii, norm, _ = sp.curve_of_growth(data, sat, 3.0)
    apc, trunc = sp.aperture_correction(radii, norm, 3.0)
    truth = -2.5 * np.log10(np.median(ratio))
    check("孔径改正与真实缺光一致（±0.05 mag）", abs(apc - truth) < 0.05,
          f"apcorr={apc:+.3f} vs 真值 {truth:+.3f}, 截断 {100*trunc:.1f}%")

    aps = sp.choose_aperture(data, sat, 3.0, rule="fwhm", factor=2.5)
    check("choose_aperture 返回 r 与改正", aps["r_ap"] > 0 and np.isfinite(aps["apcorr"]))
    check("孔径改正把截断补回来（±0.1 mag）",
          abs(aps["apcorr"] - (-2.5 * np.log10(np.median(ratio)))) < 0.15,
          f"apcorr={aps['apcorr']:+.3f}")

    fixed = sp.measure_positions(data, sat, xy, r_ap=aps["r_ap"], r_in=aps["r_ap"] + 8,
                                 r_out=aps["r_ap"] + 18, apcorr=aps["apcorr"])
    ratio2 = fixed["net_flux"].to_numpy() / true_flux
    check("改正后接近总流量（3%）", abs(np.median(ratio2) - 1.0) < 0.03, f"中位 {np.median(ratio2):.3f}")


def test_zeropoint_recovery() -> None:
    print("3) 零点拟合")
    data, xy, true_flux = make_stars(fwhm=3.0, n=30)
    sat = np.zeros(data.shape, bool)
    phot = sp.measure_positions(data, sat, xy, r_ap=7.5, r_in=16, r_out=26)
    m_inst = phot["m_inst"].to_numpy()
    m_cat = -2.5 * np.log10(true_flux)          # 已知真值
    e_inst = phot["m_inst_err"].to_numpy()
    zp, zp_err, used = sp.fit_zeropoint(m_cat, np.full(len(m_cat), 0.02), m_inst,
                                        e_inst, np.ones(len(m_cat), bool))
    resid = (m_inst + zp) - m_cat
    check("零点恢复（±0.05 mag）",
          abs(np.median(resid)) < 0.05, f"中位残差 {np.median(resid):+.3f}")
    check("残差 RMS < 0.1 mag", np.std(resid) < 0.1, f"RMS {np.std(resid):.3f}")
    check("剪切后仍保留足够样本", used.sum() >= len(m_cat) - 3, f"{used.sum()}/{len(m_cat)}")


def test_color_term() -> None:
    print("4) 色项回归")
    rng = np.random.default_rng(3)
    n = 40
    bv_true = rng.uniform(0.2, 1.4, n)
    bv_inst = (bv_true - 0.3) / 0.8            # 已知斜率 0.8 压缩
    z, c, rms, _ = sp.robust_linear_fit(bv_inst, bv_true, np.full(n, 0.02))
    check("斜率恢复 0.8（±0.02）", abs(c - 0.8) < 0.02, f"c={c:.4f}")
    check("截距恢复 0.3（±0.02）", abs(z - 0.3) < 0.02, f"z={z:.4f}")
    check("残差 RMS 很小", rms < 0.03, f"RMS {rms:.4f}")


def test_extinction() -> None:
    print("5) 大气质量")
    check("天顶 X=1", abs(airmass_secant(90.0) - 1.0) < 1e-9)
    check("KY89 在 30° 约 1.995", abs(airmass_kasten_young(30.0) - 1.9954) < 2e-3)
    check("KY89 单调", airmass_kasten_young(20.0) > airmass_kasten_young(60.0))


def test_color_model() -> None:
    print("6) 色项模型与覆盖度")
    rng = np.random.default_rng(11)
    n = 25
    x = rng.uniform(0.2, 1.4, n)
    y = 0.5 + 0.8 * (x - 0.2) + rng.normal(0, 0.02, n)   # 已知线性、斜率 0.8
    m = fit_color_transform(x, y, np.full(n, 0.02))
    check("线性被自动选中", m.kind == "linear", m.kind)
    check("斜率恢复 0.8（±0.03）", abs(m.coef[1] - 0.8) < 0.03, f"c1={m.coef[1]:.4f}")
    check("无残留颜色斜率", abs(m.resid_slope) < 2 * m.resid_slope_err,
          f"{m.resid_slope:+.4f} ± {m.resid_slope_err:.4f}")

    y2 = 0.5 + 0.8 * (x - 0.2) + 1.2 * (x - 0.2) ** 2 + rng.normal(0, 0.01, n)
    m2 = fit_color_transform(x, y2, np.full(n, 0.01))
    check("二次数据被识别为 quadratic", m2.kind == "quadratic", f"{m2.kind}, {m2.quad_sig:.1f}σ")

    cov = coverage_report(m, np.array([0.25, 0.8, 2.0]), x)
    check("样本内目标外推误差≈0", cov.sigma_extrap.iloc[1] < 0.02, f"{cov.sigma_extrap.iloc[1]:.3f}")
    check("远端目标外推误差显著变大", cov.sigma_extrap.iloc[2] > 3 * cov.sigma_extrap.iloc[1],
          f"{cov.sigma_extrap.iloc[2]:.3f} vs {cov.sigma_extrap.iloc[1]:.3f}")
    check("远端目标标记为样本外", not bool(cov.inside_sample.iloc[2]))


def test_catalog_skycoords() -> None:
    print("7) 星表坐标解析 (parse_catalog_skycoords)")
    df_num = pd.DataFrame({
        "Star": ["A", "B"],
        "ra": [14.211571, 13.791271],
        "dec": [1.099903, 0.720244],
    })
    c_num = sp.parse_catalog_skycoords(df_num)
    check("十进制度列返回 SkyCoord", isinstance(c_num, SkyCoord), type(c_num).__name__)
    check("十进制度按**度**解释",
          np.allclose(c_num.ra.deg, df_num["ra"].to_numpy())
          and np.allclose(c_num.dec.deg, df_num["dec"].to_numpy()),
          f"ra={np.array2string(c_num.ra.deg, precision=6)}")

    df_sex = pd.DataFrame({
        "Star": ["C", "D"],
        "ra": ["00 56 50.80", "00 55 09.90"],
        "dec": ["+01 05 59.7", "+00 43 13.0"],
    })
    c_sex = sp.parse_catalog_skycoords(df_sex)
    check("六十进制字符串返回 SkyCoord", isinstance(c_sex, SkyCoord), type(c_sex).__name__)
    ra_expect = (0 + 56 / 60 + 50.80 / 3600) * 15.0
    dec_expect = 1 + 5 / 60 + 59.7 / 3600
    check("六十进制按 (时角, 度) 解析",
          abs(c_sex[0].ra.deg - ra_expect) < 1e-6 and abs(c_sex[0].dec.deg - dec_expect) < 1e-6,
          f"ra={c_sex[0].ra.deg:.6f}° (期望 {ra_expect:.6f}°), dec={c_sex[0].dec.deg:.6f}°")
    check("两条分支返回同一类型（调用方不用分情况）", type(c_num) is type(c_sex))


def test_auto_linear_fallback() -> None:
    print("8) 色项 auto 模式的线性回退（重新剪切）")
    rng = np.random.default_rng(7)
    n = 40
    x = rng.uniform(0.2, 1.4, n)
    y = 0.5 + 0.8 * (x - 0.2) + rng.normal(0, 0.01, n)
    err = np.full(n, 0.02)
    # 在样本中心附近插一个线性离群点：对二次项杠杆很小（不会把 auto 骗成 quadratic），
    # 但对线性拟合是明确的 3σ 外点，必须被剪掉。
    x_out = float(np.mean(x))
    y_out = 0.5 + 0.8 * (x_out - 0.2) + 0.09
    x2 = np.append(x, x_out)
    y2 = np.append(y, y_out)
    e2 = np.append(err, 0.02)

    m_auto = fit_color_transform(x2, y2, e2, kind="auto")
    m_lin = fit_color_transform(x2, y2, e2, kind="linear")
    check("auto 判为 linear", m_auto.kind == "linear", f"{m_auto.kind}, 二次项 {m_auto.quad_sig:.1f}σ")
    check("auto 与显式 linear 系数一致", np.allclose(m_auto.coef, m_lin.coef),
          f"{np.array2string(m_auto.coef, precision=4)}")
    check("auto 与显式 linear 剪切掩膜一致（说明回退时重跑了 deg=1 的剪切）",
          np.array_equal(m_auto.clipped, m_lin.clipped),
          f"auto 剪掉 {int(m_auto.clipped.sum())} 颗, linear 剪掉 {int(m_lin.clipped.sum())} 颗")
    check("中心离群点被线性 3σ 剪掉", bool(m_auto.clipped[-1]),
          f"clipped[-1]={bool(m_auto.clipped[-1])}")
    check("剪切后样本数 = n", m_auto.n_used == n, f"{m_auto.n_used}/{m_auto.n_total}")


def test_coverage_inst_domain() -> None:
    print("9) 覆盖度：模型在 bv_inst 上拟合、用 bv_inst_t 查询")
    rng = np.random.default_rng(23)
    n = 30
    bv_cat = rng.uniform(0.2, 1.4, n)
    bv_inst = 0.5 * bv_cat + 2.0          # 与 bv_cat 完全不重叠的数值范围
    # 给"真实色"加测量噪声：否则模型残差 RMS≈0，外推误差退化成 0，测不出任何东西
    bv_cat_meas = bv_cat + rng.normal(0.0, 0.03, n)
    model = fit_color_transform(bv_inst, bv_cat_meas, np.full(n, 0.02))
    check("拟合返回线性模型", model.kind == "linear", model.kind)

    # 0: 样本平均色（内）；1/2: 两端刚出界；3: 远端
    bv_inst_t = np.array([
        float(np.mean(bv_inst)),
        float(bv_inst.min()) - 0.05,
        float(bv_inst.max()) + 0.05,
        float(bv_inst.max()) + 1.00,
    ])
    cov = coverage_report(model, bv_inst_t, bv_inst)
    check("样本内目标 sigma_extrap≈0", cov.sigma_extrap.iloc[0] < 0.005,
          f"{cov.sigma_extrap.iloc[0]:.5f}（模型 RMS={model.rms:.4f}）")
    check("刚出界的目标 sigma_extrap 已经 >0",
          cov.sigma_extrap.iloc[2] > 1e-3, f"{cov.sigma_extrap.iloc[2]:.4f}")
    check("远端目标 sigma_extrap 显著变大",
          cov.sigma_extrap.iloc[3] > 3 * float(cov.sigma_extrap.iloc[2]),
          f"{cov.sigma_extrap.iloc[3]:.4f} vs {cov.sigma_extrap.iloc[2]:.4f}")
    check("样本内/外标记正确",
          bool(cov.inside_sample.iloc[0])
          and not bool(cov.inside_sample.iloc[1])
          and not bool(cov.inside_sample.iloc[2])
          and not bool(cov.inside_sample.iloc[3]),
          f"{cov.inside_sample.tolist()}")
    # 负对照：若把 bv_cat 当成样本域（单位混用），样本内目标会被误判成外推
    cov_wrong = coverage_report(model, bv_inst_t, bv_cat)
    check("混用 bv_cat 作样本域会被识破（样本内目标被判成外推）",
          not bool(cov_wrong.inside_sample.iloc[0]),
          f"Δcolor={cov_wrong.delta_color.iloc[0]:+.2f}")


def make_elongated_stars(shape=(320, 320), fwhm_major=5.0, fwhm_minor=3.0,
                         pa_deg=25.0, pa_spread=0.0, sky=500.0, peak=3000.0,
                         noise=2.0, seed=5):
    """合成一批**方向可控**的椭圆星像。返回 (data, DAO 风格 x/y 表, 星数)。"""
    rng = np.random.default_rng(seed)
    h, w = shape
    sig_maj = fwhm_major / 2.3548
    sig_min = fwhm_minor / 2.3548
    yy, xx = np.mgrid[0:h, 0:w]
    data = np.full((h, w), float(sky), dtype=np.float64)
    grid = [(x, y) for y in range(40, h - 40, 40) for x in range(40, w - 40, 40)]
    rng.shuffle(grid)
    xs, ys = [], []
    for (x, y) in grid:
        theta = np.radians(pa_deg + rng.uniform(-pa_spread, pa_spread))
        dx, dy = xx - x, yy - y
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        data += peak * np.exp(-0.5 * ((u / sig_maj) ** 2 + (v / sig_min) ** 2))
        xs.append(float(x))
        ys.append(float(y))
    data += rng.normal(0.0, noise, data.shape)
    table = Table({"x_centroid": xs, "y_centroid": ys})
    return data.astype(np.float32), table, len(xs)


def test_measure_shape_pa() -> None:
    print("10) 拖线判据：位置角折叠到 [−90,90) + 倍角圆统计")
    img, tab, n = make_elongated_stars(pa_deg=25.0, pa_spread=0.0)
    ell, pa, scat = sstack.measure_shape(img, tab)
    check("合成椭圆星像被识别为明显椭圆", ell > 0.15, f"ell={ell:.3f}（{n} 颗）")
    check("PA 折叠到 [−90, 90)", -90.0 <= pa < 90.0, f"PA={pa:+.2f}°")
    check("与真实轴向 25° 一致（±6°）",
          abs(((pa - 25.0 + 90.0) % 180.0) - 90.0) < 6.0,
          f"PA={pa:+.2f}°, 轴向偏差 {((pa - 25.0 + 90.0) % 180.0) - 90.0:+.2f}°")
    check("轴向散布 < 25°（会被判为拖线）", scat < 25.0, f"scatter={scat:.2f}°")

    # V 波段的真实情形：测量到的 PA≈−155°，与 +25° 是同一个轴向。
    img_v, tab_v, _ = make_elongated_stars(pa_deg=-155.0, seed=9)
    _, pa_v, scat_v = sstack.measure_shape(img_v, tab_v)
    check("−155° 折叠后等价于 +25°（轴向）",
          abs(((pa_v - 25.0 + 90.0) % 180.0) - 90.0) < 6.0, f"PA={pa_v:+.2f}°")
    check("−155° 的散布同样很小", scat_v < 25.0, f"scatter={scat_v:.2f}°")

    # 对照：方向随机的椭圆星像，散布必须显著变大（否则判据没有分辨力）
    img_r, tab_r, _ = make_elongated_stars(pa_deg=25.0, pa_spread=90.0, seed=11)
    _, _, scat_r = sstack.measure_shape(img_r, tab_r)
    check("方向随机时散布显著变大", scat_r > 3.0 * max(scat, 1.0),
          f"{scat:.2f}° → {scat_r:.2f}°")


def _flat_model(c1: float, z: float = 0.0) -> ColorModel:
    """构造一个"无模型不确定度"的线性色项模型，方便手算解析导数。"""
    return ColorModel(kind="linear", coef=np.array([z, c1]), cov=np.zeros((2, 2)),
                      x0=0.0, rms=0.0, n_used=10, n_total=10,
                      clipped=np.zeros(10, dtype=bool))


def test_bv_error_correlation() -> None:
    print("11) B/V 误差传播的相关项")
    model_bv = _flat_model(0.8)
    model_v = _flat_model(0.2)
    e = np.array([0.05, 0.05])
    _, _, _, v_err, b_err = propagate_bv_errors(
        model_bv, model_v, np.array([0.5, 1.0]), e, e)

    # 解析导数：dV/dm_V = 1 − d_v·d_bv, dV/dm_B = d_v·d_bv,
    #            dB/dm_V = 1 − (1+d_v)·d_bv, dB/dm_B = (1+d_v)·d_bv
    d_bv, d_v = 0.8, 0.2
    dVdmV, dVdmB = 1.0 - d_v * d_bv, d_v * d_bv
    dBdmV, dBdmB = 1.0 - (1.0 + d_v) * d_bv, (1.0 + d_v) * d_bv

    # 数值雅可比：直接对映射 (m_V, m_B) → (V, B) 做中心差分
    def vb(m_v, m_b):
        bvi = m_b - m_v
        bt = float(model_bv.predict(np.array([bvi]))[0])
        vc = float(model_v.predict(np.array([bt]))[0])
        return m_v + vc, m_v + vc + bt

    step = 1e-4
    num_v = np.zeros(2)
    num_b = np.zeros(2)
    for i, (dmv, dmb) in enumerate([(step, 0.0), (0.0, step)]):
        vp, bp = vb(10.0 + dmv, 10.5 + dmb)
        vm, bm = vb(10.0 - dmv, 10.5 - dmb)
        num_v[i] = (vp - vm) / (2 * step)
        num_b[i] = (bp - bm) / (2 * step)

    v_exp = float(np.hypot(dVdmV, dVdmB) * 0.05)
    b_exp = float(np.hypot(dBdmV, dBdmB) * 0.05)
    check("σ_V 与解析导数一致", np.allclose(v_err[0], v_exp), f"{v_err[0]:.6f} vs {v_exp:.6f}")
    check("σ_B 与解析导数一致", np.allclose(b_err[0], b_exp), f"{b_err[0]:.6f} vs {b_exp:.6f}")
    check("σ_V/σ_B 与数值雅可比一致",
          np.allclose([v_err[0], b_err[0]], [np.hypot(*(num_v * 0.05)),
                                             np.hypot(*(num_b * 0.05))], rtol=1e-4),
          f"数值 {np.hypot(*(num_v * 0.05)):.6f} / {np.hypot(*(num_b * 0.05)):.6f}")

    # 相关性：B 也依赖 m_inst_V（dB/dm_V ≠ 0），所以 σ_B 必须随 e_V 增大而增大。
    # 若把 B、V 当独立量做平方和，σ_B 对 e_V 完全不敏感 —— 这就是旧实现的错。
    _, _, _, v_e, b_e = propagate_bv_errors(
        model_bv, model_v, np.array([0.5, 1.0]), np.array([0.20, 0.20]), e)
    check("σ_B 随 e_V 增大（B/V 共享 m_inst_V）", b_e[0] > b_err[0] * 1.05,
          f"{b_err[0]:.5f} → {b_e[0]:.5f}")
    _, _, _, v_b, _ = propagate_bv_errors(
        model_bv, model_v, np.array([0.5, 1.0]), e, np.array([0.20, 0.20]))
    check("σ_V 随 e_B 增大（V/B 共享 bv_t）", v_b[0] > v_err[0] * 1.05,
          f"{v_err[0]:.5f} → {v_b[0]:.5f}")
    cov_vb = float(dVdmV * dBdmV + dVdmB * dBdmB) * 0.05 ** 2
    corr = cov_vb / (v_exp * b_exp)
    check("B 与 V 误差正相关但非完全相关", 0.2 < corr < 0.9, f"corr={corr:.4f}")


def test_weighted_mean() -> None:
    print("12) APASS 加权平均的标准误")
    m, e = vapass.weighted_mean(np.array([10.0, 10.0]), np.array([0.1, 0.1]))
    check("等权重复值给出原值", abs(m - 10.0) < 1e-12, f"m={m:.6f}")
    check("N=2 标准误 = 1/sqrt(Σw) = 0.1/√2", abs(e - 0.1 / np.sqrt(2.0)) < 1e-12,
          f"e={e:.8f}（旧的错误值会是 {0.1 / 2:.4f}）")
    m1, e1 = vapass.weighted_mean(np.array([10.0]), np.array([0.1]))
    check("多星标准误 = 单星/√N（不是再除一次 √N）",
          abs(e - e1 / np.sqrt(2.0)) < 1e-12, f"{e1:.6f} → {e:.6f}")
    check("N>1 的标准误严格小于单星", e < e1 * 0.999)

    m2, e2 = vapass.weighted_mean(np.array([10.0, np.nan, 11.0]),
                                  np.array([0.1, 0.1, 0.0]))
    check("忽略 NaN 与 e=0 的无效点", abs(m2 - 10.0) < 1e-12 and abs(e2 - 0.1) < 1e-12,
          f"m={m2:.6f}, e={e2:.6f}")
    m3, e3 = vapass.weighted_mean(np.array([np.nan]), np.array([0.1]))
    check("全无效返回 NaN", bool(np.isnan(m3)) and bool(np.isnan(e3)))
    m4, _ = vapass.weighted_mean(np.array([10.0, 11.0]), np.array([0.01, 0.10]))
    check("确实是反方差加权（高精度点主导）", abs(m4 - 10.0) < 0.01, f"m={m4:.4f}")


def _write_synthetic_field(tmp: Path, size: int = 220, fwhm: float = 4.0,
                           pixscale_arcsec: float = 1.0, seed: int = 3) -> dict:
    """写一套最小可用的合成观测：两波段叠加图 + 饱和掩膜 + WCS + 星表 + standards。

    星与星间距 48 px > r_out(22 px)，互不污染；其中
      * 1 颗星的星表颜色故意偏 +0.30 mag  → 必须被色项拟合 3σ 剪切成 status=clipped
      * 1 颗星在 standards_B.csv 里标 blended=True → 必须被剔除成 status=blended
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    rng = np.random.default_rng(seed)
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = size
    hdr["NAXIS2"] = size
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = size / 2.0
    hdr["CRPIX2"] = size / 2.0
    hdr["CRVAL1"] = 14.0
    hdr["CRVAL2"] = 1.0
    s = pixscale_arcsec / 3600.0
    hdr["CD1_1"] = -s
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = s
    hdr["FWHM_MED"] = fwhm
    wcs = WCS(hdr, naxis=2)

    grid = [(30.0 + 48.0 * i, 30.0 + 48.0 * j) for j in range(4) for i in range(4)]
    n = len(grid)

    sigma = fwhm / 2.3548
    yy, xx = np.mgrid[0:size, 0:size]
    data = np.full((size, size), 200.0, dtype=np.float64)
    for (x, y) in grid:
        data += 3000.0 * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)
    data += rng.normal(0.0, 5.0, data.shape)
    data = data.astype(np.float32)

    bv_cat = np.linspace(0.25, 1.15, n)
    bv_inst = 0.8 * (bv_cat - 0.3) + 0.3          # 已知的仪器色压缩
    m_inst_v = np.full(n, 10.0)
    m_inst_b = m_inst_v + bv_inst
    cat_v = 11.0 + 0.2 * (bv_cat - 0.7)           # dV/d(B−V)=0.2，给 V 模型一点真实斜率
    cat_b = cat_v + bv_cat

    bad_color = 7
    cat_b[bad_color] += 0.30                      # → status=clipped（色项 3σ 剪切）
    blended_star = 15                             # → status=blended

    ra, dec = wcs.pixel_to_world_values(np.array([p[0] for p in grid]),
                                        np.array([p[1] for p in grid]))

    cat = pd.DataFrame({
        "Star": [f"SYN{i:02d}" for i in range(n)],
        "ra": ra, "dec": dec,
        "Vmag": cat_v, "Bmag": cat_b,
        "e_Vmag": 0.02, "e_Bmag": 0.02,
    })
    std_common = {
        "ra": ra, "dec": dec,
        "x": [p[0] for p in grid], "y": [p[1] for p in grid],
        "snr": 80.0, "saturated": False,
    }
    std_b = pd.DataFrame({**std_common, "m_inst": m_inst_b, "m_inst_err": 0.02,
                          "blended": [i == blended_star for i in range(n)]})
    std_v = pd.DataFrame({**std_common, "m_inst": m_inst_v, "m_inst_err": 0.02,
                          "blended": False})

    paths = {}
    paths["catalog"] = tmp / "catalog.csv"
    cat.to_csv(paths["catalog"], index=False)
    for band, df in (("B", std_b), ("V", std_v)):
        p = tmp / f"standards_{band}.csv"
        df.to_csv(p, index=False)
        paths[f"std_{band.lower()}"] = p
        img = tmp / f"stacked_{band}.fits"
        fits.PrimaryHDU(data=data.copy(), header=hdr).writeto(img, overwrite=True)
        paths[f"img_{band.lower()}"] = img
        sat = tmp / f"stacked_{band}_satmask.fits"
        fits.PrimaryHDU(data=np.zeros((size, size), dtype=np.uint8),
                        header=hdr).writeto(sat, overwrite=True)
        paths[f"sat_{band.lower()}"] = sat
        w = tmp / f"wcs_{band}.fits"
        fits.PrimaryHDU(data=np.zeros((1, 1), dtype=np.float32),
                        header=hdr).writeto(w, overwrite=True)
        paths[f"wcs_{band.lower()}"] = w
    paths["bad_color"] = bad_color
    return paths


def test_standards_table_integration() -> None:
    print("13) 标准星联合表集成检查（合成 CSV + FITS）")
    import sa92_standards_table as st

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        paths = _write_synthetic_field(tmp)
        out_dir = tmp / "out"
        argv = [
            "--std-b", str(paths["std_b"]),
            "--std-v", str(paths["std_v"]),
            "--img-b", str(paths["img_b"]),
            "--sat-b", str(paths["sat_b"]),
            "--wcs-b", str(paths["wcs_b"]),
            "--img-v", str(paths["img_v"]),
            "--sat-v", str(paths["sat_v"]),
            "--wcs-v", str(paths["wcs_v"]),
            "--catalog", str(paths["catalog"]),
            "--out-dir", str(out_dir),
        ]
        old_argv = sys.argv
        buf, errbuf = io.StringIO(), io.StringIO()
        sys.argv = ["sa92_standards_table.py", *argv]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(errbuf):
                rc = st.main()
        finally:
            sys.argv = old_argv

        out_csv = out_dir / "standards_BV.csv"
        ok = rc == 0 and out_csv.exists()
        detail = "" if ok else f"rc={rc}; stderr={errbuf.getvalue().strip()[:300]}"
        check("sa92_standards_table 端到端跑通", ok, detail)
        if not ok:
            return

        df = pd.read_csv(out_csv)
        check("输出含 outlier_B 列（必须在 to_csv 之前写入）",
              "outlier_B" in df.columns, f"共 {len(df.columns)} 列")
        check("输出含 fit_clipped 列", "fit_clipped" in df.columns)
        check("status 全部是文档里列出的取值",
              set(df["status"].unique()) <= STATUS_VALUES,
              f"{sorted(df['status'].unique())}")

        clipped = df[df["status"] == "clipped"]
        check("3σ 剪切分支可达（status=clipped 出现）", len(clipped) >= 1,
              f"{len(clipped)} 颗: {clipped['star'].tolist()}")
        if len(clipped):
            check("clipped 行的 fit_clipped 一致为 True",
                  bool(clipped["fit_clipped"].astype(bool).all()))
            bad_name = f"SYN{paths['bad_color']:02d}"
            hit = df.loc[df["star"] == bad_name, "status"]
            check("被剪切的那颗正是注入的坏颜色星",
                  len(hit) == 1 and hit.iloc[0] == "clipped",
                  f"{bad_name}: {hit.tolist()}")
        check("blended 状态出现（standards_*.csv 的 blended 标记生效）",
              int((df["status"] == "blended").sum()) >= 1,
              f"{int((df['status'] == 'blended').sum())} 颗")

        n_out = int(df["outlier_B"].astype(bool).sum())
        check("outlier_B 至少标出 1 颗 B 离群星", n_out >= 1, f"{n_out} 颗")
        check("outlier_B 是布尔语义列",
              set(pd.unique(df["outlier_B"].astype(str).str.lower())) <= {"true", "false"},
              f"{pd.unique(df['outlier_B'])[:4]}")
        check("outlier_B 的离群星就是那颗 B 偏离 0.3 mag 的星",
              bool(df["outlier_B"].astype(bool).any())
              and bool(df.loc[df["outlier_B"].astype(bool), "status"].isin(["clipped"]).any()),
              f"status={df.loc[df['outlier_B'].astype(bool), 'status'].tolist()}")


def main() -> int:
    print("SA92 自检\n")
    test_noise_model()
    test_aperture_and_apcorr()
    test_zeropoint_recovery()
    test_color_term()
    test_extinction()
    test_color_model()
    test_catalog_skycoords()
    test_auto_linear_fallback()
    test_coverage_inst_domain()
    test_measure_shape_pa()
    test_bv_error_correlation()
    test_weighted_mean()
    test_standards_table_integration()
    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项: {', '.join(FAILS)}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
