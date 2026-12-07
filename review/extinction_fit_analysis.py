#!/usr/bin/env python3
"""报告用的消光（airmass）分析：复用 sa92_extinction.py 的空气团模型。

计算每个波段的观测时刻、场中心与四角、标准星与目标星的大气质量，
再用标准星的零点残差拟合消光系数 k（预期在这个数据上不可测），
最后给出“不改正消光”对目标星等与 B−V 的差分影响量级。

输出：
  dsh_fit/extinction_fit.json    报告生成器要用的数值
  dsh_fit/extinction_check_fit.png
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
import pandas as pd
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # sa92_extinction.py 在仓库根目录
os.chdir(ROOT)  # 输入/输出路径均相对仓库根

from sa92_extinction import DEFAULT_EXTINCTION, airmass_from_radec, julian_date  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LIGHTS = {"B": "Asiair_20261205_213012", "V": "Asiair_20261205_223201"}
STDS = {"B": "dsh_fit/standards_B_compare.csv", "V": "dsh_fit/standards_V_compare.csv"}


def frame_times(band: str) -> dict:
    import glob
    files = sorted(glob.glob(f"{LIGHTS[band]}/*.fit"))
    h0 = fits.getheader(files[0])
    lon, lat = float(h0["SITELONG"]), float(h0["SITELAT"])
    exp = float(h0["EXPTIME"])
    times = []
    for f in files:
        h = fits.getheader(f)
        t = datetime.fromisoformat(str(h["DATE-OBS"]).replace("Z", ""))
        times.append(t.timestamp() + exp / 2.0)  # 曝光中点
    mid = datetime.fromtimestamp(float(np.mean(times)), tz=None)
    first = datetime.fromtimestamp(min(times) - exp / 2.0)
    last = datetime.fromtimestamp(max(times) + exp / 2.0)
    return dict(lon=lon, lat=lat, exptime=exp, n=len(files), mid=mid,
                first=first, last=last, jd=julian_date(mid))


def x_of(ra, dec, info):
    alt, x, lst, ha = airmass_from_radec(float(ra), float(dec), info["jd"],
                                        info["lon"], info["lat"], model="kasten_young")
    return alt, x


result = {}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

for ax, band in zip(axes, "BV"):
    info = frame_times(band)
    std = pd.read_csv(STDS[band])
    used = std[std["used_in_fit"].astype(bool)]
    tgt = pd.read_csv("dsh/targets.csv")

    std_alt = np.array([x_of(r["ra"], r["dec"], info)[0] for _, r in used.iterrows()])
    std_x = np.array([x_of(r["ra"], r["dec"], info)[1] for _, r in used.iterrows()])
    all_std_x = np.array([x_of(r["ra"], r["dec"], info)[1] for _, r in std.iterrows()])
    tgt_x = np.array([x_of(r["ra"], r["dec"], info)[1] for _, r in tgt.iterrows()])
    tgt_alt = np.array([x_of(r["ra"], r["dec"], info)[0] for _, r in tgt.iterrows()])

    # 视场四角
    wh = fits.getheader(f"wcs_{band}_fit_refit.fits")
    from astropy.wcs import WCS
    if int(wh.get("NAXIS", 0)) == 0:
        wh["NAXIS"] = 2
        wh["NAXIS1"] = 4788
        wh["NAXIS2"] = 3192
    wcs = WCS(wh, naxis=2)
    corners = []
    for px, py in ((0, 0), (4788, 0), (0, 3192), (4788, 3192), (2394, 1596)):
        ra, dec = wcs.pixel_to_world_values(px, py)
        corners.append(x_of(ra, dec, info)[1])
    corners = np.array(corners)

    # 用标准星残差拟合 k：residual = c + k·(X - X̄)
    resid = used["residual"].to_numpy(float)
    err = np.hypot(used["m_inst_err"].to_numpy(float), used["cat_err"].to_numpy(float))
    w = 1.0 / np.maximum(err, 1e-3) ** 2
    xm = float(np.average(std_x, weights=w))
    dx = std_x - xm
    k_hat = float(np.sum(w * dx * resid) / np.sum(w * dx * dx))
    var_k = 1.0 / float(np.sum(w * dx * dx))
    k_err = float(np.sqrt(var_k))
    k_std = DEFAULT_EXTINCTION[band]

    dx_target = float(np.mean(tgt_x) - xm)
    dx_t_range = (float(tgt_x.min() - xm), float(tgt_x.max() - xm))
    ext_bias_targets = k_std * dx_target
    ext_bias_range = (k_std * dx_t_range[0], k_std * dx_t_range[1])

    result[band] = dict(
        n_frames=info["n"], exptime=info["exptime"],
        first=info["first"].strftime("%Y-%m-%d %H:%M:%S"),
        last=info["last"].strftime("%Y-%m-%d %H:%M:%S"),
        mid=info["mid"].strftime("%Y-%m-%d %H:%M:%S"),
        lon=info["lon"], lat=info["lat"],
        alt_center=float(x_of(*wcs.pixel_to_world_values(2394, 1596), info=info)[0]),
        x_center=float(corners[4]), x_corner_min=float(corners[:4].min()),
        x_corner_max=float(corners[:4].max()),
        x_std_min=float(std_x.min()), x_std_max=float(std_x.max()),
        x_std_mean=float(xm),
        x_tgt_min=float(tgt_x.min()), x_tgt_max=float(tgt_x.max()),
        x_tgt_mean=float(tgt_x.mean()),
        alt_tgt_min=float(tgt_alt.min()), alt_tgt_max=float(tgt_alt.max()),
        k_assumed=float(k_std), k_fit=k_hat, k_fit_err=k_err,
        k_measurable=bool(abs(k_hat) > 3.0 * k_err),
        dx_target_mean=dx_target, dx_target_range=list(dx_t_range),
        ext_bias_targets=float(ext_bias_targets),
        ext_bias_range=list(ext_bias_range),
        kx_at_center=float(k_std * corners[4]),
    )

    # 图：残差 vs airmass
    ax.errorbar(std_x, resid, yerr=err, fmt="o", ms=5, capsize=2, color="#1f77b4",
                label=f"{band} standards (used)")
    xs = np.linspace(std_x.min() - 0.02, std_x.max() + 0.02, 50)
    ax.plot(xs, k_hat * (xs - xm), "-", color="#1f77b4", lw=1.2,
            label=f"fit k = {k_hat:+.2f} ± {k_err:.2f}")
    ax.plot(xs, k_std * (xs - xm), "--", color="#d62728", lw=1.2,
            label=f"assumed k = {k_std:.2f} mag/airmass")
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("airmass X (Kasten–Young)")
    ax.set_ylabel(f"{band}: calibrated − catalog (mag)")
    ax.set_title(f"{band}: {info['mid']:%H:%M} UTC, X = {corners[4]:.3f} "
                 f"(field {corners[:4].min():.3f}–{corners[:4].max():.3f})", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="best")

fig.suptitle("消光检验：标准星零点残差 vs 大气质量（斜率即 k，本数据跨度不足，k 不可测）", fontsize=11.5)
fig.tight_layout()
fig.savefig("dsh_fit/extinction_check_fit.png", dpi=140)
plt.close(fig)

# B−V 的二阶（颜色）项与两波段观测时刻差
# 注意口径：两波段整层消光之差应直接取各自 k·X（在各自零点处）之差，
# 即 |k_B·X_B − k_V·X_V|；不能写成 |k_B − k_V|·|X_B − X_V|（后者只是两波段
# 消光系数差乘空气团差，既不是任一波段的整层消光，也不是两波段的真实差）。
bv_bandgap_term = float(abs(result["B"]["kx_at_center"] - result["V"]["kx_at_center"]))
result["summary"] = dict(
    dv_kx_b=result["B"]["kx_at_center"], dv_kx_v=result["V"]["kx_at_center"],
    bv_bandgap_airmass=float(abs(result["B"]["x_center"] - result["V"]["x_center"])),
    bv_bandgap_term=float(bv_bandgap_term),
    dx_field_span_b=result["B"]["x_corner_max"] - result["B"]["x_corner_min"],
    dx_field_span_v=result["V"]["x_corner_max"] - result["V"]["x_corner_min"],
)

with open("dsh_fit/extinction_fit.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(json.dumps(result, indent=2, ensure_ascii=False))
