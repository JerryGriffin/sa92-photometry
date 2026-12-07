# -*- coding: utf-8 -*-
"""SA92（20 Ceti）拍摄天区定位图"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BG, FG, GRID = "#0b0f1a", "#c9d6ff", "#1e2740"

stars = [("β Cet 土司空", 10.897, -17.987, 2.04), ("α Cet", 45.570, 4.090, 2.53),
         ("γ Cet", 40.825, 3.236, 3.47), ("ο Cet (Mira)", 34.837, -2.978, 3.0),
         ("ζ Cet", 27.865, -10.335, 3.74), ("τ Cet", 26.017, -15.938, 3.50),
         ("η Cet", 17.148, -10.182, 3.45), ("θ Cet", 21.006, -8.183, 3.60),
         ("ι Cet", 4.857, -8.824, 3.56), ("α Psc", 2.097, 2.764, 3.82),
         ("γ Psc", 349.254, 3.281, 3.70), ("η Psc", 22.871, 15.346, 3.62),
         ("δ Psc", 12.171, 7.585, 4.43), ("ε Psc", 15.736, 7.890, 4.28),
         ("ζ Psc", 18.433, 7.575, 5.21), ("α Ari 娄宿三", 31.793, 23.462, 2.00),
         ("β Ari 娄宿一", 28.660, 20.808, 2.64), ("α And 壁宿二", 2.097, 29.090, 2.06)]
stars = [(n, (ra-360 if ra > 350 else ra), d, v) for n, ra, d, v in stars]
loff = {"ζ Psc": (8, -15), "ε Psc": (2, 12), "δ Psc": (10, 4)}

wb = WCS(fits.getheader("wcs_B_fit_refit.fits"))
wv = WCS(fits.getheader("wcs_V_fit_refit.fits"))

def outline(w, nx=4788, ny=3192, n=80):
    ra, dec = [], []
    for xs, ys in [(np.linspace(0, nx-1, n), np.zeros(n)), (np.linspace(0, nx-1, n), np.full(n, ny-1)),
                   (np.zeros(n), np.linspace(0, ny-1, n)), (np.full(n, nx-1), np.linspace(0, ny-1, n))]:
        r, d = w.all_pix2world(xs, ys, 0); ra += list(r); dec += list(d)
    ra = np.array(ra); return np.where(ra > 350, ra-360, ra), np.array(dec)

ob, db = outline(wb); ov, dv = outline(wv)
std = pd.read_csv("dsh_fit/standards_V.csv")
tb = pd.read_csv("dsh_fit/targets_B.csv")
tra, tdec = wb.all_pix2world(tb["x"].values, tb["y"].values, 0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 7.6), dpi=130,
                               gridspec_kw=dict(width_ratios=[1.36, 1]))
fig.patch.set_facecolor(BG)
for ax in (ax1, ax2):
    ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors="#8fa3c8", labelsize=9)
    for s in ax.spines.values(): s.set_color("#33405c")

for n, ra, dec, v in stars:
    ax1.plot(ra, dec, "o", ms=max(3.5, 12.5-2.1*v), color="white", alpha=0.85, zorder=3)
    ax1.annotate(n, (ra, dec), textcoords="offset points", xytext=loff.get(n, (8, 4)),
                 color=FG, fontsize=9, zorder=4)
ax1.plot(ob, db, color="#ff5d5d", lw=1.8, zorder=5)
ax1.plot(ov, dv, color="#4dd2ff", lw=1.8, zorder=5)
ax1.plot(13.86, 0.075, "*", ms=15, color="#ffd54a", markeredgecolor="k", markeredgewidth=0.5, zorder=7)
ax1.annotate("你拍的天区", (13.86, 0.075), textcoords="offset points", xytext=(18, -22),
             color="#ffd54a", fontsize=11, fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.3", fc="#1b2030", ec="#ffd54a", lw=1.0))
ax1.set_xlim(62, -10); ax1.set_ylim(-24, 28); ax1.set_aspect("equal")
ax1.set_xlabel("赤经 RA (J2000, 度)", color=FG, fontsize=10)
ax1.set_ylabel("赤纬 Dec (J2000, 度)", color=FG, fontsize=10)
ax1.set_title("① 它在天上的位置：约 70° × 50° 的范围", color=FG, fontsize=11.5, pad=8)

for n, ra, dec, v in stars:
    if 9 < ra < 19 and -5 < dec < 5:
        ax2.plot(ra, dec, "o", ms=max(5, 15-2.4*v), color="white", alpha=0.9, zorder=3)
ax2.fill(ob, db, color="#ff5d5d", alpha=0.12, zorder=2)
ax2.fill(ov, dv, color="#4dd2ff", alpha=0.12, zorder=2)
ax2.plot(ob, db, color="#ff5d5d", lw=2.0, zorder=5, label="B 帧 3.45°×2.30°（6×150 s）")
ax2.plot(ov, dv, color="#4dd2ff", lw=2.0, zorder=5, label="V 帧 3.45°×2.30°（5×300 s）")
ax2.plot(std["ra"], std["dec"], "o", ms=4.4, mfc="none", mec="#8dff9b", mew=1.0, zorder=6,
         label="Landolt SA 92 标准星（%d 颗）" % len(std))
ax2.plot(tra, tdec, "s", ms=5.5, mfc="#ff9de2", mec="k", mew=0.4, zorder=7,
         label="你测光的 10 颗目标星")
ax2.plot(13.86, 0.075, "*", ms=18, color="#ffd54a", markeredgecolor="k", markeredgewidth=0.5, zorder=9)
ax2.annotate("视场中心\n00h55m27s  +00°04′", (13.86, 0.075), textcoords="offset points",
             xytext=(-152, -62), color="#ffd54a", fontsize=9.5, fontweight="bold", zorder=10,
             arrowprops=dict(arrowstyle="->", color="#ffd54a", lw=1.1, shrinkA=2),
             bbox=dict(boxstyle="round,pad=0.3", fc="#1b2030", ec="#ffd54a", lw=1.0))
ax2.annotate("20 Cet / HD 5434  V≈9.7", (14.027, -0.390), textcoords="offset points",
             xytext=(-158, 58), color="#9effa8", fontsize=9.5, zorder=10,
             arrowprops=dict(arrowstyle="->", color="#9effa8", lw=1.1, shrinkA=3,
                             connectionstyle="arc3,rad=-0.25"),
             bbox=dict(boxstyle="round,pad=0.28", fc="#1b2030", ec="#9effa8", lw=0.8, alpha=0.95))
ax2.set_xlim(17.9, 10.3); ax2.set_ylim(-4.3, 4.3); ax2.set_aspect("equal")
ax2.set_xlabel("赤经 RA (J2000, 度)", color=FG, fontsize=10)
ax2.set_title("② 叠加图实际覆盖的两块天区（放大）", color=FG, fontsize=11.5, pad=8)
ax2.legend(loc="upper right", facecolor="#111624", edgecolor="#33405c",
           labelcolor=FG, fontsize=8.4, framealpha=0.95)

fig.suptitle("你拍的那片星：鲸鱼座（Cetus）北部 · 双鱼座南缘 · Landolt SA 92 标准星场",
             color="white", fontsize=15, y=0.972)
fig.text(0.5, 0.022,
         "视场由 astrometry.net SIP 解算，并用 12（B）/ 22（V）颗 Landolt 标准星精修，位置残差 0.5–1.2 px；"
         "合并视场 99.7% 位于鲸鱼座，仅 V 帧右上角约 0.3% 越过边界进入双鱼座。",
         ha="center", color="#7f8fb0", fontsize=9)
fig.subplots_adjust(left=0.058, right=0.988, top=0.885, bottom=0.135, wspace=0.20)
fig.savefig("sa92_sky_locator.png", facecolor=BG)
print("ok")
