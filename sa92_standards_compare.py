#!/usr/bin/env python3
"""
SA92 星图解读 + 测光结果 vs 标准星等对比。

做三件事：

1. **解星图**：用精修后的 WCS（wcs_{band}_fit_refit.fits）把 Landolt 星表投影回叠加图，
   在图上逐个标出标准星编号，并把"星表星等 / 实测星等 / 残差"写在旁边。
   可选 `--embed-wcs` 把该 WCS 写进叠加图 header（只加关键字，像元不动，脚本会校验数据校验和），
   这样 FITS 在任何看图软件/DS9 里打开就是"已解算"的。
2. **对比表**：standards_{band}.csv 里已有 in-sample 残差（零点就是用这批星拟合的，天生接近 0），
   所以这里额外做**留一交叉验证（jackknife）**：对每颗星用其余星拟合零点，再算它自己的残差。
   这才是这批标准星"真正的"外部一致性；未参与拟合的星（饱和/混合）也能得到纯外推残差。
3. **图**：overview+zoom+表格 三联图、逐星 cutout 卡片、measured-vs-catalog 散点与残差图。

输出（默认写到 dsh_fit/）：
  star_chart_{band}_annotated.png   叠加图 + 编号 + 星表/实测星等
  star_cards_{band}.png             每颗标准星的 80×80 小图 + 标注
  standards_{band}_compare.csv      逐星对比表（含 LOO 残差）
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from matplotlib.patches import Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_USED = "#00e5ff"      # 参与零点拟合
C_OUT = "#ffb000"       # 未参与（饱和/混合）
C_BAD = "#ff4d4f"       # |Δ| 偏大


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SA92 星图解读 + 实测星等与标准星等对比")
    p.add_argument("--band", required=True, choices=["B", "V"])
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--satmask", type=Path, default=None)
    p.add_argument("--wcs", type=Path, required=True)
    p.add_argument("--standards", type=Path, required=True,
                   help="standards_<band>.csv（含 x,y,cat_mag,m_inst,cal_mag,residual）")
    p.add_argument("--out-dir", type=Path, default=Path("dsh_fit"))
    p.add_argument("--cutout", type=int, default=40, help="卡片小图半宽（像素）")
    p.add_argument("--embed-wcs", action="store_true",
                   help="把 --wcs 写进 --image 的 header（像元不变，带校验和检查）")
    p.add_argument("--good-mag", type=float, default=0.05,
                   help="|Δ| 小于该值用绿色标记 (默认 0.05)")
    return p.parse_args()


def data_sha(data: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(data).tobytes()).hexdigest()[:16]


def jackknife_zeropoint(df: pd.DataFrame, band: str) -> pd.DataFrame:
    """留一法：每颗星用其余星（仅 used_in_fit）拟合零点，再算它自己的残差。

    权重与 fit_zeropoint() 相同：1 / (σ_cat² + σ_inst²)。
    未参与拟合的星（饱和/混合）用全体 used_in_fit 的零点做纯外推对比。
    """
    out = df.copy()
    used = df["used_in_fit"].astype(bool).to_numpy()
    cat = df["cat_mag"].to_numpy(dtype=float)
    inst = df["m_inst"].to_numpy(dtype=float)
    e_cat = np.nan_to_num(df["cat_err"].to_numpy(dtype=float), nan=0.03)
    e_inst = np.nan_to_num(df["m_inst_err"].to_numpy(dtype=float), nan=1.0)
    w = 1.0 / np.maximum(e_cat ** 2 + e_inst ** 2, 1e-8)
    diff = cat - inst

    zp_loo = np.full(len(df), np.nan)
    for i in range(len(df)):
        if used[i]:
            others = used.copy()
            others[i] = False
            if others.sum() >= 2:
                zp_loo[i] = float(np.sum(w[others] * diff[others]) / np.sum(w[others]))
        else:
            if used.sum() >= 2:
                zp_loo[i] = float(np.sum(w[used] * diff[used]) / np.sum(w[used]))

    out["zp_loo"] = zp_loo
    out["cal_mag_loo"] = inst + zp_loo
    out["residual_loo"] = out["cal_mag_loo"] - cat
    out["used_in_fit"] = used
    return out


def fmt_delta(v: float) -> str:
    return "  n/a" if not np.isfinite(v) else f"{v:+.3f}"


def main() -> int:
    args = parse_args()
    band = args.band
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with fits.open(args.image) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        hdr = hdul[0].header.copy()
    with fits.open(args.wcs) as hdul:
        whdr = hdul[0].header.copy()
    h, w = data.shape
    # wcs_*.fits 是"纯 WCS"文件：NAXIS=0，astropy 会就此发 FITSFixedWarning。
    # 与 sa92_photometry.load_band_data 的口径一致，先补上 NAXIS/NAXIS1/NAXIS2。
    if int(whdr.get("NAXIS", 0)) == 0:
        whdr["NAXIS"] = 2
        whdr["NAXIS1"] = int(whdr.get("IMAGEW", w))
        whdr["NAXIS2"] = int(whdr.get("IMAGEH", h))
    wcs = WCS(whdr, naxis=2)
    pixscale = float(np.sqrt(abs(np.linalg.det(
        np.array([[whdr["CD1_1"], whdr["CD1_2"]], [whdr["CD2_1"], whdr["CD2_2"]]], float)
    ))) * 3600.0)

    df = pd.read_csv(args.standards)
    df = jackknife_zeropoint(df, band)
    used = df["used_in_fit"].to_numpy()
    res = df["residual"].to_numpy(dtype=float)
    rloo = df["residual_loo"].to_numpy(dtype=float)
    zp = float(np.nanmedian(df.loc[used, "cal_mag"] - df.loc[used, "m_inst"])) if used.any() else np.nan

    # ---------- 统计 ----------
    rms_in = float(np.sqrt(np.mean(res[used] ** 2)))
    rms_loo = float(np.sqrt(np.nanmean(rloo[used] ** 2)))
    mean_loo = float(np.nanmean(rloo[used]))
    rms_loo_all = float(np.sqrt(np.nanmean(rloo ** 2)))
    print(f"=== {band} 波段：实测星等 vs Landolt 标准星等 ===")
    print(f"  图上标准星 {len(df)} 颗，参与零点拟合 {int(used.sum())} 颗")
    print(f"  in-sample 残差 RMS = {rms_in:.4f} mag（零点就由这批星拟合，必然偏小）")
    print(f"  留一法(LOO)残差：参与拟合的 {int(used.sum())} 颗 RMS = {rms_loo:.4f} mag，"
          f"平均 {mean_loo:+.4f} mag")
    print(f"  全部 {len(df)} 颗（含饱和/混合，纯外推）RMS = {rms_loo_all:.4f} mag")

    out_csv = args.out_dir / f"standards_{band}_compare.csv"
    cols = ["star_id", "ra", "dec", "x", "y", "cat_mag", "cat_err", "m_inst", "m_inst_err",
            "snr", "cal_mag", "residual", "zp_loo", "cal_mag_loo", "residual_loo",
            "saturated", "blended", "used_in_fit", "r_center_px", "aperture_px"]
    save = df[[c for c in cols if c in df.columns]].copy()
    save.to_csv(out_csv, index=False)
    print(f"  [输出] 对比表: {out_csv}")

    # ---------- 图 1：overview + zoom + 表格 ----------
    finite = np.isfinite(data)
    vmin, vmax = ZScaleInterval().get_limits(data[finite])
    norm = ImageNormalize(vmin=vmin, vmax=vmax)

    xs = df["x"].to_numpy(dtype=float)
    ys = df["y"].to_numpy(dtype=float)
    pad = 160.0
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    # 保证 zoom 面板有合理长宽比
    aspect = 1.35
    if (x1 - x0) / max(y1 - y0, 1) < aspect:
        extra = (aspect * (y1 - y0) - (x1 - x0)) / 2
        x0, x1 = max(0, x0 - extra), min(w, x1 + extra)
    if (x1 - x0) / max(y1 - y0, 1) > aspect:
        extra = ((x1 - x0) / aspect - (y1 - y0)) / 2
        y0, y1 = max(0, y0 - extra), min(h, y1 + extra)

    fig = plt.figure(figsize=(17, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.28)

    def draw_markers(ax, with_labels: bool, fs: float = 7.0):
        for i, row in df.iterrows():
            u = bool(row["used_in_fit"])
            d = row["residual_loo"] if np.isfinite(row["residual_loo"]) else np.nan
            color = C_OUT if not u else (C_BAD if (np.isfinite(d) and abs(d) > 2 * args.good_mag) else C_USED)
            r = 26 if with_labels else 18
            ax.add_patch(plt.Circle((row["x"], row["y"]), radius=r, edgecolor=color,
                                    facecolor="none", linewidth=1.2))
            if with_labels:
                ax.text(row["x"] + 30, row["y"] + 10, str(i + 1),
                        color=color, fontsize=fs, va="bottom", ha="left",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="black", alpha=0.55,
                                  edgecolor="none"))

    # (1) 全幅（带天球坐标）
    ax1 = fig.add_subplot(gs[0, 0], projection=wcs)
    ax1.imshow(np.nan_to_num(data, nan=vmin), origin="lower", cmap="gray", norm=norm)
    ax1.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, edgecolor="#ffd60a",
                            facecolor="none", linewidth=1.2, linestyle="--"))
    ax1.set_title(f"{band} stacked image + Landolt IDs (full frame)", fontsize=10)
    ax1.coords.grid(True, color="white", alpha=0.25, linestyle=":")

    # (2) zoom：用纯像素坐标画。
    #     注意：WCSAxes 在 set_xlim/set_ylim 到子区域后，会把 RA/Dec 轴的位置互换
    #     （实测 ax2.get_xlabel() 变成 pos.eq.dec），会让图和坐标对不上，
    #     所以放大图一律用像素坐标 + 明确的 RA/Dec 标注 + 北向箭头。
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(np.nan_to_num(data, nan=vmin), origin="lower", cmap="gray", norm=norm)
    ax2.set_xlim(x0, x1)
    ax2.set_ylim(y0, y1)
    draw_markers(ax2, with_labels=True, fs=7.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ra_c, dec_c = wcs.pixel_to_world_values(cx, cy)
    ax2.set_xlabel("x (pixel, 0-based)")
    ax2.set_ylabel("y (pixel, 0-based)")
    ax2.set_title(f"zoom: {len(df)} Landolt standards (number = table row)\n"
                  f"center RA={ra_c:.4f}° Dec={dec_c:+.4f}°", fontsize=9.5)
    # 北向箭头：+Dec 在像素坐标里的方向
    ra_n, dec_n = wcs.pixel_to_world_values(cx, cy + 30.0)
    dx_n = np.cos(np.radians(dec_c)) * np.sin(np.radians(ra_n - ra_c)) * 3600.0
    dy_n = (dec_n - dec_c) * 3600.0
    arrow_len = 0.08 * (x1 - x0)
    ax2.annotate("", xy=(cx + arrow_len * dx_n / np.hypot(dx_n, dy_n),
                         cy + arrow_len * dy_n / np.hypot(dx_n, dy_n)),
                 xytext=(cx, cy),
                 arrowprops=dict(arrowstyle="-|>", color="#00ff9d", lw=1.6))
    ax2.text(cx + arrow_len * dx_n / np.hypot(dx_n, dy_n) * 1.08,
             cy + arrow_len * dy_n / np.hypot(dx_n, dy_n) * 1.08,
             "N", color="#00ff9d", fontsize=9, fontweight="bold")

    # (3) 对照表
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    lines = [f"{'#':>2} {'star':<9}{'cat':>6}{'ours':>7}{'Δ':>7}{'Δ_loo':>7} {'use':>3}"]
    lines.append("-" * 44)
    for i, row in df.iterrows():
        idx = i + 1
        lines.append(
            f"{idx:>2} {str(row['star_id'])[:9]:<9}{row['cat_mag']:6.2f}{row['cal_mag']:7.2f}"
            f"{row['residual']:+7.3f}{fmt_delta(row['residual_loo']):>7} "
            f"{'Y' if row['used_in_fit'] else 'n':>3}"
        )
    lines.append("-" * 44)
    lines.append(f"Z = {zp:.4f}   RMS(in)={rms_in:.4f}   RMS(LOO)={rms_loo:.4f}")
    ax3.text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=7.6,
             va="top", ha="left", transform=ax3.transAxes)
    ax3.set_title(f"{band}: catalog vs measured", fontsize=10)

    fig.suptitle(f"SA92 {band} band — star chart & photometry vs Landolt standards "
                 f"(pixel scale {pixscale:.3f}\"/px)", fontsize=11, y=0.99)
    png1 = args.out_dir / f"star_chart_{band}_annotated.png"
    fig.savefig(png1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [输出] 星图: {png1}")

    # ---------- 图 2：逐星卡片 ----------
    cut = int(args.cutout)
    n = len(df)
    ncol = min(6, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.05 * ncol, 2.55 * nrow),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for k, (i, row) in enumerate(df.iterrows()):
        ax = axes[k]
        xi, yi = int(round(row["x"])), int(round(row["y"]))
        xa, xb = max(0, xi - cut), min(w, xi + cut)
        ya, yb = max(0, yi - cut), min(h, yi + cut)
        sub = np.nan_to_num(data[ya:yb, xa:xb], nan=vmin)
        lo, hi = ZScaleInterval().get_limits(sub)
        ax.imshow(sub, origin="lower", cmap="gray",
                  norm=ImageNormalize(vmin=lo, vmax=hi))
        ax.add_patch(plt.Circle((xi - xa, yi - ya), radius=df["aperture_px"].iloc[0],
                                edgecolor="#00e5ff", facecolor="none", linewidth=1.0))
        ax.set_xticks([]); ax.set_yticks([])
        u = bool(row["used_in_fit"])
        d = row["residual_loo"]
        ax.set_title(f"{row['star_id']}\n{band}: {row['cat_mag']:.2f} → {row['cal_mag']:.2f} "
                     f"(Δ{d:+.3f})".replace("Δnan", "Δ n/a"),
                     fontsize=7.2, color="#111111" if u else "#b35c00")
        if not u:
            ax.set_facecolor("#fff3e0")
    fig.suptitle(f"{band} band — per-star cutouts ({cut*2}×{cut*2} px, cyan = photometric aperture)",
                 fontsize=10)
    png2 = args.out_dir / f"star_cards_{band}.png"
    fig.savefig(png2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [输出] 逐星卡片: {png2}")

    # ---------- 图 3：ours vs cat 散点 + 残差 ----------
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.6))
    used_k = used
    e_inst = np.nan_to_num(df["m_inst_err"].to_numpy(dtype=float), nan=0.05)
    e_cat = np.nan_to_num(df["cat_err"].to_numpy(dtype=float), nan=0.03)
    e_tot = np.hypot(e_inst, e_cat)
    cat = df["cat_mag"].to_numpy(dtype=float)
    cal = df["cal_mag"].to_numpy(dtype=float)

    for col, ylab in ((0, "Measured magnitude"), (1, "ours - catalog (mag)")):
        ax = axs[0, col]
        if col == 0:
            ax.errorbar(cat[used_k], cal[used_k], xerr=e_cat[used_k], yerr=e_inst[used_k],
                        fmt="o", ms=5, capsize=2, color="#00b8d4", label="used in fit")
            ax.errorbar(cat[~used_k], cal[~used_k], xerr=e_cat[~used_k], yerr=e_inst[~used_k],
                        fmt="s", ms=5, capsize=2, color="#ff9800", label="saturated / blended")
            lo = min(cat.min() - 0.4, cal.min() - 0.4)
            hi = max(cat.max() + 0.4, cal.max() + 0.4)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel(f"Landolt {band} catalog (mag)")
            ax.set_ylabel(f"Measured {band} (mag)")
            ax.legend(fontsize=8)
        else:
            ax.errorbar(cat[used_k], res[used_k], yerr=e_tot[used_k], fmt="o", ms=5, capsize=2,
                        color="#00b8d4")
            ax.errorbar(cat[~used_k], res[~used_k], yerr=e_tot[~used_k], fmt="s", ms=5, capsize=2,
                        color="#ff9800")
            ax.axhline(0, color="gray", ls=":", lw=1)
            ax.axhspan(-rms_loo, rms_loo, color="#00b8d4", alpha=0.10)
            ax.set_xlabel(f"Landolt {band} catalog (mag)")
            ax.set_ylabel("in-sample residual (mag)")
        ax.set_title(f"{band}: {'measured vs catalog' if col == 0 else f'RMS {rms_in:.3f} mag (shaded)'}",
                     fontsize=9.5)

    ax = axs[1, 0]
    ok = np.isfinite(rloo)
    ax.errorbar(cat[ok & used_k], rloo[ok & used_k], yerr=e_tot[ok & used_k],
                fmt="o", ms=5, capsize=2, color="#2e7d32", label="leave-one-out (used)")
    ax.errorbar(cat[ok & ~used_k], rloo[ok & ~used_k], yerr=e_tot[ok & ~used_k],
                fmt="s", ms=5, capsize=2, color="#ff9800", label="out-of-sample")
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel(f"Landolt {band} catalog (mag)")
    ax.set_ylabel("LOO residual (mag)")
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"{band}: leave-one-out residual, RMS = {rms_loo:.3f} mag", fontsize=9.5)

    hist = axs[1, 1]
    hist.hist(rloo[np.isfinite(rloo)], bins=12, color="#2e7d32", alpha=0.75)
    hist.axvline(0, color="gray", ls=":", lw=1)
    hist.set_xlabel("LOO residual (mag)"); hist.set_ylabel("N stars")
    hist.set_title(f"{band}: LOO residual histogram (mean {mean_loo:+.3f})", fontsize=9.5)

    fig.suptitle(f"SA92 {band}: measured magnitudes vs Landolt standards "
                 f"(Z={zp:.4f}, N={int(used.sum())})", fontsize=11)
    fig.tight_layout()
    png3 = args.out_dir / f"standards_compare_{band}.png"
    fig.savefig(png3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [输出] 对比散点: {png3}")

    # ---------- 控制台表格 ----------
    print(f"\n  {'#':>2} {'star':<10}{'cat':>7}{'ours':>8}{'Δ':>8}{'Δ_loo':>8} {'snr':>6}  use")
    for i, row in df.iterrows():
        print(f"  {i+1:>2} {str(row['star_id'])[:10]:<10}{row['cat_mag']:7.2f}{row['cal_mag']:8.2f}"
              f"{row['residual']:+8.3f}{fmt_delta(row['residual_loo']):>8} "
              f"{row['snr']:6.1f}  {'Y' if row['used_in_fit'] else 'n'}")

    # ---------- 可选：把 WCS 写进叠加图 header ----------
    if args.embed_wcs:
        before = data_sha(data)
        with fits.open(args.image) as hdul:
            h = hdul[0].header.copy()
            hdul[0].data  # noqa: B018 - 确保数据已读入
        for key in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
                    "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CUNIT1", "CUNIT2",
                    "A_ORDER", "B_ORDER", "AP_ORDER", "BP_ORDER", "WCSAXES"):
            if key in whdr:
                h[key] = whdr[key]
        for key in list(whdr.keys()):
            if key.startswith(("A_", "B_", "AP_", "BP_")) and key not in h:
                h[key] = whdr[key]
        h["HISTORY"] = f"WCS (SIP) embedded from {args.wcs.name} for chart/DS9 use"
        fits.PrimaryHDU(data=data, header=h).writeto(args.image, overwrite=True)
        with fits.open(args.image) as hdul:
            after = data_sha(np.asarray(hdul[0].data, dtype=np.float32))
        ok = before == after
        print(f"  [WCS] 已写入 {args.image}  header（像元校验 {before} == {after}: {ok}）")
        if not ok:
            raise SystemExit("[错误] 写入 header 后像元校验和不一致！")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
