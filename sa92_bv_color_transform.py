#!/usr/bin/env python3
"""
SA92 B/V 双波段联合色项定标（标准星选择 + 色项模型 + 外推误差）。

与旧版的区别：

1. 色项拟合走 `sa92_standards.fit_color_transform`：自动判断线性/二次、
   逐星记录剪切标记、并检验残差是否还有颜色斜率；
2. 误差不再用"常数 RMS"，而是把**色项参数协方差**传播到每颗目标自己的颜色上：
       σ_pred²(Δc) = σ_z² + 2Δc·cov(z,c) + Δc²·σ_c² + RMS²
   目标离标准星样本越远，误差自动越大（这才是外推误差的正确算法）；
3. 输出增加 `sigma_extrap` / `inside_sample` / `n_sigma_out` / `color_model` 四列，
   哪颗星是外推的一眼可见。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from sa92_photometry import mutual_sky_match
from sa92_standards import (
    coverage_report,
    fit_color_transform,
    linearity_report,
    propagate_bv_errors,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SA92 B/V 双波段色项联合定标 (CLI)")
    p.add_argument("--std-b", type=Path, required=True, help="B 波段 standards_B.csv")
    p.add_argument("--std-v", type=Path, required=True, help="V 波段 standards_V.csv")
    p.add_argument("--tgt-b", type=Path, default=None)
    p.add_argument("--tgt-v", type=Path, default=None)
    p.add_argument("--out", type=Path,
                   default=Path("sa92_output/targets_BV_calibrated.csv"))
    p.add_argument("--match-arcsec", type=float, default=3.0,
                   help="B/V 两表按赤经赤纬匹配的最大角距")
    p.add_argument("--min-snr", type=float, default=15.0)
    p.add_argument("--color-model", default="auto", choices=["auto", "linear", "quadratic"],
                   help="色项模型形式；auto = 二次项不显著就用线性 (默认)")
    p.add_argument("--quad-sigma", type=float, default=3.0,
                   help="auto 模式下采用二次项所需的显著性")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sb = pd.read_csv(args.std_b)
    sv = pd.read_csv(args.std_v)

    cb = SkyCoord(ra=sb["ra"].to_numpy() * u.deg, dec=sb["dec"].to_numpy() * u.deg)
    cv = SkyCoord(ra=sv["ra"].to_numpy() * u.deg, dec=sv["dec"].to_numpy() * u.deg)
    # 互为最近邻的一对一匹配：单边 match_to_catalog_sky 会让多颗 B 星抢同一颗 V 星。
    idx_b, idx_v, _ = mutual_sky_match(cb, cv, args.match_arcsec)

    b_sub = sb.iloc[idx_b].reset_index(drop=True)
    v_sub = sv.iloc[idx_v].reset_index(drop=True)

    keep = ((~b_sub["saturated"]) & (~v_sub["saturated"])
            & (b_sub["snr"] >= args.min_snr) & (v_sub["snr"] >= args.min_snr))
    dropped = int((~keep).sum())
    b_sub = b_sub.loc[keep].reset_index(drop=True)
    v_sub = v_sub.loc[keep].reset_index(drop=True)
    print(f"[匹配] B/V 共同标准星 {len(keep)} 颗，其中 SNR<{args.min_snr:g} 或饱和 {dropped} 颗")
    if len(b_sub) < 4:
        print("[错误] 高质量共同标准星不足 4 颗。", file=sys.stderr)
        return 1

    bv_cat = (b_sub["cat_mag"] - v_sub["cat_mag"]).to_numpy()
    bv_inst = (b_sub["m_inst"] - v_sub["m_inst"]).to_numpy()
    b_inst_err = b_sub["m_inst_err"].to_numpy()
    v_inst_err = v_sub["m_inst_err"].to_numpy()
    bv_inst_err = np.hypot(b_inst_err, v_inst_err)

    # 拟合色项时，仪器色误差之外还要算上两波段星表星等本身的误差：
    # 否则权重被高估，模型 RMS 偏小、外推误差跟着偏乐观。
    bv_cat_err = np.hypot(b_sub["cat_err"].to_numpy(), v_sub["cat_err"].to_numpy())
    bv_fit_err = np.hypot(bv_cat_err, bv_inst_err)

    # ---- 色项模型：(b-v)_inst → (B-V) ----
    model_bv = fit_color_transform(bv_inst, bv_cat, bv_fit_err,
                                   kind=args.color_model, min_quad_sigma=args.quad_sigma)
    print("[色项] " + model_bv.summary().replace("\n", "\n  "))

    # ---- V 的零点+色项：V_cat - v_inst = f(B-V) ----
    v_diff = v_sub["cat_mag"].to_numpy() - v_sub["m_inst"].to_numpy()
    v_err = np.sqrt(v_sub["m_inst_err"].to_numpy() ** 2
                    + v_sub["cat_err"].to_numpy() ** 2)
    model_v = fit_color_transform(bv_cat, v_diff, v_err, kind="linear")
    print("[V定标] " + model_v.summary().replace("\n", "\n  "))

    for m in (model_bv, model_v):
        for note in m.notes:
            print(f"  [提示] {note}")

    if args.tgt_b is None or args.tgt_v is None:
        print("\n[提示] 未提供 --tgt-b/--tgt-v，只输出拟合结果。")
        return 0

    tb = pd.read_csv(args.tgt_b)
    tv = pd.read_csv(args.tgt_v)
    if "name" not in tb.columns or "name" not in tv.columns:
        print("[错误] 目标星表缺少 name 列。", file=sys.stderr)
        return 1
    if tb["name"].duplicated().any() or tv["name"].duplicated().any():
        print("[错误] 目标星名重复，无法一一对应。", file=sys.stderr)
        return 1

    merged = pd.merge(tb, tv, on="name", suffixes=("_B", "_V"),
                      how="outer", validate="one_to_one", indicator=True)
    lost = merged[merged["_merge"] != "both"]
    if len(lost):
        print(f"[警告] {len(lost)} 颗目标只在一个波段出现: {lost['name'].tolist()[:5]}",
              file=sys.stderr)
    merged = merged[merged["_merge"] == "both"].drop(columns=["_merge"]).reset_index(drop=True)
    if merged.empty:
        print("[错误] 没有双波段齐全的目标星。", file=sys.stderr)
        return 1

    bv_inst_t = merged["m_inst_B"].to_numpy() - merged["m_inst_V"].to_numpy()

    # 目标色、V、B 及误差：统一走 propagate_bv_errors，
    # 显式处理 V/B 共享 m_inst_V 与 bv_t 的相关项（见 sa92_standards）。
    bv_t, bv_err, v_corr, v_err, b_err = propagate_bv_errors(
        model_bv,
        model_v,
        bv_inst_t,
        merged["m_inst_err_B"].to_numpy(),
        merged["m_inst_err_V"].to_numpy(),
    )
    v_t = merged["m_inst_V"].to_numpy() + v_corr
    b_t = v_t + bv_t

    merged["BV_color"] = bv_t
    merged["BV_color_err"] = bv_err
    merged["V_std"] = v_t
    merged["V_std_err"] = v_err
    merged["B_std"] = b_t
    merged["B_std_err"] = b_err

    # 覆盖度：目标仪器色离标准星仪器色样本多远、外推带来多少额外误差
    cov = coverage_report(model_bv, bv_inst_t, bv_inst)
    merged["sigma_extrap"] = cov["sigma_extrap"].to_numpy()
    merged["inside_sample"] = cov["inside_sample"].to_numpy()
    merged["n_sigma_out"] = cov["n_sigma_out"].to_numpy()
    merged["color_model"] = model_bv.kind
    merged["sample_color_range"] = f"{bv_cat.min():.2f}..{bv_cat.max():.2f}"
    merged["calib_model"] = f"joint BV ({model_bv.kind}), V ({model_v.kind})"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"\n[完成] 已保存 {len(merged)} 颗目标星 → {args.out}")

    print(f"\n{'name':<12}{'B-V':>7}{'σ_BV':>7}{'V':>8}{'σ_V':>7}{'B':>8}{'σ_B':>7}"
          f"{'外推':>7}  样本内")
    for _, r in merged.iterrows():
        print(f"{r['name']:<12}{r['BV_color']:7.3f}{r['BV_color_err']:7.3f}"
              f"{r['V_std']:8.3f}{r['V_std_err']:7.3f}{r['B_std']:8.3f}{r['B_std_err']:7.3f}"
              f"{r['sigma_extrap']:7.3f}  {'是' if r['inside_sample'] else '否'}")
    n_out = int((~merged['inside_sample']).sum())
    if n_out:
        print(f"\n[注意] {n_out}/{len(merged)} 颗目标落在标准星颜色范围之外，"
              f"σ 已按外推传播（最大 +{merged['sigma_extrap'].max():.3f} mag）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
