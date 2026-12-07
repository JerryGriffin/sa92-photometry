#!/usr/bin/env python3
"""
用 APASS DR9 对 10 颗目标星做独立外部验证（直连 VizieR 哈佛镜像，不走代理）。

APASS DR9（Henden et al. 2016, VizieR II/336）的 V、B 已归算到 Landolt 系统，
亮度段 7–17 mag，精度约 0.02–0.06 mag，正好覆盖我们这批 10–11 等的星。

本版修掉的三个 bug：

1. `sep_arcsec` 原来写的是 `dist.iloc[0]`（**列表第一行**的角距），不是真正匹配上的
   那颗最近星的角距；星表按 RA 排序时两者完全无关，验证表里的 sep 因此毫无意义。
2. `weighted_mean()` 的标准误多除了一次 `sqrt(N)`：
   `sqrt(1/Σw) / sqrt(N)` 已经等于 `sqrt(1/ΣN·w)`，把 N 颗等精度星当成 1 颗去报误差，
   APASS 的外部验证因此偏乐观 sqrt(N) 倍。正确值是 `sqrt(1/Σw)`。
3. `ra`/`dec` 非有限时原来只 `pass` 然后拿 NaN 去 `query_apass` → 抛异常被吞成
   "查询失败"，看不出真正原因。现在直接 `continue` 并打印警告。

用法：
  python ./sa92_validate_apass.py [--targets dsh/targets_BV_calibrated.csv]
                                  [--wcs wcs_V_refit.fits] [--radius 8]
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
COLS = "RAJ2000,DEJ2000,Vmag,e_Vmag,Bmag,e_Bmag"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 显式禁用代理
OPENER.addheaders = [("User-Agent", "sa92-validate/1.0")]

# 输出表的列顺序（固定下来，即使某颗星没匹配到 APASS 也保持同一套列）
ROW_COLS = [
    "name", "ra", "dec", "n_apass",
    "V_ours", "e_V_ours", "V_apass", "e_V_apass",
    "B_ours", "e_B_ours", "B_apass", "e_B_apass",
    "dV", "dB", "sep_arcsec", "dBV",
]


def query_apass(ra: float, dec: float, radius_arcsec: float) -> pd.DataFrame:
    # VizieR 的 -c.rm 单位是角分（-c.u 参数不生效），这里把角秒换算成角分
    q = (f"?-source=II/336/apass9&-c={ra:.6f}+{dec:+.6f}"
         f"&-c.rm={radius_arcsec/60.0:.4f}&-out={COLS}&-out.max=20")
    with OPENER.open(BASE + q, timeout=60) as r:
        text = r.read().decode("utf-8", "replace")

    # VizieR TSV 结构：表头 / 单位行 / ---- 分隔线 / 数据
    rows, header, started = [], None, False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("\t")]
        if line.startswith("---"):
            started = True
            continue
        if not started:
            if header is None:
                header = parts
            continue
        if len(parts) != len(header):
            continue
        rows.append(parts)
    if not rows or header is None:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=header)
    for c in header:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def weighted_mean(vals, errs) -> tuple[float, float]:
    """反方差加权平均，返回 (均值, 标准误)。

    标准误 = sqrt(1 / Σw)：这是**加权均值**的方差，N 颗等精度星会自然降到
    σ/√N，不需要（也不能）再手工除一次 sqrt(N)。
    """
    vals = np.asarray(vals, dtype=float)
    errs = np.asarray(errs, dtype=float)
    ok = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
    if ok.sum() == 0:
        return float("nan"), float("nan")
    w = 1.0 / errs[ok] ** 2
    total_w = float(np.sum(w))
    m = float(np.sum(w * vals[ok]) / total_w)
    e = float(np.sqrt(1.0 / total_w))
    return m, e


def resolve_wcs(path: Path) -> Path | None:
    """优先用给定的 WCS；文件不在时在 `_refit` 与裸文件名之间来回找一次。"""
    p = Path(path)
    if p.exists():
        return p
    stem = p.stem
    if stem.endswith("_refit"):
        alt = p.with_name(stem[: -len("_refit")] + p.suffix)
    else:
        alt = p.with_name(stem + "_refit" + p.suffix)
    if alt.exists():
        print(f"[WCS] {p} 不存在，回退到 {alt}")
        return alt
    print(f"[警告] {p} 与 {alt} 都不存在，WCS 反算坐标不可用", file=sys.stderr)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, default=Path("dsh/targets_BV_calibrated.csv"))
    ap.add_argument("--radius", type=float, default=8.0, help="匹配半径（角秒）")
    ap.add_argument("--out", type=Path, default=Path("dsh/validation_apass.csv"))
    ap.add_argument("--wcs", type=Path, default=Path("wcs_V_refit.fits"),
                    help="用来从 x_V/y_V 反算天球坐标的 WCS（默认: wcs_V_refit.fits，"
                         "缺失时自动回退到 wcs_V.fits）")
    args = ap.parse_args()

    tgt = pd.read_csv(args.targets)
    # targets_BV 表不带坐标，从 targets.csv 合并
    # 用当前精修 WCS 从星像位置反算天球坐标（targets.csv 里的 ra/dec 是旧 WCS 时代的）
    from astropy.io import fits
    from astropy.wcs import WCS

    wcs_path = resolve_wcs(args.wcs) if "x_V" in tgt.columns else None
    if wcs_path is not None:
        wv = WCS(fits.getheader(wcs_path), naxis=2)
        if not wv.has_celestial:
            print(f"[警告] {wcs_path} 不含天球 WCS，退回用 targets.csv 的 ra/dec",
                  file=sys.stderr)
            wcs_path = None
    if wcs_path is not None:
        ra, dec = wv.pixel_to_world_values(tgt["x_V"].to_numpy(), tgt["y_V"].to_numpy())
        tgt["ra"], tgt["dec"] = ra, dec
    else:
        coords = pd.read_csv(Path("dsh/targets.csv"))
        tgt = tgt.merge(coords[["name", "ra", "dec"]], on="name", how="left")

    rows: list[dict] = []
    for _, r in tgt.iterrows():
        name = r.get("name")
        ra = r.get("ra")
        dec = r.get("dec")
        ra_ok = ra is not None and np.isfinite(float(ra))
        dec_ok = dec is not None and np.isfinite(float(dec))
        if not (ra_ok and dec_ok):
            print(f"[警告] {name} 的坐标非有限 (ra={ra}, dec={dec})，跳过 APASS 查询",
                  file=sys.stderr)
            continue
        ra = float(ra)
        dec = float(dec)
        try:
            df = query_apass(ra, dec, args.radius)
        except Exception as e:
            print(f"[警告] {r['name']} 查询失败: {type(e).__name__}", file=sys.stderr)
            continue
        if df.empty:
            print(f"[信息] {r['name']} 在 APASS 里没有匹配")
            rows.append({
                "name": name, "ra": ra, "dec": dec, "n_apass": 0,
                "V_ours": r.get("V_std"), "e_V_ours": r.get("V_std_err"),
                "B_ours": r.get("B_std"), "e_B_ours": r.get("B_std_err"),
            })
            continue
        # 只取角距最近的那颗（避免邻近背景星）。dist 与 df 共用 RangeIndex，
        # 但要按**位置**取值：df 的行标签并不保证等于位置。
        dist = np.hypot((df["RAJ2000"] - ra) * np.cos(np.radians(dec)),
                        df["DEJ2000"] - dec) * 3600
        dist_arr = dist.to_numpy(dtype=float)
        if not np.any(np.isfinite(dist_arr)):
            print(f"[信息] {r['name']} 的 APASS 匹配没有有限坐标，跳过")
            continue
        pos = int(np.nanargmin(dist_arr))
        k = df.index[pos]
        # 记录**真正匹配上那颗星**的角距（旧版写死 dist.iloc[0]，与最近星无关）
        sep = float(dist_arr[pos])
        best = df.loc[[k]]
        v, ev = weighted_mean(best.get("Vmag", pd.Series(dtype=float)).to_numpy(),
                              best.get("e_Vmag", pd.Series(dtype=float)).to_numpy())
        b, eb = weighted_mean(best.get("Bmag", pd.Series(dtype=float)).to_numpy(),
                              best.get("e_Bmag", pd.Series(dtype=float)).to_numpy())
        v_ours = r.get("V_std")
        b_ours = r.get("B_std")
        rows.append({
            "name": name, "ra": ra, "dec": dec, "n_apass": len(best),
            "V_ours": v_ours, "e_V_ours": r.get("V_std_err"),
            "V_apass": v, "e_V_apass": ev,
            "B_ours": b_ours, "e_B_ours": r.get("B_std_err"),
            "B_apass": b, "e_B_apass": eb,
            "dV": float(v_ours) - v if _finite(v_ours) else np.nan,
            "dB": float(b_ours) - b if _finite(b_ours) else np.nan,
            "sep_arcsec": sep,
        })
        time.sleep(0.4)

    if not rows:
        print("[错误] 没有任何目标星完成 APASS 匹配，未写出验证表。", file=sys.stderr)
        return 1

    out = pd.DataFrame(rows).reindex(columns=ROW_COLS)
    # 没匹配到 APASS 的行只有 V_ours/B_ours，其余列是 NaN；统一转成数值列，
    # 后面的 dV/dB 运算与格式化才不会因为 object/None 类型炸掉。
    for col in ROW_COLS:
        if col != "name":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["dBV"] = out["dV"] - out["dB"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\n{'name':<12}{'V_ours':>8}{'V_APASS':>9}{'dV':>7} "
          f"{'B_ours':>8}{'B_APASS':>9}{'dB':>7}   sep")
    print("-" * 72)
    for _, r in out.iterrows():
        v = r.get("V_apass", np.nan)
        b = r.get("B_apass", np.nan)
        vs = f"{v:9.3f}" if _finite(v) else "      ---"
        bs = f"{b:9.3f}" if _finite(b) else "      ---"
        dvs = f"{r['dV']:+7.3f}" if _finite(r.get("dV")) else "    ---"
        dbs = f"{r['dB']:+7.3f}" if _finite(r.get("dB")) else "    ---"
        sep = r.get("sep_arcsec", np.nan)
        line = f"{r['name']:<12}{r['V_ours']:8.3f}{vs}{dvs} {r['B_ours']:8.3f}{bs}{dbs}"
        if _finite(sep):
            line += f"  {sep:5.1f}\""
        print(line)

    for col, label in (("dV", "V"), ("dB", "B"), ("dBV", "B-V")):
        x = out[col].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if len(x):
            print(f"  {label:4s}: n={len(x)}  平均偏差 {x.mean():+.3f}  "
                  f"RMS {np.sqrt((x**2).mean()):.3f} mag")
    print(f"\n[输出] {args.out}")
    return 0


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
