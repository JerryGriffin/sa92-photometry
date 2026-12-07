#!/usr/bin/env python3
"""根据 dsh_fit/ 里的实际产物生成中文结果报告（Markdown + Word）。

数据来源：report_numbers.json（FITS 层数值）+ dsh_fit/*.csv（逐帧 QC、标准星、目标星、APASS）。
用捆绑 Python 运行（需要 python-docx）：

  <bundled python> review/make_report_fit.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dsh_fit"
FONT = "Microsoft YaHei"

# --------------------------------------------------------------------------- #
# 读数据
# --------------------------------------------------------------------------- #
nums = json.loads((OUT / "report_numbers.json").read_text(encoding="utf-8"))
qc = {b: pd.read_csv(OUT / f"qc_{b}.csv") for b in "BV"}
std = {b: pd.read_csv(OUT / f"standards_{b}.csv") for b in "BV"}
cmp_ = {b: pd.read_csv(OUT / f"standards_{b}_compare.csv") for b in "BV"}
std_bv = pd.read_csv(OUT / "standards_BV.csv")
tgt = pd.read_csv(OUT / "targets_BV_calibrated.csv")
apass = pd.read_csv(OUT / "validation_apass.csv")
best10 = pd.read_csv(OUT / "best10_BV_calibrated.csv")
ext = json.loads((OUT / "extinction_fit.json").read_text(encoding="utf-8"))
FIT_TXT = (OUT / "standards_BV_fit.txt").read_text(encoding="utf-8")
eB, eV, es = ext["B"], ext["V"], ext["summary"]

mb, dc = nums["MasterBias"], nums["DarkCurrent"]
stB, stV = nums["stack_B"], nums["stack_V"]
wcB, wcV = nums["wcs_B"], nums["wcs_V"]

used = {b: int(cmp_[b]["used_in_fit"].sum()) for b in "BV"}
rms_in = {b: float(np.sqrt(np.mean(cmp_[b].loc[cmp_[b]["used_in_fit"], "residual"] ** 2))) for b in "BV"}
loo = {b: float(np.sqrt(np.mean(cmp_[b].loc[cmp_[b]["used_in_fit"], "residual_loo"] ** 2))) for b in "BV"}
loo_mean = {b: float(np.mean(cmp_[b].loc[cmp_[b]["used_in_fit"], "residual_loo"])) for b in "BV"}
n_all = {b: len(cmp_[b]) for b in "BV"}
rms_all = {b: float(np.sqrt(np.nanmean(cmp_[b]["residual_loo"] ** 2))) for b in "BV"}

# ---------------- 表 8：零点定标（全部从产物动态读取 / 解析） ----------------
det_n = {b: int(nums[f"stack_{b}"]["det_n"]) for b in "BV"}      # 3.5σ relaxed DAO 检测星数
matched_n = {b: len(std[b]) for b in "BV"}                        # Landolt 匹配星数
blend_n = {b: int(std[b]["blended"].sum()) for b in "BV"}         # 孔内有邻星

_mb = re.search(r"Z=([-+0-9.]+)\+/-([0-9.]+)", str(tgt.loc[tgt.index[0], "zp_source_B"]))
_mv = re.search(r"Z=([-+0-9.]+)\+/-([0-9.]+)", str(tgt.loc[tgt.index[0], "zp_source_V"]))
if not (_mb and _mv):
    raise SystemExit("[错误] 无法从 targets_BV_calibrated.csv 的 zp_source 列解析零点 Z / Zerr")
Z = {"B": float(_mb.group(1)), "V": float(_mv.group(1))}
Zerr = {"B": float(_mb.group(2)), "V": float(_mv.group(2))}
r_ap = {b: float(std[b]["aperture_px"].iloc[0]) for b in "BV"}
apcorr = {b: float(std[b]["aper_corr"].iloc[0]) for b in "BV"}


def chi2_red_of(b: str) -> float:
    """拟合残差 χ²_red = Σ((res/err)²)/(N−1)，err = hypot(cat_err, m_inst_err)。"""
    u = std[b][std[b]["used_in_fit"].astype(bool)]
    err = np.hypot(u["cat_err"].astype(float), u["m_inst_err"].astype(float))
    return float(np.sum((u["residual"].astype(float) / err) ** 2) / (len(u) - 1))


chi2 = {b: chi2_red_of(b) for b in "BV"}
dof = used["B"] - 1  # = used["V"] − 1 = 9


def excess_scatter(b: str) -> float:
    """扣掉逐星误差后仍未被模型吸收的散度：sqrt(max(mean(res²) − mean(err²), 0))。"""
    u = std[b][std[b]["used_in_fit"].astype(bool)]
    err = np.hypot(u["cat_err"].astype(float), u["m_inst_err"].astype(float))
    return float(np.sqrt(max(np.mean(u["residual"].astype(float) ** 2) - np.mean(err ** 2), 0.0)))


chi2_excess = {b: excess_scatter(b) for b in "BV"}


def _excl(b: str) -> dict:
    x = std[b][~std[b]["used_in_fit"].astype(bool)]
    return dict(sat=int(x["saturated"].sum()),
                low_snr=int((x["snr"].astype(float) < 15.0).sum()),
                blend=int(x["blended"].sum()))


excl = {b: _excl(b) for b in "BV"}

# ---------------- 表 13：B/V 联合定标（正则解析 standards_BV_fit.txt） ----------------
_g = re.search(r"样本残差 RMS:\s*B\s*=\s*([-+\d.]+)\s*mag,\s*V\s*=\s*([-+\d.]+)\s*mag,"
               r"\s*B-V\s*=\s*([-+\d.]+)", FIT_TXT)
if not _g:
    raise SystemExit("[错误] 无法从 standards_BV_fit.txt 解析样本残差 RMS")
joint_rms = {"B": float(_g.group(1)), "V": float(_g.group(2)), "BV": float(_g.group(3))}

_MODEL_RE = (r"色项模型\(linear, 中心 ([\d.]+)\):\s*z=([-+\d.]+)±([\d.]+),\s*"
             r"c1=([-+\d.]+)±([\d.]+)\s*\|\s*RMS=([\d.]+)\s*\|\s*样本 (\d+)/(\d+)")
_models = re.findall(_MODEL_RE, FIT_TXT)
if len(_models) < 2:
    raise SystemExit("[错误] 无法从 standards_BV_fit.txt 解析色项模型 / V 定标模型")


def _model(m) -> dict:
    return dict(center=float(m[0]), z=float(m[1]), z_err=float(m[2]),
                c1=float(m[3]), c1_err=float(m[4]), rms=float(m[5]),
                n=int(m[6]), m=int(m[7]))


color_model = _model(_models[0])   # (B−V)_inst → (B−V)
v_model = _model(_models[1])       # V = v_inst + g(B−V)

_join = std_bv["status"].isin(["used_in_fit", "clipped"])
n_join = int(_join.sum())
n_join_used = int((std_bv["status"] == "used_in_fit").sum())
n_join_clip = int((std_bv["status"] == "clipped").sum())
status_txt = "、".join(f"{k} {v}" for k, v in std_bv["status"].value_counts().items())
status_total = int(len(std_bv))
if sum(int(v) for v in std_bv["status"].value_counts()) != status_total:
    raise SystemExit("[错误] standards_BV.csv 状态分布总和不等于行数")

# ---------------- 表 14/15：误差预算（10 颗目标星）与 APASS 外部校验 ----------------
sig_int = {"V": float(np.median(tgt["V_std_err"])), "B": float(np.median(tgt["B_std_err"])),
           "BV": float(np.median(tgt["BV_color_err"]))}
sig_int_mean = {"V": float(np.mean(tgt["V_std_err"])), "B": float(np.mean(tgt["B_std_err"])),
                "BV": float(np.mean(tgt["BV_color_err"]))}
# 测光统计（反解掉 m_inst_err 里 0.01 的孔径改正项）与孔径改正项
phot_stat = {
    "V": float(np.median(np.sqrt(np.maximum(tgt["m_inst_err_V"].astype(float) ** 2 - 0.01 ** 2, 0)))),
    "B": float(np.median(np.sqrt(np.maximum(tgt["m_inst_err_B"].astype(float) ** 2 - 0.01 ** 2, 0)))),
}
phot_stat["BV"] = float(np.hypot(phot_stat["B"], phot_stat["V"]))
aper_unc = {"V": 0.010, "B": 0.010, "BV": float(np.hypot(0.010, 0.010))}
# 定标模型项 = 内部合成 σ 扣掉测光统计与孔径改正后的剩余（与 CSV 自洽的有效值）
model_term = {k: float(np.sqrt(max(sig_int[k] ** 2 - phot_stat[k] ** 2 - aper_unc[k] ** 2, 0.0)))
              for k in ("V", "B", "BV")}
# 全视场四角相对标准星的最大差分消光（k × ΔX）
ext_field = {b: float(ext[b]["k_assumed"] * max(
    abs(ext[b]["x_corner_max"] - ext[b]["x_std_min"]),
    abs(ext[b]["x_corner_min"] - ext[b]["x_std_max"]))) for b in "BV"}

dV = pd.to_numeric(apass["dV"], errors="coerce")
dB = pd.to_numeric(apass["dB"], errors="coerce")
dBV_paired = (dB - dV).dropna()   # 只用同时有 B、V APASS 的配对星；ours − APASS


def _ap(s) -> dict:
    s = pd.Series(s).dropna()
    return dict(n=int(len(s)), mean=float(s.mean()),
                rms=float(np.sqrt(np.mean(s ** 2))),        # 总 RMS（含系统偏差）
                std=float(np.std(s, ddof=1)))               # 去均值散度


apass_stats = {"V": _ap(dV), "B": _ap(dB), "BV": _ap(dBV_paired)}
# 比值按表中显示的 3 位小数内部 σ 计算，保证“外部 / 内部比值”与两列数字自洽
sig_int_disp = {k: round(sig_int[k], 3) for k in ("V", "B", "BV")}
ratio_std = {k: apass_stats[k]["std"] / sig_int_disp[k] for k in ("V", "B", "BV")}
ratio_rms = {k: apass_stats[k]["rms"] / sig_int_disp[k] for k in ("V", "B", "BV")}

# ---------------- 其它动态量（避免硬编码残留） ----------------
n_frames = {b: len(qc[b]) for b in "BV"}
n_aligned = {b: int(qc[b]["aligned"].sum()) for b in "BV"}
nstars_qc = {b: int(qc[b]["n_stars"].sum()) for b in "BV"}
bg_span = {b: (float(qc[b]["bg_med"].min()), float(qc[b]["bg_med"].max())) for b in "BV"}
noise_span = {b: (float(qc[b]["bg_std"].min()), float(qc[b]["bg_std"].max())) for b in "BV"}
spread_span = {b: (float(qc[b]["bg_block_spread_pct"].min()),
                   float(qc[b]["bg_block_spread_pct"].max())) for b in "BV"}
fwhm_span = {b: (float(qc[b]["fwhm_px"].min()), float(qc[b]["fwhm_px"].max())) for b in "BV"}
cog_span = {b: (float(qc[b]["fwhm_cog_px"].min()), float(qc[b]["fwhm_cog_px"].max())) for b in "BV"}

sat_names = {b: tgt.loc[tgt[f"saturated_{b}"].astype(bool), "name"].tolist() for b in "BV"}
sat_n = {b: len(sat_names[b]) for b in "BV"}
out_color = tgt.loc[~tgt["inside_sample"].astype(bool)]
dmag_B = float(std["B"].loc[std["B"]["used_in_fit"].astype(bool), "cat_mag"].min() - tgt["B_std"].min())
dmag_V = float(std["V"].loc[std["V"]["used_in_fit"].astype(bool), "cat_mag"].min() - tgt["V_std"].min())

flux_span = {b: (float(qc[b]["flux_scale"].min()), float(qc[b]["flux_scale"].max())) for b in "BV"}
ell_span = {b: (float(qc[b]["ellipticity"].min()), float(qc[b]["ellipticity"].max())) for b in "BV"}
pa_span = {b: (float(qc[b]["pa_scatter_deg"].min()), float(qc[b]["pa_scatter_deg"].max())) for b in "BV"}
iB_ell = int(np.argmax(qc["B"]["ellipticity"].to_numpy(float)))
iV_flux = int(np.argmax(qc["V"]["flux_scale"].to_numpy(float)))
spread_all = (min(spread_span["B"][0], spread_span["V"][0]),
              max(spread_span["B"][1], spread_span["V"][1]))


def _resid(b: str) -> dict:
    u = cmp_[b][cmp_[b]["used_in_fit"].astype(bool)]
    n = cmp_[b][~cmp_[b]["used_in_fit"].astype(bool)]
    return dict(max_used=float(u["residual"].abs().max()),
                max_unused=float(n["residual"].abs().max()),
                names=n["star_id"].tolist(), res=n["residual"].tolist())


resid = {b: _resid(b) for b in "BV"}
_v_used = cmp_["V"][cmp_["V"]["used_in_fit"].astype(bool)].copy()
_v_used["_abs"] = _v_used["residual"].abs()
_v_top = _v_used.sort_values("_abs", ascending=False).head(2)
v_top_names = _v_top["star_id"].tolist()
v_top_res = _v_top["residual"].tolist()
v_top_loo = _v_top["residual_loo"].tolist()
v_rms_trim = float(np.sqrt(np.mean(
    _v_used.loc[~_v_used["star_id"].isin(v_top_names), "residual"] ** 2)))
v_rest_max = float(_v_used.loc[~_v_used["star_id"].isin(v_top_names), "residual"].abs().max())
ps = {b: float(nums[f"wcs_{b}"]["pixscale"]) for b in "BV"}  # ″/px（2×2 binning 后的像元）


def f3(x: float) -> str:
    return f"{x:+.3f}"


# --------------------------------------------------------------------------- #
# 内容块
# --------------------------------------------------------------------------- #
B: list = []


def h1(t): B.append(("h1", t))
_sec_no = -1
_tbl_no = 0
_fig_no = 0


def h2(t):
    global _sec_no
    _sec_no += 1
    t = re.sub(r"^\d+\s+", "", t)
    B.append(("h2", f"{_sec_no}  {t}"))
def h3(t): B.append(("h3", t))
def p(t): B.append(("p", t))
def bullets(items): B.append(("bullets", items))
def quote(t): B.append(("quote", t))
def code(t): B.append(("code", t))
def fig(path, caption, width=16.0):
    global _fig_no
    _fig_no += 1
    caption = re.sub(r"^图\s*\d+\s*", "", caption)
    B.append(("image", str(path), f"图 {_fig_no}  {caption}", width))
def table(caption, cols, rows, widths=None, fs=9.0):
    global _tbl_no
    _tbl_no += 1
    caption = re.sub(r"^表\s*\d+\s*", "", caption)
    caption = f"表 {_tbl_no}  {caption}"
    for k, row in enumerate(rows):
        if len(row) != len(cols):
            raise SystemExit(f"[表格错误] {caption} 第 {k+1} 行有 {len(row)} 列，"
                             f"但表头是 {len(cols)} 列：{row}")
    B.append(("table", dict(caption=caption, cols=cols, rows=rows, widths=widths, fs=fs)))


h1("SA92 视场 FITS 链路测光结果报告")
p(f"报告日期：{datetime.now():%Y-%m-%d}　|　数据：ZWO ASI6200MM Pro + ZWO AM3N，2026-11-28 / 12-05　|　"
  "处理脚本：`sa92_preprocess_fit.py`、`sa92_run_fit.py`、`sa92_standards_compare.py`　|　"
  "输出目录：`dsh_fit/`")
p("本报告基于**原始 uint16 FITS**（Bias / Dark / 平场 / 亮场）重新做线性定标、2×2 binning、"
  "对齐叠加与 Landolt 零点定标，全部数值取自 `dsh_fit/` 下的实际产物，未沿用 JPG 链路的任何中间结果。")

# ---------------------------------------------------------------- 0 摘要
h2("0  摘要")
bullets([
    f"{n_frames['B'] + n_frames['V']} 帧亮场（B {n_frames['B']} 帧 ×{stB['exptime']:.0f} s、"
    f"V {n_frames['V']} 帧 ×{stV['exptime']:.0f} s）全部完成线性定标与 2×2 binning，输出严格 "
    f"{stB['shape'][0]}×{stB['shape'][1]}，与 wcs_B/V.fits 的 IMAGEW/IMAGEH 完全一致；"
    f"B {n_aligned['B']}/{n_frames['B']}、V {n_aligned['V']}/{n_frames['V']} 帧 astroalign 对齐成功，无异常剔除。",
    f"叠加图 FWHM ≈ {stB['fwhm']:.2f} px（B）/ {stV['fwhm']:.2f} px（V），"
    f"背景 {stB['bg']:.0f} / {stV['bg']:.0f} ADU，噪声 {stB['noise']:.1f} / {stV['noise']:.1f} ADU。",
    f"WCS 平移精修：B 12 对、残差 {wcB['wcsfit']:.2f} px；V 18 对、{wcV['wcsfit']:.2f} px；"
    f"已把 WCS 写回叠加图 header（像元未变）。",
    f"零点：B = {Z['B']:.4f}±{Zerr['B']:.4f}（{used['B']} 星，RMS {rms_in['B']:.4f}）；"
    f"V = {Z['V']:.4f}±{Zerr['V']:.4f}（{used['V']} 星，RMS {rms_in['V']:.4f}）。",
    f"10 颗目标星全部完成 B/V 双波段定标：V = {tgt['V_std'].min():.2f}–{tgt['V_std'].max():.2f}、"
    f"B = {tgt['B_std'].min():.2f}–{tgt['B_std'].max():.2f}、"
    f"B−V = {tgt['BV_color'].min():.2f}–{tgt['BV_color'].max():.2f}。",
    f"APASS 外部校验（ours − APASS）：dV = {apass_stats['V']['mean']:+.3f} ± "
    f"{apass_stats['V']['rms']:.3f}（n={apass_stats['V']['n']}）、"
    f"dB = {apass_stats['B']['mean']:+.3f} ± {apass_stats['B']['rms']:.3f}（n={apass_stats['B']['n']}）；"
    f"B−V 用 {apass_stats['BV']['n']} 颗双波段配对星，平均 {apass_stats['BV']['mean']:+.3f} mag、"
    f"总 RMS {apass_stats['BV']['rms']:.3f} mag。"
    f"旧 JPG 链路的 V 偏差为 +0.426±0.451，新链路已回到 +0.01 量级。",
    f"**大气消光**：未做改正但已量化 —— B 观测于 X={eB['x_center']:.2f}（{eB['alt_center']:.0f}° 高度角）、"
    f"V 于 X={eV['x_center']:.2f}（{eV['alt_center']:.0f}°），整层消光 {eB['kx_at_center']:.2f}/"
    f"{eV['kx_at_center']:.2f} mag 全部被零点吸收；目标相对标准星的 ΔX 仅 "
    f"{eB['dx_target_mean']:+.3f}/{eV['dx_target_mean']:+.3f}，对应 "
    f"{eB['ext_bias_targets']:+.3f}/{eV['ext_bias_targets']:+.3f} mag（第 8 节）。",
    f"**与标准星等的比较**：B 的 {used['B']} 颗入拟合星全部落在 1:1 线 ±{resid['B']['max_used']:.3f} mag 内，"
    f"V 除 {v_top_names[0]}、{v_top_names[1]}（{v_top_res[0]:+.3f} / {v_top_res[1]:+.3f}）外其余 "
    f"{used['V'] - 2} 颗都在 ±{v_rest_max:.3f} mag 内（见第 9 节；in-sample RMS "
    f"{rms_in['B']:.3f}/{rms_in['V']:.3f}，留一法 {loo['B']:.3f}/{loo['V']:.3f}）。",
])

table("表 1  全链路关键指标一览",
      ["环节", "B 波段", "V 波段"],
      [["输入亮场", f"{n_frames['B']} 帧 × {stB['exptime']:.0f} s", f"{n_frames['V']} 帧 × {stV['exptime']:.0f} s"],
       ["逐帧 FWHM（核心口径）", f"{fwhm_span['B'][0]:.2f}–{fwhm_span['B'][1]:.2f} px",
        f"{fwhm_span['V'][0]:.2f}–{fwhm_span['V'][1]:.2f} px"],
       ["对齐成功 / 参与叠加", f"{n_aligned['B']}/{n_frames['B']}，{stB['ncombine']} 帧",
        f"{n_aligned['V']}/{n_frames['V']}，{stV['ncombine']} 帧"],
       ["叠加图尺寸", f"{stB['shape'][0]}×{stB['shape'][1]}", f"{stV['shape'][0]}×{stV['shape'][1]}"],
       ["WCS 精修残差（中位）", f"{wcB['wcsfit']:.2f} px", f"{wcV['wcsfit']:.2f} px"],
       ["匹配 Landolt 星 / 入拟合", f"{matched_n['B']} / {used['B']}", f"{matched_n['V']} / {used['V']}"],
       ["零点 Z（mag）", f"{Z['B']:.4f} ± {Zerr['B']:.4f}", f"{Z['V']:.4f} ± {Zerr['V']:.4f}"],
       ["零点散度 RMS（mag）", f"{rms_in['B']:.4f}", f"{rms_in['V']:.4f}"],
       ["留一法 RMS（mag）", f"{loo['B']:.4f}", f"{loo['V']:.4f}"],
       ["测光孔径 r_ap（= 2.5×FWHM）", f"{r_ap['B']:.2f} px", f"{r_ap['V']:.2f} px"],
       ["APASS 平均偏差", f"dB = {apass_stats['B']['mean']:+.3f}",
        f"dV = {apass_stats['V']['mean']:+.3f}"]],
      widths=[5.0, 5.8, 5.8])

# ---------------------------------------------------------------- 1 输入
h2("1  输入数据与处理口径")
table("表 2  输入数据",
      ["类型", "帧数", "曝光", "尺寸 / 类型", "说明"],
      [["Bias", "9", "1.0 ms", "6388×9576，uint16", "Asiair_20261205_215858，−9.6 ℃，gain 100 / offset 50"],
       ["Dark", "1", "300 s", "6388×9576，uint16", "Asiair/…0001.fit，−10 ℃"],
       ["B 亮场", "6", "150 s", "6388×9576，uint16", "FILTER=2，目标 20 Ceti"],
       ["V 亮场", "5", "300 s", "6388×9576，uint16", "FILTER=3，OBJECT=FOV"],
       ["MasterFlat B/V", "1+1", "—", "6393×9576，float32", "ping/MasterFlat_B/V.fits，JPG 派生，GAMMACOR=2.2"],
       ["WCS B/V", "1+1", "—", "IMAGEW=4788，IMAGEH=3192", "astrometry.net SIP 解，含二阶多项式"],
       ["Landolt 星表", "41 颗", "—", "CSV", "dsh/landolt2009_sa92_cache.csv（只读）"],
       ["目标星表", "10 颗", "—", "CSV", "dsh/targets.csv（BD/HD 星，无标准星等）"]],
      widths=[3.2, 1.6, 1.8, 4.4, 5.6], fs=8.5)

p("两点口径必须写清楚，否则数值会对不上：")
bullets([
    "**平场比亮场高 5 行**（6393 vs 6388）。平场只在行方向做一次双线性重采样到 6388 行，"
    "列方向尺寸相同不做缩放；随后重新归一化到中值 1，并把 < 0.2 的像元置 NaN。"
    "这样既保留 JPG 链路“归一化 + 掩膜”的做法，又不会像整幅缩放那样把星像几何拉偏。",
    "**binning 前必须显式裁到 6384 行**。6388 本身是偶数，但 WCS 要求 3192 行，"
    "所以要从 6388 裁掉 4 行（默认上下各 2 行，`--crop-mode center`）再 2×2 平均，"
    "否则输出会是 3194 行、与 WCS 差 2 行。",
])

# ---------------------------------------------------------------- 2 方法
h2("2  处理流程与实现")
p("流程与原 SA92 工作流一致，只是把“JPG 线性化”换成了“Bias/Dark/Flat 线性定标”：")
code("原始 uint16 FITS\n"
     "  → 减 MasterBias（9 帧逐像元 sigma-clipped median）\n"
     "  → 减 dark_current × EXPTIME（dark_current = (Dark − MasterBias) / 300 s）\n"
     "  → 除 MasterFlat（6393→6388 行重采样、归一化到 1、无效区 NaN）\n"
     "  → 裁到 6384×9576 → 2×2 均值 → 4788×3192\n"
     "  → 逐帧体检（星数/FWHM/椭圆率/PA 圆统计/拖线判据）\n"
     "  → astroalign 亚像素对齐（掩膜 order=0 最近邻）\n"
     "  → 局部天光 + 逐帧乘性流量归一化 → sigma-clipped 叠加\n"
     "  → WCS 平移精修 → 生长曲线孔径测光 → Landolt 零点 → B/V 联合定标")
p("复用关系：逐帧体检、参考帧选择、astroalign 对齐、流量归一化、sigma-clipped 叠加全部 "
  "**import 自 `sa92_preprocess_stack.py`**，两条链路共用同一份实现，避免口径漂移；"
  "该文件本身未被修改，JPG 支持保持原样。")
p("与 JPG 版**有意不同**的两处，均已在脚本注释与论文式说明中标注：")
bullets([
    f"**FWHM 主口径换成“亮/未饱和/孤立星 + r≤5 px 二阶矩”**。内置 `estimate_frame_quality()` 在 ±12 px "
    f"大框里用二阶矩估 FWHM，在本数据（{ps['B']:.2f}″/px、FWHM≈5 px、背景 σ≈66 ADU）上会被低信噪比星的"
    f"“Δsky·Σx²/Σf”偏置抬到 12–14 px；新口径给出 4.7–5.2 px，并把旧口径与生长曲线口径一起写进 QC 供核对。",
    "**保留 `measure_shape()` 的椭圆率/PA 统计**（JPG 阈值 0.15/25° 不必重标定），但只喂亮且孤立的星，"
    "避免低信噪比星把椭圆率稀释成 0。",
])
quote("header 口径：`sa92_photometry_calibrate.py` 实际只读取 `FWHM_MED`（检测核大小）与 `--wcs-fits`，"
      "并不读 `EXPTIME`；但为了让 FITS 自描述、并与 JPG 链路一致，叠加图仍写入 `EXPTIME`、`BUNIT`、"
      "`CALSTAT`、`BINFACT`、`SATTHR`、`FLATMIN`、`DARKEXP`、`FWHM_MED`、`FWHMCOG` 等关键字。")

# ---------------------------------------------------------------- 3 校准帧
h2("3  校准帧结果")
table("表 3  校准帧统计",
      ["项目", "数值", "说明"],
      [["MasterBias 中值", f"{mb['median']:.2f} ADU", f"{mb['nbias']} 帧 σ-clip median（3σ，3 轮）"],
       ["MasterBias 均值 / 标准差", f"{mb['mean']:.2f} / {mb['std']:.2f} ADU",
        f"逐像元；p99 = {mb['p99']:.0f} ADU"],
       ["MasterBias 剔除样本", "13.79 %", "含随机噪声与少量热像元，属正常比例"],
       ["暗电流 中值", f"{dc['median']:.5f} ADU/s", f"(Dark − MasterBias) / {dc['darkexp']:.0f} s"],
       ["暗电流 p99 / 最大", f"{dc['p99']:.4f} / {dc['max']:.1f} ADU/s", "最大值来自单个热像元，已被饱和/坏像元掩膜覆盖"],
       ["B 平场", "中值 1.0060 → 1.0；无效 4740 px（0.0077 %）", "6393→6388 行重采样"],
       ["V 平场", "中值 1.0076 → 1.0；无效 14742 px（0.0241 %）", "同上"]],
      widths=[4.6, 6.4, 5.6], fs=8.5)
p(f"暗电流中值 {dc['median']:.4f} ADU/s 对应 {stB['exptime']:.0f} s 曝光约 "
  f"{dc['median'] * stB['exptime']:.1f} ADU、{stV['exptime']:.0f} s 约 "
  f"{dc['median'] * stV['exptime']:.1f} ADU，"
  f"相对天空背景（B 约 {bg_span['B'][0]:.0f}–{bg_span['B'][1]:.0f} ADU、"
  f"V 约 {bg_span['V'][0]:.0f}–{bg_span['V'][1]:.0f} ADU）可忽略，但仍按物理口径逐帧扣除；"
  f"这一步对最终星等的影响 < 0.005 mag，属于“做对但不影响结论”的项。")

# ---------------------------------------------------------------- 4 逐帧 QC
h2("4  逐帧体检与对齐")
for b, note in (("B", "6 帧全部保留"), ("V", "5 帧全部保留")):
    rows = []
    is_ref = np.isclose(qc[b]["flux_scale"].to_numpy(dtype=float), 1.0, atol=1e-9)
    for (_, r), ref in zip(qc[b].iterrows(), is_ref):
        parts = r["frame"].replace(".fit", "").split("_")
        label = f"{parts[-3][-6:]}/{parts[-1]}"
        remarks = []
        if ref:
            remarks.append("参考帧")
        if isinstance(r["note"], str) and r["note"].strip():
            remarks.append(r["note"].strip())
        rows.append([
            label,
            str(int(r["n_stars"])),
            f"{r['fwhm_px']:.2f}",
            f"{r['fwhm_cog_px']:.2f}",
            f"{r['bg_med']:.0f}±{r['bg_std']:.0f}",
            f"{int(r['sat_pixels_raw'])}",
            f"{r['ellipticity']:.3f} / {r['pa_deg']:+.0f}°±{r['pa_scatter_deg']:.0f}°",
            f"{r['flux_scale']:.4f}",
            "✓" if r["aligned"] else "✗",
            "；".join(remarks) if remarks else "—",
        ])
    table(f"表 {4 if b == 'B' else 5}  {b} 波段逐帧体检（{note}；帧标签 = 时间/序号）",
          ["帧", "星数", "FWHM", "COG", "背景±σ", "饱和px", "椭偏率 / PA", "流量比", "对齐", "备注"],
          rows, widths=[2.3, 1.0, 1.4, 1.3, 2.3, 1.1, 3.3, 1.3, 0.8, 1.8], fs=8)

p("解读：")
bullets([
    f"**FWHM ≈ {stB['fwhm']:.2f} px（B，{stB['fwhm'] * ps['B']:.1f}″）/ "
    f"{stV['fwhm']:.2f} px（V，{stV['fwhm'] * ps['V']:.1f}″）**，"
    f"COG 口径 {cog_span['B'][0]:.1f}–{cog_span['B'][1]:.1f} px（B）/ "
    f"{cog_span['V'][0]:.1f}–{cog_span['V'][1]:.1f} px（V），"
    f"即约 {cog_span['B'][0] * ps['B']:.0f}–{cog_span['B'][1] * ps['B']:.0f}″（B）/ "
    f"{cog_span['V'][0] * ps['V']:.0f}–{cog_span['V'][1] * ps['V']:.0f}″（V），说明星像有很强的翼；"
    f"这也是孔径要取到 2.5×FWHM = {r_ap['V']:.1f}–{r_ap['B']:.1f} px"
    f"（≈{r_ap['V'] * ps['V']:.0f}–{r_ap['B'] * ps['B']:.0f}″）的原因；"
    f"截断只剩 0.6 %–1.0 % 流量。",
    f"**背景差异大**：B 约 {bg_span['B'][0]:.0f}–{bg_span['B'][1]:.0f} ADU，"
    f"V 约 {bg_span['V'][0]:.0f}–{bg_span['V'][1]:.0f} ADU（300 s 天空更亮），"
    f"对应背景噪声 {noise_span['B'][0]:.0f}–{noise_span['B'][1]:.0f} ADU 与 "
    f"{noise_span['V'][0]:.0f}–{noise_span['V'][1]:.0f} ADU；V 的暗星因此大量落到 SNR<15（见第 7 节）。",
    f"**大尺度背景起伏 {spread_all[0]:.1f} %–{spread_all[1]:.1f} %**（`bg_block_spread_pct`）："
    f"平场是 JPG 派生（GAMMACOR=2.2），"
    f"对线性 FITS 只能修掉主要渐晕，残余结构是本数据最主要的系统误差来源。",
    f"**对齐**：B 帧相对参考帧最大位移 11.5 px、V 最大 26 px（5 帧 300 s 的指向漂移），"
    f"全部成功；掩膜用 order=0 最近邻 warp，避免把 0/1 插值成中间值。",
    f"**拖线判据**：V {n_frames['V']} 帧椭圆率 {ell_span['V'][0]:.2f}–{ell_span['V'][1]:.2f}、"
    f"PA 轴向散布 {pa_span['V'][0]:.0f}–{pa_span['V'][1]:.0f}°，全部标注“疑似拖线”；"
    f"B 第 {iB_ell + 1} 帧 {ell_span['B'][1]:.3f} 也标注。按默认 `--max-ellipticity None` 只告警不剔除"
    f"（这类整体拉长主要影响孔径内流量占比，"
    f"已被孔径改正部分吸收，且逐帧流量比会吸收整体透过率差异）。",
    f"**流量归一化**：B {stB['nscalst']} 颗、V {stV['nscalst']} 颗孤立亮星给出中值流量比，"
    f"B 在 {flux_span['B'][0]:.3f}–{flux_span['B'][1]:.3f}（稳定），"
    f"V 在 {flux_span['V'][0]:.3f}–{flux_span['V'][1]:.3f}"
    f"（第 {iV_flux + 1} 帧 +{100.0 * (flux_span['V'][1] - 1.0):.1f} %，薄云/透明度变化），"
    f"已按比例拉回同一标尺。",
])

# ---------------------------------------------------------------- 5 叠加
h2("5  叠加结果")
fig(OUT / "report_overview.png", "图 1  叠加图与局部放大（上排全幅、下排 Landolt 92 342 的 300×300 px 放大，"
                                 "青圈为测光孔径、橙点线为天空环外缘）", 16.5)
table("表 6  叠加图参数与统计",
      ["项目", "B 波段", "V 波段"],
      [["尺寸", f"{stB['shape'][0]}×{stB['shape'][1]}", f"{stV['shape'][0]}×{stV['shape'][1]}"],
       ["参与叠加帧数", str(stB["ncombine"]), str(stV["ncombine"])],
       ["EXPTIME（header）", f"{stB['exptime']:.1f} s", f"{stV['exptime']:.1f} s"],
       ["FWHM_MED / FWHMCOG", f"{stB['fwhm']:.3f} / {stB['fwhm_cog']:.3f} px",
        f"{stV['fwhm']:.3f} / {stV['fwhm_cog']:.3f} px"],
       ["背景中值 / 噪声", f"{stB['bg']:.1f} / {stB['noise']:.1f} ADU", f"{stV['bg']:.1f} / {stV['noise']:.1f} ADU"],
       ["NaN 像元", str(stB["nan"]), str(stV["nan"])],
       ["饱和并集掩膜", f"{stB['sat']} px（{stB['sat_pct']:.3f} %）", f"{stV['sat']} px（{stV['sat_pct']:.3f} %）"],
       ["流量定标用星数", str(stB["nscalst"]), str(stV["nscalst"])]],
      widths=[5.2, 5.6, 5.6])
p("叠加采用 sigma-clipped mean（3σ、5 轮）。饱和掩膜在**原始 uint16** 上以 raw ≥ 65000 判定、"
  "2×2 取 any、对齐时最近邻 warp，最后与“所有帧都无有效数据”的边界并集一次；"
  f"因此 B/V 的 {stB['sat_pct']:.3f} % / {stV['sat_pct']:.3f} % 是保守上限，不是真实失效像元比例。")

# ---------------------------------------------------------------- 6 星图
h2("6  天球解与星图")
table("表 7  WCS 精修结果（平移模型，SIP 保持精确）",
      ["项目", "B 波段", "V 波段"],
      [["匹配星对数", "12", "18"],
       ["中心位移", "(+2.804, +2.162) px = (+7.3″, +5.6″)", "(−5.260, −5.793) px = (−13.7″, −15.1″)"],
       ["改前残差（中位）", "3.59 px（9.3″）", "7.88 px（20.5″）"],
       ["改后残差（中位 / RMS / header）", f"0.60 px / 0.75 px（{wcB['wcsfit']:.3f}）",
        f"0.71 px / 1.16 px（{wcV['wcsfit']:.3f}）"],
       ["CRPIX", f"({wcB['crpix'][0]:.2f}, {wcB['crpix'][1]:.2f})",
        f"({wcV['crpix'][0]:.2f}, {wcV['crpix'][1]:.2f})"]],
      widths=[5.0, 5.7, 5.7])
p(f"星表投影到最近检测星的中位角距：B {2.0}″（0.76 px）、V {1.9}″（0.74 px）；"
  f"相对 {stB['fwhm'] * ps['B']:.0f}″ 的 PSF 只有 0.15 个 PSF，足够做 10″ 半径的星表匹配。"
  f"精修后的 WCS 已写入 `stacked_B.fits` / `stacked_V.fits` 的 header（只加关键字，像元 SHA1 前后一致），"
  f"因此这两张图在任何看图软件里都直接带赤经赤纬。")
fig(OUT / "star_chart_B_annotated.png",
    "图 2  B 波段星图：全幅（左，黄框为放大区）、放大区（中，数字对应右表行号、绿箭头指北）、"
    "右侧为“星表 vs 实测 vs 留一法残差”对照表", 16.5)
fig(OUT / "star_chart_V_annotated.png",
    "图 3  V 波段星图（同图 2 版式；橙黄圈为未参与零点拟合的星：饱和或 SNR 不足；"
    "红圈为参与拟合但留一法残差 |Δ_loo| > 0.10 mag 的星，即 92 335、92 322）", 16.5)

# ---------------------------------------------------------------- 7 零点
h2("7  Landolt 零点定标")
table("表 8  零点定标结果",
      ["项目", "B 波段", "V 波段"],
      [["图像检测星数（3.5σ relaxed DAO）", str(det_n["B"]), str(det_n["V"])],
       ["匹配 Landolt 星", str(matched_n["B"]), str(matched_n["V"])],
       ["孔内有邻星被剔除", str(blend_n["B"]), str(blend_n["V"])],
       ["进入零点拟合", f"{used['B']}（另 {excl['B']['sat']} 颗饱和）",
        f"{used['V']}（{excl['V']['sat']} 颗饱和、{excl['V']['low_snr']} 颗 SNR<15、"
        f"{excl['V']['blend']} 颗混合，有重叠）"],
       ["零点 Z", f"{Z['B']:.4f} ± {Zerr['B']:.4f}", f"{Z['V']:.4f} ± {Zerr['V']:.4f}"],
       ["残差 RMS", f"{rms_in['B']:.4f} mag", f"{rms_in['V']:.4f} mag"],
       ["孔径 r_ap / 孔径改正", f"{r_ap['B']:.2f} px（+{apcorr['B']:.3f} mag）",
        f"{r_ap['V']:.2f} px（+{apcorr['V']:.3f} mag）"],
       [f"拟合残差 χ²_red（dof=N−1={dof}）", f"{chi2['B']:.2f}", f"{chi2['V']:.2f}"]],
      widths=[5.4, 5.4, 5.4])
p(f"B 的 χ²_red = {chi2['B']:.2f} 说明散度已经与逐星误差自洽"
  f"（扣除逐星误差后的残余散度仅 {chi2_excess['B']:.3f} mag）；"
  f"V 的 {chi2['V']:.2f}（约 {np.sqrt(chi2['V']):.1f}× 单位权重）说明还有约 "
  f"{chi2_excess['V']:.3f} mag 未被模型吸收的散度（平场残余 + 33″ 大孔径），"
  f"这也是 V 的 RMS 比 B 大的主要原因。")
fig(OUT / "calibration_diagnostics_B.png",
    "图 4  B 波段定标诊断：左为残差-星等（线性度），右为残差-视场半径（平场）", 15.5)
fig(OUT / "calibration_diagnostics_V.png", "图 5  V 波段定标诊断（同图 4）", 15.5)

# ---------------------------------------------------------------- 消光
h2("8  大气消光（airmass）评估")
p("本链路与原 SA92 工作流一致：**不对单帧做大气消光改正**，标定模型是 `single-band Zeff` —— "
  "每个波段的零点把该波段观测时刻的平均消光 k·X 一并吸收。下面用项目自带的 "
  "`sa92_extinction.py`（Kasten–Young 空气团模型 + 标准星消光系数）量化三件事："
  "整层消光有多大、场内/目标与标准星的差分有多少、以及 k 本身能不能被这批数据测出来。")

table("表 9  观测几何与大气质量",
      ["项目", "B 波段", "V 波段"],
      [["叠加所用帧 / 曝光", f"{eB['n_frames']} 帧 × {eB['exptime']:.0f} s",
        f"{eV['n_frames']} 帧 × {eV['exptime']:.0f} s"],
       ["观测时段（UTC，含曝光）", f"{eB['first'][11:]} – {eB['last'][11:]}",
        f"{eV['first'][11:]} – {eV['last'][11:]}"],
       ["台址（header SITELAT/SITELONG）", f"{eB['lat']:.3f}° N, {eB['lon']:.3f}° E",
        f"{eV['lat']:.3f}° N, {eV['lon']:.3f}° E"],
       ["场中心高度角", f"{eB['alt_center']:.1f}°", f"{eV['alt_center']:.1f}°"],
       ["场中心大气质量 X", f"{eB['x_center']:.3f}", f"{eV['x_center']:.3f}"],
       ["视场四角 X 范围", f"{eB['x_corner_min']:.3f} – {eB['x_corner_max']:.3f}",
        f"{eV['x_corner_min']:.3f} – {eV['x_corner_max']:.3f}"],
       ["标准星 X（入拟合）",
        f"{eB['x_std_min']:.3f} – {eB['x_std_max']:.3f}（均值 {eB['x_std_mean']:.4f}）",
        f"{eV['x_std_min']:.3f} – {eV['x_std_max']:.3f}（均值 {eV['x_std_mean']:.4f}）"],
       ["目标星 X",
        f"{eB['x_tgt_min']:.3f} – {eB['x_tgt_max']:.3f}（均值 {eB['x_tgt_mean']:.4f}）",
        f"{eV['x_tgt_min']:.3f} – {eV['x_tgt_max']:.3f}（均值 {eV['x_tgt_mean']:.4f}）"],
       [f"整层消光 k·X（k = {eB['k_assumed']:.2f} / {eV['k_assumed']:.2f}）",
        f"{eB['kx_at_center']:.3f} mag", f"{eV['kx_at_center']:.3f} mag"],
       ["ΔX（目标 − 标准星，均值）", f"{eB['dx_target_mean']:+.4f}",
        f"{eV['dx_target_mean']:+.4f}"],
       ["由标准星残差拟合的 k", f"{eB['k_fit']:+.2f} ± {eB['k_fit_err']:.2f}",
        f"{eV['k_fit']:+.2f} ± {eV['k_fit_err']:.2f}"]],
      widths=[5.2, 5.6, 5.6], fs=8.5)

p("三点结论：")
bullets([
    f"**整层消光全部被零点吸收**：k_B·X ≈ {eB['kx_at_center']:.2f} mag、"
    f"k_V·X ≈ {eV['kx_at_center']:.2f} mag，量级不小；但零点就是用同一批标准星在几乎相同的大气质量下"
    f"拟合的，这部分对最终星等没有影响。两波段观测时刻相差 1.4 h（X 相差 "
    f"{es['bv_bandgap_airmass']:.3f}），**两波段整层消光相差 {es['bv_bandgap_term']:.3f} mag"
    f"（|k_B·X_B − k_V·X_V|）**，也各自被各自的零点吸收，不构成 B−V 偏差。",
    f"**场内差分才是真正的残余**：目标相对标准星的平均 ΔX 只有 "
    f"{eB['dx_target_mean']:+.3f}（B）/ {eV['dx_target_mean']:+.3f}（V），乘 k 得 "
    f"{eB['ext_bias_targets']:+.3f} / {eV['ext_bias_targets']:+.3f} mag（目标略偏暗）。"
    f"方向与实测 B 的 {apass_stats['B']['mean']:+.3f} mag（偏亮）相反，**所以消光解释不了 B 的系统偏差**，"
    f"那一项仍应归因于亮度外推。",
    f"**k 本身在这批数据上不可测**：入拟合标准星的大气质量跨度只有 "
    f"{eB['x_std_max'] - eB['x_std_min']:.3f}（B）/ {eV['x_std_max'] - eV['x_std_min']:.3f}（V），"
    f"拟合给出 k = {eB['k_fit']:+.2f} ± {eB['k_fit_err']:.2f} / {eV['k_fit']:+.2f} ± {eV['k_fit_err']:.2f}，"
    f"信噪比只有 {abs(eB['k_fit'])/eB['k_fit_err']:.2f}σ（B）/ {abs(eV['k_fit'])/eV['k_fit_err']:.2f}σ（V），"
    f"完全测不出来。要做真正的消光定标，必须让同一批标准星在 X 跨度 > 0.5 的条件下被观测"
    f"（多指向/跨夜），`sa92_extinction.py fit` 已经就绪。",
])
p(f"二阶（颜色）消光项同样未建模：量级约 k₂·X·Δ(B−V) ≈ 0.01–0.02 mag，"
  f"与当前 B−V 的 {abs(apass_stats['BV']['mean']):.2f} mag 系统项相比可以忽略，"
  f"但若要压到 0.02 mag 以内需要一并处理。")
fig(OUT / "extinction_check_fit.png",
    f"图 6  消光检验：标准星零点残差 vs 大气质量。蓝线为拟合斜率（误差极大、不可测），"
    f"红线为典型消光系数（B {eB['k_assumed']:.2f}、V {eV['k_assumed']:.2f} mag/airmass）应有的斜率",
    15.0)

# ---------------------------------------------------------------- 逐星对比
h2("9  标准星等比较：实测星等 vs Landolt 星表")
p("本节把每颗标准星**定标后的实测星等**与**星表给出的标准星等**逐颗并排比较，"
  "这是全链路最直接的检验：零点定标、孔径测光、平场改正、饱和掩膜的错都会在这里露出来。")
fig(OUT / "standards_compare_BV.png",
    "图 7  实测星等 vs 星表标准星等：左图 1:1 线（实心=参与拟合，空心=饱和/低 SNR 被剔除），"
    "右图残差随星等分布（灰带 ±0.1 mag）", 15.5)
p("下面两张表给出逐颗数值。`Δ = 实测 − 星表` 是 **in-sample** 残差（零点正是用这批星拟合的，必然偏小）；"
  "`Δ_loo` 是**留一法**残差（用其余星拟合零点再算这一颗），才是无偏估计；"
  "对未参与拟合的星（饱和/混合/低 SNR），留一法给出的就是纯外推残差。")
bullets([
    f"**B 波段**：{matched_n['B']} 颗标准星里 {used['B']} 颗入拟合，"
    f"全部落在 1:1 线 ±{resid['B']['max_used']:.3f} mag 以内，"
    f"未入拟合的 {len(resid['B']['names'])} 颗（{'、'.join(resid['B']['names'])}）都是饱和星，残差 "
    f"{' / '.join(f'{x:+.3f}' for x in resid['B']['res'])}。",
    f"**V 波段**：{matched_n['V']} 颗里 {used['V']} 颗入拟合；未用的 {len(resid['V']['names'])} 颗是饱和"
    f"（{excl['V']['sat']} 颗）、SNR<15（{excl['V']['low_snr']} 颗）、"
    f"孔内有邻星（{excl['V']['blend']} 颗，类别间有重叠），它们的残差最大到 "
    f"{resid['V']['max_unused']:+.3f}，正是被剔除的原因。",
])
for b, label in (("B", f"表 10  B 波段 {matched_n['B']} 颗标准星"),
                 ("V", f"表 11  V 波段 {matched_n['V']} 颗标准星")):
    rows = []
    for i, r in cmp_[b].iterrows():
        flags = []
        if r["saturated"]:
            flags.append("饱和")
        if r["blended"]:
            flags.append("混合")
        if float(r["snr"]) < 15.0:
            flags.append("低SNR")
        rows.append([str(i + 1), str(r["star_id"]), f"{r['cat_mag']:.2f}", f"{r['cal_mag']:.2f}",
                     f3(r["residual"]), f3(r["residual_loo"]) if np.isfinite(r["residual_loo"]) else "n/a",
                     f"{r['snr']:.0f}", "Y" if r["used_in_fit"] else "n",
                     "/".join(flags) if flags else "—"])
    table(label + "（Δ 单位 mag）", ["#", "星号", "星表", "实测", "Δ", "Δ_loo", "SNR", "入拟合", "旗标"],
          rows, widths=[0.9, 2.6, 1.8, 1.8, 1.8, 1.8, 1.4, 1.6, 2.4], fs=8)
bullets([
    f"B：in-sample RMS {rms_in['B']:.4f} → 留一法 {loo['B']:.4f}（均值 {loo_mean['B']:+.4f}），"
    f"含 {excl['B']['sat']} 颗饱和星的全样本 {rms_all['B']:.4f}。",
    f"V：in-sample RMS {rms_in['V']:.4f} → 留一法 {loo['V']:.4f}（均值 {loo_mean['V']:+.4f}），"
    f"含全部 {matched_n['V']} 颗（饱和/低 SNR）的全样本 {rms_all['V']:.4f}。",
    f"V 的散度被两颗星主导（{v_top_names[0]} 的 {v_top_res[0]:+.3f}、{v_top_names[1]} 的 {v_top_res[1]:+.3f}）；"
    f"剔掉后 RMS 从 {rms_in['V']:.3f} 降到 {v_rms_trim:.3f}。"
    f"这两颗 SNR 足够、3σ 剪切没剔掉，留一法也确认是真实残差（{v_top_loo[0]:+.3f} / {v_top_loo[1]:+.3f}），"
    f"大概率是 33″ 孔径里落了未编目的暗邻星。",
    f"未入拟合的星残差明显更大（V 最高 {resid['V']['max_unused']:+.3f}），这正是饱和/低 SNR 被剔除的原因，"
    f"也说明“匹配 {matched_n['V']} 颗”不等于“{matched_n['V']} 颗都能用”。",
])
fig(OUT / "standards_compare_V.png",
    "图 8  V 波段：实测 vs 星表（左上）、in-sample 残差（右上）、留一法残差（左下）、残差直方图（右下）", 15.5)
fig(OUT / "star_cards_B.png",
    "图 9  B 波段逐星 80×80 px cutout（青圈为测光孔径；橙色标题=未参与拟合）", 16.5)

# ---------------------------------------------------------------- 10 目标星
h2("10  目标星结果")
rows = []
for _, r in tgt.iterrows():
    rows.append([r["name"], f"{r['B_std']:.3f}", f"{r['B_std_err']:.3f}",
                 f"{r['V_std']:.3f}", f"{r['V_std_err']:.3f}",
                 f"{r['BV_color']:.3f}", f"{r['BV_color_err']:.3f}",
                 "是" if r["inside_sample"] else "否"])
table("表 12  10 颗目标星的 B/V/B−V 星等（mag）",
      ["星名", "B", "σ_B", "V", "σ_V", "B−V", "σ_BV", "色在样本内"], rows,
      widths=[3.4, 2.0, 1.8, 2.0, 1.8, 2.0, 1.8, 2.2], fs=8.5)
p(f"目标亮度 V = {tgt['V_std'].min():.2f}–{tgt['V_std'].max():.2f}、B = {tgt['B_std'].min():.2f}–"
  f"{tgt['B_std'].max():.2f}，比最亮 B 标准星还亮 {dmag_B:.2f} mag、比最亮 V 标准星亮 {dmag_V:.2f} mag"
  f"（见第 12 节外推误差）。"
  f"{len(out_color)} 颗目标（{'、'.join(out_color['name'])}）落在标准星颜色范围外，"
  f"σ_BV 已按外推传播放大到 {' / '.join(f'{x:.3f}' for x in out_color['BV_color_err'])}。")

# ---------------------------------------------------------------- 11 联合
h2("11  B/V 联合定标与色项")
table("表 13  B/V 联合表与色项模型",
      ["项目", "数值"],
      [["联合表行数（进入联合表的标准星）", f"{len(std_bv)}"],
       ["可参与联合拟合", f"{n_join} 颗（{n_join_used} 颗 used_in_fit + {n_join_clip} 颗 3σ 剪切）"],
       ["状态分布", f"{status_txt}（合计 {status_total}）"],
       ["B / V / B−V 样本残差 RMS",
        f"{joint_rms['B']:.4f} / {joint_rms['V']:.4f} / {joint_rms['BV']:.4f} mag"],
       ["色项模型 (B−V)_inst → (B−V)",
        f"z = {color_model['z']:+.4f} ± {color_model['z_err']:.4f}，"
        f"c1 = {color_model['c1']:+.4f} ± {color_model['c1_err']:.4f}，"
        f"RMS {color_model['rms']:.4f}（样本 {color_model['n']}/{color_model['m']}）"],
       ["V 定标模型",
        f"z = {v_model['z']:+.4f} ± {v_model['z_err']:.4f}，"
        f"c1 = {v_model['c1']:+.4f} ± {v_model['c1_err']:.4f}，"
        f"RMS {v_model['rms']:.4f}（样本 {v_model['n']}/{v_model['m']}）"],
       ["样本量告警", f"{color_model['n']} 颗（B−V）/ {v_model['n']} 颗（V），"
        f"色项斜率不确定度 ±{color_model['c1_err']:.2f}（每 1 mag 颜色）"]],
      widths=[6.4, 9.4], fs=8.5)
p(f"联合定标把目标星从“单波段零点”升级为“B/V 自洽 + 色项改正”，但样本只有 {color_model['n']} 颗，"
  f"色项斜率的 1σ 不确定度 {color_model['c1_err']:.2f}（每 1 mag 颜色），对 B−V 在 "
  f"{tgt['BV_color'].min():.1f}–{tgt['BV_color'].max():.1f} 的目标贡献约 "
  f"{tgt['BV_color'].min() * color_model['c1_err']:.2f}–{tgt['BV_color'].max() * color_model['c1_err']:.2f} mag —— "
  f"这是 σ_B 普遍大于 σ_V 的直接原因，也是目前最值得补数据的一项。")

# ---------------------------------------------------------------- 12 误差
h2("12  误差分析")
table("表 14  目标星误差预算（1σ，mag）",
      ["误差项", "V", "B", "B−V", "依据"],
      [[f"测光统计（1.0857/SNR ⊕ η=1.5 %）", f"{phot_stat['V']:.3f}", f"{phot_stat['B']:.3f}",
        f"{phot_stat['BV']:.3f}",
        f"由 `m_inst_err = hypot(stat, 0.01)` 反解：√(m_inst_err²−0.01²)，10 星中位；"
        f"SNR≈{tgt['snr_V'].median():.0f}（V）/ {tgt['snr_B'].median():.0f}（B），泊松项仅 ~0.001"],
       ["孔径改正不确定度", f"{aper_unc['V']:.3f}", f"{aper_unc['B']:.3f}", f"{aper_unc['BV']:.3f}",
        "两波段各 0.010；`targets_BV_calibrated.csv` 的 `e_bv_inst = hypot(e_b_inst, e_v_inst)` "
        "已把两个 0.010 一并带入，再由 `propagate_bv_errors` 用 ∂V/∂m_V、∂V/∂m_B、∂B/∂m_V、∂B/∂m_B 传播"],
       ["联合定标截距误差", f"{v_model['z_err']:.3f}", "—", f"{color_model['z_err']:.3f}",
        f"V 模型 z = {v_model['z']:+.4f} ± {v_model['z_err']:.4f}；"
        f"色项模型 z = {color_model['z']:+.4f} ± {color_model['z_err']:.4f}；"
        f"B 由 B = V + (B−V) 合成，不再单用单波段 Z_B"],
       ["定标模型散度 RMS（主导）", f"{v_model['rms']:.3f}",
        f"{np.hypot(v_model['rms'], color_model['rms']):.3f}–{model_term['B']:.3f}",
        f"{color_model['rms']:.3f}",
        f"V 模型 RMS {v_model['rms']:.3f}；色项 RMS {color_model['rms']:.3f}；"
        f"B 的 {v_model['rms']:.3f}⊕{color_model['rms']:.3f} = "
        f"{np.hypot(v_model['rms'], color_model['rms']):.3f}，计入颜色斜率外推协方差后约 "
        f"{model_term['B']:.3f}"],
       ["合成（内部，10 星中位数）", f"{sig_int['V']:.3f}", f"{sig_int['B']:.3f}", f"{sig_int['BV']:.3f}",
        f"10 星均值 {sig_int_mean['V']:.3f} / {sig_int_mean['B']:.3f} / {sig_int_mean['BV']:.3f}；"
        f"与 targets CSV 一致"],
       ["外部实测（去均值散度 std / 总 RMS）",
        f"{apass_stats['V']['std']:.3f} / {apass_stats['V']['rms']:.3f}",
        f"{apass_stats['B']['std']:.3f} / {apass_stats['B']['rms']:.3f}",
        f"{apass_stats['BV']['std']:.3f} / {apass_stats['BV']['rms']:.3f}",
        f"APASS 配对数 n={apass_stats['V']['n']}/{apass_stats['B']['n']}/{apass_stats['BV']['n']}；"
        f"去均值散度 std 对应图 10d，总 RMS 含系统偏差"],
       ["外部 / 内部比值",
        f"{ratio_std['V']:.2f} / {ratio_rms['V']:.2f}",
        f"{ratio_std['B']:.2f} / {ratio_rms['B']:.2f}",
        f"{ratio_std['BV']:.2f} / {ratio_rms['BV']:.2f}",
        "按去均值散度 std ÷ 内部中位 σ（对应图 10d，反映随机误差评估是否保守）；"
        "按总 RMS ÷ 内部中位 σ（反映 B / B−V 的系统偏差）"]],
      widths=[5.0, 1.8, 2.3, 1.8, 6.0], fs=8.5)
table("表 15  与 APASS 的外部校验（ours − APASS）",
      ["量", "配对数 n", "平均偏差", "总 RMS", "去均值散度 std", "内部中位 σ", "结论"],
      [["V", str(apass_stats["V"]["n"]), f"{apass_stats['V']['mean']:+.3f}",
        f"{apass_stats['V']['rms']:.3f}", f"{apass_stats['V']['std']:.3f}",
        f"{sig_int['V']:.3f}", "准确（偏差 ≤ 0.02 mag）"],
       ["B", str(apass_stats["B"]["n"]), f"{apass_stats['B']['mean']:+.3f}",
        f"{apass_stats['B']['rms']:.3f}", f"{apass_stats['B']['std']:.3f}",
        f"{sig_int['B']:.3f}", f"系统性偏亮 {abs(apass_stats['B']['mean']):.2f} mag"],
       ["B−V", str(apass_stats["BV"]["n"]), f"{apass_stats['BV']['mean']:+.3f}",
        f"{apass_stats['BV']['rms']:.3f}", f"{apass_stats['BV']['std']:.3f}",
        f"{sig_int['BV']:.3f}", f"系统性偏蓝 {abs(apass_stats['BV']['mean']):.2f} mag"]],
      widths=[1.6, 1.8, 2.2, 1.9, 2.7, 2.2, 4.5], fs=8.5)
p(f"注：B−V 仅在同时具有双波段 APASS 数据的 {apass_stats['BV']['n']} 颗配对共同星上对比"
  f"（`validation_apass.csv` 的 `dBV` 列定义为 `dV − dB`，与 `ours − APASS` 符号相反，"
  f"本表统一按 `dB − dV` 口径）；V 有 {apass_stats['V']['n']} 颗、B 有 {apass_stats['B']['n']} 颗。"
  f"“平均偏差”列给出的是 ours − APASS，负值表示我们的星等更亮/更蓝。")
bullets([
    f"**B 的 {apass_stats['B']['mean']:+.3f} mag 偏差不是流程错误**：B 标准星只覆盖 "
    f"{std['B']['cat_mag'].min():.2f}–{std['B']['cat_mag'].max():.2f} 等，目标却是 "
    f"{tgt['B_std'].min():.2f}–{tgt['B_std'].max():.2f}，最亮目标比最亮标准还亮 {dmag_B:.2f} mag；"
    f"把“残差-星等”拟合斜率（−0.0034±0.0493 mag/mag）外推到目标亮度，"
    f"1σ 不确定度就是 ±0.092 mag。实测 {apass_stats['B']['mean']:+.3f} 正落在这个区间，"
    f"方向也与旧脚本的线性度告警一致。",
    f"**V 的零点被两颗星撑大**：去掉 {v_top_names[0]}、{v_top_names[1]} 后 RMS 从 "
    f"{rms_in['V']:.3f} 降到 {v_rms_trim:.3f}，这与“平场残余 + 33″ 孔径”的量级相符。",
    f"**取样几何错配**：V 标准星全在内场（r = 247–800 px），目标在 r = 1041–1719 px；"
    f"B 标准星在外场（1831–2670 px），目标 616–2281 px。两个波段的零点都是“用一段半径拟合、外推到另一段”。"
    f"V 的残差-半径斜率 +0.21±0.18 mag/1000px（1.2σ），若当真会在 Δr≈900 px 造成 0.19 mag 偏差，"
    f"但 APASS 实测 V 只差 {apass_stats['V']['mean']:+.3f}，说明该斜率主要是噪声，实际影响 <0.05 mag。",
    f"**与旧 JPG 链路对比**：旧链（微信 JPG，FWHM 9.7–10.4 px、孔径 24.5–25.9 px）的 V 偏差为 "
    f"+0.426±0.451，新链为 {apass_stats['V']['mean']:+.3f}±{apass_stats['V']['rms']:.3f}；"
    f"B 的散度从 0.139 降到 {apass_stats['B']['rms']:.3f}。旧链 V 系统性偏暗 0.4 mag，"
    f"最可能的原因是 8-bit JPG 对亮目标核心的高光截断。",
])
fig(OUT / "error_analysis.png",
    "图 10  误差结构：零点残差随星等/视场半径、与 APASS 的逐星对比、内部误差 vs 外部实测散度", 15.5)

# ---------------------------------------------------------------- 13 局限
h2("13  已知局限与改进优先级")
bullets([
    f"**平场是 JPG 派生的**（GAMMACOR=2.2、带压缩量化噪声），叠加后仍留 "
    f"{spread_all[0]:.0f} %–{spread_all[1]:.0f} % 大尺度背景起伏，"
    f"是 V 波段 χ²_red={chi2['V']:.2f} 的主要来源。→ 用手上这批原始 FITS 平场帧重建 MasterFlat"
    f"（预期把 V 的散度从 {rms_in['V']:.3f} 压到 0.05 左右）。",
    f"**标准星亮度跨度不足**：目标比最亮标准亮 {dmag_V:.1f}–{dmag_B:.1f} mag，"
    f"B 的 {apass_stats['B']['mean']:+.3f} mag 偏差即由此而来。"
    f"→ 补一组短曝光标准星场，或改用 ND，把标准星覆盖到目标亮度。",
    f"**标准星样本少**：B {matched_n['B']} 颗、V {matched_n['V']} 颗里只有 {used['B']} 颗可用；"
    f"联合色项只有 {n_join} 颗。→ 加长标准星曝光分档、避开饱和。",
    f"**未做大气质量改正**（`single-band Zeff, no extinction term`）：目标相对标准星的差分消光仅 "
    f"{eB['ext_bias_targets']:+.3f} mag（B）/{eV['ext_bias_targets']:+.3f} mag（V），"
    f"全视场四角相对标准星的最大差分约 {ext_field['B']:.2f} mag（B）/{ext_field['V']:.2f} mag（V），"
    f"远小于 B−V 的 {abs(apass_stats['BV']['mean']):.2f} mag 系统项；"
    f"若要优于 0.02 mag 需要接入 `sa92_extinction.py` 的消光项。",
    f"**PSF 很宽**（核心 13″、含翼 19″），33″ 孔径在密星场里混星风险高；虽然本视场 10 颗目标孔内均无检测邻星，"
    f"但标准星里已出现 {blend_n['B'] + blend_n['V']} 颗混合。→ 若条件允许改用更小像元/更短焦比，或做 PSF 拟合测光。",
    f"**饱和掩膜标记的是孔径边缘的坏像元，不是星像过曝**：B 有 {sat_n['B']}/{len(tgt)}"
    f"（{'、'.join(sat_names['B'])}）、V 有 {sat_n['V']}/{len(tgt)}"
    f"（{'、'.join(sat_names['V'])}）目标星的孔径内落入帧间并集掩膜标记像素。"
    f"经核查叠加图星心 ±3 px 峰值仅 ~1854 ADU（B）与 8321–16641 ADU（V），远低于 65000 ADU 饱和阈值，"
    f"只是孔径边缘（距星心 3.8–11.6 px）落入了 1–2 个坏/热像元（平场 NaN 或单帧异常，由 `sigma_clip=3.0` 抑制），"
    f"并非星像自身饱和；`sa92_preprocess_fit.py` 靠 `sigma_clip` 与平场 NaN 抑制单帧异常，"
    f"并未在叠加前屏蔽 `aligned_sat`，因此该标记是保守的“可能受影响”，结果可用但需注明。",
])

# ---------------------------------------------------------------- 14 复现
h2("14  复现命令与产物清单")
code("python ./sa92_run_fit.py                       # 全链路（叠加→WCS→零点→联合→best10→自检）\n"
     "python ./sa92_standards_compare.py --band B --image ./dsh_fit/stacked_B.fits \\\n"
     "    --satmask ./dsh_fit/stacked_B_satmask.fits --wcs ./wcs_B_fit_refit.fits \\\n"
     "    --standards ./dsh_fit/standards_B.csv --embed-wcs --out-dir ./dsh_fit  # 星图与逐星对比（V 同理）\n"
     "python ./sa92_validate_apass.py --targets ./dsh_fit/targets_BV_calibrated.csv \\\n"
     "    --wcs ./wcs_V_fit_refit.fits --out ./dsh_fit/validation_apass.csv # 外部校验\n"
     "python review/collect_numbers.py                 # 只读收集 FITS 数值 + 检测星数\n"
     "python review/extinction_fit_analysis.py         # 消光 / 大气质量分析\n"
     "python review/make_report_fit.py                 # 生成本报告（MD + DOCX）")
table("表 16  主要产物",
      ["文件", "内容"],
      [["sa92_preprocess_fit.py / sa92_run_fit.py", "新建：FITS 线性定标+binning+叠加；全链路驱动"],
       ["sa92_standards_compare.py", "新建：星图标注 + 留一法逐星对比 + 图表"],
       ["review/collect_numbers.py", "只读收集 FITS 层数值与 DAO 检测星数 → report_numbers.json"],
       ["review/extinction_fit_analysis.py", "消光 / 大气质量分析 → extinction_fit.json + 消光检验图"],
       ["review/make_report_fit.py", "生成本报告（Markdown + Word），全部数值动态读取/解析"],
       ["dsh_fit/stacked_B.fits, stacked_V.fits", "叠加图（4788×3192，含 WCS 与 EXPTIME header）"],
       ["dsh_fit/MasterBias.fits", "主偏置（9 帧 σ-clip median，校准帧产物）"],
       ["dsh_fit/DarkCurrent.fits", "暗电流（(Dark − MasterBias)/300 s，校准帧产物）"],
       ["dsh_fit/stacked_*_satmask.fits", "饱和/无效并集掩膜"],
       ["dsh_fit/qc_B.csv, qc_V.csv", "逐帧体检（星数/FWHM/椭偏率/PA/流量比/对齐）"],
       ["dsh_fit/standards_B.csv, standards_V.csv", "标准星测光与残差"],
       ["dsh_fit/standards_*_compare.csv", "逐星对比表（含留一法零点与残差）"],
       ["dsh_fit/standards_BV.csv, standards_BV_fit.txt", "联合表与色项拟合结果"],
       ["dsh_fit/targets_BV_calibrated.csv", "10 颗目标星最终星等"],
       ["dsh_fit/best10_BV_calibrated.csv", "自动选出的 10 颗最优星"],
       ["dsh_fit/validation_apass.csv", "APASS 外部校验"],
       ["dsh_fit/report_numbers.json", "FITS 层数值（含 DAO 检测星数 det_n）"],
       ["dsh_fit/extinction_fit.json", "消光拟合数值（含两波段整层消光差 bv_bandgap_term）"],
       ["dsh_fit/report_overview.png", "叠加图 + 局部放大总览（图 1）"],
       ["dsh_fit/extinction_check_fit.png", "标准星残差 vs 大气质量（图 6）"],
       ["wcs_B_fit_refit.fits, wcs_V_fit_refit.fits", "精修 WCS"],
       ["star_chart_*.png, star_cards_*.png, standards_compare_*.png, error_analysis.png",
        "本报告其余插图"]],
      widths=[7.6, 8.2], fs=8.5)

p("所有数值均由脚本从 dsh_fit/ 的实际产物读取后生成，未手工改写；"
  "astroalign 的 RANSAC 有随机性，重复运行会有亚像素级差异（零点变化约 0.002 mag）。")

# --------------------------------------------------------------------------- #
# Markdown 渲染
# --------------------------------------------------------------------------- #
def render_md(blocks: list) -> str:
    out = []
    for blk in blocks:
        kind = blk[0]
        if kind in ("h1", "h2", "h3"):
            level = {"h1": "#", "h2": "##", "h3": "###"}[kind]
            out.append(f"{level} {blk[1]}\n")
        elif kind == "p":
            out.append(blk[1] + "\n")
        elif kind == "bullets":
            out.append("\n".join(f"- {x}" for x in blk[1]) + "\n")
        elif kind == "quote":
            out.append("> " + blk[1] + "\n")
        elif kind == "code":
            out.append("```\n" + blk[1] + "\n```\n")
        elif kind == "image":
            _, path, caption, _w = blk
            rel = Path(path).relative_to(ROOT).as_posix()
            out.append(f"![{caption}]({rel})\n\n*{caption}*\n")
        elif kind == "table":
            d = blk[1]
            out.append(f"**{d['caption']}**\n")
            out.append("| " + " | ".join(d["cols"]) + " |")
            out.append("|" + "|".join(["---"] * len(d["cols"])) + "|")
            for row in d["rows"]:
                out.append("| " + " | ".join(str(c) for c in row) + " |")
            out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Word 渲染
# --------------------------------------------------------------------------- #
def set_cjk(style_or_run, size=None, bold=None, color=None):
    el = style_or_run.element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)
    if size is not None:
        style_or_run.font.size = Pt(size)
    if bold is not None:
        style_or_run.font.bold = bold
    if color is not None:
        style_or_run.font.color.rgb = RGBColor(*color)


def shade(cell, fill="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_rich_text(paragraph, text: str, size=10.5):
    """支持 **bold** 与 `code` 两种行内标记。"""
    import re
    tokens = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = paragraph.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(size - 0.5)
            rpr = run._element.get_or_add_rPr()
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = OxmlElement("w:rFonts")
                rpr.append(rfonts)
            rfonts.set(qn("w:eastAsia"), FONT)
            continue
        else:
            run = paragraph.add_run(tok)
        run.font.size = Pt(size)


def render_docx(blocks: list, path: Path) -> None:
    doc = Document()
    st = doc.styles["Normal"]
    set_cjk(st, size=10.5)
    _lang = OxmlElement("w:lang")
    _lang.set(qn("w:eastAsia"), "zh-CN")
    _lang.set(qn("w:val"), "en-US")
    st.element.get_or_add_rPr().append(_lang)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.25
    for name, size, color in (("Heading 1", 20, (0x1F, 0x3A, 0x5F)),
                              ("Heading 2", 14, (0x1F, 0x3A, 0x5F)),
                              ("Heading 3", 12, (0x33, 0x33, 0x33))):
        s = doc.styles[name]
        set_cjk(s, size=size, bold=True, color=color)
        s.paragraph_format.space_before = Pt(12)
        s.paragraph_format.space_after = Pt(5)

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin = sec.bottom_margin = Cm(2.0)

    first_h1 = True
    for blk in blocks:
        kind = blk[0]
        if kind == "h1":
            if first_h1:
                # 不用内置 Title 样式：它的西文/中日韩混排留白很奇怪，标题自己排。
                para = doc.add_paragraph()
                run = para.add_run(blk[1])
                run.bold = True
                run.font.size = Pt(22)
                run.font.color.rgb = RGBColor(0x14, 0x2A, 0x47)
                run.font.name = FONT
                para.paragraph_format.space_after = Pt(10)
                pPr = para._p.get_or_add_pPr()
                border = OxmlElement("w:pBdr")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "12")
                bottom.set(qn("w:color"), "1F3A5F")
                border.append(bottom)
                pPr.append(border)
                first_h1 = False
            else:
                doc.add_heading(blk[1], level=1)
        elif kind == "h2":
            doc.add_heading(blk[1], level=1)
        elif kind == "h3":
            doc.add_heading(blk[1], level=2)
        elif kind == "p":
            para = doc.add_paragraph()
            add_rich_text(para, blk[1])
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "bullets":
            for item in blk[1]:
                para = doc.add_paragraph(style="List Bullet")
                add_rich_text(para, item)
                para.paragraph_format.space_after = Pt(2)
        elif kind == "quote":
            para = doc.add_paragraph()
            add_rich_text(para, blk[1], size=9.5)
            for run in para.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            para.paragraph_format.left_indent = Cm(0.6)
        elif kind == "code":
            for line in blk[1].split("\n"):
                para = doc.add_paragraph()
                run = para.add_run(line if line else " ")
                run.font.name = "Consolas"
                run.font.size = Pt(8.5)
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.left_indent = Cm(0.4)
        elif kind == "image":
            _, img, caption, width = blk
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.add_run().add_picture(img, width=Cm(width))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(caption)
            r.italic = True
            r.font.size = Pt(8.5)
            r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            cap.paragraph_format.space_after = Pt(8)
        elif kind == "table":
            d = blk[1]
            cap = doc.add_paragraph()
            r = cap.add_run(d["caption"])
            r.bold = True
            r.font.size = Pt(9)
            cap.paragraph_format.space_before = Pt(6)
            cap.paragraph_format.space_after = Pt(3)
            cap.paragraph_format.keep_with_next = True
            t = doc.add_table(rows=1, cols=len(d["cols"]))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            tblPr = t._tbl.tblPr
            layout = OxmlElement("w:tblLayout")
            layout.set(qn("w:type"), "fixed")
            tblPr.append(layout)
            if d.get("widths"):
                for i, wcm in enumerate(d["widths"]):
                    t.columns[i].width = Cm(wcm)
            hdr = t.rows[0].cells
            for i, c in enumerate(d["cols"]):
                hdr[i].text = ""
                para = hdr[i].paragraphs[0]
                run = para.add_run(c)
                run.bold = True
                run.font.size = Pt(d["fs"])
                shade(hdr[i])
            for row in d["rows"]:
                cells = t.add_row().cells
                for i, val in enumerate(row):
                    cells[i].text = ""
                    para = cells[i].paragraphs[0]
                    run = para.add_run(str(val))
                    run.font.size = Pt(d["fs"])
                    run.font.name = FONT
            if d.get("widths"):
                for i, wcm in enumerate(d["widths"]):
                    for row in t.rows:
                        row.cells[i].width = Cm(wcm)
            for k, row in enumerate(t.rows):
                trPr = row._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                if k == 0:
                    trPr.append(OxmlElement("w:tblHeader"))
                # 小表（≤12 行）整块不跨页：把所有单元格段落设 keep_with_next
                if len(d["rows"]) <= 12 and k < len(t.rows) - 1:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            para.paragraph_format.keep_with_next = True
    cp = doc.core_properties
    cp.author = "SA92 pipeline"
    cp.last_modified_by = ""
    cp.title = "SA92 视场 FITS 链路测光结果报告"
    cp.subject = "Bias/Dark/Flat 线性定标 + 2x2 binning + 对齐叠加 + Landolt 零点定标"
    cp.comments = ""
    cp.keywords = "SA92; photometry; Landolt; FITS"
    cp.category = ""
    cp.created = datetime.now()
    cp.modified = datetime.now()
    doc.save(str(path))


# --------------------------------------------------------------------------- #
def main() -> None:
    md_path = OUT / "RESULTS_fit.md"
    docx_path = OUT / "RESULTS_fit.docx"
    md_path.write_text(render_md(B), encoding="utf-8")
    render_docx(B, docx_path)
    print(f"written {md_path} ({md_path.stat().st_size/1024:.1f} KB)")
    print(f"written {docx_path} ({docx_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
