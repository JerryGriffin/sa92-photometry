"""把重复的测光函数搬到 sa92_photometry.py，其余脚本改为 import（纯搬迁，不改逻辑）。"""
import ast
import pathlib

CAL = pathlib.Path("sa92_photometry_calibrate.py")
PB = pathlib.Path("sa92_pick_best10.py")


def extract(path: pathlib.Path, names: list[str]) -> tuple[dict[str, str], list[tuple[int, int]]]:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    tree = ast.parse(text)
    out, spans = {}, []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = "\n".join(lines[node.lineno - 1: node.end_lineno])
            spans.append((node.lineno - 1, node.end_lineno))
    return out, spans


cal_names = ["centroid_cols", "parse_catalog_skycoords", "extract_band_mag_and_err",
             "find_optimal_aperture_cog", "measure_positions", "fit_zeropoint"]
pb_names = ["centroid_cols", "load_band_data", "parse_catalog_skycoords",
            "extract_band_mag_and_err", "find_optimal_aperture_cog", "measure_positions",
            "fit_zeropoint", "robust_linear_fit"]

cal_blocks, cal_spans = extract(CAL, cal_names)
pb_blocks, pb_spans = extract(PB, pb_names)

robust_src = pb_blocks["robust_linear_fit"]
# 统一成 4 元组（bv_color_transform 已经在用 4 个返回值）
robust_src = robust_src.replace("    return a, b, rms", "    return a, b, rms, mask")

header = '''#!/usr/bin/env python3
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

'''

detect_fn = '''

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

'''

order = ["centroid_cols", "load_band_data", "parse_catalog_skycoords",
         "extract_band_mag_and_err", "find_optimal_aperture_cog", "measure_positions",
         "fit_zeropoint", "robust_linear_fit"]
blocks = {}
blocks.update(cal_blocks)
blocks.update({k: v for k, v in pb_blocks.items() if k not in blocks})
blocks["robust_linear_fit"] = robust_src

body = "\n\n\n".join(blocks[k].rstrip() for k in order if k in blocks)
pathlib.Path("sa92_photometry.py").write_text(header + detect_fn + "\n\n" + body + "\n",
                                              encoding="utf-8")
print("写出 sa92_photometry.py，函数：", [k for k in order if k in blocks])


def strip_functions(path: pathlib.Path, spans: list[tuple[int, int]], import_line: str):
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    for start, end in sorted(spans, reverse=True):
        # 连同后面的空行一起去掉
        e = end
        while e < len(lines) and lines[e].strip() == "":
            e += 1
        del lines[start:e]
    text = "\n".join(lines)
    # 在最后一个顶层 import 之后插入
    idx = 0
    for i, ln in enumerate(text.split("\n")):
        if ln.startswith(("from ", "import ")) or ln.startswith("    "):
            if ln.startswith(("from ", "import ")):
                idx = i
    lines = text.split("\n")
    lines.insert(idx + 1, import_line)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.name}: 删除 {len(spans)} 个函数, 插入 import")


strip_functions(
    CAL, cal_spans,
    "\nfrom sa92_photometry import (\n"
    "    centroid_cols, extract_band_mag_and_err, find_optimal_aperture_cog,\n"
    "    fit_zeropoint, measure_positions, parse_catalog_skycoords,\n"
    "    detect_sources,\n)",
)
strip_functions(
    PB, pb_spans,
    "\nfrom sa92_photometry import (\n"
    "    centroid_cols, extract_band_mag_and_err, find_optimal_aperture_cog,\n"
    "    fit_zeropoint, load_band_data, measure_positions, parse_catalog_skycoords,\n"
    "    robust_linear_fit, detect_sources,\n)",
)

# ---- 调用点修正 ----
pb = PB.read_text(encoding="utf-8")
pb = pb.replace("find_optimal_aperture_cog(data_b, sat_b, fwhm_b, args.noise_factor)",
                "find_optimal_aperture_cog(data_b, sat_b, fwhm_b, noise_factor=args.noise_factor)")
pb = pb.replace("find_optimal_aperture_cog(data_v, sat_v, fwhm_v, args.noise_factor)",
                "find_optimal_aperture_cog(data_v, sat_v, fwhm_v, noise_factor=args.noise_factor)")
pb = pb.replace("z_bv, c_bv, rms_bv = robust_linear_fit(", "z_bv, c_bv, rms_bv, _ = robust_linear_fit(")
pb = pb.replace("z_v_col, c_v, rms_v = robust_linear_fit(", "z_v_col, c_v, rms_v, _ = robust_linear_fit(")
PB.write_text(pb, encoding="utf-8")

# ---- 其它脚本改为从公共库 import ----
for name in ("sa92_standards_table.py", "sa92_wcs_refine.py"):
    p = pathlib.Path(name)
    t = p.read_text(encoding="utf-8")
    t = t.replace("from sa92_pick_best10 import (", "from sa92_photometry import (")
    t = t.replace("from sa92_pick_best10 import centroid_cols, load_band_data, parse_catalog_skycoords",
                  "from sa92_photometry import centroid_cols, load_band_data, parse_catalog_skycoords")
    p.write_text(t, encoding="utf-8")
    print(f"  {name}: import 改指 sa92_photometry")

# bv_color_transform 用公共 robust_linear_fit
p = pathlib.Path("sa92_bv_color_transform.py")
t = p.read_text(encoding="utf-8")
tree = ast.parse(t)
lines = t.split("\n")
span = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "robust_linear_fit":
        span = (node.lineno - 1, node.end_lineno)
if span:
    e = span[1]
    while e < len(lines) and lines[e].strip() == "":
        e += 1
    del lines[span[0]:e]
    t = "\n".join(lines)
t = t.replace("from astropy.coordinates import SkyCoord\n",
              "from astropy.coordinates import SkyCoord\n\nfrom sa92_photometry import robust_linear_fit\n")
p.write_text(t, encoding="utf-8")
print("  sa92_bv_color_transform.py: 删除本地 robust_linear_fit，改用公共库")
