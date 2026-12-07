"""#2 清理：星表误差默认值、merge 校验、死 import、重复函数。"""
import ast
import pathlib

# ---------- A8：星表误差默认 0.01 → 0.03 ----------
p = pathlib.Path("sa92_photometry.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    'DEFAULT_NOISE_FACTOR = 0.015',
    'DEFAULT_NOISE_FACTOR = 0.015',   # 占位，保持幂等
)
t = t.replace(
    "from sa92_noise import DEFAULT_NOISE_FACTOR, flux_error, flux_variance",
    "from sa92_noise import DEFAULT_NOISE_FACTOR, flux_error, flux_variance\n\n"
    "# 星表没有误差列时的默认值：Landolt 典型 0.01–0.05，原来用 0.01 偏乐观\n"
    "DEFAULT_CATALOG_MAG_ERR = 0.03",
)
t = t.replace("    err = np.full_like(mag, 0.01, dtype=float)",
              "    err = np.full_like(mag, DEFAULT_CATALOG_MAG_ERR, dtype=float)")
t = t.replace("            err = np.where(np.isfinite(parsed) & (parsed > 0), parsed, 0.01)",
              "            err = np.where(np.isfinite(parsed) & (parsed > 0), parsed, DEFAULT_CATALOG_MAG_ERR)")
p.write_text(t, encoding="utf-8")
print("A8: 星表误差默认 0.03")

# ---------- C3：merge 校验 ----------
p = pathlib.Path("sa92_bv_color_transform.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    '            merged = pd.merge(tb, tv, on="name", suffixes=("_B", "_V"))',
    '            dup_b = tb["name"].duplicated().sum()\n'
    '            dup_v = tv["name"].duplicated().sum()\n'
    '            if dup_b or dup_v:\n'
    '                print(f"[错误] 目标星名重复 (B {dup_b} 个, V {dup_v} 个)，无法一一对应", file=sys.stderr)\n'
    '                return 1\n'
    '            merged = pd.merge(tb, tv, on="name", suffixes=("_B", "_V"),\n'
    '                              how="outer", validate="one_to_one", indicator=True)\n'
    '            lost = merged[merged["_merge"] != "both"]\n'
    '            if len(lost):\n'
    '                print(f"[警告] {len(lost)} 颗目标星只在一个波段里出现: "\n'
    '                      f"{lost[\'name\'].tolist()[:5]}", file=sys.stderr)\n'
    '            merged = merged[merged["_merge"] == "both"].drop(columns=["_merge"]).reset_index(drop=True)',
)
p.write_text(t, encoding="utf-8")
print("C3: merge 加校验")

# ---------- 死 import 与重复函数 ----------
def drop_imports(path: pathlib.Path, names: list[str]) -> None:
    t = path.read_text(encoding="utf-8")
    for name in names:
        # 从 from-import 的括号列表里删掉（含逗号/换行）
        import re
        t = re.sub(rf"(?m)^([ \t]*){name},\s*$", "", t)
        t = re.sub(rf"(, ){name}(?=[,)])", "", t)
    path.write_text(t, encoding="utf-8")


CAL = pathlib.Path("sa92_photometry_calibrate.py")
drop_imports(CAL, ["SigmaClip", "ApertureStats", "CircularAnnulus", "CircularAperture",
                   "aperture_photometry", "flux_error", "flux_variance",
                   "find_optimal_aperture_cog", "detect_sources"])
t = CAL.read_text(encoding="utf-8")
t = t.replace("from photutils.aperture import (\n)\n", "")
CAL.write_text(t, encoding="utf-8")

PB = pathlib.Path("sa92_pick_best10.py")
drop_imports(PB, ["SigmaClip", "ApertureStats", "CircularAnnulus", "CircularAperture",
                  "aperture_photometry", "DAOStarFinder", "flux_variance",
                  "find_optimal_aperture_cog", "detect_sources"])
PB.write_text(PB.read_text(encoding="utf-8"), encoding="utf-8")

# annotate：删掉重复的 centroid_cols / parse_catalog_skycoords，改用公共库
ANN = pathlib.Path("sa92_annotate_stars.py")
t = ANN.read_text(encoding="utf-8")
tree = ast.parse(t)
lines = t.split("\n")
spans = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in {"centroid_cols", "parse_catalog_skycoords"}:
        spans.append((node.lineno - 1, node.end_lineno))
for start, end in sorted(spans, reverse=True):
    e = end
    while e < len(lines) and lines[e].strip() == "":
        e += 1
    del lines[start:e]
t = "\n".join(lines)
t = t.replace(
    "from sa92_dao import make_dao\n",
    "from sa92_dao import make_dao\nfrom sa92_photometry import centroid_cols, parse_catalog_skycoords\n",
)
ANN.write_text(t, encoding="utf-8")
print("annotate: 去重 + 改 import")

# preprocess 保留自己的 centroid_cols（阶段隔离：预处理不依赖测光库）
