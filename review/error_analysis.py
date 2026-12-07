"""误差分析：把 10 颗星的误差拆成可测量的几块，并实测"分析选择"带来的系统差。"""
import numpy as np
import pandas as pd

STARS = None


def load_targets(path, cols=("name", "V_std", "B_std", "BV_color")):
    d = pd.read_csv(path)
    return d[list(cols)].set_index("name")


# ---------- 1) 三种孔径规则下的同一批星 ----------
cog = load_targets("dsh/targets_BV_calibrated.csv")
a20 = load_targets("review/errA20/targets_BV.csv")
a30 = load_targets("review/errA30/targets_BV.csv")
names = sorted(cog.index)
tab = pd.DataFrame(index=names)
for tag, d in (("cog", cog), ("fwhm2.0", a20), ("fwhm3.0", a30)):
    tab[f"V_{tag}"] = d.loc[names, "V_std"]
    tab[f"B_{tag}"] = d.loc[names, "B_std"]
    tab[f"BV_{tag}"] = d.loc[names, "BV_color"]

print("=== 1) 孔径规则敏感性（同一批星、同一标定流程）===")
for band in ("V", "B", "BV"):
    cols = [c for c in tab.columns if c.startswith(band + "_")]
    spread = tab[cols].max(axis=1) - tab[cols].min(axis=1)
    print(f"  {band:2s}: 三种规则下的极差  中位 {spread.median():.3f}  最大 {spread.max():.3f} mag")
    for c in cols:
        print(f"      {c:12s} 平均 {tab[c].mean():7.3f}")

# ---------- 2) 统计误差分解 ----------
print("\n=== 2) 单颗星的误差预算（最终流程）===")
tgt = pd.read_csv("dsh/targets_BV_calibrated.csv")
fit_txt = open("dsh/standards_BV_fit.txt", encoding="utf-8").read()
import re
def _val(key):
    return float(re.search(rf"{key}\s*=\s*([-\d.]+)", fit_txt).group(1))

def _rms_after(key):
    return float(re.search(rf"{key}\s*=\s*[-\d.]+\s+RMS\s*=\s*([\d.]+)", fit_txt).group(1))

c_bv = _val("c_bv")
rms_bv = _rms_after("c_bv")
rms_v = _rms_after("c_v")

rows = []
for _, r in tgt.iterrows():
    e_b = r["m_inst_err_B"]
    e_v = r["m_inst_err_V"]
    # 色项传递：σ(BV) = sqrt(c_bv²(e_B²+e_V²) + rms_bv²)
    e_bv = np.sqrt(c_bv ** 2 * (e_b ** 2 + e_v ** 2) + rms_bv ** 2)
    e_v_tot = np.sqrt(e_v ** 2 + rms_v ** 2)
    e_b_tot = np.sqrt(e_v_tot ** 2 + e_bv ** 2)
    rows.append({
        "name": r["name"],
        "SNR_B": r["snr_B"], "SNR_V": r["snr_V"],
        "σ_phot_B": e_b, "σ_phot_V": e_v,
        "σ_BV(色项传递)": e_bv,
        "σ_B_total": e_b_tot, "σ_V_total": e_v_tot,
    })
d = pd.DataFrame(rows)
print(d.round(3).to_string(index=False))
print(f"\n  中位: σ_V = {d['σ_V_total'].median():.3f}, σ_B = {d['σ_B_total'].median():.3f}, "
      f"σ_BV = {d['σ_BV(色项传递)'].median():.3f}")
print(f"  B 的误差里，色项传递贡献 {100 * (d['σ_BV(色项传递)'].median() / d['σ_B_total'].median()) ** 2:.0f}% 的方差")

# ---------- 3) 版本间离散（不同分析选择的经验系统差）----------
print("\n=== 3) 不同版本结果的经验离散 ===")
versions = {
    "v0_首次运行": "review/baseline/best10_BV_calibrated.csv",
    "v1_精修后": "review/newrun4/best10_BV_calibrated.csv",
    "v2_当前": "dsh/targets_BV_calibrated.csv",
}
stack = {}
for tag, path in versions.items():
    try:
        dd = load_targets(path)
        stack[tag] = dd
    except Exception as e:
        print(f"  {tag}: 读取失败 {e}")
# 版本对齐：v0/v2 有星名；v1 用坐标匹配到 v0 的名字
import astropy.units as u
from astropy.coordinates import SkyCoord

base = pd.read_csv('review/baseline/best10_BV_calibrated.csv')
bc = SkyCoord(base.ra.values * u.deg, base.dec.values * u.deg)

def coords_of(path):
    d = pd.read_csv(path)
    return SkyCoord(d.ra.values * u.deg, d.dec.values * u.deg)

v1 = pd.read_csv('review/newrun4/best10_BV_calibrated.csv')
idx, sep, _ = bc.match_to_catalog_sky(coords_of('review/newrun4/best10_BV_calibrated.csv'))
ok = sep.arcsec < 2.0
v1_map = pd.DataFrame({'name': base.loc[ok, 'name'].to_numpy(),
                       'V_std': v1.V_std.to_numpy()[idx[ok]],
                       'B_std': v1.B_std.to_numpy()[idx[ok]],
                       'BV_color': v1.BV_color.to_numpy()[idx[ok]]}).set_index('name')

v0 = base.set_index('name')[['V_std', 'B_std', 'BV_color']]
v2 = pd.read_csv('dsh/targets_BV_calibrated.csv').set_index('name')[['V_std', 'B_std', 'BV_color']]
names = sorted(set(v0.index) & set(v1_map.index) & set(v2.index))
print(f'  三版共同的星: {len(names)} 颗')
for band in ('V_std', 'B_std', 'BV_color'):
    mat = pd.DataFrame({'v0': v0.loc[names, band], 'v1': v1_map.loc[names, band],
                        'v2': v2.loc[names, band]})
    spread = mat.max(axis=1) - mat.min(axis=1)
    print(f'  {band:9s}: 版本间极差 中位 {spread.median():.3f} 最大 {spread.max():.3f} mag | '
          f'均值 v0={mat.v0.mean():.3f} v1={mat.v1.mean():.3f} v2={mat.v2.mean():.3f}')

# ---------- 4) 标准星残差的结构 ----------
print("\n=== 4) 标准星残差的结构（单波段，B=22 / V=34 颗）===")
for band in "BV":
    s = pd.read_csv(f"dsh/standards_{band}.csv")
    s = s[np.isfinite(s.residual)]
    cat = pd.read_csv("dsh/landolt2009_sa92_cache.csv")
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cc = SkyCoord(cat["ra"].str.strip(), cat["dec"].str.strip(), unit=(u.hourangle, u.deg))
    sc = SkyCoord(s.ra.values * u.deg, s.dec.values * u.deg)
    i, _, _ = sc.match_to_catalog_sky(cc)
    s["cat_BV"] = cat["B-V"].values[i]
    for xcol, label in (("cat_mag", "星等"), ("cat_BV", "颜色"), ("r_center_px", "场半径")):
        x, y = s[xcol].values, s.residual.values
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5:
            continue
        b, a = np.polyfit(x[ok], y[ok], 1)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        print(f"  {band} 残差 vs {label}: 斜率 {b:+.4f} /mag, 相关系数 {r:+.2f}")
