"""把新一轮 best10 结果接回真实星名（星名沿用基线 CSV，按坐标匹配），并重绘标注图。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord

from sa92_pick_best10 import load_band_data, plot_best_chart

import sys
new = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "review/newrun4/best10_BV_calibrated.csv")
old = pd.read_csv("review/baseline/best10_BV_calibrated.csv")

cn = SkyCoord(new["ra"].to_numpy() * u.deg, new["dec"].to_numpy() * u.deg)
co = SkyCoord(old["ra"].to_numpy() * u.deg, old["dec"].to_numpy() * u.deg)
idx, sep, _ = cn.match_to_catalog_sky(co)
assert (sep.arcsec < 2).all(), f"有星名对不上: {sep.arcsec}"
new["name"] = old["name"].to_numpy()[idx]
new["name_source"] = "baseline CSV (SIMBAD resolution, 2026-12-03)"

# 列顺序：把 name 放到 rank_id 后面
cols = list(new.columns)
cols.insert(1, cols.pop(cols.index("name")))
new = new[cols]
new.to_csv("dsh/best10_BV_calibrated.csv", index=False)
print(new[["rank_id", "name", "V_std", "B_std", "BV_color", "V_std_err", "B_std_err",
           "calib_model", "noise_factor"]].to_string(index=False))

cat = pd.read_csv("dsh/landolt2009_sa92_cache.csv")
for band, wcsf in (("B", "wcs_B_refit.fits"), ("V", "wcs_V_refit.fits")):
    data, sat, wcs, _ = load_band_data(Path(f"dsh/stacked_{band}.fits"),
                                       Path(f"dsh/stacked_{band}_satmask.fits"), Path(wcsf))
    plot_best_chart(data, sat, wcs, band, new, cat, f"dsh/best10_chart_{band}.png")
    print(f"重绘 dsh/best10_chart_{band}.png")
