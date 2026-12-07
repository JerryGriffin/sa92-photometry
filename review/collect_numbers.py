"""收集 FITS 层关键数值，供报告生成器使用（系统 python，有 astropy）。

只读：仅读取 dsh_fit/*.fits 与 dsh_fit/stacked_*_satmask.fits，不修改任何像元或既有 CSV。
检测星数 det_n 与 sa92_photometry_calibrate.py 完全同口径：
  daofind = make_dao(FWHM_MED, 3.5 * bg_std, relaxed=True)
  det = daofind(np.nan_to_num(data - bg_med, nan=0.0))
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # sa92_dao.py 在仓库根目录
os.chdir(ROOT)  # 统一以仓库根为工作目录，与运行命令一致

from sa92_dao import make_dao  # noqa: E402

out = {}

for name in ("MasterBias", "DarkCurrent"):
    with fits.open(f"dsh_fit/{name}.fits") as h:
        d = np.asarray(h[0].data, dtype=np.float32)
        hdr = h[0].header
        med = float(np.median(d))
        mean = float(d.mean())
        std = float(d.std())
        p99 = float(np.percentile(d, 99))
        vmax = float(d.max())
    out[name] = dict(median=med, mean=mean, std=std, p99=p99, max=vmax,
                     nbias=int(hdr.get("NBIAS", 0)),
                     biasexp=float(hdr.get("BIASEXP", 0)),
                     darkexp=float(hdr.get("DARKEXP", 0)))

for b in "BV":
    with fits.open(f"dsh_fit/stacked_{b}.fits") as h:
        d = np.asarray(h[0].data, dtype=np.float32)
        hdr = h[0].header
    sat = np.asarray(fits.getdata(f"dsh_fit/stacked_{b}_satmask.fits"), dtype=bool)
    _, bg, noise = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    # 检测星数：与 sa92_photometry_calibrate.py 的 3.5σ relaxed DAO 检测同口径（只读）
    daofind = make_dao(float(hdr["FWHM_MED"]), 3.5 * float(noise), relaxed=True)
    det = daofind(np.nan_to_num(d - float(bg), nan=0.0))
    det_n = 0 if det is None else int(len(det))
    wh = fits.getheader(f"wcs_{b}_fit_refit.fits")
    out[f"stack_{b}"] = dict(
        ncombine=int(hdr["NCOMBINE"]), exptime=float(hdr["EXPTIME"]),
        fwhm=float(hdr["FWHM_MED"]), fwhm_cog=float(hdr["FWHMCOG"]),
        bg=float(bg), noise=float(noise), det_n=det_n,
        nan=int(np.isnan(d).sum()), shape=[int(d.shape[1]), int(d.shape[0])],
        sat=int(sat.sum()), sat_pct=100.0 * float(sat.mean()),
        nscalst=int(hdr.get("NSCALST", 0)),
    )
    out[f"wcs_{b}"] = dict(wcsfit=float(wh["WCSFIT"]),
                          crpix=[float(wh["CRPIX1"]), float(wh["CRPIX2"])],
                          pixscale=float(np.sqrt(abs(np.linalg.det(
                              np.array([[wh["CD1_1"], wh["CD1_2"]],
                                        [wh["CD2_1"], wh["CD2_2"]]], dtype=float)))) * 3600.0))

with open("dsh_fit/report_numbers.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
