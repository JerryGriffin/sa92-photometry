#!/usr/bin/env python3
"""Independent re-measurement of the SA92 standards and of the 10 published
targets, using ONE fixed aperture rule applied identically in B and V.

Purpose: quantify how much the published magnitudes depend on the pipeline's
per-band growth-curve aperture choice (B: 12.67 px, V: 7.95 px).

Model:  m_cat = m_inst + Z + c * (B-V)
"""
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.wcs import WCS
from photutils.aperture import (ApertureStats, CircularAnnulus,
                                CircularAperture, aperture_photometry)
from photutils.detection import DAOStarFinder


def load(band):
    d = np.asarray(fits.getdata(f"dsh/stacked_{band}.fits"), dtype=np.float32)
    hdr = fits.getheader(f"dsh/stacked_{band}.fits")
    wcs = WCS(fits.getheader(f"wcs_{band}.fits"), naxis=2)
    return d, wcs, float(hdr["FWHM_MED"])


def detect(d):
    _, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    t = DAOStarFinder(fwhm=4.0, threshold=5.0 * std)(np.nan_to_num(d - med, nan=0.0))
    return np.column_stack([np.asarray(t["x_centroid"]), np.asarray(t["y_centroid"])])


def phot(data, xy, r_ap, r_in, r_out):
    ap = CircularAperture(xy, r=r_ap)
    ann = CircularAnnulus(xy, r_in=r_in, r_out=r_out)
    s = np.asarray(aperture_photometry(data, ap)["aperture_sum"], dtype=float)
    st = ApertureStats(data, ann, sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
    bkg = np.asarray(st.median, dtype=float)
    bstd = np.asarray(st.std, dtype=float)
    net = s - bkg * ap.area
    err = np.sqrt(np.maximum(net, 0) + ap.area * bstd ** 2)
    snr = np.where(err > 0, net / err, 0.0)
    m = np.where(net > 0, -2.5 * np.log10(np.maximum(net, 1e-12)), np.nan)
    return net, snr, m


def fit_colour(diff, colour, e, good):
    """diff = Z + c*colour, weighted, 4-sigma clipped."""
    mask = good & np.isfinite(diff) & np.isfinite(colour)
    for _ in range(4):
        w = 1.0 / np.maximum(e[mask] ** 2 + 0.02 ** 2, 1e-8)
        X = np.column_stack([np.ones(int(mask.sum())), colour[mask]])
        coef, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], diff[mask] * np.sqrt(w), rcond=None)
        res = diff - coef[0] - coef[1] * colour
        mad = np.median(np.abs(res[mask] - np.median(res[mask])))
        new = mask & (np.abs(res) <= 3 * max(1.4826 * mad, 0.02))
        if new.sum() >= 8:
            mask = new
    res = diff - coef[0] - coef[1] * colour
    rms = float(np.std(res[mask], ddof=2))
    return float(coef[0]), float(coef[1]), rms, int(mask.sum()), float(e[mask].mean())


cat = pd.read_csv("dsh/landolt2009_sa92_cache.csv")
cc = SkyCoord(cat["ra"].str.strip().values, cat["dec"].str.strip().values,
              unit=(u.hourangle, u.deg))
cat_v = cat["Vmag"].to_numpy(dtype=float)
cat_bv = cat["B-V"].to_numpy(dtype=float)
cat_b = cat_v + cat_bv
best = pd.read_csv("dsh/best10_BV_calibrated.csv")
colour_t = best["BV_color"].to_numpy()

res = {}
for band, catmag in (("B", cat_b), ("V", cat_v)):
    d, wcs, fwhm = load(band)
    xy = detect(d)
    sky = wcs.pixel_to_world(xy[:, 0], xy[:, 1])
    i, sep, _ = cc.match_to_catalog_sky(sky)
    okc = sep.arcsec < 12.0
    sxy, s_col = xy[i[okc]], cat_bv[okc]
    txy = best[[f"x_{band}", f"y_{band}"]].to_numpy()

    for r_ap in (round(2.0 * fwhm, 2), round(2.5 * fwhm, 2), round(3.0 * fwhm, 2)):
        _, ss, sm = phot(d, sxy, r_ap, r_ap + 6, r_ap + 22)
        _, ts, tm = phot(d, txy, r_ap, r_ap + 6, r_ap + 22)
        e = 1.0857 / np.maximum(ss, 1e-6)
        zp, c, rms, nused, emean = fit_colour(catmag[okc] - sm, s_col, e, ss > 15)
        tcal = tm + zp + c * colour_t
        res[(band, r_ap)] = tcal
        print(f"{band}  r={r_ap:5.2f}px ({r_ap/fwhm:4.2f}*FWHM)  n_match={int(okc.sum()):2d} "
              f"used={nused:2d}  Z={zp:+7.3f}  c={c:+.3f}  rms={rms:.3f} mag")

print("\n=== target magnitudes: pipeline vs homogeneous fixed-aperture redo")
rows = []
for k in range(len(best)):
    r = {"name": best["name"][k]}
    for band, pipe in (("V", "V_std"), ("B", "B_std")):
        r[f"{band}_pipe"] = best[pipe][k]
        for r_ap in res:
            if r_ap[0] == band:
                r[f"{band}_r{r_ap[1]:.0f}"] = res[r_ap][k]
    rows.append(r)
df = pd.DataFrame(rows)
print(df.round(2).to_string(index=False))
for band in "VB":
    pipe = f"{band}_pipe"
    cols = [c for c in df.columns if c.startswith(f"{band}_r")]
    for c in cols:
        d = df[pipe] - df[c]
        print(f"{band}: pipeline - {c}: mean {d.mean():+.3f}  rms {d.std():.3f}  "
              f"range [{d.min():+.2f},{d.max():+.2f}]")
    dm = df[cols].max(axis=1) - df[cols].min(axis=1)
    print(f"{band}: spread over r=2.0-3.0 FWHM: median {dm.median():.3f} mag, max {dm.max():.3f}")
