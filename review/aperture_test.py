#!/usr/bin/env python3
"""Diagnostic: aperture dependence of the SA92 B/V zero points and colour terms.

For a set of aperture rules, measure the Landolt standards in both bands and fit
    m_cat = m_inst + Z + c*(B-V)
reporting number of stars used, residual RMS and the colour slope.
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

FWHM = {"B": 8.127, "V": 7.995}


def load(band):
    d = np.asarray(fits.getdata(f"dsh/stacked_{band}.fits"), dtype=np.float32)
    return d, WCS(fits.getheader(f"wcs_{band}.fits"), naxis=2)


def detect(d, fwhm):
    _, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    t = DAOStarFinder(fwhm=fwhm, threshold=3.5 * std)(np.nan_to_num(d - med, nan=0.0))
    return np.column_stack([np.asarray(t["x_centroid"]), np.asarray(t["y_centroid"])])


def phot(data, xy, r_ap, r_in, r_out):
    ap = CircularAperture(xy, r=r_ap)
    ann = CircularAnnulus(xy, r_in=r_in, r_out=r_out)
    s = np.asarray(aperture_photometry(data, ap)["aperture_sum"], dtype=float)
    st = ApertureStats(data, ann, sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
    net = s - np.asarray(st.median, dtype=float) * ap.area
    err = np.sqrt(np.maximum(net, 0) + ap.area * np.asarray(st.std, dtype=float) ** 2)
    snr = np.where(err > 0, net / err, 0.0)
    m = np.where(net > 0, -2.5 * np.log10(np.maximum(net, 1e-12)), np.nan)
    return net, snr, m


def fit(diff, colour, e, good):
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
    return float(coef[0]), float(coef[1]), float(np.std(res[mask], ddof=2)), int(mask.sum()), mask


cat = pd.read_csv("dsh/landolt2009_sa92_cache.csv")
cc = SkyCoord(cat["ra"].str.strip().values, cat["dec"].str.strip().values, unit=(u.hourangle, u.deg))
cat_v = cat["Vmag"].to_numpy(float)
cat_bv = cat["B-V"].to_numpy(float)
cat_b = cat_v + cat_bv

data, wcs, det, m = {}, {}, {}, {}
for b in "BV":
    data[b], wcs[b] = load(b)
    det[b] = detect(data[b], FWHM[b])
    sky = wcs[b].pixel_to_world(det[b][:, 0], det[b][:, 1])
    i, sep, _ = cc.match_to_catalog_sky(sky)
    m[b] = (i, sep.arcsec)

rules = [("pipeline (12.67/7.95)", 12.67, 7.95),
         ("2.0xFWHM", 2.0 * FWHM["B"], 2.0 * FWHM["V"]),
         ("2.5xFWHM", 2.5 * FWHM["B"], 2.5 * FWHM["V"]),
         ("3.0xFWHM", 3.0 * FWHM["B"], 3.0 * FWHM["V"])]

print(f"{'rule':22s} {'band':4s} {'n':>3s} {'Z':>9s} {'c':>7s} {'rms':>6s}")
res = {}
for name, rb, rv in rules:
    meas = {}
    for b, r_ap in (("B", rb), ("V", rv)):
        i, sep = m[b]
        ok = sep < 12.0
        _, snr, mag = phot(data[b], det[b][i[ok]], r_ap, r_ap + 6, r_ap + 22)
        meas[b] = (ok, snr, mag, i)
        e = 1.0857 / np.maximum(snr, 1e-6)
        cm = (cat_b if b == "B" else cat_v)[ok]
        zp, c, rms, n, _ = fit(cm - mag, cat_bv[ok], e, snr > 15)
        print(f"{name:22s} {b:4s} {n:3d} {zp:+9.3f} {c:+7.3f} {rms:6.3f}")
    # colour from the two bands, restricted to stars matched in both
    okb, snrb, magb, ib = meas["B"]
    okv, snrv, magv, iv = meas["V"]
    # map catalog -> instrumented magnitude by catalog index
    mb = np.full(len(cat), np.nan); mv = np.full(len(cat), np.nan)
    idx = np.where(okb)[0]
    mb[idx] = magb
    idx = np.where(okv)[0]
    mv[idx] = magv
    good = np.isfinite(mb) & np.isfinite(mv)
    bv_inst = mb[good] - mv[good]
    bv_cat = cat_bv[good]
    A = np.column_stack([np.ones(good.sum()), bv_inst])
    coef, *_ = np.linalg.lstsq(A, bv_cat, rcond=None)
    r = bv_cat - A @ coef
    print(f"{'':22s} {'B-V':4s} {good.sum():3d} z={coef[0]:+7.3f} slope={coef[1]:.3f} rms={np.std(r):.3f}")
