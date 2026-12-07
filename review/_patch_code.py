import pathlib
import re

# ---------------- calibrate: 修掉临时写法 ----------------
p = pathlib.Path("sa92_photometry_calibrate.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    'tphot["calib_model"] = f"single-band Z_eff(X={getattr(wcs, \'x_ref\', float(\'nan\')):.3f})"',
    'tphot["calib_model"] = "single-band Zeff (no extinction term)"',
)
p.write_text(t, encoding="utf-8")

# ---------------- pick_best10 ----------------
p = pathlib.Path("sa92_pick_best10.py")
t = p.read_text(encoding="utf-8")

t = t.replace(
    "from photutils.detection import DAOStarFinder\n",
    "from photutils.detection import DAOStarFinder\n\nfrom sa92_dao import make_dao\nfrom sa92_noise import DEFAULT_NOISE_FACTOR, flux_variance\n",
)

t = t.replace(
    '    parser.add_argument("--match-radius-arcsec", type=float, default=10.0, help="标准星匹配半径 (角秒，默认 10)")',
    '    parser.add_argument("--match-radius-arcsec", type=float, default=10.0, help="标准星匹配半径 (角秒，默认 10)")\n'
    '    parser.add_argument("--bv-match-arcsec", type=float, default=5.0,\n'
    '                        help="B/V 两波段检测星互匹配半径 (角秒，默认 5.0)")\n'
    '    parser.add_argument("--noise-factor", type=float, default=DEFAULT_NOISE_FACTOR,\n'
    '                        help="误差模型的乘性超定项 η (默认 0.015；0 = 旧模型)")',
)

# 检测：放宽形状判据
t = t.replace(
    '    det_b = DAOStarFinder(fwhm=fwhm_b, threshold=5.0 * std_b)(np.nan_to_num(data_b - med_b, nan=0.0))\n'
    '    det_v = DAOStarFinder(fwhm=fwhm_v, threshold=5.0 * std_v)(np.nan_to_num(data_v - med_v, nan=0.0))',
    '    det_b = make_dao(fwhm_b, 5.0 * std_b, relaxed=True)(np.nan_to_num(data_b - med_b, nan=0.0))\n'
    '    det_v = make_dao(fwhm_v, 5.0 * std_v, relaxed=True)(np.nan_to_num(data_v - med_v, nan=0.0))',
)

# 孔径函数：放宽 + 噪声模型
t = t.replace(
    "def find_optimal_aperture_cog(data: np.ndarray, sat_mask: np.ndarray, fwhm_hint: float) -> float:\n"
    "    _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)\n"
    "    sources = DAOStarFinder(fwhm=fwhm_hint, threshold=15.0 * std)(np.nan_to_num(data - med, nan=0.0))",
    "def find_optimal_aperture_cog(data: np.ndarray, sat_mask: np.ndarray, fwhm_hint: float,\n"
    "                              noise_factor: float = DEFAULT_NOISE_FACTOR) -> float:\n"
    "    _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)\n"
    "    sources = make_dao(fwhm_hint, 15.0 * std, relaxed=True)(np.nan_to_num(data - med, nan=0.0))",
)
t = t.replace(
    "        noise = np.sqrt(np.maximum(net, 0.0) + ap.area * (bkg_std ** 2))",
    "        noise = np.sqrt(flux_variance(net, ap.area, bkg_std, np.full(len(good_xy), 1e12), noise_factor))",
)

# measure_positions：噪声模型
t = t.replace(
    "def measure_positions(\n"
    "    data: np.ndarray, sat_mask: np.ndarray, xy: np.ndarray, r_ap: float, r_in: float, r_out: float\n"
    ") -> pd.DataFrame:",
    "def measure_positions(\n"
    "    data: np.ndarray, sat_mask: np.ndarray, xy: np.ndarray, r_ap: float, r_in: float, r_out: float,\n"
    "    noise_factor: float = DEFAULT_NOISE_FACTOR,\n"
    ") -> pd.DataFrame:",
)
t = t.replace(
    "    flux_err = np.sqrt(\n"
    "        np.maximum(net_flux, 0.0) + ap.area * (bkg_std ** 2) * (1.0 + ap.area / np.maximum(n_sky, 1.0))\n"
    "    )",
    "    flux_err = np.sqrt(flux_variance(net_flux, ap.area, bkg_std, n_sky, noise_factor))",
)

# B/V 互匹配：参数化 + 敏感性打印
t = t.replace(
    "    idx_v, sep2d, _ = sky_b.match_to_catalog_sky(sky_v)\n"
    "    matched_idx = np.where(sep2d.arcsec <= 5.0)[0]\n"
    '    print(f"[检测] B 星数={len(det_b)}, V 星数={len(det_v)}, 双波段匹配={len(matched_idx)}")',
    "    idx_v, sep2d, _ = sky_b.match_to_catalog_sky(sky_v)\n"
    "    sep_as = sep2d.arcsec\n"
    "    matched_idx = np.where(sep_as <= args.bv_match_arcsec)[0]\n"
    '    print(f"[检测] B 星数={len(det_b)}, V 星数={len(det_v)}, 双波段匹配={len(matched_idx)}"\n'
    '          f" (半径 {args.bv_match_arcsec}\\")")\n'
    "    if len(sep_as):\n"
    '        print(f"[匹配] B/V 角距分位: 50%={np.percentile(sep_as, 50):.2f}\\"  "\n'
    '              f"90%={np.percentile(sep_as, 90):.2f}\\"  内数: "\n'
    '              f"3\\"={int((sep_as <= 3).sum())}, 5\\"={int((sep_as <= 5).sum())}, 8\\"={int((sep_as <= 8).sum())}")',
)

# 调用处传 noise_factor
t = t.replace(
    "    r_ap_b = find_optimal_aperture_cog(data_b, sat_b, fwhm_b)\n"
    "    r_ap_v = find_optimal_aperture_cog(data_v, sat_v, fwhm_v)",
    "    r_ap_b = find_optimal_aperture_cog(data_b, sat_b, fwhm_b, args.noise_factor)\n"
    "    r_ap_v = find_optimal_aperture_cog(data_v, sat_v, fwhm_v, args.noise_factor)",
)
t = t.replace(
    "    cand_phot_b = measure_positions(data_b, sat_b, cand_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b))\n"
    "    cand_phot_v = measure_positions(data_v, sat_v, cand_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v))",
    "    cand_phot_b = measure_positions(data_b, sat_b, cand_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor)\n"
    "    cand_phot_v = measure_positions(data_v, sat_v, cand_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor)",
)
t = t.replace(
    "    s_phot_b = measure_positions(data_b, sat_b, std_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b))\n"
    "    s_phot_v = measure_positions(data_v, sat_v, std_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v))",
    "    s_phot_b = measure_positions(data_b, sat_b, std_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor)\n"
    "    s_phot_v = measure_positions(data_v, sat_v, std_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor)",
)

# 输出加 calib_model
t = t.replace(
    '                "min_neighbor_px": round(min_sep, 1),',
    '                "min_neighbor_px": round(min_sep, 1),\n'
    '                "calib_model": "joint BV color term" if use_color_term else "single-band Z",\n'
    '                "noise_factor": args.noise_factor,',
)
p.write_text(t, encoding="utf-8")

# ---------------- annotate ----------------
p = pathlib.Path("sa92_annotate_stars.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    "from photutils.detection import DAOStarFinder\n",
    "from photutils.detection import DAOStarFinder\n\nfrom sa92_dao import make_dao\n",
)
t = t.replace(
    '    daofind = DAOStarFinder(fwhm=fwhm_hint, threshold=max(5.0, args.min_snr) * bg_std)',
    '    daofind = make_dao(fwhm_hint, max(5.0, args.min_snr) * bg_std, relaxed=True)',
)
p.write_text(t, encoding="utf-8")
print("patched: calibrate / pick_best10 / annotate")
