import pathlib

# ---------- 1) measure_positions 增加 apcorr ----------
p = pathlib.Path("sa92_photometry.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    """    r_out: float,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
) -> pd.DataFrame:""",
    """    r_out: float,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    apcorr: float = 0.0,
    apcorr_err: float = 0.01,
) -> pd.DataFrame:""",
)
t = t.replace(
    """    valid_flux = net_flux > 0
    m_inst = np.where(valid_flux, -2.5 * np.log10(np.maximum(net_flux, 1e-12)), np.nan)
    m_inst_err = np.where(valid_flux & (snr > 0), 1.085736 / snr, np.nan)""",
    """    valid_flux = net_flux > 0
    # 孔径改正：把 r_ap 内的流量补到 ~4×FWHM 的总流量（见 choose_aperture）
    m_inst = np.where(valid_flux, -2.5 * np.log10(np.maximum(net_flux, 1e-12)), np.nan) + apcorr
    m_inst_err = np.where(valid_flux & (snr > 0),
                          np.sqrt((1.085736 / np.maximum(snr, 1e-12)) ** 2 + apcorr_err ** 2), np.nan)""",
)
p.write_text(t, encoding="utf-8")
print("measure_positions: +apcorr")

# ---------- 2) calibrate ----------
p = pathlib.Path("sa92_photometry_calibrate.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    """    centroid_cols, extract_band_mag_and_err, find_optimal_aperture_cog,
    fit_zeropoint, measure_positions, parse_catalog_skycoords,
    detect_sources,""",
    """    centroid_cols, choose_aperture, extract_band_mag_and_err, find_optimal_aperture_cog,
    fit_zeropoint, measure_positions, parse_catalog_skycoords,
    detect_sources,""",
)
t = t.replace(
    """    parser.add_argument(
        "--aperture-radius",""",
    """    parser.add_argument(
        "--aperture-rule",
        type=str,
        default="fwhm",
        choices=["fwhm", "cog"],
        help="孔径规则: fwhm = factor×FWHM 并做孔径改正 (默认)；cog = 旧的 SNR/平台判据",
    )
    parser.add_argument(
        "--aperture-factor",
        type=float,
        default=2.5,
        help="--aperture-rule fwhm 时的倍数 (默认 2.5)",
    )
    parser.add_argument(
        "--aperture-radius",""",
)
t = t.replace(
    """    r_ap = (
        float(args.aperture_radius)
        if args.aperture_radius is not None
        else find_optimal_aperture_cog(data, sat_mask, fwhm_hint, cog_plot, args.noise_factor)
    )""",
    """    if args.aperture_radius is not None:
        r_ap, apcorr = float(args.aperture_radius), 0.0
        print(f"[孔径] 手动指定 r={r_ap:.2f}px（未做孔径改正）")
    else:
        ap_info = choose_aperture(
            data, sat_mask, fwhm_hint,
            rule=args.aperture_rule, factor=args.aperture_factor,
            out_plot=cog_plot, noise_factor=args.noise_factor,
        )
        r_ap, apcorr = ap_info["r_ap"], ap_info["apcorr"]""",
)
t = t.replace(
    "std_phot = measure_positions(data, sat_mask, std_xy, r_ap, r_in, r_out, args.noise_factor)",
    "std_phot = measure_positions(data, sat_mask, std_xy, r_ap, r_in, r_out, args.noise_factor, apcorr)",
)
t = t.replace(
    "tphot = measure_positions(data, sat_mask, txy, r_ap, r_in, r_out, args.noise_factor)",
    "tphot = measure_positions(data, sat_mask, txy, r_ap, r_in, r_out, args.noise_factor, apcorr)",
)
t = t.replace(
    'std_phot["r_center_px"] = np.hypot(std_phot["x"] - w / 2.0, std_phot["y"] - h / 2.0)',
    'std_phot["r_center_px"] = np.hypot(std_phot["x"] - w / 2.0, std_phot["y"] - h / 2.0)\n'
    '    std_phot["aper_corr"] = apcorr\n'
    '    std_phot["aperture_px"] = r_ap',
)
p.write_text(t, encoding="utf-8")
print("calibrate: choose_aperture + apcorr")

# ---------- 3) pick_best10 ----------
p = pathlib.Path("sa92_pick_best10.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    """    centroid_cols, extract_band_mag_and_err, find_optimal_aperture_cog,
    fit_zeropoint, load_band_data, measure_positions, parse_catalog_skycoords,
    robust_linear_fit, detect_sources,""",
    """    centroid_cols, choose_aperture, extract_band_mag_and_err, find_optimal_aperture_cog,
    fit_zeropoint, load_band_data, measure_positions, parse_catalog_skycoords,
    robust_linear_fit, detect_sources,""",
)
t = t.replace(
    """    r_ap_b = find_optimal_aperture_cog(data_b, sat_b, fwhm_b, noise_factor=args.noise_factor)
    r_ap_v = find_optimal_aperture_cog(data_v, sat_v, fwhm_v, noise_factor=args.noise_factor)
    print(f"[孔径] B={r_ap_b:.2f}px, V={r_ap_v:.2f}px")""",
    """    ap_b = choose_aperture(data_b, sat_b, fwhm_b, rule=args.aperture_rule,
                           factor=args.aperture_factor, noise_factor=args.noise_factor)
    ap_v = choose_aperture(data_v, sat_v, fwhm_v, rule=args.aperture_rule,
                           factor=args.aperture_factor, noise_factor=args.noise_factor)
    r_ap_b, apcorr_b = ap_b["r_ap"], ap_b["apcorr"]
    r_ap_v, apcorr_v = ap_v["r_ap"], ap_v["apcorr"]
    print(f"[孔径] B={r_ap_b:.2f}px (校正 {apcorr_b:+.3f} mag), "
          f"V={r_ap_v:.2f}px (校正 {apcorr_v:+.3f} mag)")""",
)
t = t.replace(
    "cand_phot_b = measure_positions(data_b, sat_b, cand_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor)",
    "cand_phot_b = measure_positions(data_b, sat_b, cand_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor, apcorr_b)",
)
t = t.replace(
    "cand_phot_v = measure_positions(data_v, sat_v, cand_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor)",
    "cand_phot_v = measure_positions(data_v, sat_v, cand_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor, apcorr_v)",
)
t = t.replace(
    "s_phot_b = measure_positions(data_b, sat_b, std_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor)",
    "s_phot_b = measure_positions(data_b, sat_b, std_xy_b, r_ap_b, max(r_ap_b + 4.0, 3.5 * fwhm_b), max(r_ap_b + 10.0, 5.5 * fwhm_b), args.noise_factor, apcorr_b)",
)
t = t.replace(
    "s_phot_v = measure_positions(data_v, sat_v, std_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor)",
    "s_phot_v = measure_positions(data_v, sat_v, std_xy_v, r_ap_v, max(r_ap_v + 4.0, 3.5 * fwhm_v), max(r_ap_v + 10.0, 5.5 * fwhm_v), args.noise_factor, apcorr_v)",
)
t = t.replace(
    """    parser.add_argument("--noise-factor", type=float, default=DEFAULT_NOISE_FACTOR,
                        help=f"误差模型的乘性超定项 η (默认 {DEFAULT_NOISE_FACTOR}；0 = 旧模型)")""",
    """    parser.add_argument("--noise-factor", type=float, default=DEFAULT_NOISE_FACTOR,
                        help=f"误差模型的乘性超定项 η (默认 {DEFAULT_NOISE_FACTOR}；0 = 旧模型)")
    parser.add_argument("--aperture-rule", default="fwhm", choices=["fwhm", "cog"],
                        help="孔径规则 (默认 fwhm = factor×FWHM + 孔径改正)")
    parser.add_argument("--aperture-factor", type=float, default=2.5)""",
)
t = t.replace(
    '                "noise_factor": args.noise_factor,',
    '                "noise_factor": args.noise_factor,\n'
    '                "aperture_B_px": round(r_ap_b, 2),\n'
    '                "aperture_V_px": round(r_ap_v, 2),\n'
    '                "aper_corr_B": round(apcorr_b, 4),\n'
    '                "aper_corr_V": round(apcorr_v, 4),',
)
p.write_text(t, encoding="utf-8")
print("pick_best10: choose_aperture + apcorr")
