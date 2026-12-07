import pathlib

src = pathlib.Path("sa92_wcs_refine.py").read_text(encoding="utf-8")
head = src.split("def main() -> int:")[0]

new_main = '''def main() -> int:
    args = parse_args()
    data, _, wcs, fwhm = load_band_data(args.image, None, args.wcs)
    h, w = data.shape
    det = detect_xy(data, fwhm, args.detect_threshold)

    cat = pd.read_csv(args.catalog)
    coords = parse_catalog_skycoords(cat)
    px, py = wcs.world_to_pixel(coords)
    good = (np.isfinite(px) & np.isfinite(py) & (px > 10) & (px < w - 10)
            & (py > 10) & (py < h - 10))
    p_cat = np.column_stack([px[good], py[good]])

    # --- 第一段：候选平移投票（小型 RANSAC） ---
    shift, inl, _ = ransac_shift(p_cat, det, args.match_px)
    print(f"[粗匹配] 投出平移 = ({shift[0]:+.2f}, {shift[1]:+.2f}) px"
          f" = ({shift[0] * 2.6:+.1f}\\", {shift[1] * 2.6:+.1f}\\")，"
          f"内点 {int(inl.sum())}/{len(p_cat)}")

    # --- 第二段：补偿平移后紧半径匹配 ---
    p_cat_s = p_cat + shift
    ci, di = mutual_pairs(p_cat_s, det, args.refine_px)
    if len(ci) < 6:
        print(f"[错误] 平移后只匹配到 {len(ci)} 对。", file=sys.stderr)
        return 1

    m = np.ones(len(ci), bool)
    if args.model == "translation":
        # 纯平移：对 SIP 是**精确**可写的（只改 CRPIX），
        # 本项目实测纯平移残差 0.39 px，与完整仿射（0.30 px）几乎一样。
        for _ in range(5):
            d_now = det[di] - p_cat_s[ci]
            b_s = np.median(d_now[m], axis=0)
            res = np.hypot(*(d_now - b_s).T)
            new = res <= 3.0 * max(np.sqrt(np.mean(res[m] ** 2)), 0.10)
            if np.array_equal(new, m) or new.sum() < 6:
                break
            m = new
        a = np.array([[1.0, 0.0, b_s[0]], [0.0, 1.0, b_s[1]]])
    else:
        for _ in range(5):
            a = fit_affine(p_cat_s[ci][m], det[di][m], args.model == "similarity")
            pred = np.column_stack([p_cat_s[ci], np.ones(len(ci))]) @ a.T
            res = np.hypot(*(det[di] - pred).T)
            rms = np.sqrt(np.mean(res[m] ** 2))
            new = res <= 3.0 * max(rms, 0.10)
            if np.array_equal(new, m) or new.sum() < 6:
                break
            m = new
        a = fit_affine(p_cat_s[ci][m], det[di][m], args.model == "similarity")

    # 总映射 p_det = A·p_old + b_total
    b_total = a[:, 2] + a[:, :2] @ shift
    pred_all = np.column_stack([p_cat[ci], np.ones(len(ci))]) @ np.column_stack([a[:, :2], b_total]).T
    after = np.hypot(*(det[di] - pred_all).T)
    before = np.hypot(*(det[di] - p_cat[ci]).T)

    p_center = np.array([w / 2.0, h / 2.0])
    d_center = (a[:, :2] - np.eye(2)) @ p_center + b_total
    rot = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    scale_ratio = float(np.sqrt(abs(np.linalg.det(a[:, :2]))))

    print(f"[拟合] 匹配 {len(ci)} 对，进入拟合 {int(m.sum())} 对（模型: {args.model}）")
    print(f"  中心位移   = ({d_center[0]:+.3f}, {d_center[1]:+.3f}) px"
          f" = ({d_center[0] * 2.6:+.2f}\\", {d_center[1] * 2.6:+.2f}\\")")
    if args.model != "translation":
        print(f"  旋转/尺度  = {rot:+.4f}° / {scale_ratio:.6f}")
    print(f"  改前残差   : 中位 {np.median(before):.2f} px（{np.median(before) * 2.6:.1f}\\"）")
    print(f"  改后残差   : 中位 {np.median(after[m]):.2f} px（{np.median(after[m]) * 2.6:.1f}\\"），"
          f"RMS {np.sqrt(np.mean(after[m] ** 2)):.2f} px")

    # --- 换算成新的 CRPIX / CD ---
    with fits.open(args.wcs) as hdul:
        hdr = hdul[0].header.copy()
    crpix = np.array([hdr["CRPIX1"], hdr["CRPIX2"]], float)
    cd = np.array([[hdr.get("CD1_1", 0.0), hdr.get("CD1_2", 0.0)],
                   [hdr.get("CD2_1", 0.0), hdr.get("CD2_2", 0.0)]], float)
    if not np.any(cd):
        print("[错误] 头文件缺少 CD 矩阵，暂不支持 CDELT 形式。", file=sys.stderr)
        return 1
    had_sip = str(hdr.get("CTYPE1", "")).endswith("SIP") or "A_ORDER" in hdr

    if args.model == "translation":
        new_crpix = crpix + b_total          # 对 SIP 精确
        new_cd = cd
    else:
        new_crpix = a[:, :2] @ crpix + b_total
        new_cd = cd @ np.linalg.inv(a[:, :2])
        if had_sip:
            print("[警告] 该 WCS 含 SIP，仿射/相似变换无法精确写入（SIP 以 CRPIX 为基准）；"
                  "建议用 --model translation，或重新解算 WCS。", file=sys.stderr)

    hdr["CRPIX1"] = float(new_crpix[0])
    hdr["CRPIX2"] = float(new_crpix[1])
    hdr["CD1_1"], hdr["CD1_2"] = float(new_cd[0, 0]), float(new_cd[0, 1])
    hdr["CD2_1"], hdr["CD2_2"] = float(new_cd[1, 0]), float(new_cd[1, 1])
    hdr["NAXIS"], hdr["NAXIS1"], hdr["NAXIS2"] = 2, int(hdr.get("NAXIS1", w)), int(hdr.get("NAXIS2", h))
    hdr["WCSFIT"] = (float(np.median(after[m])), "median residual after refit (pixel)")
    hdr["WCSMODEL"] = (args.model, "refit model (translation keeps SIP exact)")
    hdr["HISTORY"] = (f"WCS refit from {args.catalog.name}: {int(m.sum())} stars, "
                      f"model={args.model}, center shift=({d_center[0]:+.2f},{d_center[1]:+.2f}) px")

    out = args.out_wcs or Path(str(args.wcs).replace(".fits", "_refit.fits"))
    fits.PrimaryHDU(header=hdr).writeto(out, overwrite=True)
    print(f"[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

# 参数：把 --similarity 换成 --model
head = head.replace(
    '''    p.add_argument("--similarity", action="store_true",
                   help="只拟合旋转+尺度+平移（4 参数），默认拟合完整仿射（6 参数）")''',
    '''    p.add_argument("--model", choices=["translation", "similarity", "affine"],
                   default="translation",
                   help="改正模型：translation(默认, 只改 CRPIX, 对 SIP 精确) / "
                        "similarity(旋转+尺度+平移) / affine(6 参数)")''',
)

pathlib.Path("sa92_wcs_refine.py").write_text(head + new_main, encoding="utf-8")
print("rewritten main()")
