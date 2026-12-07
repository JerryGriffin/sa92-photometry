"""B2：给 preprocess 加子帧形状诊断（椭圆率/位置角），并支持 --check-only 只体检不叠加。"""
import pathlib
import re

p = pathlib.Path("sa92_preprocess_stack.py")
t = p.read_text(encoding="utf-8")

# ---- 1) 参数 ----
t = t.replace(
    '''    parser.add_argument(
        "--max-fwhm",''',
    '''    parser.add_argument(
        "--max-ellipticity",
        type=float,
        default=None,
        help="单帧允许的最大中值椭圆率 (0~1)。默认 None = 只告警不剔除；"
             "本项目 V 波段叠加图椭圆率 0.25，若设 0.15 会把 5 帧全剔掉，慎用",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只做逐帧质量体检（星数/FWHM/椭圆率/背景）并打印表格，不叠加",
    )
    parser.add_argument(
        "--qc-csv",
        type=Path,
        default=None,
        help="把逐帧体检结果写到 CSV（可选）",
    )
    parser.add_argument(
        "--max-fwhm",''',
)

# ---- 2) 椭圆率测量：加在 estimate_frame_quality 里 ----
old_fn = '''def estimate_frame_quality(image: np.ndarray) -> tuple[int, float, float, float]:'''
new_fn = '''def measure_shape(
    image: np.ndarray, sources, box: int = 12
) -> tuple[float, float, float]:
    """
    用二阶矩估计星像的中值椭圆率与位置角。

    返回 (椭圆率中值, 位置角中值(度), 位置角离散度(度))。
    椭圆率 = 1 - b/a（0 = 圆）。拖线会让它显著变大且 PA 一致；
    配准/旋转残差则 PA 随视场位置变化。
    """
    xcol, ycol = centroid_cols(sources)
    h, w = image.shape
    ells, pas = [], []
    for row in sources:
        x0 = int(round(row[xcol]))
        y0 = int(round(row[ycol]))
        if x0 - box < 0 or x0 + box + 1 > w or y0 - box < 0 or y0 + box + 1 > h:
            continue
        cut = image[y0 - box: y0 + box + 1, x0 - box: x0 + box + 1] - np.nanmedian(image)
        if not np.all(np.isfinite(cut)):
            continue
        cut = np.clip(cut, 0.0, None)
        total = float(cut.sum())
        if total <= 0:
            continue
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        cx = float((xx * cut).sum() / total)
        cy = float((yy * cut).sum() / total)
        vx = float(((xx - cx) ** 2 * cut).sum() / total)
        vy = float(((yy - cy) ** 2 * cut).sum() / total)
        vxy = float(((xx - cx) * (yy - cy) * cut).sum() / total)
        ev, evec = np.linalg.eigh([[vx, vxy], [vxy, vy]])
        if ev[1] <= 0:
            continue
        ells.append(1.0 - np.sqrt(max(ev[0], 1e-6) / ev[1]))
        pas.append(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
        if len(ells) >= 80:
            break
    if not ells:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(ells)), float(np.median(pas)), float(np.std(pas))


def estimate_frame_quality(image: np.ndarray) -> tuple[int, float, float, float]:'''
assert old_fn in t
t = t.replace(old_fn, new_fn)

# 在 FWHM 统计结束后返回椭圆率
t = t.replace(
    '''    if not fwhms:
        return len(sources), float("inf"), float(med_bg), float(std_bg)
    return len(sources), float(np.median(fwhms)), float(med_bg), float(std_bg)''',
    '''    if not fwhms:
        return len(sources), float("inf"), float(med_bg), float(std_bg)
    return len(sources), float(np.median(fwhms)), float(med_bg), float(std_bg)''',
)

# ---- 3) 主循环：多测一次形状并打印 ----
t = t.replace(
    '''        n_stars, fwhm, med_bg, std_bg = estimate_frame_quality(cal_clean)

        keep = (n_stars >= args.min_stars) and (fwhm <= args.max_fwhm)
        status = "保留" if keep else "剔除"
        print(
            f"[{status}] {path.name:28s} | 星数={n_stars:3d} | FWHM={fwhm:5.2f}px | "
            f"背景={med_bg:6.2f}±{std_bg:5.2f} | 饱和像元={int(np.sum(sat_mask))}"
        )''',
    '''        n_stars, fwhm, med_bg, std_bg = estimate_frame_quality(cal_clean)
        if n_stars > 0:
            ell, pa, pa_std = measure_shape(cal_clean, DAOStarFinder(
                fwhm=4.0, threshold=6.0 * std_bg
            )(np.nan_to_num(cal_clean - med_bg, nan=0.0)) or [])
        else:
            ell = pa = pa_std = float("nan")

        keep = (n_stars >= args.min_stars) and (fwhm <= args.max_fwhm)
        if args.max_ellipticity is not None and np.isfinite(ell) and ell > args.max_ellipticity:
            keep = False
        status = "保留" if keep else "剔除"
        trail = ""
        if np.isfinite(ell):
            trail = f"椭圆率={ell:4.2f} PA={pa:+6.1f}°(±{pa_std:4.0f})"
            if ell > 0.15 and pa_std < 25:
                trail += " ←疑似拖线"
        print(
            f"[{status}] {path.name:28s} | 星数={n_stars:3d} | FWHM={fwhm:5.2f}px | "
            f"背景={med_bg:6.2f}±{std_bg:5.2f} | 饱和像元={int(np.sum(sat_mask))} | {trail}"
        )
        qc_rows.append({
            "frame": path.name, "n_stars": n_stars, "fwhm_px": round(fwhm, 3),
            "bg_med": round(med_bg, 3), "bg_std": round(std_bg, 3),
            "ellipticity": round(ell, 4) if np.isfinite(ell) else None,
            "pa_deg": round(pa, 2) if np.isfinite(pa) else None,
            "pa_scatter_deg": round(pa_std, 2) if np.isfinite(pa_std) else None,
            "sat_pixels": int(np.sum(sat_mask)), "kept": keep,
        })''',
)

# 初始化 qc_rows
t = t.replace(
    "    calibrated_frames = []\n    sat_masks = []",
    "    qc_rows: list[dict] = []\n    calibrated_frames = []\n    sat_masks = []",
)

# check-only 提前返回（放在质量循环之后、参考帧之前）
t = t.replace(
    '''    if not calibrated_frames:
        print("[错误] 没有通过质量筛选的亮场帧，请放宽 --max-fwhm 或 --min-stars。", file=sys.stderr)
        return 1''',
    '''    if args.qc_csv is not None:
        import csv as _csv
        with open(args.qc_csv, "w", newline="", encoding="utf-8") as fh:
            wr = _csv.DictWriter(fh, fieldnames=list(qc_rows[0].keys()))
            wr.writeheader()
            wr.writerows(qc_rows)
        print(f"[体检] 逐帧结果已写出: {args.qc_csv}")

    if args.check_only:
        n_bad = sum(1 for r in qc_rows if not r["kept"])
        n_trail = sum(1 for r in qc_rows if (r["ellipticity"] or 0) > 0.15)
        print(f"\\n[体检] 共 {len(qc_rows)} 帧，质量不合格 {n_bad} 帧，疑似拖线 {n_trail} 帧；"
              f"--check-only 已启用，不执行叠加。")
        return 0

    if not calibrated_frames:
        print("[错误] 没有通过质量筛选的亮场帧，请放宽 --max-fwhm 或 --min-stars。", file=sys.stderr)
        return 1''',
)

p.write_text(t, encoding="utf-8")
print("preprocess: B2 就绪")
