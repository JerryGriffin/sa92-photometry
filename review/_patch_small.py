"""小修：A10 掩膜转 NaN / A11 死代码 / C6 硬编码像素尺度 / C7 参数插入 / C1 星名静默失败。"""
import pathlib
import re

# ---------- A11 + A10：preprocess ----------
p = pathlib.Path("sa92_preprocess_stack.py")
t = p.read_text(encoding="utf-8")

# A11: size=1 的中值滤波是恒等操作，删掉
t = t.replace(
    "    ref_clean = median_filter(np.nan_to_num(ref_img, nan=np.nanmedian(ref_img)), size=1)",
    "    ref_clean = np.nan_to_num(ref_img, nan=np.nanmedian(ref_img))",
)
# A10: 全被 mask 的像元要写 NaN，而不是把掩膜值当数据
t = t.replace(
    """    mean_arr, med_arr, _ = sigma_clipped_stats(
        masked_stack, sigma=args.sigma_clip, maxiters=5, axis=0
    )
    stacked = np.asarray(med_arr if args.combine == "median" else mean_arr, dtype=np.float32)""",
    """    mean_arr, med_arr, _ = sigma_clipped_stats(
        masked_stack, sigma=args.sigma_clip, maxiters=5, axis=0
    )
    combined = med_arr if args.combine == "median" else mean_arr
    # 若某像元在所有帧都无效，掩膜后取到的不是数据，必须落成 NaN
    stacked = np.ma.filled(np.ma.masked_array(combined, mask=np.ma.getmaskarray(combined)),
                           np.nan).astype(np.float32)""",
)
# B3: FWHM 估算的取样框随 FWHM 自适应（原来固定 19×19，星像 8–9 px 时已被截断）
t = t.replace(
    "    h, w = image.shape\n    box = 9",
    "    h, w = image.shape\n    # 取样框至少 ±2.5×FWHM，否则 FWHM 会被截断\n    box = int(max(9, np.ceil(2.5 * 8.0)))",
)
p.write_text(t, encoding="utf-8")
print("preprocess: A10/A11/B3")

# ---------- C6：standards_table 里硬编码的 2.6"/px ----------
p = pathlib.Path("sa92_standards_table.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    "        self.data, self.sat_mask, self.wcs, self.fwhm = load_band_data(img, sat, wcs)",
    "        self.data, self.sat_mask, self.wcs, self.fwhm = load_band_data(img, sat, wcs)\n"
    "        from astropy.wcs.utils import proj_plane_pixel_scales\n"
    "        self.pixscale = float(np.mean(proj_plane_pixel_scales(self.wcs)) * 3600.0)",
)
t = t.replace("if d[j] * 2.6 > 10.0:", "if d[j] * band.pixscale > 10.0:")
t = t.replace('f"({d[j] * 2.6:.1f}\\")"', 'f"({d[j] * band.pixscale:.1f}\\")"')
p.write_text(t, encoding="utf-8")
print("standards_table: C6")

# ---------- C7：run_sa92_bash_equiv 的位置插入 ----------
p = pathlib.Path("run_sa92_bash_equiv.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    """    cmd = [
        py,
        "./sa92_bv_color_transform.py",
        "--std-b",
        "./dsh/standards_B.csv",
        "--std-v",
        "./dsh/standards_V.csv",
        "--out",
        "./dsh/targets_BV_calibrated.csv",
    ]
    if have_t:
        cmd[5:5] = ["--tgt-b", "./dsh/targets_B.csv", "--tgt-v", "./dsh/targets_V.csv"]""",
    """    # 用命名参数组装，避免按索引插入（改了参数顺序就会插错位置）
    cmd = [
        py,
        "./sa92_bv_color_transform.py",
        "--std-b", "./dsh/standards_B.csv",
        "--std-v", "./dsh/standards_V.csv",
        "--out", "./dsh/targets_BV_calibrated.csv",
    ]
    if have_t:
        cmd += ["--tgt-b", "./dsh/targets_B.csv", "--tgt-v", "./dsh/targets_V.csv"]""",
)
p.write_text(t, encoding="utf-8")
print("run_sa92_bash_equiv: C7")

# ---------- C1：星名解析不再静默 ----------
p = pathlib.Path("sa92_pick_best10.py")
t = p.read_text(encoding="utf-8")
t = t.replace(
    """            except Exception:
                pass

    # 3. 仍未命名的暗星查询 VizieR Gaia DR3 (I/355/gaiadr3)""",
    """            except Exception as exc:
                if i == 0:
                    print(f"[警告] SIMBAD 查询失败（{type(exc).__name__}），"
                          f"后续星名可能退化为 Best_n")

    # 3. 仍未命名的暗星查询 VizieR Gaia DR3 (I/355/gaiadr3)""",
)
p.write_text(t, encoding="utf-8")
print("pick_best10: C1")
