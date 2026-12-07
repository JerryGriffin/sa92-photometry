"""修正版外部验证：坐标取自当前（精修 WCS）的星像位置，并输出匹配角距。"""
import pathlib
import re

p = pathlib.Path("sa92_validate_apass.py")
t = p.read_text(encoding="utf-8")

# 1) 坐标来源：x_V/y_V + 精修 WCS
t = t.replace(
    '''    if "ra" not in tgt.columns:
        coords = pd.read_csv(Path("dsh/targets.csv"))
        tgt = tgt.merge(coords[["name", "ra", "dec"]], on="name", how="left")
        if tgt["ra"].isna().any():
            print("[错误] 有目标星缺少坐标，无法查询", file=sys.stderr)
            return 1''',
    '''    # 用当前精修 WCS 从星像位置反算天球坐标（targets.csv 里的 ra/dec 是旧 WCS 时代的）
    from astropy.io import fits
    from astropy.wcs import WCS
    if "x_V" in tgt.columns:
        wv = WCS(fits.getheader("wcs_V_refit.fits"), naxis=2)
        ra, dec = wv.pixel_to_world_values(tgt["x_V"].to_numpy(), tgt["y_V"].to_numpy())
        tgt["ra"], tgt["dec"] = ra, dec
    else:
        coords = pd.read_csv(Path("dsh/targets.csv"))
        tgt = tgt.merge(coords[["name", "ra", "dec"]], on="name", how="left")''',
)

# 2) 输出匹配角距
t = t.replace(
    '''            "dV": r["V_std"] - v, "dB": r["B_std"] - b,''',
    '''            "dV": r["V_std"] - v, "dB": r["B_std"] - b,
            "sep_arcsec": float(dist.iloc[0]) if "dist" in dir() else np.nan,''',
)
t = t.replace(
    '''        if "RAJ2000" in df.columns:
            dist = np.hypot((df["RAJ2000"] - ra) * np.cos(np.radians(dec)), df["DEJ2000"] - dec) * 3600
            df = df.loc[[int(dist.idxmin())]]''',
    '''        dist = np.hypot((df["RAJ2000"] - ra) * np.cos(np.radians(dec)),
                        df["DEJ2000"] - dec) * 3600
        k = int(dist.idxmin())
        sep = float(dist.iloc[k])
        df = df.loc[[k]]''',
)

# 3) 打印时带上角距
t = t.replace(
    '''        print(f"{r['name']:<12}{r['V_ours']:8.3f}{vs}{dvs} {r['B_ours']:8.3f}{bs}{dbs}"
              f"  {int(r.get('n_apass', 0) or 0)}")''',
    '''        sep = r.get("sep_arcsec", np.nan)
        print(f"{r['name']:<12}{r['V_ours']:8.3f}{vs}{dvs} {r['B_ours']:8.3f}{bs}{dbs}"
              f"  {sep:5.1f}\\"" if np.isfinite(sep) else
              f"{r['name']:<12}{r['V_ours']:8.3f}{vs}{dvs} {r['B_ours']:8.3f}{bs}{dbs}")''',
)
t = t.replace('''{'B_ours':>8}{'B_APASS':>9}{'dB':>7}  n''', '''{'B_ours':>8}{'B_APASS':>9}{'dB':>7}   sep''')
p.write_text(t, encoding="utf-8")
print("patched")
