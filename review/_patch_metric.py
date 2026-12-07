import pathlib

p = pathlib.Path("sa92_photometry_calibrate.py")
t = p.read_text(encoding="utf-8")

old = """    d = np.hypot(px[in_fov][:, None] - det_xy[None, :, 0],
                 py[in_fov][:, None] - det_xy[None, :, 1]).min(1)
    med_as = float(np.median(d) * scale)"""
new = """    d = np.hypot(px[in_fov][:, None] - det_xy[None, :, 0],
                 py[in_fov][:, None] - det_xy[None, :, 1]).min(1)
    # 星表里总有一些星在本波段根本没被检出，它们的"最近邻"距离是随机的，
    # 直接取中位数会把 WCS 误差淹没。取距离最小的那一半再取中位数。
    k = max(5, len(d) // 2)
    med_as = float(np.median(np.sort(d)[:k]) * scale)"""
if old in t:
    t = t.replace(old, new)
    print("block1 ok")
else:
    print("block1 已应用或未匹配")

old2 = "{wcs_med / max(pixscale, 1e-6):.2f} px)\""
new2 = "{wcs_med / max(pixscale, 1e-6):.2f} px, 已检出星)\""
if old2 in t:
    t = t.replace(old2, new2)
    print("block2 ok")
else:
    print("block2 未匹配")

p.write_text(t, encoding="utf-8")
