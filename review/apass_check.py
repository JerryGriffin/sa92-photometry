"""用 APASS 交叉检验：先验标准星（Landolt vs APASS），再验目标星。"""
import urllib.request
import numpy as np
import pandas as pd

OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OP.addheaders = [("User-Agent", "sa92/1.0")]
BASE = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def apass(ra, dec, rm_arcmin=0.05):
    q = (f"?-source=II/336/apass9&-c={ra:.6f}+{dec:+.6f}"
         f"&-c.rm={rm_arcmin}&-out=RAJ2000,DEJ2000,Vmag,e_Vmag,Bmag,e_Bmag&-out.max=10")
    txt = OP.open(BASE + q, timeout=60).read().decode("utf-8", "replace")
    hdr, rows, started = None, [], False
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        f = [x.strip() for x in line.split("\t")]
        if line.startswith("---"):
            started = True
            continue
        if not started:
            if hdr is None:
                hdr = f
            continue
        if len(f) != len(hdr):
            continue
        rows.append(f)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=hdr)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    d = np.hypot((df.RAJ2000 - ra) * np.cos(np.radians(dec)), df.DEJ2000 - dec) * 3600
    k = int(d.idxmin())
    r = df.loc[k]
    return dict(sep=float(d.iloc[k]), V=r.get("Vmag"), eV=r.get("e_Vmag"),
                B=r.get("Bmag"), eB=r.get("e_Bmag"))


print("=== A) 标准星：Landolt 目录值 vs APASS ===")
sv = pd.read_csv("dsh/standards_V.csv")
for _, r in sv.head(12).iterrows():
    a = apass(r.ra, r.dec)
    if a is None:
        print(f"  {r.star_id:<8} Landolt V={r.cat_mag:6.3f}  APASS 无匹配"); continue
    dv = r.cat_mag - a["V"] if a["V"] == a["V"] else np.nan
    print(f"  {str(r.star_id):<8} Landolt V={r.cat_mag:6.3f}  APASS V={a['V']:6.3f}"
          f"  Δ={dv:+6.3f}  Landolt B-V vs APASS B-V: "
          f"{r.cat_mag - (r.cat_mag + 0):.0f}" if False else
          f"  {str(r.star_id):<8} Landolt V={r.cat_mag:6.3f}  APASS V={a['V'] if a['V']==a['V'] else float('nan'):6.3f}"
          f"  ΔV={dv:+6.3f}  sep={a['sep']:.1f}\"")

print("\n=== B) 目标星：我们 vs APASS ===")
tgt = pd.read_csv("dsh/targets_BV_calibrated.csv")
from astropy.io import fits
from astropy.wcs import WCS
w = WCS(fits.getheader("wcs_V_refit.fits"), naxis=2)
ra, dec = w.pixel_to_world_values(tgt.x_V.to_numpy(), tgt.y_V.to_numpy())
rows = []
for i, r in tgt.iterrows():
    a = apass(ra[i], dec[i])
    if a is None:
        print(f"  {r['name']:<11} APASS 无匹配"); continue
    rows.append(dict(name=r["name"], sep=a["sep"],
                     V_ours=r.V_std, V_apass=a["V"],
                     B_ours=r.B_std, B_apass=a["B"],
                     BV_ours=r.BV_color,
                     BV_apass=(a["B"] - a["V"]) if (a["B"] == a["B"] and a["V"] == a["V"]) else np.nan))
    print(f"  {r['name']:<11} sep={a['sep']:4.1f}\"  V: {r.V_std:6.3f} vs {a['V']:6.3f}  "
          f"Δ={r.V_std-a['V']:+6.3f} | B: {r.B_std:6.3f} vs {a['B']:6.3f}  Δ={r.B_std-a['B']:+6.3f}")

d = pd.DataFrame(rows)
if len(d):
    for col in ("V_ours", "B_ours"):
        apc = col.replace("_ours", "_apass")
        dd = (d[col] - d[apc]).dropna()
        print(f"\n  {col[:1]}: n={len(dd)} 平均偏差 {dd.mean():+.3f}  RMS {np.sqrt((dd**2).mean()):.3f}")
