"""查询 SIMBAD，取 10 颗目标星的 V/B（外部验证用）。

需要走代理时设置环境变量，例如 SA92_PROXY=http://host:port；不设置则用系统默认。
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

PROXY = os.environ.get("SA92_PROXY", "")
OPENER = (urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
          if PROXY else urllib.request.build_opener())
OPENER.addheaders = [("User-Agent", "sa92-photometry/1.0 (contact: local)")]

TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"


def tap(adql: str, timeout: int = 60) -> str:
    q = urllib.parse.urlencode({"request": "doQuery", "lang": "adql",
                                "format": "csv", "query": adql})
    with OPENER.open(f"{TAP}?{q}", timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


rows = list(csv.DictReader(open("dsh/best10_BV_calibrated.csv", encoding="utf-8")))
out = []
for r in rows:
    ra, dec = float(r["ra"]), float(r["dec"])
    adql = (
        "SELECT TOP 1 b.main_id, b.ra, b.dec, f.V, f.B "
        "FROM basic AS b JOIN allfluxes AS f ON b.oid = f.oidref "
        f"WHERE 1=CONTAINS(POINT('ICRS', b.ra, b.dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.0015))=1"
    )
    try:
        txt = tap(adql)
        lines = [ln for ln in txt.strip().splitlines() if ln]
        if len(lines) >= 2:
            head = lines[0].split(",")
            vals = lines[1].split(",")
            d = dict(zip(head, vals))
            out.append((r["name"], r["V_std"], r["B_std"],
                        d.get("V", ""), d.get("B", ""), d.get("main_id", "")))
        else:
            out.append((r["name"], r["V_std"], r["B_std"], "", "", "NO-MATCH"))
    except Exception as e:
        out.append((r["name"], r["V_std"], r["B_std"], "", "", f"ERR:{type(e).__name__}"))
    time.sleep(0.4)

print(f"{'name':<12}{'V_ours':>8}{'B_ours':>8}{'V_simbad':>10}{'B_simbad':>10}  {'main_id'}")
print("-" * 78)
for n, vo, bo, vs, bs, mid in out:
    print(f"{n:<12}{vo:>8}{bo:>8}{vs:>10}{bs:>10}  {mid}")

# 差值与统计
pairs = [(float(vo), float(vs)) for _, vo, _, vs, _, _ in out if vs not in ("", None)]
if pairs:
    dv = [a - b for a, b in pairs]
    print(f"\nV 差值 (ours - SIMBAD): n={len(dv)}  mean={sum(dv)/len(dv):+.3f}  "
          f"rms={(sum(d*d for d in dv)/len(dv))**0.5:.3f}")
