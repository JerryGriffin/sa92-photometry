import os
import urllib.parse
import urllib.request

# 需要走代理时设置环境变量，例如 SA92_PROXY=http://host:port；不设置则用系统默认
PROXY = os.environ.get("SA92_PROXY", "")
op = (urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
      if PROXY else urllib.request.build_opener())
op.addheaders = [("User-Agent", "sa92-photometry/1.0")]

probes = [
    "https://simbad.cds.unistra.fr/",
    "https://simbad.cds.unistra.fr/simbad/",
    "https://simbad.u-strasbg.fr/simbad/sim-id?Ident=HD+5434&output.format=ASCII",
    "https://vizier.cds.unistra.fr/",
    "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
]

for u in probes:
    try:
        r = op.open(u, timeout=25)
        body = r.read()
        print(f"{r.status}  {len(body):7d}  {u[:72]}")
    except Exception as e:
        code = getattr(e, "code", type(e).__name__)
        print(f"ERR {code}  {u[:72]}")

# VizieR TAP 小查询：APASS9 在 SA92 场内的 V 星等（前 5 行）
adql = ("SELECT TOP 5 recno, RAJ2000, DEJ2000, Vmag, Bmag "
        "FROM \"II/336/apass9\" "
        "WHERE 1=CONTAINS(POINT('ICRS',RAJ2000,DEJ2000),CIRCLE('ICRS',14.0,0.4,0.15))=1")
q = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                            "FORMAT": "csv", "QUERY": adql})
url = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?" + q
print("\n--- VizieR TAP / APASS9 小查询 ---")
try:
    r = op.open(url, timeout=60)
    print(r.status)
    print(r.read().decode("utf-8", "replace")[:600])
except Exception as e:
    print("ERR", getattr(e, "code", type(e).__name__))
    try:
        print(e.read().decode("utf-8", "replace")[:400])
    except Exception:
        pass
