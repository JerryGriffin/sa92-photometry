"""直连测试：不设任何代理，逐台测 TCP 与 HTTPS，找出到底哪些天文服务能直连。"""
import socket
import ssl
import time
import urllib.request

# 显式禁用代理
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OPENER.addheaders = [("User-Agent", "sa92-direct-test/1.0")]

TARGETS = [
    ("百度（对照）",            "www.baidu.com", 443, "https://www.baidu.com"),
    ("GitHub（对照）",          "github.com", 443, "https://github.com"),
    ("CDS 根",                  "cds.unistra.fr", 443, "https://cds.unistra.fr"),
    ("VizieR",                  "vizier.cds.unistra.fr", 443, "https://vizier.cds.unistra.fr/"),
    ("SIMBAD",                  "simbad.cds.unistra.fr", 443, "https://simbad.cds.unistra.fr/"),
    ("SIMBAD (u-strasbg)",      "simbad.u-strasbg.fr", 443, "https://simbad.u-strasbg.fr/simbad/"),
    ("VizieR TAP",              "tapvizier.cds.unistra.fr", 443, "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"),
    ("China-VO VizieR",         "vizier.china-vo.org", 443, "https://vizier.china-vo.org/"),
    ("China-VO 主站",           "china-vo.org", 443, "https://www.china-vo.org/"),
    ("VizieR CFA",              "vizier.cfa.harvard.edu", 443, "https://vizier.cfa.harvard.edu/"),
    ("SIMBAD Harvard",          "simbad.harvard.edu", 443, "https://simbad.harvard.edu/"),
    ("VizieR NAOJ",             "vizier.nao.ac.jp", 443, "https://vizier.nao.ac.jp/"),
    ("VizieR IDIA",             "vizier.idia.ac.za", 443, "https://vizier.idia.ac.za/"),
    ("ESA Gaia Archive",        "gea.esac.esa.int", 443, "https://gea.esac.esa.int/tap-server/tap"),
    ("HEASARC (NASA)",          "heasarc.gsfc.nasa.gov", 443, "https://heasarc.gsfc.nasa.gov/"),
    ("IRSA (Caltech)",          "irsa.ipac.caltech.edu", 443, "https://irsa.ipac.caltech.edu/"),
]


def tcp(host: str, port: int, ms: int = 5000) -> tuple[bool, float]:
    t0 = time.time()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(ms / 1000.0)
    try:
        s.connect((host, port))
        return True, time.time() - t0
    except Exception:
        return False, time.time() - t0
    finally:
        s.close()


def https(url: str, sec: int = 10) -> tuple[str, int, float]:
    t0 = time.time()
    try:
        r = OPENER.open(url, timeout=sec)
        return f"HTTP {r.status}", len(r.read()), time.time() - t0
    except Exception as e:
        code = getattr(e, "code", type(e).__name__)
        return f"{code}", 0, time.time() - t0


print(f"{'服务':<22}{'TCP':>6}{'t(s)':>7}   {'HTTPS':<22}{'bytes':>8}{'t(s)':>7}")
print("-" * 80)
results = []
for name, host, port, url in TARGETS:
    ok, dt = tcp(host, port)
    if not ok:
        print(f"{name:<22}{'✗':>6}{dt:7.1f}   {'—':<22}{'':>8}")
        results.append((name, False, None))
        continue
    st, n, dt2 = https(url)
    print(f"{name:<22}{'✓':>6}{dt:7.1f}   {st:<22}{n:8d}{dt2:7.1f}")
    results.append((name, True, st))

print()
ok_any = [r for r in results if r[1] and r[2] and str(r[2]).startswith("HTTP 2")]
print(f"可直连并返回 200 的服务: {len(ok_any)} 个")
for r in ok_any:
    print("  -", r[0])
