"""bash 等价执行器：本机无 bash (WSL 未安装 / 无 Git Bash)，故逐行复刻用户给出的 bash 脚本。

只做 bash 那几行做的事：mkdir -p / [ -f ] 条件拼接参数 / 依次运行 python / ls -lh。

路径口径（与 sa92_run_all.py 一致，别再出现 sa92_output/ 时代的老路径）：
  叠加图与中间表 : ./dsh/
  标准星星表     : ./dsh/landolt2009_sa92_cache.csv
  目标星表       : ./dsh/targets.csv
  WCS            : ./wcs_{band}_refit.fits（缺失时回退到 ./wcs_{band}.fits）
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"

DSH = Path("./dsh")
CATALOG = DSH / "landolt2009_sa92_cache.csv"
TARGETS = DSH / "targets.csv"


def ls_lh(*paths: str) -> None:
    """等价 ls -lh <paths>（仅列出存在的路径，缺失则报 ls: cannot access）。"""
    print(f"$ ls -lh {' '.join(paths)}")
    total = 0
    for p in paths:
        target = Path(p)
        if not target.exists():
            print(f"ls: cannot access '{p}': No such file or directory")
            continue
        total += target.stat().st_size
        st = target.stat()
        print(f"-rw-r--r-- 1 user user {human(st.st_size):>6} {st.st_mtime_ns // 10**9:>11} {p}")
    print(f"total {human(total)}")


def human(n: int) -> str:
    units = ["", "K", "M", "G", "T"]
    f = float(n)
    for u in units:
        if f < 1024 or u == "T":
            return f"{f:.0f}{u}" if not u else f"{f:.1f}{u}"
        f /= 1024.0
    return f"{n}"


def run(cmd: list[str]) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    print(f"[exit {rc}]", flush=True)
    return rc


def pick_wcs(band: str) -> Path:
    """精修 WCS 优先；没有精修版才退回初始 WCS。"""
    refit = Path(f"./wcs_{band}_refit.fits")
    plain = Path(f"./wcs_{band}.fits")
    if refit.exists():
        return refit
    print(f"[警告] 找不到 {refit}，回退到 {plain}", file=sys.stderr)
    return plain


def main() -> int:
    print("== 1. 环境与文件检查 ==")
    print(f"$ mkdir -p {DSH}")
    DSH.mkdir(parents=True, exist_ok=True)
    ls_lh(
        "./sa92_photometry_calibrate.py",
        "./sa92_bv_color_transform.py",
        "./wcs_B.fits",
        "./wcs_V.fits",
        f"{DSH}/stacked_B.fits",
        f"{DSH}/stacked_V.fits",
    )

    py = sys.executable

    print("\n== 2. B/V 单波段零点定标 ==")
    extra: list[str] = []
    if CATALOG.exists():
        extra += ["--catalog", str(CATALOG)]
    if TARGETS.exists():
        extra += ["--targets-csv", str(TARGETS)]
    print(f'EXTRA_ARGS="{" ".join(extra)}"')

    for band in ("B", "V"):
        rc = run(
            [
                py,
                "./sa92_photometry_calibrate.py",
                "--image",
                str(DSH / f"stacked_{band}.fits"),
                "--satmask",
                str(DSH / f"stacked_{band}_satmask.fits"),
                "--wcs-fits",
                str(pick_wcs(band)),
                "--band",
                band,
                "--plot",
                "--out-dir",
                str(DSH),
                *extra,
            ]
        )
        if rc != 0:
            print(f"!! {band} 波段定标失败 (exit {rc})", file=sys.stderr)
            return rc

    print("\n== 3. B/V 双波段色项联合定标 ==")
    have_t = (DSH / "targets_B.csv").exists() and (DSH / "targets_V.csv").exists()
    print(f"[ -f {DSH}/targets_B.csv ] && [ -f {DSH}/targets_V.csv ] -> {str(have_t).lower()}")
    # 用命名参数组装，避免按索引插入（改了参数顺序就会插错位置）
    cmd = [
        py,
        "./sa92_bv_color_transform.py",
        "--std-b", str(DSH / "standards_B.csv"),
        "--std-v", str(DSH / "standards_V.csv"),
        "--out", str(DSH / "targets_BV_calibrated.csv"),
    ]
    if have_t:
        cmd += ["--tgt-b", str(DSH / "targets_B.csv"), "--tgt-v", str(DSH / "targets_V.csv")]
    run(cmd)

    print("\n== 4. 验收 ==")
    out = sorted(str(p) for p in DSH.iterdir())
    ls_lh(*out) if out else print("(空目录)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
