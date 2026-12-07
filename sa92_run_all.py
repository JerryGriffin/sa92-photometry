#!/usr/bin/env python3
"""
SA92 全链路重跑：从原始 JPG 一路跑到最终星等表。

顺序（与 sa92_photometry_workflow.md 一致）：
  1. 主平场      ping/make_master_flats.py      → ping/MasterFlat_B/V.fits
  2. 亮场叠加    sa92_preprocess_stack.py       → dsh/stacked_*.fits（含逐帧体检）
  3. WCS 精修    sa92_wcs_refine.py             → wcs_*_refit.fits
  4. 零点定标    sa92_photometry_calibrate.py   → dsh/standards_*.csv
  5. 标准星联合表 sa92_standards_table.py        → dsh/standards_BV.csv
  6. 目标星定标  sa92_bv_color_transform.py      → dsh/targets_BV_calibrated.csv
  7. 自动选星    sa92_pick_best10.py            → dsh/best10_BV_calibrated.csv
  8. 自检        sa92_selftest.py / sa92_extinction.py selftest

用法：
  python ./sa92_run_all.py                 # 全跑（含重新叠加，约 8–10 分钟）
  python ./sa92_run_all.py --skip-stack    # 跳过叠加，用现有 stacked_*.fits
  python ./sa92_run_all.py --skip-flats    # 跳过主平场（默认就跳过，除非给 --with-flats）
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
LOG: list[str] = []


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.append(line)


def run(args: list[str], desc: str) -> bool:
    log(f"$ {' '.join(args)}")
    t0 = time.time()
    rc = subprocess.run(args, cwd=ROOT).returncode
    dt = time.time() - t0
    if rc != 0:
        log(f"  ✗ {desc} 失败 (exit {rc}, {dt:.0f}s)")
        raise SystemExit(1)
    log(f"  ✓ {desc} ({dt:.0f}s)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-stack", action="store_true", help="跳过重新叠加")
    ap.add_argument("--with-flats", action="store_true", help="也重建主平场")
    ap.add_argument("--skip-best10", action="store_true")
    ap.add_argument("--log", type=Path, default=Path("dsh/run_all.log"))
    args = ap.parse_args()

    dsh = ROOT / "dsh"
    dsh.mkdir(exist_ok=True)
    log(f"SA92 全链路重跑开始（python {sys.version.split()[0]}）")

    if args.with_flats:
        run([PY, "./ping/make_master_flats.py", "--gamma", "2.2"], "主平场")

    if not args.skip_stack:
        run([PY, "./sa92_preprocess_stack.py", "--lights-dir", "./liang/B",
             "--flat", "./ping/MasterFlat_B.fits", "--band", "B",
             "--out-dir", "./dsh", "--qc-csv", "./dsh/qc_B.csv"], "B 波段叠加")
        run([PY, "./sa92_preprocess_stack.py", "--lights-dir", "./liang/V",
             "--flat", "./ping/MasterFlat_V.fits", "--band", "V",
             "--out-dir", "./dsh", "--qc-csv", "./dsh/qc_V.csv"], "V 波段叠加")

    for band in "BV":
        run([PY, "./sa92_wcs_refine.py",
             "--image", f"./dsh/stacked_{band}.fits",
             "--wcs", f"./wcs_{band}.fits",
             "--catalog", "./dsh/landolt2009_sa92_cache.csv",
             "--out-wcs", f"./wcs_{band}_refit.fits"], f"{band} 波段 WCS 精修")

    targets = dsh / "targets.csv"
    for band in "BV":
        cmd = [PY, "./sa92_photometry_calibrate.py",
               "--image", f"./dsh/stacked_{band}.fits",
               "--satmask", f"./dsh/stacked_{band}_satmask.fits",
               "--wcs-fits", f"./wcs_{band}_refit.fits",
               "--catalog", "./dsh/landolt2009_sa92_cache.csv",
               "--band", band, "--plot", "--out-dir", "./dsh"]
        if targets.exists():
            cmd += ["--targets-csv", str(targets)]
        run(cmd, f"{band} 波段零点定标")

    run([PY, "./sa92_standards_table.py",
         "--wcs-b", "./wcs_B_refit.fits", "--wcs-v", "./wcs_V_refit.fits"],
        "标准星 B/V 联合表")

    if targets.exists():
        run([PY, "./sa92_bv_color_transform.py",
             "--std-b", "./dsh/standards_B.csv", "--std-v", "./dsh/standards_V.csv",
             "--tgt-b", "./dsh/targets_B.csv", "--tgt-v", "./dsh/targets_V.csv",
             "--out", "./dsh/targets_BV_calibrated.csv"], "目标星双波段联合定标")

    if not args.skip_best10:
        run([PY, "./sa92_pick_best10.py", "--no-name-lookup",
             "--out-dir", "./dsh"], "自动选星（best10）")

    run([PY, "./sa92_selftest.py"], "流水线自检")
    run([PY, "./sa92_extinction.py", "selftest"], "消光模块自检")

    log("全部完成")
    args.log.write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"\n日志: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
