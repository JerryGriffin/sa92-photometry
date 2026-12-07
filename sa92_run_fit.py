#!/usr/bin/env python3
"""
SA92 原始 FITS 全链路重跑：Bias/Dark/Flat 线性定标 → 叠加 → WCS 精修 → 零点定标 → 联合定标。

与 `sa92_run_all.py`（JPG 链路）的区别
-----------------------------------------
* 叠加换成 `sa92_preprocess_fit.py`：直接吃 uint16 原始 FITS（Bias 9 帧 / Dark 300 s /
  MasterFlat），做线性定标 + 2×2 binning，输出严格 4788×3192；
* 所有新产出写入 **dsh_fit/**，WCS 精修结果写成 wcs_B_fit_refit.fits /
  wcs_V_fit_refit.fits。**不覆盖** dsh/ 下任何文件，也不覆盖 wcs_B_refit.fits /
  wcs_V_refit.fits（JPG 链路的产物）；
* 不做 git 操作。

关于 `dsh/` 硬编码的核查（要求 2.4）
------------------------------------
逐个看过三个下游脚本的参数解析：

  sa92_standards_table.py   --std-b/--std-v/--img-b/--sat-b/--wcs-b/--img-v/--sat-v/
                            --catalog/--out-dir    全部可指定，默认值才指向 dsh/
  sa92_bv_color_transform.py --std-b/--std-v/--tgt-b/--tgt-v/--out 全部必填/可指定
  sa92_pick_best10.py       --img-b/--sat-b/--wcs-b/--img-v/--sat-v/--catalog/--out-dir
                            全部可指定

也就是说**没有**需要临时复制/改环境的硬编码路径，本脚本全部用显式参数把它们指到
dsh_fit/；唯一还从 dsh/ 读的是 Landolt 星表缓存（只读，不写）。

用法：
  python ./sa92_run_fit.py                  # 全链路
  python ./sa92_run_fit.py --skip-stack     # 复用已有 dsh_fit/stacked_*.fits
  python ./sa92_run_fit.py --skip-best10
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

# ---- 输入数据（题目给定的精确口径）----
BIAS_DIR = "./Asiair_20261205_215858"
DARK = "./Asiair/Dark_300.0s_Bin1_20261205-215810_40.1deg_0001.fit"
LIGHTS = {
    "B": "./Asiair_20261205_213012",   # FILTER=2, 150 s, 6 帧
    "V": "./Asiair_20261205_223201",   # FILTER=3, 300 s, 5 帧
}
FLATS = {"B": "./ping/MasterFlat_B.fits", "V": "./ping/MasterFlat_V.fits"}
# ---- 星表缓存与目标表（只读）----
CATALOG = "./dsh/landolt2009_sa92_cache.csv"
TARGETS = "./dsh/targets.csv"
OUT = "./dsh_fit"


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
    ap = argparse.ArgumentParser(description="SA92 原始 FITS 全链路（输出到 dsh_fit/）")
    ap.add_argument("--skip-stack", action="store_true", help="跳过重新叠加/定标，复用现有 stacked_*")
    ap.add_argument("--skip-best10", action="store_true", help="跳过 best10 自动选星")
    ap.add_argument("--skip-selftest", action="store_true", help="跳过流水线自检")
    ap.add_argument("--band", choices=["B", "V", "BV"], default="BV", help="只跑某个波段")
    ap.add_argument("--limit", type=int, default=0, help="调试：每个波段只处理前 N 帧")
    ap.add_argument("--log", type=Path, default=Path(f"{OUT}/run_fit.log"))
    args = ap.parse_args()

    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    bands = ["B", "V"] if args.band == "BV" else [args.band]
    log(f"SA92 FITS 全链路开始（python {sys.version.split()[0]}），输出目录 {OUT}")

    # ---- 1. 线性定标 + binning + 对齐叠加 ----
    for band in bands:
        if args.skip_stack:
            log(f"[跳过] {band} 波段叠加（--skip-stack）")
            continue
        cmd = [
            PY, "./sa92_preprocess_fit.py",
            "--band", band,
            "--bias-dir", BIAS_DIR,
            "--dark", DARK,
            "--lights-dir", LIGHTS[band],
            "--flat", FLATS[band],
            "--out-dir", OUT,
            "--qc-csv", f"{OUT}/qc_{band}.csv",
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        run(cmd, f"{band} 波段线性定标 + 2×2 binning + 叠加")

    # ---- 2. WCS 精修 ----
    for band in bands:
        run([PY, "./sa92_wcs_refine.py",
             "--image", f"{OUT}/stacked_{band}.fits",
             "--wcs", f"./wcs_{band}.fits",
             "--catalog", CATALOG,
             "--out-wcs", f"./wcs_{band}_fit_refit.fits"],
            f"{band} 波段 WCS 精修（输出 wcs_{band}_fit_refit.fits）")

    # ---- 3. 零点定标 + 目标星测光 ----
    targets = ROOT / TARGETS
    for band in bands:
        cmd = [PY, "./sa92_photometry_calibrate.py",
               "--image", f"{OUT}/stacked_{band}.fits",
               "--satmask", f"{OUT}/stacked_{band}_satmask.fits",
               "--wcs-fits", f"./wcs_{band}_fit_refit.fits",
               "--catalog", CATALOG,
               "--band", band, "--plot", "--out-dir", OUT]
        if targets.exists():
            cmd += ["--targets-csv", TARGETS]
        run(cmd, f"{band} 波段 Landolt 零点定标 + 目标星测光")

    # ---- 4. 标准星联合表 / 双波段色项 / 自动选星 ----
    if len(bands) == 2:
        run([PY, "./sa92_standards_table.py",
             "--std-b", f"{OUT}/standards_B.csv", "--std-v", f"{OUT}/standards_V.csv",
             "--img-b", f"{OUT}/stacked_B.fits", "--sat-b", f"{OUT}/stacked_B_satmask.fits",
             "--wcs-b", "./wcs_B_fit_refit.fits",
             "--img-v", f"{OUT}/stacked_V.fits", "--sat-v", f"{OUT}/stacked_V_satmask.fits",
             "--wcs-v", "./wcs_V_fit_refit.fits",
             "--catalog", CATALOG, "--out-dir", OUT],
            "标准星 B/V 联合表")

        if targets.exists():
            run([PY, "./sa92_bv_color_transform.py",
                 "--std-b", f"{OUT}/standards_B.csv", "--std-v", f"{OUT}/standards_V.csv",
                 "--tgt-b", f"{OUT}/targets_B.csv", "--tgt-v", f"{OUT}/targets_V.csv",
                 "--out", f"{OUT}/targets_BV_calibrated.csv"],
                "目标星 B/V 双波段联合定标")

        if not args.skip_best10:
            run([PY, "./sa92_pick_best10.py", "--no-name-lookup",
                 "--img-b", f"{OUT}/stacked_B.fits", "--sat-b", f"{OUT}/stacked_B_satmask.fits",
                 "--wcs-b", "./wcs_B_fit_refit.fits",
                 "--img-v", f"{OUT}/stacked_V.fits", "--sat-v", f"{OUT}/stacked_V_satmask.fits",
                 "--wcs-v", "./wcs_V_fit_refit.fits",
                 "--catalog", CATALOG, "--out-dir", OUT],
                "自动选星（best10）")

    # ---- 5. 自检（不写 dsh/ 与 dsh_fit/，内部用临时目录）----
    if not args.skip_selftest:
        run([PY, "./sa92_selftest.py"], "流水线自检（sa92_selftest）")

    log("全部完成")
    args.log.write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"\n日志: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
