# 代码改动记录（前四项）

依据评审里的优先级 1–4，本次只改代码、不重拍数据。基线产物备份在 `review/baseline/`。

---

## 1. 天体测量：WCS 精修 + 匹配半径参数化（A4 + A5）

**新增** `sa92_wcs_refine.py`：用 Landolt 星表与图像检测星拟合**纯平移**改正，只改 `CRPIX`，
保留原 SIP 畸变（平移对 SIP 是精确可写的；实测纯平移残差 0.39 px，与完整仿射 0.30 px 几乎相同，
而仿射+SIP 无法精确写入，会把 2 px 的畸变丢掉）。

| 波段 | 改前 WCS 偏差 | 改后 | 匹配到的标准星 |
|---|---|---|---|
| B | 6.3″（2.45 px） | **0.9″（0.35 px）** | 17 → **19** 颗 |
| V | 2.6″（0.99 px） | **0.8″（0.30 px）** | 33 → **34** 颗 |

**`sa92_photometry_calibrate.py`**
- 新增 `check_wcs_alignment()`：每次定标都打印"星表投影 → 最近检测星"的中位角距，
  >8″ 时在 stderr 告警并给出精修命令（原来只在像素尺寸不一致时才提示，偏 6″ 也不吭声）。
- 指标取"已检出星"（距离最小的那一半）再取中位——否则星表里那些本波段根本没检出的星会把指标淹没。

**`sa92_pick_best10.py`**
- B/V 互匹配半径从硬编码 `5.0` 改成 `--bv-match-arcsec`（默认仍 5.0，行为不变），
  并打印角距分位与 3″/5″/8″ 内的数量——原实现的半径只比实测系统差 4.5″ 大 0.5″，属于"静默擦边"。

## 2. 误差模型：加入乘性超定项（A1）

**新增** `sa92_noise.py`：`σ_F² = net + A·σ_bkg²·(1+A/n_sky) + (η·net)²`，默认 `η = 0.015`，
`--noise-factor` 可调，设 0 即回到旧模型。

误差变化（10 颗目标星平均）：

| | 改前 | 改后 |
|---|---|---|
| `V_std_err` | 0.026 | **0.033** |
| `B_std_err` | 0.089 | **0.076** |

V 的误差变大是**预期**的（原来只算理想泊松，比实际残差小 3 倍）；B 的误差变小是因为色项传递从
0.084 降到 0.065 mag，不是 η 的功劳。

## 3. 检测判据：放宽 sharpness（B1）

**新增** `sa92_dao.py`（`make_dao(..., relaxed=True)`，兼容新旧 photutils）：
`sharpness_range=(0.0, 2.0)`、`roundness_range=(-3.0, 3.0)`。

| | 改前检测数 | 改后检测数 |
|---|---|---|
| B | 1406 | **1601** |
| V | 1409 | **1656** |

直接效果：V 波段视场内标准星 33 → 34 颗，被 `sharplo=0.2` 误杀的 **92 507**（V=11.33、峰值 SNR 72、
sharpness 0.18）重新回到标准星表。

## 4. 可审计性：星名 + 标定模型（A6 + C2）

- `standards_B.csv` / `standards_V.csv` 现在有 **`star_id`** 列。原来判的是 `if "Star" in cat_df.columns`，
  而缓存列名是 `Name`，所以这一列从来没写出来过。
- `best10_BV_calibrated.csv` 与 `targets_<band>.csv` 增加 `calib_model`（`joint BV color term` /
  `single-band Zeff`）与 `noise_factor`，`targets_<band>.csv` 另加 `zp_source`（零点、样本数、η）。
- 输出里不再需要靠"猜"用了哪套口径。

---

## 重跑后的整体变化

| 量 | 基线 | 现在 |
|---|---|---|
| `Z_B` | 21.1746 ± 0.0310 | **21.1709 ± 0.0310** |
| `RMS_B`（单波段） | 0.1040 | 0.1036 |
| `Z_V` | 20.9322 ± 0.0114 | **20.9311 ± 0.0082** |
| `RMS_V`（单波段） | 0.0498 | **0.0352** |
| 联合样本 | 11 颗 | **13 颗** |
| `c_BV` | 0.8246 | **0.8158** |
| `c_V` | +0.0192 | **−0.0176**（仍在 ±0.1 的不确定度内，色项依旧没被约束住） |
| 10 颗目标星 | — | ΔV +0.005、ΔB +0.019、ΔBV +0.014（系统性小偏移） |

10 颗星的名字没有变（选择逻辑稳定），星等有 0.005–0.036 的系统性变化，方向与色项改变一致。

## 重跑命令（全链路）

```bash
python ./sa92_wcs_refine.py --image ./dsh/stacked_B.fits --wcs ./wcs_B.fits --out-wcs ./wcs_B_refit.fits
python ./sa92_wcs_refine.py --image ./dsh/stacked_V.fits --wcs ./wcs_V.fits --out-wcs ./wcs_V_refit.fits
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_B.fits --satmask ./dsh/stacked_B_satmask.fits --wcs-fits ./wcs_B_refit.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band B --plot --out-dir ./dsh
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_V.fits --satmask ./dsh/stacked_V_satmask.fits --wcs-fits ./wcs_V_refit.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band V --plot --out-dir ./dsh
python ./sa92_standards_table.py
python ./sa92_pick_best10.py --no-name-lookup --out-dir ./review/newrun   # 星名用 review/_merge_names.py 接回
```

## 回退方式

- 天体测量：仍用 `--wcs-fits ./wcs_B.fits`（旧文件没动）。
- 误差模型：`--noise-factor 0`。
- 检测判据：`make_dao(..., relaxed=False)`（或把 `sa92_dao.py` 的 `RELAXED_SHARPNESS` 改回 `(0.2, 1.0)`）。
- 星等数值：`review/baseline/best10_BV_calibrated.csv` 是改动前的完整结果。

## 仍未做（按之前的清单）

- A3：两波段统一孔径 + 孔径改正（B 12.67 px / V 7.95 px 的不一致还在）。
- A9：两处 `fit_zeropoint` 的剪切逻辑仍不一致。
- D1–D4：`fit_zeropoint` / `robust_linear_fit` / `measure_positions` 仍各有多份拷贝，
  本轮改动已经要同时改两处才生效（噪声模型就是这样），建议尽快抽公共库。
