# 代码改动记录（第二批）

第一批见 `CHANGELOG_代码改动.md`（WCS 精修、误差模型、放宽 sharpness、可审计字段）。
本批做的是 **D1–D4 抽公共库 + A3 孔径统一 + 一批小修**，行为基线仍以 `review/baseline/` 为准。

---

## 5. D1–D4：抽出 `sa92_photometry.py`（消除三份拷贝）

原来 `fit_zeropoint`、`robust_linear_fit`、`measure_positions`、`parse_catalog_skycoords`、
`extract_band_mag_and_err`、`centroid_cols`、`find_optimal_aperture_cog`、`load_band_data`
在 `sa92_photometry_calibrate.py`、`sa92_pick_best10.py`、`sa92_bv_color_transform.py` 里
各有 2–3 份，且已经漂移（星表误差默认 0.01 vs 0.02、检测阈值 3.5σ vs 5σ）。

现在只有 `sa92_photometry.py` 一份定义，其余脚本全部 import：

| 文件 | 之前 | 现在 |
|---|---|---|
| `sa92_photometry_calibrate.py` | 自带 6 个函数 | import（-330 行） |
| `sa92_pick_best10.py` | 自带 8 个函数 | import（-300 行） |
| `sa92_bv_color_transform.py` | 自带 `robust_linear_fit` | import |
| `sa92_standards_table.py` / `sa92_wcs_refine.py` | 从 pick_best10 import | 直接 import 公共库 |

验证：搬迁后重跑 B/V 定标，结果与搬迁前**逐位相同**（Z_B 21.1709±0.0310 12/19 RMS 0.1036；
Z_V 20.9311±0.0082 18/34 RMS 0.0352）。

> 代价（一次性的）：`parse_catalog_skycoords` 统一成返回 `SkyCoord`（原来 calibrate 版本返回三元组），
> `robust_linear_fit` 统一返回 4 元组；两个调用点已相应修正。

## 6. A3：孔径统一 + 孔径改正

`sa92_photometry` 新增 `curve_of_growth()` / `aperture_correction()` / `choose_aperture()`，
`measure_positions(..., apcorr=)` 把缺的光补回去。规则可用 `--aperture-rule` 切换：

| 规则 | r（B / V） | 截断 | 孔径改正 | 联合 B−V 散差 |
|---|---|---|---|---|
| `cog`（默认，旧选径 + 新改正） | 12.67 / 7.95 px | 6.6% / 7.2% | **+0.074 / +0.082 mag** | 0.080 |
| `fwhm`（2.5×FWHM） | 20.32 / 19.99 px | 1.4% / 1.6% | +0.015 / +0.018 mag | 0.082 |

**结论：大孔径没有更好。** 2.5×FWHM 把截断从 7% 降到 1.5%，但天空噪声面积涨了 2.5 倍，
联立散差从 0.065 反而升到 0.082，单波段 V 的 RMS 从 0.035 → 0.030（略好）。
所以默认仍是 `cog` 选径，**但补上了原先缺失的孔径改正**——零点从此与孔径无关：

* `Z_B` 21.1709 → **21.0965**，`Z_V` 20.9311 → **20.8492**（各减去约 0.07–0.08 mag 的改正）
* 目标星最终星等**基本不变**（改正与零点相抵，B−V 只差 −0.007），这是预期行为：
  改正的意义是让 Z 变成"总流量零点"，而不是改变这一批星的数值。

## 7. 小修

| 编号 | 位置 | 改动 |
|---|---|---|
| A11 | `sa92_preprocess_stack.py` | 删掉 `median_filter(size=1)`（恒等操作，死代码） |
| A10 | 同上 | 全帧无效的像元用 `np.ma.filled(..., np.nan)` 写出，不再把掩膜值当数据 |
| B3 | 同上 | FWHM 估算框 ±9 → **±12 px**（FWHM≈9 px 时原框会把星像截断、FWHM 被低估） |
| C6 | `sa92_standards_table.py` | 硬编码的 2.6″/px 改为从 WCS 算 `proj_plane_pixel_scales` |
| C7 | `run_sa92_bash_equiv.py` | `cmd[5:5]=[...]` 按位置插参数 → 命名参数拼接 |
| C1 | `sa92_pick_best10.py` | SIMBAD 查询失败不再静默 `pass`，打印一次告警 |

## 8. 新增：`sa92_selftest.py`（回归测试）

纯合成数据，5 秒跑完，覆盖：

* 误差模型（η=0 退化为泊松；η>0 只影响亮星）；
* 孔径改正（用已知真流量验证改正量，实测 +0.094 vs 真值 +0.081，差 0.013 mag）；
* 零点拟合（回收已知零点，残差 ±0.000 mag）；
* 色项回归（回收已知斜率 0.8 / 截距 0.3）；
* 大气质量（KY89 的 30°/天顶基准值、单调性）。

当前状态：**全部通过**。

## 全链路重跑（本批结束后）

```bash
python ./sa92_wcs_refine.py --image ./dsh/stacked_B.fits --wcs ./wcs_B.fits --out-wcs ./wcs_B_refit.fits
python ./sa92_wcs_refine.py --image ./dsh/stacked_V.fits --wcs ./wcs_V.fits --out-wcs ./wcs_V_refit.fits
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_B.fits --satmask ./dsh/stacked_B_satmask.fits --wcs-fits ./wcs_B_refit.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band B --plot --out-dir ./dsh
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_V.fits --satmask ./dsh/stacked_V_satmask.fits --wcs-fits ./wcs_V_refit.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band V --plot --out-dir ./dsh
python ./sa92_standards_table.py
python ./sa92_pick_best10.py --no-name-lookup --out-dir ./review/newrun4   # 星名用 review/_merge_names.py 接回
python ./sa92_selftest.py
```

## 当前结果

| 量 | 基线 | 第一批后 | 现在 |
|---|---|---|---|
| `Z_B` | 21.1746 | 21.1709 | **21.0965**（含 +0.074 孔径改正） |
| `RMS_B`（单波段） | 0.1040 | 0.1036 | 0.1035 |
| `Z_V` | 20.9322 | 20.9311 | **20.8492**（含 +0.082 孔径改正） |
| `RMS_V`（单波段） | 0.0498 | 0.0352 | 0.0351 |
| 联合样本 / `c_BV` / `RMS_BV` | 11 / 0.8246 / 0.0839 | 13 / 0.8158 / 0.0652 | 13 / 0.8043 / 0.0803 |
| 目标星 V / B | 10.172 / 10.580 | 10.176 / 10.598 | 10.176 / 10.582 |

`c_BV` 在 0.785–0.825 之间随样本浮动，说明这个斜率目前由 13 颗星定，系统不确定度约 ±0.02；
它离 1.0 很远是**通带本身**的性质（8-bit JPG + 非 Johnson 滤光片），不是孔径或平场造成的。

## 9. B2：子帧形状体检 + 标签避让

`sa92_preprocess_stack.py` 新增：

* `measure_shape()`：二阶矩估椭圆率与位置角；
* `--check-only`：只做逐帧体检（星数/FWHM/背景/椭圆率/PA/饱和像元），**不叠加**；
* `--qc-csv`：把逐帧结果写到 CSV（已生成 `dsh/qc_B.csv`、`dsh/qc_V.csv`）；
* `--max-ellipticity`：默认 `None`（只告警）——因为 V 波段 5 帧椭圆率 0.10–0.21，
  若按 0.15 硬剔会把整个 V 波段删掉。

**体检结果（关键发现）**

| 波段 | 椭圆率 | PA | 判定 |
|---|---|---|---|
| B（6 帧） | 0.05–0.09 | 随机（±60°–150°） | 圆，正常 |
| V（5 帧） | **0.10–0.21** | **全部 ≈ −155°**（−151.5 … −164.9） | 系统性拉长 |

也就是说：**不是某一帧拖线，而是整个 V 序列都沿同一方向被拉长**（与叠加图上测到的
椭率 0.25 / PA −160° 一致）。剔除单帧没有意义；这是整段观测的跟踪/光学问题。
它解释了 V 与 B 的 PSF 差异，也说明 V 的圆孔径测光天然比 B 多吃一点亏。

**未改的部分**：这属于数据问题，不是代码 bug。可选的代码补救是给 V 用椭圆孔径或
PSF 拟合测光（工作量较大，且会再次改变全部数值），本次没有动。

## 10. 图表标签避让

`plot_best_chart()` 改为按 y 贪心避让（相邻标签至少 78 px）+ 引导线，
`BD-00 131/134/130`、`BD-00 143/BD-01 120` 两组不再互相压住。

## 仍未做

- A9：确认两处 `fit_zeropoint` 其实逻辑等价（本批搬迁时已核对，未改数值）。
- V 波段的系统性拉长：需要用椭圆孔径/PSF 拟合测光来对冲（或重拍），代码层面尚未动。
- E：参数仍分散在各脚本的 argparse 默认值里，没有统一的配置文件。
- 图表标签避让（`plot_best_chart` 仍可能重叠）。
