# SA92 天区 B/V 双波段测光流水线

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

从 **8-bit JPG 亮场 + 平场** 出发，完成平场校正、亚像素对齐叠加、WCS 天体测量、Landolt 标准星零点与色项定标，最终给出目标星 B/V 星等的一整套 Python 流水线。

- 观测视场：SA92，像元 2.60″/px，视场 3.45° × 2.30°
- 数据：B 波段 6 帧、V 波段 5 帧（150 s / 300 s，Bin1），平场 B 9 帧、V 7 帧
- 定位：教学/自建台站级别的**可复现测光流程**，附带完整的误差预算、外部验证与已知局限说明

> 本项目刻意做得"诚实"：8-bit JPG 的动态余量只有约 2 mag，V 波段在亮端有明显系统性偏暗（详见 [APASS 验证](#外部验证apass-dr9)），这些结论都写在文档里而不是藏起来。

---

## 结果速览

| 项 | B | V |
|---|---|---|
| 零点 Z（单波段拟合） | 21.0963 ± 0.0329（RMS 0.1097） | 20.8689 ± 0.0102（RMS 0.0401） |
| 标准星匹配 / 入拟合 | 22 / 12 | 34 / 18 |
| WCS 精修后残差 | 1.1″（0.42 px） | 0.9″（0.35 px） |

联合色项模型（最终星等采用这一套，样本 13 颗）：

```
B - V = 0.3141 + 0.7939 × (b_inst - v_inst)     RMS = 0.0834
V     = v_inst + 20.8951 - 0.0256 × (B - V)     RMS = 0.0260
```

10 颗目标星（交付版 `targets_BV_calibrated.csv`）：

| 星名 | V | σ_V | B | σ_B | B−V | σ_BV |
|---|---|---|---|---|---|---|
| BD-00 150 | 10.164 | 0.033 | 10.586 | 0.093 | 0.421 | 0.087 |
| HD 5434 | 10.421 | 0.033 | 10.475 | 0.093 | 0.055 | 0.087 |
| BD-00 143 | 10.501 | 0.034 | 11.221 | 0.093 | 0.720 | 0.087 |
| BD-00 148 | 10.506 | 0.034 | 11.075 | 0.093 | 0.569 | 0.087 |
| BD-00 134 | 10.631 | 0.034 | 11.206 | 0.093 | 0.575 | 0.087 |
| BD-00 130 | 10.718 | 0.034 | 11.031 | 0.093 | 0.313 | 0.087 |
| BD-00 144 | 10.877 | 0.034 | 11.197 | 0.093 | 0.320 | 0.087 |
| BD-01 120 | 10.889 | 0.034 | 11.161 | 0.093 | 0.271 | 0.087 |
| BD-00 132 | 10.977 | 0.034 | 11.301 | 0.093 | 0.323 | 0.087 |
| BD-00 131 | 10.982 | 0.034 | 11.310 | 0.093 | 0.328 | 0.087 |

误差预算（诚实版）：对外建议报 **V ±0.05、B ±0.10、B−V ±0.09**。

---

## 流水线

| 阶段 | 脚本 | 输入 → 输出 |
|---|---|---|
| 1. 主平场 | `ping/make_master_flats.py` | 平场 JPG（γ=2.2 反伽马，中值叠加） → `ping/MasterFlat_B/V.fits` |
| 2. 预处理与叠加 | `sa92_preprocess_stack.py` | 亮场 JPG + 主平场 → 饱和掩膜、`DAOStarFinder` 逐帧体检、`astroalign` 亚像素配准、3σ 裁剪均值叠加 → `dsh/stacked_{B,V}.fits` |
| 3. 天体测量 | `sa92_wcs_refine.py` | 星表投影反解 CRPIX 平移（保留 SIP），把 astrometry.net 的 WCS 对齐到本版叠加图 |
| 4. 零点定标 | `sa92_photometry_calibrate.py` | 生长曲线选孔径、Landolt (2009) 标准星匹配、零点拟合、线性度/平场残余诊断图 |
| 5. 标准星联合表 | `sa92_standards_table.py` | 单波段表 → `standards_BV.csv`（41 颗逐星状态：used_in_fit / low_snr / saturated / missing_*） |
| 6. 目标星与自动选星 | `sa92_bv_color_transform.py`、`sa92_pick_best10.py` | B/V 色项联合定标；自动选 10 颗高信噪、未饱和、孤立恒星并解析真实星名（Landolt → SIMBAD → Gaia DR3） |
| 7. 大气消光 | `sa92_extinction.py` | 单点/视场差分消光、有效零点反解、误差传播（`airmass` / `fov` / `effective` / `selftest`） |
| 8. 自检 | `sa92_selftest.py` | 端到端一致性检查（含叠加图 sha1 复现校验） |
| 全链路 | `sa92_run_all.py` | 串起 1–8，约 6–10 分钟 |

几何/噪声辅助模块：`sa92_noise.py`（噪声模型）、`sa92_dao.py`（DAO 参数集中管理）、`sa92_photometry.py`（测光核心）、`sa92_annotate_stars.py`（全视场候选星标注图与可测星表）、`sa92_standards_compare.py` / `sa92_validate_apass.py`（外部星表比对）、`sa92_sky_locator.py`（星场定位示意图）。

---

## 目录结构

```
.
├── sa92_run_all.py                # 全链路入口（推荐先跑这个）
├── sa92_preprocess_stack.py       # 平场/线性化/配准/叠加 + 逐帧 QC
├── sa92_photometry_calibrate.py   # 生长曲线孔径测光 + 标准星零点定标
├── sa92_standards_table.py        # B/V 联合标准星表与状态表
├── sa92_bv_color_transform.py     # 色项联合定标（最终星等）
├── sa92_pick_best10.py            # 自动选星 + 星名解析 + 标注图
├── sa92_standards.py              # Landolt 星表与匹配工具
├── sa92_wcs_refine.py             # WCS 平移精修
├── sa92_extinction.py             # 大气消光与误差传播
├── sa92_selftest.py               # 端到端自检
├── sa92_photometry_workflow.md    # ★ 五阶段操作手册（逐步命令与判读）
├── sa92_extinction_guide.md       # 消光公式、推导与"k 测不出来"的论证
├── ping/make_master_flats.py      # 主平场制作
├── liang/B/  liang/V/             # 亮场 JPG（不入库）
├── ping/B/   ping/V/              # 平场 JPG（不入库）
├── dsh/                           # 运行产物目录（叠加图、星表、诊断图）
└── review/                        # 多轮评审记录：ERROR_ANALYSIS、CHANGELOG、复核脚本
```

---

## 快速开始

```bash
# 0) 依赖
pip install -r requirements.txt

# 1) 把观测数据放到约定位置
#    liang/B/*.jpg, liang/V/*.jpg      亮场（8-bit JPG）
#    ping/B/*.jpg,  ping/V/*.jpg       平场（8-bit JPG）

# 2) 主平场
python ./ping/make_master_flats.py --gamma 2.2

# 3) 全链路（叠加 → WCS 精修 → 定标 → 出表）
python ./sa92_run_all.py

# 更快：已有叠加图，只重跑定标与出表（约 1 分钟）
python ./sa92_run_all.py --skip-stack
```

WCS 求解本身不内置，需任选其一：把叠加图传到 [nova.astrometry.net](https://nova.astrometry.net/upload) 下载 `wcs_B.fits` / `wcs_V.fits`，或用本地 ASTAP 离线解算。之后 `sa92_wcs_refine.py` 会补掉与本版叠加图之间的平移偏差。

详细命令、产物说明与"结果怎么判读"见 **[sa92_photometry_workflow.md](sa92_photometry_workflow.md)**；
消光与误差传播推导见 **[sa92_extinction_guide.md](sa92_extinction_guide.md)**。

---

## 外部验证（APASS DR9）

直连 VizieR 哈佛镜像，对 SA92 视场内可交叉的星做比对：

| 波段 | 与 APASS 平均偏差 | RMS | 结论 |
|---|---|---|---|
| B | −0.022 | 0.151 | 基本可信 |
| V | **+0.438** | 0.471 | 亮端系统性偏暗 |

ΔV 随亮度线性增长（ΔV = 4.43 − 0.390·V_APASS）：V=9.6 处 +0.68 mag，V=10.6 处 +0.29 mag，V=11.5 处 ≈ 0。
根因是 8-bit JPEG 的动态余量只有约 2 mag。**使用建议：B 与 B−V 可用；V 对 V < 11.4 的星不要当绝对值用。**

---

## 已知局限

1. **V 波段整段像元拉长**（椭圆率 0.2，PA ≈ −155°）——需要椭圆孔径或 PSF 拟合测光才能对冲。
2. **大气消光系数不可测**：单视场、单大气质量（X≈1.09），零点 Z 与消光 k 完全简并；跨夜复用时需补 `k·(X−X₀)`。
3. **B 波段暗端偏差**：V>14 的标准星系统性测暗 0.1–0.4 mag（8-bit 量化 + 反伽马放大噪声）。
4. **自动选星不稳定**：SNR 排行榜在约 150 颗近等亮候选里重排，相邻版本只重合 2/10；交付用固定目标表规避。
5. **星名解析需联网**：若本机代理拦截 SIMBAD/VizieR，离线条目会退化为 `unresolved (offline)`。

---

## 数据与授权

原始亮场/平场（FITS/JPG，约 4.5 GB）与运行产物（叠加图、星表、诊断图）**不随仓库提供**，用 [.gitignore](.gitignore) 排除；按上面的目录约定放好数据即可复现。

代码以 **MIT 许可证** 发布，可自由使用、修改与再分发，详见 [LICENSE](LICENSE)。

外部依赖与数据来源：Landolt (2009) UBVRI 标准星、APASS DR9、`astropy` / `photutils` / `astroalign` / `astroquery` / `scikit-image` / `Pillow`。
