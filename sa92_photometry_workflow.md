# SA92 天区 B/V 双波段测光操作流程指南

本指南面向**暂不扣除本底与暗流**、输入为 **8-bit 平场与亮场 JPG** 的观测数据，按实际执行顺序整理从主平场制作到最终标准星等与标注图的全套操作方法。

## 流程总览

1. **阶段一：主平场制作** —— 读取 B、V 平场 JPG，反伽马线性化后中值叠加并归一化为 32-bit FITS 主平场。
2. **阶段二：亮场预处理与对齐叠加** —— 按与平场一致的口径对亮场 JPG 线性化、平场校正、筛除坏帧并亚像素对齐叠加。
3. **阶段三：WCS 天体测量求解** —— 为叠加后的 B、V 图像建立天球坐标映射。
4. **阶段四：标准星零点定标与检验** —— 匹配 Landolt (2009) 标准星，通过生长曲线选孔径并检验线性度与平场残余。
5. **阶段五：目标星测量与星名标注** —— 一键筛选最优 10 颗恒星（或传入自定义目标表），解析真实星名、完成 B/V 色项定标并输出标注图。

---

## 阶段一：主平场制作

### 处理方法

由 `ping/make_master_flats.py` 对 `ping/B/` 与 `ping/V/` 文件夹中的平场 JPG 分别处理：
1. 使用 `PIL.Image.convert("L")` 转为单通道灰度图，将像素值截断到 $[1, 255]$ 并除以 $255$。
2. 按 $\gamma = 2.2$ 做反伽马线性化（`np.power(arr, 2.2)`），单帧除以各自中值归一化。
3. 对同波段所有平场帧沿帧轴取中值叠加，再对叠加结果除以整体中值归一化，保存为 32-bit 浮点 FITS（写入 `IMAGETYP='MASTER FLAT'`、`FILTER`、`NCOMBINE`、`GAMMACOR` 头信息）。

### 操作命令

```bash
python ./ping/make_master_flats.py --gamma 2.2
```

### 产出文件

`./ping/MasterFlat_B.fits`、`./ping/MasterFlat_V.fits`。

---

## 阶段二：亮场预处理与对齐叠加

### 处理方法

`sa92_preprocess_stack.py` 对 B、V 两波段亮场 JPG 采用与 `make_master_flats.py` **完全一致的 `pil_l` + $\gamma = 2.2$ 线性化口径**：
1. **饱和掩膜记录**：在线性化与平场除法之前，先标记原始 RGB 任意通道 $\ge 250$ 的饱和像元。
2. **平场自适应匹配与校正**：读取归一化主平场，若亮场与平场存在等比例分辨率差异（如 `3192x4788` 与 `6393x9576`），自动用区域平均（`BOX`）重采样平场并重新归一化，随后执行逐帧平场除法。
3. **单帧质量筛选**：用 `DAOStarFinder` 检测星点并按二阶矩估算半高全宽（FWHM），默认剔除星数 $< 8$ 或中值 FWHM $> 12.0\text{ px}$ 的拖线、失焦或云遮帧。
4. **亚像素配准与去极值叠加**：选取 FWHM 最小帧作为参考帧，使用 `astroalign` 做仿射配准并同步传播饱和掩膜；叠加前将各帧背景中值对齐到参考帧，再执行 $3\sigma$ 裁剪均值叠加。

### 操作命令

```bash
python ./sa92_preprocess_stack.py --lights-dir ./liang/B --flat ./ping/MasterFlat_B.fits --band B --out-dir ./dsh
python ./sa92_preprocess_stack.py --lights-dir ./liang/V --flat ./ping/MasterFlat_V.fits --band V --out-dir ./dsh
```

### 产出文件

`./dsh/stacked_B.fits`、`./dsh/stacked_B_satmask.fits`、`./dsh/stacked_V.fits`、`./dsh/stacked_V_satmask.fits`。

---

## 阶段二点五：WCS 精修（可选，推荐）

astrometry.net 给的 wcs_B/V.fits 与**当前这一版**叠加图可能不一致（本项目 B 波段差 6.3″、V 差 2.6″）。
在不重解的前提下，可以用星表把平移量补回来（只改 CRPIX，保留 SIP）：

`ash
python ./sa92_wcs_refine.py --image ./dsh/stacked_B.fits --wcs ./wcs_B.fits --out-wcs ./wcs_B_refit.fits
python ./sa92_wcs_refine.py --image ./dsh/stacked_V.fits --wcs ./wcs_V.fits --out-wcs ./wcs_V_refit.fits
`

之后阶段四把 --wcs-fits 换成 wcs_*_refit.fits 即可。阶段四现在每次都会打印
星表投影→最近检测星的中位角距，>8″ 会直接告警。

---

## 阶段三：WCS 天体测量求解（免注册）

### 方法 A：网页求解（无需安装额外软件）

1. 打开 [nova.astrometry.net/upload](https://www.google.com/search?q=https%3A%2F%2Fnova.astrometry.net%2Fupload)，分别上传 `./dsh/stacked_B.fits` 与 `./dsh/stacked_V.fits`。
2. 求解完成后在结果页下载 **`wcs.fits`**（或 `new-image.fits`）。
3. 分别重命名为 `wcs_B.fits` 和 `wcs_V.fits`，放入工作根目录（或 `./dsh/`）。

### 方法 B：本地 ASTAP 离线求解

1. 使用 [ASTAP](https://www.hnsky.org/astap.htm) 配合本地星表（如 D50/D80）分别打开 `stacked_B.fits` 与 `stacked_V.fits`。
2. 点击 **Solve** 解算完成后直接覆盖保存，WCS 会写入原 FITS 头文件（后续命令可省略 `--wcs-fits`）。

---

## 阶段四：Landolt 标准星零点定标与检验

### 操作命令

分别对 B、V 叠加图执行生长曲线孔径测光、标准星匹配与零点拟合：

```bash
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_B.fits --satmask ./dsh/stacked_B_satmask.fits --wcs-fits ./wcs_B.fits --band B --plot --out-dir ./dsh
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_V.fits --satmask ./dsh/stacked_V_satmask.fits --wcs-fits ./wcs_V.fits --band V --plot --out-dir ./dsh
```

> 首次联网成功后会自动生成缓存星表 `./dsh/landolt2009_sa92_cache.csv`。后续重跑加上 `--catalog ./dsh/landolt2009_sa92_cache.csv` 即可完全离线运行。

### 结果核对方法

1. **查看终端输出**：确认零点 $Z$、参与拟合的标准星数量及 `RMS`（通常在 `0.02–0.08 mag` 说明定标正常）。
2. **检查 `cog_B.png` / `cog_V.png`**：确认自动选定的孔径半径已进入归一化流量的平稳平台区。
3. **检查 `calibration_diagnostics_B.png` / `calibration_diagnostics_V.png`**：
   * 左图（残差 vs. 星等）：大致水平代表 JPG 反伽马线性化良好。
   * 右图（残差 vs. 视场中心距）：无明显上升/下降趋势代表平场校正及未扣本底带来的边缘调制可忽略。

### 阶段四补充：B/V 联合标准星表

阶段四会分别写出 `./dsh/standards_B.csv`（17 颗）与 `./dsh/standards_V.csv`（33 颗），
再用下面的命令把它们合并成一张**逐星对照的 B/V 联合表**，同时补齐视场内每一颗 Landolt 标准星的处理状态：

```bash
python ./sa92_standards_table.py --std-b ./dsh/standards_B.csv --std-v ./dsh/standards_V.csv --catalog ./dsh/landolt2009_sa92_cache.csv --out-dir ./dsh
```

**产出文件**：
* `./dsh/standards_BV.csv`：41 颗 Landolt 标准星逐行列出，含 `ra/dec`、`cat_V/cat_B/cat_BV`、
  两波段像素坐标、峰值信噪比、`m_inst`、`snr`、`sat`、定标后的 `V_std/B_std/BV_color` 及误差、
  `resid_V/resid_B/resid_BV`、`recovered_band`、`status`；
* `./dsh/standards_BV_fit.txt`：本次联合定标的孔径、模型系数（`z_bv/c_bv/z_v/c_v`）、RMS、
  样本数与 `status` 取值说明。

**读表要点**：
1. 只有 `status=used_in_fit` 的行进入联合色项拟合；`low_snr`/`saturated`/`clipped` 行即使有星等也未参与拟合。
2. `missing_B`/`missing_V` 表示该星在视场内但没被测到，对照 `peak_sky_snr_B/V` 判断是"太暗"还是"被形状判据剔除"。
3. `recovered` 行是检测列表漏掉后补测的星（例如胖星像被 DAO 的 `sharpness` 下限 0.2 剔除），
   仅用于补全表格、不参与本次拟合。

> 若要让补测的标准星真正进入定标，应回到阶段四放宽 `DAOStarFinder` 的 `sharpness_range`
> 后重跑，并同步重算 `best10_BV_calibrated.csv`。

### 阶段四补充二：大气消光（可选，跨夜/跨大气质量必备）

阶段四的零点 `Z_B=21.1746`、`Z_V=20.9322` 是**在标准星所在大气质量下**的零点（本项目
为单视场、近中天，$X\approx1.09$），$k_\lambda X$ 已被吸收进去。同一帧内的目标星不需要
额外改正；但**跨夜、跨大气质量复用时必须补 $k_\lambda(X-X_0)$**。

```bash
# 单点大气质量与消光量
python ./sa92_extinction.py airmass --ra 13.7081 --dec -0.6967 --utc 2026-11-29T12:26 --lon 114 --lat 22.5
# 视场四角的差分消光
python ./sa92_extinction.py fov --wcs ./wcs_B.fits --utc 2026-11-29T12:26 --lon 114 --lat 22.5
# 反解"有效零点/有效色项"里吸收掉的一次、二次消光
python ./sa92_extinction.py effective --band B --zp 21.1746 --airmass 1.0906 --k 0.28
# 自检
python ./sa92_extinction.py selftest
```

> 注意：阶段四算出的 `Z_B=21.1746`、`Z_V=20.9322` 是**有效零点** $Z_{\rm eff}=Z_\lambda-k_\lambda\bar X$，
> 阶段四/五的色项同理是 $c_{\rm eff}=c_\lambda-k_1\bar X$。同帧目标可直接用；跨帧时只需补
> $\Delta m=-k_\lambda(X_t-\bar X)$，两个有效量都不用改。逐行对应见
> `sa92_extinction_guide.md` 第 7 节。

公式、误差传播、以及"$k$ 需要多少数据才能测出来"的推导见 `sa92_extinction_guide.md`；
本项目的实算结论（$X=1.09$，$k_B X=0.31$ mag，视场差分 0.009 mag，单视场下 $k$ 不可测）
见 `./dsh/extinction_check.txt`。

---

## 阶段五：目标星测量与星名标注

根据是否已有指定目标星表，选择以下任一操作方式。

### 方式 A：自动筛选 10 颗最优星、解析星名并出图（推荐）

直接运行一站式脚本，自动挑出双波段均未饱和、孤立、高信噪比的前 10 颗恒星，完成生长曲线测光与 B/V 色项联合定标，并按 **Landolt 编号 → SIMBAD 主星名 → Gaia DR3 编号** 顺序标注真实星名：

```bash
python ./sa92_pick_best10.py --img-b ./dsh/stacked_B.fits --sat-b ./dsh/stacked_B_satmask.fits --wcs-b ./wcs_B.fits --img-v ./dsh/stacked_V.fits --sat-v ./dsh/stacked_V_satmask.fits --wcs-v ./wcs_V.fits --catalog ./dsh/landolt2009_sa92_cache.csv --out-dir ./dsh
```

**产出文件**：
* `./dsh/best10_BV_calibrated.csv`：10 颗星的真实星名、`ra`、`dec`、`B_std`、`V_std`、`BV_color`、总误差及双波段 SNR。
* `./dsh/best10_chart_B.png`、`./dsh/best10_chart_V.png`：黄圈标出目标星名与实测星等，青圈标出 Landolt 标准星，红圈标出饱和星。

### 方式 B：测量自定义目标星表（`targets.csv`）

1. 先生成全视场候选星标注图辅助挑星（可选）：

```bash
python ./sa92_annotate_stars.py --image ./dsh/stacked_V.fits --satmask ./dsh/stacked_V_satmask.fits --wcs-fits ./wcs_V.fits --catalog ./dsh/landolt2009_sa92_cache.csv --out-png ./dsh/sa92_finding_chart_V.png --out-csv ./dsh/measurable_stars_V.csv
```

2. 准备好 `targets.csv`（包含 `name,ra,dec` 或 `name,x,y` 列），依次执行单波段测光与双波段色项联合定标：

```bash
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_B.fits --satmask ./dsh/stacked_B_satmask.fits --wcs-fits ./wcs_B.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band B --targets-csv ./targets.csv --out-dir ./dsh
python ./sa92_photometry_calibrate.py --image ./dsh/stacked_V.fits --satmask ./dsh/stacked_V_satmask.fits --wcs-fits ./wcs_V.fits --catalog ./dsh/landolt2009_sa92_cache.csv --band V --targets-csv ./targets.csv --out-dir ./dsh
python ./sa92_bv_color_transform.py --std-b ./dsh/standards_B.csv --std-v ./dsh/standards_V.csv --tgt-b ./dsh/targets_B.csv --tgt-v ./dsh/targets_V.csv --out ./dsh/targets_BV_calibrated.csv
```

最终结果保存在 `./dsh/targets_BV_calibrated.csv`。
