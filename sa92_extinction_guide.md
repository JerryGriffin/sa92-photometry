# SA92 大气消光：公式、计算方法与代码

> 结论先行：**本项目没有显式的 `airmass` / `k` 变量，但一次、二次消光都被隐式吸收进了
> 有效零点 `Z_eff` 与有效色项 `c_eff`** —— 逐行位置见第 7 节
> （`fit_zeropoint()`、`robust_linear_fit()` 及其应用处）。本文件把公式、计算方法、
> 逐行映射，以及新写的 `sa92_extinction.py`（大气质量 + 联合拟合 + 反解工具）整理成一套可用的东西。
>
> 关键词搜索记录见第 8 节：`airmass / extinction / 消光 / 大气 / secz / zenith` 在 9 个脚本、
> 工作流 md、6 个 FITS 头（WCS 文件 791 个关键字）、27 张 JPG 的 EXIF/XMP 里都没有出现——
> **显式部分要新建，隐式部分要按第 7 节反解**。

---

## 1. 物理与基本公式

### 1.1 Bouguer 定律

星光穿过大气时按指数衰减（Bouguer 1729）：

$$
F_\lambda(\text{观测}) = F_\lambda(\text{大气外}) \cdot 10^{-0.4\,k_\lambda X}
$$

取负对数即得星等形式：

$$
m_\lambda(\text{观测}) = m_\lambda(\text{大气外}) + k_\lambda X
$$

- $k_\lambda$：**消光系数**（mag / airmass），单位大气质量带来的星等变暗量；
- $X$：**大气质量**（airmass），斜路径与天顶路径的光学厚度之比，天顶 $X=1$。

仪器测到的仪器星等还叠一个仪器常数 $\zeta$（增益、曝光、滤光片透过率…）：

$$
m_{\rm inst} = m_{\rm top} + k_\lambda X + \zeta
$$

### 1.2 定标方程

把 $\zeta$ 并入零点 $Z$，并在参考大气质量 $X_0$ 处展开，就得到测光定标的标准形式：

$$
\boxed{\;m_{\rm std} = m_{\rm inst} - k_\lambda\,(X - X_0) + Z_\lambda(X_0) + c_\lambda\,(\text{color} - \text{color}_0)\;}
$$

要点：

1. $Z_\lambda(X_0)$ 是**在 $X_0$ 处的零点**，不是"大气外零点"；两者差 $k_\lambda X_0$。
2. 本项目的 $Z_B=21.1746$、$Z_V=20.9322$ 就是 $X_0\approx1.1$ 处的零点。
   若把 B 波段这套零点直接用到 $X=1.6$ 的观测上，会差
   $k_B(1.6-1.1)=0.28\times0.5=0.14$ mag——比现在的 0.1 mag 精度还大。
3. 目标星与标准星**在同一帧**里时，$(X_t-X_s)\approx0$，这一项自动抵消，
   所以本项目的 10 颗星并不需要额外改正（这也是为什么之前"看起来"没问题）。

### 1.3 二阶消光（颜色相关消光）

消光系数本身随颜色变化（蓝星被消光得更厉害）：

$$
k_\lambda = k_{\lambda,0} + k_{\lambda,1}\,(B-V),
$$

此时定标式多一项 $-k_{\lambda,1}(B-V)(X-X_0)$。它和色项 $c_\lambda$ 在数学上是
"颜色×大气质量"的交叉项，**只有颜色跨度和大气质量跨度都足够大时才可分离**，
否则会互相污染（本项目就属于这种情况）。

---

## 2. 大气质量 $X$ 怎么算

### 2.1 两种常用公式

**平面平行大气（sec z）**，$h \gtrsim 20°$ 时误差 < 1%：

$$
X = \frac{1}{\sin h} = \sec z
$$

**Kasten & Young (1989)**，从地平线到天顶都能用：

$$
X = \frac{1}{\sin h + 0.50572\,(h + 6.07995)^{-1.6364}},\qquad h \text{ 以度为单位}
$$

| 高度角 h | 5° | 10° | 20° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|---|
| sec z | 11.47 | 5.76 | 2.92 | 2.00 | 1.41 | 1.15 | 1.00 |
| Kasten-Young | 10.31 | 5.59 | 2.90 | 1.995 | 1.413 | 1.154 | 1.000 |

两者在 $h>20°$ 时差 < 0.5%，本项目（$h\approx60°$）用哪个都一样。

### 2.2 从赤经赤纬到 $X$

$$
\text{GMST} = 280.46061837^\circ + 360.98564736629^\circ\,(JD - 2451545)
+ 0.000387933\,T^2 - \frac{T^3}{38710000}
$$

$$
\text{LST} = \text{GMST} + \lambda_{\rm east},\qquad H = \text{LST} - \alpha
$$

$$
\sin h = \sin\varphi\sin\delta + \cos\varphi\cos\delta\cos H
$$

**必须注意历元**：WCS 给的是 J2000 坐标，而 LST 是"当日平恒星时"，所以要先做岁差
（IAU 1976，Meeus 21.2）：

$$
\zeta = 2306.2181''T + 0.30188''T^2,\quad
z = 2306.2181''T + 1.09468''T^2,\quad
\theta = 2004.3109''T - 0.42665''T^2
$$

不做这一步，26 年后赤经差 0.36°，在大气质量上就是 0.005 的系统差。

### 2.3 视场内的差分消光

3.4°×2.3° 的视场里，边缘与中心的大气质量并不相同，且**随高度角降低而放大**
（下表为 `sa92_extinction.py fov` 对本项目 wcs_B.fits 的实算）：

| 观测时刻 | 中心 $X$ | $X$ 跨度 | $\Delta m_B=k_B\Delta X$ | $\Delta m_V$ |
|---|---|---|---|---|
| 近中天（12:26 UTC） | 1.091 | 0.030 | **0.009 mag** | 0.005 mag |
| 低空（16:00 UTC） | 1.641 | 0.143 | **0.040 mag** | 0.023 mag |

这正是评审里"残差随场半径轻微上扬"的一个可能来源——它和残余平场（3.5 节）
在诊断图上是**同一个形状**，二者会混在一起。

---

## 3. 消光系数 $k_\lambda$

### 3.1 典型值（海平面、中等气溶胶）

| 波段 | U | B | V | R | I |
|---|---|---|---|---|---|
| $k$ (mag/airmass) | 0.50 | 0.28 | 0.16 | 0.10 | 0.07 |

高海拔 / 干燥台址约为上表的 0.6–0.7 倍；沙尘或雾霾天可翻倍。
**这些只是默认假设**，不能当作本台址的真值：同一台址不同晚上的 $k$ 可以差 30%，
而 $k$ 差 0.05 在 $\Delta X=0.5$ 时就是 0.025 mag 的系统差。

### 3.2 两个"不能照抄文献"的理由

1. 本项目的"B/V"通过 8-bit JPG 反伽马得到，有效通带与 Johnson B/V 差别很大
   （评审 3.2 节：仪器 B−V 斜率只有 0.70–0.84），所以 $k$ 也必须在本系统内实测；
2. 消光与色项是耦合的（1.3 节），用文献 $k$ 而不重拟合色项，会把误差推给颜色。

---

## 4. 计算方法：$k$ 到底怎么定出来

### 4.1 联合最小二乘

把 $Z$、$k$、$c$ 一起解。对每颗标准星有

$$
y_i \equiv m_{{\rm cat},i} - m_{{\rm inst},i}
= Z_0 - k\,(X_i - X_0) + c\,(\text{color}_i - \text{color}_0)
$$

线性最小二乘（权重 $1/\sigma_i^2$），设计矩阵列为 $[1,\;-(X-X_0),\;(\text{color}-\text{color}_0)]$，
解出后协方差矩阵直接给误差，并可用于误差传播：

$$
\sigma^2_{m} = \sigma_{\rm inst}^2 + \mathbf{a}^\top \mathrm{Cov}\,\mathbf{a} + \mathrm{RMS}^2,
\qquad \mathbf{a} = (1,\;-(X-X_0),\;(\text{color}-\text{color}_0))
$$

### 4.2 为什么单视场不行（简并）

只有两列 $[1, -(X-X_0)]$ 时，$k$ 的方差是

$$
\sigma_k^2 = \frac{\sigma_{\rm res}^2}{\sum_i (X_i - \bar X)^2}
$$

视场内 $\sum(X_i-\bar X)^2$ 极小 → $\sigma_k$ 极大，且 $Z$ 与 $k$ 相关系数接近 −1。
用本项目真实残差算（12 颗 B 波段标准星、RMS=0.104）：

| 假设的视场跨度 | 拟合出的 $k_B$ | 真实值 |
|---|---|---|
| 0.044（$X\approx1.15$） | $2.84 \pm 0.59$ | ≈0.28 |
| 0.030（近中天实测） | $4.16 \pm 0.87$ | ≈0.28 |

两个数字都毫无物理意义，这就是**简并**的典型表现：$k$ 的取值完全由"视场里那点空气厚度差"
和噪声决定。V 波段同理（$k_V=0.05\pm0.53$）。

### 4.3 多少数据才够

$$
\sigma_k \approx \frac{\sigma_{\rm res}\sqrt{12/N}}{\Delta X}
$$

| 场景 | $N$ | $\sigma_{\rm res}$ | $\Delta X$ | $\sigma_k$ |
|---|---|---|---|---|
| 本项目（单视场） | 12 | 0.104 | 0.04 | ≈ 0.6（不可用） |
| 整夜 3 组场 | 30 | 0.05 | 0.8 | 0.02 |
| 理想 | 50 | 0.02 | 1.0 | 0.007 |

**要测 $k$，必须让同一批标准星在不同大气质量上被观测**：比如每个 Landolt 场在
$X\approx1.0$、1.4、1.8 各拍一组（间隔 1–1.5 小时），一共 ≥30 颗、单星精度 ≤0.05 mag。

---

## 5. 代码：`sa92_extinction.py`

### 5.1 函数一览

| 函数 | 作用 |
|---|---|
| `julian_date(dt)` | UTC → 儒略日（Meeus 7.1） |
| `gmst_deg(jd)` / `lst_deg(jd, lon)` | 平恒星时（Meeus 12.4） |
| `precess_j2000_to_date(ra, dec, jd)` | J2000 → 当日平赤道（Meeus 21.2） |
| `hour_angle_deg` / `altitude_deg` | 时角、高度角 |
| `airmass_secant(h)` / `airmass_kasten_young(h)` | 两种大气质量公式 |
| `airmass_from_radec(ra, dec, jd, lon, lat, model, epoch)` | 一步到位：坐标 → $X$ |
| `extinction_term(band, X, k)` | $k_\lambda X$ |
| `above_atmosphere(m, X, k, X_ref)` / `at_airmass(...)` | 消光改正正/反算 |
| `fit_extinction(...)` | $Z,k,c$（可选 $k_2$）联合加权拟合 + 协方差 + 简并判据 |
| `predicted_mag(fit, m_inst, X, color, e_inst)` | 改正星等 + 完整误差传播 |
| `ExtinctionFit.summary()` | 一行行打印结果与警告 |

### 5.2 命令行

```bash
# 1) 单点：某时刻某天区的大气质量与消光量
python ./sa92_extinction.py airmass --ra 13.7081 --dec -0.6967 --utc 2026-11-29T12:26 --lon 114 --lat 22.5

# 2) 视场四角的大气质量跨度（评估差分消光）
python ./sa92_extinction.py fov --wcs ./wcs_B.fits --utc 2026-11-29T16:00 --lon 114 --lat 22.5

# 3) 用带 airmass 列的标准星表联合拟合 Z、k、c
python ./sa92_extinction.py fit --csv ./standards_with_airmass.csv \
    --inst-col m_inst --cat-col cat_mag --airmass-col airmass --color-col cat_BV

# 4) 演示"单视场下 k 定不出来"
python ./sa92_extinction.py degeneracy --csv ./dsh/standards_B.csv --fov-half-span 0.022

# 5) 自检（对 astropy 与已知解析值核对，含合成数据回收测试）
python ./sa92_extinction.py selftest
```

`selftest` 的输出应该是"全部通过"：儒略日、GMST（vs astropy，误差 < 0.4 s）、
Kasten-Young 的三个参考点、高度角（vs astropy AltAz，含岁差）、
以及用 $k=0.25$ 的合成数据反解出 $0.254\pm0.02$。

### 5.3 怎么接进现有流水线

阶段四目前是单波段零点 + 色项。要让消光显式化，改动最小的是：给
`standards_<band>.csv` 加一列 `airmass`（用 WCS + 观测时刻算，见命令 1/2），
然后把

```python
zp, zp_err, used = fit_zeropoint(cat_mag, cat_err, m_inst, m_inst_err, good)
```

换成

```python
from sa92_extinction import fit_extinction, predicted_mag
fit = fit_extinction(m_inst, cat_mag, airmass, e_inst=m_inst_err,
                     e_cat=cat_err, color=cat_bv)
mag, err = predicted_mag(fit, m_inst_target, airmass_target, bv_target)
```

这样零点、消光、色项、误差一起出来，而且 `degenerate=True` 时会直接告警，
不会给出一个"看起来很小"的假误差。

---

## 6. 本项目数据实算

前提说明：亮场原始文件名已被微信改写（`微信图片_20261129202614_…`），
EXIF 也被剥掉了（27 张 JPG 全部无相机/时间/位置信息），所以**观测时刻与台址只能推测**。
文件名里的 `20261129 2026:14` 若当作当地时间（UTC+8），在东经 114° 的台址上，
SA92（RA 00:55, Dec +00°30′）恰好过中天：

| 量 | 值 |
|---|---|
| 观测时刻（推测） | 2026-11-29 20:26 CST = 12:26 UTC |
| LST | ≈ 0.59 h |
| 时角 H | ≈ −5°（刚过中天） |
| 高度角 h | 66°（纬度 22.5°）／49°（纬度 40°） |
| 大气质量 X | **1.09**（纬度 22.5°）／**1.32**（纬度 40°） |
| $k_B X$ / $k_V X$ | 0.31 / 0.18 mag（纬度 22.5°时） |

三点结论：

1. **这 10 颗星的星等不需要额外消光改正**——它们和标准星在同一帧里，
   $X$ 几乎完全相同，$k(X_t-X_s)$ 项自动抵消。项目没写消光代码，结果也"碰巧"是对的。
2. **但零点不是大气外零点**。$Z_B=21.1746$ 只在 $X\approx1.08$ 处成立。
   跨夜、跨大气质量复用时必须补 $k(X-X_0)$，否则 B 波段可有 0.1–0.3 mag 的系统差。
3. **本项目无法测出 $k$**：整夜只拍了一个场、一个大气质量。实测
   $$（无物理意义）、$k_V=0.05\pm0.53$，简并判据直接报警。
   要补齐，需要再拍 2 组（$X\approx1.4,\;1.8$）的 Landolt 场。

### 6.1 与评审其它结论的关系

- 评审 3.1 的"残差随星等变负/变正"：主因是 8-bit 量化与暗端偏差，不是消光。
- 评审 3.5 的"残差随场半径上扬"：可能是平场残余 **+** 差分消光（0.01–0.04 mag，B），
  两者形状相同，现有数据分不开。
- 评审 3.2 的"色项几乎不可约束"：二阶消光 $k_1$ 与色项 $c$ 是同一个自由度方向，
  缺少大气质量跨度时，二者都定不住。

---

## 7. 一次/二次消光是怎么被隐式吸收的（逐行映射）

这一节回答一个问题：代码里明明没有 $X$ 和 $k$，为什么结果"看起来没问题"？

### 7.1 推导：常数项吸收一次消光，斜率吸收二次消光

一帧图像里每颗标准星的大气质量是 $X_i = \bar X + \delta_i$，$\bar X$ 是整帧的平均值。
把定标式按 $\bar X$ 展开，并把二阶消光 $k_\lambda = k_0 + k_1(\text{color}-\text{color}_0)$ 代进去：

$$
m_{{\rm std},i}
= m_{{\rm inst},i} - k_\lambda X_i + Z_\lambda + c_\lambda(\text{color}_i-\text{color}_0)
$$

$$
= m_{{\rm inst},i}
+ \underbrace{\bigl[Z_\lambda - k_0\bar X\bigr]}_{Z_{\rm eff}}
+ \underbrace{\bigl[c_\lambda - k_1\bar X\bigr]}_{c_{\rm eff}}(\text{color}_i-\text{color}_0)
- k_0\,\delta_i
$$

代码对 $m_{\rm cat}-m_{\rm inst}$ 做逆方差加权平均（`fit_zeropoint`），得到的正是括号里那两项：

$$
\boxed{\;Z_{\rm eff}=Z_\lambda-k_\lambda\bar X\;}\qquad
\boxed{\;c_{\rm eff}=c_\lambda-k_1\bar X\;}
$$

**被吸收进常数项**的是 $-k_\lambda\bar X$（本项目 B 波段约 $-0.31$、V 约 $-0.18$ mag）；
**被吸收进斜率**的是 $-k_1\bar X$（量级 $0.02$–$0.05$ mag/mag）。
**没被吸收**的只有 $-k_0\delta_i$ 这一项——即视场内的大气质量差异，本项目只有 0.009 mag（B）。

### 7.2 逐行位置对照表（行号已核对）

| 文件 | 位置 | 关键语句 | 吸收/应用的物理量 |
|---|---|---|---|
| `sa92_photometry_calibrate.py` | `fit_zeropoint()` **L459–492**（L470 `diff = m_cat - m_inst`；L478、L488 加权均值） | `zp = Σw·d / Σw` | $Z_{\rm eff}=Z_\lambda-k_\lambda\bar X$（一次消光） |
| 同上 | **L585**（标准星 `cal_mag = m_inst + zp`）、**L644**（目标星 `tphot[band+'_mag'] = m_inst + zp`） | `m_inst + zp` | 应用 $Z_{\rm eff}$，此时消光已含在里面 |
| `sa92_bv_color_transform.py` | `robust_linear_fit()` **L41–62** | 加权线性 $y=a+bx$ + 3σ 剪切 | 截距吸收零点差，**斜率吸收** $-(k_{B1}-k_{V1})\bar X$ |
| 同上 | **L89–104**（L93 `z_bv,c_bv = fit(bv_inst, bv_cat)`；L101 `z_v,c_v = fit(bv_cat, v_diff)`） | 两条色项方程 | $c_{bv}=1+(c_B-c_V)-(k_{B1}-k_{V1})\bar X$；$c_V=c_{\rm phys,V}-k_{V1}\bar X$ |
| 同上 | **L115–121**（L118–121 计算 `bv_inst_t`、`bv_t`、`v_t`、`b_t`） | 把 $c_{bv},c_V$ 用到目标星 | 应用，二次消光已含在 $c_{\rm eff}$ 里 |
| `sa92_pick_best10.py` | `fit_zeropoint()` **L289–306**；调用 **L516–517** | 与 calibrate 完全相同 | $Z_{\rm eff}$ |
| 同上 | `robust_linear_fit()` **L309–322**；调用 **L520–530**（L524、L528） | 联合色项拟合 | $c_{bv}$、$c_V$（吸收 $-k_1\bar X$） |

> 说明：`fit_zeropoint` 里那 3 轮 3σ 剪切（L474–484 / L293–301）不会改变上面的结论——
> 剪切只剔除离群星，剩下的仍是 $\langle m_{\rm cat}-m_{\rm inst}\rangle$。

### 7.3 本项目实算：把吸收的量反解出来

取推断的观测条件 $\bar X=1.0906$（近中天）、$k_B=0.28$、$k_V=0.16$、$k_1=0.03$：

| 量 | 代码值（有效） | 反解（物理/大气外） | 被吸收的量 |
|---|---|---|---|
| $Z_B$ | $21.1746$ | $\mathbf{21.4800}$ | $-0.3054$ mag |
| $Z_V$ | $20.9322$ | $\mathbf{21.1067}$ | $-0.1745$ mag |
| $c_V$ | $0.0192$ | $\approx 0.0519$ | $-0.0327$ mag/mag |
| $c_{bv}$ | $0.8246$ | $1+(c_B-c_V)-(k_{B1}-k_{V1})\bar X$ | — |

跨大气质量使用时的改正量（加到星等上，$Z_{\rm eff}$、$c_{\rm eff}$ 保持原值）：

| 目标 $X_t$ | 1.00 | 1.10 | 1.20 | 1.40 | 1.60 | 1.80 |
|---|---|---|---|---|---|---|
| $\Delta m_B=-k_B(X_t-\bar X)$ | +0.025 | −0.003 | −0.031 | −0.087 | −0.143 | −0.199 |
| $\Delta m_V=-k_V(X_t-\bar X)$ | +0.014 | −0.002 | −0.018 | −0.050 | −0.081 | −0.114 |

### 7.4 三条使用规则

1. **同一帧内的目标星**（本项目现状）：直接用 $Z_{\rm eff}$ 和 $c_{\rm eff}$，不加任何改正——
   $\delta_i\approx0$，$k_0\delta_i$ 小于 0.01 mag。这就是"没写消光也没出错"的原因。
2. **跨帧 / 跨夜 / 换场**：$m = m_{\rm inst} - k_\lambda(X_t-\bar X) + Z_{\rm eff} + c_{\rm eff}\Delta\text{color}$，
   即只补一个差分项，两个有效量都不用动。
3. **要对外汇报"大气外零点"**：$Z_\lambda = Z_{\rm eff} + k_\lambda\bar X$，
   同时必须声明所假设的 $k_\lambda$ 与 $\bar X$，否则这个数不可比较。

### 7.5 反解工具

```bash
python ./sa92_extinction.py effective --band B --zp 21.1746 --airmass 1.0906 --k 0.28
python ./sa92_extinction.py effective --band V --zp 20.9322 --airmass 1.0906 --c-eff 0.0192 --k2 0.03
```

输出即上表：$Z_{\rm zenith}$、被吸收的量、以及针对任意 $X_t$ 的差分改正表。

---

## 8. 搜索记录（为什么说"原来没有"）

| 位置 | 检查内容 | 结果 |
|---|---|---|
| 9 个 `.py`（含 `ping/make_master_flats.py`） | `airmass/extinction/消光/大气/zenith/secz/k_B/k_V` | 无（除本次新建） |
| 2 个 `.md` 工作流 | 同上 | 无 |
| `dsh/*.csv`、`*.txt` | 同上 | 无 |
| 7 个 FITS 主头 | `AIRMASS/EXTINCT/OBSGEO/SITE/LAT/LON/ALT/ZEN` | 无（WCS 文件 791 关键字里只有 LONPOLE/LATPOLE） |
| 27 张 JPG | EXIF 全 IFD + GPS + XMP + APP13 + JPEG COM | 全部空，或被微信剥掉 |
| 用户目录（Downloads/Desktop/Documents，深度 4，文本类） | 关键词内容检索 | 仅命中另一套物理题库（`Downloads\43\amv-phys`，"消光"是光学题）与本模块 |

---

## 9. 参考

1. Bouguer P. (1729) — 大气消光的指数定律。
2. Hardie R. H. (1962) — 天文测光中的消光与大气质量；*Astronomical Techniques*.
3. Kasten F. & Young A. T. (1989) — Revised optical air mass tables, *Applied Optics* **28**, 4735.
4. Young A. T. (1994) — Air mass and refraction, *Applied Optics* **33**, 1108.
5. Bessell M. S. (1990) — UBVRI passbands, *PASP* **102**, 1181（消光系数与色项）。
6. Landolt A. U. (1992) — *AJ* **104**, 340；Landolt (2009) — *AJ* **137**, 4186（本项目标准星来源）。
7. Meeus J., *Astronomical Algorithms*, 2nd ed. — 第 7 章（儒略日）、12 章（恒星时）、21 章（岁差）。

