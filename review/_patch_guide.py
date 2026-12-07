import pathlib

p = pathlib.Path('sa92_extinction_guide.md')
lines = p.read_text(encoding='utf-8').split('\n')

new_block = [
    '> 结论先行：**本项目没有显式的 `airmass` / `k` 变量，但一次、二次消光都被隐式吸收进了',
    '> 有效零点 `Z_eff` 与有效色项 `c_eff`** —— 逐行位置见第 9 节',
    '> （`fit_zeropoint()`、`robust_linear_fit()` 及其应用处）。本文件把公式、计算方法、',
    '> 逐行映射，以及新写的 `sa92_extinction.py`（大气质量 + 联合拟合 + 反解工具）整理成一套可用的东西。',
    '>',
    '> 关键词搜索记录见第 7 节：`airmass / extinction / 消光 / 大气 / secz / zenith` 在 9 个脚本、',
    '> 工作流 md、6 个 FITS 头（WCS 文件 791 个关键字）、27 张 JPG 的 EXIF/XMP 里都没有出现——',
    '> **显式部分要新建，隐式部分要按第 9 节反解**。',
]

assert lines[2].startswith('> 结论先行'), lines[2]
lines[2:9] = new_block

# 在文末追加第 9 节
section9 = r'''
---

## 9. 一次/二次消光是怎么被隐式吸收的（逐行映射）

这一节回答一个问题：代码里明明没有 $X$ 和 $k$，为什么结果"看起来没问题"？

### 9.1 推导：常数项吸收一次消光，斜率吸收二次消光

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

### 9.2 逐行位置对照表（行号已核对）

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

### 9.3 本项目实算：把吸收的量反解出来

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

### 9.4 三条使用规则

1. **同一帧内的目标星**（本项目现状）：直接用 $Z_{\rm eff}$ 和 $c_{\rm eff}$，不加任何改正——
   $\delta_i\approx0$，$k_0\delta_i$ 小于 0.01 mag。这就是"没写消光也没出错"的原因。
2. **跨帧 / 跨夜 / 换场**：$m = m_{\rm inst} - k_\lambda(X_t-\bar X) + Z_{\rm eff} + c_{\rm eff}\Delta\text{color}$，
   即只补一个差分项，两个有效量都不用动。
3. **要对外汇报"大气外零点"**：$Z_\lambda = Z_{\rm eff} + k_\lambda\bar X$，
   同时必须声明所假设的 $k_\lambda$ 与 $\bar X$，否则这个数不可比较。

### 9.5 反解工具

```bash
python ./sa92_extinction.py effective --band B --zp 21.1746 --airmass 1.0906 --k 0.28
python ./sa92_extinction.py effective --band V --zp 20.9322 --airmass 1.0906 --c-eff 0.0192 --k2 0.03
```

输出即上表：$Z_{\rm zenith}$、被吸收的量、以及针对任意 $X_t$ 的差分改正表。
'''
lines = lines + section9.split('\n')
p.write_text('\n'.join(lines), encoding='utf-8')
print('ok, total lines', len(lines))
