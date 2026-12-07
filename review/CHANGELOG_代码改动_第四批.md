# 代码改动记录（第四批：收尾）

本批完成上一轮列出的 #1 #2 #3，并把交付物收敛成"锁定目标 + 当前流水线"。

## 11. #1 对齐变换复用（最后一个正确性问题）

`sa92_preprocess_stack.py`：原来 `aa.register()` 内部算一次变换，饱和掩膜又用
`aa.find_transform()` **重算一次**；现在只求一次 `transform`，图像与掩膜都用同一个：

```python
transform, _ = aa.find_transform(np.nan_to_num(cal, nan=0.0), ref_clean)
aligned, footprint = aa.apply_transform(transform, src_ma, ref_clean, propagate_mask=True)
sat_float, _ = aa.apply_transform(transform, smask.astype(np.float32), ref_clean)
```

等价性验证：重跑 V 波段叠加，**数据 sha1 与旧栈完全一致**（`8b61e56856e41b67`）。

## 12. #2 清理

| 项 | 改动 |
|---|---|
| A8 | 星表无误差列时默认 0.01 → **0.03**（Landolt 典型 0.01–0.05） |
| C3 | `pd.merge` 加 `validate="one_to_one"` + 重名检查 + 只在一侧出现的星给出告警 |
| 重复函数 | `annotate` 的 `centroid_cols` / `parse_catalog_skycoords` 改从 `sa92_photometry` import；`preprocess` 保留自己的 `centroid_cols`（阶段隔离） |
| 死 import | 清掉重构后遗留的 `ApertureStats`/`CircularAnnulus`/`aperture_photometry`/`flux_variance` 等 |
| 使用陷阱 | `pick_best10` 现在**自动优先使用 `wcs_*_refit.fits`**（之前默认用未精修的 WCS，导致 B/V 匹配 0 对） |

## 13. #3 重新叠加（让 B3 / QC 真正生效）

V 栈像素不变，但 **B 栈的参考帧变了**（FWHM 估计从 box=9 改成 ±12 后，最小 FWHM 帧换了一个），
因此 B 栈整体平移 7.3 px、`FWHM_MED` 从 8.13 → **10.51**（V：8.00 → 10.24）。

连锁反应（全部重新跑过）：

1. WCS 必须重解：B 的偏差从 5.6″ 变成 **19.1″**，精修后残差 0.42 px；V 1.9″ → 0.35 px。
2. 匹配到的标准星：B 19 → **22** 颗，V 34 颗。
3. 孔径随 FWHM 放大：B 12.67 → **16.70 px**（+0.079 mag 改正），V 7.95 → **8.19 px**（+0.064 mag）。

| 量 | 上一轮 | 本轮 |
|---|---|---|
| `Z_B` / `RMS_B` | 21.0965 / 0.1035 | 21.0963 / 0.1097 |
| `Z_V` / `RMS_V` | 20.8492 / 0.0351 | 20.8689 / 0.0401 |
| 联合 `c_BV` / `RMS_BV` | 0.8043 / 0.0803 | 0.7939 / 0.0834 |

B 的散差略增（0.103 → 0.110），原因是 FWHM 变大约 30%、孔径随之变大、天空噪声面积增加——
与上一轮"2.5×FWHM 反而更差"的结论一致。

## 14. 两个新发现

**（1）"自动选最优 10 颗"并不稳定。** 换参考帧 / 改 FWHM 后，SNR 排行榜在约 150 颗几乎等亮的候选里重排，
新旧两版只有 **2/10** 重合。原因是候选池里大家的 SNR 都差不多（±10% 就能改写排名）。

**（2）B 波段的联合残差 RMS 被单颗离群星放大。** 13 颗拟合样本里 92 425 的 `resid_B = −0.48`，
把它去掉 RMS_B 从 0.162 降到 0.095。这说明当前只用 BV 关系做剪切，没有对 B 残差单独剪切。

## 15. 交付物收敛：锁目标 + 当前流水线

既然自动选星不稳定，改用**固定目标表**跑当前流水线（文档里的"方式 B"）：

```bash
python ./sa92_photometry_calibrate.py ... --band B --targets-csv ./dsh/targets.csv --out-dir ./dsh
python ./sa92_photometry_calibrate.py ... --band V --targets-csv ./dsh/targets.csv --out-dir ./dsh
python ./sa92_bv_color_transform.py --std-b ./dsh/standards_B.csv --std-v ./dsh/standards_V.csv \
       --tgt-b ./dsh/targets_B.csv --tgt-v ./dsh/targets_V.csv --out ./dsh/targets_BV_calibrated.csv
```

* `dsh/targets.csv`：10 颗星的名字 + 坐标（来自第一次运行的成果，锁定不再变）
* `dsh/targets_BV_calibrated.csv`：**推荐交付**——有名、双波段联合定标、带 `calib_model`/`zp_source`
* `dsh/best10_BV_calibrated.csv`：自动选星结果（当前流水线），星名标注为 `unresolved (offline)`

锁定的 10 颗星相对基线（第一次运行）的变化：

| 统计 | ΔV | ΔB | ΔB−V |
|---|---|---|---|
| 平均 | **−0.003** | **+0.008** | +0.011 |
| 范围 | −0.023 … +0.012 | −0.015 … +0.023 | — |
| 误差 | 0.033 | 0.093 | — |

也就是说：**换了三次预处理/定标口径之后，这 10 颗星的星等总共只动了 0.01 mag 量级**，
说明流水线现在对流程细节不再敏感——这正是前三批改动的目的。

## 仍未做

- V 波段的椭圆孔径 / PSF 拟合测光（对抗 0.25 的椭率）。
- 参数配置化 + 运行 manifest（每个产物记下命令、输入哈希、参数）。
- B 残差单独剪切（30 分钟内可做）。
- 星名解析需要联网（本机代理对 SIMBAD/VizieR 一律 404）。
