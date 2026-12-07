#!/usr/bin/env python3
"""孔径测光的误差模型（含非理想噪声项）与相关常数。

原实现（`measure_positions` / `find_optimal_aperture_cog`）只用理想泊松 + 天光：

    σ_F² = net + A·σ_bkg²·(1 + A/n_sky)

但本项目是 8-bit JPG、微信二次压缩、经仿射重采样叠加的图像，相邻像元存在相关性，
真实误差明显更大（V 通道形式误差 ~0.02 mag 而实际残差 RMS 0.072 mag）。这里加一个
"超定项"：

    σ_F² = net + A·σ_bkg²·(1 + A/n_sky) + (η·net)²

η 常取 0.01–0.03，代表重采样/压缩/平场残余带来的乘性误差；它对亮星起主导作用，
正是之前被低估的那部分。
"""

from __future__ import annotations

import numpy as np

DEFAULT_NOISE_FACTOR = 0.015


def flux_variance(
    net: np.ndarray,
    area: float | np.ndarray,
    bkg_std: np.ndarray,
    n_sky: np.ndarray,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
) -> np.ndarray:
    """返回净流量方差 σ_F²。"""
    net = np.asarray(net, dtype=float)
    area = np.asarray(area, dtype=float)
    n_sky = np.maximum(np.asarray(n_sky, dtype=float), 1.0)
    var = (np.maximum(net, 0.0)
           + area * np.asarray(bkg_std, dtype=float) ** 2 * (1.0 + area / n_sky)
           + (noise_factor * np.maximum(net, 0.0)) ** 2)
    return var


def flux_error(net, area, bkg_std, n_sky, noise_factor: float = DEFAULT_NOISE_FACTOR) -> np.ndarray:
    return np.sqrt(flux_variance(net, area, bkg_std, n_sky, noise_factor))


def mag_error(snr: np.ndarray) -> np.ndarray:
    """1.0857/SNR，SNR<=0 处为 NaN。"""
    snr = np.asarray(snr, dtype=float)
    return np.where(snr > 0, 1.085736 / np.maximum(snr, 1e-12), np.nan)
