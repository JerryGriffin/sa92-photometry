#!/usr/bin/env python3
"""DAOStarFinder 构造器：兼容不同 photutils 版本的形状判据参数，并支持"放宽"模式。

背景（见评审 B1）：默认 `sharpness` 下限 0.2 会把偏胖的亮星像当坏星剔除——
本项目 V 波段的 92 507（V=11.33、峰值 SNR 72）就是这么被漏掉的。
"""

from __future__ import annotations

from photutils.detection import DAOStarFinder

# 放宽模式的形状判据：sharpness 0~2，圆度 -3~3
RELAXED_SHARPNESS = (0.0, 2.0)
RELAXED_ROUNDNESS = (-3.0, 3.0)


def make_dao(fwhm: float, threshold: float, relaxed: bool = False) -> DAOStarFinder:
    """按 photutils 版本选择参数名，返回配置好的 DAOStarFinder。"""
    if not relaxed:
        return DAOStarFinder(fwhm=fwhm, threshold=threshold)
    try:
        # photutils >= 2.0 / 3.x 推荐写法
        return DAOStarFinder(
            fwhm=fwhm, threshold=threshold,
            sharpness_range=RELAXED_SHARPNESS, roundness_range=RELAXED_ROUNDNESS,
        )
    except TypeError:
        # 老版本
        return DAOStarFinder(
            fwhm=fwhm, threshold=threshold,
            sharplo=RELAXED_SHARPNESS[0], sharphi=RELAXED_SHARPNESS[1],
            roundlo=RELAXED_ROUNDNESS[0], roundhi=RELAXED_ROUNDNESS[1],
        )
