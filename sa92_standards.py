#!/usr/bin/env python3
"""
SA92 标准星：选择策略、色项模型、覆盖度/外推误差。

这一层回答三个问题（对应"标准星到底怎么选"的七条原则）：

1. **谁能进样本** —— 逐颗给出状态与原因（视场内/匹配/饱和/SNR/孤立性），
   并把"被 3σ 剪切剔除"也记录下来（原来只能看到 status=used，看不到 fit 归属）。
2. **模型该用几次** —— 线性 vs 二次用 F 检验自动判；同时对残差做颜色斜率检验，
   输出斜率与其误差（本项目 0σ，说明线性足够）。
3. **目标落在样本外怎么办** —— 不是拍脑袋加 0.1 mag，而是用色项拟合的协方差把
   预测误差传播到目标颜色上：

       σ_pred²(Δc) = σ_z² + 2Δc·cov(z,c) + Δc²·σ_c²

   再叠加模型残差 RMS。目标离样本越远，误差越大，且完全可复现。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_CLIP = 3.0


@dataclass
class ColorModel:
    """色项模型（可线性/二次，已中心化）。"""

    kind: str
    coef: np.ndarray            # [z, c1] 或 [z, c1, c2]
    cov: np.ndarray
    x0: float
    rms: float
    n_used: int
    n_total: int
    clipped: np.ndarray
    resid_slope: float = 0.0
    resid_slope_err: float = 0.0
    quad_sig: float = 0.0
    notes: list[str] = field(default_factory=list)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xc = np.asarray(x, dtype=float) - self.x0
        out = np.full(xc.shape, self.coef[0], dtype=float)
        out += self.coef[1] * xc
        if self.kind == "quadratic":
            out += self.coef[2] * xc ** 2
        return out

    def design(self, x: np.ndarray) -> np.ndarray:
        xc = np.asarray(x, dtype=float) - self.x0
        cols = [np.ones_like(xc), xc]
        if self.kind == "quadratic":
            cols.append(xc ** 2)
        return np.column_stack(cols)

    def deriv(self, x: np.ndarray) -> np.ndarray:
        """d(predict)/dx：线性为常数 c1，二次为 c1 + 2·c2·(x−x0)。"""
        xc = np.asarray(x, dtype=float) - self.x0
        if self.kind == "quadratic":
            return self.coef[1] + 2.0 * self.coef[2] * xc
        return np.full_like(xc, self.coef[1], dtype=float)

    def predict_sigma(self, x: np.ndarray) -> np.ndarray:
        """预测误差：模型参数的不确定度如何随离样本中心的距离放大。"""
        a = self.design(x)
        var = np.einsum("ij,jk,ik->i", a, self.cov, a)
        return np.sqrt(np.maximum(var, 0.0) + self.rms ** 2)

    def summary(self) -> str:
        names = ["z", "c1"] + (["c2"] if self.kind == "quadratic" else [])
        parts = [f"{n}={v:+.4f}±{np.sqrt(self.cov[i, i]):.4f}"
                 for i, (n, v) in enumerate(zip(names, self.coef))]
        s = (f"色项模型({self.kind}, 中心 {self.x0:.3f}): " + ", ".join(parts)
             + f" | RMS={self.rms:.4f} | 样本 {self.n_used}/{self.n_total}")
        s += f"\n  残差 vs 颜色斜率 = {self.resid_slope:+.4f} ± {self.resid_slope_err:.4f}"
        s += ("（无显著斜率，线性足够）" if abs(self.resid_slope) < 2 * self.resid_slope_err
              else "（存在显著斜率，应改用二次项）")
        if self.kind == "quadratic":
            s += f"\n  二次项显著性 = {self.quad_sig:.1f}σ"
        return s


def propagate_bv_errors(
    model_bv: ColorModel,
    model_v: ColorModel,
    bv_inst: np.ndarray,
    e_b_inst: np.ndarray,
    e_v_inst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    把 B/V 仪器星等误差与两条色项模型的预测误差传播到 (B−V)、V、B。

    设 bv_t = f(bv_inst)（bv_inst = m_B − m_V），v_corr = g(bv_t)，
    V = m_inst_V + v_corr，B = V + bv_t。注意 V 与 B 共享 m_inst_V 和 bv_t，
    因此不能把两者当独立量做平方和，必须用下面的导数传播：

        dV/dm_V = 1 − d_v·d_bv        dV/dm_B = d_v·d_bv
        dB/dm_V = 1 − (1+d_v)·d_bv    dB/dm_B = (1+d_v)·d_bv

    模型自身的不确定度（模型参数协方差 + RMS）另加：
        V: v_pred_sig² + (d_v·bv_pred_sig)²
        B: v_pred_sig² + ((1+d_v)·bv_pred_sig)²

    返回 (bv_t, bv_err, v_corr, v_err, b_err)。
    """
    bv_inst = np.asarray(bv_inst, dtype=float)
    e_b_inst = np.asarray(e_b_inst, dtype=float)
    e_v_inst = np.asarray(e_v_inst, dtype=float)

    bv_t = model_bv.predict(bv_inst)
    d_bv = model_bv.deriv(bv_inst)
    v_corr = model_v.predict(bv_t)
    d_v = model_v.deriv(bv_t)

    e_bv_inst = np.hypot(e_b_inst, e_v_inst)
    bv_pred_sig = model_bv.predict_sigma(bv_inst)
    v_pred_sig = model_v.predict_sigma(bv_t)

    bv_err = np.sqrt((d_bv * e_bv_inst) ** 2 + bv_pred_sig ** 2)

    dV_dmV = 1.0 - d_v * d_bv
    dV_dmB = d_v * d_bv
    dB_dmV = 1.0 - (1.0 + d_v) * d_bv
    dB_dmB = (1.0 + d_v) * d_bv

    v_var = ((dV_dmV * e_v_inst) ** 2 + (dV_dmB * e_b_inst) ** 2
             + v_pred_sig ** 2 + (d_v * bv_pred_sig) ** 2)
    b_var = ((dB_dmV * e_v_inst) ** 2 + (dB_dmB * e_b_inst) ** 2
             + v_pred_sig ** 2 + ((1.0 + d_v) * bv_pred_sig) ** 2)
    return bv_t, bv_err, v_corr, np.sqrt(v_var), np.sqrt(b_var)


def _wls(design: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    res = y - design @ coef
    dof = max(len(y) - design.shape[1], 1)
    s2 = float((w * res ** 2).sum() / dof)
    cov = s2 * np.linalg.inv(design.T @ (design * w[:, None]))
    return coef, cov


def _resid_slope(x: np.ndarray, res: np.ndarray) -> tuple[float, float]:
    a = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(a, res, rcond=None)
    r = res - a @ coef
    dof = max(len(x) - 2, 1)
    s2 = float(r @ r / dof)
    cov = s2 * np.linalg.inv(a.T @ a)
    return float(coef[1]), float(np.sqrt(cov[1, 1]))


def fit_color_transform(
    x_inst: np.ndarray,
    x_cat: np.ndarray,
    yerr: np.ndarray | None = None,
    kind: str = "auto",
    clip: float = DEFAULT_CLIP,
    min_quad_sigma: float = 3.0,
) -> ColorModel:
    """
    拟合 (仪器色) → (真实色)。kind="auto" 时先线性，二次项显著（>min_quad_sigma）才采用。

    注意：残差斜率检验在**同一个（剪切后的）样本**上做，且剪切标记会一并返回，
    避免"表里写 used、拟合却没用到"这种看不清的情况。
    """
    x_inst = np.asarray(x_inst, float)
    x_cat = np.asarray(x_cat, float)
    n = len(x_inst)
    yerr = np.full(n, 0.02) if yerr is None else np.asarray(yerr, float)
    ok = np.isfinite(x_inst) & np.isfinite(x_cat) & np.isfinite(yerr) & (yerr > 0)
    if ok.sum() < 4:
        raise ValueError(f"有效标准星只有 {int(ok.sum())} 颗，无法拟合色项")

    x0 = float(np.mean(x_inst[ok]))
    w_all = 1.0 / np.maximum(yerr, 1e-6) ** 2
    mask = ok.copy()

    def one_round(deg: int):
        nonlocal mask
        cols = [np.ones(mask.sum()), x_inst[mask] - x0]
        if deg == 2:
            cols.append((x_inst[mask] - x0) ** 2)
        d = np.column_stack(cols)
        return _wls(d, x_cat[mask], w_all[mask])

    def clip_fit(deg: int) -> None:
        """从全样本重新开始，做 5 轮单调 3σ 剪切。"""
        nonlocal mask
        mask = ok.copy()
        for _ in range(5):
            coef, cov = one_round(deg)
            d_all = np.column_stack([np.ones(n), x_inst - x0] +
                                    ([(x_inst - x0) ** 2] if deg == 2 else []))
            res = x_cat - d_all @ coef
            mad = float(np.median(np.abs(res[mask] - np.median(res[mask]))))
            new = ok & (np.abs(res) <= clip * max(1.4826 * mad, 0.01))
            if new.sum() < 4 or np.array_equal(new, mask):
                break
            mask = new

    deg = 1 if kind == "linear" else 2
    clip_fit(deg)

    quad_sig = 0.0
    if kind == "auto":
        try:
            c2, cov2 = one_round(2)
            quad_sig = abs(float(c2[2])) / max(float(np.sqrt(cov2[2, 2])), 1e-9)
        except Exception:
            quad_sig = 0.0
        if quad_sig >= min_quad_sigma:
            deg = 2
            clip_fit(2)
        else:
            # 二次项不显著：必须回到全样本重做线性剪切，
            # 不能沿用二次模型的剪切结果（否则被二次项吸收的离群点会留在线性样本里）。
            deg = 1
            clip_fit(1)

    coef, cov = one_round(deg)
    d_all = np.column_stack([np.ones(n), x_inst - x0] +
                            ([(x_inst - x0) ** 2] if deg == 2 else []))
    res = x_cat - d_all @ coef
    slope, slope_err = _resid_slope(x_inst[mask], res[mask])
    rms = float(np.sqrt(np.mean(res[mask] ** 2)))

    notes = []
    if abs(slope) >= 2 * slope_err:
        notes.append(f"残差仍有颜色斜率 {slope:+.3f}±{slope_err:.3f}，建议用 kind='quadratic'")
    if mask.sum() < 8:
        notes.append(f"样本仅 {int(mask.sum())} 颗，色项不确定度偏大")

    return ColorModel(
        kind="quadratic" if deg == 2 else "linear",
        coef=coef, cov=cov, x0=x0, rms=rms,
        n_used=int(mask.sum()), n_total=n,
        clipped=(ok & ~mask) | (~ok),
        resid_slope=slope, resid_slope_err=slope_err,
        quad_sig=quad_sig if kind == "auto" else 0.0,
        notes=notes,
    )


def coverage_report(
    model: ColorModel,
    target_color: np.ndarray,
    sample_color: np.ndarray,
) -> pd.DataFrame:
    """
    逐目标给出"离样本多远"以及由此带来的额外不确定度。

    Δcolor = 目标色 − 样本均值；
    σ_extrap = sqrt(max(σ_pred(目标色)² − σ_pred(样本中心)², 0))，
    即按**方差（平方差）**做差，而不是把两个 σ 直接相减。
    样本内（|Δcolor| <= 1σ_sample）时 σ_extrap≈0。
    """
    t = np.asarray(target_color, float)
    s = np.asarray(sample_color, float)
    s = s[np.isfinite(s)]
    mu, sd = float(np.mean(s)), float(np.std(s))
    delta = t - mu
    sig_t = model.predict_sigma(t)
    sig_0 = model.predict_sigma(np.array([mu]))[0]
    extrap = np.sqrt(np.maximum(sig_t ** 2 - sig_0 ** 2, 0.0))
    inside = (t >= s.min()) & (t <= s.max())
    return pd.DataFrame({
        "color": t,
        "delta_color": delta,
        "sigma_extrap": extrap,
        "inside_sample": inside,
        "n_sigma_out": np.where(inside, 0.0, np.abs(delta) / max(sd, 1e-6)),
    })


def linearity_report(mag_cat, resid, target_mags, warn_threshold: float = 0.05) -> dict:
    """亮端线性度检查。

    用标准星的 (星等, 残差) 拟合 resid = a + b·mag，再把直线外推到目标星的亮度上，
    判断定标在该亮度处是否还成立。

    动机（本项目实测）：8-bit JPEG 只有约 2 mag 的动态余量（天光 40 → 饱和 255），
    比这更亮的目标落在传感器/JPEG 的"肩部"，实测流量系统性偏低；
    而标准星若全部偏暗，拟合 RMS 会很好看，问题完全不可见。
    用 APASS 外部验证才发现：V 比 11.4 亮的部分，偏差约 −0.4 mag/mag。
    """
    m = np.asarray(mag_cat, float)
    r = np.asarray(resid, float)
    ok = np.isfinite(m) & np.isfinite(r)
    out = {"slope": float("nan"), "slope_err": float("nan"),
           "bias_at_targets": np.array([]), "worst": 0.0, "flag": False,
           "n": int(ok.sum()), "mag_range": (float("nan"), float("nan"))}
    if ok.sum() < 5:
        return out
    a = np.column_stack([np.ones(int(ok.sum())), m[ok]])
    coef, *_ = np.linalg.lstsq(a, r[ok], rcond=None)
    rr = r[ok] - a @ coef
    dof = max(int(ok.sum()) - 2, 1)
    s2 = float(rr @ rr / dof)
    cov = s2 * np.linalg.inv(a.T @ a)
    tg = np.asarray(target_mags, float)
    bias = coef[0] + coef[1] * tg
    # 全样本线性拟合会被暗端（+0.3~0.4）拉平，看不见亮端的"拐点"。
    # 所以另外看最亮那一小撮标准星的残差均值是否显著为正。
    mags = m[ok]
    res = r[ok]
    k = max(3, int(round(0.10 * len(mags))))
    idx_bright = np.argsort(mags)[:k]
    bright_mean = float(np.mean(res[idx_bright]))
    med_res = float(np.median(res))
    out.update({
        "slope": float(coef[1]),
        "slope_err": float(np.sqrt(cov[1, 1])),
        "bias_at_targets": bias,
        "worst": float(np.max(np.abs(bias))) if len(bias) else 0.0,
        "flag": bool(len(bias) and np.max(np.abs(bias)) > warn_threshold),
        "mag_range": (float(m[ok].min()), float(m[ok].max())),
        "bright_mean_resid": bright_mean,
        "bright_n": int(k),
        "bright_mag": float(mags[idx_bright].max()),
        "bright_flag": bool(bright_mean - med_res > 0.10),
    })
    return out
