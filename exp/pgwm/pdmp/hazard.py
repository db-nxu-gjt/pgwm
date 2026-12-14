# -*- coding: utf-8 -*-
"""B3: Weibull 比例风险（PH）—— 尺度 III 故障率 λ(t|Z) = λ₀(t)·exp(βᵀZ)。

λ₀(t) = (k/η)(t/η)^(k-1) 为 Weibull 基线风险（k 形状 / η 尺度）。
两个口径：
  * 无协变量（β=∅）—— Weibull 基线（执行计划要求的对照数字来源）
  * 全协变量（Z = [湍流强度, 低温暴露]）—— 协变量 PH
估计：事件间隔右删失似然的 MLE（L-BFGS-B，log 参数化保证正性）。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


class WeibullPH:
    """Weibull PH 模型。β 为 None 时退化为无协变量 Weibull 基线。"""

    def __init__(self) -> None:
        self.k = None          # 形状
        self.eta = None        # 尺度（天）
        self.beta = None       # (p,) 协变量系数；None = 基线口径
        self.nll_ = None       # 拟合负对数似然
        self.converged_ = False

    # -------------------------------------------------------------- hazard
    def cum_hazard(self, t: np.ndarray, Z: np.ndarray | None = None
                   ) -> np.ndarray:
        """H(t|Z) = exp(βᵀZ)·(t/η)^k（t: 间隔时长，天）。"""
        t = np.asarray(t, float)
        H = (np.maximum(t, EPS) / self.eta) ** self.k
        if self.beta is not None:
            H = H * np.exp(np.clip(Z @ self.beta, -50, 50))
        return H

    def risk_score(self, Z_mean: np.ndarray, horizon_days: float = 1.0
                   ) -> np.ndarray:
        """未来 horizon 天的条件累积风险评分（AUC 用，Z_mean: (n,p) 窗口均值）。"""
        return self.cum_hazard(np.full(len(Z_mean), horizon_days), Z_mean)

    # ---------------------------------------------------------------- fit
    @staticmethod
    def _pack(k, eta, beta):
        v = [np.log(k), np.log(eta)]
        return np.concatenate([v, np.asarray(beta, float)]) if beta is not None else np.array(v)

    @staticmethod
    def _unpack(x, with_beta: bool):
        k, eta = np.exp(x[0]), np.exp(x[1])
        beta = x[2:] if with_beta else None
        return k, eta, beta

    @staticmethod
    def _nll(x, t, Z, delta, with_beta: bool) -> float:
        """右删失 Weibull-PH 负对数似然。

        log λ = log k − k·log η + (k−1)·log t + βᵀZ；H = exp(βᵀZ)·(t/η)^k
        nll = Σ δ·(−log λ) + H
        """
        k, eta, beta = WeibullPH._unpack(x, with_beta)
        if not (0.05 < k < 20) or not (1e-4 < eta < 1e5):
            return 1e12
        logt = np.log(np.maximum(t, EPS))
        logl = (np.log(k) - k * np.log(eta) + (k - 1) * logt)
        lin = 0.0
        if with_beta:
            lin = np.clip(Z @ beta, -50, 50)
            logl = logl + lin
        H = np.exp(lin) * (np.maximum(t, EPS) / eta) ** k
        return float(np.sum(delta * (-logl) + H))

    def fit(self, t: np.ndarray, delta: np.ndarray,
            Z: np.ndarray | None = None) -> "WeibullPH":
        """t: 事件间隔（删失时长），delta: 1=事件发生 / 0=右删失，Z: (n,p)。"""
        t = np.asarray(t, float)
        delta = np.asarray(delta, float)
        with_beta = Z is not None and Z.shape[1] > 0
        Zc = np.asarray(Z, float) if with_beta else None
        # 初值：基线 Weibull 矩估计 + 零系数
        m, v = t[delta == 1].mean(), t[delta == 1].std() + 1e-6
        k0 = 1.1 + (m / v) ** 2
        x0 = self._pack(k0, max(m, 1e-2), np.zeros(Zc.shape[1]) if with_beta else None)
        res = minimize(self._nll, x0, args=(t, Zc, delta, with_beta),
                       method="L-BFGS-B")
        self.k, self.eta, self.beta = self._unpack(res.x, with_beta)
        self.nll_ = float(res.fun)
        self.converged_ = bool(res.success)
        return self

    # ------------------------------------------------------------ summary
    def coef_table(self, names: list[str] | None = None) -> list[dict]:
        rows = [{"param": "k (shape)", "value": float(self.k)},
                {"param": "eta (scale, day)", "value": float(self.eta)}]
        if self.beta is not None:
            names = names or [f"z{i}" for i in range(len(self.beta))]
            rows += [{"param": f"beta[{n}]", "value": float(b)}
                     for n, b in zip(names, self.beta)]
        return rows


def c_index(risk: np.ndarray, time: np.ndarray, delta: np.ndarray) -> float:
    """Harrell 一致性指数（越高 = 风险评分与短间隔一致）。"""
    risk, time, delta = map(np.asarray, (risk, time, delta))
    n = len(time)
    num = den = 0.0
    for i in range(n):
        if delta[i] == 0:
            continue
        cmp = time > time[i]
        den += cmp.sum()
        num += (risk[i] > risk[cmp]).sum() + 0.5 * (risk[i] == risk[cmp]).sum()
    return float(num / den) if den > 0 else float("nan")
