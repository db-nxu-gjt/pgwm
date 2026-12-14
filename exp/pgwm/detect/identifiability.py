# -*- coding: utf-8 -*-
"""B5: P8 可辨识性检查——失败样本的协变量效应置信区间 vs 样本量公式。

P8 命题（执行计划 §5-D1）：故障样本稀少时，环境协变量效应是否"可辨识"由
样本量决定。实现：对预警失败（未检出 / lead < 48h）的数据集，按风场合并做
case-control 逻辑回归（cases = 事件区间内正常状态点，controls = 区间外正常
状态点下采样），协变量 Z = [风速, 湍流强度 TI, 低温暴露]（标准化）。

- 观测 CI 宽度：IRLS 拟合的 Fisher 信息 Hessian → SE(β̂) → 1.96·2·SE；
- 公式预测宽度：标准化协变量下信息矩阵对角元 ≈ n·p̄(1−p̄)，
  即 SE(β̂_j) ≈ 1/sqrt(n·p̄(1−p̄))，w(n) = 2·1.96/sqrt(n·p̄(1−p̄))；
- 比值 observed/formula ≈ 1 → 失败可归因"样本量不足、效应不可辨识"；
  比值 ≫ 1 → 模型/口径问题而非样本量问题。
"""

from __future__ import annotations

import numpy as np

Z95 = 1.959963985


def irls_logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 100,
                  ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """带轻微 ridge 的 IRLS 逻辑回归（分离样本下防完全分离发散）。

    返回 (beta, cov)。X 不含截距（调用方自行加列）。
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    A = np.eye(d) * ridge
    beta = np.zeros(d)
    cov = np.eye(d)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * w[:, None]) + A
        g = X.T @ (y - p) - A @ beta
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        beta_new = beta + step
        cov = np.linalg.inv(H)
        if np.max(np.abs(step)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    return beta, cov


def ci_width_observed(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """观测 95% CI 宽度（逐系数）。"""
    beta, cov = irls_logistic(X, y)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return 2 * Z95 * se


def ci_width_formula(n: int, p_bar: float) -> float:
    """样本量公式：w(n) = 2·z / sqrt(n·p̄(1−p̄))（标准化协变量）。"""
    p_bar = float(np.clip(p_bar, 1e-4, 1 - 1e-4))
    return 2 * Z95 / np.sqrt(max(n * p_bar * (1 - p_bar), 1e-9))


def identifiability_check(Z: np.ndarray, y: np.ndarray,
                          max_controls_ratio: float = 10.0,
                          random_state: int = 2026) -> dict:
    """单个（风场×失败集合）的可辨识性检查。

    Z: (n, k) 标准化协变量；y: {0,1}（1=事件内）。controls 过多时按
    max_controls_ratio 下采样（case-control 稀有事件口径）。
    返回逐系数 dict 列表 + 汇总（n_events / p_bar / 观测-公式比值中位数）。
    """
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=bool)
    pos_idx = np.flatnonzero(y)
    neg_idx = np.flatnonzero(~y)
    n_ctrl = min(len(neg_idx), int(max_controls_ratio * max(len(pos_idx), 1)))
    if len(neg_idx) > n_ctrl:
        neg_idx = rng.choice(neg_idx, n_ctrl, replace=False)
    keep = np.sort(np.concatenate([pos_idx, neg_idx]))
    Xs = np.asarray(Z, dtype=float)[keep]
    ys = y[keep].astype(float)
    p_bar = float(ys.mean())
    n = len(ys)
    Xd = np.column_stack([np.ones(n), Xs])
    w_obs = ci_width_observed(Xd, ys)
    w_for = ci_width_formula(n, p_bar)
    names = ["intercept"] + [f"z{i}" for i in range(Xs.shape[1])]
    per_coef = [{"coef": names[i], "ci_width_observed": float(w_obs[i]),
                 "ratio_observed_over_formula": float(w_obs[i] / w_for)}
                for i in range(len(names))]
    ratios = [r["ratio_observed_over_formula"] for r in per_coef[1:]]
    return {"n_used": int(n), "n_events": int(len(pos_idx)),
            "n_controls": int(n_ctrl), "p_bar": p_bar,
            "formula_width": float(w_for),
            "ratio_median": float(np.median(ratios)),
            "per_coef": per_coef}
