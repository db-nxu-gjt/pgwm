# -*- coding: utf-8 -*-
"""A1 点预测指标（口径对齐 A5 + GIFT-Eval）。

- NMAE  = sum|y-ŷ| / sum|y|（与 A5 run_a5_baselines 相同定义）
- RMSE  = sqrt(mean((y-ŷ)^2))，原始量纲
- MASE  = mean|y-ŷ| / (in-sample seasonal-naive MAE)
- sMAPE = 2·mean(|e| / (|y|+|ŷ|))
"""

from __future__ import annotations

import numpy as np


def nmae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """归一化平均绝对误差（A5 同口径，整体量纲归一）."""
    e = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    denom = np.abs(np.asarray(y_true, dtype=np.float64)).sum()
    if denom == 0 or not np.isfinite(denom):
        return float("nan")
    return float(e.sum() / denom)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    e = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt((e**2).mean()))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    f = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y) + np.abs(f)
    mask = denom > 0
    if not mask.any():
        return float("nan")
    return float((2.0 * np.abs(y - f)[mask] / denom[mask]).mean())


def seasonal_naive_mae(history: np.ndarray, season: int) -> float:
    """MASE 分母：history 段上 sNaive（滞后 season 步）的 MAE（in-sample）."""
    h = np.asarray(history, dtype=np.float64)
    if len(h) <= season:
        return float("nan")
    return float(np.abs(h[season:] - h[:-season]).mean())


def mase(y_true: np.ndarray, y_pred: np.ndarray, history: np.ndarray, season: int) -> float:
    denom = seasonal_naive_mae(history, season)
    if not np.isfinite(denom) or denom == 0:
        return float("nan")
    return float(np.abs(np.asarray(y_true) - np.asarray(y_pred)).mean() / denom)
