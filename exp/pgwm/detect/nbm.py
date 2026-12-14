# -*- coding: utf-8 -*-
"""B5: 正常行为模型（NBM）——PCA 重构 Q 统计量 + IsolationForest 对照。

设计（对齐 CARE 论文 mini-benchmark 协议，arXiv:2404.10320 §4.2）：
- 训练集 = train 段内"正常状态"点（status ∈ {0,2}）+ 风速-功率合理性过滤
  （正常风速范围内功率≈0 的点判为非正常，论文 §4.2.2 末段）；
- 预处理：逐通道 winsorize（train 分位 [0.1%, 99.9%]，CARE 数据无 NaN 但存在
  哨兵式极端值，如 −6e4 / 3.7e5）→ 稳健标准化（median/IQR）；
- 模型：PCA（保留 95% 方差，≤50 分量）重构，异常分 = 逐通道标准化残差平方和
  （SPE/Q 统计量，残差尺度取 train 残差的 IQR，防单通道主导）；
- 对照基线：IsolationForest（论文用 contamination=0.09 + PCA-99% 预处理；
  此处简化为默认参数 + 训练集子采样，仅作排名对照）。

farm C 单表 957 列 → 全程 float32 + 随机化 SVD，保证 95 表整体可跑。
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

WINSOR_Q = (0.001, 0.999)
VAR_KEEP = 0.95
MAX_COMPONENTS = 50
IF_SUBSAMPLE = 20000
RANDOM_STATE = 2026


def winsorize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.nanquantile(X, WINSOR_Q[0], axis=0)
    hi = np.nanquantile(X, WINSOR_Q[1], axis=0)
    return lo.astype(np.float64), hi.astype(np.float64)


def winsorize_apply(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(X, lo, hi)


def _select_channels(X: np.ndarray, min_valid: float = 0.5) -> np.ndarray:
    """剔除零方差与 NaN 占比过高的通道（CARE 存在全 NaN 通道）。"""
    span = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
    valid = np.isfinite(X).mean(axis=0) >= min_valid
    return np.flatnonzero(~(np.nan_to_num(span, nan=0.0) <= 1e-12) & valid)


def _nan_impute(Xw: np.ndarray, center: np.ndarray) -> np.ndarray:
    """winsorize 后仍残留的 NaN 用通道中心值填充（score 侧填 0 = 中心）。"""
    return np.where(np.isfinite(Xw), Xw, center)


class NormalBehaviorModel:
    """PCA 重构正常行为模型（Q 统计量异常分）。"""

    def __init__(self, var_keep: float = VAR_KEEP,
                 max_components: int = MAX_COMPONENTS):
        self.var_keep = var_keep
        self.max_components = max_components
        self.lo_ = self.hi_ = self.center_ = self.scale_ = None
        self.pca_ = None
        self.resid_scale_ = None
        self.n_features_ = 0

    def fit(self, X: np.ndarray) -> "NormalBehaviorModel":
        X = np.asarray(X, dtype=np.float32)
        self.n_features_ = X.shape[1]
        # 去零方差/全 NaN 通道（winsorize 后仍恒定的通道对重构无信息）
        self.kept_ = _select_channels(X)
        Xk = X[:, self.kept_]
        self.lo_, self.hi_ = winsorize_fit(Xk)
        Xw = winsorize_apply(Xk, self.lo_, self.hi_)
        self.center_ = np.nanmedian(Xw, axis=0)
        self.center_ = np.where(np.isfinite(self.center_), self.center_, 0.0)
        Xw = _nan_impute(Xw, self.center_)
        q1 = np.nanquantile(Xw, 0.25, axis=0)
        q3 = np.nanquantile(Xw, 0.75, axis=0)
        iqr = q3 - q1
        fallback = np.nanstd(Xw, axis=0) / 1.349
        # 尾部参考尺度：winsorize 上/下界相对中位数的 1/3（winsorize 后
        # 标准化值 ≈ [-3, 3]），防止重尾/偏斜通道把 IQR 尺度压得过小、
        # 训练分数出现 1e3 级假尾巴（B5 诊断教训）
        sigma_hi = (self.hi_ - self.center_) / 3.0
        sigma_lo = (self.center_ - self.lo_) / 3.0
        self.scale_ = np.maximum.reduce([
            np.where(iqr > 1e-9, iqr / 1.349, 0.0),
            np.where(fallback > 1e-9, fallback, 0.0),
            np.where(np.isfinite(sigma_hi), sigma_hi, 0.0),
            np.where(np.isfinite(sigma_lo), sigma_lo, 0.0),
            np.full_like(self.center_, 1e-6),
        ])
        Z = (Xw - self.center_) / self.scale_
        n_comp = min(self.max_components, max(2, int(X.shape[0] // 20)))
        self.pca_ = PCA(n_components=min(n_comp, Z.shape[1]),
                        svd_solver="randomized", random_state=RANDOM_STATE)
        # 95% 方差自适应：先满秩随机 SVD 一次取累计方差
        full = PCA(n_components=min(Z.shape[1], 120), svd_solver="randomized",
                   random_state=RANDOM_STATE).fit(Z)
        cum = np.cumsum(full.explained_variance_ratio_)
        k = int(np.searchsorted(cum, self.var_keep) + 1)
        self.pca_ = PCA(n_components=min(k, self.max_components),
                        svd_solver="randomized", random_state=RANDOM_STATE).fit(Z)
        R = Z - self.pca_.inverse_transform(self.pca_.transform(Z))
        rq1 = np.quantile(R, 0.25, axis=0)
        rq3 = np.quantile(R, 0.75, axis=0)
        riqr = rq3 - rq1
        self.resid_scale_ = np.where(riqr > 1e-9, riqr, 1.0)
        self.lam_ = np.maximum(self.pca_.explained_variance_, 1e-12)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """T² + Q 统计量（经典多元过程监控口径）。

        T² = Σ_k (z_pc_k/√λ_k)²：PCA 子空间内的 Mahalanobis 距离，捕获
        均值漂移（协变量整体偏移在子空间内，纯 Q 不可见）；
        Q  = Σ_c (r_c/s_c)²：子空间外残差（SPE），捕获重构失配。
        两者同为标准化平方和，直接相加。
        """
        X = np.asarray(X, dtype=np.float32)
        Z = (winsorize_apply(X[:, self.kept_], self.lo_, self.hi_) - self.center_) / self.scale_
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        Zp = self.pca_.transform(Z)
        R = Z - self.pca_.inverse_transform(Zp)
        t2 = np.sum(np.square(Zp / np.sqrt(self.lam_)), axis=1)
        q = np.sum(np.square(R / self.resid_scale_), axis=1)
        return t2 + q


class IsolationForestBaseline:
    """IsolationForest 对照基线（分数 = −decision_function，越大越异常）。"""

    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self.model_ = None
        self.kept_ = None
        self.lo_ = self.hi_ = self.center_ = self.scale_ = None

    def fit(self, X: np.ndarray) -> "IsolationForestBaseline":
        X = np.asarray(X, dtype=np.float32)
        self.kept_ = _select_channels(X)
        Xk = X[:, self.kept_]
        self.lo_, self.hi_ = winsorize_fit(Xk)
        Xw = winsorize_apply(Xk, self.lo_, self.hi_)
        self.center_ = np.nanmedian(Xw, axis=0)
        self.center_ = np.where(np.isfinite(self.center_), self.center_, 0.0)
        Xw = _nan_impute(Xw, self.center_)
        q1 = np.nanquantile(Xw, 0.25, axis=0)
        q3 = np.nanquantile(Xw, 0.75, axis=0)
        iqr = q3 - q1
        self.scale_ = np.where(iqr > 1e-9, iqr, 1.0)
        Z = (Xw - self.center_) / self.scale_
        if len(Z) > IF_SUBSAMPLE:
            rng = np.random.default_rng(self.random_state)
            Z = Z[rng.choice(len(Z), IF_SUBSAMPLE, replace=False)]
        self.model_ = IsolationForest(random_state=self.random_state).fit(Z)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Z = (winsorize_apply(X[:, self.kept_], self.lo_, self.hi_) - self.center_) / self.scale_
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        return -self.model_.decision_function(Z)


class RegressionNBM:
    """工况回归正常行为模型（经典 SCADA NBM 口径）。

    每个传感器通道 y_j 对运行点驱动变量（风速/功率等）+ 日内/季节周期
    sin/cos 做岭回归，异常分 = 逐通道标准化残差 |z_j| 的 top-k 均值。

    相比瞬时 PCA：显式条件在运行点上（功率曲线漂移、温度-工况关系断裂
    直接体现为残差），通道级打分避免全局 Q 被大量弱信息通道稀释。
    驱动缺失时退化为逐通道稳健 z-score（仅截距）。
    """

    def __init__(self, top_k: int | None = None, ridge: float = 1e-6,
                 random_state: int = RANDOM_STATE):
        self.top_k = top_k
        self.ridge = ridge

    def _prep(self, D: np.ndarray):
        """驱动矩阵标准化（去常量列）。返回 (D_std, mean, std)。"""
        mu = np.nanmedian(D, axis=0)
        sd = np.nanquantile(D, 0.75, axis=0) - np.nanquantile(D, 0.25, axis=0)
        fallback = np.nanstd(D, axis=0)
        sd = np.where(sd > 1e-9, sd, np.where(fallback > 1e-9, fallback, np.inf))
        keep = np.isfinite(sd) & (sd > 1e-9) & np.isfinite(mu)
        return keep, mu, sd

    def fit(self, Y: np.ndarray, D: np.ndarray) -> "RegressionNBM":
        Y = np.asarray(Y, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        self.kept_ = _select_channels(Y)
        Yk = Y[:, self.kept_]
        self.lo_, self.hi_ = winsorize_fit(Yk)
        Yw = winsorize_apply(Yk, self.lo_, self.hi_)
        self.center_ = np.where(np.isfinite(np.nanmedian(Yw, axis=0)),
                                np.nanmedian(Yw, axis=0), 0.0)
        Yw = _nan_impute(Yw, self.center_)
        self.keep_d_, self.dmu_, self.dsd_ = self._prep(D)
        Dk = np.nan_to_num((D[:, self.keep_d_] - self.dmu_[self.keep_d_])
                           / self.dsd_[self.keep_d_], nan=0.0)
        X = np.column_stack([np.ones(len(Dk)), Dk]) if self.keep_d_.any() \
            else np.ones((len(Dk), 1))
        # 一次 9×9（或 1×1）solve 得全部通道系数
        A = X.T @ X + self.ridge * len(X) * np.eye(X.shape[1])
        self.W_ = np.linalg.solve(A, X.T @ Yw)          # (d+1, C)
        R = Yw - X @ self.W_
        r1 = np.quantile(R, 0.25, axis=0)
        r3 = np.quantile(R, 0.75, axis=0)
        riqr = (r3 - r1) / 1.349
        rhi = (np.quantile(R, 0.999, axis=0) - np.median(R, axis=0)) / 3.0
        rlo = (np.median(R, axis=0) - np.quantile(R, 0.001, axis=0)) / 3.0
        self.rscale_ = np.maximum.reduce([riqr, rhi, rlo,
                                          np.full(Yk.shape[1], 1e-6)])
        self.topk_ = self.top_k or max(3, round(0.02 * Yk.shape[1]))
        return self

    def score(self, Y: np.ndarray, D: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        Z = winsorize_apply(Y[:, self.kept_], self.lo_, self.hi_)
        Z = _nan_impute(Z, self.center_)                 # 与 fit 同口径
        Dk = np.nan_to_num((D[:, self.keep_d_] - self.dmu_[self.keep_d_])
                           / self.dsd_[self.keep_d_], nan=0.0)
        X = np.column_stack([np.ones(len(Dk)), Dk]) if self.keep_d_.any() \
            else np.ones((len(Dk), 1))
        R = Z - X @ self.W_
        zc = np.abs(R) / self.rscale_
        zc = np.minimum(zc, 50.0)                        # 单通道封顶
        k = min(self.topk_, zc.shape[1])
        part = np.partition(zc, -k, axis=1)[:, -k:]
        return part.mean(axis=1)


def power_plausibility_mask(ws: np.ndarray, power: np.ndarray,
                            ws_lo: float = 3.0, ws_hi: float = 25.0,
                            power_eps: float = 0.02) -> np.ndarray:
    """论文 §4.2.2 合理性过滤：正常风速范围内功率≈0 → 非正常（False）。

    ws/power 缺失（NaN）的点不参与过滤（返回 True）。
    power 为额定标幺（CARE 匿名化时按额定功率缩放）。
    """
    ws = np.asarray(ws, dtype=float)
    power = np.asarray(power, dtype=float)
    mask = np.ones(len(ws), dtype=bool)
    in_range = (ws >= ws_lo) & (ws <= ws_hi) & np.isfinite(ws)
    zero_power = np.isfinite(power) & (np.abs(power) <= power_eps)
    mask[in_range & zero_power] = False
    return mask
