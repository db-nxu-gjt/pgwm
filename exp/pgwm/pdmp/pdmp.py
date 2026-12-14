# -*- coding: utf-8 -*-
"""B3: 分段确定性马尔可夫过程（PDMP）—— 连续退化 + 随机跳跃 + 停机修复。

状态与动力学（尺度 III，天–季）：
  * 退化状态 X(t)：dX/dt = c0 + c1·TI(t)（磨损率随湍流强度增大），
    确定性 ODE 沿协变量路径演化（分段确定性）；
  * 跳跃：非齐次 Poisson λ(t|Z) = Weibull-PH（thinning 采样），
    跳跃幅度 δ ~ |LogNormal(μ,σ)|（突发损伤，如极端阵风/结冰脱落）；
  * 停机：X ≥ x_crit 触发停机事件，修复时长 d ~ LogNormal(μ_r,σ_r)，
    修复后 X 重置为 x_reset（检修恢复）。
输出：可用性轨迹 a(t) ∈ {0,1}（注入尺度 II 机组可用性）+ 事件记录。
"""

from __future__ import annotations

import numpy as np

from .hazard import WeibullPH


class DegradationPDMP:
    """退化-跳跃-修复 PDMP 仿真器（协变量路径驱动）。"""

    def __init__(self, hazard: WeibullPH,
                 c0: float = 0.02, c1: float = 0.30,
                 x_crit: float = 1.0, x_reset: float = 0.15,
                 jump_logmu: float = np.log(0.12), jump_logsig: float = 0.5,
                 repair_logmu: float = np.log(1.5), repair_logsig: float = 0.7,
                 p_stop: float = 1.0):
        """c0/c1: 退化速率（1/天；c1 乘 TI），x_crit: 停机阈值（归一化退化）。

        p_stop: 跳跃直接触发停机的概率（p_stop=1 时事件间隔严格等于拟合
        的 Weibull-PH renewal 间隔，便于校准；<1 时跳跃以 δ 损伤累积为主，
        由 ODE 退化通道触发停机）。
        repair_logmu=1.5 → 中位修复 ~1.5 天（管线按真实停机占比校准）。
        """
        self.hz = hazard
        self.c0, self.c1 = c0, c1
        self.x_crit, self.x_reset = x_crit, x_reset
        self.jump_logmu, self.jump_logsig = jump_logmu, jump_logsig
        self.repair_logmu, self.repair_logsig = repair_logmu, repair_logsig
        self.p_stop = p_stop

    def simulate(self, Z: np.ndarray, dt_days: float,
                 rng: np.random.Generator) -> dict:
        """沿协变量路径 Z (T,p)（网格步长 dt_days 天）仿真一段可用性轨迹。

        返回 dict(x, avail, jump_idx, n_jumps, n_downtime, down_frac)。
        跳跃：网格内强度分段常数 → 单步跳跃概率 1−exp(−λ(t_i)·dt)（精确）。
        """
        T = len(Z)
        x = np.full(T, np.nan)
        avail = np.ones(T, dtype=bool)
        jump_idx: list[int] = []
        down_until = -1
        t_since_reset = 1e-3
        Xi = self.x_reset
        lin = np.exp(np.clip(Z @ self.hz.beta, -50, 50))
        for i in range(T):
            if i <= down_until:                       # 停机中
                avail[i] = False
                continue
            # 退化 ODE（确定性，湍流驱动）
            Xi = Xi + (self.c0 + self.c1 * Z[i, 0]) * dt_days
            t_since_reset += dt_days
            # 跳跃（分段常数强度 → 单步精确 Bernoulli）
            lam = self.hz.k / self.hz.eta * (
                t_since_reset / self.hz.eta) ** (self.hz.k - 1) * lin[i]
            if rng.random() < -np.expm1(-min(lam * dt_days, 50.0)):
                jump_idx.append(i)
                if rng.random() < self.p_stop:    # 突发损伤 → 直接停机检修
                    d = float(np.exp(rng.normal(self.repair_logmu,
                                                self.repair_logsig)))
                    down_until = min(i + int(np.ceil(d / dt_days)), T - 1)
                    avail[i] = False
                    Xi = self.x_reset
                    t_since_reset = 1e-3
                    x[i] = np.nan
                    continue
                Xi += np.exp(rng.normal(self.jump_logmu, self.jump_logsig))
            x[i] = Xi
            if Xi >= self.x_crit:                     # 停机 → 修复
                d = float(np.exp(rng.normal(self.repair_logmu,
                                            self.repair_logsig)))
                down_until = min(i + int(np.ceil(d / dt_days)), T - 1)
                avail[i] = False
                Xi = self.x_reset
                t_since_reset = 1e-3
            else:
                avail[i] = True
        return {
            "x": x,
            "avail": avail,
            "jump_idx": np.asarray(jump_idx, dtype=int),
            "n_jumps": len(jump_idx),
            "n_downtime": int((~avail).sum()),
            "down_frac": float((~avail).mean()),
        }
