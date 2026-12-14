# -*- coding: utf-8 -*-
"""A4 损失级机制：守恒残差损失 L = L_data + λ₁L_KCL + λ₂L_power_balance + λ₃L_energy。

执行计划 A4「损失级 守恒残差」：λ 可调度（配置化），由 LambdaSchedule 提供预热爬坡。
物理口径（场站级，单位 kW，dt 小时）：
  * L_KCL           节点守恒残差：p̂ 与模型内部流估计 f̂ 的 Aᵀf̂ 偏差
                    （仅在模型自带流估计时启用；无流估计的模型走架构级 PF 精确满足）；
  * L_power_balance 场站级功率守恒（含网损）：(Σp̂ + loss(f̂) − poi_ref)²，
                    poi_ref 缺省用 Σp_measured（无独立并网点表计时）；
  * L_ramp          机组爬坡约束（物理规程）：relu(|Δp̂| − ramp_max)²；
  * L_energy        时间窗累计能量漂移：|cum(Σp̂·dt) − cum(poi_ref·dt)| 均值
                    （要求时序连续输入，训练时用随机窗）。
"""
from __future__ import annotations

import torch
from torch import nn


class LambdaSchedule:
    """λ 调度：warmup 线性爬坡到 λ_max（step 从 0 计）。"""

    def __init__(self, lambdas: dict[str, float], warmup_steps: int = 0):
        self.lambdas = dict(lambdas)
        self.warmup_steps = int(warmup_steps)

    def __call__(self, step: int) -> dict[str, float]:
        if self.warmup_steps <= 0:
            return dict(self.lambdas)
        r = min(1.0, max(0.0, step / self.warmup_steps))
        return {k: v * r for k, v in self.lambdas.items()}


class ConservationLoss(nn.Module):
    """守恒残差损失。forward 返回 (total, terms_dict)，λ 由外部按 step 取。"""

    def __init__(self, powerflow: nn.Module | None = None, dt_h: float = 1.0 / 6.0,
                 r_per_b: float = 0.02):
        super().__init__()
        self.pf = powerflow
        self.dt = dt_h
        self.r_per_b = r_per_b

    def kcl(self, p_hat: torch.Tensor, flows_hat: torch.Tensor) -> torch.Tensor:
        """节点守恒残差：‖p̂ − Aᵀf̂‖²（非 slack 节点；模型内部流估计不守恒时非零）。"""
        pinj = self.pf.injections_from_flows(flows_hat, drop_slack=True)
        return ((p_hat - pinj) ** 2).sum(-1).mean()

    def power_balance(self, p_hat: torch.Tensor, poi_ref: torch.Tensor,
                      with_losses: bool = True) -> torch.Tensor:
        """场站级守恒（含网损）：(Σp̂ + loss − poi_ref)² 的均值。"""
        s = p_hat.sum(-1)
        if with_losses and self.pf is not None:
            _, f = self.pf(p_hat)
            s = s + self.pf.losses(f, self.r_per_b)
        return ((s - poi_ref) ** 2).mean()

    def ramp(self, p_hat: torch.Tensor, ramp_max: float) -> torch.Tensor:
        """爬坡约束：relu(|p̂_t − p̂_{t−1}| − ramp_max)²（时间维第 0 步不罚）。"""
        d = (p_hat[..., 1:, :] - p_hat[..., :-1, :]).abs()
        return (torch.relu(d - ramp_max) ** 2).mean()

    def energy(self, p_hat: torch.Tensor, poi_ref: torch.Tensor) -> torch.Tensor:
        """累计能量漂移：mean_t |cum_t(Σp̂·dt) − cum_t(poi_ref·dt)|。"""
        e_hat = p_hat.sum(-1).cumsum(-1) * self.dt
        e_ref = poi_ref.cumsum(-1) * self.dt
        return (e_hat - e_ref).abs().mean()
