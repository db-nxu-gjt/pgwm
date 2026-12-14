# -*- coding: utf-8 -*-
"""A4 符号级机制：规程条款 + 守恒律 + 安全阈值校验器，违反自动重推理（≤2 次）。

执行计划 A4「符号级 校验回退」。校验规则（全部为硬阈值符号检查，不学习）：
  * kcl_conservation   守恒律：‖Aᵀf − p‖∞ ≤ tol_kcl（架构级 PF 求解下应恒成立）
  * thermal_limit      热稳：|f_e| ≤ s_max_e（允许 tol_thermal 数值容差）
  * safety_range       安全阈值：0 ≤ p ≤ rated（功率物理可行域）
  * ramp_rate          规程爬坡：|Δp| ≤ ramp_max（可选，时间维）

run(infer, ...) 中 infer(escalation:int) 为被包推理函数：escalation=0 正常推理，
>0 时推理方按等级加强物理约束（更紧的热稳裕度 / 更大的守恒 λ）。违反时自动
重推理至多 max_retries 次（默认 2），全程记录审计报告。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class GuardReport:
    attempts: int = 0
    feasible: bool = False
    reasons_first: list[str] = field(default_factory=list)
    history: list[list[str]] = field(default_factory=list)


class PhysicsGuard:
    def __init__(self, powerflow, s_max: torch.Tensor, rated: torch.Tensor | float,
                 ramp_max: float | None = None, tol_kcl: float = 1e-2,
                 tol_thermal: float = 1e-3, max_retries: int = 2):
        self.pf = powerflow
        self.s_max = torch.as_tensor(s_max, dtype=torch.float32)
        self.rated = torch.as_tensor(rated, dtype=torch.float32)
        self.ramp_max = ramp_max
        self.tol_kcl = float(tol_kcl)
        self.tol_thermal = float(tol_thermal)
        self.max_retries = int(max_retries)

    @torch.no_grad()
    def violations(self, p: torch.Tensor) -> list[str]:
        """返回被违反的规则名列表（空 = 物理可行）。"""
        reasons = []
        _, f = self.pf(p)
        pinj = self.pf.injections_from_flows(f, drop_slack=True)
        kcl_res = float((pinj - p).abs().max())
        if kcl_res > self.tol_kcl * max(1.0, float(p.abs().max())):
            reasons.append("kcl_conservation")
        if float((f.abs() - self.s_max).max()) > self.tol_thermal:
            reasons.append("thermal_limit")
        if float((p < -1e-6).sum()) > 0 or float((p > self.rated + 1e-6).sum()) > 0:
            reasons.append("safety_range")
        if self.ramp_max is not None and p.dim() >= 2 and p.size(-2) > 1:
            d = (p[..., 1:, :] - p[..., :-1, :]).abs()
            if float(d.max()) > self.ramp_max:
                reasons.append("ramp_rate")
        return reasons

    def run(self, infer, verbose: bool = False) -> tuple[torch.Tensor, GuardReport]:
        """infer: callable(escalation:int) -> p。违反自动重推理（≤max_retries 次）。"""
        rep = GuardReport()
        p = infer(0)
        rep.attempts = 1
        reasons = self.violations(p)
        rep.history.append(list(reasons))
        rep.reasons_first = list(reasons)
        for _ in range(self.max_retries):
            if not reasons:
                break
            if verbose:
                print(f"[guard] 违反 {reasons}，重推理 (escalation={rep.attempts})", flush=True)
            p = infer(rep.attempts)
            rep.attempts += 1
            reasons = self.violations(p)
            rep.history.append(list(reasons))
        rep.feasible = not reasons
        return p, rep
