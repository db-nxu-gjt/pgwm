# -*- coding: utf-8 -*-
"""A4 物理四机制单元测试：架构级(可微潮流)/损失级(守恒残差)/投影级(可行流形)/符号级(校验回退)。"""
import math
import sys
from pathlib import Path

import pytest
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.physics.conservation import ConservationLoss, LambdaSchedule
from exp.pgwm.physics.dc_powerflow import DCPowerFlow, network_graph
from exp.pgwm.physics.guard import PhysicsGuard
from exp.pgwm.physics.projection import FeasibleManifoldProjector


@pytest.fixture()
def farm6():
    """Kelmarsh 6 机 + POI 电气图：kW 单位。

    s_max_edge=4000：馈线边最多承载 2 台机组（满发 4100kW）→ 天然存在热稳约束场景。
    """
    g = network_graph(6, n_feeders=2, s_max_edge=4000.0, s_max_trunk=12000.0)
    pf = DCPowerFlow(g["edge_index"], g["b"], n_nodes=7, slack=g["poi"])
    return g, pf


def test_dc_pf_kcl_identity(farm6):
    """KCL 恒等式：Aᵀf 应精确还原非 slack 注入，slack 行=平衡功率。"""
    g, pf = farm6
    torch.manual_seed(0)
    p = torch.rand(4, 6) * 2000.0                       # 6 台机组注入
    p_full = torch.cat([p, torch.zeros(4, 1)], dim=-1)  # POI 注入由解给出
    _, f = pf(p_full)
    pinj = pf.injections_from_flows(f)
    assert torch.allclose(pinj[:, :6], p, atol=1e-3)
    assert abs(float(pinj[:, 6].sum()) + float(p.sum())) < 1e-2  # slack 平衡


def test_dc_pf_theta_slack_zero(farm6):
    g, pf = farm6
    p = torch.zeros(7)
    p[0] = 1000.0
    theta, _ = pf(p)
    assert float(theta[pf.slack]) == 0.0


def test_dc_pf_differentiable(farm6):
    """架构级验收：梯度可从潮流方程回传到注入。"""
    g, pf = farm6
    p = torch.rand(7, requires_grad=True)
    _, f = pf(p)
    (f ** 2).sum().backward()
    assert p.grad is not None and bool(torch.isfinite(p.grad).all())
    assert float(p.grad.abs().sum()) > 0


def test_conservation_terms_and_schedule(farm6):
    g, pf = farm6
    cl = ConservationLoss(powerflow=pf, dt_h=1 / 6)
    p = torch.full((1, 5, 6), 1000.0)                    # 时序 (B,T,N)
    poi = p.sum(-1)                                       # 无损口径下完全守恒
    assert float(cl.power_balance(p, poi, with_losses=False)) < 1e-6
    assert float(cl.ramp(p, ramp_max=500.0)) < 1e-6
    # 破坏守恒 → 严格为正
    assert float(cl.power_balance(p, poi * 0.5)) > 0
    step = p.clone()
    step[:, 2, :] += 600.0                                # 时序阶跃 600 > ramp_max
    assert float(cl.ramp(step, ramp_max=500.0)) > 0
    # λ 预热调度单调
    sch = LambdaSchedule({"kcl": 1.0, "bal": 2.0}, warmup_steps=10)
    assert sch(0)["bal"] == 0.0
    assert 0 < sch(5)["bal"] < 2.0 and sch(10)["bal"] == 2.0


def test_projection_identity_when_feasible(farm6):
    g, pf = farm6
    proj = FeasibleManifoldProjector(pf, g["s_max"], rated=2050.0)
    p = torch.tensor([[1000.0] * 6])                      # 低载：无过载
    out = proj.project(p)
    assert torch.allclose(out, p, atol=1e-4)


def test_projection_restores_thermal(farm6):
    """投影级验收：满发过载 → 投影后热稳违反率趋 0 且保持非负。"""
    g, pf = farm6
    proj = FeasibleManifoldProjector(pf, g["s_max"], rated=2050.0)
    p = torch.full((8, 6), 2050.0)                        # 全场满发：馈线边 6150kW > 6000
    assert proj.violation(p) > 0
    out = proj.project(p)
    assert proj.violation(out) <= 1e-3
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 2050.0 + 1e-6
    # 修正量最小性：只有过载侧被缩，POI 支路侧不变的那部分机组不动
    assert float(out.sum()) < float(p.sum())              # 发生了弃风修正


def test_guard_retries_until_feasible(farm6):
    g, pf = farm6
    guard = PhysicsGuard(pf, g["s_max"], rated=2050.0)
    proj = FeasibleManifoldProjector(pf, g["s_max"], rated=2050.0)

    def infer(level):
        raw = torch.full((1, 6), 2050.0)                  # 原始输出总是过载
        return raw if level == 0 else proj.project(raw)

    out, rep = guard.run(infer)
    assert rep.feasible and rep.attempts == 2             # 初次违反 → 重推理 1 次后可行
    assert rep.reasons_first == ["thermal_limit"]
    assert guard.violations(out) == []


def test_guard_gives_up_after_max_retries(farm6):
    g, pf = farm6
    guard = PhysicsGuard(pf, g["s_max"], rated=2050.0)

    def infer(level):
        return torch.full((1, 6), 9999.0)                 # 永远违反安全域+热稳

    out, rep = guard.run(infer)
    assert not rep.feasible
    assert rep.attempts == guard.max_retries + 1
    assert "thermal_limit" in rep.history[-1]
