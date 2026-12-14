# -*- coding: utf-8 -*-
"""A4 架构级机制：可微直流潮流层（B-θ）。

执行计划 A4「架构级 可微潮流层」：B-θ 直流潮流 + 可微化，反向传播穿过物理层。
阶段 A（场站级，辐射状集电网）用直流潮流精确解（torch.linalg.solve 可微）；
交流牛顿-拉夫逊可微化在阶段 B 电网级（环网）扩展，接口保持一致：
    theta, flows = pf(p_inj)

约定：
  * edge_index 每条支路只列一次（src→dst 为潮流正方向），b 为支路导纳；
  * slack 平衡节点默认取导纳和最大者，场站图显式指定 POI 母线；
  * forward(p_inj) 解 B·θ = p（θ_slack = 0），f = Bf·θ；
  * injections_from_flows(f) = Aᵀf 给出满足 KCL 的节点净注入（slack 行 = 平衡功率），
    用作 KCL 残差检查与守恒损失。
"""
from __future__ import annotations

import torch
from torch import nn


def network_graph(n_turbines: int, n_feeders: int = 2,
                  s_max_edge: float = 6000.0, s_max_trunk: float = 12000.0,
                  b_edge: float = 1.0) -> dict:
    """场站集电网（辐射状）+ POI 母线，供潮流层/投影层/守卫共用。

    节点 0..n_turbines-1 为机组，节点 n_turbines 为 POI（并网点）。
    返回 edge_index (2,E)、b (E,)、s_max (E,)（单位与注入一致，默认 kW）。
    """
    edges, smax = [], []
    for f in range(n_feeders):
        nodes = list(range(f, n_turbines, n_feeders))
        for a, c in zip(nodes[:-1], nodes[1:]):
            edges.append([a, c])
            smax.append(s_max_edge)
        edges.append([nodes[0], n_turbines])  # 馈线首端 → POI 主干
        smax.append(s_max_trunk)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return {"edge_index": edge_index,
            "b": torch.full((edge_index.size(1),), float(b_edge)),
            "s_max": torch.tensor(smax, dtype=torch.float32),
            "poi": n_turbines}


class DCPowerFlow(nn.Module):
    """可微直流潮流层：p_inj → (θ, flows)。

    B·θ = p（B = diag(Bsum) − A(b)，θ_slack = 0），f_e = b_e (θ_src − θ_dst)。
    求解过程全 torch 可微：梯度可从潮流方程回传到注入预测。
    """

    def __init__(self, edge_index: torch.Tensor, b: torch.Tensor,
                 n_nodes: int, slack: int | None = None):
        super().__init__()
        src, dst = edge_index[0].long(), edge_index[1].long()
        b = torch.as_tensor(b, dtype=torch.float32)
        deg = torch.zeros(n_nodes).index_add_(0, src, b).index_add_(0, dst, b)
        B = torch.diag(deg)
        B.index_put_((src, dst), -b, accumulate=True)
        B.index_put_((dst, src), -b, accumulate=True)
        if slack is None:
            slack = int(deg.argmax())
        keep = torch.ones(n_nodes, dtype=torch.bool)
        keep[slack] = False
        self.n_nodes = n_nodes
        self.slack = int(slack)
        self.register_buffer("B", B)
        self.register_buffer("Brr", B[keep][:, keep])
        self.register_buffer("keep", keep)
        self.register_buffer("b", b)
        eye = torch.zeros(len(b), n_nodes)
        eye[torch.arange(len(b)), src] = 1.0
        eye[torch.arange(len(b)), dst] = -1.0
        self.register_buffer("Bf", eye * b[:, None])          # (E, N)
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)

    def forward(self, p_inj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """p_inj (..., N) → theta (..., N)（θ_slack=0）、flows (..., E)。

        允许传机组注入 (..., N−1)：自动在 slack 位补 0（平衡节点功率由解给出）。
        """
        if p_inj.shape[-1] == self.n_nodes - 1:
            full = p_inj.new_zeros(p_inj.shape[:-1] + (self.n_nodes,))
            full[..., :self.slack] = p_inj[..., :self.slack]
            full[..., self.slack + 1:] = p_inj[..., self.slack:]
            p_inj = full
        elif p_inj.shape[-1] != self.n_nodes:
            raise ValueError(f"p_inj 末维应为 {self.n_nodes} 或 {self.n_nodes - 1}，"
                             f"得到 {p_inj.shape[-1]}")
        theta = torch.zeros_like(p_inj)
        rhs = p_inj[..., self.keep].unsqueeze(-1)
        sol = torch.linalg.solve(self.Brr, rhs).squeeze(-1)
        theta[..., self.keep] = sol
        flows = (theta[..., self.src] - theta[..., self.dst]) * self.b
        return theta, flows

    def injections_from_flows(self, flows: torch.Tensor,
                              drop_slack: bool = False) -> torch.Tensor:
        """Aᵀf：节点净注入（slack 行 = −Σ其余 = 平衡功率），KCL 恒等式参考。

        drop_slack=True 时只返回非 slack 节点（与机组注入向量同宽，便于残差检查）。
        """
        p = flows.new_zeros(flows.size()[:-1] + (self.n_nodes,))
        p.index_add_(-1, self.src, flows)
        p.index_add_(-1, self.dst, -flows)
        if drop_slack:
            keep = torch.ones(self.n_nodes, dtype=torch.bool)
            keep[self.slack] = False
            p = p[..., keep]
        return p

    def losses(self, flows: torch.Tensor, r_per_b: float = 0.02) -> torch.Tensor:
        """支路损耗模型 loss_e = r_e·f_e²，r_e = r_per_b / b_e（导纳越大电阻越小）。"""
        return (flows ** 2 * (r_per_b / self.b)).sum(-1)
