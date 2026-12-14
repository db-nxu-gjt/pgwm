# -*- coding: utf-8 -*-
"""A3: Kirchhoff-consistent message passing + ST-GNN 残差耦合模型。

设计（执行计划 A3）："基础模型打底 + 领域结构纠偏"
  * KirchhoffMP 层：消息 = MLP(h_j) ⊙ φ(edge_attr)，聚合权重 = 按目标节点
    归一化的导纳（Σ_j b̃_ij = 1 的 KCL 加权形式），残差连接 + GRU 门。
  * STGNNResidual：骨干预测 ŷ（零样本基础模型输出）为节点输入之一，
    GNN 只学习残差 δ，最终输出 y = ŷ + δ，保证骨干信息无损传导。
  * 拓扑条件化：LapPE + 拓扑版本嵌入拼接进节点特征（换拓扑 → 输出变化）。
"""

from __future__ import annotations

import torch
from torch import nn

from .laplacian_pe import TopoConditioner, lap_pe_sign_flipped, laplacian_pe


class KirchhoffMP(nn.Module):
    """导纳加权消息传递层。

    h_i' = h_i + GRU( h_i, Σ_j b̃_ij ⊙ W_msg[h_j ‖ e_ij] )
    其中 b̃_ij 为按目标节点归一化的导纳（KCL 加权聚合）。
    """

    def __init__(self, dim: int, edge_dim: int = 3):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(dim + edge_dim, dim), nn.SiLU(),
                                 nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRUCell(dim, dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        b = edge_attr[:, 0]                                   # 导纳
        b_sum = torch.zeros(h.size(0), device=h.device).index_add_(0, dst, b)
        b_tilde = b / b_sum[dst].clamp(min=1e-9)              # KCL 加权：Σ_j b̃_ij = 1
        m = self.msg(torch.cat([h[src], edge_attr], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m * b_tilde[:, None])
        h_new = self.norm(self.gru(h, agg))
        return h_new


class STGNNResidual(nn.Module):
    """骨干零样本打底 + GNN 残差纠偏。

    节点输入 = [node_feat (风速/功率/可用容量等), topo_cond (LapPE+版本嵌入)]
    前向：δ = GNN(node_feat)；y = backbone_pred + out_head(GNN 输出)
    """

    def __init__(self, node_feat_dim: int, hidden_dim: int = 64, n_layers: int = 3,
                 pe_dim: int = 4, n_versions: int = 64, edge_dim: int = 3,
                 out_dim: int = 1, zero_init_residual: bool = True):
        super().__init__()
        self.pe_dim = pe_dim
        self.cond = TopoConditioner(pe_dim=pe_dim, n_versions=n_versions)
        in_dim = node_feat_dim + pe_dim + self.cond.version_emb.embedding_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([KirchhoffMP(hidden_dim, edge_dim) for _ in range(n_layers)])
        self.out = nn.Linear(hidden_dim, out_dim)
        if zero_init_residual:  # 初始 δ=0：训练起点严格等于纯骨干
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, node_feat: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, topo_version: int | torch.Tensor,
                pe: torch.Tensor | None = None,
                sign_flip: bool = False) -> torch.Tensor:
        if pe is None:
            pe = laplacian_pe(edge_index, node_feat.size(0), k=self.pe_dim)
        if sign_flip and self.training:
            pe = lap_pe_sign_flipped(pe)
        cond = self.cond(pe, topo_version)
        h = self.in_proj(torch.cat([node_feat, cond], dim=-1))
        for lyr in self.layers:
            h = lyr(h, edge_index, edge_attr)
        return self.out(h)  # δ (n_nodes, out_dim)
