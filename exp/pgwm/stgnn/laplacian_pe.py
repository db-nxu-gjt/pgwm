# -*- coding: utf-8 -*-
"""A3: 拓扑条件化 —— 组合拉普拉斯位置编码 + 拓扑版本嵌入。

LapPE: 无向图拉普拉斯 L = I - D^{-1/2} A D^{-1/2} 的最小 k 个非平凡特征向量。
符号翻转不变性：训练时对每个 batch 随机 flip 特征向量符号（等价于规范固定）。
"""

from __future__ import annotations

import numpy as np
import torch


def normalized_laplacian(edge_index: torch.Tensor, n_nodes: int,
                         edge_weight: torch.Tensor | None = None) -> torch.Tensor:
    """L = I - D^{-1/2} A D^{-1/2}（稠密实现，场站级节点数 ≤ 数十，足够）。"""
    if edge_weight is None:
        ew = torch.ones(edge_index.size(1))
    else:
        ew = edge_weight.clone().float()
    a = torch.zeros(n_nodes, n_nodes, dtype=torch.float32)
    src, dst = edge_index[0], edge_index[1]
    a[src, dst] = ew  # 边表已含双向边；重复边取最后一次（场站图无此情况）
    deg = a.sum(dim=1).clamp(min=1e-9)
    dinv_sqrt = deg.pow(-0.5)
    a_norm = a * dinv_sqrt[:, None] * dinv_sqrt[None, :]
    return torch.eye(n_nodes) - a_norm


def laplacian_pe(edge_index: torch.Tensor, n_nodes: int, k: int = 4,
                 edge_weight: torch.Tensor | None = None) -> torch.Tensor:
    """最小 k 个非平凡特征向量 → (n_nodes, k)。不足 k 时零填充。"""
    L = normalized_laplacian(edge_index, n_nodes, edge_weight)
    evals, evecs = torch.linalg.eigh(L)
    # 跳过第一个平凡特征向量（特征值≈0，对应连通分量常数向量）
    k_eff = min(k, max(n_nodes - 1, 0))
    pe = torch.zeros(n_nodes, k)
    if k_eff > 0:
        pe[:, :k_eff] = evecs[:, 1:1 + k_eff]
    return pe


def lap_pe_sign_flipped(pe: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """随机符号翻转（batch 间规范固定的一种随机化，训练时用）。"""
    flips = torch.randint(0, 2, (1, pe.size(1)), generator=generator) * 2 - 1.0
    return pe * flips


class TopoConditioner(torch.nn.Module):
    """版本嵌入 + LapPE 线性投影 → 拼接到节点特征。"""

    def __init__(self, pe_dim: int = 4, n_versions: int = 64, version_dim: int = 8):
        super().__init__()
        self.version_emb = torch.nn.Embedding(n_versions, version_dim)
        self.proj = torch.nn.Linear(pe_dim + version_dim, pe_dim + version_dim)

    def forward(self, pe: torch.Tensor, topo_version: int | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(topo_version):
            topo_version = torch.tensor(topo_version, dtype=torch.long)
        emb = self.version_emb(topo_version.to(pe.device))
        cond = torch.cat([pe, emb.expand(pe.size(0), -1)], dim=-1)
        return self.proj(cond)
