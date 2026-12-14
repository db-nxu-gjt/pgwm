# -*- coding: utf-8 -*-
"""A3: 场站图构建 —— 节点=机组/母线, 边=电气距离。

场站集电系统近似（无详细电气参数时的默认）：
  * chain_feeder: n_feeders 条馈线，每条串联若干机组，边权 = 馈线跳数
  * distance: 给定机组坐标，电气距离 = 欧氏距离，导纳 b_ij ∝ 1/d_ij
边特征：[b_ij (电纳/导纳代理), hop_ij, s_max_ij (热稳极限代理)]
"""

from __future__ import annotations

import numpy as np
import torch


def chain_feeder_graph(n_turbines: int, n_feeders: int = 2,
                       s_max_per_edge: float = 6.0) -> dict:
    """链式馈线图：机组按编号依次分到 n_feeders 条馈线，馈线内相邻机组连边。

    返回 edge_index (2,E) / edge_attr (E,3): [admittance, hop, s_max]。
    导纳代理 b_ij = 1/hop_ij（电气距离越近耦合越强）。
    """
    edge_index, edge_attr = [], []
    for f in range(n_feeders):
        nodes = list(range(f, n_turbines, n_feeders))
        for a, b in zip(nodes[:-1], nodes[1:]):
            edge_index += [[a, b], [b, a]]  # 双向
            hop = 1.0
            edge_attr += [[1.0 / hop, hop, s_max_per_edge]] * 2
    if not edge_index:  # 单机组：自环（退化图）
        edge_index = [[0, 0]]
        edge_attr = [[1.0, 1.0, s_max_per_edge]] * 1
    return {
        "edge_index": torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
    }


def distance_graph(coords: np.ndarray, k_nn: int = 2,
                   base_admittance: float = 1.0,
                   s_max_per_edge: float = 6.0) -> dict:
    """坐标图：每节点连 k 近邻，b_ij = base / d_ij，热稳极限沿边常数。"""
    n = len(coords)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    edge_index, edge_attr = [], []
    for i in range(n):
        nn = np.argsort(d[i])[:k_nn]
        for j in nn:
            edge_index.append([i, int(j)])
            edge_attr.append([base_admittance / max(d[i, j], 1e-6), d[i, j], s_max_per_edge])
    return {
        "edge_index": torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
    }


def farm_graph(farm: str, topo_version: int = 0) -> dict:
    """SR2 已知两场站的默认图（Kelmarsh 6 机 2 馈线 / Penmanshiel 14 机 3 馈线）。

    topo_version 预留：阶段 B 接入 Grid2Op topo_index 的真实开关状态后，
    按版本生成断路器开合掩码（当前版本仅作条件化输入 id）。
    """
    spec = {"kelmarsh": (6, 2), "penmanshiel": (14, 3)}
    if farm not in spec:
        raise KeyError(f"unknown farm {farm!r}; have {list(spec)}")
    n, f = spec[farm]
    g = chain_feeder_graph(n, n_feeders=f)
    g["n_nodes"] = n
    g["topo_version"] = topo_version
    return g
