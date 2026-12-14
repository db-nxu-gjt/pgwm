# -*- coding: utf-8 -*-
"""阶段 A A3 单测：图构建 / LapPE / KirchhoffMP / ST-GNN 残差模型。

关键验收（执行计划 A3）：拓扑条件化单测 —— 换拓扑掩码/版本，输出随之变化；
零初始化残差 —— 训练起点输出严格等于纯骨干预测。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.stgnn.graph_build import chain_feeder_graph, distance_graph, farm_graph  # noqa: E402
from exp.pgwm.stgnn.laplacian_pe import (  # noqa: E402
    lap_pe_sign_flipped,
    laplacian_pe,
    normalized_laplacian,
)
from exp.pgwm.stgnn.model import KirchhoffMP, STGNNResidual  # noqa: E402


# ------------------------------------------------------------- 图构建
def test_chain_feeder_graph_symmetric():
    g = chain_feeder_graph(6, n_feeders=2)
    ei = g["edge_index"]
    assert ei.size(0) == 2  # 2 x E
    # 双向对称
    pairs = set(map(tuple, ei.t().tolist()))
    assert all((b, a) in pairs for a, b in pairs)
    assert g["edge_attr"].shape == (ei.size(1), 3)
    # 4 条无向边 → 8 条有向
    assert ei.size(1) == 8


def test_farm_graph_dims():
    g1 = farm_graph("kelmarsh")
    assert g1["n_nodes"] == 6
    g2 = farm_graph("penmanshiel")
    assert g2["n_nodes"] == 14
    with pytest.raises(KeyError):
        farm_graph("nowhere")


def test_distance_graph_knn():
    coords = torch.rand(8, 2).numpy()
    g = distance_graph(coords, k_nn=2)
    assert g["edge_index"].max() < 8
    assert (g["edge_attr"][:, 0] >= 0).all()  # 导纳非负


# ------------------------------------------------------------- LapPE
def test_laplacian_pe_known_graph():
    # 两节点相连：D=I，归一化拉普拉斯 L = I - A = [[1,-1],[-1,1]]
    ei = torch.tensor([[0, 1], [1, 0]])
    L = normalized_laplacian(ei, 2)
    assert torch.allclose(L, torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), atol=1e-6)
    pe = laplacian_pe(ei, 2, k=4)
    assert pe.shape == (2, 4)
    # k>非平凡维数时零填充
    assert torch.allclose(pe[:, 1:], torch.zeros(2, 3))
    # 符号翻转后绝对值不变
    pe2 = lap_pe_sign_flipped(pe)
    assert torch.allclose(pe.abs(), pe2.abs())


# --------------------------------------------------------- KirchhoffMP
def test_kirchhoffmp_admittance_weighting():
    """导纳归一化：两邻居 b 不同，消息聚合按 b̃ 加权（手工对照）。"""
    torch.manual_seed(0)
    dim, edge_dim = 4, 3
    lyr = KirchhoffMP(dim, edge_dim)
    h = torch.randn(3, dim)
    ei = torch.tensor([[1, 2, 1, 2], [0, 0, 0, 0]])  # 节点 0 有两个入边邻居 1,2
    ea = torch.tensor([[2.0, 1, 6], [1.0, 1, 6], [2.0, 1, 6], [1.0, 1, 6]])
    out = lyr(h, ei, ea)
    assert out.shape == (3, dim)
    # b̃（导纳和归一化）：b_sum=6 → 每边 [2/6, 1/6, 2/6, 1/6]
    with torch.no_grad():
        m = lyr.msg(torch.cat([h[ei[0]], ea], dim=-1))
        w = torch.tensor([[1 / 3], [1 / 6], [1 / 3], [1 / 6]])
        agg = torch.zeros(3, dim).index_add_(0, ei[1], m * w)
        # 重复平行边 (m0=m2, m1=m3) 等价于邻居级加权 2/3, 1/3
        expect0 = m[0] * (2 / 3) + m[1] * (1 / 3)
        assert torch.allclose(agg[0], expect0, atol=1e-6)


# --------------------------------------------------------- 残差模型
def _model_inputs(n_nodes=6):
    g = farm_graph("kelmarsh")
    node_feat = torch.randn(n_nodes, 5)
    backbone = torch.randn(n_nodes, 1)
    return g, node_feat, backbone


def test_stgnn_shapes_and_zero_init_residual():
    """零初始化：δ 输出为 0 —— 但模型输出的是 δ 本身，外部加骨干。
    这里验证 δ 全零（zero_init_residual）。"""
    g, node_feat, _ = _model_inputs()
    model = STGNNResidual(node_feat_dim=5, hidden_dim=16, n_layers=2)
    model.eval()
    delta = model(node_feat, g["edge_index"], g["edge_attr"], topo_version=0)
    assert delta.shape == (6, 1)
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-8)


def test_stgnn_topology_conditioning_changes_output():
    """验收单测：换拓扑版本 → 输出随之变化（拓扑条件化生效）。"""
    torch.manual_seed(3)
    g, node_feat, _ = _model_inputs()
    model = STGNNResidual(node_feat_dim=5, hidden_dim=16, n_layers=2, n_versions=8)
    # 训练一步使 out 头非零
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    target = torch.randn(6, 1)
    for _ in range(20):
        opt.zero_grad()
        loss = ((model(node_feat, g["edge_index"], g["edge_attr"], topo_version=0) - target) ** 2).mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        y_v0 = model(node_feat, g["edge_index"], g["edge_attr"], topo_version=0)
        y_v1 = model(node_feat, g["edge_index"], g["edge_attr"], topo_version=1)
    assert not torch.allclose(y_v0, y_v1, atol=1e-6), "拓扑版本嵌入未生效"


def test_stgnn_graph_structure_changes_output():
    """换图结构（拓扑掩码）→ 输出变化（Kirchhoff 依赖边而非仅节点）。"""
    torch.manual_seed(5)
    g, node_feat, _ = _model_inputs()
    model = STGNNResidual(node_feat_dim=5, hidden_dim=16, n_layers=3, n_versions=4)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    target = torch.randn(6, 1)
    for _ in range(30):
        opt.zero_grad()
        loss = ((model(node_feat, g["edge_index"], g["edge_attr"], topo_version=0) - target) ** 2).mean()
        loss.backward()
        opt.step()
    model.eval()
    # 结构扰动：删掉两条边（模拟断路器断开）
    keep = torch.tensor([True] * g["edge_index"].size(1))
    keep[[0, 3]] = False
    with torch.no_grad():
        y_full = model(node_feat, g["edge_index"], g["edge_attr"], topo_version=0)
        y_cut = model(node_feat, g["edge_index"][ :, keep], g["edge_attr"][keep], topo_version=0)
    assert not torch.allclose(y_full, y_cut, atol=1e-6)


def test_topology_versions_augmentation():
    """管线拓扑增广：v0=完整图，v1..7 为断边版本且互不相同；PE 随版本重算。"""
    from exp.pipelines.run_a3_stgnn import N_VERSIONS, build_topology_versions

    versions = build_topology_versions(seed=7)
    assert len(versions) == N_VERSIONS
    assert versions[0]["name"] == "full"
    e0 = versions[0]["edge_index"]
    for v in versions[1:]:
        assert v["edge_index"].size(1) < e0.size(1)   # 断边版本边数更少
        assert not torch.allclose(v["pe"], versions[0]["pe"])  # PE 随拓扑变化
    # v0 完整图与 farm_graph 一致
    assert torch.equal(e0, farm_graph("kelmarsh")["edge_index"])


def test_stgnn_training_decreases_loss():
    """残差学习收敛性：有残差信号时 loss 下降快于纯骨干。"""
    torch.manual_seed(11)
    g, _, backbone = _model_inputs()
    # 构造含空间相关的"真值"（邻居均值结构，骨干捕捉不到）
    ei = g["edge_index"]
    neigh_mean = torch.zeros(6, 1).index_add_(0, ei[1], backbone[ei[0]]) / 2.0
    truth = backbone + 0.5 * neigh_mean
    model = STGNNResidual(node_feat_dim=5, hidden_dim=32, n_layers=2)
    node_feat = torch.randn(6, 5)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    first = last = None
    for step in range(120):
        opt.zero_grad()
        delta = model(node_feat, ei, g["edge_attr"], topo_version=0, sign_flip=True)
        loss = ((backbone + delta - truth) ** 2).mean()
        if step == 0:
            first = loss.item()
        loss.backward()
        opt.step()
    last = loss.item()
    assert last < first * 0.5, f"loss 未显著下降: {first:.4f} -> {last:.4f}"
