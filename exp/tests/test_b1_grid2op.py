# -*- coding: utf-8 -*-
"""B1 单测：Grid2Op 包装器与拓扑条件化（执行计划 §3-B1）。

覆盖：
  1. TopoVersionRegistry 版本分配与复用
  2. env_graph 两环境图结构（节点数/边数/双向）
  3. GraphFeatureExtractor 特征与目标形状、有限性
  4. STGNNResidual 拓扑条件化：同输入换版本 → 输出变化（A3 验收延续）
  5. collect_trajectory 多版本采集与版本切换记录
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SR2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SR2_ROOT))

grid2op = pytest.importorskip("grid2op", reason="grid2op 未安装")
torch = pytest.importorskip("torch")

from exp.pgwm.envs.grid2op_wrapper import (  # noqa: E402
    ENV_PATHS, GraphFeatureExtractor, TopoVersionRegistry, collect_trajectory,
    env_graph, make_model)

ENVS = ["case14_sandbox", "ieee39_g2o"]


@pytest.fixture(scope="module", params=ENVS)
def env_and_parts(request):
    env = grid2op.make(ENV_PATHS[request.param])
    ext = GraphFeatureExtractor(env)
    ext.attach(env)
    yield request.param, env, ext
    env.close()


# ----------------------------------------------------------- 1. registry
def test_registry_versions():
    reg = TopoVersionRegistry()
    topo = np.array([1, 1, 2, 2])
    ls = np.array([1, 1, 1])
    v1 = reg.version_of(topo, ls)
    assert reg.version_of(topo, ls) == v1          # 同签名复用
    v2 = reg.version_of(topo * 2, ls)              # 换拓扑 → 新版本
    assert v2 != v1
    assert reg.n_new == 2
    reg2 = TopoVersionRegistry(max_versions=2)
    for i in range(5):                             # 超限回绕不崩溃
        reg2.version_of(np.full(3, i), ls)
    assert reg2.n_new == 5


# ----------------------------------------------------------- 2. graph
def test_env_graph_structure(env_and_parts):
    name, env, _ = env_and_parts
    g = env_graph(env)
    assert g["n_nodes"] == env.n_sub
    n_edges = g["edge_index"].shape[1] // 2        # 双向存储
    assert n_edges == env.n_line                   # 本两网无并联支路
    assert g["edge_attr"].shape == (2 * n_edges, 3)
    assert torch.isfinite(g["edge_attr"]).all()
    # 边端点为合法站 id 且双向对称
    ei = g["edge_index"]
    for k in range(n_edges):
        a, b = int(ei[0, 2 * k]), int(ei[1, 2 * k])
        assert 0 <= a < env.n_sub and 0 <= b < env.n_sub
        assert int(ei[0, 2 * k + 1]) == b and int(ei[1, 2 * k + 1]) == a


# ----------------------------------------------------------- 3. features
def test_features_shape_finite(env_and_parts):
    name, env, ext = env_and_parts
    obs = env.reset(seed=7, options=None)
    feat, target = ext.features(obs)
    assert feat.shape == (env.n_sub, GraphFeatureExtractor.N_FEAT)
    assert target.shape == (env.n_sub, 3)
    assert np.isfinite(feat).all() and np.isfinite(target).all()
    # 聚合守恒：目标前两列之和尚为站级（gen/load 分解正确）
    assert feat[:, 0].sum() == pytest.approx(target[:, 0].sum())
    assert feat[:, 1].sum() == pytest.approx(target[:, 1].sum())


# --------------------------------------------------- 4. 拓扑条件化生效
def test_conditioning_changes_output():
    """同输入、同 LapPE，仅换版本嵌入 → 输出变化（B1 验收核心单测）。"""
    model = make_model(n_feat=7, n_versions=8, hidden_dim=16, n_layers=2)
    model.eval()
    n = 14
    ei = torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1]]).t().contiguous()
    ea = torch.tensor([[1.0, 1.0, 1.0]] * 4)
    x = torch.randn(n, 7)
    with torch.no_grad():
        y0 = model(x, ei, ea, topo_version=0)
        y1 = model(x, ei, ea, topo_version=1)
        # 未训练零初始化残差：输出均为 0 —— 先给 out 层非零权重再验证
    if torch.allclose(y0, y1) and (y0 == 0).all():
        torch.nn.init.normal_(model.out.weight, std=0.1)
        with torch.no_grad():
            y0 = model(x, ei, ea, topo_version=0)
            y1 = model(x, ei, ea, topo_version=1)
    assert not torch.allclose(y0, y1), "换拓扑版本输出未变化，条件化失效"
    # LapPE 随图变化：改图结构输出亦变化
    ei2 = torch.tensor([[0, 1], [1, 0], [0, 2], [2, 0]]).t().contiguous()
    with torch.no_grad():
        y2 = model(x, ei2, ea, topo_version=0)
    assert not torch.allclose(y0, y2)


# ------------------------------------------------- 5. 轨迹采集
def test_collect_trajectory(env_and_parts):
    name, env, ext = env_and_parts
    reg = TopoVersionRegistry()
    traj = collect_trajectory(env, ext, reg, n_steps=25, action_frac=0.5, seed=3)
    assert len(traj) >= 10, f"{name}: 轨迹采集过短 {len(traj)}"
    assert all(np.isfinite(t["feat"]).all() and np.isfinite(t["target"]).all()
               for t in traj)
    versions = {t["version"] for t in traj}
    assert len(versions) >= 2, f"{name}: 25 步内未出现 ≥2 个拓扑版本"
    # 版本切换点存在（相邻样本版本不同）
    switches = sum(traj[i]["version"] != traj[i + 1]["version"]
                   for i in range(len(traj) - 1))
    assert switches >= 1, "轨迹中未记录到版本切换"
