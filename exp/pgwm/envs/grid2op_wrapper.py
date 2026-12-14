# -*- coding: utf-8 -*-
"""B1: Grid2Op 包装器 —— 观测→节点特征 / 拓扑→版本嵌入（执行计划 §3-B1）。

版本化思想映射（SR1 grid2op_version_burst 经验）：
  * SR1 中 Grid2Op 拓扑动作产出的元件级状态入湖为"拓扑版本"；
  * 此处将其直接映射为 STGNNResidual 的条件变量 TopoConditioner 版本 id：
    拓扑签名 (topo_vect + line_status) → TopoVersionRegistry 中递增的版本号。

图构建约定（与 A3/A4 场站图一致）：
  * 节点 = 变电站（substation），n_sub 个；
  * 边 = 线路/变压器（含并联支路去重为一条），edge_attr = [b̃, x_pu, s_max]，
    b̃ = 1/x_pu（导纳代理，KCL 加权聚合用）；
  * 节点特征 = [gen_p_n, load_p_n, load_q_n, v_n, n_gens, n_loads, topo_sum]
    （按站聚合、归一化后）+ LapPE + 版本嵌入（模型侧拼接）。

预测目标（世界模型口径，与 A5 rollout 训练一致）：
  下一时刻节点注入 (gen_p, load_p, load_q) 归一化向量，骨干 = persistence。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

SR2_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.stgnn.laplacian_pe import laplacian_pe  # noqa: E402
from exp.pgwm.stgnn.model import STGNNResidual  # noqa: E402

# case14_sandbox：优先环境变量 GRID2OP_CASE14_PATH；未设置时尝试 Grid2Op
# 自带数据目录（grid2op.get_current_dir_layout()）中的 l2rpn_case14_sandbox
_env_root = Path(os.environ.get("GRID2OP_DATA_PATH", str(SR2_ROOT / "data" / "grid2op")))
ENV_PATHS = {
    "case14_sandbox": os.environ.get(
        "GRID2OP_CASE14_PATH", str(_env_root / "l2rpn_case14_sandbox")),
    "ieee39_g2o": str(SR2_ROOT / "data" / "grid2op_envs" / "ieee39_g2o"),
}


class TopoVersionRegistry:
    """拓扑签名 → 递增版本 id（SR1 版本化的模型侧映射）。

    签名 = (topo_vect, line_status) 的字节串。同一签名复用同版本号；
    超过 max_versions 后回绕（训练窗口内版本数有限，实际不会触发）。
    """

    def __init__(self, max_versions: int = 64):
        self.max_versions = max_versions
        self._sig_to_id: dict[bytes, int] = {}
        self.n_new = 0  # 统计：出现过的独立拓扑数

    def version_of(self, topo_vect: np.ndarray, line_status: np.ndarray) -> int:
        sig = (np.asarray(topo_vect, dtype=np.int8).tobytes()
               + np.packbits(np.asarray(line_status, dtype=bool)).tobytes())
        if sig not in self._sig_to_id:
            self._sig_to_id[sig] = len(self._sig_to_id) % self.max_versions
            self.n_new += 1
        return self._sig_to_id[sig]


def env_graph(env) -> dict:
    """从环境提取静态图：节点=变电站，边=支路（并联去重）。

    edge_attr = [b̃=1/x_pu, x_pu, s_max]；被并联合并的支路导纳取和。
    """
    n_sub = env.n_sub
    # 注意：*_to_subid 才是变电站 id；*_to_sub_pos 是站内元件位置（勿混用）
    line_or_sub = np.asarray(env.line_or_to_subid, dtype=int)
    line_ex_sub = np.asarray(env.line_ex_to_subid, dtype=int)

    # 支路端点（sub 级）；并联支路（同端点对）合并
    pairs: dict[tuple[int, int], float] = {}
    # x_pu：优先从 backend 读取；读取失败回退常数（对拓扑条件化无影响，
    # 仅影响消息聚合权重）
    try:
        g = env.backend._grid
        x_line = g.line["x_pu"].to_numpy(np.float64)
        x_trafo = g.trafo["vk_percent"].to_numpy(np.float64) / 100.0
        xs = np.concatenate([x_line, x_trafo]) if len(x_trafo) else x_line
        if len(xs) != env.n_line:
            xs = np.ones(env.n_line)
    except Exception:
        xs = np.ones(env.n_line)
    for e in range(env.n_line):
        a, b = int(line_or_sub[e]), int(line_ex_sub[e])
        if a > b:
            a, b = b, a
        key = (a, b)
        b_val = 1.0 / max(xs[e], 1e-4)
        pairs[key] = pairs.get(key, 0.0) + b_val

    edge_index, edge_attr = [], []
    for (a, b), b_val in sorted(pairs.items()):
        edge_index += [[a, b], [b, a]]  # 双向（消息传递用）
        edge_attr += [[b_val, 1.0 / b_val, 1.0], [b_val, 1.0 / b_val, 1.0]]
    return {
        "n_nodes": n_sub,
        "edge_index": torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
    }


class GraphFeatureExtractor:
    """观测 → 节点特征 (n_sub, F) 与归一化目标 (n_sub, 3)。

    节点特征（按站聚合，物理量纲归一化）：
      0: gen_p / P_base     1: load_p / P_base    2: load_q / P_base
      3: v / V_base         4: n_gens / 5         5: n_loads / 5
      6: 站内拓扑和 / topo_vect 维数（总线绑定激活度）
    目标 = [gen_p, load_p, load_q] / P_base（persistence 骨干 + GNN 残差）。
    """

    N_FEAT = 7

    def __init__(self, env, p_base: float | None = None,
                 v_base: float | None = None):
        self.n_sub = env.n_sub
        self._gen_sub = np.asarray(env.gen_to_subid, dtype=int)
        self._load_sub = np.asarray(env.load_to_subid, dtype=int)
        if p_base is None:
            p_base = float(np.abs(env.gen_pmax).max() + 1.0)
        if v_base is None:
            v_base = float(np.max(env.v_mag_bus_level)) if hasattr(
                env, "v_mag_bus_level") else 400.0
        self.p_base, self.v_base = p_base, v_base

    def features(self, obs) -> tuple[np.ndarray, np.ndarray]:
        gen_p = np.zeros(self.n_sub)
        load_p = np.zeros(self.n_sub)
        load_q = np.zeros(self.n_sub)
        v = np.zeros(self.n_sub)
        np.add.at(gen_p, self._gen_sub, np.nan_to_num(obs.gen_p, 0.0))
        np.add.at(load_p, self._load_sub, np.nan_to_num(obs.load_p, 0.0))
        np.add.at(load_q, self._load_sub, np.nan_to_num(obs.load_q, 0.0))
        # 站级电压：该站任一母线电压（NaN→0）
        v_bus = np.nan_to_num(np.asarray(obs.v_or, dtype=np.float64), 0.0)
        v_ex = np.nan_to_num(np.asarray(obs.v_ex, dtype=np.float64), 0.0)
        for e in range(len(v_bus)):
            a = int(self._line_sub_cache[0][e])
            b = int(self._line_sub_cache[1][e])
            v[a] = max(v[a], v_bus[e])
            v[b] = max(v[b], v_ex[e])
        n_g = np.bincount(self._gen_sub, minlength=self.n_sub).astype(float)
        n_l = np.bincount(self._load_sub, minlength=self.n_sub).astype(float)
        topo_sum = np.zeros(self.n_sub)
        topo = np.nan_to_num(np.asarray(obs.topo_vect, dtype=np.float64), 0.0)
        for s in range(self.n_sub):
            sl = slice(self.sub_pos_start[s], self.sub_pos_end[s])
            topo_sum[s] = (topo[sl] > 0).sum() / max(self.sub_pos_end[s]
                                                     - self.sub_pos_start[s], 1)
        feat = np.stack([
            gen_p / self.p_base, load_p / self.p_base, load_q / self.p_base,
            v / self.v_base, n_g / 5.0, n_l / 5.0, topo_sum,
        ], axis=-1).astype(np.float32)
        target = np.stack([gen_p / self.p_base, load_p / self.p_base,
                           load_q / self.p_base], axis=-1).astype(np.float32)
        return feat, target

    def attach(self, env) -> None:
        """依赖 env 的索引缓存（在 features 前调用一次）。

        sub_info 为一维数组：每站元件数 → 前缀和得到 topo_vect 切片范围。
        """
        self._line_sub_cache = (np.asarray(env.line_or_to_subid, dtype=int),
                                np.asarray(env.line_ex_to_subid, dtype=int))
        n_elem = np.asarray(env.sub_info, dtype=int)
        self.sub_pos_start = np.concatenate([[0], np.cumsum(n_elem)[:-1]])
        self.sub_pos_end = np.cumsum(n_elem)


def collect_trajectory(env, extractor: GraphFeatureExtractor,
                       registry: TopoVersionRegistry, n_steps: int,
                       action_frac: float = 0.10, seed: int = 0) -> list[dict]:
    """采集一条轨迹：随机拓扑动作（set_bus 随机）+ 负荷自然演化。

    每步记录 node_feat (n_sub,F)、target (n_sub,3)、topo_version。
    潮流发散/非法动作 → 跳过该步（世界模型采集鲁棒性）。
    """
    rng = np.random.default_rng(seed)
    try:
        obs = env.reset(seed=seed, options=None)
    except Exception:
        return []
    extractor.attach(env)
    out, prev_feat = [], None
    for _ in range(n_steps):
        try:
            version = registry.version_of(obs.topo_vect, obs.line_status)
            feat, target = extractor.features(obs)
            if prev_feat is not None:  # 目标：当前观测 = 上一步预测对象
                out.append({"feat": prev_feat, "target": target,
                            "version": version})
            prev_feat = feat
            # 随机拓扑动作：以 action_frac 概率对随机变电站做 bus 重排
            # （1/2 总线随机分配，可能与当前状态相同 → env 自动跳过无效动作）
            act = env.action_space()
            if rng.random() < action_frac:
                sub = int(rng.integers(0, env.n_sub))
                n_elem = int(env.sub_info[sub])
                buses = rng.integers(1, 3, size=n_elem)
                act = env.action_space({
                    "set_bus": {"substations_id": [(sub, buses)]}})
            obs, *_ = env.step(act)
        except Exception:
            try:
                obs = env.reset(seed=int(rng.integers(1 << 30)), options=None)
                extractor.attach(env)
                prev_feat = None
            except Exception:
                return out
        if np.any(np.isnan(np.asarray(obs.gen_p, dtype=np.float64))):
            break
    return out


def make_model(n_feat: int, n_versions: int, hidden_dim: int = 48,
               n_layers: int = 3, pe_dim: int = 4) -> STGNNResidual:
    """B1 世界模型：persistence 骨干 + GNN 残差 + 版本条件化。"""
    return STGNNResidual(node_feat_dim=n_feat, hidden_dim=hidden_dim,
                         n_layers=n_layers, pe_dim=pe_dim,
                         n_versions=n_versions, out_dim=3)
