# -*- coding: utf-8 -*-
"""A4 投影级机制：可行流形投影（GenCost 式最小修正）。

执行计划 A4「投影级 可行流形」：输出必须满足潮流方程与热稳。
实现为迭代最小修正投影：min ‖p − p₀‖  s.t. |f_e(p)| ≤ s_max_e, p ≥ 0。
  * 每轮用架构级 PF 层解潮流，取最严重过载支路；
  * 沿辐射状网络定位该支路非 slack 侧的节点集，将该侧注入整体缩放到恰好热稳
    （树形拓扑下这是最小 L∞ 修正；环网的 QP 投影在阶段 B 电网级扩展）；
  * 收敛判据：max_e (|f_e| − s_max_e) ≤ tol。

注意：project 在 no_grad 下执行（投影层输出作为最终物理可行解，不要求可微）。
"""
from __future__ import annotations

import torch


class FeasibleManifoldProjector:
    def __init__(self, powerflow, s_max: torch.Tensor, rated: torch.Tensor | float | None = None,
                 n_iter: int = 30, tol: float = 1e-4):
        self.pf = powerflow
        self.s_max = torch.as_tensor(s_max, dtype=torch.float32)
        self.rated = None if rated is None else torch.as_tensor(rated, dtype=torch.float32)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self._sides = self._compute_sides()  # 每支路：去掉该支路后含 src 的连通块掩码 (N,)

    # ------------------------------------------------------------- topology
    def _compute_sides(self) -> list[torch.Tensor]:
        adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(self.pf.n_nodes)}
        src, dst = self.pf.src.tolist(), self.pf.dst.tolist()
        for e, (a, b) in enumerate(zip(src, dst)):
            adj[a].append((b, e))
            adj[b].append((a, e))
        sides = []
        for e in range(len(src)):
            root = src[e]
            seen = {root}
            stack = [root]
            while stack:
                u = stack.pop()
                for v, eid in adj[u]:
                    if eid != e and v not in seen:
                        seen.add(v)
                        stack.append(v)
            m = torch.zeros(self.pf.n_nodes, dtype=torch.bool)
            m[list(seen)] = True
            sides.append(m)
        return sides

    # ------------------------------------------------------------- project
    def project(self, p0: torch.Tensor) -> torch.Tensor:
        """p0 (..., N) → p (..., N)：满足热稳与非负的最小修正注入。"""
        with torch.no_grad():
            p = p0.clone()
            if self.rated is not None:
                p = p.clamp(max=self.rated)
            p = p.clamp(min=0.0)
            slack_mask = torch.zeros(self.pf.n_nodes, dtype=torch.bool)
            slack_mask[self.pf.slack] = True
            side_masks = torch.stack(self._sides, dim=0)          # (E, N)
            # 可缩放侧 = 不含 slack 的那侧连通块
            slack_in_side = side_masks[:, self.pf.slack]          # (E,)
            scale_side = torch.where(slack_in_side[:, None], ~side_masks, side_masks)
            # project 输入为机组注入 (..., N−1)：剔除 slack 列对齐
            keep_idx = [i for i in range(self.pf.n_nodes) if i != self.pf.slack]
            scale_side = scale_side[:, keep_idx]                  # (E, N−1)
            for _ in range(self.n_iter):
                _, f = self.pf(p)                                  # (..., E)
                over = f.abs() - self.s_max                        # (..., E)
                if float(over.max()) <= self.tol:
                    break
                e_worst = over.argmax(-1)                          # (...,)
                f_worst = f.abs().gather(-1, e_worst[..., None]).squeeze(-1)
                s_worst = self.s_max.to(f)[e_worst]
                scale = (s_worst / f_worst.clamp(min=1e-9)).clamp(max=1.0)
                # 过载才缩放
                active = (over.gather(-1, e_worst[..., None]).squeeze(-1) > self.tol)
                scale = torch.where(active, scale, torch.ones_like(scale))
                m = scale_side[e_worst]                            # (..., N) bool
                p = torch.where(m & (scale < 1.0)[..., None],
                                p * scale[..., None], p)
            return p

    def violation(self, p: torch.Tensor) -> torch.Tensor:
        """最大热稳越限量（诊断用）。"""
        with torch.no_grad():
            _, f = self.pf(p)
            return float((f.abs() - self.s_max).max())
