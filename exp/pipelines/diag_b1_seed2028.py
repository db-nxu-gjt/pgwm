# -*- coding: utf-8 -*-
"""诊断 seed2028 ieee39 收敛 FAIL：逐版本误差分解。

背景：B1 多 seed 中 seed2028 ieee39 nmae_model 0.0858 > persistence 0.0734，
NMAE 早停修正后仍 FAIL；「eval 未见版本」假设已被否定（三 seed 未见占比均
0%）。本脚本假设误差集中于训练中稀见的版本（嵌入欠拟合长尾），按版本 ID
统计：训练频次 × eval 样本数 × model/persistence 逐版本 NMAE，与
seed2026（PASS）对照。产出 results/B1_diag_seed2028.{csv,md}。
用法 (sr2 env): python exp/pipelines/diag_b1_seed2028.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))
RESULTS = SR2_ROOT / "results"

from exp.pipelines.run_b1_grid2op import (batched_graph, collect_env,  # noqa: E402
                                          env_graph, forward_batch,
                                          make_model, to_tensors)
from exp.pgwm.envs.grid2op_wrapper import (ENV_PATHS,  # noqa: E402
                                           GraphFeatureExtractor)
from exp.pgwm.stgnn.laplacian_pe import laplacian_pe  # noqa: E402

import grid2op  # noqa: E402


def main() -> None:
    rows = []
    for seed in (2026, 2028):
        train, ev = collect_env("ieee39_g2o", 12, 200, seed=seed)
        tv = [s["version"] for s in train]
        freq = Counter(tv)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 重放训练（与 run_b1_grid2op.train_env 同协议，但保留模型）
        g = grid2op.make(ENV_PATHS["ieee39_g2o"])
        graph = dict(n_nodes=None)
        from exp.pipelines.run_b1_grid2op import env_graph
        gg = env_graph(g)
        g.close()
        ei, ea, n_nodes = gg["edge_index"], gg["edge_attr"], gg["n_nodes"]
        pe = laplacian_pe(ei.cpu(), n_nodes, k=4).to(device)
        n_versions = max(64, max(s["version"] for s in train + ev) + 1)
        torch.manual_seed(seed)
        model = make_model(n_feat=GraphFeatureExtractor.N_FEAT,
                           n_versions=n_versions).to(device)
        n_val = max(1, int(len(train) * 0.1))
        x, y, v = to_tensors(train, device)
        perm = torch.randperm(len(x),
                              generator=torch.Generator().manual_seed(seed))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        xv, yv, vv = x[val_idx], y[val_idx], v[val_idx]
        bs = 64
        ei_b, ea_b = batched_graph(ei, ea, n_nodes, bs, device)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500)
        best_val, best_state = float("inf"), None
        for step in range(1500):
            sel = fit_idx[torch.from_numpy(
                rng.choice(len(fit_idx), size=min(bs, len(fit_idx)),
                           replace=False))].to(device)
            xb = x[sel]
            flip = (torch.randint(0, 2, (bs, pe.size(1)), device=device) * 2 - 1)
            opt.zero_grad()
            delta = forward_batch(model, xb, v[sel], ei_b, ea_b, pe,
                                  n_nodes, flip)
            pred = xb[..., :3] + delta
            loss = ((pred - y[sel]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 50 == 0:
                model.eval()
                with torch.no_grad():
                    ei_v, ea_v = batched_graph(ei, ea, n_nodes, len(xv), device)
                    pv = xv[..., :3] + forward_batch(model, xv, vv, ei_v, ea_v,
                                                     pe, n_nodes)
                    vn = float((pv - yv).abs().mean() / yv.abs().mean())
                model.train()
                if vn < best_val:
                    best_val, best_state = vn, {
                        k: t.detach().clone()
                        for k, t in model.state_dict().items()}
        model.load_state_dict(best_state)
        print(f"[diag] seed={seed} best val_nmae={best_val:.4f}", flush=True)

        # 逐版本 eval 误差
        model.eval()
        xe, ye, ve = to_tensors(ev, device)
        ei_e, ea_e = batched_graph(ei, ea, n_nodes, len(xe), device)
        with torch.no_grad():
            pred = xe[..., :3] + forward_batch(model, xe, ve, ei_e, ea_e,
                                               pe, n_nodes)
        err_m = (pred - ye).abs().mean(dim=(1, 2)).cpu().numpy()
        err_p = (xe[..., :3] - ye).abs().mean(dim=(1, 2)).cpu().numpy()
        ev_v = ve.cpu().numpy()
        glb = ye.abs().mean().item()
        for vid in sorted(set(ev_v)):
            msk = ev_v == vid
            rows.append({
                "seed": seed, "version": int(vid),
                "train_freq": freq.get(int(vid), 0), "n_eval": int(msk.sum()),
                "nmae_model": float(err_m[msk].mean() / glb),
                "nmae_persistence": float(err_p[msk].mean() / glb),
            })
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS / "B1_diag_seed2028.csv", index=False,
                  encoding="utf-8-sig")

        # 分桶：稀见（freq≤4）vs 常见（freq>4）
        g = df[df.seed == seed].copy()
        rare = g[g.train_freq <= 4]
        common = g[g.train_freq > 4]
        print(f"[diag] seed={seed}: 稀见版本 eval 样本占比 "
              f"{rare.n_eval.sum()/g.n_eval.sum():.1%} | "
              f"稀见 NMAE(m/p) {rare.nmae_model.mean():.4f}/"
              f"{rare.nmae_persistence.mean():.4f} vs 常见 "
              f"{common.nmae_model.mean():.4f}/{common.nmae_persistence.mean():.4f}",
              flush=True)

    lines = ["# B1 诊断：seed2028 ieee39 收敛 FAIL 机理（逐版本误差分解）", "",
             "| seed | 稀见版本(freq≤4) eval 占比 | 稀见 NMAE model | 稀见 NMAE pers | 常见 NMAE model | 常见 NMAE pers |",
             "|---|---|---|---|---|---|"]
    for seed in (2026, 2028):
        g = df[df.seed == seed].copy()
        rare = g[g.train_freq <= 4]
        common = g[g.train_freq > 4]
        lines.append(
            f"| {seed} | {rare.n_eval.sum()/g.n_eval.sum():.1%} | "
            f"{rare.nmae_model.mean():.4f} | {rare.nmae_persistence.mean():.4f} | "
            f"{common.nmae_model.mean():.4f} | {common.nmae_persistence.mean():.4f} |")
    (RESULTS / "B1_diag_seed2028.md").write_text("\n".join(lines),
                                                 encoding="utf-8")
    print(f"[done ] -> {RESULTS / 'B1_diag_seed2028.md'}", flush=True)


if __name__ == "__main__":
    main()
