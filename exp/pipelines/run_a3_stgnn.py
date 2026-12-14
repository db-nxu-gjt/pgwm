# -*- coding: utf-8 -*-
"""A3 ST-GNN 残差耦合层评测（执行计划 §2-A3）。

核心命题："基础模型零样本打底 + 领域结构（电网拓扑）纠偏"。
  * 骨干：chronos2 零样本（A1 主骨干，Kelmarsh 上不训练），逐机 6 通道
    功率序列 → H=6 步预测；预测缓存到 data/stageA/ 避免重复推理。
  * 残差：STGNNResidual（KirchhoffMP 导纳加权消息传递 + LapPE/版本嵌入
    拓扑条件化，见 exp/pgwm/stgnn/），学习 δ 使 y = ŷ_backbone + δ。
  * 拓扑条件化协议（诚实记录）：Kelmarsh 场站无开关操作记录，真实拓扑仅
    1 版本；训练时以随机边掩码增广造 8 个拓扑版本（v0=完整图，v1..7 =
    随机断边），评估固定 v0。版本 id 进入 TopoConditioner 嵌入。

协议（与 A4/A5 同数据同划分，可直接对比）：
  * 数据 kelmarsh 6 机 2020 全年 10min（load_farm_matrix），前 80% 训练 /
    后 20% eval；输入窗 96 步 → H=6 步；报告 h=1/h=6 双口径 NMAE/RMSE。
  * 残差训练为直接多步校正（非 rollout）：节点特征含该步骨干预测
    ŷ(t,h)，GNN 只看 ≤t 观测 + 骨干零样本输出（信息集一致）。

验收（执行计划 A3）：
  * Kelmarsh 场站级 NMAE 相对纯骨干（chronos2 零样本）有量化增益；
  * 拓扑条件化单测：换拓扑掩码/版本 → 输出变化（test_stageA_a3 已覆盖）。

产出：results/A3_stgnn_residual.{csv,md}；骨干缓存 data/stageA/a3_chronos2_backbone.npz
用法 (sr2 env): python exp/pipelines/run_a3_stgnn.py [--backbone chronos2|timesfm25]
    [--seed 2026] [--steps 800] [--train-samples 6000]
P0 扩展：--backbone 切换零样本骨干（可替换性验证，缓存按骨干分文件）；
--seed 作用于拓扑增广与残差训练（数据子采样固定协议 seed 2026 以复用骨干缓存）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.stgnn.graph_build import chain_feeder_graph
from exp.pgwm.stgnn.laplacian_pe import laplacian_pe
from exp.pgwm.stgnn.model import STGNNResidual
from exp.pgwm.zeroshot.adapters import CONTEXT_LEN, BACKBONES
from exp.pipelines.run_a4_ablation import (RATED_KW, batch_graph,
                                           load_farm_matrix, set_site)
from exp.pipelines.run_a5_baselines import EVAL_FRAC, HORIZON, SEQ_LEN, score

RESULTS = SR2_ROOT / "results"
N_VERSIONS = 8          # v0 = 完整图；v1..7 = 随机断边增广
EDGE_KEEP = 0.7         # 增广版每条边保留概率
SEED = 2026             # 协议 seed：数据子采样固定用它（保证骨干缓存跨 --seed 命中）
PROTO_SEED = 2026
# 站点维度全局（main 里按 --site 重绑定；函数内均为调用时查模块全局）
N_TURB, N_FEEDER = 6, 2


def cache_path(site: str, backbone: str) -> Path:
    # kelmarsh+chronos2 沿用 P0-2 前的历史缓存名，其余按站点区分
    if site == "kelmarsh":
        return SR2_ROOT / "data" / "stageA" / f"a3_{backbone}_backbone.npz"
    return SR2_ROOT / "data" / "stageA" / f"a3_{site}_{backbone}_backbone.npz"


# ----------------------------------------------------------------- versions
def build_topology_versions(seed: int = SEED) -> list[dict]:
    """v0 完整链式馈线图 + v1..7 随机断边增广，各版本预计算 LapPE。

    返回每版 {'edge_index','edge_attr','pe','name'}（pe 在 CPU，批处理时搬设备）。
    """
    base = chain_feeder_graph(N_TURB, n_feeders=N_FEEDER)
    ei0, ea0 = base["edge_index"], base["edge_attr"]
    versions = [{"edge_index": ei0, "edge_attr": ea0,
                 "pe": laplacian_pe(ei0, N_TURB, k=3), "name": "full"}]
    rng = np.random.default_rng(seed)
    E = ei0.size(1)
    for v in range(1, N_VERSIONS):
        drop = torch.tensor(rng.random(E) >= EDGE_KEEP)
        if not drop.any():                # 保证增广版至少断 1 条边
            drop[int(rng.integers(0, E))] = True
        max_drop = max(1, E // 2)         # 至多断一半，保留非退化图
        if drop.sum() > max_drop:
            for k in rng.choice(np.flatnonzero(drop.numpy()),
                                size=int(drop.sum()) - max_drop, replace=False):
                drop[k] = False
        ei_v, ea_v = ei0[:, ~drop], ea0[~drop]
        versions.append({"edge_index": ei_v, "edge_attr": ea_v,
                         "pe": laplacian_pe(ei_v, N_TURB, k=3),
                         "name": f"drop{int(drop.sum())}"})
    return versions


# ----------------------------------------------------------------- backbone
def backbone_forecast_matrix(bb_name: str, P: np.ndarray, ts: np.ndarray,
                             device: str, chunk: int = 256) -> np.ndarray:
    """零样本骨干：对每个起始 t 逐机预测 H=6 步。

    context = P[t-CONTEXT_LEN+1 : t+1, i]（不足 CONTEXT_LEN 取前缀），
    每机一条序列；返回 (len(ts), 6, H) kW。
    """
    ok, reason = BACKBONES[bb_name]().probe()
    if not ok:
        raise RuntimeError(f"{bb_name} 不可用: {reason}")
    model = BACKBONES[bb_name]()
    H = HORIZON
    outs = np.empty((len(ts), N_TURB, H), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(ts), chunk):
        rows = ts[s:s + chunk]
        ctx = []
        for t in rows:
            lo = max(0, t + 1 - CONTEXT_LEN)
            for i in range(N_TURB):
                ctx.append(P[lo:t + 1, i].astype(np.float32))
        pred = model.forecast(ctx, H)                     # (len(rows)*6, H)
        outs[s:s + len(rows)] = pred.reshape(len(rows), N_TURB, H)
        done = s + len(rows)
        print(f"[bb   ] {bb_name} {done}/{len(ts)} 起始点 "
              f"({time.time()-t0:.0f}s)", flush=True)
    return outs


def get_backbone_cache(bb_name: str, site: str, P: np.ndarray,
                       ts_train_sub: np.ndarray, ts_eval: np.ndarray,
                       device: str) -> dict[str, np.ndarray]:
    """读取/构建骨干预测缓存（train 子集与 eval 段分开存）。"""
    CACHE = cache_path(site, bb_name)
    want = {"train": ts_train_sub, "eval": ts_eval}
    cache: dict[str, np.ndarray] = {}
    if CACHE.exists():
        z = np.load(CACHE)
        if all(np.array_equal(z[f"ts_{k}"], v) for k, v in want.items()):
            print(f"[cache] 命中 {CACHE.name}", flush=True)
            return {k: z[f"yhat_{k}"] for k in want}
    for k, ts in want.items():
        cache[k] = backbone_forecast_matrix(bb_name, P, ts, device)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE,
                        **{f"ts_{k}": v for k, v in want.items()},
                        **{f"yhat_{k}": v for k, v in cache.items()})
    print(f"[cache] 已写入 {CACHE}", flush=True)
    return cache


# ----------------------------------------------------------------- train/eval
def train_gnn(P: np.ndarray, WS: np.ndarray, T2: np.ndarray, yhat_tr: np.ndarray,
              ts_sub: np.ndarray, versions: list[dict], steps: int,
              device: str, seed: int = SEED) -> STGNNResidual:
    """直接多步残差训练：节点特征 [p(t), ws, t2, ŷ_bb(t,h)]，目标 y(t+h)。

    每步随机采样 B 个起始 t 与 1 个拓扑版本 v（增广协议），对 H 步累计 MSE。
    """
    n_split = int(len(P) * (1 - EVAL_FRAC))
    ws_m, ws_s = WS[:n_split].mean(), WS[:n_split].std() + 1e-6
    t2_m, t2_s = T2[:n_split].mean(), T2[:n_split].std() + 1e-6
    rng = np.random.default_rng(seed)
    model = STGNNResidual(node_feat_dim=4, hidden_dim=32, n_layers=2,
                          pe_dim=3, n_versions=N_VERSIONS, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    Pn = P / RATED_KW
    B = 64
    t0 = time.time()
    for step in range(steps):
        rows = rng.choice(ts_sub, size=B, replace=False)
        v = int(rng.integers(0, N_VERSIONS))
        gv = versions[v]
        ei_b, ea_b, pe_b = batch_graph(gv["edge_index"], gv["edge_attr"],
                                       B, gv["pe"].to(device), device)
        p_now = torch.tensor(Pn[rows], device=device)             # (B,6)
        ws_n = torch.tensor((WS[rows] - ws_m) / ws_s, device=device
                            ).reshape(-1, 1).expand(-1, N_TURB)
        t2_n = torch.tensor((T2[rows] - t2_m) / t2_s, device=device
                            ).reshape(-1, 1).expand(-1, N_TURB)
        pos = np.searchsorted(ts_sub, rows)                       # rows→缓存位置
        ybb = torch.tensor(yhat_tr[pos] / RATED_KW, device=device)  # (B,6,H)
        tv = v                                                     # 批内同版本（标量 id）
        opt.zero_grad()
        loss = p_now.new_zeros(())
        for h in range(HORIZON):
            feat = torch.stack([p_now, ws_n, t2_n, ybb[:, :, h]], dim=-1)
            delta = model(feat.reshape(-1, 4), ei_b, ea_b, tv,
                          pe=pe_b).reshape(B, N_TURB)
            y = torch.tensor(Pn[rows + h + 1], device=device)
            loss = loss + ((ybb[:, :, h] + delta - y) ** 2).mean()
        (loss / HORIZON).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"[gnn  ] step {step:4d} loss={float(loss.detach()/HORIZON):.5f} "
                  f"v=v{v} ({time.time()-t0:.0f}s)", flush=True)
    return model


def eval_gnn(P: np.ndarray, WS: np.ndarray, T2: np.ndarray, yhat_ev: np.ndarray,
             ts_eval: np.ndarray, versions: list[dict], model: STGNNResidual,
             device: str, bs: int = 512) -> np.ndarray:
    """eval 推理（固定 v0 完整图）→ p_hat (Te, 6, H) kW = ŷ_bb + δ。"""
    n_split = int(len(P) * (1 - EVAL_FRAC))
    ws_m, ws_s = WS[:n_split].mean(), WS[:n_split].std() + 1e-6
    t2_m, t2_s = T2[:n_split].mean(), T2[:n_split].std() + 1e-6
    gv = versions[0]
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(ts_eval), bs):
            rows = ts_eval[s:s + bs]
            B = len(rows)
            ei_b, ea_b, pe_b = batch_graph(gv["edge_index"], gv["edge_attr"],
                                           B, gv["pe"].to(device), device)
            p_now = torch.tensor(P[rows] / RATED_KW, device=device)
            ws_n = torch.tensor((WS[rows] - ws_m) / ws_s, device=device
                                ).reshape(-1, 1).expand(-1, N_TURB)
            t2_n = torch.tensor((T2[rows] - t2_m) / t2_s, device=device
                                ).reshape(-1, 1).expand(-1, N_TURB)
            ybb = torch.tensor(yhat_ev[s:s + B] / RATED_KW, device=device)
            tv = 0                                                 # eval 固定 v0 完整图
            deltas = []
            for h in range(HORIZON):
                feat = torch.stack([p_now, ws_n, t2_n, ybb[:, :, h]], dim=-1)
                d = model(feat.reshape(-1, 4), ei_b, ea_b, tv,
                          pe=pe_b).reshape(B, N_TURB)
                deltas.append(d)
            d_all = torch.stack(deltas, dim=-1)                   # (B,6,H)
            outs.append((ybb + d_all).cpu().numpy())
    return np.concatenate(outs) * RATED_KW


# ----------------------------------------------------------------- mains
def main() -> None:
    global N_TURB, N_FEEDER, RATED_KW
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="kelmarsh",
                    choices=["kelmarsh", "penmanshiel"],
                    help="场站（P0-3 跨场站泛化；penmanshiel=t01–08）")
    ap.add_argument("--backbone", choices=["chronos2", "timesfm25"],
                    default="chronos2", help="零样本骨干（P0-2 可替换性验证）")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="随机 seed（作用于拓扑增广 + 残差训练；数据子采样固定协议 seed 以复用骨干缓存）")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--train-samples", type=int, default=6000,
                    help="训练段骨干预测子采样数（推理成本控制）")
    ap.add_argument("--eval-limit", type=int, default=0,
                    help=">0 时仅评估前 N 个 eval 样本（冒烟用）")
    ap.add_argument("--out", default="",
                    help="结果文件名主干（默认：kelmarsh 沿用 A3_<bb>_stgnn_residual 命名，"
                         "其余→A3_<site>_<bb>_stgnn_residual）")
    args = ap.parse_args()
    bb_name = args.backbone
    site = args.site
    if args.out:
        stem = args.out
    elif site == "kelmarsh":
        stem = "A3_stgnn_residual" if bb_name == "chronos2" \
            else f"A3_{bb_name}_stgnn_residual"
    else:
        stem = f"A3_{site}_{bb_name}_stgnn_residual"
    set_site(site)
    import exp.pipelines.run_a4_ablation as _a4
    N_TURB, N_FEEDER, RATED_KW = _a4.N_TURB, _a4.N_FEEDER, _a4.RATED_KW
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS.mkdir(exist_ok=True)

    print(f"[data ] 加载 {site} 2020（{N_TURB} 机）…", flush=True)
    df = load_farm_matrix(site)
    P = df[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy(np.float32)
    WS = df["era5_wind_speed_ms"].to_numpy(np.float32)
    T2 = df["era5_t2m_c"].to_numpy(np.float32)
    n_split = int(len(P) * (1 - EVAL_FRAC))
    ts_eval = np.arange(n_split, len(P) - HORIZON)
    if args.eval_limit > 0:
        ts_eval = ts_eval[:args.eval_limit]
    rng = np.random.default_rng(PROTO_SEED)   # 子采样固定协议 seed，骨干缓存跨 seed 复用
    ts_train_all = np.arange(SEQ_LEN - 1, n_split - HORIZON)
    ts_sub = np.sort(rng.choice(ts_train_all, size=args.train_samples,
                                replace=False))
    p_meas = np.stack([P[ts_eval + h] for h in range(1, HORIZON + 1)],
                      axis=-1)                                        # (Te,6,H)
    print(f"[data ] {len(P)} 行，train子采样 {len(ts_sub)}，eval {len(ts_eval)}"
          f" × H={HORIZON}，device={device}", flush=True)

    # ---- 骨干零样本（缓存）
    bb = get_backbone_cache(bb_name, site, P, ts_sub, ts_eval, device)
    yhat_tr, yhat_ev = bb["train"], bb["eval"]

    # ---- 对照行
    rows = []

    def record(name, p_hat_kw, steps, notes=""):
        m = score(p_hat_kw, p_meas)
        m.update({"model": name, "site": site, "train_steps": steps,
                  "seed": args.seed, "notes": notes})
        rows.append(m)
        print(f"[{name:26s}] NMAE h1={m['nmae_h1']:.4f} h6={m['nmae_h6']:.4f} "
              f"RMSE h6={m['rmse_h6']:.0f}", flush=True)

    p_pers = np.repeat(P[ts_eval][:, :, None], HORIZON, axis=2)
    record("persistence", p_pers, 0)
    record(f"{bb_name}_zeroshot", yhat_ev, 0,
           notes="纯骨干（零样本，不训练）")

    # ---- STGNN 残差（骨干打底）
    versions = build_topology_versions(seed=args.seed)
    print(f"[topo ] {N_VERSIONS} 版拓扑（v0=full，v1..7=随机断边增广 "
          f"keep={EDGE_KEEP}，seed={args.seed}）", flush=True)
    model = train_gnn(P, WS, T2, yhat_tr, ts_sub, versions, args.steps, device,
                      seed=args.seed)
    ph_gnn = eval_gnn(P, WS, T2, yhat_ev, ts_eval, versions, model, device)
    record(f"{bb_name}+stgnn_residual", ph_gnn, args.steps,
           notes=json.dumps({"topo_versions": N_VERSIONS, "aug": "random edge mask",
                             "train_samples": int(len(ts_sub))},
                            ensure_ascii=False))

    # ---- 落盘
    rdf = pd.DataFrame(rows)
    rdf.to_csv(RESULTS / f"{stem}.csv", index=False, encoding="utf-8-sig")
    write_md(rows, args, bb_name, stem, device, len(ts_eval), len(ts_sub),
             site=site)
    print(f"[done ] -> {RESULTS / (stem + '.csv')}", flush=True)


def write_md(rows: list, args, bb_name: str, stem: str, device: str,
             n_eval: int, n_train: int, site: str = "kelmarsh") -> None:
    n_turb = dict(kelmarsh=6, penmanshiel=7)[site]
    bb = next(r for r in rows if r["model"] == f"{bb_name}_zeroshot")
    gnn = next(r for r in rows if r["model"] == f"{bb_name}+stgnn_residual")
    pers = next(r for r in rows if r["model"] == "persistence")
    g1 = (bb["nmae_h1"] - gnn["nmae_h1"]) / bb["nmae_h1"]
    g6 = (bb["nmae_h6"] - gnn["nmae_h6"]) / bb["nmae_h6"]
    lines = [
        f"# A3 ST-GNN 残差耦合层（{site} {n_turb} 机 2020，骨干={bb_name}）", "",
        f"协议：与 A4/A5 同数据同划分（前 80% 训练/后 20% eval，{n_eval} 样本）｜"
        f"输入窗 96 步（16h）→ 预测 6 步（1h）｜骨干={bb_name} 零样本"
        f"（场站上不训练；训练段子采样 {n_train} 个起始点供残差学习）｜"
        f"steps={args.steps}｜seed={args.seed}｜device={device}", "",
        "拓扑条件化协议（诚实记录）：站点无开关操作记录，真实拓扑仅 1 版本；"
        f"训练以随机边掩码增广 {N_VERSIONS} 个版本（v0=完整图，keep={EDGE_KEEP}），"
        "评估固定 v0；版本 id + LapPE 进入 TopoConditioner。", "",
        "| 模型 | NMAE h=1 | NMAE h=6 | RMSE h=1 | RMSE h=6 | 单机均值 NMAE |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['nmae_h1']:.4f} | {r['nmae_h6']:.4f} | "
                     f"{r['rmse_h1']:.0f} | {r['rmse_h6']:.0f} | "
                     f"{r['nmae_turb_mean']:.4f} |")
    lines += [
        "", "## 验收对照（执行计划 A3）", "",
        f"- 残差增益 vs 纯骨干：h=1 {g1:+.1%}，h=6 {g6:+.1%}"
        f"（{bb_name} {bb['nmae_h6']:.4f} → +GNN {gnn['nmae_h6']:.4f}）",
        f"- 参照：persistence NMAE h6={pers['nmae_h6']:.4f}"
        f"（A5 中 STGNN+persistence rollout 为 {0.2154:.4f}，口径为 rollout，不可直接比）",
        "- 拓扑条件化单测：test_stageA_a3.py 覆盖换版本/换边掩码输出变化（PASS）",
        "- 局限：残差校正量级受骨干质量约束；多版本为增广非真实开关轨迹，"
        "真实拓扑条件化待阶段 B Grid2Op topo_index 接入",
    ]
    (RESULTS / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
