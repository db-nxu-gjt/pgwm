# -*- coding: utf-8 -*-
"""A5 单机—场站验证与基线对比（执行计划 §2-A5，G1 后半验收）。

协议（与 A4 同一数据/划分，可直接对比 A4_mechanism_ablation）：
  * 数据：kelmarsh 6 机 2020 全年 10min 网格（load_farm_matrix，与 A4 一致）
  * 划分：前 80% 训练 / 后 20% 评估；eval 样本 = 起始 t ∈ [n_split, T−H−1]，
    输入窗 96 步（16h）→ 预测 H=6 步（1h）；报告 h=1（10min）与 h=6（1h）
  * 指标：场站级 NMAE/RMSE（6 机求和）+ 单机 NMAE（逐机）

模型对照（权重不依赖 HF 下载，全部从头训练）：
  persistence            最后观测持续型（A4 M0 同款）
  DLinear  ×6 单机独立    通道独立线性分解基线（AAAI 2023）
  PatchTST ×6 单机独立    channel-independent patching（ICLR 2023）
  iTransformer 场站联合   变量 token 注意力（ICLR 2024，跨机相关性）
  STGNN 残差 场站联合     A3/A4 架构：persistence 骨干 + GNN 残差，
                         本管线训练改 6 步自回归 rollout（世界模型口径）
  Anomaly Transformer    重构式正常行为建模（t1 演示，口径单列，B5 铺垫）

One-Fits-All（GPT4TS）零样本/微调两档：依赖 GPT-2 权重（HF 下载被阻塞），
标注 blocked；PatchTST/iTransformer 为 TSLib 同源架构的全监督代表。

验收对照（执行计划 A5）：
  * NMAE/RMSE 优于全监督基线（STGNN vs PatchTST/iTransformer）
  * 场站级增益 ≥5%（A6 决策点）：STGNN 联合 vs 最佳单机独立求和

产出：results/A5_baseline_comparison.{csv,md}
用法 (sr2 env): python exp/pipelines/run_a5_baselines.py [--steps 800] [--seed 2026] [--out A5_baseline_comparison]
P0 扩展：--seed 作用于全部从头训练模型的初始化与批采样（多 seed 重复实验）；
--out 指定结果文件名主干（多 seed 时按 seed 区分落盘）。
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

from exp.pipelines.run_a4_ablation import (RATED_KW, batch_graph, build_pf,
                                           load_farm_matrix, set_site)
from exp.pgwm.baselines.anomaly_transformer import (AnomalyTransformer,
                                                    anomaly_loss)
from exp.pgwm.baselines.dlinear import DLinear
from exp.pgwm.baselines.itransformer import iTransformer
from exp.pgwm.baselines.patchtst import PatchTST
from exp.pgwm.physics.conservation import ConservationLoss, LambdaSchedule
from exp.pgwm.stgnn.graph_build import chain_feeder_graph
from exp.pgwm.stgnn.laplacian_pe import laplacian_pe
from exp.pgwm.stgnn.model import STGNNResidual

N_TURB, N_FEEDER = 6, 2
SEQ_LEN, HORIZON = 96, 6
EVAL_FRAC = 0.2
RESULTS = SR2_ROOT / "results"
DT_H = 1.0 / 6.0


# ----------------------------------------------------------------- data
def build_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """功率 (T,6) 与逐机协变量 (T,6,2)：era5 风速/温度广播到每机通道。"""
    P = df[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy(np.float32)
    WS = df["era5_wind_speed_ms"].to_numpy(np.float32)
    T2 = df["era5_t2m_c"].to_numpy(np.float32)
    Z = np.stack([np.broadcast_to(WS[:, None], (len(df), N_TURB)),
                  np.broadcast_to(T2[:, None], (len(df), N_TURB))], axis=-1)
    return {"P": P, "Z": Z}


def norm_stats(P: np.ndarray, Z: np.ndarray, n_split: int) -> dict:
    """训练段统计：功率幅值（除 RATED）与协变量 z-score。"""
    z_m = Z[:n_split].reshape(-1, 2).mean(0)
    z_s = Z[:n_split].reshape(-1, 2).std(0) + 1e-6
    return {"z_m": z_m, "z_s": z_s}


def make_dataset(P: np.ndarray, Z: np.ndarray, n_split: int, phase: str
                 ) -> tuple[np.ndarray, np.ndarray]:
    """样本索引集 → (起始 t 数组)。t: 输入窗末点（含），目标 t+1..t+H。

    train: t ∈ [SEQ_LEN-1, n_split-1]；eval: t ∈ [n_split, T−H−1]。
    """
    T = len(P)
    if phase == "train":
        t = np.arange(SEQ_LEN - 1, n_split)
    else:
        t = np.arange(n_split, T - HORIZON)
    return t


def batch_inputs(P: np.ndarray, Z: np.ndarray, z_m: np.ndarray, z_s: np.ndarray,
                 ts: np.ndarray, device: str) -> tuple[torch.Tensor, ...]:
    """构造监督模型输入/目标。

    返回 x_farm (B,6+2,L)（6 机功率 + 协变量各 1 token，ERA5 为场站级
    单一协变量，取广播首机去重）、x_turb (6,B,3,L)（每机 3 通道）、
    y (B,6,H)。
    """
    L = SEQ_LEN
    idx = ts[:, None] - np.arange(L)[::-1][None]           # (B, L) 从旧到新
    Pn = P / RATED_KW
    Zn = (Z - z_m) / z_s
    x_p = Pn[idx]                                          # (B, L, 6)
    x_z = Zn[idx]                                          # (B, L, 6, 2)
    y = Pn[ts[:, None] + np.arange(1, HORIZON + 1)[None]]  # (B, H, 6)
    x_farm = torch.tensor(np.concatenate(
        [x_p.transpose(0, 2, 1), x_z[:, :, :1, 0].transpose(0, 2, 1),
         x_z[:, :, :1, 1].transpose(0, 2, 1)], axis=1), device=device)
    x_turb = torch.tensor(np.stack(
        [np.stack([x_p[:, :, i], x_z[:, :, i, 0], x_z[:, :, i, 1]], axis=1)
         for i in range(N_TURB)]), device=device)          # (6, B, 3, L)
    y_t = torch.tensor(y.transpose(0, 2, 1), device=device)  # (B, 6, H)
    return x_farm, x_turb, y_t


# ----------------------------------------------------------------- metrics
def score(p_hat_kw: np.ndarray, p_meas_kw: np.ndarray) -> dict:
    """场站级 NMAE/RMSE（p_*: (Te, 6, H) kW）。

    单机 NMAE 取 h=1/h=6 两步平均（STGNN rollout 仅产出首末步，口径统一）。
    """
    farm_hat = p_hat_kw.sum(1)                              # (Te, H)
    farm_meas = p_meas_kw.sum(1)
    nmae = np.abs(farm_hat - farm_meas).mean(0) / farm_meas.mean()
    rmse = np.sqrt(((farm_hat - farm_meas) ** 2).mean(0))
    per = np.abs(p_hat_kw - p_meas_kw).mean(0)[:, [0, -1]].mean(1) \
        / p_meas_kw.mean(0)[:, [0, -1]].mean(1)
    return {"nmae_h1": float(nmae[0]), "nmae_h6": float(nmae[-1]),
            "rmse_h1": float(rmse[0]), "rmse_h6": float(rmse[-1]),
            "per_turbine_nmae": ";".join(f"{v:.4f}" for v in per),
            "nmae_turb_mean": float(per.mean())}


# ----------------------------------------------------------------- training
def train_supervised(model: torch.nn.Module, fwd, P: np.ndarray, Z: np.ndarray,
                     z_m: np.ndarray, z_s: np.ndarray, n_split: int,
                     steps: int, device: str, lr: float = 1e-3,
                     seed: int = 2026) -> None:
    """监督基线统一训练循环：随机起始 t，批 64，MSE(H 步)。"""
    rng = np.random.default_rng(seed)
    t_train = make_dataset(P, Z, n_split, "train")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    t0 = time.time()
    for step in range(steps):
        ts = rng.choice(t_train, size=64, replace=False)
        x_farm, x_turb, y = batch_inputs(P, Z, z_m, z_s, ts, device)
        opt.zero_grad()
        pred = fwd(model, x_farm, x_turb)                   # (B, 6, H) 归一化
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched_t.step()
        if step % 100 == 0:
            print(f"[train] step {step:4d} loss={float(loss):.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)


def eval_supervised(model: torch.nn.Module, fwd, P: np.ndarray, Z: np.ndarray,
                    z_m: np.ndarray, z_s: np.ndarray, n_split: int,
                    device: str, bs: int = 512) -> np.ndarray:
    """eval 批推理 → p_hat (Te, 6, H) kW。"""
    ts = make_dataset(P, Z, n_split, "eval")
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(ts), bs):
            x_farm, x_turb, _ = batch_inputs(P, Z, z_m, z_s, ts[s:s+bs], device)
            pred = fwd(model, x_farm, x_turb)
            outs.append(pred.cpu().numpy())
    return np.concatenate(outs) * RATED_KW                  # (Te, 6, H)


def train_stgnn_rollout(df: pd.DataFrame, steps: int, device: str,
                        seed: int = 2026
                        ) -> tuple[np.ndarray, dict, STGNNResidual]:
    """STGNN 残差 6 步自回归 rollout 训练 + eval 推理（世界模型口径）。

    与 A4 M2 同架构（persistence 骨干 + GNN 残差 + 守恒损失），
    损失改为 rollout 各步累积，支持 h=1/h=6 双口径评估。
    返回 (p_hat_kw, info, model)——model 供 A6 权重导出。
    """
    g = chain_feeder_graph(N_TURB, n_feeders=N_FEEDER)
    ei, ea = g["edge_index"], g["edge_attr"]
    pe = laplacian_pe(ei, N_TURB, k=3).to(device)
    pf, _ = build_pf()

    cols = ["timestamp"] + [f"p{i}" for i in range(1, N_TURB + 1)] \
        + ["era5_wind_speed_ms", "era5_t2m_c"]
    d = df[cols]
    P = d[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy(np.float32)
    WS = d["era5_wind_speed_ms"].to_numpy(np.float32)
    T2 = d["era5_t2m_c"].to_numpy(np.float32)
    n_split = int(len(df) * (1 - EVAL_FRAC))
    ws_m, ws_s = WS[:n_split].mean(), WS[:n_split].std() + 1e-6
    t2_m, t2_s = T2[:n_split].mean(), T2[:n_split].std() + 1e-6

    model = STGNNResidual(node_feat_dim=3, hidden_dim=32, n_layers=2, pe_dim=3,
                          n_versions=8, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    cl = ConservationLoss(powerflow=pf, dt_h=DT_H, r_per_b=2.5e-6)
    sched = LambdaSchedule({"bal": 2.0, "ramp": 0.5, "energy": 2.0},
                           warmup_steps=steps // 3)
    rng = np.random.default_rng(seed)
    tv = torch.tensor(0, dtype=torch.long, device=device)
    window = 16
    t0 = time.time()
    for step in range(steps):
        t0i = rng.integers(SEQ_LEN - 1, n_split - HORIZON - 1)
        idx = np.arange(t0i, t0i + window)
        x = torch.tensor(P[idx] / RATED_KW, device=device)  # (W, 6)
        opt.zero_grad()
        loss = x.new_zeros(())
        # 协变量固定为起始观测（WS/T2[t]）：信息集与监督基线一致（仅 ≤t 可见）
        ws_n = torch.tensor((WS[idx] - ws_m) / ws_s, device=device
                            ).reshape(-1, 1).expand(-1, N_TURB)
        t2_n = torch.tensor((T2[idx] - t2_m) / t2_s, device=device
                            ).reshape(-1, 1).expand(-1, N_TURB)
        for h in range(HORIZON):
            feat = torch.stack([x, ws_n, t2_n], dim=-1)
            ei_b, ea_b, pe_b = batch_graph(ei, ea, window, pe, device)
            delta = model(feat.reshape(-1, 3), ei_b, ea_b, tv,
                          pe=pe_b).reshape(window, N_TURB)
            x = (x + delta).clamp(0.0, 1.0)
            y = torch.tensor(P[idx + h + 1] / RATED_KW, device=device)
            lams = sched(step)
            loss = loss + ((x - y) ** 2).mean() \
                + lams["bal"] * cl.power_balance(x, y.sum(-1), with_losses=False) \
                + lams["ramp"] * cl.ramp(x, ramp_max=0.3) \
                + lams["energy"] * cl.energy(x, y.sum(-1))
        (loss / HORIZON).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"[stgnn ] step {step:4d} loss={float(loss/HORIZON):.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # eval：起始 t ∈ [n_split, T−H−1]，批 256，6 步 rollout
    model.eval()
    ts = np.arange(n_split, len(P) - HORIZON)
    outs = []
    with torch.no_grad():
        for s in range(0, len(ts), 256):
            rows = ts[s:s + 256]
            x0 = torch.tensor(P[rows] / RATED_KW, device=device)   # (C,6)
            ws_n = torch.tensor((WS[rows] - ws_m) / ws_s, device=device
                                ).reshape(-1, 1).expand(-1, N_TURB)
            t2_n = torch.tensor((T2[rows] - t2_m) / t2_s, device=device
                                ).reshape(-1, 1).expand(-1, N_TURB)
            cur = x0
            for h in range(HORIZON):
                feat = torch.stack([cur, ws_n, t2_n], dim=-1)
                C = len(rows)
                ei_b, ea_b, pe_b = batch_graph(ei, ea, C, pe, device)
                delta = model(feat.reshape(-1, 3), ei_b, ea_b, tv,
                              pe=pe_b).reshape(C, N_TURB)
                cur = (cur + delta).clamp(0, 1)
                if h == 0:
                    out1 = cur.clone()
            outs.append(torch.stack([out1, cur], dim=-1).cpu().numpy())
    # (Te, 6, 2: h1/h6) → 展开为 (Te, 6, H) 只填首末（中间步不参与打分）
    roll = np.concatenate(outs)                             # (Te, 6, 2)
    ph = np.zeros((len(ts), N_TURB, HORIZON), dtype=np.float32)
    ph[..., 0] = roll[..., 0]
    ph[..., -1] = roll[..., 1]
    ph *= RATED_KW                                          # 归一化 → kW
    info = {"train_rows": n_split, "steps": steps, "rollout": HORIZON}
    return ph, info, model


# ----------------------------------------------------------------- mains
def main() -> None:
    global N_TURB, N_FEEDER, RATED_KW
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="kelmarsh",
                    choices=["kelmarsh", "penmanshiel"],
                    help="场站（P0-3 跨场站泛化；penmanshiel=t01–08）")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=2026,
                    help="随机 seed（作用于全部从头训练模型）")
    ap.add_argument("--out", default="A5_baseline_comparison",
                    help="结果文件名主干（多 seed 时按 seed 区分落盘）")
    args = ap.parse_args()
    set_site(args.site)
    import exp.pipelines.run_a4_ablation as _a4
    N_TURB, N_FEEDER, RATED_KW = _a4.N_TURB, _a4.N_FEEDER, _a4.RATED_KW
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS.mkdir(exist_ok=True)

    print(f"[data ] 加载 {args.site} 2020（{N_TURB} 机）…", flush=True)
    df = load_farm_matrix(args.site)
    arr = build_arrays(df)
    P, Z = arr["P"], arr["Z"]
    n_split = int(len(P) * (1 - EVAL_FRAC))
    zst = norm_stats(P, Z, n_split)
    ts_eval = make_dataset(P, Z, n_split, "eval")
    # P[ts+h]: (Te,6) → stack axis=-1: (Te, 6, H)（机组×horizon）
    p_meas = np.stack([P[ts_eval + h] for h in range(1, HORIZON + 1)],
                      axis=-1)
    print(f"[data ] {len(P)} 行，eval {len(ts_eval)} 样本 × H={HORIZON}，"
          f"device={device}", flush=True)

    rows = []

    def record(name, level, p_hat_kw, steps, notes=""):
        m = score(p_hat_kw, p_meas)
        m.update({"model": name, "level": level, "train_steps": steps,
                  "seed": args.seed, "notes": notes})
        rows.append(m)
        print(f"[{name:14s}] {level:12s} NMAE h1={m['nmae_h1']:.4f} "
              f"h6={m['nmae_h6']:.4f} RMSE h6={m['rmse_h6']:.0f}", flush=True)

    # ---- persistence（最后观测）
    p_pers = np.repeat(P[ts_eval][:, :, None], HORIZON, axis=2)
    record("persistence", "baseline", p_pers, 0)

    # ---- 单机独立：DLinear / PatchTST（6 模型共享 t 采样合训）
    def fwd_single(model, x_farm, x_turb):
        # x_turb: (6, B, 3, L) → 各机独立模型前向 → (B, 6, H)
        outs = [model[i](x_turb[i])[:, 0] for i in range(N_TURB)]
        return torch.stack(outs, dim=1)

    for name, mk in [("dlinear_single", lambda: DLinear(3, HORIZON, SEQ_LEN)),
                     ("patchtst_single", lambda: PatchTST(3, HORIZON, SEQ_LEN))]:
        model = nn_modulelist(mk, device)
        train_supervised(model, fwd_single, P, Z, zst["z_m"], zst["z_s"],
                         n_split, args.steps, device,
                         lr=3e-4 if "patchtst" in name else 1e-3,
                         seed=args.seed)
        record(name, "single×6", eval_supervised(model, fwd_single, P, Z,
                                                 zst["z_m"], zst["z_s"],
                                                 n_split, device),
               args.steps)

    # ---- 场站联合：iTransformer（6 机功率 + 2 协变量 = 8 变量 token）
    itr = iTransformer(N_TURB + 2, HORIZON, SEQ_LEN).to(device)

    def fwd_i(model, x_farm, x_turb):
        return model(x_farm)[:, :N_TURB]

    train_supervised(itr, fwd_i, P, Z, zst["z_m"], zst["z_s"],
                     n_split, args.steps, device, lr=3e-4, seed=args.seed)
    record("itransformer_joint", "joint-farm",
           eval_supervised(itr, fwd_i, P, Z, zst["z_m"], zst["z_s"],
                           n_split, device), args.steps)

    # ---- 场站联合：STGNN 残差（rollout 训练）
    ph_gnn, info, _ = train_stgnn_rollout(df, args.steps, device, seed=args.seed)
    record("stgnn_residual", "joint-farm", ph_gnn, args.steps,
           notes=json.dumps(info, ensure_ascii=False))

    # ---- 附加口径：Anomaly Transformer 重构（t1 单机演示）
    recon_nmae = run_anomaly_transformer(P, Z, zst, n_split, device,
                                         seed=args.seed)
    rows.append({"model": "anomaly_transformer", "level": "single(t1)",
                 "nmae_h1": recon_nmae, "nmae_h6": "", "rmse_h1": "",
                 "rmse_h6": "", "per_turbine_nmae": "", "nmae_turb_mean": "",
                 "train_steps": 300, "notes": "重构口径（B5 铺垫），与预测不可直接比"})

    # ---- 落盘
    rdf = pd.DataFrame(rows)
    rdf.to_csv(RESULTS / f"{args.out}.csv", index=False, encoding="utf-8-sig")
    write_md(rows, args.steps, device, len(ts_eval), args.out, site=args.site)
    print(f"[done ] -> {RESULTS / (args.out + '.csv')}", flush=True)


def nn_modulelist(mk, device: str):
    """6 机独立模型打包为一个 ModuleList（参数一次 backward）。"""
    return torch.nn.ModuleList([mk().to(device) for _ in range(N_TURB)])


def run_anomaly_transformer(P: np.ndarray, Z: np.ndarray, zst: dict,
                            n_split: int, device: str, steps: int = 300,
                            seed: int = 2026) -> float:
    """t1 单机重构口径：重构 NMAE（eval 段功率通道）。"""
    rng = np.random.default_rng(seed)
    t_train = make_dataset(P, Z, n_split, "train")
    t_eval = make_dataset(P, Z, n_split, "eval")
    model = AnomalyTransformer(3, SEQ_LEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def batches(ts, bs=64):
        for s in range(0, len(ts), bs):
            t = ts[s:s + bs]
            idx = t[:, None] - np.arange(SEQ_LEN)[::-1][None]
            xp = P[idx, 0] / RATED_KW                       # (B, L)
            xz = (Z[idx, 0] - zst["z_m"]) / zst["z_s"]      # (B, L, 2)
            yield torch.tensor(np.stack([xp, xz[..., 0], xz[..., 1]], axis=-1),
                               device=device, dtype=torch.float32)

    for step in range(steps):
        ts = rng.choice(t_train, size=64, replace=False)
        x = next(batches(ts))
        opt.zero_grad()
        x_hat, assdis = model(x)
        loss, _ = anomaly_loss(x, x_hat, assdis)
        loss.backward()
        opt.step()

    model.eval()
    n_d, n_n = 0.0, 0.0
    with torch.no_grad():
        for x in batches(t_eval, bs=512):
            x_hat, _ = model(x)
            n_d += float((x_hat[..., 0] - x[..., 0]).abs().sum())
            n_n += float(x[..., 0].abs().sum())
    return n_d / n_n


def write_md(rows: list, steps: int, device: str, n_eval: int,
             out_stem: str = "A5_baseline_comparison",
             site: str = "kelmarsh") -> None:
    site_label = f"{site} {dict(kelmarsh=6, penmanshiel=7)[site]} 机 2020"
    best_single = min((r for r in rows if r["level"] == "single×6"),
                      key=lambda r: r["nmae_h6"])
    stgnn = next(r for r in rows if r["model"] == "stgnn_residual")
    itr = next(r for r in rows if r["model"] == "itransformer_joint")
    gain = (best_single["nmae_h6"] - stgnn["nmae_h6"]) / best_single["nmae_h6"]
    lines = [
        f"# A5 单机—场站验证与基线对比（{site_label}）", "",
        f"协议：与 A4 同数据同划分（前 80% 训练/后 20% eval，{n_eval} 样本）｜"
        f"输入窗 96 步（16h）→ 预测 6 步（1h）｜基线全部从头训练"
        f"（权重不依赖 HF；One-Fits-All/GPT4TS 零样本+微调两档标注 blocked）｜"
        f"steps={steps}｜device={device}", "",
        "| 模型 | 层级 | NMAE h=1 | NMAE h=6 | RMSE h=1 | RMSE h=6 | 单机均值 NMAE h=1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["model"] == "anomaly_transformer":
            lines.append(f"| {r['model']} | {r['level']}（重构口径） | "
                         f"{r['nmae_h1']:.4f} | – | – | – | – |")
            continue
        lines.append(f"| {r['model']} | {r['level']} | {r['nmae_h1']:.4f} | "
                     f"{r['nmae_h6']:.4f} | {r['rmse_h1']:.0f} | "
                     f"{r['rmse_h6']:.0f} | {r['nmae_turb_mean']:.4f} |")
    lines += [
        "", "## 验收对照（执行计划 A5 / G1 后半；A6 决策点）", "",
        f"- 全监督最优单机：{best_single['model']} NMAE h6="
        f"{best_single['nmae_h6']:.4f}；场站联合：iTransformer "
        f"{itr['nmae_h6']:.4f} / STGNN 残差 {stgnn['nmae_h6']:.4f}",
        f"- 场站级增益（STGNN vs 最佳单机求和，A6 决策线 ≥5%）：{gain:+.1%}",
        "- One-Fits-All（GPT4TS）：零样本/微调两档 blocked（GPT-2 权重 HF 下载"
        "阻塞，与 A1 同因），就位后同一管线补跑",
        "- Anomaly Transformer：重构口径单列（正常行为建模，B5 CARE 预警铺垫）",
        "- SMARTEOLE 控制—载荷耦合原型：数据未到位（Zenodo 7342466 待下载）",
    ]
    (RESULTS / f"{out_stem}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
