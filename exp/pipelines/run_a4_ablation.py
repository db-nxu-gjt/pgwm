# -*- coding: utf-8 -*-
"""A4 物理四机制逐层叠加消融（Kelmarsh 6 机，2020，10min 网格）。

配置阶梯（执行计划 A4：架构级→损失级→投影级→符号级）：
  M0 base                纯数据驱动：persistence 骨干 + 比例分流内部流估计（无物理层）
  M1 +arch               架构级：可微直流潮流层（B-θ）替代分流估计
  M2 +arch+loss          损失级：STGNN 残差 + 守恒残差损失（L_bal + L_ramp，λ 预热调度）
  M3 +arch+loss+proj     投影级：输出投影到热稳可行流形（GenCost 式最小修正）
  M4 +arch+loss+proj+sym 符号级：规程/守恒/安全校验器 + 违反自动重推理（≤2 次）

说明：A1 基础模型权重尚被网络阻塞，骨干统一用 persistence（零样本数据驱动基线），
四机制与骨干解耦，骨干就位后同一管线直接复用。

产出：results/A4_mechanism_ablation.{csv,md}
指标：
  nmae_farm / rmse_farm     场站级功率预测精度（eval 窗口 = 2020 后 20%）
  kcl_log10                 节点守恒残差 log10（模型内部流估计 vs KCL 恒等式）
  thermal_viol_rate         热稳违反率（(row,edge) 中 |f|>s_max 占比，统一 PF 检查器）
  poi_balance_kw            并网点平衡误差（含网损模型的均值 |Σp̂+loss−Σp_meas|）
  energy_drift_kwh          eval 窗口累计能量漂移
验收（执行计划）：四机制全开时 KCL 残差低于纯数据驱动 ≥1 个数量级；热稳违反率趋 0。

用法 (sr2 env): python exp/pipelines/run_a4_ablation.py [--steps 300]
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

from exp.pgwm.physics.conservation import ConservationLoss, LambdaSchedule
from exp.pgwm.physics.dc_powerflow import DCPowerFlow, network_graph
from exp.pgwm.physics.guard import PhysicsGuard
from exp.pgwm.physics.projection import FeasibleManifoldProjector
from exp.pgwm.stgnn.graph_build import chain_feeder_graph
from exp.pgwm.stgnn.laplacian_pe import laplacian_pe
from exp.pgwm.stgnn.model import STGNNResidual

RATED_KW = 2050.0
DT_H = 1.0 / 6.0
YEAR = "2020"
RESULTS = SR2_ROOT / "results"
EVAL_FRAC = 0.2
N_TURB, N_FEEDER = 6, 2
S_MAX_EDGE, S_MAX_TRUNK = 4000.0, 12000.0  # 与 test_stageA_a4 夹具一致
# 网损模型 r_e = R_PER_B / b_e：R_PER_B=2.5e-6 → 满载（4000kW）时网损 ≈ 1% 流量
# （0.02 为 p.u. 量纲默认值，不适用于 kW 口径）
R_PER_B = 2.5e-6

# P0-3 跨场站泛化：站点配置（tids 为 stageA 物化文件序号；两场站同为 MM92，
# 额定/边容量不变）。penmanshiel 按 manifest 口径取 t01–08（缺失 2–5%）。
SITES = {
    "kelmarsh": {"prefix": "kelmarsh_t", "tids": [str(i) for i in range(1, 7)],
                 "n_feeder": 2, "rated_kw": 2050.0},
    "penmanshiel": {"prefix": "penmanshiel_t",
                    "tids": [f"{i:02d}" for i in range(1, 9) if i != 3],
                    "n_feeder": 2, "rated_kw": 2050.0},
}


def set_site(farm: str) -> None:
    """切换站点：改写本模块 N_TURB/N_FEEDER/RATED_KW 全局（调用方须自行同步）。"""
    global N_TURB, N_FEEDER, RATED_KW
    cfg = SITES[farm]
    N_TURB, N_FEEDER = len(cfg["tids"]), cfg["n_feeder"]
    RATED_KW = cfg["rated_kw"]


# ----------------------------------------------------------------- data
def load_farm_matrix(farm: str = "kelmarsh") -> pd.DataFrame:
    """场站多机 2020 数据 inner join：timestamp, power_kw, era5 协变量。

    P0-3 泛化：farm ∈ SITES（kelmarsh 6 机 / penmanshiel t01–08），
    默认 kelmarsh 保持既有调用（A4/A5/B3 协议）不变。
    """
    cols = ["timestamp", "power_kw", "era5_wind_speed_ms", "era5_t2m_c"]
    frames = None
    cfg = SITES[farm]
    fdir = SR2_ROOT / "data" / "stageA" / farm
    for tid in cfg["tids"]:
        df = pd.read_parquet(fdir / f"{cfg['prefix']}{tid}.parquet", columns=cols)
        df = df[df["timestamp"].dt.year == int(YEAR)]
        df = df.rename(columns={"power_kw": f"p{tid}"})
        df = df[["timestamp", f"p{tid}", "era5_wind_speed_ms", "era5_t2m_c"]] \
            if frames is None else df[["timestamp", f"p{tid}"]]
        df = df.drop_duplicates("timestamp")
        frames = df if frames is None else frames.merge(df, on="timestamp", how="inner")
    pcols = [f"p{tid}" for tid in cfg["tids"]]
    # ERA5 末端边缘效应（lag+asof 容差外）会带 NaN 协变量，一并剔除
    df = frames.dropna(subset=pcols + ["era5_wind_speed_ms", "era5_t2m_c"]).reset_index(drop=True)
    # 统一 p1..pN 列名（下游管线按序取列）
    df = df.rename(columns={f"p{tid}": f"p{i + 1}"
                            for i, tid in enumerate(cfg["tids"])})
    return df


# ----------------------------------------------------------------- metrics
def baseline_flows(pf: DCPowerFlow, p: torch.Tensor, gnn_edge_index: torch.Tensor,
                   gnn_edge_attr: torch.Tensor) -> torch.Tensor:
    """M0 内部流估计：比例分流 f_ij = b̃_ij·p_i（按源节点出边归一化，不保证 KCL）。"""
    src, dst = gnn_edge_index[0], gnn_edge_index[1]
    b = gnn_edge_attr[:, 0]
    b_sum = torch.zeros(p.size(-1)).index_add_(0, src, b)
    b_tilde = b / b_sum[src].clamp(min=1e-9)
    f = (p[..., src] * b_tilde)                                       # (..., E_gnn)
    return f, src, dst


def kcl_residual_log10(pf: DCPowerFlow, p: torch.Tensor, f: torch.Tensor,
                       src: torch.Tensor, dst: torch.Tensor) -> float:
    """节点守恒残差：|p − Aᵀf|（非 slack 机组节点）的 max，log10。

    p 为机组注入 (..., N−1)；f 可来自任意边集（GNN 分流或 PF 流），节点编号全局。
    """
    pinj = p.new_zeros(p.shape[:-1] + (pf.n_nodes,))
    pinj.index_add_(-1, src, f)
    pinj.index_add_(-1, dst, -f)
    keep = torch.ones(pf.n_nodes, dtype=torch.bool)
    keep[pf.slack] = False
    res = (pinj[..., keep] - p).abs().amax(dim=-1)                    # (...,)
    return float(torch.log10(res.clamp(min=1e-16)).mean())


def eval_metrics(p_hat: np.ndarray, p_meas: np.ndarray, pf: DCPowerFlow,
                 s_max: torch.Tensor, with_loss_model: bool) -> dict:
    ph = torch.tensor(p_hat, dtype=torch.float32)
    pm = torch.tensor(p_meas, dtype=torch.float32)
    farm_hat, farm_meas = ph.sum(-1), pm.sum(-1)
    nmae = float((farm_hat - farm_meas).abs().mean() / farm_meas.mean())
    rmse = float(((farm_hat - farm_meas) ** 2).mean().sqrt())
    # 统一 PF 检查器下的热稳违反率（辐射网上流由注入唯一决定）
    _, f = pf(ph)
    viol_rate = float(((f.abs() - s_max) > 1e-3).float().mean())
    loss = float(pf.losses(f, R_PER_B).mean()) if with_loss_model else 0.0
    balance = float((farm_hat + loss - farm_meas).abs().mean())
    drift = float((farm_hat - farm_meas).cumsum(-1)[..., -1].abs().mean() * DT_H)
    return {"nmae_farm": nmae, "rmse_farm": rmse, "thermal_viol_rate": viol_rate,
            "poi_balance_kw": balance, "energy_drift_kwh": drift}


# ----------------------------------------------------------------- training
def batch_graph(ei: torch.Tensor, ea: torch.Tensor, B: int, pe: torch.Tensor,
                device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyG 式块对角批图：B 个同构图副本（节点偏移 B*idx*N），供 STGNNResidual 批推理。"""
    E, N = ei.size(1), ei.max().item() + 1
    offs = (torch.arange(B, device=device) * N).repeat_interleave(E)
    ei_b = ei.to(device).repeat(1, B) + offs
    ea_b = ea.to(device).repeat(B, 1)
    pe_b = pe.repeat(B, 1)
    return ei_b, ea_b, pe_b


def train_residual_gnn(df: pd.DataFrame, steps: int, device: str,
                       window: int = 32) -> tuple[np.ndarray, dict]:
    """损失级：STGNN 残差（骨干=persistence）+ 守恒残差损失，返回 eval 窗口预测。"""
    g = chain_feeder_graph(N_TURB, n_feeders=N_FEEDER)
    ei, ea = g["edge_index"], g["edge_attr"]
    pe = laplacian_pe(ei, N_TURB, k=3).to(device)
    pf, _ = build_pf()

    P = df[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy(np.float32)
    WS = df["era5_wind_speed_ms"].to_numpy(np.float32)
    T2 = df["era5_t2m_c"].to_numpy(np.float32)
    n_split = int(len(df) * (1 - EVAL_FRAC))
    ws_m, ws_s = WS[:n_split].mean(), WS[:n_split].std() + 1e-6
    t2_m, t2_s = T2[:n_split].mean(), T2[:n_split].std() + 1e-6

    model = STGNNResidual(node_feat_dim=3, hidden_dim=32, n_layers=2, pe_dim=3,
                          n_versions=8, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    cl = ConservationLoss(powerflow=pf, dt_h=DT_H, r_per_b=R_PER_B)
    sched = LambdaSchedule({"bal": 2.0, "ramp": 0.5, "energy": 2.0},
                           warmup_steps=steps // 3)
    rng = np.random.default_rng(2026)
    tv = torch.tensor(0, dtype=torch.long, device=device)
    t0 = time.time()
    for step in range(steps):
        # 随机连续窗（window 步）支持 ramp 项；块对角批图
        t0i = rng.integers(1, n_split - window - 1)
        idx = np.arange(t0i, t0i + window)
        x = torch.tensor(P[idx] / RATED_KW, device=device)
        y = torch.tensor(P[idx + 1] / RATED_KW, device=device)
        feat = torch.stack([x,
                            torch.tensor((WS[idx] - ws_m) / ws_s, device=device
                                         ).reshape(-1, 1).expand(-1, N_TURB),
                            torch.tensor((T2[idx] - t2_m) / t2_s, device=device
                                         ).reshape(-1, 1).expand(-1, N_TURB)], dim=-1)
        ei_b, ea_b, pe_b = batch_graph(ei, ea, window, pe, device)
        opt.zero_grad()
        delta = model(feat.reshape(-1, 3), ei_b, ea_b, tv,
                      pe=pe_b).reshape(window, N_TURB)
        y_hat = (x + delta).clamp(0.0, 1.0)
        lams = sched(step)
        loss = ((y_hat - y) ** 2).mean() \
            + lams["bal"] * cl.power_balance(y_hat, y.sum(-1), with_losses=False) \
            + lams["ramp"] * cl.ramp(y_hat, ramp_max=0.3) \
            + lams["energy"] * cl.energy(y_hat, y.sum(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"[train] step {step:4d} loss={float(loss):.5f} "
                  f"λ={ {k: round(v, 3) for k, v in lams.items()} } ({time.time()-t0:.0f}s)",
                  flush=True)

    # eval 窗口推理（后 20%，一步预测，块对角批 256）
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(n_split, len(df), 256):
            rows = np.arange(s, min(s + 256, len(df)))
            x0 = torch.tensor(P[rows - 1] / RATED_KW, device=device)   # (C,N)
            feat = torch.stack([
                x0,
                torch.tensor((WS[rows] - ws_m) / ws_s, device=device
                             ).reshape(-1, 1).expand(-1, N_TURB),
                torch.tensor((T2[rows] - t2_m) / t2_s, device=device
                             ).reshape(-1, 1).expand(-1, N_TURB)], dim=-1)
            C = len(rows)
            ei_b, ea_b, pe_b = batch_graph(ei, ea, C, pe, device)
            delta = model(feat.reshape(-1, 3), ei_b, ea_b, tv,
                          pe=pe_b).reshape(C, N_TURB)
            outs.append(((x0 + delta).clamp(0, 1) * RATED_KW).cpu().numpy())
    info = {"train_rows": n_split, "steps": steps,
            "lambda": {"bal": 2.0, "ramp": 0.5, "energy": 2.0, "warmup": steps // 3}}
    return np.concatenate(outs, axis=0), info


def build_pf() -> DCPowerFlow:
    g = network_graph(N_TURB, n_feeders=N_FEEDER, s_max_edge=S_MAX_EDGE,
                      s_max_trunk=S_MAX_TRUNK)
    return DCPowerFlow(g["edge_index"], g["b"], n_nodes=N_TURB + 1, slack=g["poi"]), g


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026,
                    help="随机 seed（仅作用于 M2 残差训练；M0/M1/投影/守卫确定性）")
    ap.add_argument("--out", default="A4_mechanism_ablation",
                    help="结果文件名主干（多 seed 时按 seed 区分落盘）")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    # 模型与图都极小（6 节点/6 支路），CPU 全程一致设备即可，避免跨设备搬运
    device = "cpu"
    RESULTS.mkdir(exist_ok=True)

    pf, gpf = build_pf()
    s_max = gpf["s_max"]
    gnn = chain_feeder_graph(N_TURB, n_feeders=N_FEEDER)
    ei, ea = gnn["edge_index"], gnn["edge_attr"]

    print("[data ] 加载 kelmarsh 2020 …", flush=True)
    df = load_farm_matrix()
    P = df[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy(np.float32)
    n_split = int(len(P) * (1 - EVAL_FRAC))
    p_meas_eval = P[n_split:]                                          # (Te,6)
    print(f"[data ] {len(P)} 行全机组完整（eval {len(p_meas_eval)}），device={device}",
          flush=True)

    rows = []

    def record(name, mech, p_hat, kcl_log10, extra=None):
        m = eval_metrics(p_hat, p_meas_eval, pf, s_max, with_loss_model=(name != "M0"))
        m.update({"config": name, "mechanisms": mech, "kcl_log10": kcl_log10,
                  "seed": args.seed})
        m.update(extra or {})
        rows.append(m)
        print(f"[{name:3s}] {mech:24s} NMAE={m['nmae_farm']:.4f} "
              f"kcl_log10={kcl_log10:+.1f} viol={m['thermal_viol_rate']:.4f}", flush=True)

    # ---- M0: persistence + 比例分流（纯数据驱动）
    p_pers = P[n_split - 1:-1]                                         # 一步持续型预测
    f0, src, dst = baseline_flows(pf, torch.tensor(p_pers), ei, ea)
    kcl0 = kcl_residual_log10(pf, torch.tensor(p_pers), f0, src, dst)
    record("M0", "base(persistence)", p_pers, kcl0, {"guard_attempts": 0})

    # ---- M1: + 架构级（PF 流；注入不变）
    ph1 = torch.tensor(p_pers)
    _, f1 = pf(ph1)
    pinj1 = pf.injections_from_flows(f1, drop_slack=True)
    kcl1 = kcl_residual_log10(pf, ph1, f1, pf.src, pf.dst)
    record("M1", "+arch(dc-pf)", p_pers, kcl1, {"guard_attempts": 0})
    _ = pinj1

    # ---- M2: + 损失级（STGNN 残差 + 守恒损失）
    p_gnn, info = train_residual_gnn(df, args.steps, device)
    ph2 = torch.tensor(p_gnn)
    _, f2 = pf(ph2)
    kcl2 = kcl_residual_log10(pf, ph2, f2, pf.src, pf.dst)
    record("M2", "+arch+loss", p_gnn, kcl2, {"guard_attempts": 0, **info})

    # ---- M3: + 投影级
    proj = FeasibleManifoldProjector(pf, s_max, rated=RATED_KW)
    p_proj = proj.project(ph2).numpy()
    record("M3", "+arch+loss+proj", p_proj, kcl2,
           {"guard_attempts": 1, "max_viol_before_proj_kw": proj.violation(ph2)})

    # ---- M4: + 符号级（guard 校验 + 自动重推理）
    proj_tight = FeasibleManifoldProjector(pf, s_max * 0.98, rated=RATED_KW)
    guard = PhysicsGuard(pf, s_max, rated=RATED_KW, tol_thermal=1e-3, max_retries=2)
    y_raw = ph2

    def infer(level: int) -> torch.Tensor:
        return (proj if level == 0 else proj_tight).project(y_raw)

    p_guard, rep = guard.run(infer)
    ph4 = torch.tensor(p_guard)
    _, f4 = pf(ph4)
    kcl4 = kcl_residual_log10(pf, ph4, f4, pf.src, pf.dst)
    record("M4", "+arch+loss+proj+sym", p_guard.numpy(), kcl4,
           {"guard_attempts": rep.attempts, "guard_feasible": int(rep.feasible),
            "reasons_first": ";".join(rep.reasons_first) or "none"})

    # ---- 落盘
    rdf = pd.DataFrame(rows)
    rdf.to_csv(RESULTS / f"{args.out}.csv", index=False, encoding="utf-8-sig")
    kcl_gain = rows[0]["kcl_log10"] - rows[-1]["kcl_log10"]
    viol0, viol4 = rows[0]["thermal_viol_rate"], rows[-1]["thermal_viol_rate"]
    lines = [
        "# A4 物理四机制逐层叠加消融（Kelmarsh 2020）", "",
        f"骨干=persistence（A1 权重阻塞的零样本数据驱动基线，四机制与骨干解耦）｜"
        f"eval=2020 后 20%（{len(p_meas_eval)} 行）｜"
        f"训练 steps={args.steps}｜PF 图：{N_TURB} 机 2 馈线 + POI，"
        f"s_max={S_MAX_EDGE:.0f}/{S_MAX_TRUNK:.0f} kW", "",
        "| 配置 | 机制 | NMAE | RMSE | kcl_log10 | 热稳违反率 | POI平衡(kW) | 能量漂移(kWh) | guard重推 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['mechanisms']} | {r['nmae_farm']:.4f} | "
            f"{r['rmse_farm']:.0f} | {r['kcl_log10']:+.1f} | {r['thermal_viol_rate']:.4f} | "
            f"{r['poi_balance_kw']:.1f} | {r['energy_drift_kwh']:.0f} | "
            f"{r.get('guard_attempts', 0)} |")
    lines += ["", "## 验收对照（执行计划 A4）", "",
              f"- KCL 残差：M0 {rows[0]['kcl_log10']:+.1f} → M4 {rows[-1]['kcl_log10']:+.1f} "
              f"（提升 {kcl_gain:.1f} 个数量级，验收线 ≥1）",
              f"- 热稳违反率：M0 {viol0:.4f} → M4 {viol4:.4f}（验收：趋 0）",
              f"- NMAE：M0 {rows[0]['nmae_farm']:.4f} → M2(损失级) {rows[2]['nmae_farm']:.4f} "
              f"→ M4 {rows[-1]['nmae_farm']:.4f}"]
    (RESULTS / f"{args.out}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[done ] -> {RESULTS / f'{args.out}.csv'}", flush=True)


if __name__ == "__main__":
    main()
