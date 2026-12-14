# -*- coding: utf-8 -*-
"""A6/M10: 导出 PGWM v1 单机—场站级模型权重与模型卡。

交付物（执行计划 A6）：单机—场站级模型权重 = A5 最优场站联合模型
（STGNN 残差，persistence 骨干 + KirchhoffMP + 守恒损失，6 步 rollout 训练）。

产出（results/pgwm_v1/）：
  stgnn_v1_state_dict.pt   权重（含归一化统计量与图结构常量）
  config.json              架构/训练/数据协议/eval 指标/复现命令

用法 (sr2 env): python exp/pipelines/export_pgwm_v1.py [--steps 800]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.run_a4_ablation import load_farm_matrix
from exp.pipelines.run_a5_baselines import (EVAL_FRAC, HORIZON, N_FEEDER,
                                            N_TURB, SEQ_LEN, make_dataset,
                                            score, train_stgnn_rollout)

OUT = SR2_ROOT / "results" / "pgwm_v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    args = ap.parse_args()
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    print("[v1   ] 训练 PGWM v1（STGNN 残差，rollout 6 步）…", flush=True)
    df = load_farm_matrix()
    t0 = time.time()
    ph, info, model = train_stgnn_rollout(df, args.steps, device)
    print(f"[v1   ] 训练完成（{time.time()-t0:.0f}s），评估 …", flush=True)

    # eval 指标（与 A5 同协议：p_meas 由 load_farm_matrix 行序重建）
    P = df[[f"p{i}" for i in range(1, N_TURB + 1)]].to_numpy("float32")
    n_split = int(len(P) * (1 - EVAL_FRAC))
    ts_eval = make_dataset(P, None, n_split, "eval")
    p_meas = np.stack([P[ts_eval + h] for h in range(1, HORIZON + 1)], axis=-1)
    m = score(ph, p_meas)

    # 归一化统计量（与 train_stgnn_rollout 内部公式一致，推理时必需）
    WS = df["era5_wind_speed_ms"].to_numpy("float32")
    T2 = df["era5_t2m_c"].to_numpy("float32")
    norm = {"ws_mean": float(WS[:n_split].mean()),
            "ws_std": float(WS[:n_split].std() + 1e-6),
            "t2_mean": float(T2[:n_split].mean()),
            "t2_std": float(T2[:n_split].std() + 1e-6)}

    torch.save({"state_dict": model.state_dict(),
                "norm": norm,
                "graph": {"n_turb": N_TURB, "n_feeders": N_FEEDER,
                          "n_versions": 8, "pe_dim": 3}},
               OUT / "stgnn_v1_state_dict.pt")
    cfg = {
        "model": "STGNNResidual(persistence backbone + KirchhoffMP residual)",
        "backbone": "persistence（A1 基础模型权重阻塞的替身，就位后同管线替换）",
        "arch": {"node_feat_dim": 3, "hidden_dim": 32, "n_layers": 2,
                 "pe_dim": 3, "n_versions": 8, "out_dim": 1,
                 "zero_init_residual": True},
        "physics": {"lambda": {"bal": 2.0, "ramp": 0.5, "energy": 2.0},
                    "warmup": "steps//3", "r_per_b": 2.5e-6,
                    "s_max_kw": {"edge": 4000.0, "trunk": 12000.0}},
        "data": {"farm": "kelmarsh", "year": 2020, "n_turb": N_TURB,
                 "dt": "10min", "rows": int(len(df)),
                 "eval_frac": EVAL_FRAC, "eval_samples": int(len(ts_eval))},
        "forecast": {"seq_len": SEQ_LEN, "horizon": HORIZON,
                     "mode": "autoregressive rollout"},
        "train": {"steps": args.steps, "batch_window": 16, "lr": 3e-4,
                  "seed": 2026, "device": device},
        "eval_metrics": m,
        "baseline_ref": "results/A5_baseline_comparison.csv",
        "reproduce": "python exp/pipelines/export_pgwm_v1.py --steps 800",
    }
    (OUT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False,
                                                indent=2), encoding="utf-8")
    print(f"[v1   ] eval NMAE h1={m['nmae_h1']:.4f} h6={m['nmae_h6']:.4f} "
          f"RMSE h1={m['rmse_h1']:.0f} h6={m['rmse_h6']:.0f}")
    print(f"[done ] -> {OUT / 'stgnn_v1_state_dict.pt'}", flush=True)


if __name__ == "__main__":
    main()
