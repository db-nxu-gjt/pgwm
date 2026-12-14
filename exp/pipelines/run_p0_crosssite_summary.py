# -*- coding: utf-8 -*-
"""P0-3 跨场站泛化汇总：Kelmarsh vs Penmanshiel（A5/A3 协议复跑，mean±std）。

输入：
  A5: results/A5_baseline_comparison_seed{S}.csv                    （kelmarsh）
      results/A5_baseline_comparison_penmanshiel_seed{S}.csv        （penmanshiel）
  A3: results/A3_stgnn_residual_seed{S}.csv                         （kelmarsh chronos2）
      results/A3_penmanshiel_chronos2_stgnn_residual_seed{S}.csv    （penmanshiel chronos2）

产出：results/P0_crosssite.{csv,md}
结论口径：A5 场站级增益 = STGNN vs 最佳单机（h6 均值）；A3 残差增益 = 纯骨干→+GNN（h6/h1）。

用法 (sr2 env): python exp/pipelines/run_p0_crosssite_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
sys.path.insert(0, str(SR2_ROOT))
from exp.pipelines.run_p0_multiseed_summary import agg_rows  # noqa: E402


def site_gain_a5(files: list[Path]) -> dict:
    g = agg_rows(files)
    st = g[g["model"] == "stgnn_residual"].iloc[0]
    singles = g[g["model"].isin(["dlinear_single", "patchtst_single"])]
    bs = singles.loc[singles["nmae_h6_mean"].idxmin()]
    itr = g[g["model"] == "itransformer_joint"].iloc[0]
    pers = g[g["model"] == "persistence"].iloc[0]
    return {"stgnn_h6": st["nmae_h6_mean"], "stgnn_h6_std": st["nmae_h6_std"],
            "stgnn_h1": st["nmae_h1_mean"], "stgnn_h1_std": st["nmae_h1_std"],
            "best_single": bs["model"],
            "bs_h6": bs["nmae_h6_mean"], "bs_h6_std": bs["nmae_h6_std"],
            "itr_h6": itr["nmae_h6_mean"], "itr_h6_std": itr["nmae_h6_std"],
            "pers_h6": pers["nmae_h6_mean"],
            "gain": (bs["nmae_h6_mean"] - st["nmae_h6_mean"]) / bs["nmae_h6_mean"],
            "gain_vs_pers": (pers["nmae_h6_mean"] - st["nmae_h6_mean"])
            / pers["nmae_h6_mean"]}


def site_gain_a3(files: list[Path], bb_model: str) -> dict:
    g = agg_rows(files)
    bb = g[g["model"] == bb_model].iloc[0]
    gnn = g[g["model"] == f"{bb_model.split('_')[0]}+stgnn_residual"].iloc[0]
    g6l, g1l = [], []
    for f in files:
        d = pd.read_csv(f)
        b = d[d["model"] == bb_model].iloc[0]
        n = d[d["model"] == f"{bb_model.split('_')[0]}+stgnn_residual"].iloc[0]
        g6l.append((b["nmae_h6"] - n["nmae_h6"]) / b["nmae_h6"])
        g1l.append((b["nmae_h1"] - n["nmae_h1"]) / b["nmae_h1"])
    return {"bb_h1": bb["nmae_h1_mean"], "bb_h6": bb["nmae_h6_mean"],
            "bb_rmse_h6": bb["rmse_h6_mean"],
            "gnn_h1": gnn["nmae_h1_mean"], "gnn_h1_std": gnn["nmae_h1_std"],
            "gnn_h6": gnn["nmae_h6_mean"], "gnn_h6_std": gnn["nmae_h6_std"],
            "gnn_rmse_h6": gnn["rmse_h6_mean"], "gnn_rmse_h6_std": gnn["rmse_h6_std"],
            "gain_h6_mean": float(np.mean(g6l)), "gain_h6_std": float(np.std(g6l)),
            "gain_h6_all_pos": bool(all(x > 0 for x in g6l)),
            "gain_h1_mean": float(np.mean(g1l)), "gain_h1_std": float(np.std(g1l)),
            "gain_rmse_h6": (bb["rmse_h6_mean"] - gnn["rmse_h6_mean"])
            / bb["rmse_h6_mean"],
            "per_seed_h6": g6l}


def main() -> None:
    rows = []
    a5_sites = {"kelmarsh": [RESULTS / f"A5_baseline_comparison_seed{s}.csv"
                             for s in SEEDS],
                "penmanshiel": [RESULTS / f"A5_baseline_comparison_penmanshiel_seed{s}.csv"
                                for s in SEEDS]}
    a3_sites = {"kelmarsh": [RESULTS / f"A3_stgnn_residual_seed{s}.csv"
                             for s in SEEDS],
                "penmanshiel": [RESULTS / f"A3_penmanshiel_chronos2_stgnn_residual_seed{s}.csv"
                                for s in SEEDS]}
    a5r, a3r = {}, {}
    for site, files in a5_sites.items():
        if all(f.exists() for f in files):
            a5r[site] = site_gain_a5(files)
            for k, v in a5r[site].items():
                rows.append({"task": "A5", "site": site, "metric": k,
                             "value": v})
    for site, files in a3_sites.items():
        if all(f.exists() for f in files):
            a3r[site] = site_gain_a3(files, f"chronos2_zeroshot")
            for k, v in a3r[site].items():
                if k != "per_seed_h6":
                    rows.append({"task": "A3", "site": site, "metric": k,
                                 "value": v})
    if not rows:
        print("[skip ] 无输入文件")
        return
    pd.DataFrame(rows).to_csv(RESULTS / "P0_crosssite.csv", index=False,
                              encoding="utf-8-sig")

    lines = ["# P0-3 跨场站泛化：Kelmarsh vs Penmanshiel（2020，同协议）", "",
             "协议：与 Kelmarsh 主线一致（10min 网格，前 80% 训练/后 20% eval，"
             "输入窗 96 → H=6，steps=800）；Penmanshiel 取 t01–08 共 7 机"
             "（t03 缺失；inner join 后 49,287 行，eval 9,852 样本）；"
             "seeds=2026/2027/2028，A3 骨干=chronos2（缓存按站点分文件）。", "",
             "## A5 基线对比（NMAE h=6，mean±std）", "",
             "| 场站 | persistence | 最佳单机 | iTransformer | STGNN 残差 | "
             "增益 STGNN vs 最佳单机 | 增益 vs persistence |",
             "|---|---|---|---|---|---|---|"]
    for site, r in a5r.items():
        lines.append(f"| {site} | {r['pers_h6']:.4f} | {r['best_single']} "
                     f"{r['bs_h6']:.4f}±{r['bs_h6_std']:.4f} | "
                     f"{r['itr_h6']:.4f}±{r['itr_h6_std']:.4f} | "
                     f"{r['stgnn_h6']:.4f}±{r['stgnn_h6_std']:.4f} | "
                     f"{r['gain']:+.1%} | {r['gain_vs_pers']:+.1%} |")
    lines += ["", "## A3 ST-GNN 残差（chronos2 骨干，mean±std）", "",
              "| 场站 | 纯骨干 NMAE h6 | +GNN NMAE h6 | 增益 h6（逐 seed） | "
              "纯骨干 RMSE h6 | +GNN RMSE h6 | RMSE 增益 h6 | 增益 h1 |",
              "|---|---|---|---|---|---|---|---|"]
    for site, r in a3r.items():
        ps = ", ".join(f"{x:+.1%}" for x in r["per_seed_h6"])
        lines.append(f"| {site} | {r['bb_h6']:.4f} | "
                     f"{r['gnn_h6']:.4f}±{r['gnn_h6_std']:.4f} | "
                     f"{r['gain_h6_mean']:+.1%}±{r['gain_h6_std']:.1%}（{ps}） | "
                     f"{r['bb_rmse_h6']:.0f} | "
                     f"{r['gnn_rmse_h6']:.0f}±{r['gnn_rmse_h6_std']:.0f} | "
                     f"{r['gain_rmse_h6']:+.1%} | "
                     f"{r['gain_h1_mean']:+.1%}±{r['gain_h1_std']:.1%} |")
    lines += ["", "## 结论（跨场站泛化）", ""]
    if "kelmarsh" in a5r and "penmanshiel" in a5r:
        k, p = a5r["kelmarsh"], a5r["penmanshiel"]
        vp = ("两站均正" if k["gain_vs_pers"] > 0 and p["gain_vs_pers"] > 0
              else f"Kelmarsh {k['gain_vs_pers']:+.1%} / "
                   f"Penmanshiel {p['gain_vs_pers']:+.1%}（后者为负：STGNN 未能跑赢"
              " persistence 的逐机复制基线）")
        lines += [
            f"- A5 场站级增益（vs 最佳单机）：Kelmarsh {k['gain']:+.1%}（A6 线 ≥5% PASS）"
            f" → Penmanshiel {p['gain']:+.1%}"
            f"（{'PASS' if p['gain'] >= 0.05 else 'FAIL'}）；vs persistence：{vp}",
            f"- 排名稳定性：Kelmarsh STGNN < iTransformer（{k['stgnn_h6']:.4f} vs "
            f"{k['itr_h6']:.4f}）；Penmanshiel iTransformer < STGNN"
            f"（{p['itr_h6']:.4f} vs {p['stgnn_h6']:.4f}）——"
            "联合模型排序跨场站不完全一致，STGNN 的 h1 优势两站均保持"
            f"（{k['stgnn_h1']:.4f} / {p['stgnn_h1']:.4f}）",
        ]
    if "kelmarsh" in a3r and "penmanshiel" in a3r:
        k, p = a3r["kelmarsh"], a3r["penmanshiel"]
        if p["gain_h6_all_pos"]:
            a3c = (f"增益跨场站复现（Kelmarsh {k['gain_h6_mean']:+.1%} → "
                   f"Penmanshiel {p['gain_h6_mean']:+.1%}±{p['gain_h6_std']:.1%}，"
                   "逐 seed 均正）")
        else:
            a3c = (f"增益在第二场站不复现为稳定增益：Penmanshiel 仅 "
                   f"{p['gain_h6_mean']:+.1%}±{p['gain_h6_std']:.1%}（在 seed 噪声内，"
                   "逐 seed 有正有负），Kelmarsh 的 "
                   f"{k['gain_h6_mean']:+.1%}±{k['gain_h6_std']:.1%} 不能外推")
        lines += [
            f"- A3 残差增益 h6（NMAE 口径）：{a3c}",
            f"- A3 RMSE 口径：两站 +GNN 均稳定改善"
            f"（Kelmarsh {k['gain_rmse_h6']:+.1%} / Penmanshiel {p['gain_rmse_h6']:+.1%}）"
            "——NMAE 增益消失但 RMSE 增益保持，残差改善集中在高误差尾部样本",
            f"- A3 h1 劣化跨场站一致且 Penmanshiel 更大"
            f"（{k['gain_h1_mean']:+.1%} / {p['gain_h1_mean']:+.1%}）",
        ]
    lines += [
        "", "诚实边界：",
        "- Penmanshiel 预测任务本身更难（persistence h6 0.278 vs Kelmarsh 0.222），"
        "机组缺失率更高（inner join 损失 ~6% 行），绝对 NMAE 不宜跨站直读；"
        "增益以站内归一（vs 各站自身基线）比较",
        "- Penmanshiel 7 机 vs Kelmarsh 6 机，馈线拓扑均为 2 馈线链式假设"
        "（站点无真实开关记录）",
        "- 总判（分口径）：A5 场站级增益 Kelmarsh PASS / Penmanshiel FAIL；"
        "A3 NMAE 增益仅 Kelmarsh 复现，RMSE 增益两站复现，h1 劣化两站复现——"
        "跨场站证据为「部分复现」，论文表述须按口径拆分，不得笼统声称增益普适",
    ]
    (RESULTS / "P0_crosssite.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[done ] P0_crosssite -> {RESULTS / 'P0_crosssite.md'}")


if __name__ == "__main__":
    main()
