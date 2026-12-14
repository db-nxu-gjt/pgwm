# -*- coding: utf-8 -*-
"""P0 补充实验汇总：多 seed 置信区间 + 骨干可替换性（mean±std）。

输入（run_a3_stgnn.py / run_a5_baselines.py 的多 seed 落盘）：
  A5: results/A5_baseline_comparison_seed{2026,2027,2028}.csv
  A3: results/A3_stgnn_residual_seed{S}.csv        （chronos2，S=2026..2028）
      results/A3_timesfm25_stgnn_residual_seed{S}.csv（timesfm25，S=2026..2028）

产出：
  results/A5_multiseed.{csv,md}        各模型 3 seed mean±std
  results/A3_backbone_multiseed.{csv,md} 两骨干 × {纯骨干, +GNN}，GNN 增益跨 seed 均值±std，
                                         汇报「增益是否在 TimesFM-2.5 上复现」

用法 (sr2 env): python exp/pipelines/run_p0_multiseed_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
METRICS = ["nmae_h1", "nmae_h6", "rmse_h1", "rmse_h6", "nmae_turb_mean"]


def agg_rows(files: list[Path]) -> pd.DataFrame:
    """多 seed CSV → 按 model 聚合 mean±std（只保留全 seed 均在场的模型）。"""
    dfs = [pd.read_csv(f) for f in files]
    common = set(dfs[0]["model"])
    for d in dfs[1:]:
        common &= set(d["model"])
    rows = []
    for name in sorted(common):
        sub = [d[d["model"] == name] for d in dfs]
        r = {"model": name, "n_seeds": len(sub)}
        for m in METRICS:
            vals = []
            for s in sub:
                v = s.iloc[0][m]
                if v == "" or pd.isna(v):
                    break
                vals.append(float(v))
            if len(vals) == len(sub):
                r[f"{m}_mean"] = float(np.mean(vals))
                r[f"{m}_std"] = float(np.std(vals, ddof=0))
            else:                       # 单列口径（如 anomaly_transformer）不做跨 seed
                r[f"{m}_mean"] = np.nan
                r[f"{m}_std"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(r: dict, m: str) -> str:
    if pd.isna(r.get(f"{m}_mean")):
        return "–"
    return f"{r[f'{m}_mean']:.4f}±{r[f'{m}_std']:.4f}"


def main() -> None:
    # ---- A5 多 seed
    a5_files = [RESULTS / f"A5_baseline_comparison_seed{s}.csv" for s in SEEDS]
    if all(f.exists() for f in a5_files):
        a5 = agg_rows(a5_files)
        a5.to_csv(RESULTS / "A5_multiseed.csv", index=False,
                  encoding="utf-8-sig")
        lines = [
            "# A5 多 seed 重复（Kelmarsh 2020，P0-1）", "",
            f"seeds={SEEDS}｜协议与 A5 基线一致（steps=800，"
            f"前 80% 训练/后 20% eval，输入窗 96 → H=6）｜"
            "seed 作用于全部从头训练模型的初始化与批采样；"
            "persistence 无随机性（单值）。表中为 mean±std。", "",
            "| 模型 | 层级 | NMAE h=1 | NMAE h=6 | RMSE h=1 | RMSE h=6 | 单机均值 NMAE |",
            "|---|---|---|---|---|---|---|",
        ]
        lvl = {}
        for f in a5_files:
            d = pd.read_csv(f)
            for _, r in d.iterrows():
                lvl[r["model"]] = r["level"]
        for _, r in a5.iterrows():
            lines.append(f"| {r['model']} | {lvl.get(r['model'], '')} | "
                         f"{fmt(r, 'nmae_h1')} | {fmt(r, 'nmae_h6')} | "
                         f"{fmt(r, 'rmse_h1')} | {fmt(r, 'rmse_h6')} | "
                         f"{fmt(r, 'nmae_turb_mean')} |")
        st = a5[a5["model"] == "stgnn_residual"].iloc[0]
        best_single = a5[a5["model"].isin(["dlinear_single", "patchtst_single"])]
        bs = best_single.loc[best_single["nmae_h6_mean"].idxmin()]
        gain = (bs["nmae_h6_mean"] - st["nmae_h6_mean"]) / bs["nmae_h6_mean"]
        lines += [
            "", "## 结论", "",
            f"- 场站级增益（STGNN vs 最佳单机 {bs['model']}，均值口径）：{gain:+.1%}"
            f"（A6 决策线 ≥5%：{'PASS' if gain >= 0.05 else 'FAIL'}）",
            "- anomaly_transformer 为重构口径单列，不参与预测对比",
        ]
        (RESULTS / "A5_multiseed.md").write_text("\n".join(lines),
                                                 encoding="utf-8")
        print(f"[done ] A5_multiseed -> {RESULTS / 'A5_multiseed.csv'}")

    # ---- A3 双骨干多 seed
    groups = {
        "chronos2": [RESULTS / f"A3_stgnn_residual_seed{s}.csv" for s in SEEDS],
        "timesfm25": [RESULTS / f"A3_timesfm25_stgnn_residual_seed{s}.csv"
                      for s in SEEDS],
    }
    rows, gline = [], []
    for bb, files in groups.items():
        if not all(f.exists() for f in files):
            print(f"[skip ] {bb} 缺 {sum(not f.exists() for f in files)} 个 seed 文件")
            continue
        g = agg_rows(files)
        bb_row = g[g["model"] == f"{bb}_zeroshot"].iloc[0]
        gnn_row = g[g["model"] == f"{bb}+stgnn_residual"].iloc[0]
        gains = []
        for f in files:                       # 逐 seed 增益（用于 std）
            d = pd.read_csv(f)
            b = d[d["model"] == f"{bb}_zeroshot"].iloc[0]
            n = d[d["model"] == f"{bb}+stgnn_residual"].iloc[0]
            gains.append(((b["nmae_h6"] - n["nmae_h6"]) / b["nmae_h6"],
                          (b["nmae_h1"] - n["nmae_h1"]) / b["nmae_h1"]))
        g6 = [x[0] for x in gains]
        g1 = [x[1] for x in gains]
        rows.append({"backbone": bb, "bb_nmae_h1": bb_row["nmae_h1_mean"],
                     "bb_nmae_h6": bb_row["nmae_h6_mean"],
                     "gnn_nmae_h1_mean": gnn_row["nmae_h1_mean"],
                     "gnn_nmae_h1_std": gnn_row["nmae_h1_std"],
                     "gnn_nmae_h6_mean": gnn_row["nmae_h6_mean"],
                     "gnn_nmae_h6_std": gnn_row["nmae_h6_std"],
                     "gain_h1_mean": float(np.mean(g1)),
                     "gain_h1_std": float(np.std(g1)),
                     "gain_h6_mean": float(np.mean(g6)),
                     "gain_h6_std": float(np.std(g6)),
                     "n_seeds": len(files)})
        gline.append((bb, bb_row, gnn_row, float(np.mean(g1)),
                      float(np.std(g1)), float(np.mean(g6)), float(np.std(g6)),
                      g1, g6))
    if not rows:
        print("[skip ] 无 A3 多 seed 文件")
        return
    rdf = pd.DataFrame(rows)
    rdf.to_csv(RESULTS / "A3_backbone_multiseed.csv", index=False,
               encoding="utf-8-sig")
    lines = [
        "# A3 骨干可替换性 + 多 seed（Kelmarsh 2020，P0-1/P0-2）", "",
        f"seeds={SEEDS}（作用于拓扑增广与残差训练；数据子采样固定协议 seed 2026，"
        "骨干缓存按骨干分文件复用）｜协议同 A3：输入窗 96 → H=6，"
        "前 80% 训练/后 20% eval｜表中 NMAE/RMSE 为 mean±std。", "",
        "| 骨干 | 纯骨干 NMAE h=1 | 纯骨干 NMAE h=6 | +GNN NMAE h=1 | +GNN NMAE h=6 "
        "| +GNN RMSE h=6 | 增益 h=1 | 增益 h=6 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for bb, bb_row, gnn_row, m1, s1, m6, s6, g1l, g6l in gline:
        lines.append(f"| {bb} | {bb_row['nmae_h1_mean']:.4f} | "
                     f"{bb_row['nmae_h6_mean']:.4f} | "
                     f"{fmt(gnn_row, 'nmae_h1')} | {fmt(gnn_row, 'nmae_h6')} | "
                     f"{fmt(gnn_row, 'rmse_h6')} | "
                     f"{m1:+.1%}±{s1:.1%} | {m6:+.1%}±{s6:.1%} |")
    lines += ["", "## 结论（骨干可替换性）", ""]
    for bb, _b, _g, m1, s1, m6, s6, g1l, g6l in gline:
        pos_mean = m6 > 0
        pos_all = all(x > 0 for x in g6l)
        lines.append(f"- {bb}：h=1 {m1:+.1%}±{s1:.1%}，h=6 {m6:+.1%}±{s6:.1%}"
                     f" → GNN 残差增益{'复现' if pos_mean else '未复现'}"
                     f"（逐 seed 均为正：{'是' if pos_all else '否'}；"
                     f"h=6 逐 seed 增益 {', '.join(f'{x:+.1%}' for x in g6l)}）")
    lines.append("- 判据：增益不绑定特定骨干 ⇔ 两骨干 h=6 增益均值均为正")
    allpos = all(g[5] > 0 for g in gline)
    lines.append(f"- 总判：{'PASS' if allpos else 'FAIL'}")
    (RESULTS / "A3_backbone_multiseed.md").write_text("\n".join(lines),
                                                      encoding="utf-8")
    print(f"[done ] A3_backbone_multiseed -> "
          f"{RESULTS / 'A3_backbone_multiseed.csv'}")


if __name__ == "__main__":
    main()
