# -*- coding: utf-8 -*-
"""B1 拓扑条件化多 seed 汇总（2026-11-10）。

读 results/B1_grid2op_topology_cond_seed{2026,2027,2028}.csv，
按环境聚合 mean±std，逐 seed 判定三项验收（收敛/平滑/条件化生效），
与原单 run 对比。产出 results/B1_multiseed.{csv,md}。
用法 (sr2 env): python exp/pipelines/run_p0_b1_multiseed_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
METRICS = ["nmae_persistence", "nmae_model", "improvement_pct",
           "switch_nmae_ratio", "output_amplification", "version_spread"]


def main() -> None:
    frames = []
    for s in SEEDS:
        f = RESULTS / f"B1_grid2op_topology_cond_seed{s}.csv"
        if not f.exists():
            sys.exit(f"缺少 {f}")
        df = pd.read_csv(f)
        df["seed"] = s
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df.to_csv(RESULTS / "B1_multiseed.csv", index=False, encoding="utf-8-sig")

    lines = ["# B1 拓扑条件化多 seed（seeds=2026/2027/2028，全链路重采）", "",
             "seed 贯通三层随机性：轨迹采集（action 随机化→拓扑版本分布）、"
             "模型初始化与批采样、早停验证划分。原实现 model init 与 LapPE "
             "flip 未播种（单 run 不可复现），本次顺带修复。", "",
             "| 环境 | NMAE persistence | NMAE model | 提升 | 切换步比 | 放大系数 | 版本离散度 |",
             "|---|---|---|---|---|---|---|"]
    envs = list(df.env.unique())
    for env in envs:
        g = df[df.env == env]
        row = [env]
        for c in METRICS:
            row.append(f"{g[c].mean():.4f}±{g[c].std(ddof=0):.4f}"
                       if c != "switch_nmae_ratio"
                       else f"{g[c].mean():.3f}±{g[c].std(ddof=0):.3f}")
        lines.append("| " + " | ".join(row) + " |")

    # 三项验收逐 seed
    lines += ["", "## 三项验收逐 seed", ""]
    ok = {"conv": [], "smooth": [], "effect": []}
    for s in SEEDS:
        g = df[df.seed == s]
        ok["conv"].append(bool((g.nmae_model < g.nmae_persistence).all()))
        ok["smooth"].append(bool(
            (g.output_amplification <= 2.0).all()))
        ok["effect"].append(bool((g.version_spread > 0).all()))
        lines.append(f"- seed {s}: 收敛 "
                     f"{'PASS' if ok['conv'][-1] else 'FAIL'} / 平滑 "
                     f"{'PASS' if ok['smooth'][-1] else 'FAIL'} / 条件化 "
                     f"{'PASS' if ok['effect'][-1] else 'FAIL'}")
    all_ok = all(all(v) for v in ok.values())
    lines += ["", f"**总判：{'PASS' if all_ok else 'FAIL'}**（三 seed 全部通过三项验收）"]
    (RESULTS / "B1_multiseed.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[done ] -> {RESULTS / 'B1_multiseed.md'}  总判={'PASS' if all_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
