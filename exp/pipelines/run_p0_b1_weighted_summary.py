# -*- coding: utf-8 -*-
"""B1 方案 (a) 幅值加权修复汇总：三组对照（2026-11-11）。

组别（各 3 seed，seeds=2026/2027/2028，同一采集/初始化 RNG 流）：
  A. B1_mse_earlystop_seed{S}.csv        —— 早停 val MSE + loss MSE（原始）
  B. B1_grid2op_topology_cond_seed{S}.csv —— 早停 val NMAE + loss MSE（口径修正）
  C. B1_grid2op_topology_cond_wseed{S}.csv —— 早停 val NMAE + loss 幅值加权（方案 a）
输出 mean±std + 逐 seed 收敛判定 + 方案 (a) 修复判定。
产出：results/B1_weighted_fix.{csv,md}
用法 (sr2 env): python exp/pipelines/run_p0_b1_weighted_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
GROUPS = {
    "A_mse_stop": "B1_mse_earlystop_seed{s}.csv",
    "B_nmae_stop": "B1_grid2op_topology_cond_seed{s}.csv",
    "C_weighted": "B1_grid2op_topology_cond_wseed{s}.csv",
}


def main() -> None:
    frames = []
    for gname, pat in GROUPS.items():
        for s in SEEDS:
            f = RESULTS / pat.format(s=s)
            if not f.exists():
                sys.exit(f"缺少 {f}")
            df = pd.read_csv(f)
            df["seed"] = s
            df["group"] = gname
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RESULTS / "B1_weighted_fix.csv", index=False,
              encoding="utf-8-sig")

    lines = ["# B1 方案 (a) 幅值加权修复 — 三组对照（各 3 seed）", "",
             "对照链：A 原始（MSE 早停+MSE loss）→ B 口径修正（NMAE 早停"
             "+MSE loss）→ C 方案 a（NMAE 早停+幅值加权 loss，单变量）。", "",
             "| 组 | 环境 | NMAE persistence | NMAE model | 提升 | 收敛 seed 数 |",
             "|---|---|---|---|---|---|"]
    for gname in GROUPS:
        for env in df.env.unique():
            g = df[(df.group == gname) & (df.env == env)]
            ok = int((g.nmae_model < g.nmae_persistence).sum())
            lines.append(
                f"| {gname} | {env} | {g.nmae_persistence.mean():.4f}"
                f"±{g.nmae_persistence.std(ddof=0):.4f} | "
                f"{g.nmae_model.mean():.4f}±{g.nmae_model.std(ddof=0):.4f} | "
                f"{g.improvement_pct.mean():+.1f}%±"
                f"{g.improvement_pct.std(ddof=0):.1f}% | {ok}/3 |")
    lines += ["", "## 逐 seed 提升（ieee39_g2o，难度尾部版本主导环境）", ""]
    g39 = df[df.env == "ieee39_g2o"].pivot_table(
        index="seed", columns="group", values="improvement_pct")
    lines.append("| seed | A_mse_stop | B_nmae_stop | C_weighted |")
    lines.append("|---|---|---|---|")
    for s in SEEDS:
        r = g39.loc[s]
        lines.append(f"| {s} | {r['A_mse_stop']:+.1f}% | "
                     f"{r['B_nmae_stop']:+.1f}% | {r['C_weighted']:+.1f}% |")
    # 方案 (a) 判定
    c39 = df[(df.group == "C_weighted") & (df.env == "ieee39_g2o")]
    c14 = df[(df.group == "C_weighted") & (df.env == "case14_sandbox")]
    ok39 = int((c39.nmae_model < c39.nmae_persistence).sum())
    ok14 = int((c14.nmae_model < c14.nmae_persistence).sum())
    verdict = "PASS" if (ok39 == 3 and ok14 == 3) else \
        ("部分改善" if ok39 > 2 else "FAIL（未改善）")
    lines += ["", f"**方案 (a) 判定：{verdict}**——C 组 case14 收敛 {ok14}/3、"
              f"ieee39 收敛 {ok39}/3。",
              "",
              "诚实边界：幅值权重不 clamp（w_i=mean|y_i|/全局均值，预注册）；"
              "若 C 组 ieee39 提升均值明显下降（用精度换稳定），须两口径并列"
              "报告，论文主张以原始 MSE 口径为准、加权口径作为稳定性消融。"]
    (RESULTS / "B1_weighted_fix.md").write_text("\n".join(lines),
                                                encoding="utf-8")
    print(f"[done ] -> {RESULTS / 'B1_weighted_fix.md'}  方案a判定={verdict}")


if __name__ == "__main__":
    main()
