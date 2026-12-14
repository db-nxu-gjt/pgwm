# -*- coding: utf-8 -*-
"""P0-1（B4 部分）TSA 四分类多 seed 汇总：mean±std。

输入：results/B4_tsa_fourclass_seed{2026,2027,2028}.csv
产出：results/B4_tsa_multiseed.{csv,md}

口径：--seed 同时作用分层划分与训练初始化（覆盖数据/模型两层随机性，
与 A3/A5 的「数据固定协议 seed」口径不同，此处 B4 无昂贵骨干缓存故全链路重采）；
seed2027 = 原单 run 协议 seed，用于复现校验。macro-F1 主口径 + present-only
口径（pf39 振荡类 0 例）均报。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
METRICS = ["acc", "macro_f1", "macro_f1_present", "macro_ovr_auc",
           "binary_auc", "ece15"]


def main() -> None:
    files = [RESULTS / f"B4_tsa_fourclass_seed{s}.csv" for s in SEEDS]
    frames = []
    for f in files:
        if not f.exists():
            print(f"[skip ] 缺 {f.name}")
            return
        frames.append(pd.read_csv(f).drop(columns=["per_class_f1"]))
    df = pd.concat(frames, ignore_index=True)

    rows = []
    for (ds, model), g in df.groupby(["dataset", "model"], sort=True):
        r = {"dataset": ds, "model": model}
        for c in METRICS:
            r[c + "_mean"] = float(g[c].mean())
            r[c + "_std"] = float(g[c].std(ddof=0))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "B4_tsa_multiseed.csv", index=False,
               encoding="utf-8-sig")

    lines = ["# B4 TSA 四分类多 seed（seeds=2026/2027/2028）", "",
             "协议：与单 run 一致（观测窗→故障后 1.0s/0.6s，分层 70/15/15，"
             "TSA4Head+focal 主 / 加权CE / logreg_summary / binlogreg_prior）；"
             "seed 同时作用分层划分与训练初始化（数据/模型两层随机性，"
             "与 A3/A5 固定数据子采样的口径不同：B4 无骨干缓存成本，全链路重采）；"
             "seed2027=原单 run 协议 seed。", "",
             "## macro-F1（主口径，mean±std）", "",
             "| 数据集 | 模型 | macro_F1 | macro_F1(present) | acc | OvR-AUC |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        def c(col, fmt="{:.3f}"):
            return f"{fmt.format(r[col + '_mean'])}±{r[col + '_std']:.3f}"
        lines.append(f"| {r['dataset']} | {r['model']} | {c('macro_f1')} | "
                     f"{c('macro_f1_present')} | {c('acc')} | "
                     f"{c('macro_ovr_auc')} |")

    # 主模型 vs 轻量基线逐 seed 配对比较（同 seed 同划分，配对公平）
    lines += ["", "## 逐 seed 配对比较（tsa4_focal − logreg_summary，macro_F1）", ""]
    for ds in df.dataset.unique():
        diffs = []
        for f, s in zip(files, SEEDS):
            d = pd.read_csv(f)
            a = d[(d.dataset == ds) & (d.model == "tsa4_focal")]["macro_f1"].iloc[0]
            b = d[(d.dataset == ds) & (d.model == "logreg_summary")]["macro_f1"].iloc[0]
            diffs.append(a - b)
        pos = sum(1 for x in diffs if x > 0)
        lines.append(f"- {ds}: {[f'{x:+.3f}' for x in diffs]}，"
                     f"focal 优 {pos}/3 seed（mean {sum(diffs)/len(diffs):+.3f}）")

    lines += ["", "诚实边界：",
              "- 本表 seed 覆盖划分层随机性，数字与单 run 版（固定 seed 2027 划分）"
              "不完全可比；结论以 mean±std 与逐 seed 方向为准",
              "- pf39 振荡类 0 例、ieee118 振荡类占比极低：present-only 口径"
              "（macro_f1_present）同步给出，与单 run 一致",
              "- L2RPN 级联四分类仍 data-blocked，未纳入"]
    (RESULTS / "B4_tsa_multiseed.md").write_text("\n".join(lines),
                                                 encoding="utf-8")
    print(f"[done ] -> {RESULTS / 'B4_tsa_multiseed.md'}")


if __name__ == "__main__":
    main()
