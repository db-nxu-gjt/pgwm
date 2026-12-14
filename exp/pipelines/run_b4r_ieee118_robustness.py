# -*- coding: utf-8 -*-
"""B4-robustness：ieee118 负结果的假设驱动改进消融（2026-11-10）。

背景：多 seed 显示 ieee118 上 tsa4_focal (0.585±0.051) 劣于 logreg_summary
(0.612±0.022)，方差大。本脚本预注册三个假设逐一检验（全部结果如实落盘，
不按结果挑选）：
  H1 summary 注入：TSA4Head 拼接 LR 同款掩码汇总特征 [B,3C]（train 段
     z-score），序列头只学增量——最强假设，LR 已证明该特征有效；
  H2 双重加权消融：focal γ=2 + 逆频率权重叠加可能过度 → focal-only（无权重）；
  H3 多初始化集成：3 init 概率平均，压方差。
变体：focal（基线复现）/ focal_summary / focal_noweight / focal_ens3 /
focal_summary_ens3，各 3 seed（seed 同时作用划分与初始化，与 B4 多 seed 口径一致）。

产出：results/B4_ieee118_robustness.{csv,md}
用法 (sr2 env): python exp/pipelines/run_b4r_ieee118_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))
RESULTS = SR2_ROOT / "results"
SEEDS = [2026, 2027, 2028]
EPOCHS, BATCH, PATIENCE = 30, 256, 5

from exp.pgwm.tsa.model import (TSA4Head, class_weight_from_counts,  # noqa: E402
                                focal_loss, macro_f1)
from exp.pipelines.run_b4_tsa import (merged_caches, stratified_split,  # noqa: E402
                                      normalize, summary_feats, eval_model)


def train_variant(Xtr, mtr, ytr, Xva, mva, yva, n_ch, seed,
                  use_summary=False, use_weight=True):
    """train_torch 的消融改造版：可选 summary 分支 / 关闭类权重。"""
    torch.manual_seed(seed)
    model = TSA4Head(n_ch, summary_dim=(Xtr.shape[2] * 3) if use_summary else 0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    w = class_weight_from_counts(np.bincount(ytr, minlength=4)) \
        if use_weight else None
    if use_summary:
        Ftr = summary_feats(Xtr, mtr).astype(np.float32)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        Ftr = ((Ftr - mu) / sd).clip(-10, 10)
        Fva = ((summary_feats(Xva, mva).astype(np.float32) - mu) / sd) \
            .clip(-10, 10)
        tFtr, tFva = torch.from_numpy(Ftr), torch.from_numpy(Fva)
        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(Xtr), torch.from_numpy(mtr.astype(np.float32)),
            tFtr, torch.from_numpy(ytr))

        def fwd(x, m, f):
            return model(x, m, f)
    else:
        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(Xtr), torch.from_numpy(mtr.astype(np.float32)),
            torch.zeros(len(Xtr)), torch.from_numpy(ytr))

        def fwd(x, m, f):
            return model(x, m)

    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True)
    best_f1, best_state, bad = -1.0, None, 0
    for _ep in range(EPOCHS):
        model.train()
        for xb, mb, fb, yb in dl:
            opt.zero_grad()
            logits = fwd(xb, mb, fb)
            loss = focal_loss(logits, yb, gamma=2.0, weight=w)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if use_summary:
                va = model(torch.from_numpy(Xva),
                           torch.from_numpy(mva.astype(np.float32)), tFva)
            else:
                va = model(torch.from_numpy(Xva),
                           torch.from_numpy(mva.astype(np.float32)))
        f1 = macro_f1(yva, va.argmax(1).numpy(), present_only=True)
        if f1 > best_f1 + 1e-4:
            best_f1, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_variant(model, X, m, use_summary=False, mu=None, sd=None):
    model.eval()
    with torch.no_grad():
        s = None
        if use_summary:
            F = summary_feats(X, m).astype(np.float32)
            F = ((F - mu) / sd).clip(-10, 10)
            s = torch.from_numpy(F)
        logits = model(torch.from_numpy(X.astype(np.float32)),
                       torch.from_numpy(m.astype(np.float32)), s)
        return torch.softmax(logits, dim=1).numpy()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    caches = merged_caches()
    X, mask = caches["ieee118"]["X"], caches["ieee118"]["mask"]
    y4 = caches["ieee118"]["y4"].astype(int)
    y2 = caches["ieee118"]["y2"].astype(int)
    n_ch = X.shape[2]

    variants = {
        "focal": dict(use_summary=False, use_weight=True, ens=1),
        "focal_summary": dict(use_summary=True, use_weight=True, ens=1),
        "focal_noweight": dict(use_summary=False, use_weight=False, ens=1),
        "focal_ens3": dict(use_summary=False, use_weight=True, ens=3),
        "focal_summary_ens3": dict(use_summary=True, use_weight=True, ens=3),
    }
    rows = []
    for seed in SEEDS:
        itr, iva, ite = stratified_split(y4, seed)
        (Xtr, Xva, Xte), _mu, _sd = normalize(
            [(X[itr], mask[itr]), (X[iva], mask[iva]), (X[ite], mask[ite])])
        mtr, mva, mte = mask[itr], mask[iva], mask[ite]
        ytr, yva, yte, y2te = y4[itr], y4[iva], y4[ite], y2[ite]
        print(f"[seed {seed}] tr/va/te={len(itr)}/{len(iva)}/{len(ite)}",
              flush=True)
        for name, cfg in variants.items():
            probs = None
            for k in range(cfg["ens"]):
                mdl = train_variant(Xtr, mtr, ytr, Xva, mva, yva, n_ch,
                                    seed + 100 * k,
                                    use_summary=cfg["use_summary"],
                                    use_weight=cfg["use_weight"])
                mu = sd = None
                if cfg["use_summary"]:
                    Ftr = summary_feats(Xtr, mtr).astype(np.float32)
                    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
                p = predict_variant(mdl, Xte, mte, cfg["use_summary"], mu, sd)
                probs = p if probs is None else probs + p
            probs /= cfg["ens"]
            row = eval_model(name, yte, y2te, probs, probs.argmax(1))
            row["seed"] = seed
            rows.append(row)
            print(f"  [{name:20s}] macro_F1={row['macro_f1']:.3f} "
                  f"present={row['macro_f1_present']:.3f} "
                  f"auc={row['macro_ovr_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "B4_ieee118_robustness.csv", index=False,
              encoding="utf-8-sig")

    # mean±std 汇总 + 与 logreg/focal 基线配对
    base = pd.read_csv(RESULTS / "B4_tsa_multiseed.csv")
    lr = base[(base.dataset == "ieee118") & (base.model == "logreg_summary")]
    lr_m = float(lr["macro_f1_mean"].iloc[0])
    lines = ["# B4-robustness：ieee118 负结果改进消融（3 seed）", "",
             f"基线：tsa4_focal 0.585±0.051 / logreg_summary {lr_m:.3f}±0.022"
             "（B4_tsa_multiseed）。变体协议与主管线一致"
             "（分层 70/15/15，早停 val present-F1，Adam 1e-3）。", "",
             "| 变体 | macro_F1 | macro_F1(present) | acc | OvR-AUC | ECE15 |",
             "|---|---|---|---|---|---|"]
    agg = {}
    for name in variants:
        g = df[df.model == name]
        agg[name] = {c: (float(g[c].mean()), float(g[c].std(ddof=0)))
                     for c in ["macro_f1", "macro_f1_present", "acc",
                               "macro_ovr_auc", "ece15"]}
        a = agg[name]
        lines.append(f"| {name} | {a['macro_f1'][0]:.3f}±{a['macro_f1'][1]:.3f} |"
                     f" {a['macro_f1_present'][0]:.3f}±{a['macro_f1_present'][1]:.3f} |"
                     f" {a['acc'][0]:.3f}±{a['acc'][1]:.3f} |"
                     f" {a['macro_ovr_auc'][0]:.3f}±{a['macro_ovr_auc'][1]:.3f} |"
                     f" {a['ece15'][0]:.3f} |")
    lines += ["", "## 假设检验结论", ""]
    fm = agg["focal"]["macro_f1"][0]
    h1 = agg["focal_summary"]["macro_f1"][0]
    h2 = agg["focal_noweight"]["macro_f1"][0]
    h3 = agg["focal_ens3"]["macro_f1"][0]
    best = max(agg, key=lambda k: agg[k]["macro_f1"][0])
    lines += [
        f"- H1 summary 注入：{fm:.3f} → {h1:.3f}"
        f"（{'成立' if h1 > fm else '不成立'}；vs logreg {lr_m:.3f}："
        f"{'反超' if h1 > lr_m else '未反超'}）",
        f"- H2 去掉逆频率权重（focal-only）：{fm:.3f} → {h2:.3f}"
        f"（{'成立' if h2 > fm else '不成立'}）",
        f"- H3 三初始化集成：{fm:.3f} → {h3:.3f}"
        f"（{'成立' if h3 > fm else '不成立'}；std "
        f"{agg['focal']['macro_f1'][1]:.3f} → "
        f"{agg['focal_ens3']['macro_f1'][1]:.3f}）",
        f"- 最优组合 {best}：{agg[best]['macro_f1'][0]:.3f}"
        f"±{agg[best]['macro_f1'][1]:.3f}（vs logreg {lr_m:.3f}："
        f"{'反超' if agg[best]['macro_f1'][0] > lr_m else '仍未反超'}）",
        "", "诚实边界：本消融仅针对 ieee118 已识别负结果，变体选择先于结果"
        "注册（H1/H2/H3）；pf39/ieee39 不重跑——其单 run 与多 seed 结论已达标，"
        "避免选择性汇报；若采用改进变体，论文须同时报告原 focal 基线与本表全部"
        "变体。",
    ]
    (RESULTS / "B4_ieee118_robustness.md").write_text("\n".join(lines),
                                                      encoding="utf-8")
    print(f"[done ] -> {RESULTS / 'B4_ieee118_robustness.md'}")


if __name__ == "__main__":
    main()
