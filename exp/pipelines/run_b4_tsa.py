# -*- coding: utf-8 -*-
"""B4 TSA 四分类评测管线（执行计划 §3-B4 任务 1）。

任务：B2 仿真池波形场景逐场景机理四分类（稳定/功角/振荡/电压|发散），
PGWM TSA4Head（focal loss / 类权重）对照同管线轻量基线，报告
macro-F1、混淆矩阵、ECE 置信度校准与 B2 二分类标签一致率。

协议：
  * 数据：ieee39（ieee39_sim 2,400 + ieee39_sim_ext 6,500 同协议合并）、
    ieee118（1,200）、pf39（12,852）；NE39 单步特征无波形不参与四分类
    （views.md B2 遗留口径）。
  * 观测窗 = 故障起始 → 清除后 1.0s（ANDES）/ 清除后 0.6s 全窗（PF39），
    标签来自全波形机理规则（labels.py）——模型须从早期动态学习归类。
  * 划分：按四类分层 70/15/15，seed 2027；归一化统计仅取训练段。
  * 模型：TSA4Head+focal（主，类权重）、TSA4Head+加权CE（focal 消融）、
    summary+LogisticRegression（类均衡）、二分类LR+机理先验拆分（退化参照）。
  * 执行计划物理信息基线（PINNSim/PowerPINN/DKEPool/One-Fits-All）需各自
    环境/数据格式，本轮以同管线轻量基线对照，原版迁移列为待补项；
    L2RPN 级联四分类（任务 2）数据未获取（Zenodo 13948340），data-blocked。

产出：results/B4_tsa_fourclass.csv / B4_tsa_confusion_{ds}.csv /
     B4_class_schema.csv / B4_tsa.md
用法 (sr2 env): python exp/pipelines/run_b4_tsa.py [--rebuild]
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

from exp.pgwm.tsa.features import (  # noqa: E402
    build_andes_cache, build_pf39_cache, load_cache)
from exp.pgwm.tsa.labels import CLASS_NAMES  # noqa: E402
from exp.pgwm.tsa.model import (  # noqa: E402
    TSA4Head, class_weight_from_counts, confusion_matrix, ece_score,
    focal_loss, macro_f1, macro_ovr_auc)

RESULTS = SR2_ROOT / "results"
SEED = 2027
EPOCHS, BATCH, PATIENCE = 30, 256, 5
DATASETS = ("ieee39", "ieee118", "pf39")


# ------------------------------------------------------------- data prep
def merged_caches() -> dict[str, dict]:
    a, b = load_cache("ieee39_sim"), load_cache("ieee39_sim_ext")
    parts = {"ieee39": {k: np.concatenate([a[k], b[k]], axis=0) for k in a},
             "ieee118": load_cache("ieee118_sim"),
             "pf39": load_cache("pf39")}
    try:  # 扩样消融数据集（可选，缓存缺失时跳过）
        parts["ieee118_ext"] = load_cache("ieee118_sim_ext")
    except FileNotFoundError:
        pass
    return parts


def stratified_split(y: np.ndarray, seed: int = SEED):
    """按类分层 70/15/15，返回排序后的 (train, val, test) 索引。"""
    rng = np.random.default_rng(seed)
    idx_tr, idx_va, idx_te = [], [], []
    for c in np.unique(y):
        ci = np.flatnonzero(y == c)
        rng.shuffle(ci)
        n = len(ci)
        n_tr, n_va = int(0.7 * n), int(0.15 * n)
        idx_tr += list(ci[:n_tr]); idx_va += list(ci[n_tr:n_tr + n_va])
        idx_te += list(ci[n_tr + n_va:])
    return (np.sort(np.array(idx_tr, dtype=int)),
            np.sort(np.array(idx_va, dtype=int)),
            np.sort(np.array(idx_te, dtype=int)))


def normalize(pairs: list[tuple[np.ndarray, np.ndarray]]):
    """通道 z-score（统计仅取 pairs[0]=训练段有效步），逐窗返回归一化数组。

    归一化后有效步 clip(-10,10)，填充步置 0（填充值已由边缘复制承载）。
    返回 (X_norm list, mu, sd)。
    """
    Xtr, mtr = pairs[0]
    Xf = Xtr.astype(np.float32)
    mu = np.zeros(Xf.shape[2], np.float32)
    sd = np.ones(Xf.shape[2], np.float32)
    for c in range(Xf.shape[2]):
        v = Xf[:, :, c][mtr]
        mu[c], sd[c] = v.mean(), v.std() + 1e-6
    out = []
    for X, m in pairs:
        Xn = ((X.astype(np.float32) - mu) / sd).clip(-10, 10)
        Xn[~m] = 0.0
        out.append(Xn)
    return out, mu, sd


def summary_feats(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """掩码汇总特征：每通道 [均值, 标准差, 末有效值] → [N, 3C]。"""
    feats = []
    for xi, mi in zip(X, mask):
        v = xi[mi].astype(np.float32)
        last = v[-1] if len(v) else np.zeros(xi.shape[1], np.float32)
        feats.append(np.concatenate([v.mean(0), v.std(0) + 1e-9, last]))
    return np.stack(feats)


# ------------------------------------------------------------- training
def train_torch(Xtr, mtr, ytr, Xva, mva, yva, n_ch, loss_kind: str,
                seed: int = SEED) -> TSA4Head:
    torch.manual_seed(seed)
    model = TSA4Head(n_ch)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    w = class_weight_from_counts(np.bincount(ytr, minlength=4))
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(Xtr), torch.from_numpy(mtr.astype(np.float32)),
        torch.from_numpy(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True)
    best_f1, best_state, bad = -1.0, None, 0
    for _ep in range(EPOCHS):
        model.train()
        for xb, mb, yb in dl:
            opt.zero_grad()
            logits = model(xb, mb)
            if loss_kind == "focal":
                loss = focal_loss(logits, yb, gamma=2.0, weight=w)
            else:
                loss = torch.nn.functional.cross_entropy(logits, yb, weight=w)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va = model(torch.from_numpy(Xva),
                       torch.from_numpy(mva.astype(np.float32)))
        f1 = macro_f1(yva, va.argmax(1).numpy(), present_only=True)
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(model: TSA4Head, X: np.ndarray, m: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X.astype(np.float32)),
                       torch.from_numpy(m.astype(np.float32)))
        return torch.softmax(logits, dim=1).numpy()


def auc_binary(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata
    y = np.asarray(y, int)
    if y.min() == y.max():
        return float("nan")
    r = rankdata(np.asarray(s, float))
    n1 = int((y == 1).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


# ------------------------------------------------------------- evaluation
def eval_model(name: str, y4: np.ndarray, y2: np.ndarray,
               probs: np.ndarray, pred4: np.ndarray) -> dict:
    return {
        "model": name, "acc": float((pred4 == y4).mean()),
        "macro_f1": macro_f1(y4, pred4),
        "macro_f1_present": macro_f1(y4, pred4, present_only=True),
        "binarize_consistency": float(((pred4 != 0) == (y2 == 1)).mean()),
        "macro_ovr_auc": macro_ovr_auc(y4, probs),
        "binary_auc": auc_binary(y2, 1 - probs[:, 0]),
        "ece15": ece_score(probs, y4),
    }


def per_class_f1(y4: np.ndarray, pred4: np.ndarray) -> str:
    cm = confusion_matrix(y4, pred4)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return json.dumps([round(float(v), 3) for v in f1])


# ------------------------------------------------------------------ main
def run_dataset(name: str, cache: dict, rows_out: list,
                seed: int = SEED, cm_prefix: str = "B4_tsa") -> None:
    X, mask = cache["X"], cache["mask"]
    y4, y2 = cache["y4"].astype(int), cache["y2"].astype(int)
    itr, iva, ite = stratified_split(y4, seed)
    (Xtr, Xva, Xte), _mu, _sd = normalize(
        [(X[itr], mask[itr]), (X[iva], mask[iva]), (X[ite], mask[ite])])
    mtr, mva, mte = mask[itr], mask[iva], mask[ite]
    ytr, yva, yte, y2te = y4[itr], y4[iva], y4[ite], y2[ite]
    print(f"[{name}] n={len(y4)} tr/va/te={len(itr)}/{len(iva)}/{len(ite)} "
          f"y4 dist={np.bincount(y4, minlength=4)}", flush=True)

    models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.time()
    for mname, kind in (("tsa4_focal", "focal"), ("tsa4_cwce", "cwce")):
        mdl = train_torch(Xtr, mtr, ytr, Xva, mva, yva, X.shape[2], kind,
                          seed=seed)
        p = predict(mdl, Xte, mte)
        models[mname] = (p, p.argmax(1))
    print(f"[{name}] torch done in {time.time()-t0:.0f}s", flush=True)

    # 轻量基线：summary 特征 + 逻辑回归
    from sklearn.linear_model import LogisticRegression
    Ftr, Fte = summary_feats(X[itr], mtr), summary_feats(X[ite], mte)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced",
                            random_state=seed).fit(Ftr, ytr)
    # pf39 振荡类 0 例 → classes_ 仅 3 列，概率重映射回 4 类空间
    # （lr.predict 本就返回原类值，无需重映射）
    p = np.zeros((len(Fte), 4), dtype=np.float64)
    p[:, lr.classes_] = lr.predict_proba(Fte)
    pred_lr = lr.predict(Fte)
    models["logreg_summary"] = (p, pred_lr)
    # 退化参照：二分类 LR + 机理类先验确定性拆分
    lrb = LogisticRegression(max_iter=2000, class_weight="balanced",
                             random_state=seed).fit(Ftr, ytr != 0)
    pb = lrb.predict_proba(Fte)[:, 1]
    prior = np.bincount(ytr[ytr != 0], minlength=4)[1:4].astype(float)
    prior = prior / prior.sum()
    p4b = np.column_stack([1 - pb, pb[:, None] * prior[None, :]])
    models["binlogreg_prior"] = (p4b, p4b.argmax(1))

    for mname, (probs, pred4) in models.items():
        row = eval_model(mname, yte, y2te, probs, np.asarray(pred4))
        row["dataset"] = name
        row["per_class_f1"] = per_class_f1(yte, np.asarray(pred4))
        rows_out.append(row)

    cm = confusion_matrix(yte, models["tsa4_focal"][1])
    pd.DataFrame(cm, columns=[f"pred_c{i}" for i in range(4)],
                 index=[f"true_c{i}" for i in range(4)]).to_csv(
        RESULTS / f"{cm_prefix}_confusion_{name}.csv")


def write_schema_md(caches: dict, df: pd.DataFrame,
                    md_name: str = "B4_tsa.md") -> None:
    """类 schema 表（跨数据集 C3 语义差异如实说明）+ 结果 md。"""
    rows = []
    for ds in caches:
        y4 = caches[ds]["y4"].astype(int)
        rule = {
            "ieee39": ("label=0", "spread>180° 且摆动≤1 次越限", "摆动≥2 次越限",
                       "仿真提前发散（积分失败）"),
            "ieee118": ("label=0", "spread>180° 且摆动≤1 次越限", "摆动≥2 次越限",
                        "仿真提前发散（积分失败）"),
            # 扩样集同 §4.1 协议生成，归类规则与原集一致
            "ieee118_ext": ("label=0", "spread>180° 且摆动≤1 次越限", "摆动≥2 次越限",
                            "仿真提前发散（积分失败）"),
            "pf39": ("原生 label=0", "塌陷恢复后的角摆主导", "振荡主导（实测 0 例）",
                     "机端电压 ut<0.75 p.u. 塌陷不恢复"),
        }[ds]
        for c, nm in enumerate(CLASS_NAMES):
            n = int((y4 == c).sum())
            rows.append({"dataset": ds, "class_id": c, "class_name": nm,
                         "rule": rule[c], "n": n, "pct": round(n / len(y4), 4)})
    schema = pd.DataFrame(rows)
    schema.to_csv(RESULTS / "B4_class_schema.csv", index=False)

    main = df[df.model == "tsa4_focal"]
    lines = [
        "# B4 TSA 四分类评测（执行计划 §3-B4 任务 1）\n",
        "## 协议\n"
        "- 观测窗：故障起始→清除后 1.0s（ANDES）/ 清除后 0.6s 全窗（PF39）；"
        "标签 = 全波形机理规则（labels.py），模型从早期动态学习归类；",
        "- 划分：按四类分层 70/15/15（seed 2027）；NE39 单步特征无波形不参与；",
        "- 模型：TSA4Head+focal（主，focal γ=2 + 逆频率类权重）、TSA4Head+加权CE、"
        "logreg_summary、binlogreg_prior（退化参照）。\n",
        "## 结果（测试段）\n",
        df.drop(columns=["per_class_f1"]).to_markdown(index=False), "\n",
        "逐类 F1（tsa4_focal, 顺序 C0..C3）：",
        main[["dataset", "per_class_f1"]].to_markdown(index=False), "\n",
        "## 诚实边界\n"
        "- 四类标签为**规则定义**（规则即 ground truth），评测意义 = 模型能否从"
        "早期波形复现机理归类，非外部金标准；",
        "- pf39 振荡类实测 0 例、ieee39 振荡类占比 ~2%：类分布见 B4_class_schema.csv，"
        "macro-F1 同时给出 present-only 口径；",
        "- ANDES 波形无电压通道 → C3=发散；PF39 无状态字段 → C3=电压失稳，"
        "跨数据集 C3 语义不同（schema 表注明）；",
        "- 执行计划物理信息基线（PINNSim/PowerPINN/DKEPool/One-Fits-All）原版"
        "迁移为待补项，本轮以同管线轻量基线对照；",
        "- L2RPN 级联四分类（任务 2）：Zenodo 13948340 数据未获取，data-blocked。",
    ]
    (RESULTS / md_name).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="重建特征缓存")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="随机 seed（同时作用分层划分与训练初始化，"
                         "覆盖数据/模型两层随机性）")
    ap.add_argument("--out", default="B4_tsa_fourclass",
                    help="结果文件名主干（多 seed 时按 seed 区分落盘）")
    ap.add_argument("--datasets", default=None,
                    help="逗号分隔数据集子集（默认 ieee39,ieee118,pf39；"
                         "可选 ieee118_ext=扩样 seed2028 6,500 场景消融）")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    if args.rebuild:
        for ds in ("ieee39_sim", "ieee39_sim_ext", "ieee118_sim",
                   "ieee118_sim_ext"):
            build_andes_cache(ds)
        build_pf39_cache()

    caches = merged_caches()
    names = args.datasets.split(",") if args.datasets else list(DATASETS)
    rows_out: list[dict] = []
    for name in names:
        run_dataset(name, caches[name], rows_out, seed=args.seed,
                    cm_prefix=("B4_tsa" if args.out == "B4_tsa_fourclass"
                               else args.out))

    df = pd.DataFrame(rows_out)[
        ["dataset", "model", "acc", "macro_f1", "macro_f1_present",
         "binarize_consistency", "macro_ovr_auc", "binary_auc", "ece15",
         "per_class_f1"]]
    df.to_csv(RESULTS / f"{args.out}.csv", index=False)
    write_schema_md(caches, df, md_name=f"{args.out}.md")
    print(df.drop(columns=["per_class_f1"]).to_string(index=False))


if __name__ == "__main__":
    main()
