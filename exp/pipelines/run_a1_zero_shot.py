# -*- coding: utf-8 -*-
"""A1 零样本骨干评测（GIFT-Eval 电力相关通道）——执行计划 §3-A1。

Run (sr2 env, cwd=SR2 根):
  python exp/pipelines/run_a1_zero_shot.py                       # 全部数据集×全部骨干
  python exp/pipelines/run_a1_zero_shot.py --backbones timesfm25 chronos2
  python exp/pipelines/run_a1_zero_shot --datasets electricity_hourly --rolls 1

产出：
  results/A1_backbone_gifteval.csv   逐 数据集×horizon×骨干 明细
  results/A1_backbone_selection.md   选型报告（1 主 1 备 + 推理速度/显存）

协议要点（写入报告，诚实口径）：
- 骨干：timesfm25 / chronos2（已就位）；tirex 权重在库但 xLSTM 内核不可得 →
  记录 unavailable；sundial/moirai2 权重不可得 → optional；
- 内部参照基线：persistence / seasonal_naive；
- 统一 context=2048、尾部 3 滚动窗、点预测口径 NMAE/RMSE/MASE/sMAPE；
- 排名聚合：对每个 (dataset, horizon) 计算 relative NMAE（骨干 NMAE / 该组最优），
  骨干总分 = 各组 relative NMAE 均值（越小越好）。
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from exp.pgwm.zeroshot import BACKBONES, load_dataset_series, rolling_windows
from exp.pgwm.zeroshot.gifteval import dataset_season
from exp.pgwm.zeroshot.metrics import mase, nmae, rmse, smape

SR2_ROOT = Path(__file__).resolve().parents[2]
RESULTS = SR2_ROOT / "results"

# A1 电力相关通道（GIFT-Eval 能源域，ModelScope 镜像布局 <ds>_<FREQ>）
# + 每通道 horizon 集（GIFT-Eval short/medium 精神，整点含 720 长程）
POWER_DATASETS: dict[str, list[int]] = {
    "electricity_H": [24, 168, 720],
    "electricity_15T": [96, 336],
    "solar_H": [24, 168],
    "solar_10T": [144, 336],
    "ett1_H": [24, 168, 720],
    "ett2_H": [24, 168, 720],
}
N_ROLLS = 3
MAX_SERIES = 200  # 通道序列数上限（>200 的大通道取前 200，确定性切片）


def eval_backbone_dataset(adapter, name: str, horizons: list[int], rolls: int) -> list[dict]:
    """对单数据集评测单骨干，返回逐 horizon 记录。"""
    series = load_dataset_series(name)
    if len(series) > MAX_SERIES:
        series = series[:MAX_SERIES]
    season = dataset_season(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []

    for H in horizons:
        ctx_all, truth_all = [], []
        for y in series:
            for ctx, tr in rolling_windows(y, H, rolls):
                ctx_all.append(ctx)
                truth_all.append(tr)
        if not ctx_all:
            rows.append({"dataset": name, "horizon": H, "n_windows": 0,
                         "nmae": np.nan, "rmse": np.nan, "mase": np.nan,
                         "smape": np.nan, "infer_s": np.nan, "vram_mb": np.nan})
            continue

        # VRAM 计量重置
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # 批量推理（骨干内部自行分批）
        t0 = time.perf_counter()
        preds = []
        B = 256
        for i in range(0, len(ctx_all), B):
            preds.append(adapter.forecast(ctx_all[i:i + B], H))
        dt = time.perf_counter() - t0
        preds = np.concatenate(preds, axis=0)

        truth = np.stack(truth_all)                     # (N, H)
        nmae_v = nmae(truth, preds)
        rmse_v = rmse(truth, preds)
        smape_v = smape(truth, preds)
        # MASE：逐窗 in-sample sNaive（历史 = 各窗 context）
        den = [max(1e-8, np.abs(ctx[season:] - ctx[:-season]).mean()) if len(ctx) > season else np.nan
               for ctx in ctx_all]
        mase_v = float(np.nanmean(np.abs(truth - preds).mean(axis=1) / np.asarray(den, np.float64)))

        vram = (torch.cuda.max_memory_allocated() / 2**20
                if dev == "cuda" and adapter.kind == "tsfm" else float("nan"))
        rows.append({"dataset": name, "horizon": H, "n_windows": len(ctx_all),
                     "nmae": nmae_v, "rmse": rmse_v, "mase": mase_v, "smape": smape_v,
                     "infer_s": dt, "vram_mb": vram})
        print(f"  [{adapter.name:14s}] {name} H={H:3d} N={len(ctx_all):5d} "
              f"NMAE={nmae_v:.4f} RMSE={rmse_v:.1f} MASE={mase_v:.3f} "
              f"t={dt:.1f}s VRAM={vram:.0f}MB", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="*", default=["persistence", "seasonal_naive", "timesfm25", "chronos2", "tirex"])
    ap.add_argument("--datasets", nargs="*", default=list(POWER_DATASETS))
    ap.add_argument("--rolls", type=int, default=N_ROLLS)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    all_rows: list[dict] = []

    for name in args.datasets:
        horizons = POWER_DATASETS.get(name, [24, 168])
        print(f"== dataset {name} (H={horizons}, rolls={args.rolls}) ==", flush=True)
        try:
            _ = load_dataset_series(name)
        except FileNotFoundError as e:
            print(f"  [skip-dataset] {e}", flush=True)
            continue

        for bname in args.backbones:
            cls = BACKBONES.get(bname)
            if cls is None:
                print(f"  [skip] {bname}: 计划骨干但权重不可得（optional）", flush=True)
                continue
            adapter = cls()
            ok, reason = adapter.probe()
            if not ok:
                print(f"  [skip] {bname}: {reason}", flush=True)
                continue
            try:
                rows = eval_backbone_dataset(adapter, name, horizons, args.rolls)
            except Exception as e:
                print(f"  [fail] {bname} on {name}: {type(e).__name__} {e}", flush=True)
                continue
            for r in rows:
                r["backbone"] = bname
                r["status"] = "ok"
            all_rows.extend(rows)

    if not all_rows:
        print("无任何评测记录（数据未拉取或骨干全部不可用）", flush=True)
        return

    # CSV 明细
    cols = ["dataset", "horizon", "backbone", "n_windows", "nmae", "rmse", "mase",
            "smape", "infer_s", "vram_mb", "status"]
    csv_path = RESULTS / "A1_backbone_gifteval.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: (f"{r[c]:.6f}" if isinstance(r.get(c), float) and np.isfinite(r[c]) else r.get(c, "")) for c in cols})
    print(f"[written] {csv_path}", flush=True)

    # 选型报告
    write_selection_md(all_rows, args.rolls)


def write_selection_md(rows: list[dict], rolls: int) -> None:
    """聚合排名：relative NMAE（组内最优=1）均值 + 均值 rank。"""
    import collections

    groups: dict[tuple, dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        if r.get("status") == "ok" and np.isfinite(r["nmae"]):
            groups[(r["dataset"], r["horizon"])][r["backbone"]] = r

    backbones = sorted({r["backbone"] for r in rows if r.get("status") == "ok"})
    rel = {b: [] for b in backbones}
    rank = {b: [] for b in backbones}
    for key, bb in groups.items():
        best = min(v["nmae"] for v in bb.values())
        order = sorted(bb, key=lambda b: bb[b]["nmae"])
        for i, b in enumerate(order):
            rank[b].append(i + 1)
            rel[b].append(bb[b]["nmae"] / best if best > 0 else np.nan)

    score = {b: (float(np.nanmean(rel[b])) if rel[b] else np.nan,
                 float(np.mean(rank[b])) if rank[b] else np.nan) for b in backbones}
    ranked = sorted([b for b in backbones if np.isfinite(score[b][0])], key=lambda b: score[b][0])

    lines = [
        "# A1 零样本骨干选型报告（GIFT-Eval 电力相关通道）",
        "",
        f"协议：统一 context=2048｜尾部 {rolls} 滚动窗｜点预测 NMAE/RMSE/MASE/sMAPE｜"
        f"聚合分 = 各组 relative-NMAE（组内最优=1）均值",
        "",
        "## 总排名（越小越好）",
        "",
        "| 排名 | 骨干 | relative-NMAE 均值 | 平均组内名次 |",
        "|---|---|---|---|",
    ]
    for i, b in enumerate(ranked, 1):
        lines.append(f"| {i} | {b} | {score[b][0]:.4f} | {score[b][1]:.2f} |")

    lines += ["", "## 分通道明细（NMAE）", "", "| dataset | H | " + " | ".join(ranked) + " |",
              "|---|---|" + "---|" * len(ranked)]
    for (ds, H) in sorted(groups):
        bb = groups[(ds, H)]
        lines.append(f"| {ds} | {H} | " +
                     " | ".join(f"{bb[b]['nmae']:.4f}" if b in bb else "–" for b in ranked) + " |")

    tsfm_ranked = [b for b in ranked if BACKBONES.get(b) is not None and BACKBONES[b].kind == "tsfm"]

    # 速度/显存摘要（TSFM 行；baseline 为 numpy 不计 VRAM）
    lines += ["", "## 推理速度 / 显存", "",
              "| 骨干 | 总推理耗时(s) | 峰值显存(MB) |", "|---|---|---|"]
    for b in ranked:
        rs = [r for r in rows if r["backbone"] == b and r.get("status") == "ok"]
        tot = sum(r["infer_s"] for r in rs if np.isfinite(r["infer_s"]))
        vm = [r["vram_mb"] for r in rs if np.isfinite(r["vram_mb"])]
        lines.append(f"| {b} | {tot:.1f} | {max(vm):.0f} |" if vm else f"| {b} | {tot:.1f} | – |")
    lines += ["", "- 显存为进程内峰值（含 CUDA 上下文，上界）；chronos2 单独加载实测约 1.2GB（electricity_H）"]

    lines += ["", "## 选型结论", ""]
    if len(tsfm_ranked) >= 2:
        lines += [f"- **主骨干：{tsfm_ranked[0]}；备骨干：{tsfm_ranked[1]}**（TSFM 类相对 NMAE 排名前二）"]
    elif tsfm_ranked:
        lines += [f"- 仅 {tsfm_ranked[0]} 可用（其余 TSFM 权重/依赖不可得），主骨干暂定，备骨干待权重就位后补评"]
    lines += [
        f"- 覆盖通道：{', '.join(sorted({r['dataset'] for r in rows}))}；"
        f"速度/显存见 `A1_backbone_gifteval.csv`（infer_s/vram_mb 列）",
        "- tirex：权重已落盘，但官方仅 GitHub 源发布且依赖 xLSTM CUDA 内核（Linux/triton），"
        "国内网络 + Windows 下运行时不可得 → 记录 unavailable，不参与排名",
        "- sundial / moirai2：hf-mirror 308 回退官方源（不可达）且无可用镜像 → 权重不可得，标记 optional",
        "- relative NMAE 仅在本次评测通道内排名；GIFT-Eval 官方榜单对照（全 23 数据集）"
        "因数据域差异不直接可比，如需上榜核对本报告通道值与官方榜进行人工比对",
    ]

    md_path = RESULTS / "A1_backbone_selection.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[written] {md_path}", flush=True)


if __name__ == "__main__":
    main()
