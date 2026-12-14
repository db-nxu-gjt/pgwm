# -*- coding: utf-8 -*-
"""B2 尺度 II 仿真池合并管线（执行计划 §3-B2）。

把四个来源的暂态稳定（TSA）仿真场景合并为统一 schema 的仿真池：
    1. ieee39_sim     : PLSA IEEE39_Sim_2400.pkl   (ANDES, seed 2026, 2,400 计划)
    2. ieee118_sim    : PLSA IEEE118_Sim_1200.pkl  (ANDES, 5.4GB, 经 .pathref 原位引用)
    3. ieee39_sim_ext : SR2 B2 补生成 IEEE39_Sim_sr2_6500_seed2027.pkl
                        （PLSA §4.1 同协议，seed 2027——NE39 特征版实际仅 3,120
                        仿真而非计划口径 9,360，缺口由同协议补生成补齐）
    4. ne39           : NE39-Open 特征版 3,120×354 (MATLAB/Simulink)
    5. pf39           : PF-39 12,852×60×50 (DIgSILENT PowerFactory)

统一口径（SR2）：
    * 标签 **1 = 失稳/失效, 0 = 稳定/存活**；PF-39 原始 1=稳定 → 显式翻转；
    * 每行一个仿真场景，波形数据不复制，data_ref 指向原文件 + 索引；
    * 不可用场景（pflow_fail/error）不入池，仅计入 summary。

产出：
    data/manifests/sim_pool.csv            # 仿真池清单（统一 schema）
    results/B2_pool_summary.csv            # 池构成统计
    results/B2_schema_alignment.{csv,md}   # 跨数据集特征/标签口径统一表

用法：
    python exp/pipelines/run_b2_sim_pool.py            # 全量（含 5.4GB 118 加载）
    python exp/pipelines/run_b2_sim_pool.py --no-118   # 快速模式（跳过 118，供冒烟）
"""
from __future__ import annotations

import os

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.plsa_loader import (  # noqa: E402
    PLSA_DIR, resolve_ieee118, sim_label)

SIM_POOL_CSV = SR2_ROOT / "data" / "manifests" / "sim_pool.csv"
RESULTS_DIR = SR2_ROOT / "results"

EXT_PKL = PLSA_DIR / "ieee39_sim" / "IEEE39_Sim_sr2_6500_seed2027.pkl"
EXT_SEED = 2027
# IEEE118 扩样 pkl（~31GB 原位引用，不复制；路径用环境变量 PLSA_118EXT 覆盖，
# 数据获取方式见 data/README.md）
EXT118_PKL = Path(os.environ.get(
    "PLSA_118EXT", PLSA_DIR / "ieee118_sim" / "IEEE118_Sim_sr2_6500_seed2028.pkl"))
EXT118_SEED = 2028
# dataset -> 生成 seed（清单口径统一，避免硬编码分支）
DS_SEED = {
    "ieee39_sim": 2026,
    "ieee39_sim_ext": EXT_SEED,
    "ieee118_sim": 2026,
    "ieee118_sim_ext": EXT118_SEED,
}

# 统一 schema 列（顺序即 CSV 列序）
SCHEMA_COLS = [
    "pool_id", "dataset", "cid", "n_bus", "n_gen", "simulator", "seed",
    "load_scale", "inertia_scale", "fault_bus", "fault_time_s", "fault_dur_s",
    "trip_line", "label", "spread_deg", "t_end_s", "n_timesteps",
    "n_features", "data_ref",
]

PF39_UNSTABLE_KNOWN = 0.4195  # description.txt: 5,392/12,852 失稳（翻转后 1=失稳）
NE39_UNSTABLE_KNOWN = 601 / 3120


# ------------------------------------------------------------------ ANDES 系
def _andes_row(dataset: str, cid, plan: tuple, result: tuple,
               n_bus: int, n_gen: int, data_ref: str) -> dict | None:
    """(plan, result) -> 统一行；不可用（pflow_fail/error）返回 None。"""
    label, spread = sim_label(result)
    if label is None:
        return None
    _, status, payload = result
    t_end = float(payload[0][-1]) if isinstance(payload, tuple) else np.nan
    # plan = (case_type, cid, load_scale, m_scale, fault_bus, tf, dur, trip_line)
    return {
        "pool_id": f"{dataset}:{cid}",
        "dataset": dataset,
        "cid": int(cid),
        "n_bus": n_bus, "n_gen": n_gen,
        "simulator": "andes-2.0.0",
        "seed": DS_SEED[dataset],
        "load_scale": float(plan[2]),
        "inertia_scale": float(plan[3]),
        "fault_bus": int(plan[4]),
        "fault_time_s": float(plan[5]),
        "fault_dur_s": float(plan[6]),
        "trip_line": "" if plan[7] is None else str(plan[7]),
        "label": int(label),
        "spread_deg": spread,
        "t_end_s": t_end,
        "n_timesteps": int(len(payload[0])) if isinstance(payload, tuple) else 0,
        "n_features": 3 * n_gen,  # delta/omega/Pe × n_gen
        "data_ref": f"{data_ref}#results[{cid}]",
    }


def rows_ieee39_sim(path: Path, dataset: str) -> list[dict]:
    """本地 ANDES 39 节点 pkl（IEEE39_Sim_2400 或 sr2 补生成文件）。"""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    plans = {p[1]: p for p in payload["plans"]}
    n_gen = 10  # IEEE39 New England 10 机
    ref = str(path)
    rows = []
    for cid, res in payload["results"].items():
        r = _andes_row(dataset, cid, plans[cid], res, 39, n_gen, ref)
        if r is not None:
            rows.append(r)
    return rows


def rows_ieee118_sim(path: Path | None = None,
                     dataset: str = "ieee118_sim") -> list[dict]:
    """IEEE118 ANDES pkl 原位加载（只取标签与参数，不复制波形）。

    path=None 为原集 IEEE118_Sim_1200.pkl（.pathref 引用）；
    扩样集（SR2 B2 同协议 seed2028）经 EXT118_PKL 传入，dataset=ieee118_sim_ext。
    """
    if path is None:
        path = resolve_ieee118()
    with open(path, "rb") as f:
        payload = pickle.load(f)
    plans = {p[1]: p for p in payload["plans"]}
    n_gen = 54  # case118 + 54 GENROU
    ref = str(path)
    rows = []
    for cid, res in payload["results"].items():
        r = _andes_row(dataset, cid, plans[cid], res, 118, n_gen, ref)
        if r is not None:
            rows.append(r)
    return rows


# ------------------------------------------------------------------- NE39
def rows_ne39() -> list[dict]:
    """NE39-Open 特征版：1=失稳（与 SR2 一致，无需翻转）。"""
    npz = PLSA_DIR / "processed" / "ne39_features.npz"
    with np.load(npz, allow_pickle=True) as z:
        y = z["y"]
    assert abs(y.mean() - NE39_UNSTABLE_KNOWN) < 0.01, \
        f"NE39 标签口径异常: mean(y)={y.mean():.4f}（应 {NE39_UNSTABLE_KNOWN:.4f}, 1=失稳）"
    ref = str(npz)
    rows = []
    for i, lab in enumerate(y):
        rows.append({
            "pool_id": f"ne39:{i}", "dataset": "ne39", "cid": i,
            "n_bus": 39, "n_gen": 10, "simulator": "matlab-simulink",
            "seed": np.nan,
            "load_scale": np.nan, "inertia_scale": np.nan,
            "fault_bus": np.nan, "fault_time_s": np.nan,
            "fault_dur_s": np.nan, "trip_line": "",
            "label": int(lab), "spread_deg": np.nan, "t_end_s": np.nan,
            "n_timesteps": 1, "n_features": 354,
            "data_ref": f"{ref}#X[{i}]",
        })
    return rows


# ------------------------------------------------------------------- PF-39
def pf39_labels() -> tuple[np.ndarray, bool]:
    """PF-39 标签（确保 SR2 口径 1=失稳）。

    processed/pf39.npz 的 y 按 manifest 记录已翻转；此处按已知失稳率
    41.95% 做语义断言，若发现仍为原始口径（1=稳定，均值≈0.58）则翻转。
    返回 (y_sr2, flip_applied)。
    """
    with np.load(PLSA_DIR / "processed" / "pf39.npz", allow_pickle=True) as z:
        y = np.asarray(z["y"]).astype(int)
    flip = False
    if abs(y.mean() - PF39_UNSTABLE_KNOWN) > 0.02:  # 原始口径 1=稳定
        y = 1 - y
        flip = True
    assert abs(y.mean() - PF39_UNSTABLE_KNOWN) <= 0.02, \
        f"PF-39 标签口径无法对齐: mean={y.mean():.4f}"
    return y, flip


def rows_pf39() -> tuple[list[dict], bool]:
    y, flip = pf39_labels()
    npz = PLSA_DIR / "processed" / "pf39.npz"
    ref = str(npz)
    rows = []
    for i, lab in enumerate(y):
        rows.append({
            "pool_id": f"pf39:{i}", "dataset": "pf39", "cid": i,
            "n_bus": 39, "n_gen": 10, "simulator": "digsilent-powerfactory",
            "seed": np.nan,
            "load_scale": np.nan, "inertia_scale": np.nan,
            "fault_bus": np.nan, "fault_time_s": np.nan,
            "fault_dur_s": np.nan, "trip_line": "",
            "label": int(lab), "spread_deg": np.nan, "t_end_s": np.nan,
            "n_timesteps": 60, "n_features": 50,
            "data_ref": f"{ref}#X[{i}]",
        })
    return rows, flip


# ------------------------------------------------------------------- 汇总
def build_pool(include_118: bool = True) -> tuple[pd.DataFrame, dict]:
    parts = []
    for path, ds in ((PLSA_DIR / "ieee39_sim" / "IEEE39_Sim_2400.pkl", "ieee39_sim"),):
        parts.append(pd.DataFrame(rows_ieee39_sim(path, ds)))
    if EXT_PKL.exists():
        parts.append(pd.DataFrame(rows_ieee39_sim(EXT_PKL, "ieee39_sim_ext")))
    else:
        print(f"[warn] 补生成文件不存在，跳过: {EXT_PKL}")
    if include_118:
        print("加载 IEEE118_Sim_1200.pkl (5.4GB, 原位引用) ...", flush=True)
        parts.append(pd.DataFrame(rows_ieee118_sim()))
        if EXT118_PKL.exists():
            print(f"加载 ieee118 扩样集 ({EXT118_PKL.name}) ...", flush=True)
            parts.append(pd.DataFrame(rows_ieee118_sim(EXT118_PKL, "ieee118_sim_ext")))
        else:
            print(f"[warn] ieee118 扩样文件不存在，跳过: {EXT118_PKL}")
    parts.append(pd.DataFrame(rows_ne39()))
    pf_rows, pf_flip = rows_pf39()
    parts.append(pd.DataFrame(pf_rows))

    pool = pd.concat(parts, ignore_index=True)[SCHEMA_COLS]
    pool = pool.sort_values(["dataset", "cid"]).reset_index(drop=True)

    # ---- 池构成统计
    per_ds = pool.groupby("dataset").agg(
        n=("pool_id", "size"),
        unstable=("label", "sum"),
        unstable_pct=("label", "mean"),
    ).reset_index()
    per_ds["unstable_pct"] = per_ds["unstable_pct"].round(4)
    summary = {
        "total_usable": int(len(pool)),
        "total_unstable": int(pool["label"].sum()),
        "per_dataset": per_ds,
        "pf39_flip_applied": pf_flip,
    }

    # ---- 口径统一表
    meta = {
        "ieee39_sim": ("ANDES 2.0.0 GENROU", 39, 10, 301, 30, "1=失稳（原生）", False,
                       "负荷85-125%/惯量0.5-1.0/故障0.06-0.9s/70%N-1, seed2026"),
        "ieee39_sim_ext": ("ANDES 2.0.0 GENROU", 39, 10, 301, 30, "1=失稳（原生）", False,
                           f"SR2 B2 同协议补生成 seed{EXT_SEED}（补 NE39 迁移缺口）"),
        "ieee118_sim": ("ANDES 2.0.0 GENROU+IEEEX1", 118, 54, 301, 162, "1=失稳（原生）", False,
                        "同协议; 5.4GB 经 .pathref 原位引用"),
        "ieee118_sim_ext": ("ANDES 2.0.0 GENROU+IEEEX1", 118, 54, 301, 162, "1=失稳（原生）", False,
                            f"SR2 B2 同协议扩样 seed{EXT118_SEED}（扩样消融：小样本→6.5k）"),
        "ne39": ("MATLAB/Simulink", 39, 10, 1, 354, "1=失稳（原生）", False,
                 "特征版实际 3,120 仿真（计划口径 9,360 为原集, 迁移文件仅 1/3）"),
        "pf39": ("DIgSILENT PowerFactory", 39, 10, 60, 50, "1=稳定 → 翻转", True,
                 "0.1-0.3s 故障×7 沿线位置×负荷80-120%; 清除后 0.6s@100Hz"),
    }
    align_rows = []
    for ds, g in pool.groupby("dataset"):
        sim, nb, ng, nt, nf, raw, flip, note = meta[ds]
        align_rows.append({
            "dataset": ds, "simulator": sim, "n_bus": nb, "n_gen": ng,
            "n_usable": len(g), "unstable_pct": round(float(g["label"].mean()), 4),
            "timesteps": nt, "n_features": nf,
            "label_raw": raw, "label_sr2": "1=失稳, 0=稳定",
            "flip_applied": flip, "notes": note,
        })
    align = pd.DataFrame(align_rows)
    return pool, {"summary": summary, "align": align}


def write_outputs(pool: pd.DataFrame, summary: dict, align: pd.DataFrame) -> None:
    SIM_POOL_CSV.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(SIM_POOL_CSV, index=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary["per_dataset"].to_csv(RESULTS_DIR / "B2_pool_summary.csv", index=False)
    align.to_csv(RESULTS_DIR / "B2_schema_alignment.csv", index=False)
    lines = [
        "# B2 跨数据集特征/标签口径统一表（尺度 II 仿真池）\n",
        f"统一标签口径：**1 = 失稳/失效, 0 = 稳定/存活**（SR2）；池规模 "
        f"**{summary['total_usable']:,}** 可用仿真（验收线 ≥25,000）。\n",
        align.to_markdown(index=False), "\n",
        "## 池构成\n", summary["per_dataset"].to_markdown(index=False), "\n",
        f"- PF-39 翻转是否在本管线触发：{summary['pf39_flip_applied']}"
        "（processed/pf39.npz 已在 WP0 翻转，此处为语义断言兜底）；",
        "- NE39 计划口径 9,360 vs 实际 3,120：缺口由 ieee39_sim_ext（同协议 seed2027）补齐；",
        "- 波形数据不复制：data_ref 指向原 pkl/npz + 索引；IEEE118 经 .pathref 原位引用。",
    ]
    (RESULTS_DIR / "B2_schema_alignment.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-118", action="store_true", help="跳过 5.4GB ieee118 加载（冒烟用）")
    args = ap.parse_args()
    pool, aux = build_pool(include_118=not args.no_118)
    write_outputs(pool, aux["summary"], aux["align"])
    print(aux["summary"]["per_dataset"].to_string(index=False))
    print(f"\nTOTAL usable = {aux['summary']['total_usable']:,}  "
          f"(unstable {aux['summary']['total_unstable']:,}, "
          f"{aux['summary']['total_unstable'] / len(pool):.1%})")
    print(f"PF-39 flip triggered in B2 pipeline: {aux['summary']['pf39_flip_applied']}")
    print(f"→ {SIM_POOL_CSV}")


if __name__ == "__main__":
    main()
