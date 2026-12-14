# -*- coding: utf-8 -*-
"""阶段 A A2：SR1 湖仓视图 -> 训练样本物化。

产出（SR2/data/stageA/）:
  kelmarsh/kelmarsh_t{1..6}.parquet       10min 全周期核心通道（30 通道对齐）
  penmanshiel/penmanshiel_t{01..15}.parquet（无 03）
  care_event_labels.parquet               CARE 45 异常 + 50 正常区间标注（95 条）
  stageA_stats.csv / stageA_stats.md      样本统计卡（机组数/时长/缺失率/最大缺口）

列名重建依据见 scada_clean.py 模块 docstring（SR1 表头朴素拆分 → 位置对齐重建）。
用法 (sr2 env):
    python exp/pipelines/build_stageA_samples.py [--farm kelmarsh|penmanshiel|all] [--force]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.lakehouse_reader import LakehouseReader  # noqa: E402
from exp.pipelines.scada_clean import CORE_CHANNELS, core_positions  # noqa: E402

OUT_DIR = SR2_ROOT / "data" / "stageA"
GRID_FREQ = "10min"

TURBINES = {
    "kelmarsh": [str(i) for i in range(1, 7)],
    "penmanshiel": [f"{i:02d}" for i in range(1, 16) if i != 3],
}


def _read_clean(lh: LakehouseReader, ident: str) -> pd.DataFrame:
    """列裁剪 + 位置重命名读取一张年表（内存友好，1min 表也只载 ~30 列）。"""
    names = lh.schema_names(ident)
    positions, pos2snake, _ = core_positions(names)
    df = lh.read_positional(ident, positions)
    df = df.rename(columns=pos2snake)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    for c in df.columns:
        if c != "timestamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    # 分辨率归一：更细于 10min 的年表（penmanshiel 2021+ 存在 1min）均值聚合
    dt = df["timestamp"].diff().median()
    if pd.notna(dt) and dt < pd.Timedelta(GRID_FREQ):
        df = (df.set_index("timestamp")
                .resample(GRID_FREQ).mean()
                .dropna(how="all").reset_index())
    return df


def build_turbine(lh: LakehouseReader, farm: str, tid: str) -> tuple[pd.DataFrame, dict]:
    """单机组全部年表 -> 列裁剪读取 -> 合并 -> 10min 全周期重索引。返回 (df, stats)。"""
    tabs = lh.scada_tables(farm, turbine=tid)
    parts = []
    t0 = time.time()
    for t in tabs:
        parts.append(_read_clean(lh, t))
        print(f"    {t.split('turbine_data_')[-1]}: {len(parts[-1])} rows", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)

    # 10min 规则网格重索引
    df["timestamp"] = df["timestamp"].dt.floor(GRID_FREQ)
    df = df.drop_duplicates(subset="timestamp").set_index("timestamp")
    full_grid = pd.date_range(df.index.min(), df.index.max(), freq=GRID_FREQ, name="timestamp")
    df = df.reindex(full_grid)
    # 核心通道严格对齐（缺通道补 NaN）
    for c in CORE_CHANNELS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[CORE_CHANNELS]

    miss = df.isna().mean()
    # 最大连续缺口（小时）
    gap_max_h, gap_years = _max_gap_hours(df["power_kw"])

    stats = {
        "farm": farm, "turbine": tid, "n_year_tables": len(tabs),
        "t_start": str(df.index.min()), "t_end": str(df.index.max()),
        "days": round((df.index.max() - df.index.min()).total_seconds() / 86400, 1),
        "n_grid": len(df),
        "missing_rate_overall": round(float(df[CORE_CHANNELS].isna().mean().mean()), 4),
        "max_gap_h": gap_max_h,
        "gap_years": gap_years,
        "power_kw_missing": round(float(miss["power_kw"]), 4),
        "wind_speed_ms_missing": round(float(miss["wind_speed_ms"]), 4),
        "n_channels_50pct": int((miss < 0.5).sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return df.reset_index(), stats


def _max_gap_hours(series: pd.Series) -> tuple[float, list[int]]:
    """目标列连续缺失段的最大长度（小时）与各年缺失占比。"""
    ok = series.notna().values
    if ok.all():
        return 0.0, []
    runs, cur = [], 0
    for v in ok:
        cur = 0 if v else cur + 1
        runs.append(cur)
    years = pd.Series(series.index.year).groupby(series.index.year).size()
    gy = []
    for y in years.index:
        mask = series.index.year == y
        gy.append(round(float(series[mask].isna().mean()), 3))
    return round(max(runs) / 6.0, 1), gy  # 6 x 10min = 1h


def materialize_care_labels(lh: LakehouseReader) -> pd.DataFrame:
    """CARE 三风场 event_info 合并（95 条）—— G2 门标注集。"""
    lab = lh.care_labels()
    lab.columns = [re.sub(r"[^0-9a-zA-Z]+", "_", str(c)).strip("_").lower()
                   for c in lab.columns]
    return lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default="all", choices=["kelmarsh", "penmanshiel", "all"])
    ap.add_argument("--force", action="store_true", help="重写已存在的 parquet")
    args = ap.parse_args()

    lh = LakehouseReader()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    farms = list(TURBINES) if args.farm == "all" else [args.farm]

    all_stats = []
    for farm in farms:
        fdir = OUT_DIR / farm
        fdir.mkdir(exist_ok=True)
        for tid in TURBINES[farm]:
            out_pq = fdir / f"{farm}_t{tid}.parquet"
            if out_pq.exists() and not args.force:
                print(f"[skip] {out_pq.name} 已存在（--force 重写）", flush=True)
                meta = json.loads(out_pq.with_suffix(".json").read_text(encoding="utf-8"))
                all_stats.append(meta)
                continue
            print(f"[build] {farm} t{tid} ...", flush=True)
            df, stats = build_turbine(lh, farm, tid)
            df.to_parquet(out_pq, compression="zstd", index=False)
            out_pq.with_suffix(".json").write_text(
                json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
            all_stats.append(stats)
            print(f"[done ] {out_pq.name}: {stats['n_grid']} rows, "
                  f"{stats['days']}d, miss={stats['missing_rate_overall']}, "
                  f"gap_max={stats['max_gap_h']}h ({stats['elapsed_s']}s)", flush=True)

    care_pq = OUT_DIR / "care_event_labels.parquet"
    if not care_pq.exists():
        lab = materialize_care_labels(lh)
        lab.to_parquet(care_pq, compression="zstd", index=False)
        print(f"[care ] {len(lab)} event labels -> {care_pq.name}", flush=True)

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(OUT_DIR / "stageA_stats.csv", index=False, encoding="utf-8-sig")
    lines = ["# 阶段 A 样本统计卡", "",
             f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}　|　网格：{GRID_FREQ}　|　"
             f"通道：{len(CORE_CHANNELS)} 核心通道对齐", "",
             "| 场站 | 机组 | 周期 | 网格行数 | 总缺失率 | power 缺失 | 最大缺口(h) |",
             "|---|---|---|---|---|---|---|"]
    for s in all_stats:
        lines.append(
            f"| {s['farm']} | t{s['turbine']} | {s['t_start'][:10]} → {s['t_end'][:10]} "
            f"({s['days']}d) | {s['n_grid']} | {s['missing_rate_overall']} | "
            f"{s['power_kw_missing']} | {s['max_gap_h']} |")
    (OUT_DIR / "stageA_stats.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[stats] {len(all_stats)} 机组 -> {OUT_DIR / 'stageA_stats.md'}", flush=True)


if __name__ == "__main__":
    main()
