# -*- coding: utf-8 -*-
"""阶段 A A2：ERA5 协变量对齐（复用 SR1 P1 "对齐失真—精度" 结论）。

对齐协议（依据 SR1 _bench_era5_alignment 实测）：
  * 空间：uk_grid 0.25° 网格 **双线性 4 点插值** 到站址（SR1 E3: bilinear 优于
    nearest，kelmarsh r 0.930 vs 0.928 / penmanshiel 0.882 vs 0.868）；
  * 时间：ERA5 valid_time **滞后 -1h** 对齐 10min 窗口（SR1 E2 lag 扫描最优）；
  * 分辨率：hourly 协变量对 10min 样本 nearest asof（容差 30min），
    SR1 E1: hourly_mean 优于 10min_asof。

产出：
  data/stageA/era5/era5_site_hourly_2020.parquet    两站 hourly 协变量（bilinear）
  data/stageA/{farm}/{farm}_t*.parquet              追加 3 列协变量（era5_*，2020 外 NaN）
  data/stageA/era5/era5_align_stats.{json,md}       对齐质量卡（分站 corr 基准对照）

用法 (sr2 env): python exp/pipelines/build_era5_align.py [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.lakehouse_reader import LakehouseReader  # noqa: E402

OUT_DIR = SR2_ROOT / "data" / "stageA" / "era5"
LAG_H = -1  # SR1 E2: kelmarsh/penmanshiel 最优 lag = -1h
COV_COLS = ["era5_wind_speed_ms", "era5_wind_dir_deg", "era5_t2m_c"]

# SR1 P1 基准（nearest/lag0）：对齐质量对照
SR1_BENCH = {"kelmarsh": 0.928, "penmanshiel": 0.868}
SR1_BENCH_BILINEAR = {"kelmarsh": 0.930, "penmanshiel": 0.882}


def bilinear_interpolate(grid: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """ERA5 0.25° 网格双线性插值到 (lat, lon)，返回 hourly DataFrame。

    grid: [valid_time, latitude, longitude, u10, v10, t2m]（长表）。
    """
    lats = np.sort(grid["latitude"].unique())
    lons = np.sort(grid["longitude"].unique())
    lat0 = lats[lats <= lat].max() if (lats <= lat).any() else lats.min()
    lat1 = lats[lats >= lat].min() if (lats >= lat).any() else lats.max()
    lon0 = lons[lons <= lon].max() if (lons <= lon).any() else lons.min()
    lon1 = lons[lons >= lon].min() if (lons >= lon).any() else lons.max()

    def at(la, lo):
        m = (grid["latitude"] == la) & (grid["longitude"] == lo)
        g = grid.loc[m, ["valid_time", "u10", "v10", "t2m"]].set_index("valid_time").sort_index()
        return g

    g00, g01 = at(lat0, lon0), at(lat0, lon1)
    g10, g11 = at(lat1, lon0), at(lat1, lon1)
    wy = 0.0 if lat1 == lat0 else (lat - lat0) / (lat1 - lat0)
    wx = 0.0 if lon1 == lon0 else (lon - lon0) / (lon1 - lon0)
    interp = (g00 * (1 - wy) * (1 - wx) + g01 * (1 - wy) * wx +
              g10 * wy * (1 - wx) + g11 * wy * wx)
    # 合成风向风速（气象惯例：u 向东, v 向北；风向 = 来向）
    ws = np.hypot(interp["u10"], interp["v10"])
    wd = (np.degrees(np.arctan2(-interp["u10"], -interp["v10"]))) % 360.0
    out = pd.DataFrame({
        "era5_wind_speed_ms": ws.values,
        "era5_wind_dir_deg": wd.values,
        "era5_t2m_c": (interp["t2m"] - 273.15).values,
    }, index=interp.index)
    out.index.name = "valid_time"
    return out.reset_index()


def align_to_10min(df_turbine: pd.DataFrame, cov_hourly: pd.DataFrame) -> pd.DataFrame:
    """hourly 协变量 -> lag(-1h) -> asof(30min 容差) 合并到 10min 样本。"""
    cov = cov_hourly.copy()
    cov["valid_time"] = cov["valid_time"] + pd.Timedelta(hours=LAG_H)
    cov = cov.sort_values("valid_time")
    out = df_turbine.copy()
    out["_ts_sorted"] = out["timestamp"]
    merged = pd.merge_asof(out.sort_values("_ts_sorted"), cov.sort_values("valid_time"),
                           left_on="_ts_sorted", right_on="valid_time",
                           tolerance=pd.Timedelta("30min"), direction="nearest")
    return merged.drop(columns=["_ts_sorted", "valid_time"])


def align_quality(df: pd.DataFrame) -> float:
    """corr(era5_wind, scada wind_speed)。"""
    m = df["era5_wind_speed_ms"].notna() & df["wind_speed_ms"].notna()
    if m.sum() < 100:
        return float("nan")
    return float(df.loc[m, ["era5_wind_speed_ms", "wind_speed_ms"]].corr().iloc[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    lh = LakehouseReader()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. 站点表 + uk 网格 -> bilinear hourly 协变量
    sites = lh.read("era5.sites")
    t0 = time.time()
    grid = lh.read("era5.uk_grid")[["valid_time", "latitude", "longitude", "u10", "v10", "t2m"]]
    print(f"[grid ] uk_grid {len(grid)} rows ({time.time()-t0:.0f}s)", flush=True)

    cov_by_site = {}
    for _, s in sites.iterrows():
        cov = bilinear_interpolate(grid, s["latitude"], s["longitude"])
        cov_by_site[s["site_id"]] = cov
        # nearest 对照（site_wind 表）
        sw = lh.read("era5.site_wind")
        sw = sw[sw["site_id"] == s["site_id"]][["valid_time", "wind_speed"]].sort_values("valid_time")
        j = pd.merge(cov[["valid_time", "era5_wind_speed_ms"]], sw,
                     on="valid_time").dropna()
        r_bias = float(j[["era5_wind_speed_ms", "wind_speed"]].corr().iloc[0, 1])
        cov.to_parquet(OUT_DIR / f"era5_site_hourly_{s['site_id']}_2020.parquet", index=False)
        print(f"[site ] {s['site_id']}: bilinear({len(cov)}h) vs nearest r={r_bias:.4f} "
              f"(distance {s['distance_km']:.1f} km)", flush=True)

    # ---- 2. 合并到 20 台机组 stageA parquet（追加 era5_* 列）
    stats = []
    for farm in ("kelmarsh", "penmanshiel"):
        fdir = SR2_ROOT / "data" / "stageA" / farm
        for pq in sorted(fdir.glob(f"{farm}_t*.parquet")):
            df = pd.read_parquet(pq)
            if all(c in df.columns for c in COV_COLS) and not args.force and \
                    df["era5_wind_speed_ms"].notna().any():
                print(f"[skip ] {pq.name} 已含 ERA5 协变量", flush=True)
                stats.append({"farm": farm, "turbine": pq.stem,
                              "corr": align_quality(df), "n_cov": int(df["era5_wind_speed_ms"].notna().sum())})
                continue
            for c in COV_COLS:  # 重跑时清理旧列
                df = df.drop(columns=c, errors="ignore")
            df = align_to_10min(df, cov_by_site[farm])
            df.to_parquet(pq, compression="zstd", index=False)
            stats.append({"farm": farm, "turbine": pq.stem,
                          "corr": align_quality(df), "n_cov": int(df["era5_wind_speed_ms"].notna().sum())})
            print(f"[merge] {pq.name}: corr={stats[-1]['corr']:.4f} "
                  f"({stats[-1]['n_cov']} 行含协变量)", flush=True)

    # ---- 3. 对齐质量卡
    sdf = pd.DataFrame(stats)
    sdf.to_csv(OUT_DIR / "era5_align_stats.csv", index=False, encoding="utf-8-sig")
    lines = ["# ERA5 对齐质量卡（A2）", "",
             f"协议：uk_grid 0.25° bilinear-4pt → lag {LAG_H}h → asof 30min　|　"
             f"覆盖：2020（SR1 入库范围；2016–2022 扩量在阶段 C）", "",
             "| 场站 | 机组 | corr(era5_ws, scada_ws) |", "|---|---|---|"]
    for _, r in sdf.iterrows():
        lines.append(f"| {r['farm']} | {r['turbine']} | {r['corr']:.4f} |")
    fm = sdf.groupby("farm")["corr"].mean()
    lines += ["", "## 与 SR1 P1 基准对照", "",
              "| 站 | SR2 实测均值 | SR1 bilinear | SR1 nearest |", "|---|---|---|---|"]
    for farm in ("kelmarsh", "penmanshiel"):
        lines.append(f"| {farm} | {fm[farm]:.4f} | {SR1_BENCH_BILINEAR[farm]:.3f} | "
                     f"{SR1_BENCH[farm]:.3f} |")
    (OUT_DIR / "era5_align_stats.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[stats] -> {OUT_DIR / 'era5_align_stats.md'}", flush=True)


if __name__ == "__main__":
    main()
