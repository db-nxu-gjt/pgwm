# -*- coding: utf-8 -*-
"""B3: Kelmarsh SCADA → 停机事件段提取 + 协变量构造。

数据源：data/stageA/kelmarsh/kelmarsh_t{1..6}.parquet（2016–2022 10min 网格，
A2 物化，含 available_capacity_for_production_kw / wind_speed(_std) /
nacelle_ambient_temperature / era5_t2m_c）。

事件定义（诚实口径）：可用容量骤降事件 —— ac < 0.5·q95(ac) 的连续段起点，
段间隔为 Weibull-PH 的事件间隔样本（连续段内右删失由段间正常运行时长体现）。
协变量：湍流强度 TI = ws_std/ws_mean（SCADA 10min）；低温 = 机舱环境温度
（SCADA 全期可用；ERA5 t2m 仅 2020 对齐，作 2020 子口径交叉验证）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[3]
STAGEA = SR2_ROOT / "data" / "stageA" / "kelmarsh"
DT_DAYS = 1.0 / 144.0          # 10min 网格步长（天）

COL_AC = "available_capacity_for_production_kw"
COL_WS = "wind_speed_ms"
COL_WSS = "wind_speed_standard_deviation_ms"
COL_TEMP = "nacelle_ambient_temperature_celsius"
COL_ERA5T = "era5_t2m_c"


def load_turbine_frame(turbine: int) -> pd.DataFrame:
    """单机组 10min 网格（时间升序，去重）。"""
    fp = STAGEA / f"kelmarsh_t{turbine}.parquet"
    df = pd.read_parquet(fp)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").drop_duplicates("timestamp")


def extract_events(df: pd.DataFrame, thresh_frac: float = 0.5,
                   min_gap_steps: int = 6) -> dict:
    """可用容量骤降事件段。

    返回：
      event_idx   事件段起点（网格索引）
      down_mask   停机布尔序列（事件段内为 True）
      gap_t       相邻事件间隔（天；末段→序列末端为右删失）
      delta       间隔是否以事件终止（1=事件 / 0=右删失）
    min_gap_steps: 相邻事件间隔 < 该步数视为同一次事件（去抖）。
    """
    ac = pd.to_numeric(df[COL_AC], errors="coerce")
    q95 = float(ac.quantile(0.95))
    down = (ac < thresh_frac * max(q95, 1e-6)).fillna(False).to_numpy()
    # 去抖：上一次停机结束后 min_gap_steps 步内的新开始视为同一次事件
    idx = np.flatnonzero(down[1:] & ~down[:-1]) + 1
    if down[0]:
        idx = np.r_[0, idx]
    merged: list[int] = []
    for i in idx:
        look = range(max(0, i - min_gap_steps), i)
        if merged and any(down[j] for j in look):
            continue                                # 前段停机尾巴仍在近旁
        merged.append(int(i))
    idx = np.asarray(merged, dtype=int)
    gap_t = np.diff(idx, append=len(df)) * DT_DAYS
    delta = np.ones(len(idx), dtype=float)
    gap_t[-1] = (len(df) - idx[-1]) * DT_DAYS
    delta[-1] = 0.0                                  # 末段右删失
    return {"event_idx": idx, "down_mask": down,
            "gap_t": gap_t, "delta": delta}


def build_covariates(df: pd.DataFrame, temp_source: str = "nacelle"
                     ) -> tuple[np.ndarray, list[str]]:
    """10min 协变量矩阵 (T,2)：[湍流强度 TI, 低温暴露]。

    temp_source: nacelle=机舱环境温度（全期）/ era5=ERA5 t2m（仅 2020 有值，
    调用方需先 dropna）。低温暴露 = −温度（温度越低值越大 → β 预期为正）。
    """
    ws = pd.to_numeric(df[COL_WS], errors="coerce").to_numpy()
    wss = pd.to_numeric(df[COL_WSS], errors="coerce").to_numpy()
    ti = np.where(np.maximum(ws, 0.5) > 0, wss / np.maximum(ws, 0.5), np.nan)
    if temp_source == "era5":
        temp = pd.to_numeric(df[COL_ERA5T], errors="coerce").to_numpy()
    else:
        temp = pd.to_numeric(df[COL_TEMP], errors="coerce").to_numpy()
    Z = np.stack([ti, -temp], axis=1)
    return Z, ["turbulence_intensity", "low_temp_exposure"]
