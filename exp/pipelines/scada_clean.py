# -*- coding: utf-8 -*-
"""EDP Open Data (Kelmarsh/Penmanshiel) 10min SCADA 列名修复 (阶段 A A2).

背景（实测 2026-11-02，kelmarsh t1 年表）：
  SR1 入库时对 Greenbyte 导出的 '#' 注释表头做了朴素逗号拆分（不带引号处理），
  含逗号的真实列名（如 "Wind speed, Standard deviation (m/s)"）被拆成 2 个湖仓列：
      前半段  以 '"' 开头，可带 pandas 去重后缀（'"Wind speed.1'）
      后半段  含 '"' 但不以 '"' 开头，引号后可带 '.N'（'Standard deviation (m/s)".1'）
  而数据行按真实列数（无引号内逗号）解析、右侧补 NaN 对齐 464 列。

  ⇒ 推论（已实证）：真实列 r 的数据 = 湖仓第 r 列（纯位置对齐），尾部
    (464 - N_real) 列全为 NaN；湖仓列名→值的对应一律不可信。

本模块重建真实表头（464→299），按位置重命名，再做 snake_case 归一与核心通道筛选。

用法:
    from exp.pipelines.scada_clean import clean_scada, CORE_CHANNELS
    df = clean_scada(raw_df)   # -> timestamp + snake_case 核心通道
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

TIMESTAMP_COL = "timestamp"

# ---- snake_case 归一时的单位折叠（先于通用符号替换） -------------------------
_UNIT_MAP = [
    (r"\(m/s\)", "ms"),
    (r"\(°C\)", "celsius"),
    (r"\(°\)", "deg"),
    (r"\(kW\)", "kw"),
    (r"\(kWh\)", "kwh"),
    (r"\(kvar\)", "kvar"),
    (r"\(kVA\)", "kva"),
    (r"\(kvarh\)", "kvarh"),
    (r"\(V\)", "v"),
    (r"\(A\)", "a"),
    (r"\(RPM\)", "rpm"),
    (r"\(Hz\)", "hz"),
    (r"\(bar\)", "bar"),
    (r"\(mm/ss\)", "mm_s2"),
    (r"\(s\)", "s"),
]

# ---- 核心通道（正则匹配清洗后的 snake_case 名） ------------------------------
# 正常行为建模（A5）+ 尾流/场站级（A3）所需的最小通道集
CORE_CHANNELS = [
    "power_kw",
    "wind_speed_ms",
    "wind_speed_standard_deviation_ms",
    "wind_speed_minimum_ms",
    "wind_speed_maximum_ms",
    "wind_speed_sensor_1_ms",
    "wind_speed_sensor_2_ms",
    "density_adjusted_wind_speed_ms",
    "long_term_wind_ms",
    "wind_direction_deg",
    "nacelle_position_deg",
    "rotor_speed_rpm",
    "generator_rpm_rpm",
    "blade_angle_pitch_position_a_deg",
    "blade_angle_pitch_position_b_deg",
    "blade_angle_pitch_position_c_deg",
    "nacelle_ambient_temperature_celsius",
    "nacelle_temperature_celsius",
    "ambient_temperature_converter_celsius",
    "generator_bearing_front_temperature_celsius",
    "generator_bearing_rear_temperature_celsius",
    "gear_oil_temperature_celsius",
    "gear_oil_inlet_temperature_celsius",
    "transformer_temperature_celsius",
    "energy_export_kwh",
    "grid_voltage_v",
    "grid_current_a",
    "grid_frequency_hz",
    "data_availability",
    "available_capacity_for_production_kw",
]


def real_header(raw_cols: list[str]) -> list[str]:
    """由朴素拆分的湖仓表头重建真实表头（断裂对 2 列合并为 1 列）。"""
    real: list[str] = []
    i = 0
    n = len(raw_cols)
    while i < n:
        c = raw_cols[i]
        if c.startswith('"'):
            # 前半段：剥离 SR1 dedupe() 追加的 '.N' 后缀，应紧跟对应后半段（含 '"'）
            head = re.sub(r"\.\d+$", "", c[1:])
            if i + 1 < n and '"' in raw_cols[i + 1]:
                close = raw_cols[i + 1][: raw_cols[i + 1].index('"')]
                real.append(f"{head}, {close.strip()}")
                i += 2
            else:  # 防御：未闭合，自成列
                real.append(head)
                i += 1
        elif '"' in c:
            real.append(c[: c.index('"')].strip())  # 无前半的后半段
            i += 1
        else:
            real.append(c)
            i += 1
    return real


def to_snake(name: str) -> str:
    s = name
    for pat, rep in _UNIT_MAP:
        s = re.sub(pat, rep, s, flags=re.I)
    s = s.replace("°", "deg").replace("+", "plus")
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for nm in names:
        if nm in seen:
            seen[nm] += 1
            out.append(f"{nm}.{seen[nm]}")
        else:
            seen[nm] = 0
            out.append(nm)
    return out


def scada_snake_columns(raw_cols: list[str]) -> tuple[list[str], int]:
    """raw 湖仓列名 -> (真实列 snake_case 名列表, N_real)。

    返回名列表长度 = N_real（断裂对合并后），调用方应据此按位置截取数据列。
    """
    real = real_header(list(raw_cols))
    return _dedupe([to_snake(m) for m in real]), len(real)


def core_positions(raw_cols: list[str], core: list[str] | None = None) -> tuple[list[int], dict[int, str], int]:
    """核心通道的位置映射（列裁剪读取用）。

    返回 (positions, pos2snake, n_real)：
      positions  按真实列序排列的位置列表（真实列 r 的数据 = 湖仓第 r 列），
                 首元素恒为时间戳（真实列 0）
      pos2snake  位置 -> snake_case 通道名
      n_real     真实列总数
    """
    real = real_header(list(raw_cols))
    snakes = [to_snake(m) for m in real]
    core = core or CORE_CHANNELS
    seen: dict[str, int] = {}
    pos2snake: dict[int, str] = {}
    # 先注册时间戳（真实列 0）
    for i, s in enumerate(snakes):
        if s in ("date_and_time", "timestamp", "date_time"):
            seen[s] = i
            pos2snake[i] = "timestamp"
            break
    for s in core:  # 每个核心通道取首个出现（.N 去重副本忽略）
        for i, name in enumerate(snakes):
            if name == s and s not in seen:
                seen[s] = i
                pos2snake[i] = s
                break
    positions = sorted(pos2snake)
    return positions, pos2snake, len(real)


def clean_scada(df: pd.DataFrame, keep_core_only: bool = True) -> pd.DataFrame:
    """清洗一张（或一年）10min SCADA 表。

    1) 重建真实表头并按位置重命名（丢弃尾部补 NaN 列，若其非全 NaN 则报错）；
    2) 'Date and time' -> timestamp；排序去重；
    3) (可选) 仅保留核心通道（缺失通道补 NaN 列，保证跨机组/跨场站对齐）。
    """
    names, n_real = scada_snake_columns(list(df.columns))
    if n_real < len(df.columns):
        tail = df.iloc[:, n_real:]
        if tail.notna().any().any():
            raise ValueError(
                f"位置对齐假设被破坏：第 {n_real}..{len(df.columns)-1} 列（补 NaN 垫列）含非空值")
        df = df.iloc[:, :n_real].copy()
    df.columns = names

    ts_col = next(c for c in df.columns if c in ("date_and_time", "timestamp", "date_time"))
    df = df.rename(columns={ts_col: TIMESTAMP_COL})
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df = df.dropna(subset=[TIMESTAMP_COL])
    df = df.drop_duplicates(subset=TIMESTAMP_COL).sort_values(TIMESTAMP_COL).reset_index(drop=True)

    if keep_core_only:
        present = set(df.columns)
        core = [c for c in CORE_CHANNELS if c in present]
        out = df[[TIMESTAMP_COL] + core].copy()
        for c in CORE_CHANNELS:  # 跨机组/跨场站严格对齐
            if c not in core:
                out[c] = np.nan
        return out[[TIMESTAMP_COL] + CORE_CHANNELS]
    return df
