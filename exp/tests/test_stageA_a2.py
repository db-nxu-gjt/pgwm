# -*- coding: utf-8 -*-
"""阶段 A A2 单测：SCADA 列名重建 + 样本物化逻辑（不依赖湖仓的部分）。

湖仓在线时另跑集成冒烟：
    pytest exp/tests/test_stageA_a2.py -m lakehouse
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.scada_clean import (  # noqa: E402
    CORE_CHANNELS,
    clean_scada,
    core_positions,
    real_header,
    scada_snake_columns,
)


# --------------------------------------------------------------- 表头重建
RAW_HEAD = [
    "Date and time",
    "Wind speed (m/s)",
    '"Wind speed', 'Standard deviation (m/s)"',          # -> Wind speed, Standard deviation (m/s)
    '"Wind speed.1', 'Minimum (m/s)"',                   # -> Wind speed, Minimum (m/s)
    '"Wind speed.2', 'Maximum (m/s)"',
    "Long Term Wind (m/s)",
    'Power (kW)',
    '"Power', 'Standard deviation (kW)"',
    '"Power.1', 'Minimum (kW)"',
    '"Power.2', 'Maximum (kW)"',
]


def test_real_header_merge():
    real = real_header(RAW_HEAD)
    # 16 个朴素字段 -> 10 个真实列（3 个断裂对）
    assert len(real) == 10
    assert real[0] == "Date and time"
    assert real[2] == "Wind speed, Standard deviation (m/s)"
    assert real[3] == "Wind speed, Minimum (m/s)"
    assert real[4] == "Wind speed, Maximum (m/s)"
    assert real[5] == "Long Term Wind (m/s)"
    assert real[6] == "Power (kW)"
    assert real[7] == "Power, Standard deviation (kW)"


def test_snake_units():
    names, n = scada_snake_columns(RAW_HEAD)
    assert n == 10
    assert names[0] == "date_and_time"
    assert names[2] == "wind_speed_standard_deviation_ms"
    assert names[3] == "wind_speed_minimum_ms"
    assert names[9] == "power_maximum_kw"
    assert len(set(names)) == len(names)


# --------------------------------------------------------------- 位置对齐
def _fake_raw(n: int = 30) -> pd.DataFrame:
    """构造与湖仓一致的假表：断裂表头 + 按真实列位置放值 + 尾部补 NaN 列。"""
    rng = np.random.default_rng(7)
    n_real = 10  # 真实列数
    data = {}
    t0 = pd.Timestamp("2016-01-03 00:00:00")
    vals = {
        "Wind speed (m/s)": rng.uniform(3, 12, n),
        "Long Term Wind (m/s)": np.full(n, 7.0),
        "Power (kW)": rng.uniform(100, 2000, n),
    }
    # 位置值：真实列 r 的数据落在朴素列 r（断裂对前无位移）
    # 真实列: 0=date 1=ws 2=ws_std 3=ws_min 4=ws_max 5=ltw 6=power ...
    cols = {}
    for i, name in enumerate(RAW_HEAD):
        if i == 0:
            continue  # Date and time 由外层 dict 提供
        elif i == 1:
            cols[name] = vals["Wind speed (m/s)"]
        elif i == 5:
            cols[name] = vals["Long Term Wind (m/s)"]
        elif i == 6:
            cols[name] = vals["Power (kW)"]
        else:
            cols[name] = np.full(n, np.nan)
    df = pd.DataFrame({"Date and time": pd.date_range(t0, periods=n, freq="10min"), **cols})
    # 湖仓尾部垫列（同宽的 NaN 列若干，模拟 464 vs N_real）
    for j in range(6):
        df[f'"Pad{j}'] = np.nan
    return df


def test_clean_scada_positional_alignment():
    df = _fake_raw()
    out = clean_scada(df)
    assert len(out) == 30
    assert list(out.columns) == ["timestamp"] + CORE_CHANNELS
    # 位置对齐：真实列 r 的值 = 朴素列 r（列名不可信，按位置取参考值）
    fake = _fake_raw()
    assert np.allclose(out["power_kw"].values, fake.iloc[:, 6].values)      # real 6 = Power (kW)
    assert np.allclose(out["wind_speed_ms"].values, fake.iloc[:, 1].values)  # real 1 = Wind speed
    # 长期风（真实列 5，朴素列名 'Minimum (m/s)"'）→ ltw 通道
    assert (out["long_term_wind_ms"] == 7.0).all()


def test_clean_scada_rejects_misaligned_tail():
    df = _fake_raw()
    df.iloc[:, -1] = 1.0  # 垫列出现非空 → 位置对齐假设破坏，必须报错
    with pytest.raises(ValueError, match="位置对齐"):
        clean_scada(df)


def test_clean_scada_dedup_and_sort():
    df = _fake_raw(20)
    dup = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # 重复时间戳
    out = clean_scada(dup)
    assert out["timestamp"].is_monotonic_increasing
    assert out["timestamp"].is_unique


def test_core_channels_alignment_across_farms():
    """两台'机组'通道集合必须完全一致（缺失补 NaN），这是场站级 GNN 的前提。"""
    a = clean_scada(_fake_raw())
    b = clean_scada(_fake_raw())
    b_out = b.copy()
    b_out["power_kw"] = np.nan  # 模拟某机组缺功率通道
    assert list(a.columns) == list(b_out.columns)


# ------------------------------------------------------- 列裁剪位置映射
def test_core_positions():
    positions, pos2snake, n_real = core_positions(RAW_HEAD)
    # RAW_HEAD 16 朴素字段 -> 10 真实列；时间戳 + 命中的核心通道
    assert n_real == 10
    assert positions[0] == 0 and pos2snake[0] == "timestamp"
    # 真实列 1 = Wind speed (m/s)，6 = Power (kW)
    assert pos2snake[1] == "wind_speed_ms"
    assert pos2snake[6] == "power_kw"
    # positions 升序（裁剪读取按位置对齐的前提）
    assert positions == sorted(positions)
    # 断裂列名上的去重副本（'"Wind speed.1' 等）不应重复入选
    assert len(positions) == len(set(positions))


# ------------------------------------------------------- 集成冒烟（可选）
@pytest.mark.lakehouse
def test_lakehouse_kelmarsh_t1_smoke():
    from exp.pipelines.lakehouse_reader import LakehouseReader, LakehouseUnavailableError
    try:
        lh = LakehouseReader()
    except LakehouseUnavailableError:
        pytest.skip("SR1 lakehouse offline")
    tabs = lh.scada_tables("kelmarsh", turbine="1")
    assert len(tabs) == 7
    raw = lh.read(tabs[0])
    cl = clean_scada(raw)
    assert len(cl) > 50_000  # 一年 10min
    m = cl["power_kw"].notna() & cl["wind_speed_ms"].notna()
    corr = cl.loc[m, ["power_kw", "wind_speed_ms"]].corr().iloc[0, 1]
    assert corr > 0.6  # 物理合理性
    assert cl["power_kw"].max() < 2300  # MM92 额定 2050 kW
