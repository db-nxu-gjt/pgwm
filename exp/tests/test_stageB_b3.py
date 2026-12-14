# -*- coding: utf-8 -*-
"""阶段 B B3 单测：Weibull-PH 拟合恢复 / PDMP 仿真动力学 / 事件段提取。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.pdmp.hazard import WeibullPH, c_index  # noqa: E402
from exp.pgwm.pdmp.pdmp import DegradationPDMP  # noqa: E402
from exp.pgwm.pdmp.events import extract_events  # noqa: E402


# ------------------------------------------------------------- WeibullPH
def _sample_ph_gaps(k, eta, beta, Z, rng, n):
    """T|Z ~ Weibull(尺度 η·exp(−βᵀZ/k)) 的独立间隔样本（逆变换法）。"""
    u = rng.random(n)
    lin = np.exp(np.clip(Z @ beta, -50, 50))
    return eta * lin ** (-1.0 / k) * (-np.log(u)) ** (1.0 / k)


def test_weibull_baseline_recovers_params():
    rng = np.random.default_rng(0)
    k, eta = 1.5, 30.0
    t = _sample_ph_gaps(k, eta, np.zeros(1), rng.normal(size=(800, 1)), rng, 800)
    m = WeibullPH().fit(t, np.ones(len(t)))
    assert m.converged_ and abs(m.k - k) < 0.25 and abs(m.eta - eta) / eta < 0.2


def test_weibull_ph_recovers_beta_and_beats_baseline():
    """合成恢复：协变量 PH 的 β 符号/量级恢复，且测试似然优于无协变量基线。"""
    rng = np.random.default_rng(1)
    k, eta, beta = 1.5, 30.0, np.array([0.8, 0.5])
    Z = rng.normal(size=(1200, 2))
    t = _sample_ph_gaps(k, eta, beta, Z, rng, 1200)
    # 训练/测试对半
    tr, te = slice(0, 600), slice(600, 1200)
    mph = WeibullPH().fit(t[tr], np.ones(600), Z[tr])
    mb = WeibullPH().fit(t[tr], np.ones(600))
    assert mph.beta[0] > 0.3 and mph.beta[1] > 0.1, f"β 未恢复: {mph.beta}"
    # 测试段似然对照（相同数据口径）
    nll_ph = WeibullPH._nll(
        WeibullPH._pack(mph.k, mph.eta, mph.beta), t[te], Z[te], np.ones(600), True)
    nll_b = WeibullPH._nll(
        WeibullPH._pack(mb.k, mb.eta, None), t[te], None, np.ones(600), False)
    assert nll_ph < nll_b, "协变量 PH 测试似然未优于基线"


def test_c_index_perfect_ranking():
    risk = np.array([0.1, 0.4, 0.9])
    time = np.array([30.0, 10.0, 5.0])
    assert c_index(risk, time, np.ones(3)) == 1.0


# ---------------------------------------------------------------- PDMP
def test_pdmp_zero_hazard_no_downtime():
    """λ→0 且退化速率低 → 全期可用、无跳跃。"""
    hz = WeibullPH()
    hz.k, hz.eta, hz.beta = 1.5, 1e6, np.zeros(2)
    pdmp = DegradationPDMP(hz, c0=0.001, c1=0.0)
    Z = np.full((1000, 2), 0.2)
    out = pdmp.simulate(Z, dt_days=1 / 144, rng=np.random.default_rng(2))
    assert out["n_jumps"] == 0 and out["down_frac"] == 0.0
    assert out["avail"].all()


def test_pdmp_high_turbulence_more_downtime():
    """湍流协变量升高 → 跳跃/停机显著增多（协变量驱动性）。"""
    hz = WeibullPH()
    hz.k, hz.eta, hz.beta = 1.2, 20.0, np.array([1.5, 0.0])
    pdmp = DegradationPDMP(hz, c1=0.5)
    lo = np.column_stack([np.full(4000, 0.1), np.zeros(4000)])
    hi = np.column_stack([np.full(4000, 1.5), np.zeros(4000)])
    r = np.random.default_rng(3)
    o_lo = pdmp.simulate(lo, 1 / 144, r)
    o_hi = pdmp.simulate(hi, 1 / 144, r)
    assert o_hi["down_frac"] > o_lo["down_frac"] * 2
    assert o_hi["n_jumps"] > o_lo["n_jumps"]


def test_pdmp_downtime_windows_contiguous():
    """停机段连续且可用率轨迹为布尔；修复后退化重置（x 回到 reset 水平）。"""
    hz = WeibullPH()
    hz.k, hz.eta, hz.beta = 1.3, 3.0, np.zeros(2)   # 高事件率
    pdmp = DegradationPDMP(hz, c0=0.05, c1=0.2)
    Z = np.full((3000, 2), 0.4)
    out = pdmp.simulate(Z, 1 / 144, np.random.default_rng(4))
    a = out["avail"]
    assert a.dtype == bool and out["down_frac"] > 0
    # 停机步的 x：触发步 ≥ 阈值（记录后停机），修复中为 NaN
    starts = np.flatnonzero(~a[1:] & a[:-1]) + 1
    assert len(starts) > 0
    assert np.all(out["x"][a] < pdmp.x_crit)
    xd = out["x"][~a]
    assert np.all(np.isnan(xd) | (xd >= pdmp.x_crit))


# -------------------------------------------------------- event extraction
def _synth_scada(n=5000, ev_at=(800, 2000, 3200), ev_len=50):
    ts = pd.date_range("2020-01-01", periods=n, freq="10min")
    ac = np.full(n, 2000.0)
    for s in ev_at:
        ac[s:s + ev_len] = 300.0
    return pd.DataFrame({
        "timestamp": ts,
        "available_capacity_for_production_kw": ac,
        "wind_speed_ms": np.full(n, 8.0),
        "wind_speed_standard_deviation_ms": np.full(n, 0.8),
        "nacelle_ambient_temperature_celsius": np.full(n, 10.0),
        "era5_t2m_c": np.full(n, np.nan),
    })


def test_extract_events_detects_segments():
    df = _synth_scada()
    ev = extract_events(df, min_gap_steps=6)
    assert list(ev["event_idx"]) == [800, 2000, 3200]
    assert ev["down_mask"].sum() == 3 * 50
    # 间隔（天）= 1200 步 / 144；末段右删失
    assert np.isclose(ev["gap_t"][0], 1200 / 144)
    assert list(ev["delta"]) == [1.0, 1.0, 0.0]


def test_extract_events_merges_close_segments():
    # 相连停机段（800 起 50 步未恢复，850 仍在停机中）→ 单一事件
    df = _synth_scada(ev_at=(800, 850))
    ev = extract_events(df, min_gap_steps=6)
    assert list(ev["event_idx"]) == [800]
    # 两个短停机段间隔 3 步（< min_gap）→ 去抖合并
    n, ac = 5000, np.full(5000, 2000.0)
    ac[800:812] = 300.0
    ac[815:825] = 300.0
    ac[2000:2050] = 300.0
    df2 = _synth_scada()
    df2["available_capacity_for_production_kw"] = ac
    ev2 = extract_events(df2, min_gap_steps=6)
    assert list(ev2["event_idx"]) == [800, 2000]


@pytest.mark.parametrize("missing_col", ["available_capacity_for_production_kw"])
def test_extract_events_missing_column_raises(missing_col):
    df = _synth_scada().drop(columns=[missing_col])
    with pytest.raises(KeyError):
        extract_events(df)
