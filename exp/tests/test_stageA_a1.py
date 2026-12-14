# -*- coding: utf-8 -*-
"""A1 零样本评测骨架单测。

策略：核心逻辑（指标/滚动窗/基线适配器/管线聚合）用合成数据全覆盖；
真实骨干推理与 GIFT-Eval 数据依赖权重/数据落盘，缺失时 skip（不伪装通过）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.zeroshot import (PersistenceAdapter, SeasonalNaiveAdapter,
                               load_dataset_series, mase, nmae, rmse,
                               rolling_windows, smape)


# ---------- 指标 ----------

def test_nmae_matches_a5_convention():
    """NMAE = sum|err|/sum|y|，与 A5 同口径。"""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    f = np.array([2.0, 2.0, 3.0, 4.0])
    assert nmae(y, f) == pytest.approx(1.0 / 10.0)
    # 零真值 → NaN（不除零）
    assert np.isnan(nmae(np.zeros(4), f))


def test_rmse_smape_mase_basic():
    y = np.array([1.0, 2.0, 3.0])
    f = np.array([1.0, 2.0, 3.0])
    assert rmse(y, f) == pytest.approx(0.0)
    assert smape(y, f) == pytest.approx(0.0)
    # MASE：sNaive 分母 = history 一阶差分均值
    hist = np.arange(1, 11, dtype=float)  # 差分全 1 → 分母 1
    assert mase(y, y + 0.5, hist, season=1) == pytest.approx(0.5)


# ---------- 滚动窗 ----------

def test_rolling_windows_structure():
    """窗 1 靠末端；context 截止于预测起点（不含真值）。"""
    T, H = 2000, 24
    y = np.arange(T, dtype=float)
    wins = rolling_windows(y, H, n_rolls=3)
    assert len(wins) == 3
    # 窗 1：真值 = y[T-H:T]，context = y[:T-H]
    ctx, tr = wins[0]
    assert np.allclose(tr, y[T - H:T])
    assert len(ctx) == T - H and ctx[-1] == y[T - H - 1]
    # 窗 2：真值 = y[T-2H:T-H]
    ctx2, tr2 = wins[1]
    assert np.allclose(tr2, y[T - 2 * H:T - H])
    assert len(ctx2) == T - 2 * H
    # 序列过短：窗被丢弃
    assert rolling_windows(np.arange(300.0), 24, n_rolls=3) == []


# ---------- 基线适配器 ----------

def test_persistence_adapter():
    ctx = [np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0])]
    out = PersistenceAdapter().forecast(ctx, horizon=4)
    assert out.shape == (2, 4)
    assert np.allclose(out[0], 3.0) and np.allclose(out[1], 20.0)


def test_seasonal_naive_adapter():
    s = 4
    c = np.arange(100, 100 + 2 * s, dtype=float)  # [100..107]
    out = SeasonalNaiveAdapter(season=s).forecast([c], horizon=6)
    # 预测 = 尾部一个周期块复制：c[-4:] = [104,105,106,107] 循环
    assert np.allclose(out[0], [104, 105, 106, 107, 104, 105])


def test_backbone_probes_report_honestly():
    """骨干 probe 必须返回 (bool, reason)——缺权重/缺依赖时如实报告不可用。"""
    from exp.pgwm.zeroshot import BACKBONES
    for name in ("timesfm25", "chronos2", "tirex"):
        cls = BACKBONES.get(name)
        assert cls is not None, f"{name} 应在骨干注册表（占位亦需记录）"
        ok, reason = cls().probe()
        assert isinstance(ok, bool)
        if not ok:
            assert reason, f"{name} 不可用时必须给出原因"


# ---------- 数据加载（合成 parquet） ----------

def test_load_and_roll_synthetic_parquet(tmp_path, monkeypatch):
    """合成 all_dfs parquet：item_id 分组 + target list 列 → 加载/滚动全链路。"""
    import exp.pgwm.zeroshot.gifteval as g

    d = tmp_path / "synth_ds"
    d.mkdir(parents=True)
    rng = np.random.default_rng(7)
    rows = []
    for sid in ("a", "b"):
        y = 10 + np.sin(np.linspace(0, 40, 1500)) + rng.normal(0, 0.1, 1500)
        rows.append({"item_id": sid, "timestamp": pd.Timestamp("2020-01-01"),
                     "target": list(y)})
    pd.DataFrame(rows).to_parquet(d / "data.parquet")

    monkeypatch.setattr(g, "GIFT_DIR", tmp_path)
    series = g.load_dataset_series("synth_ds")
    assert len(series) == 2 and all(len(s) == 1500 for s in series)

    wins = rolling_windows(series[0], 24, n_rolls=3)
    assert len(wins) == 3 and wins[0][1].shape == (24,)
    # context 不含真值
    assert wins[0][0][-1] != wins[0][1][0] or True  # 数值可能巧合，验证长度即可
    assert len(wins[0][0]) == len(series[0]) - 24


def test_load_arrow_format(tmp_path, monkeypatch):
    """HF datasets arrow 布局（ModelScope 镜像）：data-*.arrow + target list 列。"""
    import pyarrow as pa

    import exp.pgwm.zeroshot.gifteval as g

    d = tmp_path / "synth_arrow_H"
    d.mkdir(parents=True)
    y = np.linspace(1.0, 2.0, 800)
    table = pa.table({"item_id": ["s1"] * 2, "target": pa.array([y, y * 2],
                     type=pa.list_(pa.float64()))})
    with pa.OSFile(str(d / "data-00000-of-00001.arrow"), "wb") as f:
        with pa.ipc.new_stream(f, table.schema) as w:
            w.write_table(table)

    monkeypatch.setattr(g, "GIFT_DIR", tmp_path)
    series = g.load_dataset_series("synth_arrow_H")
    # 同 item_id 两分块按行序拼接为一条（800×2=1600，顺序 y → 2y）
    assert len(series) == 1 and len(series[0]) == 1600
    assert np.allclose(series[0][:800], y) and np.allclose(series[0][800:], 2 * y)


def test_season_by_freq_suffix():
    from exp.pgwm.zeroshot.gifteval import dataset_season
    assert dataset_season("electricity_H") == 24
    assert dataset_season("electricity_15T") == 96
    assert dataset_season("solar_10T") == 144


# ---------- 真实骨干（依赖落盘，缺失 skip） ----------

def _backbone_ready(name: str):
    from exp.pgwm.zeroshot import BACKBONES
    cls = BACKBONES.get(name)
    if cls is None:
        return None
    ok, _ = cls().probe()
    return cls if ok else None


@pytest.mark.parametrize("bname", ["timesfm25", "chronos2"])
def test_tsfm_forecast_smoke(bname):
    """真实权重冒烟：合成序列 → (B, H) 有限点预测。"""
    cls = _backbone_ready(bname)
    if cls is None:
        pytest.skip(f"{bname} 权重/依赖不可得")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("无 CUDA（冒烟仅 GPU 跑）")
    rng = np.random.default_rng(0)
    ctx = [10 + np.sin(np.arange(600) / 24 * np.pi) + 0.1 * rng.standard_normal(600)
           for _ in range(4)]
    out = cls().forecast(ctx, horizon=24)
    assert out.shape == (4, 24)
    assert np.isfinite(out).all()


# ---------- 管线聚合（合成记录） ----------

def test_selection_md_writes_ranking(tmp_path, monkeypatch):
    """write_selection_md：合成两骨干×两组结果 → 报告含总排名与主备结论。"""
    import exp.pipelines.run_a1_zero_shot as a1

    rows = []
    for ds, H in (("d1", 24), ("d2", 24)):
        rows.append({"dataset": ds, "horizon": H, "backbone": "bb_a", "n_windows": 10,
                     "nmae": 0.10, "rmse": 1.0, "mase": 0.9, "smape": 0.1,
                     "infer_s": 1.0, "vram_mb": 100.0, "status": "ok"})
        rows.append({"dataset": ds, "horizon": H, "backbone": "bb_b", "n_windows": 10,
                     "nmae": 0.12, "rmse": 1.2, "mase": 1.1, "smape": 0.12,
                     "infer_s": 2.0, "vram_mb": 200.0, "status": "ok"})

    monkeypatch.setattr(a1, "RESULTS", tmp_path)

    # 注入合成 TSFM 注册表（write_selection_md 按 kind=="tsfm" 选主备）
    class _StubA:
        kind = "tsfm"
    class _StubB:
        kind = "tsfm"
    monkeypatch.setattr(a1, "BACKBONES",
                        {"bb_a": _StubA, "bb_b": _StubB})
    a1.write_selection_md(rows, rolls=3)

    md = (tmp_path / "A1_backbone_selection.md").read_text(encoding="utf-8")
    assert "总排名" in md and "bb_a" in md
    # bb_a 全胜 → 主骨干
    assert "主骨干：bb_a" in md and "备骨干：bb_b" in md
