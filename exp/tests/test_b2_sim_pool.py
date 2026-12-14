# -*- coding: utf-8 -*-
"""B2 尺度 II 仿真池单测：标签口径语义 + 统一 schema。

快速用例（默认回归跑）：合成数据与 processed npz 语义断言。
慢速用例（@pytest.mark.sim）：全量池构建（含 5.4GB ieee118 / 补生成文件）。
"""
import numpy as np
import pandas as pd
import pytest

from exp.pipelines import plsa_loader
from exp.pipelines.run_b2_sim_pool import (
    PF39_UNSTABLE_KNOWN, SCHEMA_COLS, pf39_labels, rows_ne39)


# ------------------------------------------------------------ PF-39 翻转语义
def test_pf39_flip_convention_synthetic():
    """翻转函数：原始 1=稳定 必须翻成 1=失稳（覆盖 pkl 实际 tuple 结构）。"""
    # tsa_data.pkl 实际结构: (list[DataFrame], Series target)，原始 1=稳定
    df = pd.DataFrame({"f1": [0.1, 0.2, 0.3]})
    target = pd.Series([1, 1, 0])  # 原始口径: 2稳1失
    out = plsa_loader._flip_pf39_labels(([df], target))
    assert out["label_flipped"] is True and out["flipped_key"] == "target"
    assert out["target"].tolist() == [0, 0, 1]  # 翻转后 1=失稳
    # dict 结构（键 labels/y）
    out2 = plsa_loader._flip_pf39_labels({"y": np.array([1, 0])})
    assert out2["data"]["y"].tolist() == [0, 1]


def test_pf39_processed_labels_are_sr2_convention():
    """processed/pf39.npz 的 y 必须已是 1=失稳（失稳率 ≈41.95%）。"""
    y, flip = pf39_labels()
    assert flip is False, "processed npz 应已翻转，B2 管线不应再次触发"
    assert abs(y.mean() - PF39_UNSTABLE_KNOWN) <= 0.02


def test_pf39_loader_flips_raw():
    """plsa_loader.load_pf39() 原始 pkl → 必须返回翻转标记。"""
    data = plsa_loader.load_pf39()
    assert data.get("label_flipped") is True


# ------------------------------------------------------------ NE39 标签口径
def test_ne39_labels_are_sr2_convention():
    """NE39: 1=失稳（原生一致），失稳率 ≈19.3%。"""
    rows = rows_ne39()
    labels = np.array([r["label"] for r in rows])
    assert len(rows) == 3120
    assert abs(labels.mean() - 601 / 3120) < 0.01


# ------------------------------------------------------------ ANDES 标签口径
def test_andes_sim_label_sr2_convention():
    """sim_label: 发散/功角差>180° → 1=失稳；否则 0。"""
    t = np.linspace(0, 5, 301, dtype=np.float32)
    # 稳定: 小功角差
    delta_ok = np.full((10, 301), 0.3, dtype=np.float32)
    lab, spread = plsa_loader.sim_label((0, "ok", (t, delta_ok, None, None)))
    assert lab == 0 and spread < 180
    # 失稳: 功角差随时间摆开 >180°（spread=rad2deg(max_row_range)）
    delta_bad = np.tile(np.linspace(0.3, 3.5, 301), (10, 1)).astype(np.float32)
    lab, spread = plsa_loader.sim_label((0, "ok", (t, delta_bad, None, None)))
    assert lab == 1 and spread > 180
    # 发散 → 失稳
    lab, _ = plsa_loader.sim_label((0, "diverged", (t[:10], delta_ok[:, :10], None, None)))
    assert lab == 1
    # pflow_fail/error → 不可用
    assert plsa_loader.sim_label((0, "pflow_fail", None)) == (None, None)


# ------------------------------------------------------------ 统一 schema
def test_pool_schema_columns_consistent():
    """rows_* 产出必须满足 SCHEMA_COLS（以 ne39 为代表做结构断言）。"""
    rows = rows_ne39()
    assert set(rows[0].keys()) == set(SCHEMA_COLS)
    assert rows[0]["pool_id"] == "ne39:0"
    assert rows[0]["data_ref"].endswith("#X[0]")


@pytest.mark.sim
def test_pool_full_build_and_volume():
    """全量池构建（含 118 与补生成文件）：≥25,000 可用 + 标签二值。"""
    from exp.pipelines.run_b2_sim_pool import build_pool
    pool, aux = build_pool(include_118=True)
    assert list(pool.columns) == SCHEMA_COLS
    assert set(pool["label"].unique()) <= {0, 1}
    assert aux["summary"]["pf39_flip_applied"] is False
    assert aux["summary"]["total_usable"] >= 25000
    # 每数据集均有样本且失稳率在合理带内
    for ds, lo, hi in (("ieee39_sim", 0.2, 0.8), ("ieee118_sim", 0.2, 0.9),
                       ("ne39", 0.1, 0.3), ("pf39", 0.35, 0.5)):
        sub = pool[pool["dataset"] == ds]
        assert len(sub) > 0, ds
        assert lo <= sub["label"].mean() <= hi, ds
