# -*- coding: utf-8 -*-
"""A5 单测：基线模型结构与评估协议（合成数据，不依赖湖仓）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.run_a5_baselines import (HORIZON, N_TURB, SEQ_LEN,
                                            batch_inputs, build_arrays,
                                            make_dataset, score)
from exp.pgwm.baselines.anomaly_transformer import (AnomalyTransformer,
                                                    anomaly_loss)
from exp.pgwm.baselines.dlinear import DLinear
from exp.pgwm.baselines.itransformer import iTransformer
from exp.pgwm.baselines.patchtst import PatchTST


def _synth(T: int = 300, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    base = (1200 + 600 * np.sin(2 * np.pi * t / 144))[:, None] \
        + 40 * rng.standard_normal((T, N_TURB))
    df = pd.DataFrame(base.clip(0, 2050), columns=[f"p{i}" for i in range(1, N_TURB + 1)])
    df.insert(0, "timestamp", pd.date_range("2020-01-01", periods=T, freq="10min"))
    df["era5_wind_speed_ms"] = 8 + rng.standard_normal(T)
    df["era5_t2m_c"] = 10 + rng.standard_normal(T)
    return build_arrays(df)


def test_patchtst_shape_and_channel_independence():
    m = PatchTST(n_channels=3, horizon=HORIZON, seq_len=SEQ_LEN)
    m.eval()
    x = torch.randn(2, 3, SEQ_LEN)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 3, HORIZON)
    # 通道独立：仅改变通道 0，其他通道输出不变
    x2 = x.clone()
    x2[:, 0] += 1.0
    with torch.no_grad():
        y2 = m(x2)
    assert torch.allclose(y[:, 1:], y2[:, 1:], atol=1e-5)
    assert not torch.allclose(y[:, 0], y2[:, 0])


def test_itransformer_cross_variable_attention():
    m = iTransformer(n_vars=2 * N_TURB, horizon=HORIZON, seq_len=SEQ_LEN)
    m.eval()
    x = torch.randn(2, 2 * N_TURB, SEQ_LEN)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 2 * N_TURB, HORIZON)
    # 变量维注意力生效：扰动协变量 token，功率输出应变化
    x2 = x.clone()
    x2[:, N_TURB + 1] += 3.0
    with torch.no_grad():
        y2 = m(x2)
    assert not torch.allclose(y[:, 0], y2[:, 0], atol=1e-6)


def test_dlinear_shape():
    m = DLinear(3, HORIZON, SEQ_LEN)
    y = m(torch.randn(4, 3, SEQ_LEN))
    assert y.shape == (4, 3, HORIZON)


def test_anomaly_transformer_recon_and_assdis():
    m = AnomalyTransformer(3, SEQ_LEN, d_model=32)
    x = torch.randn(2, SEQ_LEN, 3)
    x_hat, assdis = m(x)
    assert x_hat.shape == x.shape
    assert assdis.shape == (2,)
    assert (assdis >= -1e-6).all()          # KL(P‖S) 非负
    loss, recon = anomaly_loss(x, x_hat, assdis)
    assert torch.isfinite(loss) and torch.isfinite(recon)


def test_make_dataset_boundaries():
    P = np.zeros((160, N_TURB), dtype=np.float32)
    t_tr = make_dataset(P, None, n_split=128, phase="train")
    t_ev = make_dataset(P, None, n_split=128, phase="eval")
    assert t_tr[0] == SEQ_LEN - 1 and t_tr[-1] == 127
    assert t_ev[0] == 128 and t_ev[-1] == 160 - HORIZON - 1


def test_batch_inputs_shapes_and_alignment():
    arr = _synth()
    P, Z = arr["P"], arr["Z"]
    z_m, z_s = np.zeros(2), np.ones(2)
    ts = np.array([SEQ_LEN, SEQ_LEN + 5])
    x_farm, x_turb, y = batch_inputs(P, Z, z_m, z_s, ts, "cpu")
    assert x_farm.shape == (2, N_TURB + 2, SEQ_LEN)
    assert x_turb.shape == (N_TURB, 2, 3, SEQ_LEN)
    assert y.shape == (2, N_TURB, HORIZON)
    # 目标对齐：y[b, i, 0] = P[t+1, i] / RATED（未除 RATED 检查原始对齐）
    from exp.pipelines.run_a4_ablation import RATED_KW
    b, i = 0, 2
    assert np.isclose(float(y[b, i, 0]), P[ts[b] + 1, i] / RATED_KW, rtol=1e-5)
    # 输入窗末点 = t
    assert np.isclose(float(x_farm[b, i, -1]), P[ts[b], i] / RATED_KW, rtol=1e-5)


def test_score_persistence_consistency():
    rng = np.random.default_rng(1)
    # 常数时间维功率 → 完美持续型 NMAE=0
    p0 = np.abs(rng.standard_normal((20, N_TURB))) * 500 + 500
    p_meas = np.repeat(p0[:, :, None], HORIZON, axis=2)
    p_hat = np.repeat(p_meas[:, :, :1], HORIZON, axis=2)
    s = score(p_hat, p_meas)
    assert s["nmae_h1"] == 0.0 and s["nmae_h6"] == 0.0
    # 单机口径与手算一致（h1/h6 平均）
    per_hand = np.abs(p_hat - p_meas).mean(0)[:, [0, -1]].mean(1) \
        / p_meas.mean(0)[:, [0, -1]].mean(1)
    assert np.allclose(np.array(s["per_turbine_nmae"].split(";"), float),
                       per_hand, atol=1e-6)
