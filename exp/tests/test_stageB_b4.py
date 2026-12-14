# -*- coding: utf-8 -*-
"""B4 TSA 四分类模块单测（labels / model / features）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.tsa.labels import (  # noqa: E402
    C_ANGLE, C_OSC, C_STABLE, C_THIRD, andes_classify, andes_mechanism_stats,
    count_swings, envelope_growth, pf39_classify, pf39_mechanism_stats)
from exp.pgwm.tsa.features import andes_window  # noqa: E402
from exp.pgwm.tsa.model import (  # noqa: E402
    TSA4Head, class_weight_from_counts, confusion_matrix, ece_score,
    focal_loss, macro_f1, macro_ovr_auc)

FS = 60  # Hz


def _andes_payload(delta: np.ndarray, omega: np.ndarray | None = None,
                   t_end: float = 5.0, n_gen: int = 4):
    T = delta.shape[0]
    t = np.arange(T, dtype=np.float32) / FS
    om = np.zeros_like(delta) if omega is None else omega
    return (t, delta.astype(np.float32), om.astype(np.float32),
            np.zeros_like(delta, dtype=np.float32)), t_end


# ---------------------------------------------------------------- labels
def test_count_swings_basic():
    assert count_swings(np.array([0.0, 1.0, 2.0, 3.0]), 0.5) == 0      # 单调
    assert count_swings(np.array([0.0, 2.0, 0.2, 2.2, 0.1]), 0.5) == 2  # 两个回落
    assert count_swings(np.array([1.0, 1.0, 1.0]), 0.5) == 0            # 常数
    assert count_swings(np.array([0.0, 0.1]), 0.5) == 0                 # 过短


def test_envelope_growth_direction():
    t = np.arange(200) / FS
    growing = 0.1 * (1 + t) * np.sin(2 * np.pi * 2 * t)
    decaying = 0.1 * (2 - t / 100) * np.sin(2 * np.pi * 2 * t)
    assert envelope_growth(growing) > 1.5
    assert envelope_growth(decaying) < 1.0
    assert envelope_growth(np.zeros(10)) == 1.0


def test_andes_stats_spread_matches_sim_label():
    """spread_max 与 B2/PLSA sim_label 口径逐位一致（[T, n_gen] 布局）。"""
    rng = np.random.default_rng(0)
    delta = rng.normal(0.5, 0.3, size=(301, 4))
    payload, _ = _andes_payload(delta)
    from exp.pipelines.plsa_loader import sim_label
    st = andes_mechanism_stats(payload)
    lab_b2, spread_b2 = sim_label((0, "ok", payload))
    assert lab_b2 == (1 if st["spread_max"] > 180 else 0)
    assert abs(st["spread_max"] - spread_b2) < 1e-3


def test_andes_classify_mechanisms():
    T = 301
    t = np.arange(T) / FS
    # 稳定：小幅噪声
    rng = np.random.default_rng(1)
    delta = 0.5 + 0.02 * rng.normal(size=(T, 4))
    payload, _ = _andes_payload(delta)
    st = andes_mechanism_stats(payload)
    assert andes_classify(st) == C_STABLE

    # 首摆功角失稳：机间角差单调越 180°（无回落）
    s = np.linspace(40, 260, T)                     # 目标 spread 轨迹（度）
    s_rad = np.deg2rad(s)
    delta = np.column_stack([s_rad / 2, -s_rad / 2, np.zeros(T), np.zeros(T)])
    payload, _ = _andes_payload(delta)
    st = andes_mechanism_stats(payload)
    assert st["swings_before_180"] <= 1
    assert andes_classify(st) == C_ANGLE

    # 振荡失稳：越限前多次摆动（>30° 回落）
    s = np.array([50, 120, 60, 140, 70, 160, 80, 200] + [200] * (T - 8),
                 dtype=float)
    s_rad = np.deg2rad(s)
    delta = np.column_stack([s_rad / 2, -s_rad / 2, np.zeros(T), np.zeros(T)])
    payload, _ = _andes_payload(delta)
    st = andes_mechanism_stats(payload)
    assert st["swings_before_180"] >= 2
    assert andes_classify(st) == C_OSC

    # 发散：status=diverged
    payload, _ = _andes_payload(np.zeros((120, 4)))
    st = andes_mechanism_stats(payload, status="diverged")
    assert st["diverged"] and andes_classify(st) == C_THIRD


def test_pf39_classify_mechanisms():
    T, NG = 60, 10

    def mk(ut, xs, fa=None):
        X = np.zeros((T, 50), dtype=np.float32)
        X[:, 10:20] = ut
        X[:, 30:40] = xs
        if fa is not None:
            X[:, 40:50] = fa
        return pf39_mechanism_stats(X)

    # 稳定 → C0（稳定判断来自原生标签）
    st = mk(np.full((T, NG), 1.0), np.full((T, NG), 0.01))
    assert pf39_classify(True, st) == C_STABLE
    # 电压塌陷不恢复 → C3
    ut = np.full((T, NG), 0.9); ut[20:] = 0.6
    st = mk(ut, np.full((T, NG), 0.01))
    assert pf39_classify(False, st) == C_THIRD
    # 塌陷后恢复 + 无振荡 → C1（角摆主导）
    ut = np.full((T, NG), 0.9); ut[20:30] = 0.6
    st = mk(ut, np.full((T, NG), 0.01))
    assert pf39_classify(False, st) == C_ANGLE
    # 塌陷后恢复 + 增幅振荡 ≥3 摆 → C2
    tt = np.arange(T) / 100
    xs = 0.05 * (0.5 + tt) * np.sin(2 * np.pi * 5 * tt)
    st = mk(ut, np.tile(xs[:, None], (1, NG)))
    assert st["xspeed_swings"] >= 3 and st["xspeed_env_growth"] >= 1.0
    assert pf39_classify(False, st) == C_OSC


# ---------------------------------------------------------------- model
def test_focal_loss_matches_ce_when_gamma0():
    torch.manual_seed(0)
    logits = torch.randn(32, 4)
    y = torch.randint(0, 4, (32,))
    w = torch.ones(4)
    assert torch.allclose(focal_loss(logits, y, gamma=0.0, weight=w),
                          torch.nn.functional.cross_entropy(logits, y, weight=w),
                          atol=1e-6)
    assert focal_loss(logits, y, gamma=2.0, weight=w) >= 0


def test_class_weight_inverse_freq():
    w = class_weight_from_counts(np.array([400, 200, 100, 0]))
    assert w[0] < w[1] < w[2]           # 越稀有权重越大
    assert torch.isfinite(w).all() and abs(w.mean().item() - 1.0) < 1e-6


def test_tsa4head_shapes_and_mask():
    torch.manual_seed(0)
    m = TSA4Head(n_channels=8)
    x = torch.randn(3, 60, 8)
    mask = torch.ones(3, 60)
    assert m(x, mask).shape == (3, 4)
    mask2 = mask.clone(); mask2[0, 30:] = 0          # 部分填充
    out = m(x, mask2)
    assert torch.isfinite(out).all()
    # 全零掩码（极端情形）仍有限（分母 clamp）
    assert torch.isfinite(m(x, torch.zeros(3, 60))).all()
    # 卷积边界会感知填充区取值（已知的近似，不要求严格不变性）；
    # 此处仅验证掩码池化使填充占比 >50% 时输出有界
    mask3 = mask.clone(); mask3[:, 10:] = 0
    assert torch.isfinite(m(x, mask3)).all()


def test_metrics_ece_f1_auc():
    y = np.array([0, 0, 1, 2, 3, 1])
    pred = np.array([0, 1, 1, 2, 3, 0])
    assert macro_f1(y, pred) >= 0 and macro_f1(y, pred, present_only=True) >= \
        macro_f1(y, pred)
    cm = confusion_matrix(y, pred)
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm.sum() == len(y)
    # 完美校准：one-hot 正确预测 → ECE=0
    probs = np.eye(4)[y]
    assert ece_score(probs, y) < 1e-9
    # 过度自信且错误 → ECE > 0
    probs_bad = np.full((len(y), 4), 0.05)
    probs_bad[np.arange(len(y)), (y + 1) % 4] = 0.85
    assert ece_score(probs_bad, y) > 0.1
    # OvR AUC：完美排序 = 1
    probs = np.eye(4)[y] * 0.9 + 0.02
    assert macro_ovr_auc(y, probs) > 0.99


def test_stratified_split_preserves_classes():
    from exp.pipelines.run_b4_tsa import stratified_split
    y = np.repeat(np.arange(4), [900, 300, 50, 10])
    itr, iva, ite = stratified_split(y)
    assert len(set(itr) & set(iva)) == 0 and len(set(itr) & set(ite)) == 0
    assert len(itr) + len(iva) + len(ite) == len(y)
    for idx in (itr, iva, ite):
        for c in range(4):
            assert (y[idx] == c).sum() >= 1    # 每类每段非空


# ---------------------------------------------------------------- features
def test_andes_window_normal_and_diverged():
    T, NG = 301, 3
    t = np.arange(T, dtype=np.float32) / FS
    payload = (t, np.full((T, NG), 1.0, np.float32),
               np.full((T, NG), 2.0, np.float32),
               np.zeros((T, NG), np.float32))
    X, mask = andes_window(payload, dur_s=0.2)       # 清除 1.2s → 窗 1.0-2.2s
    assert X.shape == (116, 9) and mask.shape == (116,)   # [delta|omega|Pe]×3
    i0 = int(np.searchsorted(t, 1.0 - 1e-6))
    i1 = int(np.searchsorted(t, 2.2 - 1e-6))
    assert mask[: i1 - i0].all() and not mask[i1 - i0:].any()
    np.testing.assert_allclose(X[0, :3], 1.0, atol=1e-6)   # delta 块
    np.testing.assert_allclose(X[0, 3:6], 2.0, atol=1e-6)  # omega 块
    np.testing.assert_allclose(X[0, 6:], 0.0, atol=1e-6)   # Pe 块
    # 发散：数据止于 1.5s → 有效 30 步 + 边缘复制
    payload2 = (t[:90], np.full((90, NG), 1.0, np.float32),
                np.full((90, NG), 2.0, np.float32),
                np.zeros((90, NG), np.float32))
    X2, mask2 = andes_window(payload2, dur_s=0.2)
    assert mask2.sum() == 30
    np.testing.assert_allclose(X2[30:], np.repeat(X2[29][None, :], 86, axis=0),
                               atol=1e-5)


def test_andes_window_sanitizes_nonfinite():
    """发散场景 inf/NaN 波形 → ±1e3 截断 + NaN 置 0（float16 不溢出）。"""
    T, NG = 301, 2
    t = np.arange(T, dtype=np.float32) / FS
    delta = np.full((T, NG), 1.0, np.float32)
    delta[100:, :] = np.inf                       # 清除后发散爆炸
    delta[80:90, 0] = np.nan
    payload = (t, delta, np.zeros((T, NG), np.float32),
               np.zeros((T, NG), np.float32))
    X, mask = andes_window(payload, dur_s=0.2)
    assert np.isfinite(X).all() and np.abs(X).max() <= 1e3
    assert X.astype(np.float16).astype(np.float32).max() <= 6.5e4
