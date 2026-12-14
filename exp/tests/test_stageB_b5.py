# -*- coding: utf-8 -*-
"""B5 CARE 预警模块单测（care_protocol / nbm / identifiability）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.detect import care_protocol as cp  # noqa: E402
from exp.pgwm.detect.identifiability import (  # noqa: E402
    ci_width_formula, identifiability_check, irls_logistic)
from exp.pgwm.detect.nbm import (NormalBehaviorModel,  # noqa: E402
                                 power_plausibility_mask)

RNG = np.random.default_rng(2026)


# ------------------------------------------------------------ 协议基础
def test_f_beta_basic():
    g = np.array([1, 1, 1, 0, 0])
    p = np.array([1, 0, 1, 1, 0])
    tp, fn, fp = 2, 1, 1
    b = 0.5
    expect = (1 + b * b) * tp / ((1 + b * b) * tp + b * b * fn + fp)
    assert cp.f_beta(g, p) == pytest.approx(expect)
    assert cp.f_beta(g, g) == pytest.approx(1.0)
    assert cp.f_beta(g, np.zeros_like(g)) == 0.0


def test_acc_normal():
    g = np.zeros(10, dtype=int)
    p = np.array([0] * 8 + [1] * 2)
    assert cp.acc_normal(g, p) == pytest.approx(0.8)


def test_criticality_algorithm():
    # 正常状态连续报警递增；无报警衰减；abnormal 状态点计数冻结
    pred = np.array([1, 1, 1, 0, 1, 1], dtype=int)
    sn = np.ones(6, dtype=bool)
    c = cp.criticality(pred, sn)
    assert list(c) == [1, 2, 3, 2, 3, 4]
    # abnormal 状态点：既不增也不减
    sn2 = np.array([True, False, True, True, True, True])
    c2 = cp.criticality(pred, sn2)
    assert list(c2) == [1, 1, 2, 1, 2, 3]
    # 下限 0
    c3 = cp.criticality(np.array([0, 0, 1]), np.ones(3, dtype=bool))
    assert list(c3) == [0, 0, 1]


def test_first_alarm():
    crit = np.array([0, 10, 71, 72, 73])
    assert cp.first_alarm_id(crit) == 3
    assert cp.first_alarm_id(np.array([0, 1, 2])) is None


def test_weighted_score():
    m = 100
    event = np.zeros(200, dtype=bool)
    event[:m] = True
    # 全程检测 → WS = 1（前半权重 1 命中 + 后半渐减权重命中）
    pred_all = np.zeros(200, dtype=bool)
    pred_all[:] = True
    assert cp.weighted_score(pred_all, event) == pytest.approx(1.0)
    # 只在事件末端检测 → 权重趋 0
    pred_end = np.zeros(200, dtype=bool)
    pred_end[m - 1] = True
    assert cp.weighted_score(pred_end, event) == pytest.approx(0.0, abs=1e-6)
    # 只在事件前半检测 → 分母含全事件权重（论文式 3），前半命中全权重 1
    pred_head = pred_all.copy()
    pred_head[m // 2:] = False
    r = np.arange(m) / max(m - 1, 1)
    w = np.where(r <= 0.5, 1.0, 2.0 * (1.0 - r))
    expect = w[: m // 2].sum() / w.sum()
    assert cp.weighted_score(pred_head, event) == pytest.approx(expect)
    # 区间外检测不计
    pred_out = np.zeros(200, dtype=bool)
    pred_out[m:] = True
    assert cp.weighted_score(pred_out, event) == 0.0


def test_lead_time():
    # event_end=6000，报警在 4320（=288h 前... 校验换算）
    assert cp.lead_time_hours(4320, 6000) == pytest.approx((6000 - 4320) * 10 / 60)
    assert cp.lead_time_hours(None, 6000) == 0.0
    assert cp.lead_time_hours(6100, 6000) < 0  # 迟报为负（诚实口径）


def test_auc_mw():
    pos = np.array([5.0, 6.0, 7.0])
    neg = np.array([1.0, 2.0, 3.0])
    assert cp.auc_mw(pos, neg) == pytest.approx(1.0)
    assert cp.auc_mw(neg, pos) == pytest.approx(0.0)
    assert cp.auc_mw(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)
    assert np.isnan(cp.auc_mw(pos, np.array([])))


def test_care_aggregate_special_cases():
    # 全部未报警 → CARE = 0
    per = [{"label": "anomaly", "f_beta": 0.9, "ws": 0.9, "alarm": False, "acc": 0.0},
           {"label": "normal", "f_beta": 0.0, "ws": 0.0, "alarm": False, "acc": 0.99}]
    r = cp.care_aggregate(per)
    assert r["CARE"] == 0.0
    # acc < 0.5 → CARE = acc
    per2 = [{"label": "anomaly", "f_beta": 0.9, "ws": 0.9, "alarm": True, "acc": 0.0},
            {"label": "normal", "f_beta": 0.0, "ws": 0.0, "alarm": False, "acc": 0.4}]
    assert cp.care_aggregate(per2)["CARE"] == pytest.approx(0.4)
    # 正常路径：WA = (F+WS+EF+2·Acc)/5
    per3 = [{"label": "anomaly", "f_beta": 1.0, "ws": 1.0, "alarm": True, "acc": 0.0},
            {"label": "normal", "f_beta": 0.0, "ws": 0.0, "alarm": False, "acc": 1.0}]
    r3 = cp.care_aggregate(per3)
    assert r3["EF_beta"] == pytest.approx(1.0)
    assert r3["CARE"] == pytest.approx((1 + 1 + 1 + 2) / 5)


# ------------------------------------------------------------ NBM
def _synth(n=4000, d=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d))
    cov = A @ A.T / d + np.eye(d)
    L = np.linalg.cholesky(cov)
    return (rng.normal(size=(n, d)) @ L.T).astype(np.float32)


def test_nbm_detects_mean_shift():
    Xtr = _synth()
    nbm = NormalBehaviorModel().fit(Xtr)
    s_norm = nbm.score(_synth(n=500, seed=1))
    Xan = _synth(n=200, seed=2).copy()
    Xan[:, :3] += 4.0  # 注入均值漂移故障
    s_an = nbm.score(Xan)
    assert np.median(s_an) > np.quantile(s_norm, 0.99)
    # AUC 强分离（χ² 尾部有少量重叠，0.95 线足够）
    assert cp.auc_mw(s_an, s_norm) > 0.95


def test_nbm_handles_constant_and_winsorize():
    X = _synth(n=1000, seed=3)
    X[:, 0] = 1.0           # 常数通道
    X[0, 1] = -1e4          # 哨兵式极端值
    nbm = NormalBehaviorModel().fit(X)
    s = nbm.score(X)
    assert np.isfinite(s).all()
    # winsorize 后极端值分数不应爆炸：更极端的哨兵值 clip 到同一界 → 同分
    X2 = X.copy()
    X2[0, 1] = -1e6
    assert nbm.score(X2)[0] == pytest.approx(s[0], rel=1e-6)


def test_plausibility_mask():
    ws = np.array([5.0, 5.0, 5.0, np.nan, 1.0])
    pw = np.array([0.0, 0.5, np.nan, 0.0, 0.0])
    m = power_plausibility_mask(ws, pw)
    assert list(m) == [False, True, True, True, True]


# ------------------------------------------------------------ P8 可辨识性
def test_irls_recovers_coefficients():
    rng = np.random.default_rng(7)
    n = 20000
    X = rng.normal(size=(n, 2))
    eta = 0.8 * X[:, 0] - 0.5 * X[:, 1]
    p = 1 / (1 + np.exp(-eta))
    y = (rng.uniform(size=n) < p).astype(float)
    beta, _ = irls_logistic(np.column_stack([np.ones(n), X]), y)
    assert beta[1] == pytest.approx(0.8, abs=0.05)
    assert beta[2] == pytest.approx(-0.5, abs=0.05)


def test_ci_width_formula():
    n, p_bar = 1000, 0.1
    w = ci_width_formula(n, p_bar)
    assert w == pytest.approx(2 * 1.959963985 / np.sqrt(1000 * 0.1 * 0.9))
    assert ci_width_formula(4000, p_bar) == pytest.approx(w / 2)  # 4× 样本 → 1/2 宽


def test_identifiability_check_ratio_reasonable():
    rng = np.random.default_rng(11)
    n_ev, n_ctrl = 200, 2000
    # 协变量对事件有真实弱效应
    Xc = rng.normal(size=(n_ctrl, 3))
    Xe = rng.normal(size=(n_ev, 3)) + np.array([0.2, 0.0, -0.2])
    Z = np.vstack([Xe, Xc])
    y = np.r_[np.ones(n_ev), np.zeros(n_ctrl)]
    Zs = (Z - Z.mean(0)) / Z.std(0)
    res = identifiability_check(Zs, y)
    assert res["n_events"] == n_ev
    # 大样本下观测 CI 宽度应接近公式预测（数量级一致）
    assert 0.3 < res["ratio_median"] < 3.0
