# -*- coding: utf-8 -*-
"""B5: CARE to Compare 官方评测协议 + G2 门指标（AUC / 提前预警时间）。

协议来源：Gück et al., arXiv:2404.10320v1 (2024) §4.1。

与 SR2 执行计划 §3-B5 的口径修正（诚实记录，见 results/B5_care_warning.md）：
1. CARE 数据集实测为 **44 异常 + 51 正常**（论文 §0/摘要原文 "44 labeled time
   frames for anomalies ... 51 time series representing normal behavior"），
   计划文档写 45/50 系笔误；
2. 异常区间终点 = 故障起点（论文 §3.1 需求 7："The anomaly end is the start
   of a turbine fault"）。实测多个数据集的事件起点恰在 prediction 边界
   （event_start_id == train 段末尾+1），event_start 之前无观测窗口，故 G2 门
   的"提前量 ≥ 48h"操作化定义为：**lead = event_end − 首次报警时刻**（报警由
   criticality 机制触发，须在 prediction 段内），即报警领先于故障发生的时长；
3. 评分只在"正常状态"数据点上计算（status_type_id ∈ {0, 2}，论文表 3.3）：
   abnormal 状态点（降容/维护/故障停机/其他）由机组状态系统覆盖，对预测性
   维护无意义且极易被检出（论文 §4.1.1 Coverage 段）。

status_type_id 语义（论文表 3.3）：
  0 正常运行（计正常）/ 1 降容（否）/ 2 待机（计正常）/ 3 维护（否）
  4 故障停机（否）/ 5 其他（系统测试/结冰/应急供电，否）
"""

from __future__ import annotations

import numpy as np

# 论文表 3.3：Considered Normal == True 的状态码
NORMAL_STATUS = (0, 2)
# 论文 §4.1.1 Reliability：criticality 事件报警阈值（72 步 ≈ 12h 连续报警）
CRITICALITY_THRESHOLD = 72
# 论文默认 beta = 1/2（精度权重高于召回，惩罚误报）
BETA = 0.5
# CARE 聚合权重：omega = (1, 1, 1, 2)——正常数据集与异常数据集等权
WEIGHTS = (1.0, 1.0, 1.0, 2.0)
DT_HOURS = 10.0 / 60.0  # 网格步长（小时）


# ---------------------------------------------------------------- 基础指标
def f_beta(g: np.ndarray, p: np.ndarray, beta: float = BETA) -> float:
    """论文式 (1) 的 F_beta。g/p 为 {0,1} 点级真值/预测。"""
    g = np.asarray(g, dtype=bool)
    p = np.asarray(p, dtype=bool)
    tp = int(np.sum(g & p))
    fn = int(np.sum(g & ~p))
    fp = int(np.sum(~g & p))
    denom = (1 + beta * beta) * tp + beta * beta * fn + fp
    if denom == 0:
        return 0.0
    return (1 + beta * beta) * tp / denom


def acc_normal(g: np.ndarray, p: np.ndarray) -> float:
    """论文式 (2)：正常数据集上的 tn/(tn+fp)（无 tp/fn）。"""
    g = np.asarray(g, dtype=bool)
    p = np.asarray(p, dtype=bool)
    tn = int(np.sum(~g & ~p))
    fp = int(np.sum(~g & p))
    denom = tn + fp
    if denom == 0:
        return 0.0
    return tn / denom


def criticality(pred: np.ndarray, status_normal: np.ndarray) -> np.ndarray:
    """论文 Algorithm 1。

    pred: {0,1} 点级异常预测；status_normal: bool，True=正常状态点。
    abnormal 状态点上计数器保持不变（既不增也不减）。
    返回长度 N 的 criticality 序列。
    """
    pred = np.asarray(pred, dtype=bool)
    status_normal = np.asarray(status_normal, dtype=bool)
    n = len(pred)
    crit = np.zeros(n, dtype=np.int64)
    c = 0
    for i in range(n):
        if status_normal[i]:
            if pred[i]:
                c += 1
            else:
                c = max(c - 1, 0)
        # abnormal 状态点：c 不变
        crit[i] = c
    return crit


def first_alarm_id(crit: np.ndarray, threshold: int = CRITICALITY_THRESHOLD):
    """首次事件报警（criticality 首次越过阈值）的索引；无报警返回 None。"""
    idx = np.flatnonzero(np.asarray(crit) >= threshold)
    return int(idx[0]) if len(idx) else None


def weighted_score(pred: np.ndarray, event_mask: np.ndarray) -> float:
    """论文式 (3) WS（Earliness 子分，Numenta 加权分改造）。

    事件区间内：前半程权重 1，后半程线性降至 0（w = 2·(1−r)，r∈[0.5,1] 为
    事件内相对位置）。所有命中点按权重累加。区间外检测不计。
    """
    pred = np.asarray(pred, dtype=bool)
    event_mask = np.asarray(event_mask, dtype=bool)
    idx = np.flatnonzero(event_mask)
    if len(idx) == 0:
        return 0.0
    m = len(idx)
    # r = i/(m-1)（m=1 时 r=0）；权重：前半 1，后半 2(1-r)
    r = np.arange(m) / max(m - 1, 1)
    w = np.where(r <= 0.5, 1.0, 2.0 * (1.0 - r))
    p_event = pred[idx].astype(float)
    denom = w.sum()
    if denom <= 0:
        return 0.0
    return float((w * p_event).sum() / denom)


def lead_time_hours(alarm_id, event_end_id: int) -> float:
    """G2 门提前量（小时）：event_end（=故障起点）− 首次报警。

    alarm_id 为 None（无报警）→ 0.0 且调用方应以 detected=False 计；
    报警晚于故障起点 → 负值（迟报，诚实计入）。
    """
    if alarm_id is None:
        return 0.0
    return (float(event_end_id) - float(alarm_id)) * DT_HOURS


def auc_mw(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """Mann-Whitney AUC（P(pos > neg) + 0.5·P(=)）。任一侧为空返回 nan。"""
    pos = np.asarray(scores_pos, dtype=float)
    neg = np.asarray(scores_neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=float)
    sorted_s = all_s[order]
    # 平均秩处理并列
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


# ------------------------------------------------------------ CARE 聚合
def care_aggregate(per_ds: list[dict]) -> dict:
    """论文式 (4)(5)：由逐数据集指标聚合 CARE 分。

    per_ds 每项需含：label ('anomaly'|'normal')、f_beta、ws、alarm(bool)、
    acc（仅 normal 数据集有意义）。
    返回 F_beta_bar / WS_bar / Acc_bar / EF_beta / CARE。
    """
    anom = [d for d in per_ds if d["label"] == "anomaly"]
    norm = [d for d in per_ds if d["label"] == "normal"]
    f_bar = float(np.mean([d["f_beta"] for d in anom])) if anom else 0.0
    ws_bar = float(np.mean([d["ws"] for d in anom])) if anom else 0.0
    acc_bar = float(np.mean([d["acc"] for d in norm])) if norm else 0.0
    # 事件级 EF_beta：报警↔数据集真标签（全部 95 个数据集）
    g_evt = np.array([1 if d["label"] == "anomaly" else 0 for d in per_ds])
    p_evt = np.array([1 if d.get("alarm", False) else 0 for d in per_ds])
    ef_beta = f_beta(g_evt, p_evt)
    w1, w2, w3, w4 = WEIGHTS
    any_alarm = bool(p_evt.any())
    if not any_alarm:
        care = 0.0
    elif acc_bar < 0.5:
        care = acc_bar
    else:
        care = (w1 * f_bar + w2 * ws_bar + w3 * ef_beta + w4 * acc_bar) / (w1 + w2 + w3 + w4)
    return {"F_beta_bar": f_bar, "WS_bar": ws_bar, "Acc_bar": acc_bar,
            "EF_beta": ef_beta, "CARE": care}
