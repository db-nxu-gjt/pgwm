# -*- coding: utf-8 -*-
"""B4 TSA 四分类机理标签器（执行计划 §3-B4 任务 1）。

从 B2 仿真池波形逐场景构造四分类标签（规则即标签定义，模型从原始波形学习归类）：

    C0 稳定                 —— 二分类 label=0
    C1 暂态功角失稳（首摆）  —— 功角差 spread 少摆快速越 180°（非周期发散）
    C2 振荡失稳（多摆/增幅） —— spread 多次摆动后越 180°，或振荡包络持续增长
    C3 pf39: 电压失稳        —— 机端电压 ut 塌陷且不恢复（主导机理）
       ANDES: 提前数值发散   —— 积分失败（t_end < tf_end，严重失稳的极端形态）

跨数据集 C3 语义差异（ANDES 波形未记录电压通道、PF39 无发散状态字段）在
管线产出 B4_class_schema 表中如实说明。四类 = {C0} ∪ {C1,C2,C3} 与
B2 二分类标签构成完备划分 → binarize(四分类) 与二分类标签一致率可检验。

约定：
  * ANDES 波形 payload = (t[T], delta[n_gen,T] rad, omega[n_gen,T], Pe[n_gen,T])，
    delta 为转子角（相对公共参考），spread(t) = max_gen(delta) - min_gen(delta)（度）；
  * PF39 波形 X[T=60, 50] 通道块序 = [P(0:10), ut(10:20), ie(20:30),
    xspeed(30:40), firel(40:50)]（10 机 × 5 量，块内按机号），firel 为相对 G02 角差（度）。
"""
from __future__ import annotations

import numpy as np

# 类别 id（稳定/功角/振荡/电压|发散）
C_STABLE, C_ANGLE, C_OSC, C_THIRD = 0, 1, 2, 3
CLASS_NAMES = ("stable", "angle", "oscillatory", "voltage_or_divergence")

# ---- ANDES 规则参数（B4-0 探测标定，见 results/B4_class_schema.md）
SPREAD_180 = 180.0        # 与 B2/PLSA 失稳判据同口径（单机角度行程 >180° = 失稳）
ANDES_TF_END = 5.0        # 计划仿真总时长（秒）；t_end 显著小于 = 数值发散
SWING_TOL_DEG = 30.0      # 摆动计数：相邻局部极值差 ≤ 该值不算一次完整摆动

# ---- PF39 规则参数
PF39_V_MIN = 0.75         # ut 塌陷阈值（p.u.），持续到窗末不恢复 → 电压失稳
PF39_OSC_MIN_SWINGS = 3   # xspeed 摆动次数 ≥3 且包络不衰减 → 振荡主导


# ------------------------------------------------------------------ helpers
def count_swings(x: np.ndarray, tol: float) -> int:
    """1D 序列的「完整摆动」次数：上升-回落超过 tol 的峰计数（抗噪简化：
    相邻局部极值差 > tol 记一次）。"""
    if len(x) < 3:
        return 0
    d = np.diff(x)
    sign = np.sign(d)
    sign[sign == 0] = 1
    turns = np.flatnonzero(np.diff(sign) != 0) + 1  # 局部极值点位置
    if len(turns) < 2:
        return 0
    ext = x[turns]
    return int(max(0, len(ext) - 1 - int(np.sum(np.abs(np.diff(ext)) <= tol))))


def envelope_growth(x: np.ndarray) -> float:
    """振荡包络增长比 = 后半窗峰均值 / 前半窗峰均值（>1 增幅, <1 衰减）。"""
    if len(x) < 4:
        return 1.0
    h = len(x) // 2
    a, b = np.abs(x[:h]), np.abs(x[h:])
    pa = a.max() if a.size and np.isfinite(a).any() else 0.0
    pb = b.max() if b.size and np.isfinite(b).any() else 0.0
    if pa < 1e-9:
        return np.inf if pb > 1e-9 else 1.0
    return float(pb / pa)


# ------------------------------------------------------------------ ANDES
def andes_mechanism_stats(payload: tuple, status: str | None = None) -> dict:
    """ANDES payload → 机理统计量。

    payload = (t[T], delta[T, n_gen] rad, omega[T, n_gen], Pe[T, n_gen])
    （ss.dae.ts.y[:, addr] 按行取时间 → [T, n_gen]，与 B2/PLSA sim_label 同口径）
    status：仿真状态字段（'ok'/'diverged'）；给出时以 status 判定发散，
    否则按 t_end < tf_end 容差判定。
    口径：
        spread(t) = rad2deg( max_g delta - min_g delta )   机间角差轨迹 [T]
        spread_max = max_t spread(t)                        = B2 manifest spread_deg
    返回 dict: diverged / t_end / spread_max / t180 / swings_before_180 /
               omega_env_growth
    """
    t, delta, omega, _Pe = payload
    t_end = float(t[-1])
    if status is not None:
        diverged = status == "diverged"
    else:
        diverged = t_end < ANDES_TF_END - 1e-6
    s = np.rad2deg(delta.max(axis=1) - delta.min(axis=1))        # [T] 机间角差
    spread_max = float(s.max())
    over = np.flatnonzero(s > SPREAD_180)
    if over.size:
        t180 = float(t[over[0]])
        swings = count_swings(s[: over[0] + 1], SWING_TOL_DEG)
    else:
        t180 = np.inf
        swings = count_swings(s, SWING_TOL_DEG)
    # 振荡包络：omega 去机间公共模式后的峰包络增长（取全部机组最大）
    om = omega - omega.mean(axis=1, keepdims=True)
    env = max(envelope_growth(om[:, g]) for g in range(om.shape[1])) \
        if om.size else 1.0
    return {
        "diverged": bool(diverged),
        "t_end": t_end,
        "spread_max": spread_max,          # 与 B2 manifest spread_deg 同口径
        "t180": t180,
        "swings_before_180": int(swings),
        "omega_env_growth": float(env),
    }


def andes_classify(stats: dict) -> int:
    """ANDES 机理四分类规则（不稳定场景优先级：发散 > 首摆 > 振荡）。

    与 B2 二分类一致：C≠0 ⇔ (diverged 或 spread_max>180°)，完备划分。
    """
    if stats["diverged"]:
        return C_THIRD
    if stats["spread_max"] <= SPREAD_180:
        return C_STABLE
    # 越过 180°：≤1 次完整摆回快速越限 = 首摆功角失稳，多摆 = 振荡失稳
    return C_ANGLE if stats["swings_before_180"] <= 1 else C_OSC


# ------------------------------------------------------------------ PF39
PF39_UT, PF39_XS, PF39_FA = 10, 30, 40  # 通道块起始列（ut / xspeed / firel）


def pf39_mechanism_stats(X: np.ndarray) -> dict:
    """PF39 单场景波形 [60, 50] → 机理统计量。"""
    ut = X[:, PF39_UT:PF39_UT + 10]
    xs = X[:, PF39_XS:PF39_XS + 10]
    fa = X[:, PF39_FA:PF39_FA + 10]
    # 电压塌陷：全部机组的最小 ut，且窗末仍低（不恢复）
    v_min_traj = ut.min(axis=1)                     # 每时刻全网最低 ut [T]
    collapsed = v_min_traj < PF39_V_MIN
    v_collapsed = bool(collapsed.any())
    v_recovered = bool(v_min_traj[-5:].mean() >= PF39_V_MIN) if collapsed.any() else False
    # 角发散：相对 G02 角差绝对值最大值（度）
    ang_max = float(np.abs(fa).max())
    ang_last = float(np.abs(fa[-1]).max())
    # 振荡：xspeed 去均值包络增长 + 摆动次数（全网最大）
    xs0 = xs - xs.mean(axis=0, keepdims=True)
    env = max(envelope_growth(xs0[:, g]) for g in range(xs0.shape[1]))
    sw = max(count_swings(xs0[:, g], 0.01) for g in range(xs0.shape[1]))
    return {
        "v_min": float(v_min_traj.min()),
        "v_collapsed": v_collapsed,
        "v_recovered": v_recovered,
        "angle_max_deg": ang_max,
        "angle_last_deg": ang_last,
        "xspeed_env_growth": float(env),
        "xspeed_swings": int(sw),
    }


def pf39_classify(stable: bool, stats: dict) -> int:
    """PF39 机理四分类规则（优先级：稳定 > 电压塌陷不恢复 > 振荡 > 功角）。

    stable 来自 PF39 原生二分类标签（其判据未公开，作为稳定/失稳边界），
    机理归类仅作用于失稳场景；与二分类构成完备划分。
    """
    if stable:
        return C_STABLE
    if stats["v_collapsed"] and not stats["v_recovered"]:
        return C_THIRD
    if stats["xspeed_swings"] >= PF39_OSC_MIN_SWINGS and \
            stats["xspeed_env_growth"] >= 1.0:
        return C_OSC
    return C_ANGLE
