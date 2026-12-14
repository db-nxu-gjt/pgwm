# -*- coding: utf-8 -*-
"""B5: CARE 预警 G2 门检验管线。

对 CARE to Compare 全部 95 个数据集（44 异常 + 51 正常，三风场 A/B/C）：
1. 从 SR1 湖仓在线只读拉取（care.wind_farm_{a,b,c}_datasets_{id}，~1 年 10min）；
2. 每数据集训练正常行为模型（train 段正常状态点 + 合理性过滤）→
   prediction 段逐点异常分（PCA-Q 主模型 + IsolationForest 对照）；
3. 官方 CARE 协议评分（F_0.5 / Acc / EF_0.5 / WS / criticality t_c=72）+
   G2 门指标（点级 macro AUC、数据集级 AUC、提前预警时间 lead =
   event_end − 首次报警）；
4. 失败样本 P8 可辨识性检查（协变量 CI 宽度 vs 样本量公式）；
5. 产出 results/B5_care_warning.{csv,md}、B5_care_per_dataset.csv、
   B5_care_sensitivity.csv、B5_p8_identifiability.{csv,md}。

断点续跑：每数据集分数缓存至 data/stageB/care_scores/{farm}_{eid}.parquet
（派生分数，非原始数据复制；原始数据仍只读自湖仓）。缓存命中时跳过湖仓读取。

用法：
    python exp/pipelines/run_b5_care.py            # 全量
    python exp/pipelines/run_b5_care.py --refresh  # 忽略缓存重算
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pgwm.detect import care_protocol as cp  # noqa: E402
from exp.pgwm.detect.identifiability import identifiability_check  # noqa: E402
from exp.pgwm.detect.nbm import (IsolationForestBaseline,  # noqa: E402
                                 NormalBehaviorModel, RegressionNBM,
                                 power_plausibility_mask)

LABELS_FP = SR2_ROOT / "data" / "stageA" / "care_event_labels.parquet"
CACHE_DIR = SR2_ROOT / "data" / "stageB" / "care_scores"
RESULTS = SR2_ROOT / "results"
# 阈值灵敏度：tau = train 分数分位 1-alpha
ALPHA_GRID = (0.001, 0.005, 0.01)
ALPHA_PRIMARY = 0.005
COL_PAT = re.compile(r"^(sensor|wind_speed|power)_\d+_(avg|std)$")


# ------------------------------------------------------------ 数据读取
def _read_dataset(lh, ident: str) -> pd.DataFrame:
    """只读需要的位置列：sensor/wind_speed/power 的 _avg/_std + 元数据列
    （train_test / status_type_id / id）。care 表列名经抽样核对语义正确，
    但仍按 schema 名字精确匹配，不依赖位置猜列。"""
    names = lh.schema_names(ident)
    keep = [n for n in names
            if COL_PAT.match(n) or n in ("train_test", "status_type_id", "id",
                                         "time_stamp")]
    if not any(COL_PAT.match(n) for n in names):
        raise ValueError(f"{ident}: no sensor columns matched")
    tab = lh.cat.load_table(ident)
    df = tab.scan(selected_fields=keep).to_arrow().to_pandas()
    df.columns = keep
    return df


def _angle_channels(lh, farm: str) -> set[str]:
    """feature_description 中 is_angle 的传感器基名（原始角度通道剔除）。"""
    try:
        fd = lh.read(f"care.wind_farm_{farm}_feature_description")
        return set(fd.loc[fd["is_angle"].astype(bool), "sensor_name"])
    except Exception:
        return set()


def _prep_channels(df: pd.DataFrame, angle_base: set[str]) -> pd.DataFrame:
    keep = [c for c in df.columns
            if c.rsplit("_", 1)[0] not in angle_base]
    return df[keep].apply(pd.to_numeric, errors="coerce").astype(np.float32)


def _pick_meta_cols(df_raw: pd.DataFrame) -> dict:
    """协变量列（P8 用）+ 回归驱动列（风速/功率前两路）。"""
    out = {"ws": None, "ws_std": None, "power": None, "temp": None,
           "drivers": []}
    ws_avgs, ws_stds, pw_avgs = [], [], []
    for c in df_raw.columns:
        if c.startswith("wind_speed_") and c.endswith("_avg"):
            ws_avgs.append(c)
        if c.startswith("wind_speed_") and c.endswith("_std"):
            ws_stds.append(c)
        if c.startswith("power_") and c.endswith("_avg"):
            pw_avgs.append(c)
    if ws_avgs:
        out["ws"] = ws_avgs[0]
    if ws_stds:
        out["ws_std"] = ws_stds[0]
    if pw_avgs:
        out["power"] = pw_avgs[0]
    # 驱动变量：最多 2 路风速 + 2 路功率（经典 SCADA NBM 运行点条件）
    out["drivers"] = (ws_avgs[:2] + ws_stds[:1] + pw_avgs[:2])
    return out


def _time_features(rid: np.ndarray, start_ts) -> np.ndarray:
    """日内/季节周期特征 (n,4)。

    CARE prediction 段 time_stamp 为 NaT，但 id 是连续 10min 网格：
    t = train 首个有效时间戳 + (id − id_min)·10min。匿名化只平移了年份，
    周期相位保持一致，故 sin/cos 特征对 train/prediction 同构。
    """
    rid0 = np.nanmin(rid)
    t = pd.to_datetime(start_ts) + pd.to_timedelta(
        (np.nan_to_num(rid, nan=rid0) - rid0) * 10, unit="min")
    hod = t.hour.to_numpy() + t.minute.to_numpy() / 60.0
    doy = t.dayofyear.to_numpy().astype(float)
    return np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                     np.sin(2 * np.pi * doy / 365.25),
                     np.cos(2 * np.pi * doy / 365.25)], axis=1)


def process_dataset(lh, farm: str, eid: int, ev: pd.Series) -> dict:
    """单数据集：读湖仓 → 训练 NBM/IF → 打分 → 缓存逐点分数。"""
    ident = f"care.wind_farm_{farm}_datasets_{eid}"
    df_raw = _read_dataset(lh, ident)
    tt = df_raw["train_test"].to_numpy()
    status = pd.to_numeric(df_raw["status_type_id"], errors="coerce").to_numpy()
    rid = pd.to_numeric(df_raw["id"], errors="coerce").to_numpy()
    status_normal = np.isin(status, cp.NORMAL_STATUS)

    angle_base = _angle_channels(lh, farm)
    X = _prep_channels(df_raw, angle_base)
    meta_cols = _pick_meta_cols(df_raw)

    train_mask = (tt == "train")
    pred_mask = (tt == "prediction")
    # 训练点：正常状态 + 风速-功率合理性过滤
    plaus = np.ones(len(df_raw), dtype=bool)
    if meta_cols["ws"] and meta_cols["power"]:
        ws = pd.to_numeric(df_raw[meta_cols["ws"]], errors="coerce").to_numpy()
        pw = pd.to_numeric(df_raw[meta_cols["power"]], errors="coerce").to_numpy()
        plaus = power_plausibility_mask(ws, pw)
    fit_mask = train_mask & status_normal & plaus

    # 工况条件化 NBM：status 0（生产）与 status 2（怠机）分开建模——
    # 怠机点传感器近静止，全局模型会把"生产 vs 怠机"的工况差误判为异常
    # （B5 诊断教训：全局模型点级 AUC 倒挂）。只用状态信息，不用事件标签。
    Xnp = X.to_numpy()
    st0 = fit_mask & (status == 0)
    st2 = fit_mask & (status == 2)
    use_regime = st2.sum() >= 2000
    nbm0 = NormalBehaviorModel().fit(Xnp[st0])
    nbm2 = NormalBehaviorModel().fit(Xnp[st2]) if use_regime else None

    Xpr = Xnp[pred_mask]
    s_pca = np.zeros(pred_mask.sum())
    pr0 = (status[pred_mask] == 2)
    s0 = nbm0.score(Xpr)
    s_pca[~pr0] = s0[~pr0]
    if nbm2 is not None:
        s_pca[pr0] = nbm2.score(Xpr[pr0])
    else:
        s_pca[pr0] = s0[pr0]
    ifb = IsolationForestBaseline().fit(Xnp[fit_mask])
    s_if = ifb.score(Xpr)

    # 工况回归 NBM（迭代 2 主模型）：逐通道对运行点驱动 + 周期特征回归，
    # 残差 top-k 均值。捕获功率曲线漂移 / 通道相关性断裂，避免全局 Q 稀释。
    drv_cols = [c for c in meta_cols["drivers"] if c in df_raw.columns]
    D = np.column_stack([
        pd.to_numeric(df_raw[c], errors="coerce").to_numpy() for c in drv_cols
    ] + [_time_features(rid, df_raw.loc[train_mask, "time_stamp"].dropna().iloc[0]
                        if train_mask.any() and
                        df_raw.loc[train_mask, "time_stamp"].notna().any() else None)])
    D = np.asarray(D, dtype=np.float64)
    Ytr = Xnp[fit_mask].astype(np.float64)
    Dtr = D[fit_mask]
    rnbm = RegressionNBM().fit(Ytr, Dtr)
    s_reg = rnbm.score(Xnp[pred_mask].astype(np.float64), D[pred_mask])
    s_tr_reg = _rolling_median(rnbm.score(Ytr, Dtr), 6)

    # 平滑（1h 滑动中位）降低单点噪声；train 分数同样平滑后取分位，
    # 保证阈值与打分口径一致
    s_pca_s = _rolling_median(s_pca, 6)
    s_if_s = _rolling_median(s_if, 6)
    s_tr0 = _rolling_median(nbm0.score(Xnp[st0]), 6)
    s_tr = s_tr0
    if nbm2 is not None:
        s_tr2 = _rolling_median(nbm2.score(Xnp[st2]), 6)
        s_tr = np.concatenate([s_tr0, s_tr2])
    s_tr_if = _rolling_median(ifb.score(Xnp[fit_mask]), 6)

    def q(arr, level):
        return float(np.quantile(arr, level))

    cov = {}
    for k in ("ws", "ws_std", "power", "temp"):
        c = meta_cols.get(k)
        cov[k] = (pd.to_numeric(df_raw[c], errors="coerce").to_numpy()
                  if c else np.full(len(df_raw), np.nan))

    out = pd.DataFrame({
        "id": rid[pred_mask],
        "score_pca": s_pca,
        "score_pca_smooth": s_pca_s,
        "score_if": s_if,
        "score_if_smooth": s_if_s,
        "score_reg": s_reg,
        "score_reg_smooth": _rolling_median(s_reg, 6),
        "status_normal": status_normal[pred_mask],
    })
    for k, v in cov.items():
        if v is not None:
            out[f"cov_{k}"] = v[pred_mask]

    meta = {
        "farm": farm, "eid": int(eid), "label": str(ev["event_label"]),
        "ev_s": int(ev["event_start_id"]), "ev_e": int(ev["event_end_id"]),
        "n_pred": int(pred_mask.sum()), "n_fit": int(fit_mask.sum()),
        "train_q": {f"q{int(round(l*1e6)):06d}": q(s_tr, l)
                    for l in (1 - a for a in ALPHA_GRID)},
        "train_q_if": {f"q{int(round(l*1e6)):06d}": q(s_tr_if, l)
                       for l in (1 - a for a in ALPHA_GRID)},
        "train_q_reg": {f"q{int(round(l*1e6)):06d}": q(s_tr_reg, l)
                        for l in (1 - a for a in ALPHA_GRID)},
        "n_channels": int(X.shape[1]), "n_drivers": int(D.shape[1]),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE_DIR / f"{farm}_{eid}.parquet", index=False)
    (CACHE_DIR / f"{farm}_{eid}.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def _rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w:
        return np.asarray(x, dtype=float).copy()
    s = pd.Series(x).rolling(w, center=True, min_periods=max(w // 2, 1)).median()
    med = np.nanmedian(s.to_numpy())
    return np.where(np.isfinite(s.to_numpy()), s.to_numpy(), med).astype(float)


def _max_run(mask: np.ndarray) -> float:
    """布尔序列最长连续 True 段长度（持续性排序诊断量）。"""
    best = cur = 0
    for v in mask.astype(int):
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return float(best)


def load_cached(farm: str, eid: int) -> tuple[pd.DataFrame, dict]:
    scores = pd.read_parquet(CACHE_DIR / f"{farm}_{eid}.parquet")
    meta = json.loads((CACHE_DIR / f"{farm}_{eid}.json").read_text(encoding="utf-8"))
    return scores, meta


# ------------------------------------------------------------ 逐数据集指标
SCORE_COL = {"pca": "score_pca_smooth", "if": "score_if_smooth",
             "reg": "score_reg_smooth"}
QKEY = {"pca": "train_q", "if": "train_q_if", "reg": "train_q_reg"}


def dataset_metrics(scores: pd.DataFrame, meta: dict, alpha: float,
                    model: str = "reg") -> dict:
    """官方协议子分 + AUC + lead（单数据集、单阈值）。"""
    qkey = f"q{int(round((1 - alpha) * 1e6)):06d}"
    s = scores[SCORE_COL[model]].to_numpy()
    tau = meta[QKEY[model]][qkey]
    sn = scores["status_normal"].to_numpy(dtype=bool)
    pred = (s > tau) & sn  # abnormal 状态点不计为检测（论文口径）
    ev_s, ev_e = meta["ev_s"], meta["ev_e"]
    rid = scores["id"].to_numpy()
    in_event = (rid >= ev_s) & (rid <= ev_e)

    # F_beta / WS：只看正常状态点
    m = sn
    g = in_event[m].astype(int)
    p = pred[m].astype(int)
    fbeta = cp.f_beta(g, p)
    ws_score = cp.weighted_score(pred & sn, in_event & sn)
    crit = cp.criticality(pred, sn)
    alarm_id = cp.first_alarm_id(crit)
    alarm = alarm_id is not None
    # 关键换算：alarm_id 是 prediction 数组下标，ev_e 是表 id 空间，
    # lead 必须统一到表 id 空间（数组下标直接相减会得出天文数字提前量）
    alarm_tab = int(rid[alarm_id]) if alarm else None
    lead = cp.lead_time_hours(alarm_tab, ev_e)
    auc = cp.auc_mw(s[m & in_event], s[m & ~in_event])
    # 最长连续越限步数（持续性排序诊断量；孤立尖峰不计）
    run_len = _max_run((s > tau) & sn)

    return {"farm": meta["farm"], "eid": meta["eid"], "label": meta["label"],
            "alpha": alpha, "model": model, "f_beta": fbeta, "ws": ws_score,
            "acc": float("nan"), "alarm": alarm, "alarm_id": alarm_id,
            "lead_h": lead, "auc_point": auc,
            "ds_score": float(np.max(s[sn])) if sn.any() else float("nan"),
            "ds_runlen": run_len if sn.any() else float("nan"),
            "event_len_h": (ev_e - ev_s) * cp.DT_HOURS,
            "pred_len_h": len(rid) * cp.DT_HOURS}


def normal_metrics(scores: pd.DataFrame, meta: dict, alpha: float,
                   model: str = "reg") -> dict:
    """正常数据集：Acc 子分 + 误报事件判定（criticality 机制）+ 数据集分。"""
    qkey = f"q{int(round((1 - alpha) * 1e6)):06d}"
    s = scores[SCORE_COL[model]].to_numpy()
    tau = meta[QKEY[model]][qkey]
    sn = scores["status_normal"].to_numpy(dtype=bool)
    pred = (s > tau) & sn
    crit = cp.criticality(pred, sn)
    alarm = cp.first_alarm_id(crit) is not None
    g = np.zeros(int(sn.sum()), dtype=int)  # 正常数据集：全部真值为 normal
    acc = cp.acc_normal(g, pred[sn].astype(int))
    return {"farm": meta["farm"], "eid": meta["eid"], "label": meta["label"],
            "alpha": alpha, "model": model, "f_beta": 0.0, "ws": 0.0,
            "acc": acc, "alarm": alarm, "alarm_id": None, "lead_h": 0.0,
            "auc_point": float("nan"),
            "ds_score": float(np.max(s[sn])) if sn.any() else float("nan"),
            "ds_runlen": _max_run((s > tau) & sn) if sn.any() else float("nan"),
            "event_len_h": 0.0, "pred_len_h": len(pred) * cp.DT_HOURS}


# ------------------------------------------------------------ 主流程
def write_md(headline: pd.DataFrame, per_df: pd.DataFrame,
             p8_df: pd.DataFrame) -> None:
    """生成 B5_care_warning.md（G2 门检验报告）。"""
    head = headline.iloc[0].to_dict()          # 主模型 = reg（迭代 2）
    head_if = headline.iloc[2].to_dict()
    prim = per_df[(per_df.alpha == ALPHA_PRIMARY) & (per_df.model == "reg")]
    anom = prim[prim.label == "anomaly"]
    g2_auc = head["auc_dataset"] >= 0.90
    g2_lead = head["median_lead_h"] >= 48
    cmp_rows = "\n".join(
        f"| {r['model']} | {r['auc_dataset']:.4f} | {r['auc_runlen']:.4f} | "
        f"{r['auc_point_macro']:.4f} | "
        f"{int(r['n_detected'])}/44 | {r['median_lead_h']:.1f} | "
        f"{r['CARE']:.4f} | {r['F_beta_bar']:.4f} | {r['Acc_bar']:.4f} |"
        for _, r in headline.iterrows())
    lines = [
        "# B5 CARE 预警 G2 门检验",
        "",
        "> 管线 `exp/pipelines/run_b5_care.py`，模型 `exp/pgwm/detect/`",
        ">（主模型：工况回归 NBM；对照：PCA T²+Q、IsolationForest），",
        "> 协议 arXiv:2404.10320 §4.1（F_0.5 / Acc / EF_0.5 / WS / CARE +",
        "> criticality t_c=72）。",
        "",
        "## 口径修正（诚实记录）",
        "",
        "- CARE 实测 **44 异常 + 51 正常**（论文原文；执行计划写 45/50 系笔误）；",
        "- 异常区间终点 = 故障起点（论文 §3.1 需求 7），多个数据集的事件起点",
        "  恰在 prediction 边界、event_start 之前无观测窗口，故提前量定义为",
        "  **lead = event_end − 首次报警**（criticality t_c=72 机制触发，报警须",
        "  在 prediction 段内），即报警领先故障发生的时长；",
        "- G2 门 AUC 主口径 = **数据集级 AUC**（44 vs 51 排名，ds_score=正常状态",
        "  点最大平滑分）。点级 AUC 在 CARE 上病态：prediction 段内'事件外'区域",
        "  恰为故障前预警窗（本就该高分），事件区间早段又接近正常，仅作辅助诊断；",
        "- 评分仅在正常状态点（status ∈ {0,2}）上计算（论文 §4.1.1）；",
        "- 决策点迭代（预算 2 轮）：迭代 1 = 阈值/κ 标定（结论：AUC_ds 恒\n"
        "  0.649，阈值换检出比不可行）→ 迭代 2 = 工况回归 NBM；\n"
        "- A 档口径修正（缓存离线网格实验发现）：a_45/a_84 两个异常表\n"
        "  prediction 段无正常状态点 → ds_score=NaN，np.argsort 把 NaN 排到\n"
        "  最高分侧虚增 AUC ~0.02；修正口径 = 排名剔除 NaN（42 异常 + 51\n"
        "  正常），两表在检出侧协议下不可判（全段 abnormal 状态）单独剔除；\n"
        "  另记录：超阈倍数归一化为负结果（AUC 全面略降），持续性判据对\n"
        "  检出/lead 为纯代价、对排序仅小幅帮助（runlen 列）。\n",
        "",
        "## 模型对照（α=0.005）",
        "",
        "| 模型 | AUC_ds | runlen AUC | 点级AUC | 检出 | lead中位(h) | CARE | F_0.5 | Acc |",
        "|---|---|---|---|---|---|---|---|---|",
        cmp_rows,
        "",
        "## 主结果（RegressionNBM）G2 门",
        "",
        "| 指标 | 数值 | G2 门 |",
        "|---|---|---|",
        f"| 数据集级 AUC | {head['auc_dataset']:.4f} | ≥0.90 → "
        f"{'PASS' if g2_auc else 'FAIL'} |",
        f"| 提前量中位数 (h) | {head['median_lead_h']:.1f} | ≥48 → "
        f"{'PASS' if g2_lead else 'FAIL'} |",
        f"| lead≥48h 占比（检出中） | {head['share_lead_ge_48h']:.1%} | – |",
        f"| CARE score | {head['CARE']:.4f} | 文献 AE 基线 ≈0.66 |",
        f"| WS / EF_0.5 | {head['WS_bar']:.4f} / {head['EF_beta']:.4f} | – |",
        "",
        "## 失败样本 P8 可辨识性",
        "",
        str(p8_df.to_markdown(index=False)) if len(p8_df) else "无失败样本。",
        "",
        "## 逐数据集明细",
        "",
        f"见 `B5_care_per_dataset.csv`（全阈值 × 全模型）；阈值灵敏度见"
        f" `B5_care_sensitivity.csv`（α ∈ {ALPHA_GRID}）。",
    ]
    (RESULTS / "B5_care_warning.md").write_text("\n".join(lines), encoding="utf-8")
    p8_md = [
        "# B5 P8 可辨识性检查（失败样本）",
        "",
        "口径：预警失败（未检出或 lead<48h）的异常数据集，按风场合并做",
        "case-control 逻辑回归（协变量=风速+湍流强度，标准化），观测 95% CI",
        "宽度 vs 样本量公式 w(n)=2z/sqrt(n·p̄(1−p̄))；比值≈1 → 失败可归因",
        "样本量不足（效应不可辨识），比值≫1 → 模型/口径问题。",
        "",
        p8_df.to_markdown(index=False) if len(p8_df) else "无失败样本。",
    ]
    (RESULTS / "B5_p8_identifiability.md").write_text("\n".join(p8_md),
                                                     encoding="utf-8")


def main(refresh: bool = False, limit: int | None = None) -> dict:
    t0 = time.time()
    from exp.pipelines.lakehouse_reader import LakehouseReader
    lh = LakehouseReader()
    labels = pd.read_parquet(LABELS_FP)
    ds_tabs = sorted(t for t in lh.tables("care") if "_datasets_" in t)
    jobs = []
    for t in ds_tabs:
        eid = int(t.split("_datasets_")[1])
        farm = t.split("_")[2]
        ev = labels[labels.event_id == eid].iloc[0]
        jobs.append((farm, eid, ev))
    if limit:
        jobs = jobs[:limit]

    metas = {}
    for i, (farm, eid, ev) in enumerate(jobs, 1):
        fp = CACHE_DIR / f"{farm}_{eid}.parquet"
        if fp.exists() and not refresh:
            metas[(farm, eid)] = json.loads(
                (CACHE_DIR / f"{farm}_{eid}.json").read_text(encoding="utf-8"))
            continue
        tic = time.time()
        metas[(farm, eid)] = process_dataset(lh, farm, eid, ev)
        print(f"[{i:3d}/{len(jobs)}] {farm}_{eid} {metas[(farm, eid)]['label']:8s} "
              f"fit={metas[(farm, eid)]['n_fit']} ch={metas[(farm, eid)]['n_channels']} "
              f"{time.time() - tic:.1f}s", flush=True)

    # ---- 聚合（快，可反复重跑）：模型 ∈ {reg, pca, if} × α 网格
    rows_all = []
    for alpha in ALPHA_GRID:
        for model in ("reg", "pca", "if"):
            for (farm, eid), meta in metas.items():
                scores, m2 = load_cached(farm, eid)
                if m2["label"] == "anomaly":
                    rows_all.append(dataset_metrics(scores, m2, alpha, model))
                else:
                    rows_all.append(normal_metrics(scores, m2, alpha, model))
    per_df = pd.DataFrame(rows_all)
    RESULTS.mkdir(exist_ok=True)
    per_df.to_csv(RESULTS / "B5_care_per_dataset.csv", index=False)

    def headline_for(model: str) -> dict:
        prim = per_df[(per_df.alpha == ALPHA_PRIMARY) & (per_df.model == model)]
        agg = cp.care_aggregate(prim.to_dict("records"))
        anom = prim[prim.label == "anomaly"]
        norm = prim[prim.label == "normal"]
        detected = anom[anom.alarm]
        # 口径修正：无正常状态点的数据集（如 a_45/a_84，prediction 段全为
        # abnormal 状态）ds_score=NaN，必须从排名剔除——否则 np.argsort 会把
        # NaN 排到最高分侧虚增 AUC（A 档实验发现并修正的 artifact）
        auc_ds = cp.auc_mw(anom.ds_score.dropna().values,
                           norm.ds_score.dropna().values)
        auc_rl = cp.auc_mw(anom.ds_runlen.dropna().values,
                           norm.ds_runlen.dropna().values)
        n_auc = (int(anom.ds_score.notna().sum()), int(norm.ds_score.notna().sum()))
        out = dict(agg)
        out.update({
            "auc_dataset": auc_ds, "auc_runlen": auc_rl,
            "n_auc_used": f"{n_auc[0]}+{n_auc[1]}",
            "auc_point_macro": float(anom.auc_point.mean()),
            "n_detected": int(len(detected)), "n_anomaly": len(anom),
            "median_lead_h": float(detected.lead_h.median()) if len(detected) else 0.0,
            "share_lead_ge_48h": float((detected.lead_h >= 48).mean())
            if len(detected) else 0.0})
        return out

    head = headline_for("reg")     # 迭代 2 主模型：工况回归 NBM
    head_pca = headline_for("pca")
    head_if = headline_for("if")
    headline = pd.DataFrame([
        {"model": "RegressionNBM (ours, iter2)", **head},
        {"model": "PCA-Q NBM (ours, iter1)", **head_pca},
        {"model": "IsolationForest (paper baseline)", **head_if},
    ])
    headline.to_csv(RESULTS / "B5_care_warning.csv", index=False)
    per_df.to_csv(RESULTS / "B5_care_sensitivity.csv", index=False)

    # ---- P8 可辨识性（失败样本：主模型 reg 未检出或 lead < 48h）
    prim = per_df[(per_df.alpha == ALPHA_PRIMARY) & (per_df.model == "reg")]
    anom = prim[prim.label == "anomaly"]
    failed_idx = set(anom[(~anom.alarm) | (anom.lead_h < 48)]
                     .set_index(["farm", "eid"]).index)
    p8_rows = []
    if failed_idx:
        farms = sorted({f for f, _ in failed_idx})
        for farm in farms:
            Z, y = [], []
            for (farm2, eid), m2 in metas.items():
                if farm2 != farm:
                    continue
                scores, m2 = load_cached(farm2, eid)
                if "cov_ws" not in scores.columns:
                    continue
                rid = scores["id"].to_numpy()
                in_event = (rid >= m2["ev_s"]) & (rid <= m2["ev_e"])
                sn = scores["status_normal"].to_numpy(dtype=bool)
                ws = scores["cov_ws"].to_numpy()
                wss = scores["cov_ws_std"].to_numpy()
                ti = wss / np.maximum(ws, 0.5)
                Zk = np.stack([ws, ti], axis=1)  # P8 协变量：风速 + 湍流强度
                ok = sn & np.isfinite(Zk).all(axis=1)
                Z.append(Zk[ok])
                # 失败异常数据集：事件点=cases；同风场其余数据集：controls
                y.append(in_event[ok].astype(int)
                         if (farm2, eid) in failed_idx
                         else np.zeros(int(ok.sum()), dtype=int))
            if not y or not any(len(z) for z in Z):
                p8_rows.append({"farm": farm, "n_events": 0,
                                "note": "no covariate rows available"})
                continue
            Za = np.vstack([z for z in Z if len(z)])
            ya = np.concatenate([yy for yy in y if len(yy)])
            # 标准化
            mu, sd = Za.mean(0), Za.std(0)
            sd[sd < 1e-9] = 1.0
            Zs = (Za - mu) / sd
            if ya.sum() < 10:
                p8_rows.append({"farm": farm, "n_events": int(ya.sum()),
                                "note": "events<10, unidentifiable by design"})
                continue
            res = identifiability_check(Zs, ya)
            p8_rows.append({"farm": farm, **{k: v for k, v in res.items()
                                             if k != "per_coef"}})
    p8_df = pd.DataFrame(p8_rows)
    p8_df.to_csv(RESULTS / "B5_p8_identifiability.csv", index=False)
    write_md(headline, per_df, p8_df)

    result = {"headline": head, "headline_if": head_if,
              "n_failed": len(failed_idx), "elapsed_s": time.time() - t0}
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    main(refresh=args.refresh, limit=args.limit)
