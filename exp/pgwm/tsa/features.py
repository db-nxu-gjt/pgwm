# -*- coding: utf-8 -*-
"""B4 波形特征缓存：B2 仿真池波形 → 固定窗观测特征（不复制原始波形文件）。

观测窗协议（早期 TSA：故障发生后即可用的信息，不使用仿真末态）：
  * ANDES (ieee39_sim / ieee39_sim_ext / ieee118_sim)：
      窗 = [故障起始 tf, min(清除+1.0s, 数据末)]，步长 1/60s，
      L_MAX = 116（0.9s 故障 + 1.0s 观测 + 2 步余量）；
      通道 = [delta, omega, Pe] × n_gen（[T, n_gen] 按特征维拼接）；
      发散场景数据提前终止 → 末行边缘复制填充 + mask=0（"保持末状态"，
      不用零填充以免模型学到发散伪迹）。
  * PF-39：数据本身即清除后 0.6s@100Hz 全窗（60 步 × 50 通道），原样使用。
  * NE39：单步特征无波形，不参与四分类（views.md B2 遗留口径，管线如实记录）。

缓存落盘 data/stageB/b4_feats_{name}.npz（float16 波形 + mask + 双标签），
标签与机理归类见 labels.py；原始 pkl 仅在线读取。
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np

SR2_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SR2_ROOT))

from exp.pipelines.plsa_loader import PLSA_DIR, resolve_ieee118  # noqa: E402
from exp.pgwm.tsa.labels import (  # noqa: E402
    andes_classify, andes_mechanism_stats, pf39_classify, pf39_mechanism_stats,
)

STAGE_B = SR2_ROOT / "data" / "stageB"
TF_S, POST_S, L_MAX = 1.0, 1.0, 116

ANDES_PKLS = {
    "ieee39_sim": PLSA_DIR / "ieee39_sim" / "IEEE39_Sim_2400.pkl",
    "ieee39_sim_ext": PLSA_DIR / "ieee39_sim" / "IEEE39_Sim_sr2_6500_seed2027.pkl",
    "ieee118_sim": None,  # 5.4GB 经 resolve_ieee118() 原位引用
    # SR2 B2 同协议扩样 seed2028（大文件原位引用，不复制；路径可用环境变量
    # PLSA_118EXT 覆盖，数据获取方式见 data/README.md）
    "ieee118_sim_ext": Path(os.environ.get("PLSA_118EXT", "")) if os.environ.get("PLSA_118EXT")
    else PLSA_DIR / "ieee118_sim" / "IEEE118_Sim_sr2_6500_seed2028.pkl",
}


# ----------------------------------------------------------------- ANDES
def andes_window(payload: tuple, dur_s: float,
                 tf_s: float = TF_S, post_s: float = POST_S,
                 l_max: int = L_MAX) -> tuple[np.ndarray, np.ndarray]:
    """(t, delta, omega, Pe) → (X[L_MAX, 3n] float32, mask[L_MAX] bool)。

    payload 布局 [T, n_gen]（时间主序）；窗从故障起始到清除后 post_s 秒。
    """
    t, delta, omega, Pe = payload
    chans = np.concatenate([delta, omega, Pe], axis=1).astype(np.float32)
    tf = float(tf_s)
    clear = tf + float(dur_s)
    i0 = int(np.searchsorted(t, tf - 1e-6))
    i1 = int(np.searchsorted(t, clear + post_s - 1e-6))
    i1 = max(i1, i0 + 1)
    win = chans[i0:i1]
    # 发散场景波形含 inf/天文数字：截断到 ±1e3（保留"剧烈发散"信号，
    # 避免 float16 溢出），NaN 置 0
    win = np.nan_to_num(win, nan=0.0, posinf=1e3, neginf=-1e3)
    win = np.clip(win, -1e3, 1e3)
    L = len(win)
    X = np.zeros((l_max, chans.shape[1]), dtype=np.float32)
    mask = np.zeros(l_max, dtype=bool)
    take = min(L, l_max)
    X[:take] = win[:take]
    if L < l_max:                      # 发散提前终止：末行边缘复制
        X[L:] = win[-1]
    mask[:take] = True
    return X, mask


def build_andes_cache(name: str) -> Path:
    """单个 ANDES pkl → 缓存 npz（波形窗 + 双标签）。"""
    path = ANDES_PKLS[name] if ANDES_PKLS[name] is not None else resolve_ieee118()
    with open(path, "rb") as f:
        payload = pickle.load(f)
    plans = {p[1]: p for p in payload["plans"]}
    rows = []
    for cid in sorted(payload["results"]):
        res = payload["results"][cid]
        status, data = res[1], res[2]
        if not isinstance(data, tuple):
            continue
        # plan = (case_type, cid, load_scale, m_scale, fault_bus, tf, dur, trip)
        dur = float(plans[cid][6])
        tf = float(plans[cid][5])
        X, mask = andes_window(data, dur, tf_s=tf)
        st = andes_mechanism_stats(data, status=status)
        y4 = andes_classify(st)
        rows.append((f"{name}:{cid}", X, mask, y4, int(y4 != 0)))
    return _write_cache(name, rows, n_ch=rows[0][1].shape[1])


# ------------------------------------------------------------------- PF39
def build_pf39_cache() -> Path:
    """PF-39 12,852×60×50 → 缓存（稳定标签 = 原生二分类，机理归类见 labels）。"""
    with np.load(PLSA_DIR / "processed" / "pf39.npz") as z:
        Xall, y = z["X"], z["y"]
    rows = []
    for i in range(len(Xall)):
        y2 = int(y[i])
        st = pf39_mechanism_stats(Xall[i])
        y4 = pf39_classify(stable=(y2 == 0), stats=st)
        rows.append((f"pf39:{i}", Xall[i].astype(np.float32),
                     np.ones(Xall.shape[1], dtype=bool), y4, y2))
    return _write_cache("pf39", rows, n_ch=Xall.shape[2])


# ------------------------------------------------------------------- io
def _write_cache(name: str, rows: list, n_ch: int) -> Path:
    STAGE_B.mkdir(parents=True, exist_ok=True)
    out = STAGE_B / f"b4_feats_{name}.npz"
    np.savez_compressed(
        out,
        pool_id=np.array([r[0] for r in rows]),
        X=np.stack([r[1] for r in rows]).astype(np.float16),
        mask=np.stack([r[2] for r in rows]),
        y4=np.array([r[3] for r in rows], dtype=np.int8),
        y2=np.array([r[4] for r in rows], dtype=np.int8),
    )
    print(f"[cache] {name}: {len(rows)} 场景 × {rows[0][1].shape} → {out.name}",
          flush=True)
    return out


def load_cache(name: str) -> dict:
    with np.load(STAGE_B / f"b4_feats_{name}.npz") as z:
        return {k: z[k] for k in z.files}
