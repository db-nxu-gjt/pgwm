# -*- coding: utf-8 -*-
"""Loaders for the PLSA (电力行业) datasets migrated into SR2/data/plsa (WP0 P0-3).

口径约定（关键！):
  * SR2 统一标签: **1 = 失稳/失效, 0 = 稳定/存活**
  * PF-39 原始标签为 1=稳定 / 0=失稳 —— load_pf39() 内部已翻转
  * NE39-Open / IEEE39-Sim / IEEE118-Sim: 1=失稳（与 SR2 一致，无需翻转）

Files referenced here were copied from
  D:/WORKSPACE/PERSONAL/research/电力行业/paper/data  (see data/manifests/plsa.csv)
except IEEE118_Sim_1200.pkl (5.4 GB) which is referenced in-place via
  data/plsa/ieee39_sim/IEEE118_Sim_1200.pkl.pathref
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[2]
PLSA_DIR = SR2_ROOT / "data" / "plsa"


# ------------------------------------------------------------------ NE39-Open
def load_ne39_features() -> pd.DataFrame:
    """9,360 次 MATLAB/Simulink 机电暂态仿真 x 350 PMU 特征 + Stability 标签。

    Returns DataFrame with the label column renamed to `label` (1=失稳).
    """
    csvs = list((PLSA_DIR / "ne39" / "PowerGridFeatures").glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"NE39 feature csv not found under {PLSA_DIR / 'ne39'}")
    df = pd.read_csv(csvs[0])
    label_col = next(c for c in df.columns if "stabil" in c.lower())
    df = df.rename(columns={label_col: "label"})
    # NE39 原始: 'stable'/'unstable' 字符串或 0/1 —— 统一为 1=失稳
    if df["label"].dtype == object:
        df["label"] = df["label"].astype(str).str.lower().map(
            lambda s: 0 if ("stable" == s or s in ("0", "0.0")) else 1)
    return df


# ---------------------------------------------------------------------- PF-39
def load_pf39() -> dict:
    """12,852 次 PowerFactory 仿真 (tsa_data.pkl)。

    原始标签 1=稳定/0=失稳 → 翻转为 SR2 口径 1=失稳。
    """
    pkl = PLSA_DIR / "pf39" / "tsa_dataset" / "tsa_data.pkl"
    if not pkl.exists():
        candidates = list((PLSA_DIR / "pf39").rglob("tsa_data.pkl"))
        if not candidates:
            raise FileNotFoundError("tsa_data.pkl not found; unzip data/plsa/pf39/tsa_dataset.zip first")
        pkl = candidates[0]
    with open(pkl, "rb") as f:
        data = pickle.load(f)
    return _flip_pf39_labels(data)


def _flip_pf39_labels(data) -> dict:
    """Flip PF-39 label convention (原始 1=稳定 → SR2 1=失稳)。

    支持三种原始结构（B2 修复：原实现只打标记不翻转——对 tsa_data.pkl 的
    实际结构 (list[DataFrame], Series) 走不到任何分支）：
      * tuple: (list[pd.DataFrame], pd.Series target)  ← tsa_data.pkl 实际结构
      * dict : 键名含 label/labels/y/stability
      * DataFrame: 列名同上
    """
    flipped = {"data": data, "label_flipped": True}

    def _flip_1d(v):
        return 1 - np.asarray(pd.to_numeric(pd.Series(v)).astype(int))

    if isinstance(data, tuple) and len(data) == 2:
        obj, target = data
        if isinstance(target, (pd.Series, np.ndarray, list)):
            flipped["target"] = _flip_1d(target)
            flipped["flipped_key"], flipped["flipped_field"] = "target", "target"
            return flipped
    if isinstance(data, pd.DataFrame):
        lab = next((c for c in data.columns
                    if str(c).lower() in ("label", "y", "stability")), None)
        if lab is not None:
            out = data.copy()
            out[lab] = _flip_1d(out[lab])
            flipped["data"], flipped["flipped_key"], flipped["flipped_field"] = out, "data", lab
            return flipped
    if isinstance(data, dict):
        for k, v in data.items():
            if str(k).lower() in ("label", "labels", "y", "stability"):
                data[k] = _flip_1d(v)
                flipped["flipped_key"], flipped["flipped_field"] = "data", k
                return flipped
    return flipped


# ------------------------------------------------------- processed window npz
def load_windows(name: str) -> dict:
    """Load a windowed npz from data/plsa/processed, e.g. name='ieee39_windows_t61'
    or 'pretrain_ieee39_trainval'. Returns dict of arrays."""
    npz = PLSA_DIR / "processed" / f"{name}.npz"
    if not npz.exists():
        raise FileNotFoundError(f"{npz} not found")
    with np.load(npz, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def list_windows() -> list[str]:
    return sorted(p.stem for p in (PLSA_DIR / "processed").glob("*.npz"))


# ------------------------------------------------------- IEEE39/118-Sim (ANDES)
def resolve_ieee118() -> Path:
    """5.4 GB IEEE118_Sim_1200.pkl stays in 电力行业 dir; resolve via .pathref."""
    ref = PLSA_DIR / "ieee39_sim" / "IEEE118_Sim_1200.pkl.pathref"
    return Path(ref.read_text(encoding="utf-8-sig").strip())  # utf-8-sig 去 PS 写入的 BOM


def load_ieee39_sim(path: Optional[Path] = None) -> dict:
    """IEEE39_Sim_2400.pkl (或 400 场景示例)。 {'plans': [...], 'results': {cid: (cid, status, payload)}}"""
    if path is None:
        path = PLSA_DIR / "ieee39_sim" / "IEEE39_Sim_2400.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def sim_label(result: tuple) -> tuple[Optional[int], Optional[float]]:
    """(cid, status, payload) -> (label, max_spread_deg); 1=失稳 (SR2 口径)。"""
    status, payload = result[1], result[2]
    if payload is None or not isinstance(payload, tuple):
        return None, None
    t, delta, omega, Pe = payload
    spread = float(np.rad2deg(delta.max(axis=1) - delta.min(axis=1)).max())
    label = 1 if (status == "diverged" or spread > 180.0) else 0
    return label, spread
