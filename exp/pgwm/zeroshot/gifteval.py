# -*- coding: utf-8 -*-
"""GIFT-Eval 数据加载与滚动评测窗。

数据布局（fetch_gifteval.py 经 ModelScope 镜像 Salesforce/GiftEval 拉取）：
  data/external/gifteval/<dataset>_<FREQ>/data-*.arrow（HF datasets IPC 格式）
  兼容 *.parquet（官方 all_dfs 布局）。
列：item_id（可选）/ timestamp(start)（可选）/ target(list[float])。

评测协议（SR2 A1，量化的透明口径）：
- 尾部滚动窗 n_rolls=3，步长=horizon：窗 k 的 context = 序列[:start]，
  真值 = 序列[start:end]（窗 1 最靠近末端）；
- context 最短 MIN_CONTEXT（不足丢弃该窗，不硬凑）；
- MASE 季节周期 SEASON：_H 24（日周期）/ _15T 96 / _10T 144。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SR2_ROOT = Path(__file__).resolve().parents[3]
GIFT_DIR = SR2_ROOT / "data" / "external" / "gifteval"

MIN_CONTEXT = 512
DEFAULT_SEASON = 24


def dataset_season(name: str) -> int:
    """按频率后缀取季节周期：_15T 96 / _10T 144 / 其余（整点）24。"""
    if name.endswith("_15T"):
        return 96
    if name.endswith("_10T"):
        return 144
    return DEFAULT_SEASON


def _read_arrow(path: Path) -> pd.DataFrame:
    """读 HF datasets arrow（IPC 流/文件两种容器都试）。"""
    import pyarrow as pa

    table = None
    try:
        with pa.memory_map(str(path), "rb") as src:
            table = pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        pass
    if table is None:
        with pa.memory_map(str(path), "rb") as src:
            table = pa.ipc.open_file(src).read_all()
    return table.to_pandas()


def _to_univariate(t) -> np.ndarray:
    """target → 1D 序列（清洗后）。

    - 多变量（ett 等，variates × T）取最后一个变量（GIFT-Eval 协议：multivariate
      数据集按末列目标评测）；
    - NaN/Inf：inf → NaN 后线性插值补齐（镜像语料含零星缺失）。
    """
    a = np.asarray(t)  # 不先钉 dtype：变长嵌套会在这里炸
    if a.dtype == object:
        a = np.asarray(list(a[-1]))
    elif a.ndim > 1:
        a = a[-1]
    a = np.asarray(a, dtype=np.float64).ravel()
    if not np.isfinite(a).all():
        a[~np.isfinite(a)] = np.nan
        idx = np.arange(len(a))
        ok = ~np.isnan(a)
        a = np.interp(idx, idx[ok], a[ok])
    return a


def load_dataset_series(name: str) -> list[np.ndarray]:
    """读取单个 GIFT-Eval 数据集的全部序列（item_id 分组、时间升序拼接）。"""
    d = GIFT_DIR / name
    files = sorted(d.glob("*.parquet")) or sorted(d.glob("*.arrow"))
    if not files:
        raise FileNotFoundError(f"GIFT-Eval dataset not fetched: {d}")

    frames = []
    for f in files:
        df = _read_arrow(f) if f.suffix == ".arrow" else pd.read_parquet(f)
        if "target" not in df.columns:
            raise ValueError(f"{f}: no 'target' column; cols={list(df.columns)}")
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    if "item_id" in df.columns:
        series = [np.concatenate([_to_univariate(t) for t in g["target"]])
                  for _, g in df.groupby("item_id", sort=True)]
    else:
        # 无 item_id：每行即一条序列
        series = [_to_univariate(t) for t in df["target"]]
    return series


def rolling_windows(y: np.ndarray, horizon: int, n_rolls: int = 3,
                    min_context: int = MIN_CONTEXT) -> list[tuple[np.ndarray, np.ndarray]]:
    """尾部滚动窗：返回 [(context, truth), ...]，窗 1 最靠近序列末端。"""
    out = []
    T = len(y)
    for k in range(1, n_rolls + 1):
        end = T - (k - 1) * horizon   # 真值窗右端
        start = end - horizon         # 预测起点 = 真值窗左端
        if start < min_context:
            continue
        ctx = y[:start]
        truth = y[start:end]
        if len(truth) == horizon:
            out.append((ctx, truth))
    return out
