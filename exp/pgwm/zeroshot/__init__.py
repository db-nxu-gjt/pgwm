# -*- coding: utf-8 -*-
"""A1 零样本骨干评测（GIFT-Eval 电力相关通道）支持模块。

三件套：
- metrics:   NMAE / RMSE / MASE / sMAPE（口径与 A5 一致 + GIFT-Eval 点指标）
- adapters:  零样本骨干适配层（timesfm25 / chronos2 / tirex + persistence / snaive 内部基线）
- gifteval:  GIFT-Eval parquet 数据加载 + 尾部滚动评测窗构造
"""

from .adapters import BACKBONES, PersistenceAdapter, SeasonalNaiveAdapter
from .gifteval import load_dataset_series, rolling_windows
from .metrics import mase, nmae, rmse, smape

__all__ = [
    "BACKBONES",
    "PersistenceAdapter",
    "SeasonalNaiveAdapter",
    "load_dataset_series",
    "rolling_windows",
    "nmae",
    "rmse",
    "mase",
    "smape",
]
