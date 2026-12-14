# -*- coding: utf-8 -*-
"""A5: DLinear 轻量复现（趋势-季节线性分解，从头训练）。

依据 Zeng et al., "Are Transformers Effective for Time Series
Forecasting?" (AAAI 2023)：moving-average 分解 + 每分支单层线性直接
映射到 H 步。作为强线性 sanity 基线。
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    def __init__(self, kernel: int):
        super().__init__()
        self.kernel = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)；边界 replicate 填充保持长度
        pad = (self.kernel - 1) // 2
        front = x[..., :1].expand(-1, -1, pad)
        back = x[..., -1:].expand(-1, -1, self.kernel - 1 - pad)
        xp = torch.cat([front, x, back], dim=-1)
        return F.avg_pool1d(xp, kernel_size=self.kernel, stride=1)


class DLinear(nn.Module):
    """通道独立 DLinear：每通道 trend/seasonal 两线性头 → H 步。"""

    def __init__(self, n_channels: int, horizon: int, seq_len: int = 96,
                 kernel: int = 25):
        super().__init__()
        self.decomp = MovingAvg(kernel)
        self.linear_trend = nn.Linear(seq_len, horizon)
        self.linear_seas = nn.Linear(seq_len, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trend = self.decomp(x)
        seasonal = x - trend
        return self.linear_trend(trend) + self.linear_seas(seasonal)
