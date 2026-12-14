# -*- coding: utf-8 -*-
"""A5: iTransformer 轻量复现（变量 token 注意力，从头训练）。

依据 Liu et al., "iTransformer: Inverted Transformers Enable Effective
Time Series Forecasting" (ICLR 2024)：把每个变量的整段序列嵌入为一个
token，注意力在**变量维**进行（跨机/跨变量相关性），变量 token 的
head 直接输出该变量的 H 步预测。场站级用法：6 机功率 + ERA5 协变量
各为一个 token，天然是跨机联合模型（与单机独立的对照）。
"""

from __future__ import annotations

import torch
from torch import nn


class iTransformer(nn.Module):
    """变量 token 化 + 标准Transformer（变量维注意力）。

    输入 x: (B, C, L)；输出 out: (B, C, H)，每个变量 token 独立预测。
    """

    def __init__(self, n_vars: int, horizon: int, seq_len: int = 96,
                 d_model: int = 128, n_heads: int = 8, n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.n_vars, self.horizon = n_vars, horizon
        self.embed = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) → token (B, C, D) → 注意力跨 C → (B, C, H)
        h = self.embed(x)                                     # (B, C, D)
        h = self.encoder(h)
        h = self.norm(h)
        return self.head(h)                                   # (B, C, H)
