# -*- coding: utf-8 -*-
"""A5: PatchTST 轻量复现（channel-independent patching，从头训练）。

依据 Nie et al., "A Time Series is Worth 64 Words" (ICLR 2023)：
  * 通道独立：每个变量通道独立走同一 patching + Transformer 编码器；
  * 子序列 patch：长度 P 步长 S 的分段嵌入，减少 token 数并保留局部结构；
  * 线性 head 直接输出 H 步预测。
单机级用法：C=3（功率/ERA5 风速/ERA5 温度），仅功率通道输出被消费。
"""

from __future__ import annotations

import torch
from torch import nn


class PatchEmbed(nn.Module):
    """通道共享的 patch 嵌入 + 可学习位置编码。"""

    def __init__(self, patch_len: int, stride: int, d_model: int, max_patches: int = 64):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, L) 单样本多通道（通道独立共享编码器）
        C, L = x.shape
        n_p = (L - self.patch_len) // self.stride + 1
        idx = torch.arange(self.patch_len, device=x.device) \
            + self.stride * torch.arange(n_p, device=x.device)[:, None]
        patches = x[:, idx]                                   # (C, n_p, P)
        h = self.proj(patches) + self.pos[:, :n_p]            # (C, n_p, D)
        return h


class PatchTST(nn.Module):
    """轻量 PatchTST：C 通道输入 → 各通道独立编码 → 每通道 H 步输出。

    out[:, i, :] 对应第 i 个通道的 H 步预测（调用方只消费功率通道）。
    """

    def __init__(self, n_channels: int, horizon: int, seq_len: int = 96,
                 patch_len: int = 12, stride: int = 12, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        assert seq_len % stride == 0 or seq_len > patch_len
        self.n_channels, self.horizon = n_channels, horizon
        self.embed = PatchEmbed(patch_len, stride, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        n_p = (seq_len - patch_len) // stride + 1
        self.head = nn.Linear(d_model * n_p, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) → out: (B, C, H)
        B, C, L = x.shape
        h = self.embed(x.reshape(B * C, L))                   # (B*C, n_p, D)
        h = self.encoder(h)
        h = self.norm(h).reshape(B, C, -1)
        return self.head(h)                                   # (B, C, H)
