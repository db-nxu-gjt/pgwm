# -*- coding: utf-8 -*-
"""A5: Anomaly Transformer 轻量复现（重构式正常行为建模，B5 铺垫）。

依据 Xu et al., "Anomaly Transformer: Time Series Anomaly Detection with
Association Discrepancy" (ICLR 2022)：
  * Anomaly-Attention：先验关联 P = 高斯核（逐头可学习尺度 σ）；
    序列关联 S = 注意力 softmax；V 分支聚合信息；
  * 关联差异 AssDis = KL(P‖S) 逐层累加，与重构误差联合训练
    （min-max：训练期用 min(·,0) 防平凡解，推理期取 |·|——本轻量版
    仅保留 min-max 的训练侧，异常分数本身留待 B5）。
A5 用途：单机正常行为重构基线（口径与预测 NMAE 不同，单列报告）。
"""

from __future__ import annotations

import torch
from torch import nn


class AnomalyAttention(nn.Module):
    """单层 Anomaly-Attention：返回序列关联 S 与先验关联 P（V 聚合在外部）。"""

    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.sigma = nn.Parameter(torch.zeros(n_heads))   # log σ

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h: (B, L, D) → (v_out, S, P)，v_out=(B,L,D)"""
        B, L, D = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        s = torch.softmax(q @ k.transpose(-1, -2) / D ** 0.5, dim=-1)  # (B,L,L)
        v_out = s @ v
        pos = torch.arange(L, device=h.device, dtype=h.dtype)
        dist2 = (pos[:, None] - pos[None, :]) ** 2                     # (L,L)
        sig2 = torch.exp(2 * self.sigma).to(h.dtype).clamp(min=1e-3)   # (H,)
        p = torch.exp(-dist2[None] / (2 * sig2[:, None, None]))        # (H,L,L)
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        p = p.mean(dim=0).expand(B, L, L)
        return v_out, s, p


class AnomalyTransformer(nn.Module):
    """轻量编码-重构：Anomaly-Attention × N 层 → 线性重构输入窗口。"""

    def __init__(self, n_channels: int, seq_len: int = 96, d_model: int = 64,
                 n_layers: int = 2, n_heads: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(n_channels, d_model)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "attn": AnomalyAttention(d_model, n_heads),
                "ff": nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.ReLU(),
                                    nn.Linear(2 * d_model, d_model)),
                "norm1": nn.LayerNorm(d_model), "norm2": nn.LayerNorm(d_model)}))
        self.out = nn.Linear(d_model, n_channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, L, C) → (x_hat 同形, assdis (B,) = Σ层 KL(P‖S)/L)"""
        h = self.in_proj(x)
        assdis = x.new_zeros(x.size(0))
        for lyr in self.layers:
            v_out, s, p = lyr["attn"](h)
            kl = p * (torch.log(p.clamp(min=1e-9)) - torch.log(s.clamp(min=1e-9)))
            assdis = assdis + kl.sum(dim=(-1, -2)) / x.size(1)
            h = lyr["norm1"](h + v_out)
            h = lyr["norm2"](h + lyr["ff"](h))
        return self.out(h), assdis


def anomaly_loss(x: torch.Tensor, x_hat: torch.Tensor, assdis: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """联合损失（min-max 训练侧）：L = ‖x−x̂‖² − λ·min(AssDis, 0)。

    返回 (loss, recon_mse)。λ=3 与原文一致量级。
    """
    recon = ((x - x_hat) ** 2).mean(dim=(1, 2))
    loss = recon - 3.0 * torch.clamp(assdis, max=0.0)
    return loss.mean(), recon.mean()
