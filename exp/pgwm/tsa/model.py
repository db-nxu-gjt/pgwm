# -*- coding: utf-8 -*-
"""B4 TSA4Head：波形四分类头 + focal loss / 类权重 + 校准与评测指标。

设计（执行计划 §3-B4：类别不均衡处理 = focal loss 或类权重）：
  * 输入 X[B, T, C]（时间主序）+ mask[B, T]（1=有效步，0=右侧填充）；
  * 时序卷积编码（3 层 Conv1d，第 2/3 层步长 2 下采样）→ 掩码均值池化 → MLP；
  * focal_loss(gamma=2, alpha=类权重向量) 与加权 CE（消融对照）二选一。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ model
class TSA4Head(nn.Module):
    """轻量时序卷积分类头（每数据集一个实例，通道数/窗长可异）。

    summary_dim > 0 时启用 summary 特征分支：掩码汇总特征 [B, 3C] 与卷积
    池化向量拼接后进 MLP（B4-robustness：小样本数据集上注入 LR 同款强先验）。
    """

    def __init__(self, n_channels: int, n_classes: int = 4, width: int = 64,
                 summary_dim: int = 0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, width, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1), nn.GELU(),
        )
        in_dim = width + summary_dim
        self.fc = nn.Sequential(
            nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                summary: torch.Tensor | None = None) -> torch.Tensor:
        """x[B,T,C], mask[B,T], summary[B,3C]|None → logits[B,n_classes]。"""
        h = self.conv(x.transpose(1, 2))                    # [B,W,T']
        # 池化掩码按卷积下采样对齐（stride 2 ×2 层 → 每 4 步取 1），右侧补 0
        m = mask[:, ::4][:, : h.shape[2]]
        if m.shape[1] < h.shape[2]:
            m = F.pad(m, (0, h.shape[2] - m.shape[1]))
        h = h * m.unsqueeze(1)
        denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)    # [B,1]
        pooled = h.sum(dim=2) / denom                        # [B,W]
        if summary is not None:
            pooled = torch.cat([pooled, summary], dim=1)
        return self.fc(pooled)


# ------------------------------------------------------------------ losses
def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               gamma: float = 2.0, weight: torch.Tensor | None = None) -> torch.Tensor:
    """多类 focal loss：-α_y (1-p_y)^γ log p_y（α = 类权重，可选）。"""
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
    p_t = p.gather(1, target.unsqueeze(1)).squeeze(1)
    loss = -(1 - p_t).pow(gamma) * logp_t
    if weight is not None:
        loss = loss * weight[target]
    return loss.mean()


def class_weight_from_counts(counts: np.ndarray) -> torch.Tensor:
    """逆频率类权重（均值归一，0 计数类权重=1 防止除零）。"""
    counts = np.asarray(counts, float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1.0), 1.0)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# ------------------------------------------------------------------ metrics
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int = 4) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true, int), np.asarray(y_pred, int)):
        cm[t, p] += 1
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4,
             present_only: bool = False) -> float:
    """macro-F1；present_only=True 时仅对真实出现的类求均值（pf39 C2 空类口径）。"""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    if present_only:
        keep = cm.sum(1) > 0
        return float(f1[keep].mean())
    return float(f1.mean())


def ece_score(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """期望校准误差（置信度 = max softmax prob）。"""
    conf = np.asarray(probs, float).max(axis=1)
    pred = np.asarray(probs, float).argmax(axis=1)
    y = np.asarray(y_true, int)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def macro_ovr_auc(y_true: np.ndarray, probs: np.ndarray,
                  n_classes: int = 4) -> float:
    """macro one-vs-rest AUC（真实未出现的类跳过）。"""
    from scipy.stats import rankdata
    y = np.asarray(y_true, int)
    aucs = []
    for c in range(n_classes):
        yy = (y == c).astype(int)
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        r = rankdata(probs[:, c])
        npos, nneg = yy.sum(), len(yy) - yy.sum()
        aucs.append((r[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(aucs)) if aucs else float("nan")
