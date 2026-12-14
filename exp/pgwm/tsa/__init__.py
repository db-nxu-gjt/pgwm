# -*- coding: utf-8 -*-
"""B4 TSA 四分类模块（执行计划 §3-B4 任务 1）。

组成：
    labels.py    机理四分类标签器（波形规则 → 稳定/功角/振荡/电压|发散）
    model.py     TSA4Head 时序卷积分类头 + focal loss / 类权重 + ECE 等指标
    features.py  B2 仿真池波形 → 固定窗特征缓存（data/stageB/）
"""
from exp.pgwm.tsa.labels import (  # noqa: F401
    CLASS_NAMES, C_STABLE, C_ANGLE, C_OSC, C_THIRD,
    andes_mechanism_stats, andes_classify,
    pf39_mechanism_stats, pf39_classify,
)
