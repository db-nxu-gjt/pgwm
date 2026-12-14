# -*- coding: utf-8 -*-
"""B3 尺度 III PDMP 耦合：连续退化 ODE + 协变量驱动故障率跳跃。

组成：
  * hazard.py  —— Weibull 比例风险（无协变量基线 / 全协变量 PH）MLE 拟合
  * pdmp.py    —— 分段确定性马尔可夫过程（退化 ODE + NHPP 跳跃 + 停机/修复）
  * events.py  —— Kelmarsh SCADA 可用容量 → 停机事件段 / 事件间隔 + 协变量构造

执行计划 B3 验收：
  * 协变量 PH 相对 Weibull 无协变量基线在事件预测 AUC 上有量化增益
  * PDMP 输出（可用性轨迹）注入尺度 II 机组可用性（联调记录）
"""

from .hazard import WeibullPH, c_index
from .pdmp import DegradationPDMP
from .events import extract_events, load_turbine_frame

__all__ = ["WeibullPH", "c_index", "DegradationPDMP",
           "extract_events", "load_turbine_frame"]
