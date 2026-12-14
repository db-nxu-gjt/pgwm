# -*- coding: utf-8 -*-
"""B5: CARE 预警评测子包（G2 门检验）。

- care_protocol: CARE to Compare 官方评分协议（F_beta / Acc / EF_beta / WS /
  criticality / CARE 聚合）+ G2 门指标（AUC、提前预警时间）。
- nbm: 正常行为模型（NBM）——winsorize + 稳健标准化 + PCA 重构 Q 统计量，
  附 IsolationForest 对照基线。

协议出处：Gück, Roelofs, Faulstich, "CARE to Compare: A real-world dataset
for anomaly detection in wind turbine data", arXiv:2404.10320v1 (2024) §4。
"""
