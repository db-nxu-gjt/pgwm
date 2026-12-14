# -*- coding: utf-8 -*-
"""B1: Grid2Op 电网环境接入（执行计划 §3-B1）。

组成：
  * build_case39_env  —— 将 PLSA/pandapower 的 IEEE39 网构建为本地 Grid2Op 环境
  * grid2op_wrapper   —— 观测→节点特征 / 拓扑→版本嵌入（复用 STGNN TopoConditioner）
"""
