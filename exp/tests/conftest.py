# -*- coding: utf-8 -*-
"""发布包测试的数据依赖 skip guard。

仓库不随包发布原始数据（大文件，见 data/README.md）。依赖本地数据的
测试在数据缺失时自动 skip（原因注明缺失路径）；纯逻辑单测不受影响。
在完整实验环境（data/ 全量就位）下所有测试照常运行。

标记口径（pytest.ini）：`lakehouse` = 需 SR1 湖仓栈；`sim` = ANDES 仿真
（分钟级）。CI 常用：pytest exp/tests -q -m "not lakehouse and not sim"。
"""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PLSA_DIR = REPO_ROOT / "data" / "plsa"
G2O_DIR = REPO_ROOT / "data" / "grid2op"

# nodeid 片段 → 依赖的数据路径（首个命中即 skip）
DATA_REQS = [
    # wp0: PLSA 真实 pkl/npz/csv 加载（synthetic 合成测试除外）
    ("test_wp0.py::TestPlsaLoaders", PLSA_DIR),
    # b2: processed npz / 原始 pkl / 池 schema（读 processed ne39_features.npz）
    ("test_pf39_processed_labels_are_sr2_convention", PLSA_DIR),
    ("test_pf39_loader_flips_raw", PLSA_DIR),
    ("test_ne39_labels_are_sr2_convention", PLSA_DIR),
    ("test_pool_schema_columns_consistent", PLSA_DIR),
    # b1: grid2op 环境（按参数化环境名分别指向各自目录）
    ("[case14_sandbox]", G2O_DIR / "l2rpn_case14_sandbox"),
    ("[ieee39_g2o]", REPO_ROOT / "data" / "grid2op_envs" / "ieee39_g2o"),
]


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "synthetic" in item.nodeid:
            continue
        for key, path in DATA_REQS:
            if key in item.nodeid and not path.exists():
                item.add_marker(pytest.mark.skip(
                    reason=f"data not shipped: {path} (see data/README.md)"))
                break
