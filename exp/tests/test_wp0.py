# -*- coding: utf-8 -*-
"""WP0 验收测试。

运行 (于仓库根目录):
    python -m pytest exp/tests/test_wp0.py -v

标记:
    lakehouse : 需要 SR1 docker 栈在线 (Nessie 19120 / SeaweedFS 9000)
    sim       : 需要 ANDES 仿真（较慢，分钟级）
"""

from __future__ import annotations

import pytest

SR2_ROOT = __file__.rsplit("\\exp\\", 1)[0] if "\\exp\\" in __file__ else "."


# ------------------------------------------------------------------ P0-3 PLSA
class TestPlsaLoaders:
    def test_ne39_features(self):
        from exp.pipelines.plsa_loader import load_ne39_features
        df = load_ne39_features()
        # 特征版 GridDictionary2.csv 实测 3,120 仿真（PLSA README 的 9,360 = 3120×3 源文件口径）
        assert df.shape[0] == 3120
        assert df.shape[1] >= 350
        assert set(df["label"].unique()).issubset({0, 1})
        assert 0.05 < df["label"].mean() < 0.9

    def test_pf39_label_flip(self):
        from exp.pipelines.plsa_loader import load_pf39, PLSA_DIR
        data = load_pf39()
        assert data.get("label_flipped") is True, "PF-39 标签必须翻转 (1=失稳)"
        # B2-5 语义断言：tsa_data.pkl 实际结构为 (list[DataFrame], Series)，
        # 翻转必须作用于 target 字段（而非仅打标记）
        import numpy as np
        assert data.get("flipped_field") == "target", \
            f"tsa_data.pkl 应为 tuple 结构翻转 target，实际 flipped_field={data.get('flipped_field')}"
        t = np.asarray(data["target"]).astype(int)
        assert set(t.tolist()) <= {0, 1}, "翻转后标签必须为 0/1"
        assert len(t) == 12852, f"PF-39 场景数应为 12,852，实际 {len(t)}"
        # description.txt: 原始 1=稳定，5,392/12,852 失稳 -> 翻转后 1=失稳，均值约 0.4195
        assert abs(t.mean() - 5392 / 12852) < 0.02, \
            f"翻转后失稳率应约 0.4195，实际 {t.mean():.4f}（可能未翻转或重复翻转）"

    def test_pf39_flip_synthetic_structures(self):
        """B2-5: _flip_pf39_labels 对三种结构必须实际翻转数值。"""
        import numpy as np
        import pandas as pd

        from exp.pipelines.plsa_loader import _flip_pf39_labels
        # 结构 1: tuple (list[DataFrame], Series) —— tsa_data.pkl 真实结构
        frames = [pd.DataFrame(np.zeros((3, 2))) for _ in range(2)]
        target = pd.Series([1, 0, 1, 0])
        out = _flip_pf39_labels((frames, target))
        assert out["label_flipped"] is True
        assert list(np.asarray(out["target"])) == [0, 1, 0, 1], "tuple 结构必须实际翻转 target"
        assert frames[0].shape == (3, 2), "波形数据不得被改动"
        # 结构 2: dict（键 label/labels/y/stability）
        d = _flip_pf39_labels({"y": np.array([1, 0])})
        assert list(np.asarray(d["data"]["y"])) == [0, 1], "dict 结构必须实际翻转"
        # 结构 3: DataFrame
        d2 = _flip_pf39_labels(pd.DataFrame({"stability": [1, 0, 1]}))
        assert list(d2["data"]["stability"]) == [0, 1, 0], "DataFrame 结构必须实际翻转"

    def test_windows_inventory(self):
        from exp.pipelines.plsa_loader import load_windows, list_windows
        names = list_windows()
        assert any("ieee39" in n for n in names) and any("ieee118" in n for n in names)
        z = load_windows("ieee39_windows")
        assert len(z) > 0

    def test_ieee39_sim_and_label(self):
        from exp.pipelines.plsa_loader import load_ieee39_sim, sim_label
        payload = load_ieee39_sim()  # IEEE39_Sim_2400.pkl
        results = payload["results"]
        assert len(results) >= 400
        labels = [sim_label(r)[0] for r in results.values()]
        known = [l for l in labels if l is not None]
        assert known and all(l in (0, 1) for l in known)
        # PLSA 记录：2400 场景，失稳占比高（协议偏严苛）
        assert sum(known) / len(known) > 0.3

    def test_ieee118_pathref(self):
        from pathlib import Path
        from exp.pipelines.plsa_loader import resolve_ieee118
        p = resolve_ieee118()
        assert p.exists(), f"IEEE118_Sim_1200.pkl 引用路径失效: {p}"


# ------------------------------------------------------------------ P0-1 lakehouse
@pytest.mark.lakehouse
class TestLakehouse:
    def test_namespaces(self):
        from exp.pipelines.lakehouse_reader import LakehouseReader, EXPECTED_NAMESPACES
        lh = LakehouseReader()
        ns = lh.namespaces()
        missing = [n for n in EXPECTED_NAMESPACES if n not in ns]
        assert not missing, f"SR1 湖仓缺 namespace: {missing}"

    def test_read_small_table(self):
        from exp.pipelines.lakehouse_reader import LakehouseReader
        lh = LakehouseReader()
        tabs = lh.tables("kelmarsh")
        assert tabs
        df = lh.read(tabs[0], limit=10)
        assert len(df) <= 10

    def test_care_labels_reachable(self):
        from exp.pipelines.lakehouse_reader import LakehouseReader
        lh = LakehouseReader()
        df = lh.care_labels()
        assert len(df) > 0


# ------------------------------------------------------------------ P0-5 ANDES
@pytest.mark.sim
class TestAndesKernel:
    def test_smoke_3_scenarios(self, tmp_path):
        from exp.pgwm.physics.andes_kernel import AndesKernel
        k = AndesKernel("ieee39", seed=7)
        payload = k.generate(3, out=tmp_path / "smoke39.pkl", workers=1)
        s = k.summarize(payload)
        assert s["simulated"] >= 2, f"3 场景中仅 {s['simulated']} 成功: {s}"
        for r in payload["results"].values():
            lab, spread = k.label(r)
            assert lab in (0, 1, None)
