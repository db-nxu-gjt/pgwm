# -*- coding: utf-8 -*-
"""SR2 Scale-I physical kernel: ANDES DAE solver wrapper (WP0 P0-5).

尺度 I（电磁/机电暂态，毫秒–秒）坚持**调用式物理求解器、不学习**——本模块把
电力行业（PLSA）论文已验证的 ANDES 2.0.0 仿真协议封装为 SR2 统一接口：

    from exp.pgwm.physics.andes_kernel import AndesKernel
    k = AndesKernel("ieee39")
    results = k.generate(n=10, out=None)      # -> {'plans': [...], 'results': {...}}

协议（与 PLSA 论文 §4.1 一致）:
    负荷 85%–125% / 惯量缩放 0.5–1.0 / 三相短路 0.06–0.9s / 70% N-1 跳闸 /
    步长 1/60s, 总时长 5s / label: 发散或最大功角差 >180° -> 失稳(1)

场景生成逻辑直接复用迁移来的
    data/plsa/ieee39_sim/generate_dataset.py  (零改动，保持与已生成数据集
    IEEE39_Sim_2400.pkl / IEEE118_Sim_1200.pkl 的场景协议完全可复现)
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Optional

SR2_ROOT = Path(__file__).resolve().parents[3]
GEN_DIR = SR2_ROOT / "data" / "plsa" / "ieee39_sim"
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

import generate_dataset as _gd  # noqa: E402  (PLSA 原始脚本，勿改)


class AndesKernel:
    """调用式暂态物理内核（尺度 I）。SR2 模型在暂态尺度不做任何学习。"""

    CASES = ("ieee39", "ieee118")

    def __init__(self, case: str = "ieee39", seed: int = 2026):
        if case not in self.CASES:
            raise ValueError(f"case must be one of {self.CASES}")
        self.case = case
        self.seed = seed

    # ------------------------------------------------------------- scenario
    def plan(self, n: int) -> list:
        """随机场景参数表（与 PLSA 生成协议一致，可复现）。"""
        return _gd.make_plans(self.case, n, seed=self.seed)

    def run_one(self, plan: tuple):
        """执行单个场景的时域仿真，返回 (cid, status, payload)。"""
        return _gd.sim_one(plan)

    def label(self, result: tuple) -> tuple[Optional[int], Optional[float]]:
        return _gd.label_case(result)

    # ------------------------------------------------------------- generate
    def generate(self, n: int, out: Optional[os.PathLike] = None, workers: int = 2,
                 checkpoint: bool = True) -> dict:
        """批量生成（断点续跑）。out=None 时写 data/plsa/ieee39_sim/<case>_sr2_<n>.pkl"""
        import multiprocessing as mp

        if out is None:
            out = GEN_DIR / f"{self.case}_sr2_{n}.pkl"
        out = Path(out)
        ckpt = Path(str(out) + ".ckpt")

        plans = self.plan(n)
        results, done_ids = {}, set()
        if checkpoint and ckpt.exists():
            try:
                with open(ckpt, "rb") as f:
                    _ck = pickle.load(f)
                results, done_ids = _ck["results"], set(_ck["results"].keys())
            except Exception:
                pass

        pending = [p for p in plans if p[1] not in done_ids]
        with mp.Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_gd.sim_one, pending, chunksize=1)):
                results[res[0]] = res
                if checkpoint and ((i + 1) % 20 == 0 or (i + 1) == len(pending)):
                    with open(ckpt, "wb") as f:
                        pickle.dump({"plans": plans, "results": results}, f)

        payload = {"plans": plans, "results": results,
                   "meta": {"case": self.case, "seed": self.seed,
                            "protocol": "PLSA-paper-4.1", "generator": "andes-2.0.0"}}
        with open(out, "wb") as f:
            pickle.dump(payload, f)
        return payload

    @staticmethod
    def summarize(payload: dict) -> dict:
        results = payload["results"]
        ok = [r for r in results.values() if isinstance(r[2], tuple)]
        unstable = sum(1 for r in ok if _gd.label_case(r)[0] == 1)
        return {"total": len(results), "simulated": len(ok),
                "unstable": unstable, "stable": len(ok) - unstable}
