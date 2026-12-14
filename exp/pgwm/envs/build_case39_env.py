# -*- coding: utf-8 -*-
"""B1: 将 pandapower IEEE39（New England）网构建为本地 Grid2Op 环境。

背景（执行计划 §3-B1）：远程下载在 grid2op 1.12 已移除且国内网络受限，
因此复用 PLSA/pandapower 的 case39 自建第二个电网环境
（第一个为 SR1 已就位的 l2rpn_case14_sandbox），满足"≥2 个电网环境"验收。

构建流程（两段式，先提取命名再写 chronics）：
  1. ppn.case39() → grid.json（pandapower json，PandaPowerBackend 直接加载）
  2. 最小环境（chronics_class=ChangeNothing）make → 提取 env 命名
     （gen_X_Y / load_X_Y，chronics 列名必须与之严格一致）
  3. 写 prods_charac.csv + grid_layout.json
  4. 写 chronics：0000..0003，每条 1008 步 5min 间隔（3.5 天），
     负荷 = 基准值 × 日周期正弦 × 噪声；发电 = 基准出力 × 微扰（slack 平衡）；
     forecasted 文件 = 真值 + 小噪声（近完美预报）
  5. 终版 config.py（Multifolder + GridStateFromFileWithForecasts + 热稳极限）
  6. sanity：make → reset → 5 步 do-nothing，断言不发散

产出：SR2/data/grid2op_envs/ieee39_g2o/
用法 (sr2 env): python exp/pgwm/envs/build_case39_env.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SR2_ROOT = Path(__file__).resolve().parents[3]
ENV_DIR = SR2_ROOT / "data" / "grid2op_envs" / "ieee39_g2o"
N_CHRONICS, STEPS, DT_MIN = 4, 1008, 5
SEED = 2026


def _step(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def write_grid_and_layout() -> None:
    """grid.json（pandapower json）+ 圆形布局。"""
    import pandapower as pp
    import pandapower.networks as ppn

    net = ppn.case39()
    pp.to_json(net, os.fspath(ENV_DIR / "grid.json"))
    n_sub = len(net.bus)
    layout = {f"sub_{i}": [float(100 * np.cos(2 * np.pi * i / n_sub)),
                           float(100 * np.sin(2 * np.pi * i / n_sub))]
              for i in range(n_sub)}
    (ENV_DIR / "grid_layout.json").write_text(json.dumps(layout, indent=1),
                                              encoding="utf-8")
    _step(f"grid.json written: n_bus={n_sub}, n_gen={len(net.gen)}, "
          f"n_load={len(net.load)}, n_line={len(net.line)}+{len(net.trafo)}trafo")


def make_mini_env():
    """最小环境（ChangeNothing）→ 提取 grid2op 命名与热稳参考。"""
    import grid2op
    from grid2op.Action import PlayableAction
    from grid2op.Backend import PandaPowerBackend
    from grid2op.Rules import DefaultRules
    from grid2op.Reward import FlatReward

    (ENV_DIR / "config.py").write_text(
        "from grid2op.Action import PlayableAction\n"
        "from grid2op.Reward import FlatReward\n"
        "from grid2op.Rules import DefaultRules\n"
        "from grid2op.Chronics import ChangeNothing\n"
        "from grid2op.Backend import PandaPowerBackend\n\n"
        "config = {\n"
        "    'backend': PandaPowerBackend,\n"
        "    'action_class': PlayableAction,\n"
        "    'observation_class': None,\n"
        "    'reward_class': FlatReward,\n"
        "    'gamerules_class': DefaultRules,\n"
        "    'chronics_class': ChangeNothing,\n"
        "    'grid_value_class': ChangeNothing,\n"
        "    'volagecontroler_class': None,\n"
        "    'names_chronics_to_grid': None,\n"
        "}\n",
        encoding="utf-8")
    env = grid2op.make(os.fspath(ENV_DIR), gamerules_class=DefaultRules,
                       reward_class=FlatReward, action_class=PlayableAction)
    names = {"gen": list(env.name_gen), "load": list(env.name_load),
             "line": list(env.name_line), "sub": list(env.name_sub)}
    # 初始潮流作热稳参考：限值取 3×最大观测潮流（下限 100A）。取值过紧会在
    # reset 时触发线路连锁切除 → 孤立母线 → 潮流发散（B1 调试实测教训）
    obs = env.reset(seed=SEED, options=None)
    a_ref = np.abs(np.asarray(obs.a_or, dtype=np.float64))
    thermal = [float(round(v, 1)) for v in np.maximum(3.0 * a_ref, 100.0)]
    vm = {g: float(v) for g, v in zip(env.name_gen, obs.gen_v)}
    env.close()
    return names, thermal, vm


def write_prods_charac(names: dict) -> pd.DataFrame:
    """prods_charac.csv：grid2op 发电单元特性（含 ext_grid 汇总为 slack 机组）。"""
    import pandapower.networks as ppn

    net = ppn.case39()
    # 发电节点 → sub_id 映射（gen 表 + ext_grid 各占若干 grid2op 机组）
    bus_sub = dict(zip(net.bus.index, net.bus["zone"] if "zone" in net.bus else net.bus.index))
    rows = []
    for i, gname in enumerate(names["gen"]):
        rows.append({"Pmax": 1200.0, "Pmin": 0.0, "name": gname, "type": "thermal",
                     "bus": int(gname.split("_")[1]), "max_ramp_up": 100,
                     "max_ramp_down": 100, "min_up_time": 0, "min_down_time": 0,
                     "marginal_cost": 10, "shut_down_cost": 0, "start_cost": 0,
                     "x": 0.0, "y": 0.0, "V": 1.0})
    df = pd.DataFrame(rows)
    df.to_csv(ENV_DIR / "prods_charac.csv", index=False)
    return df


def write_chronics(names: dict, vm: dict, gen_p0: np.ndarray,
                   load_p0: np.ndarray, load_q0: np.ndarray) -> None:
    """4 条 chronics：负荷日周期 + 噪声，发电基值微扰（slack 平衡）。"""
    rng = np.random.default_rng(SEED)
    t = np.arange(STEPS)
    for c in range(N_CHRONICS):
        d = ENV_DIR / "chronics" / f"{c:04d}"
        d.mkdir(parents=True, exist_ok=True)
        phase = rng.uniform(0, 2 * np.pi)
        # 负荷：基准 ×（0.88 + 0.12·日周期）× 高斯微扰，总量 ±6%
        prof = 0.88 + 0.12 * np.cos(2 * np.pi * t / STEPS + phase) \
            + 0.02 * np.sin(4 * np.pi * t / STEPS + phase)
        lp = load_p0[None, :] * prof[:, None] * rng.normal(1.0, 0.01, (STEPS, 1))
        lq = load_q0[None, :] * prof[:, None] * rng.normal(1.0, 0.01, (STEPS, 1))
        # 发电：基准出力 × 微扰（平衡机吸收差额）
        gp = gen_p0[None, :] * rng.normal(1.0, 0.01, (STEPS, 1)) \
            * rng.normal(1.0, 0.005, (STEPS, len(gen_p0)))
        gp = np.clip(gp, 0.0, None)
        gv = np.tile(np.array([vm.get(n, 1.0) for n in names["gen"]]),
                     (STEPS, 1)).astype(float)
        cols_p = names["gen"]
        cols_l = names["load"]
        arrs = {"prod_p": (gp, cols_p), "prod_v": (gv, cols_p),
                "load_p": (lp, cols_l), "load_q": (lq, cols_l)}
        for tag in arrs:  # 真值 + 预报（预报 = 真值 × 1.01 微扰）
            a, cols = arrs[tag]
            pd.DataFrame(a, columns=cols).to_csv(d / f"{tag}.csv.bz2",
                                                 sep=";", index=False)
            pd.DataFrame(a * 1.01, columns=cols).to_csv(
                d / f"{tag}_forecasted.csv.bz2", sep=";", index=False)
        (d / "start_datetime.info").write_text("2020-01-01 00:00\n")
        (d / "time_interval.info").write_text(f"{DT_MIN:02d}:00\n")
    _step(f"chronics written: {N_CHRONICS} x {STEPS} steps @ {DT_MIN}min")


def write_final_config(thermal: list[float]) -> None:
    """终版 config：Multifamily + GridStateFromFileWithForecasts + 热稳极限。

    Backend 说明：n_busbar=2 的复制母线网在 check_connectivity=False 时
    pandapower NR 对空载第二母线不收敛（grid2op 默认关闭连通性检查），
    故子类化 PandaPowerBackend 强制连通性检查 + 平启动。
    """
    (ENV_DIR / "config.py").write_text(
        "from grid2op.Action import PlayableAction\n"
        "from grid2op.Reward import FlatReward\n"
        "from grid2op.Rules import DefaultRules\n"
        "from grid2op.Chronics import Multifolder, GridStateFromFileWithForecasts\n"
        "from grid2op.Backend import PandaPowerBackend\n"
        "from grid2op.Parameters import Parameters\n"
        "import pandapower as _pp\n\n"
        "class FlatInitBackend(PandaPowerBackend):\n"
        "    \"\"\"强制连通性检查 + 平启动：修复双母线空载网 NR 不收敛。\"\"\"\n\n"
        "    def _aux_runpf_pp(self, is_dc):\n"
        "        if is_dc:\n"
        "            _pp.rundcpp(self._grid, check_connectivity=True, init='flat')\n"
        "        else:\n"
        "            _pp.runpp(self._grid, check_connectivity=True, init='flat',\n"
        "                      numba=False, lightsim2grid=False,\n"
        "                      max_iteration=self._max_iter,\n"
        "                      distributed_slack=self._dist_slack)\n"
        "        if self._grid.res_gen.isnull().values.any():\n"
        "            raise _pp.powerflow.LoadflowNotConverged(\n"
        "                'Divergence due to NaN values in res_gen table')\n\n"
        "# 世界模型采集期不希望随机线路切除中断 episode（parameters.json 控制）\n\n"
        f"thermal_limits = {thermal!r}\n\n"
        "config = {\n"
        "    'backend': FlatInitBackend,\n"
        "    'action_class': PlayableAction,\n"
        "    'observation_class': None,\n"
        "    'reward_class': FlatReward,\n"
        "    'gamerules_class': DefaultRules,\n"
        "    'chronics_class': Multifolder,\n"
        "    'grid_value_class': GridStateFromFileWithForecasts,\n"
        "    'volagecontroler_class': None,\n"
        "    'thermal_limits': thermal_limits,\n"
        "    'names_chronics_to_grid': None,\n"
        "}\n",
        encoding="utf-8")
    (ENV_DIR / "parameters.json").write_text(
        json.dumps({"NO_OVERFLOW_DISCONNECTION": True}), encoding="utf-8")
    _step("final config.py + parameters.json written")


def sanity_check() -> dict:
    """make + reset + 5 步 do-nothing：断言潮流不发散。"""
    import grid2op

    env = grid2op.make(os.fspath(ENV_DIR))
    obs = env.reset(seed=SEED, options=None)
    for _ in range(5):
        obs, *_ = env.step(env.action_space())
        assert not np.any(np.isnan(obs.rho)), "潮流发散：rho 含 NaN"
    info = {"n_sub": env.n_sub, "n_gen": env.n_gen, "n_load": env.n_load,
            "n_line": env.n_line, "n_chronics": N_CHRONICS, "steps": STEPS}
    env.close()
    _step(f"sanity OK: {info}")
    return info


def main() -> None:
    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    ENV_DIR.mkdir(parents=True)
    write_grid_and_layout()
    names, thermal, vm = make_mini_env()
    _step(f"names extracted: {len(names['gen'])} gen / {len(names['load'])} load / "
          f"{len(names['line'])} line / {len(names['sub'])} sub")
    write_prods_charac(names)

    # 发电/负荷基值：与 grid.json 同源（pandapower case39）。
    # grid2op 机组顺序 = [gen_29_0..gen_38_8（net.gen 按行）, gen_30_9（ext_grid
    # slack 排最后，p 设定值由平衡机自平衡，置 0）]，列名以 env.name_gen 为准
    import pandapower.networks as ppn
    net = ppn.case39()
    gen_p0 = np.concatenate([net.gen["p_mw"].to_numpy(np.float64), [0.0]])
    load_p0 = net.load["p_mw"].to_numpy(np.float64)
    load_q0 = net.load["q_mvar"].to_numpy(np.float64)
    assert len(gen_p0) == len(names["gen"]), \
        f"gen 数不匹配: {len(gen_p0)} vs {len(names['gen'])}"
    assert len(load_p0) == len(names["load"]), \
        f"load 数不匹配: {len(load_p0)} vs {len(names['load'])}"
    write_chronics(names, vm, gen_p0, load_p0, load_q0)
    write_final_config(thermal)
    info = sanity_check()
    print("BUILD-OK", json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
