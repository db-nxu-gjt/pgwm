# -*- coding: utf-8 -*-
"""GIFT-Eval 电力相关通道数据拉取（A1 骨干选型评测用）。

网络背景：HF 官方源不可达，hf-mirror 对 Salesforce/GIFT-Eval 返回 404；
ModelScope 官方镜像 `Salesforce/GiftEval` 直链可用（实测 2026-11-05）。
仓库布局：<dataset>/<freq>/data-*.arrow（HF datasets IPC 格式）。

Run (sr2 env):  python exp/scripts/fetch_gifteval.py [dataset_freq ...]
落盘：data/external/gifteval/<dataset>_<FREQ>/data-*.arrow（loader 同布局）
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

SR2_ROOT = Path(__file__).resolve().parents[2]
DEST = SR2_ROOT / "data" / "external" / "gifteval"

# A1 电力相关通道（GIFT-Eval 能源域）：electricity / solar / ett1 / ett2
# 键名 <dataset>_<FREQ> 与 run_a1_zero_shot.py POWER_DATASETS 对应
POWER_DATASETS = {
    "electricity_H": "electricity/H",
    "electricity_15T": "electricity/15T",
    "solar_H": "solar/H",
    "solar_10T": "solar/10T",
    "ett1_H": "ett1/H",
    "ett2_H": "ett2/H",
}
BASE = "https://www.modelscope.cn/api/v1/datasets/Salesforce/GiftEval/repo"


def fetch_one(key: str, sub: str, tries: int = 6) -> bool:
    out_dir = DEST / key
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) 取文件清单
    for i in range(1, tries + 1):
        try:
            r = requests.get(f"{BASE}/tree", params={"Revision": "master", "Root": sub}, timeout=30)
            r.raise_for_status()
            files = [f for f in r.json()["Data"]["Files"]
                     if f["Type"] == "blob"
                     and (f["Name"].startswith("data-") and f["Name"].endswith(".arrow")
                          or f["Name"].endswith(".json"))]
            break
        except Exception as e:
            print(f"[tree retry {i}/{tries}] {key}: {type(e).__name__} {e}", flush=True)
            time.sleep(min(30 * i, 120))
    else:
        return False

    ok_all = True
    for f in files:
        dest = out_dir / f["Name"]
        if dest.exists() and dest.stat().st_size == f["Size"]:
            print(f"[skip] {key}/{f['Name']} ({f['Size'] / 2**20:.1f}MB 已存在)", flush=True)
            continue
        got = False
        for i in range(1, tries + 1):
            try:
                with requests.get(f"{BASE}", params={"Revision": "master", "FilePath": f"{sub}/{f['Name']}"},
                                  stream=True, timeout=(30, 300)) as r:
                    r.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as w:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            w.write(chunk)
                tmp.rename(dest)
                print(f"[ok] {key}/{f['Name']} ({f['Size'] / 2**20:.1f}MB)", flush=True)
                got = True
                break
            except Exception as e:
                print(f"[dl retry {i}/{tries}] {key}/{f['Name']}: {type(e).__name__} {str(e)[:80]}", flush=True)
                time.sleep(min(30 * i, 120))
        ok_all &= got
    return ok_all


if __name__ == "__main__":
    names = sys.argv[1:] or list(POWER_DATASETS)
    done = sum(fetch_one(n, POWER_DATASETS[n]) for n in names)
    print(f"[done] {done}/{len(names)} datasets fetched -> {DEST}", flush=True)
