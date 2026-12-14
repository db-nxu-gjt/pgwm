# -*- coding: utf-8 -*-
"""Retry-loop HF weight fetcher (网络对 hf-mirror 间歇性 SSL 中断，实测 2026-11-02).

Run (sr2 env):  python exp/scripts/fetch_models_retry.py [model ...]
模型清单见 data/fetch_external.ps1 $MODELS。每模型最多重试 8 次，指数退避。
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

SR2_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]

MODELS = {
    "sundial": "thuml/Sundial",
    "chronos2": "amazon/chronos-2",
    "tirex": "NX-AI/TiRex",
    "moirai2": "Salesforce/moirai-2.0-R",
    "timesfm25": "google/timesfm-2.5-200m-pytorch",
    # A5/GPT4TS(One-Fits-All) 骨干：GPT-2 124M（config+权重+tokenizer）
    "gpt2": "openai-community/gpt2",
}


def fetch(name: str, repo: str, tries: int = 8) -> bool:
    from huggingface_hub import snapshot_download
    for i in range(1, tries + 1):
        try:
            p = snapshot_download(repo, local_dir=str(SR2_ROOT / "data" / "external" / "models" / name),
                                  ignore_patterns=["*.msgpack", "*.onnx"])
            print(f"[ok] {name} -> {p}", flush=True)
            return True
        except Exception as e:
            wait = min(60 * i, 300)
            print(f"[retry {i}/{tries}] {name}: {type(e).__name__} {str(e)[:90]} sleep {wait}s", flush=True)
            time.sleep(wait)
    print(f"[give-up] {name}", flush=True)
    return False


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    for n in names:
        fetch(n, MODELS[n])
