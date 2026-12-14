# -*- coding: utf-8 -*-
"""ModelScope weight fetcher（hf-mirror 已失效的替代通道，2026-11-04 实测）.

背景：hf-mirror.com 现将 API 与文件请求 308 重定向回 huggingface.co（直连 SSL
中断），通道实质死亡。ModelScope（阿里）国内直连稳定，镜像了部分 HF 仓库。

Run (sr2 env, SR2 根目录):
    python exp/scripts/fetch_models_modelscope.py [name ...]

每个文件支持断点续传（HTTP Range + .part 临时文件），完成后校验字节数。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import requests

SR2_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = SR2_ROOT / "data" / "external" / "models"
MS = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={path}"

# name -> (modelscope repo, 需要的文件)；大文件优先 safetensors，跳过 tflite/onnx/msgpack
MODELS = {
    "chronos2": ("amazon/chronos-2",
                 ["config.json", "configuration.json", "model.safetensors", "README.md"]),
    "gpt2": ("openai-community/gpt2",
             ["config.json", "generation_config.json", "model.safetensors",
              "merges.txt", "vocab.json", "encoder.json", "tokenizer.json",
              "tokenizer_config.json", "README.md"]),
}

UA = {"User-Agent": "Mozilla/5.0"}


def fetch_file(repo: str, path: str, dest: Path, tries: int = 6) -> bool:
    """单文件下载（断点续传）。"""
    if dest.exists():
        print(f"[skip] {dest.name} 已存在", flush=True)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    url = MS.format(repo=repo, path=path)
    for i in range(1, tries + 1):
        pos = part.stat().st_size if part.exists() else 0
        headers = dict(UA)
        if pos:
            headers["Range"] = f"bytes={pos}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code not in (200, 206):
                    print(f"[http {r.status_code}] {repo}/{path}", flush=True)
                    return False
                total = int(r.headers.get("content-length", 0)) + (pos if r.status_code == 206 else 0)
                mode = "ab" if r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if total and part.stat().st_size != total:
                print(f"[size mismatch] {part.stat().st_size} != {total}，重试", flush=True)
                continue
            part.rename(dest)
            print(f"[ok] {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return True
        except Exception as e:
            wait = min(30 * i, 120)
            print(f"[retry {i}/{tries}] {path}: {type(e).__name__} {str(e)[:70]} sleep {wait}s", flush=True)
            time.sleep(wait)
    print(f"[give-up] {repo}/{path}", flush=True)
    return False


def fetch_model(name: str) -> bool:
    repo, files = MODELS[name]
    print(f"=== {name} <- modelscope:{repo} ===", flush=True)
    ok = True
    for f in files:
        if f.lower().endswith((".tflite", ".msgpack", ".onnx")):
            continue
        ok &= fetch_file(repo, f, OUT_DIR / name / Path(f).name)
    return ok


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    results = {n: fetch_model(n) for n in names}
    print("SUMMARY", results, flush=True)
    sys.exit(0 if all(results.values()) else 1)
