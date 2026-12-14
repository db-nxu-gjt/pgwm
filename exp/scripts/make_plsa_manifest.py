# -*- coding: utf-8 -*-
"""Generate data/manifests/plsa.csv: SHA-256 + size for every migrated PLSA asset.

Run (sr2 env, SR2 root):  python exp/scripts/make_plsa_manifest.py
"""

from __future__ import annotations

import hashlib
import csv
from pathlib import Path

SR2_ROOT = Path(__file__).resolve().parents[2]
PLSA_DIR = SR2_ROOT / "data" / "plsa"

# 5.4 GB IEEE118 pkl 以引用方式登记，不复制不校验
PATHREF_FILES = {"ieee39_sim/IEEE118_Sim_1200.pkl.pathref"}


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    rows = []
    for p in sorted(PLSA_DIR.rglob("*")):
        if not p.is_file() or p.name == "plsa.csv":
            continue
        rel = p.relative_to(PLSA_DIR).as_posix()
        if rel in PATHREF_FILES or rel.endswith(".pathref"):
            rows.append({"file": rel, "bytes": p.stat().st_size, "sha256": "PATHREF",
                         "src": p.read_text(encoding="utf-8").strip()})
            continue
        rows.append({"file": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "src": ""})

    out = PLSA_DIR / "plsa.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256", "src"])
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE {out}  ({len(rows)} files, "
          f"{sum(r['bytes'] for r in rows)/2**30:.2f} GiB tracked)")


if __name__ == "__main__":
    main()
