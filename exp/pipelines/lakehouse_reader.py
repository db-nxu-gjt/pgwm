# -*- coding: utf-8 -*-
"""SR2 -> SR1 lakehouse reader (WP0 P0-1).

Read-only access to the SR1 Iceberg lakehouse (Nessie REST catalog on top of
SeaweedFS S3).  Data is NOT copied into SR2; every consumer pulls aligned
tables on demand.

Connection defaults mirror SR1/scripts/config.py and can be overridden with
the SR1_* environment variables:

    SR1_NESSIE_URI        (default http://127.0.0.1:19120/iceberg)
    SR1_S3_ENDPOINT       (default http://127.0.0.1:9000)
    SR1_S3_ACCESS_KEY     (default sr1admin)
    SR1_S3_SECRET_KEY     (default sr1lakehouse2026)

Usage:
    from exp.pipelines.lakehouse_reader import LakehouseReader
    lh = LakehouseReader()
    lh.namespaces()                     # ['care', 'kelmarsh', ...]
    lh.tables("kelmarsh")               # table identifiers
    df = lh.read("care", "<table>")     # pandas DataFrame (small scans)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable, Optional

NESSIE_URI = os.environ.get("SR1_NESSIE_URI", "http://127.0.0.1:19120/iceberg")
S3_ENDPOINT = os.environ.get("SR1_S3_ENDPOINT", "http://127.0.0.1:9000")
# 凭据仅指向本地 docker 湖仓栈（见 data/README.md），请通过环境变量注入，
# 不要把真实凭据提交到版本库
S3_ACCESS_KEY = os.environ.get("SR1_S3_ACCESS_KEY", "sr1admin")
S3_SECRET_KEY = os.environ.get("SR1_S3_SECRET_KEY", "changeme")

# SR1 入库状态（2026-10-21，SR1 方案 §4.1）：5 数据集 494 表 + tsg 4 表；
# 2026-11-02 实测另含 grid2op / power / tsg_bench
EXPECTED_NAMESPACES = ("care", "kelmarsh", "l2rpn_wcci", "penmanshiel", "tep", "tsg",
                       "era5", "grid2op", "power", "tsg_bench")


class LakehouseUnavailableError(RuntimeError):
    """Raised when the Nessie catalog or S3 backend cannot be reached."""


def _catalog_props() -> dict:
    return {
        "type": "rest",
        "uri": NESSIE_URI,
        "s3.endpoint": S3_ENDPOINT,
        "s3.access-key-id": S3_ACCESS_KEY,
        "s3.secret-access-key": S3_SECRET_KEY,
        "s3.path-style-access": "true",
    }


@lru_cache(maxsize=1)
def get_catalog():
    from pyiceberg.catalog import load_catalog
    return load_catalog("sr2_ro", **_catalog_props())


class LakehouseReader:
    """Thin read-only facade over the SR1 Nessie/Iceberg catalog."""

    def __init__(self):
        try:
            self.cat = get_catalog()
            self.cat.list_namespaces()  # connectivity probe
        except Exception as e:  # pragma: no cover - depends on services
            raise LakehouseUnavailableError(
                f"SR1 lakehouse unreachable at {NESSIE_URI}: {e}\n"
                "Start the SR1 docker stack (Nessie + SeaweedFS) first."
            ) from e

    # ------------------------------------------------------------- discovery
    def namespaces(self) -> list[str]:
        return sorted(ns[0] if isinstance(ns, tuple) else ns for ns in self.cat.list_namespaces())

    def tables(self, namespace: str) -> list[str]:
        idents = self.cat.list_tables(namespace)
        return sorted(".".join(i) if not isinstance(i, str) else i for i in idents)

    def inventory(self) -> dict:
        return {ns: self.tables(ns) for ns in self.namespaces()}

    # ----------------------------------------------------------------- reads
    def schema_names(self, ident: str) -> list[str]:
        """schema 字段名（按位置索引用——断裂表头列名不可信，见 scada_clean）。"""
        return [f.name for f in self.cat.load_table(ident).schema().fields]

    def read_positional(self, ident: str, positions: list[int]) -> "pd.DataFrame":
        """按 schema 位置读取列子集（返回列顺序 = positions 顺序）。

        用于 A2 列裁剪：只读核心通道对应的位置列，避免全表 8+ GiB 内存峰值。
        """
        import pandas as pd
        names = self.schema_names(ident)
        fields = [names[p] for p in positions]
        table = self.cat.load_table(ident)
        df = table.scan(selected_fields=fields).to_arrow().to_pandas()
        df.columns = list(positions)  # 去掉不可信的列名，位置即语义
        return df

    def read_arrow(self, ident: str, ref: Optional[str] = None, limit: Optional[int] = None):
        """Full (or limited) scan as an Arrow Table. `ref` = Nessie branch/tag."""
        table = self.cat.load_table(ident) if ref is None else self.cat.load_table(ident, ref)
        scan = table.scan()
        if limit is not None:
            try:  # pyiceberg <0.12: DataScan.limit(n) 方法
                scan = scan.limit(limit)
                return scan.to_arrow()
            except TypeError:  # pyiceberg 0.12: limit 为属性，全量读后切片
                return scan.to_arrow().slice(0, limit)
        return scan.to_arrow()

    def read(self, ident: str, ref: Optional[str] = None, limit: Optional[int] = None):
        return self.read_arrow(ident, ref=ref, limit=limit).to_pandas()

    def row_count(self, ident: str, ref: Optional[str] = None) -> int:
        table = self.cat.load_table(ident) if ref is None else self.cat.load_table(ident, ref)
        return len(table.scan().to_arrow())

    def head(self, ident: str, n: int = 5):
        return self.read(ident, limit=n)

    # ------------------------------------------------------------ SR2 views
    def care_labels(self):
        """CARE 45 异常 + 50 正常区间标注（G2 门主战场）——三个风场的 event_info 合并。"""
        tabs = [t for t in self.tables("care") if "event_info" in t]
        if not tabs:
            raise KeyError(f"no care.*event_info table; have {self.tables('care')}")
        import pandas as pd
        return pd.concat([self.read(t) for t in tabs], ignore_index=True)

    def scada_tables(self, farm: str, turbine: Optional[str] = None) -> list[str]:
        """10min SCADA 表（湖仓表名为 turbine_data_<farm>_<tid>_<start>_<end>_<sn>）。

        Kelmarsh 6 机组 x 7 年表、Penmanshiel 14 机组（01-15 缺 03）x ~10 年表。
        turbine id 用正则从表名机组位提取，避免两位机组号误匹配日期段。
        """
        import re
        pat = re.compile(rf"^{farm}\.turbine_data_{farm}_(\d+)_\d{{4}}")
        tabs = [t for t in self.tables(farm) if pat.match(t)]
        if turbine is not None:
            tabs = [t for t in tabs if pat.match(t).group(1) == str(turbine).zfill(2) or
                    pat.match(t).group(1) == str(turbine)]
        if not tabs:
            raise KeyError(f"no turbine_data table matched farm={farm!r} turbine={turbine!r}")
        return sorted(tabs)  # 按表名（含起始日期）排序即时间序

    def kelmarsh_scada(self, turbine: Optional[str] = None, limit: Optional[int] = None):
        """Kelmarsh 10min SCADA（正常行为建模训练集），全部年表按时间合并。"""
        tabs = self.scada_tables("kelmarsh", turbine=turbine)
        import pandas as pd
        if limit is not None:
            return self.read(tabs[0], limit=limit)
        return pd.concat([self.read(t) for t in tabs], ignore_index=True)

    def topo_versions(self):
        """L2RPN WCCI 拓扑版本记录（拓扑条件化输入，11.5 万条）。"""
        return self.read("l2rpn_wcci.topo_index" if self._exists("l2rpn_wcci.topo_index")
                         else next(t for t in self.tables("l2rpn_wcci") if "topo" in t.lower()))

    def _exists(self, ident: str) -> bool:
        ns = ident.split(".")[0]
        return ident in self.tables(ns)

    def summary(self) -> dict:
        """ inventory + 行数（抽样大表跳过）。"""
        inv = self.inventory()
        return {ns: {"n_tables": len(ts), "tables": ts} for ns, ts in inv.items()}
