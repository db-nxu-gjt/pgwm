# -*- coding: utf-8 -*-
"""A1 零样本骨干适配层。

统一接口：`forecast(context: list[np.ndarray], horizon: int) -> np.ndarray (B, H)`
（点预测）。可用性探测：`probe()` 返回 (ok, reason)——依赖缺失/权重缺失均不抛异常，
由评测管线跳过并记录（诚实报告，不静默假装跑过）。

骨干清单（执行计划 A1）：
  timesfm25  google/timesfm-2.5-200m-pytorch   —— 已落盘
  chronos2   amazon/chronos-2                  —— 已落盘
  tirex      NX-AI/TiRex                       —— 权重已落盘，但运行时依赖
             （xLSTM 内核，官方仅 GitHub 源 + Linux/triton）在国内网络下不可得，
             Windows 环境标记 unavailable，报告注明
  sundial / moirai2                              —— hf-mirror 308 回死亡源 + 无镜像，
             权重不可得，标记 optional（fetch_models_retry.py 保留 repo id）
  persistence / seasonal_naive                   —— 内部 numpy 基线（管线 sanity + 排名参照）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR2_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = SR2_ROOT / "data" / "external" / "models"

# 统一推理上下文（各骨干均 ≥2048：timesfm 16384 / chronos2 8192）
CONTEXT_LEN = 2048


class BackboneAdapter:
    """骨干适配基类：懒加载 + 可用性探测。"""

    name: str = "base"
    kind: str = "tsfm"  # tsfm | baseline

    def __init__(self) -> None:
        self._model = None

    def probe(self) -> tuple[bool, str]:
        """(可用, 不可用原因)。子类覆写。"""
        return True, ""

    def _load(self) -> None:
        raise NotImplementedError

    def forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        """context: 变长 1D 序列列表；返回 (B, H) 点预测。"""
        if self._model is None:
            self._load()
        return self._forecast(context, horizon)

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        raise NotImplementedError


class PersistenceAdapter(BackboneAdapter):
    """persistence：最后值重复（零成本 sanity 基线）。"""

    name = "persistence"
    kind = "baseline"

    def _load(self) -> None:
        pass

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        return np.stack([np.full(horizon, c[-1], dtype=np.float64) for c in context])


class SeasonalNaiveAdapter(BackboneAdapter):
    """季节朴素基线（滞后 season 步周期复制），GIFT-Eval 常用参照。"""

    name = "seasonal_naive"
    kind = "baseline"

    def __init__(self, season: int = 24) -> None:
        super().__init__()
        self.season = season

    def _load(self) -> None:
        pass

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        out = np.empty((len(context), horizon), dtype=np.float64)
        for i, c in enumerate(context):
            s = self.season
            idx = np.arange(horizon) % s
            out[i] = c[-s:][idx]
        return out


class TimesFM25Adapter(BackboneAdapter):
    """TimesFM 2.5-200M（torch 后端，本地 safetensors）。

    API：model.compile(ForecastConfig) → model.forecast(horizon, inputs)。
    max_context/max_horizon 必须分别对齐 patch(32)/输出 patch(128)。
    """

    name = "timesfm25"
    kind = "tsfm"
    WEIGHTS = MODELS_DIR / "timesfm25"

    def probe(self) -> tuple[bool, str]:
        if not (self.WEIGHTS / "model.safetensors").exists():
            return False, "weights missing (data/external/models/timesfm25)"
        try:
            import timesfm  # noqa: F401
            from timesfm import TimesFM_2p5_200M_torch  # noqa: F401
            return True, ""
        except Exception as e:  # ImportError 或 API 变更
            return False, f"timesfm package unavailable: {type(e).__name__} {e}"

    def _load(self) -> None:
        import torch
        from timesfm import TimesFM_2p5_200M_torch
        from timesfm.configs import ForecastConfig

        m = TimesFM_2p5_200M_torch(torch_compile=False)  # Windows 无 triton，不编译
        m.load_checkpoint(str(self.WEIGHTS))
        m.compile(ForecastConfig(
            max_context=CONTEXT_LEN,          # 已对齐 32
            max_horizon=768,                  # 已对齐 128，覆盖 720
            per_core_batch_size=64,
            normalize_inputs=True,
            return_backcast=False,
        ))
        self._model = m
        self._torch = torch

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        pts, _q = self._model.forecast(horizon=horizon, inputs=[np.asarray(c, np.float32) for c in context])
        return np.asarray(pts, dtype=np.float64)


class Chronos2Adapter(BackboneAdapter):
    """Amazon Chronos-2（本地 safetensors，Chronos2Pipeline）。

    predict 返回 list[(n_variates, n_quantiles, H)]，取 q=0.5 中位数。
    """

    name = "chronos2"
    kind = "tsfm"
    WEIGHTS = MODELS_DIR / "chronos2"

    def probe(self) -> tuple[bool, str]:
        if not (self.WEIGHTS / "model.safetensors").exists():
            return False, "weights missing (data/external/models/chronos2)"
        try:
            from chronos import Chronos2Pipeline  # noqa: F401
            return True, ""
        except Exception as e:
            return False, f"chronos package unavailable: {type(e).__name__} {e}"

    def _load(self) -> None:
        import torch
        from chronos import Chronos2Pipeline

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = Chronos2Pipeline.from_pretrained(
            str(self.WEIGHTS), device_map=dev, torch_dtype=torch.float32
        )

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        import torch

        with torch.no_grad():
            preds = self._model.predict(
                [np.asarray(c, np.float32) for c in context],
                prediction_length=horizon,
                batch_size=128,
                context_length=CONTEXT_LEN,
            )
        q = self._model.quantiles
        i50 = int(np.argmin(np.abs(np.asarray(q) - 0.5)))
        out = np.stack([p[0, i50].cpu().numpy() for p in preds])
        return np.asarray(out, dtype=np.float64)


class TiRexAdapter(BackboneAdapter):
    """NX-AI TiRex。依赖 GitHub 源安装 + xLSTM CUDA 内核（国内网络/Windows 不可得）。"""

    name = "tirex"
    kind = "tsfm"
    WEIGHTS = MODELS_DIR / "tirex"

    def probe(self) -> tuple[bool, str]:
        if not (self.WEIGHTS / "model.ckpt").exists():
            return False, "weights missing (data/external/models/tirex)"
        try:
            from tirex import TiRexModel  # noqa: F401
            return True, ""
        except Exception as e:
            return False, f"tirex runtime unavailable (xLSTM kernels, GitHub-only install): {type(e).__name__}"

    def _load(self) -> None:
        from tirex import TiRexModel
        self._model = TiRexModel.from_pretrained(str(self.WEIGHTS))

    def _forecast(self, context: list[np.ndarray], horizon: int) -> np.ndarray:
        _qs, mean = self._model.forecast(context, prediction_length=horizon)
        return np.asarray(mean, dtype=np.float64)


BACKBONES: dict[str, type[BackboneAdapter]] = {
    "timesfm25": TimesFM25Adapter,
    "chronos2": Chronos2Adapter,
    "tirex": TiRexAdapter,
    "sundial": None,      # 权重不可得（optional），占位保持计划骨干清单完整
    "moirai2": None,      # 同上
    "persistence": PersistenceAdapter,
    "seasonal_naive": SeasonalNaiveAdapter,
}
