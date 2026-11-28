"""Optional ArcFace embedding adapter for document↔selfie domain gap.

Frozen InsightFace buffalo_l stays as the base. A small Linear(512→512) is
trained on live↔NID pairs so banking thresholds can stay high without FAR.
Loaded from FACEMATCH_ADAPTER_PATH when present; otherwise identity.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

FACEMATCH_ADAPTER_PATH = os.getenv(
    "FACEMATCH_ADAPTER_PATH",
    str(Path(__file__).resolve().parents[2] / "weights" / "facematch_adapter.pt"),
)

_adapter_state: dict | None = None
_load_attempted = False


def _try_load() -> None:
    global _adapter_state, _load_attempted
    if _load_attempted:
        return
    _load_attempted = True
    path = Path(FACEMATCH_ADAPTER_PATH)
    if not path.is_file():
        logger.info("Face-match adapter not found at %s — using raw ArcFace", path)
        return
    try:
        obj = None
        try:
            import torch

            obj = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            import pickle

            with open(path, "rb") as f:
                obj = pickle.load(f)
        weight = np.asarray(obj["weight"], dtype=np.float32)
        bias = np.asarray(obj.get("bias"), dtype=np.float32) if obj.get("bias") is not None else None
        _adapter_state = {"weight": weight, "bias": bias}
        logger.info("Loaded face-match adapter %s shape=%s", path, weight.shape)
        print(f"[FACEMATCH] adapter loaded {path} shape={weight.shape}", flush=True)
    except Exception:
        logger.exception("Failed to load face-match adapter from %s", path)
        _adapter_state = None


def adapter_loaded() -> bool:
    _try_load()
    return _adapter_state is not None


def adapt_embedding(emb: Optional[list[float] | np.ndarray]) -> Optional[list[float]]:
    """Apply adapter + L2 normalize. Returns None if input empty."""
    if emb is None:
        return None
    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        return None
    _try_load()
    if _adapter_state is not None:
        w = _adapter_state["weight"]
        b = _adapter_state["bias"]
        out = w @ vec
        if b is not None:
            out = out + b
        vec = out
    n = float(np.linalg.norm(vec) + 1e-8)
    vec = vec / n
    return vec.astype(np.float32).tolist()


def adapt_embeddings(embs: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for e in embs:
        a = adapt_embedding(e)
        if a is not None:
            out.append(a)
    return out
