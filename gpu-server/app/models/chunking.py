"""Frame-index chunking for the temporal model (pure numpy, unit-testable)."""

from __future__ import annotations

import numpy as np


def chunk_indices(n: int, chunk: int) -> list[np.ndarray]:
    """Index arrays covering n frames with full-length chunks of real footage.

    - n >= chunk: consecutive windows; a short tail becomes one extra window
      aligned to the end (overlapping the previous one) — never padded.
    - 0 < n < chunk: one window resampled uniformly by index (frames repeat
      evenly), instead of zero-padding with black frames.
    """
    if n <= 0 or chunk <= 0:
        return []
    if n < chunk:
        return [np.round(np.linspace(0, n - 1, chunk)).astype(int)]
    starts = list(range(0, n - chunk + 1, chunk))
    if starts[-1] + chunk < n:
        starts.append(n - chunk)
    return [np.arange(s, s + chunk) for s in starts]
