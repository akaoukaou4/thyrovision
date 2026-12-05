"""Patient-level aggregation and temperature scaling (standard library and numpy only)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

EPS = 1e-6


def aggregate_by_patient(
    patient_ids: Sequence[str], probs: Sequence[float]
) -> tuple[list[str], np.ndarray]:
    """Return patient ids sorted ascending and the mean probability per patient."""
    ids = np.asarray(patient_ids, dtype=str)
    p = np.asarray(probs, dtype=np.float64)
    if ids.ndim != 1 or p.ndim != 1:
        raise ValueError("patient_ids and probs must be one-dimensional")
    if ids.shape != p.shape:
        raise ValueError("patient_ids and probs must have the same length")
    if ids.size == 0:
        raise ValueError("patient_ids and probs must not be empty")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs must be finite")

    unique_ids, inverse = np.unique(ids, return_inverse=True)
    sums = np.bincount(inverse, weights=p)
    counts = np.bincount(inverse)
    return unique_ids.tolist(), sums / counts


def apply_temperature(probs: Sequence[float], temperature: float) -> np.ndarray:
    """Clip to [EPS, 1 - EPS], convert to logits, divide by temperature, apply sigmoid."""
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    p = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("probs must be finite")

    p = np.clip(p, EPS, 1.0 - EPS)
    logits = np.log(p / (1.0 - p))
    return 1.0 / (1.0 + np.exp(-logits / temperature))
