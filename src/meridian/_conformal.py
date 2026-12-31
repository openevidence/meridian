"""Exact finite-sample split-conformal novelty p-values and Benjamini-Hochberg FDR control.

Pure NumPy, zero external dependencies, zero tuning constants.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
        raise ValueError(f"alpha must be a real number in (0, 1), got {alpha!r}")
    a = float(alpha)
    if not (math.isfinite(a) and 0.0 < a < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    return a


def benjamini_hochberg(p_values: Any, alpha: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Exact monotone step-up Benjamini-Hochberg adjusted q-values and rejection mask.

    Parameters
    ----------
    p_values : array-like of float in [0, 1]
        One-dimensional array of p-values.
    alpha : float, default 0.10
        Target false discovery rate strictly in ``(0, 1)``.

    Returns
    -------
    q_values : np.ndarray of float64
        BH-adjusted q-values in ``[0, 1]`` aligned to the input order.
    rejected : np.ndarray of bool
        Boolean discovery mask ``q_values <= alpha``.
    """
    a = _validate_alpha(alpha)
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1-D, got shape {p.shape}")
    n = int(p.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must be finite and lie in [0, 1].")

    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)
    raw = p[order] * (float(n) / ranks)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    np.clip(monotone, 0.0, 1.0, out=monotone)

    q = np.empty(n, dtype=np.float64)
    q[order] = monotone
    return q, (q <= a)


def conformal_novelty_pvalues(
    query_scores: Any,
    cal_scores: Any,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute exact conservative split-conformal novelty p-values and BH FDR discoveries.

    For each query novelty score ``s_i`` against ``m >= 1`` exchangeable calibration scores:

        p_i = (1 + #{j : cal_scores[j] >= s_i}) / (m + 1)

    which is super-uniform under exchangeability (``P(p_i <= u) <= u`` for all ``u in [0, 1]``)
    and lies strictly in ``[1 / (m + 1), 1.0]``.
    """
    a = _validate_alpha(alpha)
    q_arr = np.asarray(query_scores, dtype=np.float64)
    c_arr = np.asarray(cal_scores, dtype=np.float64)
    if q_arr.ndim != 1:
        raise ValueError(f"query_scores must be 1-D, got shape {q_arr.shape}")
    if c_arr.ndim != 1 or c_arr.size < 1:
        raise ValueError("cal_scores must be a non-empty 1-D array (m >= 1).")
    if not np.isfinite(c_arr).all():
        raise ValueError("cal_scores must contain only finite values.")
    if q_arr.size > 0 and not np.isfinite(q_arr).all():
        raise ValueError("query_scores must contain only finite values.")

    m = int(c_arr.size)
    sorted_cal = np.sort(c_arr)
    if q_arr.size == 0:
        p_vals = np.empty(0, dtype=np.float64)
        q_vals = np.empty(0, dtype=np.float64)
        is_novel = np.empty(0, dtype=bool)
    else:
        idx = np.searchsorted(sorted_cal, q_arr, side="left")
        count_ge = m - idx
        p_vals = (1.0 + count_ge.astype(np.float64)) / float(m + 1)
        q_vals, is_novel = benjamini_hochberg(p_vals, alpha=a)

    return {
        "p_values": p_vals,
        "q_values": q_vals,
        "is_novel": is_novel,
        "alpha": a,
        "n_cal": m,
    }
