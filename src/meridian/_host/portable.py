"""JIT kernels for portable CPU patch targets."""
from __future__ import annotations

import math

import numpy as np
from numba import prange
from .._numba_cache import njit

F = np.float32


@njit(cache=True, nogil=True)
def _layout(row, first):
    """Pack columns of each component run. The helper loops on 256-row blocks.

    Store the address of each row's first byte and, in eight low bits,
    the stride minus one. No padding to the largest component in a block.
    """
    base = np.empty(len(row), np.int64)
    count = 0
    for start in range(0, len(row), 256):
        i, end = start, min(start + 256, len(row))
        while i < end:
            c, j = row[i], i + 1
            while j < end and row[j] == c:
                j += 1
            for k in range(i, j):
                base[k] = ((count + k - i) << 8) | (j - i - 1)
            if c >= 0:
                count += (j - i) * (first[c + 1] - first[c])
            i = j
    return base, count


@njit(cache=True, nogil=True, parallel=True)
def _rows(a, row, first, member, q, root, stats):
    for i in prange(len(a)):
        c = row[i]
        if c < 0:
            continue
        lo, hi, s1, s2 = F(np.inf), F(-np.inf), 0.0, 0.0
        for r in range(first[c], first[c + 1]):
            j = member[r]
            x, w = a[i, j], q[j]
            lo, hi = min(x, lo), max(x, hi)
            if root:
                s1 += w * np.sqrt(x)
                s2 += w * x
            else:
                s1 += w * x
                s2 += w * x * x
        stats[i, 0], stats[i, 1] = lo, hi
        stats[i, 2], stats[i, 3] = s1, s2


@njit(cache=True, nogil=True)
def _collect(stats, row, lo, hi, m1, m2):
    for i in range(len(row)):
        c = row[i]
        if c >= 0:
            lo[c] = min(lo[c], stats[i, 0])
            hi[c] = max(hi[c], stats[i, 1])
            m1[c] += stats[i, 2]
            m2[c] += stats[i, 3]


@njit(cache=True, nogil=True)
def _histogram(u, row, first, member, q, hist):
    for i in range(len(u)):
        c = row[i]
        if c >= 0:
            for r in range(first[c], first[c + 1]):
                j = member[r]
                b = min(max(int(u[i, j]), 0), hist.shape[1] - 1)
                hist[c, b] += q[j]


@njit(cache=True, nogil=True, parallel=True)
def _blend(a, u, mix, remaining, row, first, member, below, hist, i_rank, i_root, mean):
    for i in prange(len(a)):
        c = row[i]
        if c < 0:
            continue
        for r in range(first[c], first[c + 1]):
            j = member[r]
            x = u[i, j]
            b = min(max(int(x), 0), hist.shape[1] - 1)
            frac = min(max(x - F(b), F(0)), F(1))
            rank = (below[c, b] + hist[c, b] * frac - F(0.5)) * i_rank[c]
            root = (np.sqrt(a[i, j]) - mean[c])
            a[i, j] = remaining[i, j] * root * i_root[c] + mix[i, j] * rank


@njit(cache=True, nogil=True, parallel=True)
def _pack(a, row, first, member, base, low, width, code):
    for i in prange(len(a)):
        c = row[i]
        if c < 0:
            continue
        at, stride = base[i] >> 8, 1 + (base[i] & 255)
        for t in range(first[c], first[c + 1]):
            x = (a[i, member[t]] - low[c]) / width[c]
            code[at + (t - first[c]) * stride] = np.uint8(min(max(np.rint(x), F(0)), F(255)))
