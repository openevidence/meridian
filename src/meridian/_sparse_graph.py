"""CPU-only primitives for precomputed sparse graphs."""
from __future__ import annotations

import numpy as np
from numba import prange
from ._numba_cache import njit

from ._metrics import _SEED_ZERO, _SEED_MASS


@njit(cache=True)
def _extract_csr_topk(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    k: int,
    exclude_diag: bool,
):
    """Extract up to k smallest-distance neighbors per row from a CSR matrix.

    Preserves explicit zero-distance edges, deduplicates repeated column indices
    in a row by keeping the minimum distance, and skips self-loops if requested.
    """
    n = len(indptr) - 1
    out_idx = np.zeros((n, k), dtype=np.int64)
    out_dist = np.zeros((n, k), dtype=np.float64)
    out_valid = np.zeros((n, k), dtype=np.bool_)

    for i in range(n):
        start = indptr[i]
        stop = indptr[i + 1]
        m = stop - start
        if m == 0:
            continue
        # Collect non-self entries for row i
        cols = np.empty(m, dtype=np.int64)
        vals = np.empty(m, dtype=np.float64)
        cnt = 0
        for p in range(start, stop):
            j = indices[p]
            if exclude_diag and j == i:
                continue
            v = data[p]
            if not np.isfinite(v):
                continue
            cols[cnt] = j
            vals[cnt] = v if v > 0.0 else 0.0
            cnt += 1
        if cnt == 0:
            continue
        # Sort by (col, val) to deduplicate duplicate edges keeping min distance
        if cnt > 1:
            order_c = np.argsort(cols[:cnt])
            u_cols = np.empty(cnt, dtype=np.int64)
            u_vals = np.empty(cnt, dtype=np.float64)
            uc = 0
            for t in range(cnt):
                c = cols[order_c[t]]
                v = vals[order_c[t]]
                if uc > 0 and u_cols[uc - 1] == c:
                    if v < u_vals[uc - 1]:
                        u_vals[uc - 1] = v
                else:
                    u_cols[uc] = c
                    u_vals[uc] = v
                    uc += 1
            cols = u_cols[:uc]
            vals = u_vals[:uc]
            cnt = uc
        else:
            cols = cols[:1]
            vals = vals[:1]

        order_v = np.argsort(vals)
        take = k if cnt >= k else cnt
        for t in range(take):
            pos = order_v[t]
            out_idx[i, t] = cols[pos]
            out_dist[i, t] = vals[pos]
            out_valid[i, t] = True
        if take < k:
            last_idx = out_idx[i, take - 1]
            last_d = out_dist[i, take - 1]
            for t in range(take, k):
                out_idx[i, t] = last_idx
                out_dist[i, t] = last_d
    return out_idx, out_dist, out_valid


@njit(cache=True)
def _heap_push(heap_d, heap_v, size, d, v):
    i = size
    heap_d[i] = d
    heap_v[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if heap_d[p] <= heap_d[i]:
            break
        heap_d[p], heap_d[i] = heap_d[i], heap_d[p]
        heap_v[p], heap_v[i] = heap_v[i], heap_v[p]
        i = p
    return size + 1


@njit(cache=True)
def _heap_pop(heap_d, heap_v, size):
    d0 = heap_d[0]
    v0 = heap_v[0]
    size -= 1
    if size > 0:
        heap_d[0] = heap_d[size]
        heap_v[0] = heap_v[size]
        i = 0
        while True:
            l = (i << 1) + 1
            if l >= size:
                break
            r = l + 1
            best = r if (r < size and heap_d[r] < heap_d[l]) else l
            if heap_d[i] <= heap_d[best]:
                break
            heap_d[i], heap_d[best] = heap_d[best], heap_d[i]
            heap_v[i], heap_v[best] = heap_v[best], heap_v[i]
            i = best
    return d0, v0, size


@njit(cache=True)
def _incremental_dijkstra_update(indptr, indices, data, source, min_dist, heap_d, heap_v):
    """Early-stopped Dijkstra from `source` that only relaxes nodes improving `min_dist`."""
    if 0.0 >= min_dist[source]:
        return
    min_dist[source] = 0.0
    hsize = _heap_push(heap_d, heap_v, 0, 0.0, source)
    cap = len(heap_d)
    while hsize > 0:
        du, u, hsize = _heap_pop(heap_d, heap_v, hsize)
        if du > min_dist[u]:
            continue
        start = indptr[u]
        stop = indptr[u + 1]
        for p in range(start, stop):
            v = indices[p]
            nd = du + data[p]
            if nd < min_dist[v]:
                min_dist[v] = nd
                if hsize < cap:
                    hsize = _heap_push(heap_d, heap_v, hsize, nd, v)


@njit(cache=True)
def _seed_graph_landmarks(indptr, indices, data, comp_labels, n_comp, n_macro, alpha, seed_order, uniforms):
    """Density-tempered D^alpha landmark seeding on a sparse CSR graph in O(N log M)."""
    n = len(indptr) - 1
    chosen = np.empty(n_macro, dtype=np.int64)
    is_chosen = np.zeros(n, dtype=np.bool_)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    # Allocate heap generously (edge count can cause re-pushes)
    cap = max(4 * n, len(indices) + n + 16)
    heap_d = np.empty(cap, dtype=np.float64)
    heap_v = np.empty(cap, dtype=np.int64)

    count = 0
    # Seed 1 landmark per connected component (largest components first)
    comp_seen = np.zeros(n_comp, dtype=np.bool_)
    for t in range(len(seed_order)):
        if count >= n_macro:
            break
        u = seed_order[t]
        c = comp_labels[u]
        if not comp_seen[c]:
            comp_seen[c] = True
            chosen[count] = u
            is_chosen[u] = True
            count += 1
            _incremental_dijkstra_update(indptr, indices, data, u, min_dist, heap_d, heap_v)

    # Fill remaining landmarks by density-tempered D^alpha sampling on finite min_dist
    u_idx = 0
    while count < n_macro:
        max_d = 0.0
        for i in range(n):
            if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > max_d:
                max_d = min_dist[i]
        if max_d <= _SEED_ZERO:
            # Pick first unchosen finite or unvisited node deterministically
            picked = -1
            for t in range(len(seed_order)):
                u = seed_order[t]
                if not is_chosen[u]:
                    picked = u
                    break
            if picked < 0:
                break
        else:
            total = 0.0
            for i in range(n):
                if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > 0.0:
                    w = (min_dist[i] / max_d) ** (2.0 * alpha)
                    total += w
            if total <= _SEED_MASS:
                picked = -1
                for t in range(len(seed_order)):
                    u = seed_order[t]
                    if not is_chosen[u]:
                        picked = u
                        break
                if picked < 0:
                    break
            else:
                target = uniforms[u_idx % len(uniforms)] * total
                u_idx += 1
                acc = 0.0
                picked = -1
                for i in range(n):
                    if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > 0.0:
                        acc += (min_dist[i] / max_d) ** (2.0 * alpha)
                        if acc >= target:
                            picked = i
                            break
                if picked < 0:
                    for i in range(n - 1, -1, -1):
                        if not is_chosen[i]:
                            picked = i
                            break
        chosen[count] = picked
        is_chosen[picked] = True
        count += 1
        _incremental_dijkstra_update(indptr, indices, data, picked, min_dist, heap_d, heap_v)

    return chosen[:count]


@njit(cache=True, parallel=True)
def _parallel_dijkstra_chunk(indptr, indices, data, sources):
    """Exact single-source Dijkstra in parallel over a chunk of landmark sources."""
    n = len(indptr) - 1
    m = len(sources)
    dists = np.full((m, n), np.inf, dtype=np.float32)
    cap = max(4 * n, len(indices) + n + 16)
    for b in prange(m):
        src = sources[b]
        d_row = np.full(n, np.inf, dtype=np.float64)
        heap_d = np.empty(cap, dtype=np.float64)
        heap_v = np.empty(cap, dtype=np.int64)
        d_row[src] = 0.0
        hsize = _heap_push(heap_d, heap_v, 0, 0.0, src)
        while hsize > 0:
            du, u, hsize = _heap_pop(heap_d, heap_v, hsize)
            if du > d_row[u]:
                continue
            start = indptr[u]
            stop = indptr[u + 1]
            for p in range(start, stop):
                v = indices[p]
                nd = du + data[p]
                if nd < d_row[v]:
                    d_row[v] = nd
                    if hsize < cap:
                        hsize = _heap_push(heap_d, heap_v, hsize, nd, v)
        for i in range(n):
            dists[b, i] = np.float32(d_row[i])
    return dists
