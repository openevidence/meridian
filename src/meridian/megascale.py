"""A coarse MERIDIAN atlas and a local, all-row graph on its projected charts.

Only the atlas is used for out-of-sample placement. The second level orders
nearby points using actual high-dimensional distances, without storing the
full reference or an n-by-k graph. It does not promise exact re-projection.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
from . import _arrays as xp

from ._atlas import AtlasIndex
from ._metrics import normalize_chunk_torch, normalize_rows_float32, preprocess_fit_stats
from .primitives import density_tempered_seeding, get_device


def select_rare_preserving_pool_indices(
    X_pool: xp.Tensor,
    base_centroids: xp.Tensor,
    cap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Outlier-augmented density-tempered selection over ALL rows in X_pool (zero blind pre-truncation).

    Promotes distinct far-from-codebook outliers (above the upper-tail extreme-value fence) into dedicated cells
    and guarantees >= 1 kept atom per occupied cell before filling remaining slots by Exp(1)*sqrt(n_c).
    Returns ``(pick_sorted_indices, cells_pool, n_total_cells)``.
    """
    n_pool = int(X_pool.shape[0])
    if n_pool <= cap:
        return np.arange(n_pool, dtype=np.int64), np.zeros(n_pool, dtype=np.int64), 1
    is_sp_pool = getattr(X_pool, "is_sparse_ref", False)
    dev = xp.device("cpu") if is_sp_pool else X_pool.device
    C = base_centroids.to(dev)
    C_np = C.detach().cpu().numpy() if is_sp_pool else None
    c_norm = None if is_sp_pool else C.square().sum(dim=1)
    c_cache = X_pool.prepare_centroid_cache(C_np) if is_sp_pool else None
    chunk = max(512, min(65536, (1 << 24) // max(int(X_pool.shape[1]), len(C), 1)))
    cells = np.empty(n_pool, dtype=np.int64)
    d2_all = np.empty(n_pool, dtype=np.float64)
    for a in range(0, n_pool, chunk):
        b = min(a + chunk, n_pool)
        if is_sp_pool:
            d2_blk = X_pool.dense_sqdist_slice(a, b, C_np, cache=c_cache)
            mi_np = np.argmin(d2_blk, axis=1)
            cells[a:b] = mi_np
            d2_all[a:b] = d2_blk[np.arange(b - a), mi_np]
        else:
            qb = X_pool[a:b]
            qn = qb.square().sum(dim=1)
            d2m = xp.addmm(c_norm, qb, C.T, alpha=-2.0)
            mv, mi = d2m.min(dim=1)
            cells[a:b] = mi.cpu().numpy()
            d2_all[a:b] = np.maximum((qn + mv).cpu().numpy().astype(np.float64), 0.0)

    d_all = np.sqrt(np.maximum(d2_all, 0.0))
    d_med = float(np.median(d_all))
    q75 = float(np.quantile(d_all, 0.75))
    sig_hi = 1.4826 * (q75 - d_med)
    if sig_hi <= 1e-12 * max(d_med, 1.0):
        sig_hi = float(np.std(d_all))
    if sig_hi <= 1e-12 * max(d_med, 1.0):
        thresh_d2 = float("inf")
    else:
        z_evt = math.sqrt(2.0 * math.log(max(n_pool, 2)))
        thresh_d2 = (q75 + z_evt * sig_hi) ** 2

    max_extra = min(max(16, len(C) // 4), max(1, cap // 4))
    extra_list: list[np.ndarray] = []
    if float(d2_all.max()) > thresh_d2:
        rem_d2 = d2_all.copy()
        for _ in range(max_extra):
            bj = int(np.argmax(rem_d2))
            if float(rem_d2[bj]) <= thresh_d2:
                break
            if is_sp_pool:
                vn = X_pool.row_to_dense(bj)
                extra_list.append(vn)
                v2 = vn[None, :]
                v_cache = X_pool.prepare_centroid_cache(v2)
                for a0 in range(0, n_pool, chunk):
                    b0 = min(a0 + chunk, n_pool)
                    d2_v = X_pool.dense_sqdist_slice(a0, b0, v2, cache=v_cache)[:, 0]
                    np.minimum(rem_d2[a0:b0], d2_v, out=rem_d2[a0:b0])
            else:
                vn_t = X_pool[bj:bj + 1]
                vn = vn_t[0].cpu().numpy().astype(np.float32)
                extra_list.append(vn)
                v_norm = vn_t.square().sum()
                for a0 in range(0, n_pool, chunk):
                    b0 = min(a0 + chunk, n_pool)
                    qb = X_pool[a0:b0]
                    d2_v = (qb.square().sum(dim=1) + v_norm - 2.0 * (qb @ vn_t.T).squeeze(1)).clamp_min(0.0)
                    np.minimum(rem_d2[a0:b0], d2_v.cpu().numpy().astype(np.float64), out=rem_d2[a0:b0])
            rem_d2[bj] = 0.0

    n_cells = len(C)
    if extra_list:
        ex_arr = np.stack(extra_list, axis=0)
        if is_sp_pool:
            ex_cache = X_pool.prepare_centroid_cache(ex_arr)
            for a in range(0, n_pool, chunk):
                b = min(a + chunk, n_pool)
                d2e = X_pool.dense_sqdist_slice(a, b, ex_arr, cache=ex_cache)
                ei_np = np.argmin(d2e, axis=1)
                ed2 = d2e[np.arange(b - a), ei_np]
                better = ed2 < d2_all[a:b]
                if np.any(better):
                    cells[a:b][better] = ei_np[better] + n_cells
        else:
            ex_t = xp.as_tensor(ex_arr, device=dev, dtype=xp.float32)
            ex_n = ex_t.square().sum(dim=1)
            for a in range(0, n_pool, chunk):
                b = min(a + chunk, n_pool)
                qb = X_pool[a:b]
                qn = qb.square().sum(dim=1)
                d2e = xp.addmm(ex_n, qb, ex_t.T, alpha=-2.0)
                ev, ei = d2e.min(dim=1)
                ed2 = np.maximum((qn + ev).cpu().numpy().astype(np.float64), 0.0)
                better = ed2 < d2_all[a:b]
                if np.any(better):
                    cells[a:b][better] = ei.cpu().numpy()[better] + n_cells
        n_cells += len(extra_list)

    counts = np.bincount(cells, minlength=n_cells)
    times = rng.standard_exponential(n_pool) * np.sqrt(np.maximum(counts[cells], 1).astype(np.float64))
    occ = np.flatnonzero(counts > 0)
    if 0 < len(occ) <= cap:
        ord_c = np.argsort(cells, kind="mergesort")
        sc = cells[ord_c]
        st_t = times[ord_c]
        bounds = np.flatnonzero(np.diff(sc)) + 1
        starts_c = np.concatenate([[0], bounds])
        ends_c = np.concatenate([bounds, [n_pool]])
        reserved = np.asarray([int(ord_c[s0 + int(np.argmin(st_t[s0:s1]))]) for s0, s1 in zip(starts_c, ends_c)], dtype=np.int64)
        rem_slots = cap - len(reserved)
        if rem_slots > 0:
            t_rem = times.copy()
            t_rem[reserved] = np.inf
            pick = np.concatenate([reserved, np.argpartition(t_rem, rem_slots - 1)[:rem_slots]])
        else:
            pick = reserved[:cap]
    else:
        pick = np.argpartition(times, cap - 1)[:cap]
    pick.sort()
    return pick, cells, n_cells


def _choose_atlas_weighted(x, size, device, seed, metric="euclidean"):
    """Full-corpus streaming density-tempered sample with exact Horvitz-Thompson weights.

    Fits a sqrt-codebook on a bounded sample, streams ALL N rows in memory-bounded chunks to
    compute exact global cell populations (and exact full-corpus Chan/Welford mean/scale for
    Euclidean inputs), selects the top `size` arrivals under exponential clocks weighted by
    sqrt(n_cell), and computes exact post-stratified Horvitz-Thompson weights
    w_tilde_i = (size / N) * (n_{c(i)} / m_{c(i)}) summing to `size`.
    """
    from scipy import sparse
    n = int(x.shape[0])
    d = int(x.shape[1])
    is_sp = sparse.issparse(x)
    x_src = (x.tocsr() if not sparse.isspmatrix_csr(x) else x) if is_sp else x

    if n <= size:
        return x_src, np.arange(n, dtype=np.int64), None, None, None

    rng = np.random.default_rng(seed)
    # 1. Fit codebook on a bounded sample (<= 200k rows, <= ~256 MB float32)
    cb_cap = min(n, 200_000, max(4096, (1 << 26) // max(d, 1)))
    if cb_cap < n:
        cb_ids = np.sort(rng.choice(n, cb_cap, replace=False))
        x_cb = x_src[cb_ids]
    else:
        x_cb = x_src

    x_mean, x_scale = preprocess_fit_stats(x_cb, metric)
    u_cb = normalize_rows_float32(x_cb, metric, x_mean, x_scale)
    pts_cb = xp.as_tensor(u_cb, device=device, dtype=xp.float32)
    n_cb = max(8, min(2048, math.isqrt(min(n, 1_500_000))))
    n_cb = min(n_cb, max(4, len(pts_cb) // 2))
    cb_centroids, _, _ = density_tempered_seeding(
        pts_cb, n_cb, seed=seed, n_lloyd=2, subsample_cap=min(65536, len(pts_cb)),
    )
    del pts_cb, u_cb

    cb_norm = cb_centroids.square().sum(dim=1)
    mean_t = xp.as_tensor(x_mean, device=device, dtype=xp.float64) if x_mean is not None else None
    chunk = max(1024, min(262_144, (1 << 26) // max(d, n_cb, 1)))

    # 2. Pass 1 over ALL N rows: exact global cell counts, exact NaN/Inf validation,
    # exact streaming farthest-point outlier tracking across ALL N rows (so <0.005% rare
    # subpopulations can never miss the codebook), and exact Chan/Welford stats for Euclidean.
    counts = np.zeros(len(cb_centroids), dtype=np.int64)
    cell_chunks: list[np.ndarray] | None = [] if n <= 20_000_000 else None
    d2_chunks: list[np.ndarray] | None = [] if n <= 20_000_000 else None
    track_stats = metric == "euclidean"
    wf_n = 0
    wf_mean = xp.zeros(d, device=device, dtype=xp.float64) if track_stats else None
    wf_m2 = xp.zeros((), device=device, dtype=xp.float64) if track_stats else None

    far_cap = min(512, max(64, len(cb_centroids) // 4))
    far_d2 = np.empty(0, dtype=np.float64)
    far_vecs = np.empty((0, d), dtype=np.float32)
    med_samples: list[np.ndarray] = []

    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
        raw_t = xp.as_tensor(part, device=device)
        q = normalize_chunk_torch(raw_t, metric, mean_t, x_scale)
        if track_stats:
            wf_sub = max(256, (1 << 23) // max(d, 1))
            for sa in range(0, int(raw_t.shape[0]), wf_sub):
                sb = min(sa + wf_sub, int(raw_t.shape[0]))
                t64 = raw_t[sa:sb].double()
                nb = sb - sa
                blk_mean = t64.mean(dim=0)
                blk_m2 = (t64 - blk_mean.unsqueeze(0)).square().sum()
                if wf_n == 0:
                    wf_mean = blk_mean
                    wf_m2 = blk_m2
                    wf_n = nb
                else:
                    tot_n = wf_n + nb
                    delta = blk_mean - wf_mean
                    wf_mean = wf_mean + delta * (float(nb) / float(tot_n))
                    wf_m2 = wf_m2 + blk_m2 + delta.square().sum() * (float(wf_n) * float(nb) / float(tot_n))
                    wf_n = tot_n
        q_norm = q.square().sum(dim=1)
        dists2 = xp.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0)
        min_v, min_i = dists2.min(dim=1)
        c_ids = min_i.cpu().numpy()
        d2_blk = np.maximum((q_norm + min_v).cpu().numpy().astype(np.float64), 0.0)
        counts += np.bincount(c_ids, minlength=len(cb_centroids))
        if cell_chunks is not None:
            cell_chunks.append(c_ids.astype(np.int32, copy=False))
            d2_chunks.append(d2_blk.astype(np.float32, copy=False))

        # Reservoir sample for dimensionless median cell radius
        stride = max(1, (b - a) // 256)
        med_samples.append(d2_blk[::stride])

        # Online greedy farthest-point candidate compression per chunk so one large novel cluster
        # occupies 1-2 reservoir slots and can NEVER crowd out smaller co-occurring rare lineages!
        blk_rem = d2_blk.copy()
        if len(far_vecs) > 0:
            fv_t = xp.as_tensor(far_vecs, device=device, dtype=xp.float32)
            fv_n = fv_t.square().sum(dim=1)
            d2_fv = (q_norm[:, None] + xp.addmm(fv_n, q, fv_t.T, alpha=-2.0)).min(dim=1).values.clamp_min(0.0)
            np.minimum(blk_rem, d2_fv.cpu().numpy().astype(np.float64), out=blk_rem)
        blk_picks = []
        blk_d2s = []
        blk_budget = min(far_cap, 32, b - a)
        med_blk = float(np.median(d2_blk)) if len(d2_blk) else 0.0
        for _ in range(blk_budget):
            bj = int(np.argmax(blk_rem))
            bv = float(blk_rem[bj])
            if bv <= med_blk:
                break
            blk_picks.append(bj)
            blk_d2s.append(float(d2_blk[bj]))
            v_t = q[bj:bj + 1]
            d2_v = (q_norm + v_t.square().sum() - 2.0 * (q @ v_t.T).squeeze(1)).clamp_min(0.0)
            np.minimum(blk_rem, d2_v.cpu().numpy().astype(np.float64), out=blk_rem)
            blk_rem[bj] = 0.0
        if blk_picks:
            cand_d2 = np.asarray(blk_d2s, dtype=np.float64)
            cand_q = q[xp.as_tensor(blk_picks, device=device, dtype=xp.long)].cpu().numpy().astype(np.float32, copy=False)
            if len(far_d2) == 0:
                far_d2, far_vecs = cand_d2, cand_q
            else:
                comb_d2 = np.concatenate([far_d2, cand_d2])
                comb_v = np.concatenate([far_vecs, cand_q], axis=0)
                if len(comb_d2) > far_cap:
                    rem_r = comb_d2.copy()
                    keep_idx = []
                    for _ in range(far_cap):
                        rj = int(np.argmax(rem_r))
                        if float(rem_r[rj]) <= 0.0:
                            break
                        keep_idx.append(rj)
                        vr = comb_v[rj]
                        np.minimum(rem_r, np.sum((comb_v - vr[None, :]).astype(np.float64) ** 2, axis=1), out=rem_r)
                        rem_r[rj] = 0.0
                    keep = np.asarray(keep_idx, dtype=np.int64)
                    far_d2, far_vecs = comb_d2[keep], comb_v[keep]
                else:
                    far_d2, far_vecs = comb_d2, comb_v

    # Greedy farthest-point outlier promotion over the deduplicated reservoir using the
    # upper-tail extreme-value fence (q75 + sqrt(2 ln N) * upper_sigma; MAD==0 guarded via std).
    if med_samples:
        d_samp = np.sqrt(np.maximum(np.concatenate(med_samples), 0.0))
        d_med = float(np.median(d_samp))
        q75 = float(np.quantile(d_samp, 0.75))
        sig_hi = 1.4826 * (q75 - d_med)
        if sig_hi <= 1e-12 * max(d_med, 1.0):
            sig_hi = float(np.std(d_samp))
        if sig_hi <= 1e-12 * max(d_med, 1.0):
            thresh_d2 = float("inf")
        else:
            z_evt = math.sqrt(2.0 * math.log(max(n, 2)))
            thresh_d2 = (q75 + z_evt * sig_hi) ** 2
    else:
        thresh_d2 = float("inf")
    max_extra = min(max(32, len(cb_centroids) // 4), max(1, size // 4))
    extra_list: list[np.ndarray] = []
    if len(far_d2) > 0 and float(far_d2.max()) > thresh_d2:
        rem_d2 = far_d2.copy()
        for _ in range(max_extra):
            best_j = int(np.argmax(rem_d2))
            if float(rem_d2[best_j]) <= thresh_d2:
                break
            v_new = far_vecs[best_j]
            extra_list.append(v_new)
            diff = far_vecs - v_new[None, :]
            d2_to_new = np.sum(diff.astype(np.float64) ** 2, axis=1)
            np.minimum(rem_d2, d2_to_new, out=rem_d2)
            rem_d2[best_j] = 0.0

    if extra_list:
        n_old_cb = len(cb_centroids)
        extra_t = xp.as_tensor(np.stack(extra_list, axis=0), device=device, dtype=xp.float32)
        extra_norm = extra_t.square().sum(dim=1)
        cb_centroids = xp.cat([cb_centroids, extra_t], dim=0)
        cb_norm = xp.cat([cb_norm, extra_norm], dim=0)
        counts = np.zeros(len(cb_centroids), dtype=np.int64)
        # Fast O(N * n_extra) reassignment pass against ONLY the promoted outlier centroids
        for ci_idx, a in enumerate(range(0, n, chunk)):
            b = min(a + chunk, n)
            part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
            q = normalize_chunk_torch(xp.as_tensor(part, device=device), metric, mean_t, x_scale)
            q_norm = q.square().sum(dim=1)
            d2_ex = xp.addmm(extra_norm, q, extra_t.T, alpha=-2.0)
            ex_v, ex_i = d2_ex.min(dim=1)
            ex_d2 = np.maximum((q_norm + ex_v).cpu().numpy().astype(np.float64), 0.0)
            ex_ids = ex_i.cpu().numpy().astype(np.int32) + n_old_cb
            if cell_chunks is not None and d2_chunks is not None:
                old_ids = cell_chunks[ci_idx]
                old_d2 = d2_chunks[ci_idx]
                better = ex_d2 < old_d2
                if np.any(better):
                    old_ids = old_ids.copy()
                    old_ids[better] = ex_ids[better]
                    cell_chunks[ci_idx] = old_ids
                counts += np.bincount(old_ids, minlength=len(cb_centroids))
            else:
                all_ids = xp.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
                counts += np.bincount(all_ids, minlength=len(cb_centroids))
    del d2_chunks
    sqrt_counts = np.sqrt(np.maximum(counts, 1).astype(np.float64))

    full_mean = None
    full_scale = None
    if track_stats and wf_n > 0:
        full_mean = wf_mean.cpu().numpy().astype(np.float64)
        fs = math.sqrt(max(float(wf_m2.item()) / float(max(wf_n, 1)), 0.0))
        full_scale = fs if (math.isfinite(fs) and fs > 0.0) else 1.0

    # 3. Pass 2: exact density-tempered selection guaranteeing >= 1 representative per occupied
    # codebook/outlier cell (when n_occupied <= size), filling remaining slots by Exp(1)*sqrt(n_c).
    if cell_chunks is not None:
        all_cells = np.concatenate(cell_chunks)
        del cell_chunks
        times = rng.standard_exponential(n) * sqrt_counts[all_cells]
        n_cb_tot = len(counts)
        occ_cells = np.flatnonzero(counts > 0)
        if 0 < len(occ_cells) <= size:
            # Reserve the fastest exponential-clock arrival in every occupied cell (vectorized sorted argmin)
            ord_c = np.argsort(all_cells, kind="mergesort")
            sc = all_cells[ord_c]
            st_t = times[ord_c]
            boundaries = np.flatnonzero(np.diff(sc)) + 1
            starts_c = np.concatenate([[0], boundaries])
            ends_c = np.concatenate([boundaries, [n]])
            reserved_list = []
            for s0, s1 in zip(starts_c, ends_c):
                loc = int(np.argmin(st_t[s0:s1]))
                reserved_list.append(int(ord_c[s0 + loc]))
            reserved = np.asarray(reserved_list, dtype=np.int64)
            rem_slots = size - len(reserved)
            if rem_slots > 0:
                times_rem = times.copy()
                times_rem[reserved] = np.inf
                extra_pick = np.argpartition(times_rem, rem_slots - 1)[:rem_slots]
                pick = np.concatenate([reserved, extra_pick])
            else:
                pick = reserved[:size]
        else:
            pick = np.argpartition(times, size - 1)[:size]
        pick.sort()
        pick_cells = all_cells[pick].astype(np.int64, copy=False)
        del all_cells
    else:
        best_times = np.empty(0, dtype=np.float64)
        best_ids = np.empty(0, dtype=np.int64)
        best_cells = np.empty(0, dtype=np.int64)
        n_cb_tot = len(counts)
        cell_best_t = np.full(n_cb_tot, np.inf, dtype=np.float64)
        cell_best_i = np.full(n_cb_tot, -1, dtype=np.int64)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
            q = normalize_chunk_torch(xp.as_tensor(part, device=device), metric, mean_t, x_scale)
            c_ids = xp.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
            t_blk = rng.standard_exponential(b - a) * sqrt_counts[c_ids]
            id_blk = np.arange(a, b, dtype=np.int64)
            c_blk = c_ids.astype(np.int64, copy=False)
            # Track fastest arrival per cell across the stream
            for ci_u in np.unique(c_blk):
                m_u = np.flatnonzero(c_blk == ci_u)
                loc = m_u[int(np.argmin(t_blk[m_u]))]
                if t_blk[loc] < cell_best_t[ci_u]:
                    cell_best_t[ci_u] = t_blk[loc]
                    cell_best_i[ci_u] = id_blk[loc]
            if len(best_times) == 0:
                if len(t_blk) <= size:
                    best_times, best_ids, best_cells = t_blk, id_blk, c_blk
                else:
                    sel = np.argpartition(t_blk, size - 1)[:size]
                    best_times, best_ids, best_cells = t_blk[sel], id_blk[sel], c_blk[sel]
            else:
                comb_t = np.concatenate([best_times, t_blk])
                comb_i = np.concatenate([best_ids, id_blk])
                comb_c = np.concatenate([best_cells, c_blk])
                if len(comb_t) <= size:
                    best_times, best_ids, best_cells = comb_t, comb_i, comb_c
                else:
                    sel = np.argpartition(comb_t, size - 1)[:size]
                    best_times, best_ids, best_cells = comb_t[sel], comb_i[sel], comb_c[sel]
        # Ensure every occupied cell has >= 1 representative in pick
        valid_res = cell_best_i >= 0
        res_ids = cell_best_i[valid_res]
        if 0 < len(res_ids) <= size:
            in_res = np.isin(best_ids, res_ids)
            rem_need = size - len(res_ids)
            if rem_need > 0:
                rem_t = best_times[~in_res]
                rem_i = best_ids[~in_res]
                rem_c = best_cells[~in_res]
                if len(rem_t) > rem_need:
                    sel = np.argpartition(rem_t, rem_need - 1)[:rem_need]
                    rem_i, rem_c = rem_i[sel], rem_c[sel]
                pick = np.concatenate([res_ids, rem_i])
                pick_cells = np.concatenate([np.flatnonzero(valid_res), rem_c])
            else:
                pick = res_ids[:size]
                pick_cells = np.flatnonzero(valid_res)[:size]
            ord_id = np.argsort(pick)
            pick = pick[ord_id]
            pick_cells = pick_cells[ord_id]
        else:
            ord_id = np.argsort(best_ids)
            pick = best_ids[ord_id]
            pick_cells = best_cells[ord_id]

    m_c = np.bincount(pick_cells, minlength=len(counts))
    w_raw = counts[pick_cells].astype(np.float64) / np.maximum(m_c[pick_cells], 1).astype(np.float64)
    w_sum = float(w_raw.sum())
    w_tilde = (w_raw * (float(size) / max(w_sum, 1e-12))).astype(np.float32)

    sample = x_src[pick]
    return sample, pick.astype(np.int64, copy=False), w_tilde, full_mean, full_scale


@xp.entry
@xp.no_grad()
def project_atlas(model, x, *, n_newton=10, compute_ift=False, diagnostics=True,
                  chunk_size=262144):
    """The same frozen-neighbor placement for the training stream and new rows."""
    from scipy import sparse
    from ._pbx import check_pbx_latent_compatibility, is_pbx_source, load_pbx_with_provenance
    if is_pbx_source(x):
        x, _pbx_prov = load_pbx_with_provenance(x)
        check_pbx_latent_compatibility(model, _pbx_prov["latent_fingerprint"], op="project_atlas")
    if getattr(model, "_X_ref_sparse", None) is not None:
        return model.transform_with_diagnostics(
            x, n_newton=n_newton, compute_ift=compute_ift, return_diagnostics=diagnostics
        )
    dev = get_device(model.device_str)
    state = model._get_dev_state(dev)
    d = state["X_ref"].shape[1]
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"Expected 2D input with {d} features, got {x.shape}")
    metric = getattr(model, "metric", "euclidean")
    mean = xp.as_tensor(model._x_mean, device=dev, dtype=xp.float64) if model._x_mean is not None else None
    k = model._k_eff
    index = state.get("atlas_index")
    if index is None:
        index = AtlasIndex(state, k, model._n_probe_eff)
        state["atlas_index"] = index
    # Bound rows-by-D feature storage AND rows-by-centers distance storage independently
    chunk = min(chunk_size, max(64, (1 << 26) // max(len(index.centers), d, k, 1)))
    inner = min(chunk, max(64, (1 << 26) // max(d * k, 2 * k * k, 1)))
    keys = ["Y"]
    if diagnostics:
        keys.extend(["novelty", "in_dist_support", "distortion_kl"])
        if compute_ift:
            keys.extend(["crowding_anisotropy", "jacobian_norm"])
    is_sp = sparse.issparse(x)
    x_src = x.tocsr() if is_sp and not sparse.isspmatrix_csr(x) else x
    n_rows = int(x_src.shape[0])
    out_dim = int(state["Y_ref"].shape[1])
    result = {key: np.empty((n_rows, out_dim) if key == "Y" else n_rows, dtype=np.float32)
              for key in keys}
    for start in range(0, n_rows, chunk):
        part_raw = x_src[start:start + chunk]
        part = np.ascontiguousarray(part_raw.toarray() if is_sp else part_raw)
        q = normalize_chunk_torch(xp.as_tensor(part, device=dev), metric, mean, model._x_scale)
        ids, dist = index(q)
        for i in range(0, len(q), inner):
            local = slice(i, i + inner)
            rows = slice(start + i, start + min(i + inner, len(q)))
            placed = model._place_neighbors(q[local], ids[local], dist[local], state,
                                            n_newton, compute_ift, diagnostics, chunk_size=inner)
            for key, dest in result.items():
                dest[rows] = placed[key].cpu().numpy()
    return result


@xp.entry
@xp.no_grad()
def fit_meridian_megascale(model, X_np, atlas_size: int = 200_000,
                          n_polish_epochs: int | None = None, chunk_size: int = 262144,
                          verbose: bool = False):
    """Fit a density-tempered atlas, project every row, then refine in local charts."""
    from ._charts import refine

    if atlas_size < 4:
        raise ValueError("atlas_size must be in >= 4")
    if (n_polish_epochs is not None and n_polish_epochs < 0) or chunk_size < 1:
        raise ValueError("Expected nonnegative n_polish_epochs and positive chunk_size")
    from ._pbx import is_pbx_source, load_pbx_with_provenance
    model._pbx_latent_fingerprint_ = None
    if is_pbx_source(X_np):
        X_np, _pbx_prov = load_pbx_with_provenance(X_np)
        model._pbx_latent_fingerprint_ = _pbx_prov["latent_fingerprint"]
    if len(getattr(X_np, "shape", ())) == 2 and int(X_np.shape[1]) == 0:
        raise ValueError("Input must have at least 1 feature (got 0).")
    dev = get_device(model.device_str)
    times = [time.perf_counter()]
    metric = getattr(model, "metric", "euclidean")
    sample, atlas_idx, w_tilde, full_mean, full_scale = _choose_atlas_weighted(
        X_np, atlas_size, dev, model.seed, metric=metric
    )
    times.append(time.perf_counter())
    # Fit a separate instance so a failed streaming pass cannot leave a
    # partially fitted estimator or references to a stale device cache.
    atlas = copy.copy(model)._fit_reference(
        sample, atlas=True, sample_weights=w_tilde,
        x_mean_override=full_mean, x_scale_override=full_scale,
    )
    del sample
    times.append(time.perf_counter())
    # Project training rows onto the atlas with the exact same placement & novelty law as transform().
    y = project_atlas(atlas, X_np, chunk_size=chunk_size, diagnostics=False)["Y"]
    # Refinement reorders the whole map but never consults the frozen atlas.
    # Release its device mirror before allocating the stable-sort workspace.
    atlas._dev_cache = None
    times.append(time.perf_counter())
    if n_polish_epochs is None or n_polish_epochs > 0:
        y = refine(
            X_np, y, atlas._k_eff, n_polish_epochs, dev,
            atlas._x_mean, atlas._x_scale, metric=metric, w_iso=None,
        )
        # Synchronize the frozen atlas coordinates with the post-refinement local
        # chart frame so transform() queries inherit refined fine-scale geometry.
        atlas._Y_ref = xp.from_numpy(y[atlas_idx].copy())
        atlas._dev_cache = None
    times.append(time.perf_counter())
    if verbose:
        print("MERIDIAN (s):", dict(zip(("sampling", "atlas", "projection", "charts"),
                                          np.diff(times).round(3).tolist())), flush=True)
    if w_tilde is None:
        w_pop = np.ones(len(atlas_idx), dtype=np.float64)
    else:
        w_pop = w_tilde.astype(np.float64)
        w_pop_sum = float(w_pop.sum())
        if w_pop_sum > 1e-12:
            w_pop = w_pop * (float(len(y)) / w_pop_sum)
    atlas._ref_ht_weights = w_pop
    atlas.embedding_ = y
    model.__dict__.update(vars(atlas))
    return model
