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

    # 2. Pass 1 over ALL N rows: exact global cell counts + exact NaN/Inf validation
    # + exact Chan/Welford parallel mean/variance for Euclidean inputs (zero extra pass).
    counts = np.zeros(len(cb_centroids), dtype=np.int64)
    cell_chunks: list[np.ndarray] | None = [] if n <= 20_000_000 else None
    track_stats = metric == "euclidean"
    wf_n = 0
    wf_mean = xp.zeros(d, device=device, dtype=xp.float64) if track_stats else None
    wf_m2 = xp.zeros((), device=device, dtype=xp.float64) if track_stats else None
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
        c_ids = xp.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
        counts += np.bincount(c_ids, minlength=len(cb_centroids))
        if cell_chunks is not None:
            cell_chunks.append(c_ids.astype(np.int16, copy=False))
    sqrt_counts = np.sqrt(np.maximum(counts, 1).astype(np.float64))

    full_mean = None
    full_scale = None
    if track_stats and wf_n > 0:
        full_mean = wf_mean.cpu().numpy().astype(np.float64)
        fs = math.sqrt(max(float(wf_m2.item()) / float(max(wf_n, 1)), 0.0))
        full_scale = fs if (math.isfinite(fs) and fs > 0.0) else 1.0

    # 3. Pass 2: select exact top-`size` arrivals across ALL N rows in O(size) RAM
    if cell_chunks is not None:
        all_cells = np.concatenate(cell_chunks)
        del cell_chunks
        times = rng.standard_exponential(n) * sqrt_counts[all_cells]
        pick = np.argpartition(times, size - 1)[:size]
        pick.sort()
        pick_cells = all_cells[pick].astype(np.int64, copy=False)
        del all_cells
    else:
        best_times = np.empty(0, dtype=np.float64)
        best_ids = np.empty(0, dtype=np.int64)
        best_cells = np.empty(0, dtype=np.int64)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
            q = normalize_chunk_torch(xp.as_tensor(part, device=device), metric, mean_t, x_scale)
            c_ids = xp.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
            t_blk = rng.standard_exponential(b - a) * sqrt_counts[c_ids]
            id_blk = np.arange(a, b, dtype=np.int64)
            c_blk = c_ids.astype(np.int64, copy=False)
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
