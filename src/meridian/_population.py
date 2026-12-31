"""Whole-patch population landmark target and frozen one-ended macro helpers.

Replaces randomly sampled single-point macro anchors with all existing soft
patches (z_l, v_l) via the parallel-axis identity:

    E_{j ~ J_l}[||x_i - x_j||^2] = ||x_i - z_l||^2 + v_l,

using uniform row probabilities p_i = 1 / N and unweighted empirical patch
frequencies q_l = (1 / N) sum_j B_{jl} (so minor lineages and light-weighted
rows retain full representation under extreme sample-weight skew), and the
exact same rank-blend h = (1 - w_iso) * (1 - alpha) as stock MERIDIAN.
"""
from __future__ import annotations

import math
import numpy as np
from . import _arrays as xp


def _dsum(t: xp.Tensor) -> xp.Tensor:
    if t.is_cuda:
        return t.sum()
    from ._host.ops import det_sum
    return det_sum(t)


_EXACT_SORT_LIMIT = 1 << 20   # exact float64 stable sort for <= 1,048,576 entries
_HIST_BINS = 1 << 22          # streamed log1p-warped float64 weighted histogram CDF (32 MiB)
_TILE_ROWS = 16384            # bounded row tile size during target build
_POOL_SKIP_WEIGHT = 0.99      # fold <1% pooled remainder into partner to avoid negligible sub-level
_MIN_SPLIT_PATCHES = 4        # minimum active patches in a subgraph before Fiedler bisection
_MAX_SPLIT_DEPTH = 16         # recursion guard for fragmented patch graphs
_MAX_BLEND_DEPTHS = 4         # cap simultaneous active spectral-blend depth buffers (remaining weight folded)
_SOFT_SPEC_SCALE_MULT = 1.0   # multiplier on derived single-edge conductance c = 1 / (k_knn * |C|)


def _normalize_b_rows(B_vals: xp.Tensor) -> xp.Tensor:
    b = B_vals.double()
    rs = b.sum(dim=1, keepdim=True)
    return xp.where(rs > 0.0, b / xp.where(rs > 0.0, rs, xp.ones_like(rs)), xp.zeros_like(b))


def _moment_basis(X_t, lm_idx, B_vals, L):
    """Normalized incidence weights and the first active point of each patch."""
    N, dev = len(X_t), X_t.device
    B_n = _normalize_b_rows(B_vals)
    W = B_n * (1.0 / float(N))
    idx_l = lm_idx.long()
    flat = idx_l.reshape(-1)
    q = xp.zeros((L,), device=dev, dtype=xp.float64)
    q.index_add_(0, flat, W.reshape(-1))
    valid = xp.where(W > 0.0, xp.arange(N, device=dev, dtype=xp.long).unsqueeze(1), N)
    piv = xp.full((L,), N, device=dev, dtype=xp.long)
    piv.scatter_reduce_(0, flat, valid.reshape(-1), "amin")
    piv = xp.where(piv < N, piv, xp.zeros_like(piv))
    z0 = X_t.index_select(0, piv).double()
    return idx_l, W, q, z0


@xp.no_grad()
def compute_patch_moments_x(
    X_t: xp.Tensor,
    lm_idx: xp.Tensor,
    B_vals: xp.Tensor,
    L: int,
    chunk: int = _TILE_ROWS,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Pivot-centered (cancellation-free) float64 unweighted patch moments (z, v, q)."""
    if getattr(X_t, "is_sparse_ref", False):
        from ._sparse_knn import compute_patch_moments_sparse
        return compute_patch_moments_sparse(X_t, lm_idx, B_vals, L, dev=lm_idx.device)
    N, D = int(X_t.shape[0]), int(X_t.shape[1])
    dev = X_t.device
    if N == 0 or L == 0:
        return (
            xp.zeros((L, D), device=dev, dtype=xp.float64),
            xp.zeros((L,), device=dev, dtype=xp.float64),
            xp.zeros((L,), device=dev, dtype=xp.float64),
        )
    idx_l, W, q, z0 = _moment_basis(X_t, lm_idx, B_vals, L)
    if X_t.device.type == "cpu":
        from . import _host
        if _host.available():
            z, v = xp.empty_like(z0), xp.empty_like(q)
            if _host.run("patch_moments", (X_t, idx_l, W, q, z0, z, v), (chunk,)):
                return z, v, q
    d_sum = xp.zeros((L, D), device=dev, dtype=xp.float64)
    K = int(idx_l.shape[1])
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        xb = X_t[a:b].double()
        ib = idx_l[a:b]
        wb = W[a:b]
        for k in range(K):
            ik = ib[:, k]
            d_sum.index_add_(0, ik, wb[:, k : k + 1] * (xb - z0.index_select(0, ik)))
    q_safe = xp.where(q > 0.0, q, xp.ones_like(q))
    z = z0 + d_sum / q_safe.unsqueeze(1)
    v_sum = xp.zeros((L,), device=dev, dtype=xp.float64)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        xb = X_t[a:b].double()
        ib = idx_l[a:b]
        wb = W[a:b]
        for k in range(K):
            ik = ib[:, k]
            v_sum.index_add_(0, ik, wb[:, k] * (xb - z.index_select(0, ik)).square().sum(dim=1))
    v = (v_sum / q_safe).clamp_min(0.0)
    return z, v, q


@xp.no_grad()
def _streamed_hist_stats(
    buf_col: xp.Tensor,
    p_row: xp.Tensor,
    q_lm: xp.Tensor,
    c_id: int | None,
    comp_pt: xp.Tensor | None,
    comp_lm: xp.Tensor | None,
    n_bins: int = _HIST_BINS,
    chunk: int = _TILE_ROWS,
) -> dict | None:
    """Two-pass log1p-warped weighted histogram CDF over D* stored in buf_col (L, N) fp32."""
    L, N = int(buf_col.shape[0]), int(buf_col.shape[1])
    dev = buf_col.device
    q_ok = q_lm > 0.0
    mc_l = (comp_lm == c_id) if (c_id is not None and comp_lm is not None) else None
    xmin, xmax = float("inf"), float("-inf")
    s_raw = 0.0
    s_raw2 = 0.0
    s_w = 0.0
    n_chunks = max(1, (N + chunk - 1) // chunk)
    per_chunk = max(1, 131072 // n_chunks)
    samples: list[xp.Tensor] = []
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        tile = buf_col[:, a:b].T
        if c_id is not None and comp_pt is not None and mc_l is not None:
            mk = (comp_pt[a:b] == c_id).unsqueeze(1) & (mc_l & q_ok).unsqueeze(0)
        else:
            mk = q_ok.unsqueeze(0).expand_as(tile)
        if not bool(mk.any().item()):
            continue
        vals = tile[mk]
        xmin = min(xmin, float(vals.min().item()))
        xmax = max(xmax, float(vals.max().item()))
        step = max(1, int(vals.numel()) // per_chunk)
        samples.append(vals[::step].double())
        del vals
        wt = (p_row[a:b].unsqueeze(1) * q_lm.unsqueeze(0)) * mk.double()
        t64 = tile.double().clamp_min(0.0)
        s_raw += float(_dsum(wt * t64.sqrt()).item())
        s_raw2 += float(_dsum(wt * t64).item())
        s_w += float(_dsum(wt).item())
        # The three whole-tile sums are complete. Never retain their
        # operands while allocating the next tile or the bin histogram.
        del wt, t64
    if s_w <= 0.0 or xmax <= xmin:
        return None
    mu_r = s_raw / s_w
    sd_r = math.sqrt(max(s_raw2 / s_w - mu_r * mu_r, 0.0))
    sc_val = max(float(xp.median(xp.cat(samples)).item()) - xmin, 1e-12)
    umax = math.log1p((xmax - xmin) / sc_val)
    inv_u = float(n_bins - 1) / max(umax, 1e-12)
    hist = xp.zeros((n_bins,), device=dev, dtype=xp.float64)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        tile = buf_col[:, a:b].T
        if c_id is not None and comp_pt is not None and mc_l is not None:
            mk = (comp_pt[a:b] == c_id).unsqueeze(1) & (mc_l & q_ok).unsqueeze(0)
        else:
            mk = q_ok.unsqueeze(0).expand_as(tile)
        if not bool(mk.any().item()):
            continue
        u = xp.log1p((tile[mk].double() - xmin).clamp_min(0.0) / sc_val)
        bi = (u * inv_u).floor().long().clamp(0, n_bins - 1)
        del u
        wt = (p_row[a:b].unsqueeze(1) * q_lm.unsqueeze(0))[mk]
        hist.scatter_add_(0, bi, wt)
        del wt, bi
    cdf = (xp.cumsum(hist, dim=0) - 0.5 * hist) / s_w
    mu_m = float(_dsum(hist * cdf).item()) / s_w
    sd_m = math.sqrt(max(float(_dsum(hist * (cdf - mu_m).square()).item()) / s_w, 0.0))
    return {
        "xmin": xmin, "sc": sc_val, "inv_u": inv_u, "n_bins": n_bins,
        "cdf": cdf, "mu_r": mu_r, "sd_r": sd_r, "mu_m": mu_m, "sd_m": sd_m, "s_w": s_w,
    }


@xp.no_grad()
def _build_single_target(
    X_t: xp.Tensor,
    D_init: xp.Tensor | None,
    alpha_pt: xp.Tensor | None,
    w_iso: float,
    lm_idx: xp.Tensor,
    B_vals: xp.Tensor,
    L: int,
    z_x: xp.Tensor,
    v_x: xp.Tensor,
    q_base: xp.Tensor,
    comp_pt: xp.Tensor | None = None,
    comp_lm: xp.Tensor | None = None,
    t_var: float = 1.0,
    col_major: bool = True,
    chunk: int = _TILE_ROWS,
    d_star_col: xp.Tensor | None = None,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Build float32 rank-blended standardized target T (shape (L, N) if col_major else (N, L))."""
    N = int(X_t.shape[0])
    dev = X_t.device
    idx_l = lm_idx.long()
    B_n = _normalize_b_rows(B_vals)
    p64 = xp.full((N,), 1.0 / float(max(N, 1)), device=dev, dtype=xp.float64)
    q_use = q_base / _dsum(q_base).clamp_min(1e-30)

    has_geo = alpha_pt is not None and D_init is not None
    d2_pt: xp.Tensor | None = None
    a_cond: xp.Tensor | None = None
    if has_geo and alpha_pt is not None and D_init is not None:
        q_safe = xp.where(q_base > 0.0, q_base, xp.ones_like(q_base))
        P_post = xp.zeros((L * L,), device=dev, dtype=xp.float64)
        inv_n = 1.0 / float(N)
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            ib = idx_l[a:b]
            bb = B_n[a:b]
            iv = (ib.unsqueeze(2) * L + ib.unsqueeze(1)).reshape(-1)
            P_post.index_add_(0, iv, (bb.unsqueeze(2) * bb.unsqueeze(1) * inv_n).reshape(-1))
        P_post = P_post.view(L, L) / q_safe.unsqueeze(1)
        d2_pt = (D_init.double().square() @ P_post.T).contiguous()
        a_cond = xp.zeros((L,), device=dev, dtype=xp.float64)
        a_cond.index_add_(0, idx_l.reshape(-1), (B_n * inv_n * alpha_pt.double().unsqueeze(1)).reshape(-1))
        a_cond = a_cond / q_safe

    # Pass 1: store D* in a single (L, N) float32 allocation (reuse precomputed d_star_col when provided)
    if d_star_col is not None:
        buf_col = d_star_col
    else:
        buf_col = xp.empty((L, N), device=dev, dtype=xp.float32)
        is_sp_ref = getattr(X_t, "is_sparse_ref", False)
        if is_sp_ref:
            z_np = z_x.detach().cpu().numpy().astype(np.float32, copy=False)
            z_sp_cache = X_t.prepare_centroid_cache(z_np)
            v_np = (v_x * float(t_var)).detach().cpu().numpy()
        else:
            z_f = z_x.float()
            v_f = (v_x * float(t_var)).float()
            small = (N * L) <= _EXACT_SORT_LIMIT
            if not small:
                mu_0 = z_f.mean(dim=0, keepdim=True)
                z_c = (z_f - mu_0).contiguous()
                z2_v = (z_c * z_c).sum(dim=1) + v_f
        K = int(idx_l.shape[1])
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            if is_sp_ref:
                d2_sp = X_t.dense_sqdist_slice(a, b, z_np, cache=z_sp_cache) + v_np[None, :]
                A = xp.as_tensor(np.sqrt(np.maximum(d2_sp, 0.0)).astype(np.float32), device=dev, dtype=xp.float32)
            else:
                xb = X_t[a:b]
                if small:
                    A = xp.cdist(xb.double(), z_x, compute_mode="donot_use_mm_for_euclid_dist")
                    A = A.square().add_(v_x * float(t_var)).clamp_min(0.0).sqrt()
                else:
                    xc = xb.float() - mu_0
                    x2 = (xc * xc).sum(dim=1, keepdim=True)
                    if xb.device.type == "cpu":
                        from ._host.ops import mm_bt
                        ac = mm_bt(xc, z_c)
                    else:
                        ac = xc @ z_c.T
                    A = (x2 + z2_v.unsqueeze(0) - 2.0 * ac).clamp_min(0.0).sqrt()
                    del ac, xc, x2
            if has_geo and d2_pt is not None and a_cond is not None and alpha_pt is not None:
                G = xp.zeros((b - a, L), device=dev, dtype=xp.float64)
                ib = idx_l[a:b]
                bb = B_n[a:b]
                for k in range(K):
                    G.addcmul_(d2_pt.index_select(0, ib[:, k]), bb[:, k : k + 1])
                G.clamp_min_(0.0).sqrt_()
                ap = 0.5 * (alpha_pt[a:b].double().unsqueeze(1) + a_cond.unsqueeze(0))
                A = A.double() + ap * (G - A.double())
                del G, ap
            buf_col[:, a:b] = A.float().T
            del A

    def _tile_h(a: int, b: int):
        if not has_geo or a_cond is None or alpha_pt is None:
            return 1.0 - float(w_iso)
        ap = 0.5 * (alpha_pt[a:b].double().unsqueeze(1) + a_cond.unsqueeze(0))
        return (1.0 - float(w_iso)) * (1.0 - ap)

    n_comp = 1 if (comp_pt is None or comp_lm is None) else max(0, int(comp_pt.max().item()) + 1)
    p_n = p64.clone()
    q_n = q_use.clone()
    if comp_pt is not None and comp_lm is not None:
        p_n.zero_()
        q_n.zero_()
        for c in range(n_comp):
            mc_p = comp_pt == c
            mc_l = (comp_lm == c) & (q_use > 0.0)
            if bool(mc_p.any().item()) and bool(mc_l.any().item()):
                p_n[mc_p] = p64[mc_p] / _dsum(p64[mc_p]).clamp_min(1e-30)
                q_n[mc_l] = q_use[mc_l] / _dsum(q_use[mc_l]).clamp_min(1e-30)

    def _norm_block(c_id: int | None) -> None:
        if c_id is None:
            n_entries = N * L
        else:
            n_entries = int((comp_pt == c_id).sum().item()) * int(((comp_lm == c_id) & (q_n > 0.0)).sum().item())
        if n_entries == 0:
            return
        if n_entries <= _EXACT_SORT_LIMIT:
            if c_id is None:
                v_all = buf_col.T.reshape(-1).double()
                q_ok = q_n > 0.0
                mk_f = q_ok.unsqueeze(0).expand(N, L).reshape(-1)
                idx_v = mk_f.nonzero(as_tuple=False).reshape(-1)
                v = v_all.index_select(0, idx_v)
                w = (p_n.unsqueeze(1) * q_n.unsqueeze(0)).reshape(-1).index_select(0, idx_v)
                h_t = _tile_h(0, N)
                hv = h_t.reshape(-1).index_select(0, idx_v) if isinstance(h_t, xp.Tensor) else h_t
            else:
                rows_c = (comp_pt == c_id).nonzero(as_tuple=False).reshape(-1)
                cols_c = ((comp_lm == c_id) & (q_n > 0.0)).nonzero(as_tuple=False).reshape(-1)
                sub = buf_col.index_select(0, cols_c).index_select(1, rows_c).T.double()
                v = sub.reshape(-1)
                w = (p_n.index_select(0, rows_c).unsqueeze(1) * q_n.index_select(0, cols_c).unsqueeze(0)).reshape(-1)
                if has_geo and a_cond is not None and alpha_pt is not None:
                    ap = 0.5 * (alpha_pt.index_select(0, rows_c).double().unsqueeze(1) + a_cond.index_select(0, cols_c).unsqueeze(0))
                    hv = ((1.0 - float(w_iso)) * (1.0 - ap)).reshape(-1)
                else:
                    hv = 1.0 - float(w_iso)
            wt_sum = _dsum(w)
            if float(wt_sum.item()) <= 0.0:
                bl = xp.zeros_like(v)
            else:
                vs, order = v.sort(stable=True)
                ws = w.index_select(0, order)
                cs = xp.cat([ws.new_zeros(1), ws.cumsum(dim=0)])
                lo = xp.searchsorted(vs, vs)
                hi = xp.searchsorted(vs, vs, right=True)
                u = (cs.index_select(0, lo) + cs.index_select(0, hi)) / (2.0 * cs[-1])
                rk = xp.empty_like(u)
                rk.scatter_(0, order, u)
                wn = w / wt_sum
                raw = v.clamp_min(0.0).sqrt()

                def _zs(x: xp.Tensor) -> xp.Tensor:
                    mu = _dsum(wn * x)
                    sd = xp.sqrt(_dsum(wn * (x - mu).square()).clamp_min(0.0))
                    return (x - mu) / sd if float(sd.item()) > 0.0 else xp.zeros_like(x)

                bl = _zs((1.0 - hv) * _zs(raw) + hv * _zs(rk))
            if c_id is None:
                out_f = xp.zeros((N * L,), device=dev, dtype=xp.float32)
                out_f.index_copy_(0, idx_v, bl.float())
                buf_col.copy_(out_f.view(N, L).T)
            else:
                # Write block back into buf_col[cols_c, rows_c]
                bl_m = bl.float().view(int(rows_c.numel()), int(cols_c.numel())).T
                buf_col[cols_c.unsqueeze(1), rows_c.unsqueeze(0)] = bl_m
            return

        st = _streamed_hist_stats(buf_col, p_n, q_n, c_id, comp_pt, comp_lm, chunk=chunk)
        if st is None:
            if c_id is None:
                buf_col.zero_()
            elif comp_pt is not None and comp_lm is not None:
                mc_l_z = comp_lm == c_id
                for a in range(0, N, chunk):
                    b = min(a + chunk, N)
                    mk_t = ((comp_pt[a:b] == c_id).unsqueeze(1) & mc_l_z.unsqueeze(0)).T
                    buf_col[:, a:b] = xp.where(mk_t, xp.zeros_like(buf_col[:, a:b]), buf_col[:, a:b])
            return
        q_ok = q_n > 0.0
        mc_l = (comp_lm == c_id) if (c_id is not None and comp_lm is not None) else None
        s_b = 0.0
        s_b2 = 0.0
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            tile = buf_col[:, a:b].T.double()
            if c_id is not None and comp_pt is not None and mc_l is not None:
                mk = (comp_pt[a:b] == c_id).unsqueeze(1) & (mc_l & q_ok).unsqueeze(0)
            else:
                mk = q_ok.unsqueeze(0).expand_as(tile)
            if not bool(mk.any().item()):
                if c_id is None:
                    buf_col[:, a:b].zero_()
                continue
            zr = (tile.clamp_min(0.0).sqrt() - st["mu_r"]) / st["sd_r"] if st["sd_r"] > 0.0 else xp.zeros_like(tile)
            u = xp.log1p((tile - st["xmin"]).clamp_min(0.0) / st["sc"])
            bi = (u * st["inv_u"]).floor().long().clamp(0, st["n_bins"] - 1)
            del u
            zm = (
                (st["cdf"].index_select(0, bi.reshape(-1)).view_as(tile) - st["mu_m"]) / st["sd_m"]
                if st["sd_m"] > 0.0
                else xp.zeros_like(tile)
            )
            del bi, tile
            hv = _tile_h(a, b)
            bl = (1.0 - hv) * zr + hv * zm
            del hv, zr, zm
            wt = (p_n[a:b].unsqueeze(1) * q_n.unsqueeze(0)) * mk.double()
            s_b += float(_dsum(wt * bl).item())
            s_b2 += float(_dsum(wt * bl.square()).item())
            del wt
            if c_id is None:
                buf_col[:, a:b] = xp.where(mk, bl, xp.zeros_like(bl)).float().T
            else:
                buf_col[:, a:b] = xp.where(mk.T, bl.float().T, buf_col[:, a:b])
            del bl
        mu_b = s_b / st["s_w"]
        sd_b = math.sqrt(max(s_b2 / st["s_w"] - mu_b * mu_b, 0.0))
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            if c_id is None:
                if sd_b > 0.0:
                    buf_col[:, a:b] = xp.where(q_ok.unsqueeze(1), (buf_col[:, a:b] - mu_b) / sd_b, xp.zeros_like(buf_col[:, a:b]))
                else:
                    buf_col[:, a:b].zero_()
            elif comp_pt is not None and mc_l is not None:
                mk_t = ((comp_pt[a:b] == c_id).unsqueeze(1) & (mc_l & q_ok).unsqueeze(0)).T
                if sd_b > 0.0:
                    buf_col[:, a:b] = xp.where(mk_t, (buf_col[:, a:b] - mu_b) / sd_b, buf_col[:, a:b])
                else:
                    buf_col[:, a:b] = xp.where(mk_t, xp.zeros_like(buf_col[:, a:b]), buf_col[:, a:b])

    if comp_pt is None or comp_lm is None:
        _norm_block(None)
    else:
        # Vectorized single-pass multi-component normalization when all active (row, col) pairs fit in _EXACT_SORT_LIMIT
        q_ok_all = q_n > 0.0
        pt_cnt = xp.bincount(comp_pt.clamp_min(-1).long() + 1, minlength=n_comp + 1)[1:]
        lm_cnt = xp.bincount(xp.where(q_ok_all, comp_lm, xp.full_like(comp_lm, -1)).clamp_min(-1).long() + 1, minlength=n_comp + 1)[1:]
        ent_c = (pt_cnt * lm_cnt).cpu().numpy()
        small_cs = [c for c in range(n_comp) if 0 < int(ent_c[c]) <= _EXACT_SORT_LIMIT]
        large_cs = [c for c in range(n_comp) if int(ent_c[c]) > _EXACT_SORT_LIMIT]
        small_tot = sum(int(ent_c[c]) for c in small_cs)
        if len(small_cs) > 1 and small_tot <= _EXACT_SORT_LIMIT:
            cp_cpu = comp_pt.cpu().numpy(); cl_cpu = np.where(q_ok_all.cpu().numpy(), comp_lm.cpu().numpy(), -1)
            r_parts, c_parts, cid_parts = [], [], []
            for c in small_cs:
                rc = np.flatnonzero(cp_cpu == c); lc = np.flatnonzero(cl_cpu == c)
                if len(rc) == 0 or len(lc) == 0:
                    continue
                rr = np.repeat(rc, len(lc)); cc = np.tile(lc, len(rc))
                r_parts.append(rr); c_parts.append(cc); cid_parts.append(np.full(len(rr), c, dtype=np.int64))
            if r_parts:
                r_t = xp.as_tensor(np.concatenate(r_parts), device=dev, dtype=xp.long)
                c_t = xp.as_tensor(np.concatenate(c_parts), device=dev, dtype=xp.long)
                g_t = xp.as_tensor(np.concatenate(cid_parts), device=dev, dtype=xp.long)
                v = buf_col[c_t, r_t].double()
                w = p_n.index_select(0, r_t) * q_n.index_select(0, c_t)
                if has_geo and a_cond is not None and alpha_pt is not None:
                    ap = 0.5 * (alpha_pt.index_select(0, r_t).double() + a_cond.index_select(0, c_t))
                    hv = (1.0 - float(w_iso)) * (1.0 - ap)
                else:
                    hv = 1.0 - float(w_iso)
                # Lexicographic sort by (g_t, v): sort by v stable, then by g_t stable!
                _, o1 = v.sort(stable=True)
                g1 = g_t.index_select(0, o1)
                _, o2 = g1.sort(stable=True)
                order = o1.index_select(0, o2)
                gs = g_t.index_select(0, order); vs = v.index_select(0, order); ws = w.index_select(0, order)
                # Component boundaries & within-component weighted midranks
                cnt_g = xp.bincount(gs, minlength=n_comp)
                off_g = xp.cat([cnt_g.new_zeros(1), cnt_g.cumsum(dim=0)])
                w_tot_g = xp.zeros((n_comp,), device=dev, dtype=xp.float64)
                w_tot_g.scatter_add_(0, gs, ws)
                cs_all = xp.cat([ws.new_zeros(1), ws.cumsum(dim=0)])
                base_w = cs_all.index_select(0, off_g.index_select(0, gs))
                # Exact tie bounds within each component via run-start/run-end flags!
                M_act = int(vs.numel())
                same_prev = xp.zeros((M_act,), device=dev, dtype=xp.bool)
                if M_act > 1:
                    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
                idx_seq = xp.arange(M_act, device=dev, dtype=xp.long)
                lo = xp.run_starts(xp.where(same_prev, xp.zeros_like(idx_seq), idx_seq))
                same_next = xp.zeros((M_act,), device=dev, dtype=xp.bool)
                if M_act > 1:
                    same_next[:-1] = same_prev[1:]
                hi_rev = xp.run_starts(xp.where(same_next.flip(0), xp.zeros_like(idx_seq), idx_seq))
                hi = ((M_act - 1) - hi_rev.flip(0)) + 1
                denom_g = (2.0 * w_tot_g.index_select(0, gs)).clamp_min(1e-30)
                u = ((cs_all.index_select(0, lo) - base_w) + (cs_all.index_select(0, hi) - base_w)) / denom_g
                u = xp.where(w_tot_g.index_select(0, gs) > 0.0, u, xp.zeros_like(u))
                rk = xp.empty_like(u); rk.scatter_(0, order, u)
                wn = w / w_tot_g.index_select(0, g_t).clamp_min(1e-30)
                wn = xp.where(w_tot_g.index_select(0, g_t) > 0.0, wn, xp.zeros_like(wn))
                raw = v.clamp_min(0.0).sqrt()

                def _zs_g(x: xp.Tensor) -> xp.Tensor:
                    mu_g = xp.zeros((n_comp,), device=dev, dtype=xp.float64)
                    mu_g.scatter_add_(0, g_t, wn * x)
                    dx = x - mu_g.index_select(0, g_t)
                    v_g = xp.zeros((n_comp,), device=dev, dtype=xp.float64)
                    v_g.scatter_add_(0, g_t, wn * dx * dx)
                    ok_g = (v_g > 1e-24 * mu_g.square().clamp_min(1.0)).index_select(0, g_t)
                    sd_g = v_g.clamp_min(0.0).sqrt().index_select(0, g_t)
                    return xp.where(ok_g, dx / sd_g.clamp_min(1e-30), xp.zeros_like(dx))

                bl = _zs_g((1.0 - hv) * _zs_g(raw) + hv * _zs_g(rk))
                bl = xp.where(w_tot_g.index_select(0, g_t) > 0.0, bl, xp.zeros_like(bl))
                buf_col[c_t, r_t] = bl.float()
            for c in large_cs:
                _norm_block(c)
        else:
            for c in range(n_comp):
                _norm_block(c)
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            mk_t = ((comp_pt[a:b].unsqueeze(1) >= 0) & (comp_pt[a:b].unsqueeze(1) == comp_lm.unsqueeze(0)) & (q_n > 0.0).unsqueeze(0)).T
            buf_col[:, a:b] = xp.where(mk_t, buf_col[:, a:b], xp.zeros_like(buf_col[:, a:b]))

    out_t = buf_col if col_major else buf_col.T.contiguous()
    return out_t, p_n.float().contiguous(), q_n.float().contiguous()


@xp.no_grad()
def _fiedler_cheeger_split(Wa: np.ndarray, da: np.ndarray, *, det: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (lam2, left_idx, right_idx) of minimum-Cheeger-conductance Fiedler split."""
    inv_sd = 1.0 / np.sqrt(da)
    Lsym = np.eye(len(da), dtype=np.float64) - (inv_sd[:, None] * Wa) * inv_sd[None, :]
    if det:
        from ._host.ops import det_eigh
        ev_t, evec_t = det_eigh(xp.as_tensor(Lsym, dtype=xp.float64))
        lam2 = max(0.0, float(ev_t[1].item()))
        v1 = evec_t[:, 1].numpy()
    else:
        ev, evec = np.linalg.eigh(Lsym)
        lam2 = max(0.0, float(ev[1]))
        v1 = evec[:, 1]
    fvec = inv_sd * v1
    if len(fvec) > 0 and fvec[int(np.argmax(np.abs(fvec)))] < 0.0:
        fvec = -fvec
    order = np.argsort(fvec, kind="mergesort")
    if len(order) <= 2:
        return lam2, order[:1], order[1:]
    W_ord = Wa[np.ix_(order, order)]
    vol_s = np.cumsum(da[order[:-1]])
    cut_s = vol_s - 2.0 * np.cumsum(np.tril(W_ord, k=-1).sum(axis=1))[:-1]
    mv = np.minimum(vol_s, float(da.sum()) - vol_s)
    phi = np.where(mv > 1e-12, cut_s / np.maximum(mv, 1e-12), np.inf)
    best_k = int(np.argmin(phi)) + 1 if np.any(np.isfinite(phi)) else 1
    return lam2, order[:best_k], order[best_k:]


@xp.no_grad()
def spectral_component_partition(
    edge_src: xp.Tensor,
    edge_dst: xp.Tensor,
    edge_w: xp.Tensor,
    lm_idx: xp.Tensor,
    N: int,
    L: int,
    k_knn: int,
    scale_mult: float = _SOFT_SPEC_SCALE_MULT,
    out_dim: int = 2,
    patch_w: xp.Tensor | None = None,
) -> list[dict]:
    """Hierarchical additive raw-lam2 Fiedler partition of the M x M patch k-NN graph.

    patch_w: symmetric (L, L) affinity sums between patches, in place of the three edge arrays.
    Returns a non-empty list of depth-grouped levels; each level holds pairwise-disjoint
    blocks: {"n_comp": int, "cp": int32 (N,) | None, "cl": int32 (L,) | None,
             "comp_w": float32 (n_comp,) | None, "pt_w": float32 (N, 1) | None}.
    Level 0 is always the full pooled level (w = 1.0) preserving inter-component ambient
    Euclidean geometry. When the graph is disconnected or weakly bridged, proper
    hierarchical sub-levels (whose split weights form a partition of unity under
    w_pool = lam2^2 / (lam2^2 + c^2), c = scale_mult / (k_knn * |C|)) are added on top,
    each scaled by the derived dimensional ratio (n_c / N)^(1 / (2 * out_dim)) =
    sqrt(R_c / R_pool) matching |dA / dY| ~ R^(-1/2). Isolated zero-degree patches
    receive label -1 in sub-levels. At most _MAX_BLEND_DEPTHS levels are emitted.
    """
    from ._patch_graph import components
    full_level = [{"n_comp": 1, "cp": None, "cl": None, "comp_w": None, "pt_w": None}]
    if N == 0 or L == 0 or (patch_w is None and edge_src.numel() == 0):
        return full_level
    dev = lm_idx.device
    pa = lm_idx[:, 0].long()
    if patch_w is None and not pa.is_cuda:
        # Feed the ordered edge stream to add.at once, retaining only
        # the L by L summary. Repeated endpoints must not be coalesced.
        W = np.zeros((L, L), np.float64)
        src, dst, weight = edge_src.numpy(), edge_dst.numpy(), edge_w.numpy()
        patch = pa.numpy()
        tile = (1 << 20) // (2 * patch.itemsize)
        for i in range(0, len(src), tile):
            sl = slice(i, i + tile)
            np.add.at(W, (patch[src[sl].astype(np.intp, copy=False)],
                          patch[dst[sl].astype(np.intp, copy=False)]), weight[sl])
        np.fill_diagonal(W, 0)
    elif patch_w is None:
        u = pa.index_select(0, edge_src.long())
        v = pa.index_select(0, edge_dst.long())
        ok = u != v
        W_flat = xp.zeros((L * L,), device=dev, dtype=xp.float64)
        if bool(ok.any().item()):
            W_flat.index_add_(0, u[ok] * L + v[ok], edge_w[ok].double())
        W = W_flat.view(L, L).cpu().numpy()
    else:
        W = patch_w.double().clone().fill_diagonal_(0.0).cpu().numpy()
    W = 0.5 * (W + W.T)
    dim_exp = 1.0 / (2.0 * float(max(int(out_dim), 1)))

    def _wrap_additive(sub_levels: list[dict], n_active: int = L) -> list[dict]:
        # Keep full pooled level (w=1.0) so inter-component ambient Euclidean geometry is preserved,
        # plus each proper hierarchical sub-level scaled by derived (n_c / N)^(1/(2d)) = sqrt(R_c / R_pool)
        # so intra-component macro gradients match full-canvas |dA/dY| ~ R^(-1/2) scale.
        out = list(full_level)
        for lv in sub_levels:
            if len(out) >= _MAX_BLEND_DEPTHS:
                break
            cp_l = lv['cp']; cl_l = lv['cl']; nc_l = int(lv['n_comp'])
            if cp_l is None or cl_l is None or nc_l <= 0:
                continue
            if nc_l == 1 and int((cl_l >= 0).sum().item()) >= int(n_active):
                continue
            cnt_c = xp.bincount(cp_l.clamp_min(0).long(), minlength=nc_l).to(xp.float32)
            # Exclude unassigned (-1) points from component 0's count
            n_unassigned = int((cp_l < 0).sum().item())
            if n_unassigned > 0:
                cnt_c[0] = (cnt_c[0] - float(n_unassigned)).clamp_min(0.0)
            scale_c = (cnt_c / float(max(N, 1))).clamp_min(0.0).pow(dim_exp)
            pt_s = xp.where(cp_l >= 0, scale_c.index_select(0, cp_l.clamp_min(0).long()), xp.zeros((N,), device=dev, dtype=xp.float32)).unsqueeze(1)
            pw = (lv['pt_w'] * pt_s) if lv['pt_w'] is not None else pt_s
            cw = (lv['comp_w'] * scale_c) if lv['comp_w'] is not None else scale_c
            out.append({**lv, 'comp_w': cw.contiguous(), 'pt_w': pw.contiguous()})
        return out

    deg = W.sum(axis=1)
    pa_cnt = xp.bincount(pa, minlength=L).cpu().numpy()
    act = np.flatnonzero((deg > 1e-12) & (pa_cnt > 0))
    if len(act) == 0:
        cp_t = xp.full((N,), -1, device=dev, dtype=xp.int32)
        cl_t = xp.full((L,), -1, device=dev, dtype=xp.int32)
        return [{"n_comp": 0, "cp": cp_t, "cl": cl_t, "comp_w": None, "pt_w": None}]
    if len(act) < _MIN_SPLIT_PATCHES or scale_mult <= 0.0:
        # Still run exact connected components on tiny graphs (e.g. 2 disconnected pairs of 2 patches)
        nc_s, lab_s = components(len(act), *np.nonzero(np.triu(W[np.ix_(act, act)] > 0.0, 1)))
        if nc_s <= 1:
            return full_level
        cl_np = np.full((L,), -1, dtype=np.int32)
        for ci in range(nc_s):
            cl_np[act[lab_s == ci]] = ci
        cl_t = xp.as_tensor(cl_np, device=dev, dtype=xp.int32).contiguous()
        cp_t = cl_t.index_select(0, pa).contiguous()
        pw_t = (cp_t >= 0).float().unsqueeze(1).contiguous()
        return _wrap_additive([{"n_comp": int(nc_s), "cp": cp_t, "cl": cl_t, "comp_w": xp.ones((int(nc_s),), device=dev, dtype=xp.float32), "pt_w": pw_t}], n_active=len(act))

    k_eff = max(int(k_knn), 1)
    min_w = 1.0 - _POOL_SKIP_WEIGHT
    # Reserve 1 level for full_level (level 0); sub-level depths lie strictly in 0..max_sub_depth (<= _MAX_BLEND_DEPTHS - 1).
    # Blended splits at depth >= max_sub_depth fold remaining weight directly into the current leaf so zero weight is ever dropped.
    max_sub_depth = max(0, _MAX_BLEND_DEPTHS - 2)
    by_depth: dict[int, list[tuple[np.ndarray, float]]] = {}

    def _emit(nodes: np.ndarray, d: int, w: float) -> None:
        if len(nodes) > 0 and w > 0.0:
            by_depth.setdefault(d, []).append((nodes, float(w)))

    def _recurse(nodes: np.ndarray, depth: int, w_anc: float) -> None:
        if len(nodes) == 0:
            return
        Ws = W[np.ix_(nodes, nodes)]
        ds = Ws.sum(axis=1)
        sub_act = ds > 1e-12
        na = nodes[sub_act]
        if len(na) == 0:
            return
        Wa = W[np.ix_(na, na)]
        nc_s, lab_s = components(len(na), *np.nonzero(np.triu(Wa > 0.0, 1)))
        if nc_s > 1:
            # Disconnected components split at the same depth (zero extra buffer) and still recurse internally for weak bridges!
            for ci in range(nc_s):
                _recurse(na[lab_s == ci], depth, w_anc)
            return
        if len(na) < _MIN_SPLIT_PATCHES or depth >= _MAX_SPLIT_DEPTH:
            _emit(na, depth, w_anc)
            return
        da = ds[sub_act]
        lam2, left_i, right_i = _fiedler_cheeger_split(Wa, da, det=(dev.type == "cpu"))
        c_scale = float(scale_mult) / (float(k_eff) * float(len(na)))
        w_p = (lam2 * lam2) / max(lam2 * lam2 + c_scale * c_scale, 1e-30)
        if w_p >= _POOL_SKIP_WEIGHT or len(left_i) < 2 or len(right_i) < 2:
            _emit(na, depth, w_anc)
            return
        w_parent = w_anc * w_p
        w_child = w_anc * (1.0 - w_p)
        if w_parent < min_w:
            # Fold negligible parent remainder into children (same depth: zero extra buffer, exact weight conservation!)
            _recurse(na[left_i], depth, w_anc)
            _recurse(na[right_i], depth, w_anc)
            return
        if w_child < min_w or depth >= max_sub_depth:
            # Fold remaining child weight into current block so raw sub-level weights always sum to 1.0 (zero dropped weight!)
            _emit(na, depth, w_anc)
            return
        _emit(na, depth, w_parent)
        _recurse(na[left_i], depth + 1, w_child)
        _recurse(na[right_i], depth + 1, w_child)

    _recurse(act, 0, 1.0)
    if not by_depth:
        return full_level
    sorted_depths = sorted(by_depth.keys())
    if len(sorted_depths) == 1:
        blk_list = by_depth[sorted_depths[0]]
        if len(blk_list) == 1 and len(blk_list[0][0]) == L and abs(blk_list[0][1] - 1.0) < 1e-6:
            return full_level
    levels: list[dict] = []
    for d in sorted_depths:
        blk_list = by_depth[d]
        cl_np = np.full((L,), -1, dtype=np.int32)
        cw_np = np.empty((len(blk_list),), dtype=np.float32)
        for ci, (nodes, w_val) in enumerate(blk_list):
            cl_np[nodes] = ci
            cw_np[ci] = float(w_val)
        cl_t = xp.as_tensor(cl_np, device=dev, dtype=xp.int32).contiguous()
        cp_t = cl_t.index_select(0, pa).contiguous()
        cw_t = xp.as_tensor(cw_np, device=dev, dtype=xp.float32).contiguous()
        pw_t = xp.where(cp_t >= 0, cw_t.index_select(0, cp_t.clamp_min(0).long()), xp.zeros((N,), device=dev, dtype=xp.float32)).unsqueeze(1).contiguous()
        levels.append({"n_comp": len(blk_list), "cp": cp_t, "cl": cl_t, "comp_w": cw_t, "pt_w": pw_t})
    return _wrap_additive(levels, n_active=len(act))


@xp.no_grad()
def build_population_state(
    X_t: xp.Tensor,
    D_init: xp.Tensor | None,
    alpha_pt: xp.Tensor | None,
    w_iso: float,
    lm_idx: xp.Tensor,
    B_vals: xp.Tensor,
    L: int,
    edge_src: xp.Tensor | None = None,
    edge_dst: xp.Tensor | None = None,
    edge_w: xp.Tensor | None = None,
    k_knn: int = 15,
    t_var: float = 1.0,
    blur: float = 1.0,
    use_spectral: bool = True,
    scale_mult: float = _SOFT_SPEC_SCALE_MULT,
    col_major: bool = True,
    out_dim: int = 2,
) -> dict:
    """Build immutable population-landmark state consumed by _run_optimization."""
    N = int(X_t.shape[0])
    z_x, v_x, q_base = compute_patch_moments_x(X_t, lm_idx, B_vals, L)
    if use_spectral and edge_src is not None and edge_dst is not None and edge_w is not None:
        raw_levels = spectral_component_partition(
            edge_src, edge_dst, edge_w, lm_idx, N, L, k_knn=k_knn, scale_mult=scale_mult, out_dim=out_dim,
        )
    else:
        raw_levels = [{"n_comp": 1, "cp": None, "cl": None, "comp_w": None, "pt_w": None}]

    d_star_shared: xp.Tensor | None = None
    if (
        len(raw_levels) > 1
        and (N * L) <= 4_000_000
        and not (alpha_pt is not None and D_init is not None)
        and not getattr(X_t, "is_sparse_ref", False)
    ):
        dev_x = X_t.device
        d_star_shared = xp.empty((L, N), device=dev_x, dtype=xp.float32)
        z_f = z_x.float()
        v_f = (v_x * float(t_var)).float()
        small_s = (N * L) <= _EXACT_SORT_LIMIT
        if not small_s:
            mu_0 = z_f.mean(dim=0, keepdim=True)
            z_c = (z_f - mu_0).contiguous()
            z2_v = (z_c * z_c).sum(dim=1) + v_f
        for a0 in range(0, N, _TILE_ROWS):
            b0 = min(a0 + _TILE_ROWS, N)
            xb = X_t[a0:b0]
            if small_s:
                A0 = xp.cdist(xb.double(), z_x, compute_mode="donot_use_mm_for_euclid_dist")
                A0 = A0.square().add_(v_x * float(t_var)).clamp_min(0.0).sqrt()
            else:
                xc = xb.float() - mu_0
                x2 = (xc * xc).sum(dim=1, keepdim=True)
                if xb.device.type == "cpu":
                    from ._host.ops import mm_bt
                    ac0 = mm_bt(xc, z_c)
                else:
                    ac0 = xc @ z_c.T
                A0 = (x2 + z2_v.unsqueeze(0) - 2.0 * ac0).clamp_min(0.0).sqrt()
            d_star_shared[:, a0:b0] = A0.float().T

    levels: list[dict] = []
    for li_idx, lv in enumerate(raw_levels):
        d_arg = None if d_star_shared is None else (d_star_shared if li_idx == len(raw_levels) - 1 else d_star_shared.clone())
        tgt, p_n, q_n = _build_single_target(
            X_t, D_init, alpha_pt, w_iso, lm_idx, B_vals, L, z_x, v_x, q_base,
            comp_pt=lv["cp"], comp_lm=lv["cl"], t_var=t_var, col_major=col_major, d_star_col=d_arg,
        )
        c_off = c_cols = None
        if lv["cl"] is not None and int(lv["n_comp"]) > 0:
            cl_np = lv["cl"].cpu().numpy()
            q_np = q_n.cpu().numpy()
            nc_i = int(lv["n_comp"])
            buckets = [np.flatnonzero((cl_np == ci) & (q_np > 0.0)).astype(np.int32) for ci in range(nc_i)]
            offs = np.zeros((nc_i + 1,), dtype=np.int32)
            for ci, bk in enumerate(buckets):
                offs[ci + 1] = offs[ci] + len(bk)
            cols = np.concatenate(buckets) if offs[-1] > 0 else np.zeros((0,), dtype=np.int32)
            c_off = xp.as_tensor(offs, device=X_t.device, dtype=xp.int32).contiguous()
            c_cols = xp.as_tensor(cols, device=X_t.device, dtype=xp.int32).contiguous()
        nc_lv = int(lv["n_comp"])
        sw_sb = xp.zeros((2 * max(nc_lv, 1),), device=X_t.device, dtype=xp.float64)
        if nc_lv == 1 and lv["cp"] is None:
            sp = float(_dsum(p_n.double()).item())
            sq = float(_dsum(q_n.double()).item())
            sw_sb[0] = sp * sq
            sb_acc = 0.0
            for a0 in range(0, N, _TILE_ROWS):
                b0 = min(a0 + _TILE_ROWS, N)
                tb = tgt[:, a0:b0] if col_major else tgt[a0:b0, :].T
                sb_acc += float(_dsum((q_n.double().unsqueeze(1) * tb.double()).sum(dim=0) * p_n[a0:b0].double()).item())
            sw_sb[1] = sb_acc
        elif nc_lv > 0 and lv["cp"] is not None:
            cp_l = lv["cp"].long(); cl_l = lv["cl"].long()
            valid_p = cp_l >= 0; valid_l = cl_l >= 0
            ps_c = xp.zeros((nc_lv,), device=X_t.device, dtype=xp.float64)
            qs_c = xp.zeros((nc_lv,), device=X_t.device, dtype=xp.float64)
            if bool(valid_p.any().item()):
                ps_c.scatter_add_(0, cp_l[valid_p], p_n[valid_p].double())
            if bool(valid_l.any().item()):
                qs_c.scatter_add_(0, cl_l[valid_l], q_n[valid_l].double())
            sw_sb[0::2] = ps_c * qs_c
            sb_c = xp.zeros((nc_lv,), device=X_t.device, dtype=xp.float64)
            if bool(valid_p.any().item()) and bool(valid_l.any().item()):
                # Single streamed pass over rows avoids nc_lv Python loops on fragmented graphs (e.g. hier_tree nc=57)!
                for a0 in range(0, N, _TILE_ROWS):
                    b0 = min(a0 + _TILE_ROWS, N)
                    cp_b = cp_l[a0:b0]
                    vp_b = cp_b >= 0
                    if not bool(vp_b.any().item()):
                        continue
                    tb = tgt[:, a0:b0] if col_major else tgt[a0:b0, :].T  # (L, nb), already 0 outside matching component!
                    row_s = (q_n.double().unsqueeze(1) * tb.double()).sum(dim=0) * p_n[a0:b0].double()
                    sb_c.scatter_add_(0, cp_b[vp_b], row_s[vp_b])
            sw_sb[1::2] = sb_c
        levels.append({
            "B_tgt": tgt, "p_n": p_n, "q_n": q_n, "sw_sb": sw_sb.contiguous(),
            "n_comp": nc_lv, "cp": lv["cp"], "cl": lv["cl"],
            "comp_off": c_off, "comp_cols": c_cols,
            "comp_w": lv["comp_w"], "pt_w": lv["pt_w"],
        })
    return {
        "levels": levels,
        "t_var": float(t_var),
        "b2": float(blur) * float(blur),
        "L": int(L),
        "col_major": bool(col_major),
    }


@xp.no_grad()
def compute_patch_moments_y_torch(
    Y: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor, inv_cnt: xp.Tensor, t_var: float = 1.0, b2: float = 0.0,
) -> tuple[xp.Tensor, xp.Tensor]:
    """Compute unweighted patch centroids Z (L, D) and t_var * v + b2 (L,) in pure PyTorch."""
    L, D = int(inv_cnt.shape[0]), int(Y.shape[1])
    # Preserve the order of both column-wise scatters. A centered second
    # pass is necessary: E(Y²)-E(Y)² loses the radius of displaced patches.
    if Y.device.type == "cpu" and D == 3 and Y.dtype == xp.float32:
        from . import _host
        if _host.available():
            z = np.empty((L, D), dtype=np.float32)
            v = np.empty(L, dtype=np.float32)
            arrays = (Y.numpy(), lm_idx.numpy(), B_vals.numpy(), inv_cnt.numpy(), z, v)
            if _host.invoke("patch_moments3", arrays, (t_var, b2)):
                return xp.from_numpy(z), xp.from_numpy(v)
    Z = xp.zeros((L, D), device=Y.device, dtype=xp.float32)
    idx_l = lm_idx.long()
    K = int(idx_l.shape[1])
    for k in range(K):
        Z.index_add_(0, idx_l[:, k], B_vals[:, k : k + 1] * Y)
    Z.mul_(inv_cnt.unsqueeze(1))
    v = xp.zeros((L,), device=Y.device, dtype=xp.float32)
    if float(t_var) != 0.0:
        for k in range(K):
            d2 = (Y - Z.index_select(0, idx_l[:, k])).square().sum(dim=1)
            v.index_add_(0, idx_l[:, k], B_vals[:, k] * d2)
        v.mul_(inv_cnt).mul_(float(t_var)).clamp_min_(0.0)
    if float(b2) != 0.0:
        v.add_(float(b2))
    return Z, v


@xp.no_grad()
def compute_pop_grad_torch(
    Y: xp.Tensor, Z: xp.Tensor, tv_excess: xp.Tensor, q_lm: xp.Tensor,
    B_tgt: xp.Tensor, p_row: xp.Tensor, col_major: bool = False,
    comp_pt: xp.Tensor | None = None, comp_lm: xp.Tensor | None = None, n_comp: int = 1,
    b2: float = 1.0,
) -> xp.Tensor:
    """Reference PyTorch fallback for frozen one-ended whole-patch correlation gradient.

    Uses cancellation-free shifted pivot da = a - a0 = e / ((r + r0) * (a + a0))
    where e = ||Y_i - Z_l||^2 + tv_excess[l] >= 0, r0 = sqrt(b2), a0 = sqrt(r0),
    and 5-moment float64 standardization (sw, sd, sd2, sb, sdb) divided by sw so
    tiny-radius components never suffer catastrophic cancellation in (s2 - mu^2).
    """
    N, D = int(Y.shape[0]), int(Y.shape[1])
    if N == 0 or int(Z.shape[0]) == 0:
        return xp.zeros_like(Y)
    T = B_tgt.T if col_major else B_tgt  # (N, L)
    diff = Y.unsqueeze(1) - Z.unsqueeze(0)  # (N, L, D)
    b2_f = max(float(b2), 0.0)
    r0 = math.sqrt(b2_f)
    a0 = math.sqrt(r0)
    e = (diff.double().square().sum(dim=-1) + tv_excess.double().unsqueeze(0)).clamp_min(0.0)
    r = (e + b2_f).clamp_min(1e-24).sqrt()
    a = r.sqrt()
    da = (e / ((r + r0) * (a + a0))) if b2_f > 0.0 else a
    denom = (a * r).clamp_min(1e-12)
    out = xp.zeros_like(Y)
    neg_half_inv_n = -0.5 / float(N)

    def _slope_mu(w: xp.Tensor, d_a: xp.Tensor, t_v: xp.Tensor) -> tuple[float, float]:
        sw = float(_dsum(w).item())
        if sw <= 0.0:
            return 0.0, 0.0
        mu = float(_dsum(w * d_a).item()) / sw
        m2 = float(_dsum(w * d_a.square()).item()) / sw
        mb = float(_dsum(w * t_v).item()) / sw
        mab = float(_dsum(w * d_a * t_v).item()) / sw
        var = max(m2 - mu * mu, 0.0)
        if var <= 1e-10 * max(m2, 1e-24):
            return mu, 0.0
        return mu, (mab - mu * mb) / var

    if comp_pt is None or comp_lm is None:
        w = p_row.double().unsqueeze(1) * q_lm.double().unsqueeze(0)
        mu, slope = _slope_mu(w, da, T.double())
        wp = neg_half_inv_n * q_lm.double().unsqueeze(0) * (T.double() - slope * (da - mu)) / denom
        return (wp.unsqueeze(-1) * diff.double()).sum(dim=1).float()
    for ci in range(int(n_comp)):
        mp = comp_pt == ci
        ml = (comp_lm == ci) & (q_lm > 0.0)
        if not bool(mp.any().item()) or not bool(ml.any().item()):
            continue
        ri = mp.nonzero(as_tuple=False).reshape(-1)
        ci_l = ml.nonzero(as_tuple=False).reshape(-1)
        dac = da.index_select(0, ri).index_select(1, ci_l)
        dnc = denom.index_select(0, ri).index_select(1, ci_l)
        tc = T.index_select(0, ri).index_select(1, ci_l).double()
        qc = q_lm.index_select(0, ci_l).double()
        w = p_row.index_select(0, ri).double().unsqueeze(1) * qc.unsqueeze(0)
        mu, slope = _slope_mu(w, dac, tc)
        wp = neg_half_inv_n * qc.unsqueeze(0) * (tc - slope * (dac - mu)) / dnc
        dc = diff.index_select(0, ri).index_select(1, ci_l).double()
        out.index_copy_(0, ri, (wp.unsqueeze(-1) * dc).sum(dim=1).float())
    return out
