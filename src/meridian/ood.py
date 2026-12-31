"""Reference-calibrated novelty and local projection, shared by both fit sizes."""
from __future__ import annotations
import math
import numpy as np
from . import _arrays as xp

from ._place import FinishedMap
from .primitives import far_norm_threshold



def _inv_hypot1(r: xp.Tensor) -> xp.Tensor:
    """Overflow-safe (1 + r^2)^(-1/2) for r >= 0, returning 0 at +inf."""
    big = r > 1.0
    inv = xp.where(big, 1.0 / r.clamp_min(1.0), xp.ones_like(r))
    u = xp.where(big, inv, r)
    return inv / (1.0 + u.square()).sqrt()


def _shell_weights(dists: xp.Tensor, valid: xp.Tensor | None = None) -> xp.Tensor:
    """Unbiased outer-shell boundary taper: w_j = clamp((d_max - d_j) / (1e-3 * d_max), 0, 1).

    Assigns exact weight 0 to arbitrary tied neighbors on the outer k-th distance shell d_max
    (eliminating 1-ULP tie-shell novelty jumps on regular lattices and quantized data) while
    staying strictly uniform (w_j == 1) across every interior neighbor on continuous clouds.
    Falls back smoothly to uniform weights when all valid neighbors share the same distance.
    """
    if valid is None:
        d_max = dists.max(dim=1, keepdim=True).values
        d_min = dists.min(dim=1, keepdim=True).values
        span = (1e-3 * d_max).clamp_min(1e-12)
        w = ((d_max - dists) / span).clamp_(0.0, 1.0)
        flat = (d_max - d_min) <= (1e-5 * d_max.clamp_min(1e-12))
        w = xp.where(flat, xp.ones_like(w), w)
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    vf = valid.to(dists.dtype)
    d_max = xp.where(valid, dists, xp.full_like(dists, -1.0)).max(dim=1, keepdim=True).values.clamp_min(0.0)
    d_min = xp.where(valid, dists, xp.full_like(dists, float("inf"))).min(dim=1, keepdim=True).values
    span = (1e-3 * d_max).clamp_min(1e-12)
    w = ((d_max - dists) / span).clamp_(0.0, 1.0) * vf
    flat = (d_max - d_min) <= (1e-5 * d_max.clamp_min(1e-12))
    w = xp.where(flat, vf, w)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _robust_scale(v: xp.Tensor) -> tuple[float, float]:
    med = float(xp.median(v).item())
    abs_dev = xp.abs(v - med)
    mad = float((1.4826 * xp.median(abs_dev)).item())
    if mad <= 1e-6:
        nz = abs_dev > 1e-12
        if not bool(nz.any().item()):
            nz = abs_dev > 0.0
        if bool(nz.any().item()):
            mad = float((1.4826 * xp.median(abs_dev[nz])).item())
            if mad <= 1e-6:
                mad = float(v.double().std().item())
    return med, max(mad, 1e-6)


def _safe_log_ratio(num: xp.Tensor, den: xp.Tensor) -> xp.Tensor:
    """Compute log(num / den) without float32 overflow/underflow at extreme scales."""
    ratio = num / den
    return xp.where(
        xp.isfinite(ratio) & (ratio > 0),
        xp.log(ratio),
        xp.log(num) - xp.log(den),
    )


@xp.array_helper
def fit_ood_state(
    ref_knn_idx: xp.Tensor,
    ref_knn_dists: xp.Tensor,
    valid: xp.Tensor | None = None,
) -> dict:
    """Calibrate novelty on the reference's own leave-one-out neighbour distances.

    Novelty measures dimensionless local isolation directly off the existing k-NN graph:

        scale_i     = shell-weighted mean over i's neighbours j of d_j  (local neighbourhood spacing)
        isolation_i = d_i / scale_i                                     (how far i stands from its neighbours)

    with d_i the mean distance from i to its k nearest reference rows. Standardizing
    log(isolation_i) by its reference median and MAD is invariant to arbitrary local density
    or variance differences across reference subpopulations, so queries drawn from a naturally
    spread-out or rare reference cluster are not penalized relative to a tight cluster.

    For the places of new rows the state also holds how many rows have each row among their k nearest (listed), and how far its own k nearest reach (d_far).
    """
    with xp.no_grad():
        if valid is None:
            w_sh = _shell_weights(ref_knn_dists, None)
            d_ref = ref_knn_dists.mean(dim=1).clamp_min(1e-12)
            step = max(1, (1 << 25) // max(ref_knn_idx.shape[1], 1))
            scale = xp.cat(
                [(d_ref[part.long()] * wp).sum(dim=1) for part, wp in zip(ref_knn_idx.split(step), w_sh.split(step))]
            ).clamp_min(1e-12)
            d_far = ref_knn_dists.amax(dim=1)
            listed = xp.bincount(ref_knn_idx.reshape(-1).long(), minlength=len(d_ref))
        else:
            safe_dists = xp.where(valid, ref_knn_dists, xp.zeros_like(ref_knn_dists))
            safe_idx = xp.where(valid, ref_knn_idx.long(), xp.zeros_like(ref_knn_idx, dtype=xp.long))
            w_sh = _shell_weights(safe_dists, valid)
            vf = valid.to(ref_knn_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            raw_mean = (safe_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            fallback = float(xp.median(raw_mean[has]).item()) if has.any() else 1.0
            d_ref = xp.where(has, raw_mean, xp.full_like(raw_mean, fallback)).clamp_min(1e-12)
            raw_scale = (d_ref[safe_idx] * w_sh).sum(dim=1)
            scale = xp.where(has, raw_scale, d_ref).clamp_min(1e-12)
            d_far = safe_dists.amax(dim=1)
            listed = xp.bincount(safe_idx[valid], minlength=len(d_ref))
        log_iso = _safe_log_ratio(d_ref, scale)
        st_i = _robust_scale(log_iso)
        nov_self = (log_iso - st_i[0]) / st_i[1]
        return {
            "d_ref": d_ref.detach().cpu(),
            "d_far": d_far.detach().cpu(),
            "listed": listed.to(xp.float32).cpu(),
            "st_i": st_i,
            "null": nov_self.sort().values.detach().cpu(),
            "spread": _robust_scale(nov_self)[1],
        }


@xp.array_helper
def score_ood(
    q_idx: xp.Tensor,
    q_dists: xp.Tensor,
    ood_dev_state: dict,
    valid: xp.Tensor | None = None,
) -> tuple[xp.Tensor, xp.Tensor]:
    """Continuous novelty and rank-based support in [0, 1]."""
    with xp.no_grad():
        f_max = float(xp.finfo(q_dists.dtype).max)
        if valid is None:
            raw_dq = q_dists.mean(dim=1)
            bad = ~xp.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = xp.nonzero(bad, as_tuple=False).squeeze(1)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = q_dists[bad_ids].double().mean(dim=1).clamp_max(f_max).to(q_dists.dtype)
            d_q = raw_dq.clamp_min(1e-12)
            scale = (ood_dev_state["d_ref"][q_idx] * _shell_weights(q_dists)).sum(dim=1).clamp_min(1e-12)
            k_pow: int | xp.Tensor = q_idx.shape[1]
        else:
            safe_dists = xp.where(valid, q_dists, xp.zeros_like(q_dists))
            safe_idx = xp.where(valid, q_idx.long(), xp.zeros_like(q_idx, dtype=xp.long))
            vf = valid.to(q_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            med_ref = float(xp.median(ood_dev_state["d_ref"]).item())
            raw_dq = (safe_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            bad = ~xp.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = xp.nonzero(bad, as_tuple=False).squeeze(1)
                vb = valid[bad_ids]
                qd64 = xp.where(vb, q_dists[bad_ids].double(), 0.0)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = (qd64.sum(dim=1) / vb.double().sum(dim=1).clamp_min(1.0)).clamp_max(f_max).to(q_dists.dtype)
            d_q = xp.where(has, raw_dq, xp.full_like(raw_dq, med_ref)).clamp_min(1e-12)
            raw_sc = (ood_dev_state["d_ref"][safe_idx] * _shell_weights(safe_dists, valid)).sum(dim=1)
            scale = xp.where(has, raw_sc, xp.full_like(raw_sc, med_ref)).clamp_min(1e-12)
            k_pow = cnt.clamp_min(1.0)
        st_i = ood_dev_state["st_i"]
        log_iso = _safe_log_ratio(d_q, scale)
        novelty = (log_iso - st_i[0]) / st_i[1]
        st_s = ood_dev_state.get("st_s")
        if st_s is not None:
            # Preserve rank calibration against the stored null for pre-0.27.1 checkpoints.
            novelty = (xp.log(scale) - st_s[0]) / st_s[1] + novelty

        # Chance a score larger than k independent reference scores
        # would be at least this surprising. Averaged over a continuous
        # null, the unsupported fraction is 1/(k+1). Use a strict rank
        # for ties: a score equal to every reference is unexceptional.
        null = ood_dev_state["null"]
        denom = null.new_full((), len(null), dtype=xp.float64)
        cdf = xp.searchsorted(null, novelty).double() / denom
        s_in = (1.0 - cdf.pow(k_pow)).to(q_dists.dtype)
        if valid is not None and not bool(has.all()):
            # A precomputed query row with zero edges has no reference neighbors:
            # mark it strictly novel (above the entire reference null) with zero support.
            empty_nov = float(null[-1].item()) + 2.0 * max(float(ood_dev_state["spread"]), 1e-3)
            novelty = xp.where(has, novelty, xp.full_like(novelty, empty_nov))
            s_in = xp.where(has, s_in, xp.zeros_like(s_in))
        return novelty, s_in


def fit_open_space(Y_ref: xp.Tensor, patch: xp.Tensor, n_patch: int, grid: int = 256) -> xp.Tensor:
    """For every reference row, an open-space offset outside the fitted point cloud.

    The fitted map is rasterized; a Euclidean distance transform gives each empty cell its
    clearance from the nearest fitted point. Used as the open-space fallback for strictly
    edgeless precomputed query rows (zero graph neighbors) and preserved for legacy
    checkpoint compatibility.
    """
    if Y_ref.shape[1] != 2:
        from ._nd import fit_open_space_nd
        return fit_open_space_nd(Y_ref, patch, n_patch)
    from scipy.ndimage import distance_transform_edt

    dev = Y_ref.device
    with xp.no_grad():
        cnt = xp.bincount(patch, minlength=n_patch).to(Y_ref.dtype)
        center = xp.zeros(n_patch, 2, device=dev, dtype=Y_ref.dtype).index_add_(0, patch, Y_ref) / cnt.clamp_min(1)[:, None]
        # Median distance of a patch's rows from its center: its footprint on the map.
        dist = (Y_ref - center[patch]).norm(dim=1)
        order = xp.argsort(dist)
        order = order[xp.argsort(patch[order], stable=True)]
        first = xp.cumsum(cnt.long(), 0) - cnt.long()
        mid = (first + (cnt.long() // 2)).clamp_max(len(dist) - 1)
        radius = xp.where(cnt > 0, dist[order][mid], xp.zeros_like(cnt))
        lo = Y_ref.min(dim=0).values
        hi = Y_ref.max(dim=0).values
        span = float((hi - lo).max().clamp_min(1e-6))
        need = 2.0 * radius
        # Raster with room around the map for the largest clearance asked for.
        pad = 0.05 * span + float(need.max()) * 1.5
        cell = (span + 2.0 * pad) / grid
        origin = lo - pad
        ij = ((Y_ref - origin) / cell).long().clamp_(0, grid - 1)
        occ = xp.zeros(grid * grid, dtype=xp.bool, device=dev)
        occ[ij[:, 0] * grid + ij[:, 1]] = True
        clear = distance_transform_edt(~occ.view(grid, grid).cpu().numpy()) * cell
        clear = xp.as_tensor(clear, device=dev, dtype=Y_ref.dtype).reshape(-1)
        axis = (xp.arange(grid, device=dev, dtype=Y_ref.dtype) + 0.5) * cell
        cx = (origin[0] + axis).repeat_interleave(grid)
        cy = (origin[1] + axis).repeat(grid)
        target = center.clone()
        for a in range(0, n_patch, 64):
            b = min(a + 64, n_patch)
            d2 = (cx[None, :] - center[a:b, 0:1]).square() + (cy[None, :] - center[a:b, 1:2]).square()
            d2 = d2.masked_fill(clear[None, :] < need[a:b, None], float("inf"))
            best = d2.argmin(dim=1)
            ok = xp.isfinite(d2.gather(1, best[:, None])).flatten()
            target[a:b] = xp.where(ok[:, None], xp.stack([cx[best], cy[best]], 1), center[a:b])
        return (target - center)[patch]


def _distortion(x, y, state, input_scale, map_scale, *, distances=False):
    """Mass-weighted Bernoulli KL over all landmark correspondences using direct double differences."""
    sx = max(float(input_scale), 1.e-6)
    sy = max(float(map_scale), 1.e-6)

    if xp.native():
        from ._native.products import distortion
        return distortion(x, y, state, sx, sy, from_dist=distances)

    if not y.is_cuda:
        from ._host.locate import distortion
        value = distortion(x, y, state, sx, sy, distances)
        if value is not None:
            return value

    def pairs(a, b):
        if a.numel() == 0:
            return xp.empty((len(a), len(b)), device=a.device, dtype=xp.float64)
        return xp.cdist(a.double(), b.double(), compute_mode="donot_use_mm_for_euclid_dist")

    d = x.double() if distances else pairs(x, state["mac_c"])
    p = (1.0 + (d / sx).square()).reciprocal_()
    q = (1.0 + (pairs(y, state["Z_ref"]) / sy).square()).reciprocal_()
    eps = xp.finfo(y.dtype).eps
    loss = p * xp.log((p + eps) / (q + eps)) + (1.0 - p) * xp.log((1.0 - p + eps) / (1.0 - q + eps))
    mass = state["m_tilde"].double()
    if loss.is_cuda:
        return (loss @ (mass / mass.sum().clamp_min(1.e-12))).to(y.dtype)
    from ._host.ops import det_sum, mm_bt
    w = (mass / det_sum(mass).clamp_min(1.e-12)).unsqueeze(0)
    return mm_bt(loss, w).squeeze(1).to(y.dtype)


@xp.no_grad()
def place_among_landmarks(x: xp.Tensor, idx: xp.Tensor, d: xp.Tensor, dev_state: dict, steps: int,
                          sensitivity: bool = False) -> tuple[xp.Tensor, xp.Tensor | None]:
    """Places of rows whose reference is a set of landmarks, each standing for many rows, and, if asked for, dy/dx (dy/dx)^T.

    Many rows share the same nearest landmarks. A regression of the landmarks' places on their features (kernel-ridge moving least squares around a robust
    mode) keeps them apart.
    """
    from .primitives import calibrate_local_affinities

    dev, k = d.device, idx.shape[1]
    nbr = dev_state["Y_ref"][idx]
    weights = calibrate_local_affinities(d)[2]
    f_dual = dev_state.get("sinkhorn_dual")
    if f_dual is not None and len(f_dual) == len(dev_state["Y_ref"]):
        # Empirical-Bayes damped Sinkhorn marginal scaling (gamma* = CV_0 / (1 + CV_0)):
        # p_{j|q} proportional to K_{qj} * exp(gamma* * f_j), where hubs have f_j < 0.
        exact_hit = (d <= 1e-12).any(dim=1, keepdim=True)
        gamma_s = float(dev_state.get("sinkhorn_gamma", 0.5))
        lv = gamma_s * f_dual[idx].clamp_max(0.0)
        w_adj = weights * xp.exp(lv - lv.amax(dim=1, keepdim=True))
        w_sum = w_adj.sum(dim=1, keepdim=True)
        weights = xp.where(exact_hit | (w_sum <= 1e-12), weights, w_adj / w_sum.clamp_min(1e-12))
    # Compiled OpenMP C++20 CPU fast path (10x+ faster on 220k 3-D megascale,
    # exact T=1/4/8 bit-identity, falls back cleanly on GPU / far_mls / non-f32).
    if (not x.is_cuda and k >= 2 and x.dtype == xp.float32
            and dev_state["X_ref"].dtype == xp.float32 and dev_state["Y_ref"].dtype == xp.float32):
        from . import _host
        if _host.available():
            near_chk = d.min(dim=1).values
            far_norm = far_norm_threshold(x.dtype)
            has_far = bool(((near_chk > far_norm) | (x.abs().amax(dim=1) > far_norm)).any().item())
            if not has_far:
                m_q, d_in = int(x.shape[0]), int(x.shape[1])
                n_r, od = int(dev_state["Y_ref"].shape[0]), int(dev_state["Y_ref"].shape[1])
                out_y = x.new_empty((m_q, od))
                out_g = x.new_empty((m_q, od, od)) if sensitivity else x.new_empty((1,))
                ok_host = _host.run(
                    "place_landmarks",
                    (x.contiguous(), dev_state["X_ref"].contiguous(), dev_state["Y_ref"].contiguous(),
                     idx.long().contiguous(), d.float().contiguous(), weights.float().contiguous(),
                     out_y, out_g),
                    (m_q, n_r, d_in, int(k), od, int(steps), 1 if sensitivity else 0),
                )
                if ok_host:
                    return out_y, (out_g if sensitivity else None)
    r2 = (nbr[:, :, None] - nbr[:, None]).square().sum(3)
    if k > 1:
        r2_max = r2.amax(dim=(1, 2))
        eps_m = float(xp.finfo(r2.dtype).eps)
        r2_loc = r2.median(dim=2).values.clamp_min(1e-24)
        tol = (r2_loc * eps_m).clamp_min(1e-24)[:, :, None]
        distinct_r2 = xp.where(r2 > tol, r2, xp.full_like(r2, float("inf")))
        nn_r2 = distinct_r2.min(dim=2).values
        fin_nn = xp.isfinite(nn_r2)
        cnt_nn = fin_nn.sum(dim=1)
        inv_sum = xp.where(fin_nn, 1.0 / nn_r2.clamp_min(1e-12), xp.zeros_like(nn_r2)).sum(dim=1)
        h2_hm = cnt_nn.clamp_min(1).to(r2.dtype) / inv_sum.clamp_min(1e-12)
        fallback = xp.where(r2_max > 1e-12, r2_max, xp.ones_like(r2_max))
        h2 = xp.where(cnt_nn > 0, h2_hm, fallback).clamp_min(1e-12)
    else:
        h2 = xp.ones(len(idx), device=dev, dtype=r2.dtype)

    # 1. Smooth weighted-KDE mode initialization (no discontinuous nbr[:, 0] anchor)
    kde = (weights[:, None, :].double() / (1.0 + r2.double() / h2.double()[:, None, None])).sum(dim=2)
    j_star = kde.argmax(dim=1)
    y = nbr[xp.arange(len(idx), device=dev), j_star]
    del r2
    # 2. Cauchy-IRLS on raw weights (rejects torn-manifold outliers smoothly across bisectors)
    delta = y[:, None] - nbr
    gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
    for _ in range(steps):
        y = (gc[:, :, None] * nbr).sum(1) / gc.sum(1, keepdim=True).clamp_min(1.e-12)
        delta = y[:, None] - nbr
        gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
    near = d.min(dim=1).values
    y_placed, gram = y, d.new_zeros((len(d), nbr.shape[2], nbr.shape[2]))                  # one neighbour: every query near it takes its place
    # 3. Dual k x k kernel-ridge Moving Least Squares (1st-order local tangent projection)
    # with continuous 1-Lipschitz monotone OOD attenuation alpha_tan = 1 / sqrt(1 + d_min^2 / tr(K)).
    if k >= 2:
        g_sum = gc.sum(dim=1, keepdim=True)
        g = gc / g_sum.clamp_min(1.e-12)
        x_nbr = dev_state["X_ref"][idx]
        x_bar = (g[:, :, None] * x_nbr).sum(dim=1)
        dX = x_nbr - x_bar[:, None]
        dY = nbr - y[:, None]
        sg = g.sqrt()
        Xw = sg[:, :, None] * dX
        Yw = sg[:, :, None] * dY
        K = xp.bmm(Xw, Xw.transpose(1, 2))
        trK = K.diagonal(dim1=1, dim2=2).sum(dim=1)
        lam = (trK / float(k)).clamp_min(1.e-12)
        eye_k = xp.eye(k, device=dev, dtype=K.dtype).unsqueeze(0)
        A_mat = K + lam[:, None, None] * eye_k
        far_norm = far_norm_threshold(x.dtype)
        far_mls = (near > far_norm) | (x.abs().amax(dim=1) > far_norm)
        far_ids = None
        if bool(far_mls.any().item()):
            near_ids = xp.nonzero(~far_mls, as_tuple=False).squeeze(1)
            far_ids = xp.nonzero(far_mls, as_tuple=False).squeeze(1)
            y_placed = y.clone()
            alpha_tan = y.new_empty(len(idx))
            ok_mls = xp.zeros(len(idx), device=dev, dtype=xp.bool)
            if near_ids.numel() > 0:
                rhs_n = xp.bmm(Xw[near_ids], (x[near_ids] - x_bar[near_ids]).unsqueeze(-1))
                coef_n = xp.linalg.solve(A_mat[near_ids], rhs_n)
                dy_n = xp.bmm(Yw[near_ids].transpose(1, 2), coef_n).squeeze(-1)
                at_n = _inv_hypot1(near[near_ids] / trK[near_ids].clamp_min(1.e-12).sqrt())
                ok_n = (trK[near_ids] > 1.e-12) & (g_sum[near_ids].squeeze(1) > 1.e-12)
                bad_n = ok_n & ~xp.isfinite(dy_n).all(dim=1)
                if bool(bad_n.any().item()):
                    far_ids = xp.cat([far_ids, near_ids[bad_n]])
                    keep_n = ~bad_n
                    near_ids = near_ids[keep_n]
                    dy_n, at_n, ok_n = dy_n[keep_n], at_n[keep_n], ok_n[keep_n]
                if near_ids.numel() > 0:
                    alpha_tan[near_ids] = at_n
                    ok_mls[near_ids] = ok_n
                    y_placed[near_ids] = xp.where(ok_n[:, None], y[near_ids] + at_n[:, None] * dy_n, y[near_ids])
        else:
            rhs = xp.bmm(Xw, (x - x_bar).unsqueeze(-1))
            coef = xp.linalg.solve(A_mat, rhs)
            dy = xp.bmm(Yw.transpose(1, 2), coef).squeeze(-1)
            alpha_tan = _inv_hypot1(near / trK.clamp_min(1.e-12).sqrt())
            ok_mls = (trK > 1.e-12) & (g_sum.squeeze(1) > 1.e-12)
            y_placed = xp.where(ok_mls[:, None], y + alpha_tan[:, None] * dy, y)
            bad_post = ok_mls & ~xp.isfinite(dy).all(dim=1)
            if bool(bad_post.any().item()):
                far_ids = xp.nonzero(bad_post, as_tuple=False).squeeze(1)
        if far_ids is not None:
            near_f = near[far_ids].double()
            trK_f = trK[far_ids].double().clamp_min(1.e-12)
            at64_f = _inv_hypot1(near_f / trK_f.sqrt())
            # Attenuate (x - x_bar) before solving only for overflow-risk rows.
            dx_att = (at64_f[:, None] * (x[far_ids].double() - x_bar[far_ids].double())).to(x.dtype)
            rhs_f = xp.bmm(Xw[far_ids], dx_att.unsqueeze(-1))
            coef_f = xp.linalg.solve(A_mat[far_ids], rhs_f)
            dy_f = xp.bmm(Yw[far_ids].transpose(1, 2), coef_f).squeeze(-1)
            ok_f = (trK[far_ids] > 1.e-12) & (g_sum[far_ids].squeeze(1) > 1.e-12) & xp.isfinite(dy_f).all(dim=1)
            alpha_tan[far_ids] = at64_f.to(y.dtype)
            ok_mls[far_ids] = ok_f
            y_placed[far_ids] = xp.where(ok_f[:, None], y[far_ids] + dy_f, y[far_ids])
        if not sensitivity:
            return y_placed, None
        # Exact local Jacobian Gram matrix J J^T = Yw^T A^{-1} K A^{-1} Yw (out_dim x out_dim)
        # without ever materializing a D x D or D x out_dim matrix.
        AY = xp.linalg.solve(A_mat, Yw)
        raw_gram = xp.bmm(AY.transpose(1, 2), xp.bmm(K, AY)) * alpha_tan.square()[:, None, None]
        gram = xp.where(ok_mls[:, None, None], raw_gram, xp.zeros_like(raw_gram))
    return y_placed, gram


def _distortion_from_dist(d_in, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL when input landmark distances are supplied directly."""
    return _distortion(d_in, y, state, input_scale, map_scale, distances=True)


@xp.no_grad()
@xp.array_helper
def place_queries_with_diagnostics(
    X_q: xp.Tensor | None,
    q_idx: xp.Tensor,
    q_dists: xp.Tensor,
    dev_state: dict,
    ood_dev_state: dict,
    med_d_macro: float,
    R0: float,
    n_newton: int = 10,
    compute_ift: bool = False,
    return_diagnostics: bool = True,
    chunk_size: int = 4096,
    q_valid: xp.Tensor | None = None,
    landmarks: bool = False,
) -> dict[str, xp.Tensor]:
    """Project independent queries without changing any reference coordinates.

    Every query is placed by `FinishedMap.place`, or by `place_among_landmarks` if the reference is a set of landmarks,
    in n_newton steps. Precomputed query rows without any neighbour go to an open-space site outside the reference
    cloud. Novelty, in-distribution support, macro distortion and local sensitivity are returned as diagnostics and
    do not change the place.
    """
    if n_newton < 0 or chunk_size < 1:
        raise ValueError("Expected nonnegative n_newton and positive chunk_size")
    n, k = q_idx.shape
    dim = X_q.shape[1] if X_q is not None else 1
    out_dim = dev_state["Y_ref"].shape[1]
    dev = q_dists.device
    is_sp_q = bool(X_q is not None and getattr(X_q, "is_sparse_ref", False))
    x_ref_obj = dev_state.get("X_ref")
    is_sp_ref = bool(x_ref_obj is not None and getattr(x_ref_obj, "is_sparse_ref", False))
    has_features = X_q is not None and x_ref_obj is not None
    landmarks = bool(landmarks and has_features and not is_sp_ref)
    result = {"Y": q_dists.new_empty(n, out_dim)}
    if return_diagnostics:
        for key in ("novelty", "in_dist_support", "distortion_kl"):
            result[key] = q_dists.new_empty(n)
        if compute_ift and has_features:
            result["crowding_anisotropy"] = q_dists.new_empty(n)
            result["jacobian_norm"] = q_dists.new_empty(n)
    if n == 0:
        return result
    finished = dev_state.get("map")
    if finished is None and not landmarks:
        finished = FinishedMap(dev_state.get("X_ref"), dev_state["Y_ref"], ood_dev_state["d_ref"], ood_dev_state["listed"], k)
    # Bound the neighbor feature gathers of landmarks, the pairwise mode kernel and the
    # optional all-landmark comparison independently of the query count.
    chunk_size = min(chunk_size, max(1, (1 << 28) // max(k*dim if landmarks else 0, 2*k*k)))
    if return_diagnostics:
        chunk_size = min(chunk_size, max(1, (1 << 24) // len(dev_state["Z_ref"])))
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        x = (X_q.slice_rows(sl) if is_sp_q else X_q[sl]) if X_q is not None else None
        idx, d = q_idx[sl], q_dists[sl]
        v_sl = q_valid[sl] if q_valid is not None else None
        if x is not None and is_sp_q and is_sp_ref and v_sl is None and x.shape[1] > 0 and d.shape[1] > 0:
            q_norm_np = np.sqrt(np.maximum(x.sq_raw, 0.0))
            tol_np = q_norm_np * math.sqrt(4.0 * (dim + 2) * float(np.finfo(np.float32).eps))
            d_np = d.cpu().numpy()
            cand_np = (d_np > 0.0) & (d_np <= tol_np[:, None]) & np.isfinite(q_norm_np)[:, None]
            if bool(cand_np.any()):
                r_c, c_c = np.nonzero(cand_np)
                ref_ids_np = idx.cpu().numpy()[r_c, c_c]
                hits_np = x_ref_obj.exact_match_mask(x, r_c, ref_ids_np)
                if bool(hits_np.any()):
                    d = d.clone()
                    d[xp.as_tensor(r_c[hits_np], device=dev, dtype=xp.long), xp.as_tensor(c_c[hits_np], device=dev, dtype=xp.long)] = 0.0
        elif x is not None and isinstance(dev_state.get("X_ref"), xp.Tensor) and v_sl is None and x.shape[1] > 0 and d.shape[1] > 0:
            # Guard against float32 ||a||^2 + ||b||^2 - 2 a.b cancellation on exact matches
            # across all k retrieved neighbors (preserves duplicate-row symmetry and catches
            # exact self-matches displaced past column 0 by rounding). Gate by the IEEE-754
            # cancellation bound first so distant neighbors on sparse / zero-column-0 data
            # never gather X_ref, then verify remaining candidates in bounded chunks.
            x_ref = dev_state["X_ref"]
            eps = float(xp.finfo(x.dtype).eps) if x.is_floating_point() else 0.0
            if x_ref.is_floating_point():
                eps = max(eps, float(xp.finfo(x_ref.dtype).eps))
            if d.is_floating_point():
                eps = max(eps, float(xp.finfo(d.dtype).eps))
            scale_sq = 4.0 * (dim + 2) * eps
            from ._list_search import _strict_fp32_matmul
            if x.is_cuda and x.dtype == xp.float32 and not _strict_fp32_matmul(True):
                scale_sq += 4.0 / 1024.0
            x_norm = xp.linalg.vector_norm(x if x.is_floating_point() else x.float(), dim=1)
            tol = x_norm * math.sqrt(scale_sq)
            cand = (d > 0.0) & (d <= tol[:, None]) & xp.isfinite(x_norm)[:, None]
            if bool(cand.any().item()):
                rows, cols = xp.nonzero(cand, as_tuple=True)
                ref_ids = idx[rows, cols]
                pair_chunk = max(1, (1 << 20) // max(dim, 1))
                hits = xp.empty(len(rows), device=dev, dtype=xp.bool)
                for p0 in range(0, len(rows), pair_chunk):
                    p1 = min(p0 + pair_chunk, len(rows))
                    hits[p0:p1] = (x[rows[p0:p1]] == x_ref[ref_ids[p0:p1]]).all(dim=1)
                if bool(hits.any().item()):
                    d = d.clone()
                    d[rows[hits], cols[hits]] = 0.0
        empty_q = (v_sl.sum(dim=1) == 0) if v_sl is not None else None
        d_ok = d if v_sl is None else xp.where(v_sl, d, xp.full_like(d, float("inf")))
        if landmarks:
            y_placed, gram = place_among_landmarks(x, idx, d, dev_state, n_newton, sensitivity=return_diagnostics and compute_ift)
        else:
            y_placed, gram = finished.place(x, idx, d_ok, n_newton, gram=return_diagnostics and compute_ift and has_features)
        near, near_col = d_ok.min(dim=1)
        near = xp.where(xp.isfinite(near), near, xp.zeros_like(near))

        if empty_q is not None and bool(empty_q.any()):
            y_ref = dev_state["Y_ref"]
            y_mean = y_ref.mean(dim=0, keepdim=True)
            sr = dev_state.get("shift_ref")
            if sr is not None:
                open_sites = y_ref + sr
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            else:
                patch = xp.zeros(len(y_ref), device=y_ref.device, dtype=xp.long)
                sr_lazy = fit_open_space(y_ref, patch, 1)
                open_sites = y_ref + sr_lazy
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            y_placed = xp.where(empty_q[:, None], open_pt[None, :].expand_as(y_placed), y_placed)
        result["Y"][sl] = y_placed
        if return_diagnostics:
            result["novelty"][sl], result["in_dist_support"][sl] = score_ood(idx, d, ood_dev_state, valid=v_sl)
            if x is not None and dev_state.get("mac_c") is not None:
                if is_sp_q:
                    mac_np = dev_state["mac_c"].detach().cpu().numpy()
                    d_mac_np = np.sqrt(np.maximum(x.dense_sqdist_slice(0, len(x), mac_np), 0.0))
                    d_mac_t = xp.as_tensor(d_mac_np, device=dev, dtype=result["Y"].dtype)
                    result["distortion_kl"][sl] = _distortion(d_mac_t, result["Y"][sl], dev_state, med_d_macro, R0, distances=True)
                else:
                    result["distortion_kl"][sl] = _distortion(x, result["Y"][sl], dev_state, med_d_macro, R0)
            elif dev_state.get("D_macro") is not None and dev_state.get("macro_assign") is not None:
                # Triangle bound from nearest reference patch to every landmark
                p_near = dev_state["macro_assign"][idx.gather(1, near_col[:, None]).squeeze(1)]
                d_in = dev_state["D_macro"][p_near] + near[:, None]
                if empty_q is not None and bool(empty_q.any()):
                    d_far = xp.full_like(d_in, max(float(med_d_macro), 1.0) * 10.0)
                    d_in = xp.where(empty_q[:, None], d_far, d_in)
                result["distortion_kl"][sl] = _distortion_from_dist(d_in, result["Y"][sl], dev_state, med_d_macro, R0)
            else:
                result["distortion_kl"][sl] = 0.0
            if compute_ift and has_features:
                spectrum = xp.linalg.eigvalsh(gram).clamp_min(1.e-12).sqrt()
                result["jacobian_norm"][sl] = spectrum[:, -1]
                result["crowding_anisotropy"][sl] = xp.log(spectrum[:, -1] / spectrum[:, 0])
    return result
