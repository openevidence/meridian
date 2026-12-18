"""Incremental living-atlas updates (partial_fit) for MERIDIAN."""
from __future__ import annotations

import math
import numpy as np
import torch

from ._metrics import preprocess_fit, preprocess_transform, validate_metric
from .ood import fit_ood_state, fit_open_space, score_ood
from .primitives import (
    build_soft_barycenter_weights,
    calibrate_local_affinities,
    density_tempered_seeding,
    fft_cauchy_repulsion_2d,
    get_device,
    ivf_knn,
    symmetrize_knn_edges,
)


def _assign_to_centroids(X_t: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    dev = X_t.device
    c_norm = (centroids * centroids).sum(dim=1)
    out = torch.empty(len(X_t), device=dev, dtype=torch.long)
    bs = 65536 if dev.type == "cuda" else 8192
    with torch.no_grad():
        for i in range(0, len(X_t), bs):
            xb = X_t[i:i + bs]
            d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
            out[i:i + bs] = d2.argmin(dim=1)
    return out


def _refresh_atlas_auxiliary(model, dev: torch.device) -> None:
    """Refresh macro barycenters (_Z_ref) and open-space moves (_shift_ref) from current _X_ref/_Y_ref."""
    with torch.no_grad():
        X_ref = model._X_ref.to(dev)
        Y_ref = model._Y_ref.to(dev)
        mac_c = model._macro_centroids.to(dev)
        M_macro = len(mac_c)
        macro_assign = _assign_to_centroids(X_ref, mac_c)
        lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_ref, mac_c, k_soft=4)
        out_dim = Y_ref.shape[1]
        Z_num = torch.zeros((M_macro, out_dim), device=dev, dtype=torch.float32)
        k_soft = lm_idx.shape[1]
        idx_flat = lm_idx.reshape(-1)
        w_flat = B_vals.reshape(-1)
        for c in range(out_dim):
            Z_num[:, c].scatter_add_(0, idx_flat, Y_ref[:, c:c + 1].expand(-1, k_soft).reshape(-1) * w_flat)
        Z_final = Z_num / torch.clamp(lm_mass.unsqueeze(1), min=1e-8)
        zn = (Z_final * Z_final).sum(dim=1)
        zd = torch.sqrt(torch.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
        if (zd > 1e-6).any():
            model._R0 = float(torch.median(zd[zd > 1e-6]).item())
        model._Z_ref = Z_final.detach().cpu()
        model._macro_assign_ref = macro_assign.detach().cpu()
        model._shift_ref = None


def _merge_ood_state_append(
    ood_state: dict,
    new_knn_idx: torch.Tensor,
    new_knn_dists: torch.Tensor,
) -> dict:
    """Incrementally extend OOD calibration state for newly appended reference rows."""
    with torch.no_grad():
        d_ref_old = ood_state["d_ref"].to(new_knn_dists.device)
        d_near_old = ood_state["d_near"].to(new_knn_dists.device)
        d_ref_new = new_knn_dists.mean(dim=1).clamp_min(1e-12)
        d_near_new = new_knn_dists.min(dim=1).values
        d_ref_all = torch.cat([d_ref_old, d_ref_new], dim=0)
        d_near_all = torch.cat([d_near_old, d_near_new], dim=0)

        scale_new = d_ref_all[new_knn_idx].mean(dim=1).clamp_min(1e-12)
        st_s, st_i = ood_state["st_s"], ood_state["st_i"]
        nov_new = (torch.log(scale_new) - st_s[0]) / st_s[1] + (torch.log(d_ref_new / scale_new) - st_i[0]) / st_i[1]
        null_all = torch.cat([ood_state["null"].to(new_knn_dists.device), nov_new], dim=0).sort().values
        med = float(torch.median(null_all).item())
        spread = max(float((1.4826 * torch.median(torch.abs(null_all - med))).item()), 1e-6)
        return {
            "d_ref": d_ref_all.detach().cpu(),
            "d_near": d_near_all.detach().cpu(),
            "st_s": st_s,
            "st_i": st_i,
            "null": null_all.detach().cpu(),
            "spread": spread,
        }


def _frozen_reference_relax_new(
    model,
    X_ref_t: torch.Tensor,
    Y_ref_t: torch.Tensor,
    X_new_t: torch.Tensor,
    Y_new_init_t: torch.Tensor,
    ivf_c: torch.Tensor,
    ivf_a_all: torch.Tensor,
    k: int,
    n_probe_eff: int,
    n_epochs: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Relax ONLY Y_new against frozen (X_ref, Y_ref) under MERIDIAN's attraction + PM repulsion.

    Existing reference coordinates Y_ref are strictly read-only (ref_drift == 0.0).
    In-distribution queries stay anchored to their frozen reference neighbors, while
    coherent novel populations pull together via intra-batch k-NN edges and are pushed
    cleanly into open space by the frozen reference's particle-mesh repulsion field.
    """
    dev = X_new_t.device
    N_ref = len(X_ref_t)
    M = len(X_new_t)
    X_all = torch.cat([X_ref_t, X_new_t], dim=0)
    k_eff = min(k, max(1, len(X_all) - 1))

    # Exact k-NN of every new point inside [X_ref, X_new] (excluding self at N_ref + i)
    k_search = min(k_eff + 1, len(X_all))
    nn_idx, nn_d = ivf_knn(
        X_all, ivf_c, ivf_a_all, k=k_search, n_probe=n_probe_eff, exclude_self=False, Q=X_new_t
    )
    self_ids = torch.arange(N_ref, N_ref + M, device=dev)[:, None]
    keep = nn_idx != self_ids
    if k_search > k_eff:
        keep[:, -1] &= ~keep.all(dim=1)
        nn_idx = nn_idx[keep].view(M, k_eff)
        nn_d = nn_d[keep].view(M, k_eff)

    _, sigma_new, p_dir = calibrate_local_affinities(nn_d)

    # Build directed edges from new points (0..M-1) -> all points (0..N_ref+M-1),
    # plus symmetrize new-to-new edges so novel clusters cohere strongly.
    src_local = torch.arange(M, device=dev, dtype=torch.long).unsqueeze(1).expand(M, k_eff).reshape(-1)
    dst_all = nn_idx.reshape(-1)
    w_all = p_dir.reshape(-1)

    is_new_dst = dst_all >= N_ref
    # Symmetrize new-to-new edges via fuzzy union
    if is_new_dst.any():
        src_nn = src_local[is_new_dst]
        dst_nn = dst_all[is_new_dst] - N_ref
        w_nn = w_all[is_new_dst]
        u = torch.minimum(src_nn, dst_nn)
        v = torch.maximum(src_nn, dst_nn)
        keys = u * M + v
        order = torch.argsort(keys)
        ks, us, vs, ws = keys[order], u[order], v[order], w_nn[order]
        same_next = torch.zeros(len(ks), device=dev, dtype=torch.bool)
        if len(ks) > 1:
            same_next[:-1] = ks[:-1] == ks[1:]
        same_prev = torch.zeros_like(same_next)
        if len(ks) > 1:
            same_prev[1:] = same_next[:-1]
        wm = ws.clone()
        dup = torch.nonzero(same_next, as_tuple=False).squeeze(1)
        if dup.numel() > 0:
            w1, w2 = ws[dup], ws[dup + 1]
            wm[dup] = w1 + w2 - w1 * w2
        k_mask = ~same_prev
        u_u, v_u, w_u = us[k_mask], vs[k_mask], wm[k_mask]
        e_src_nn = torch.cat([u_u, v_u], dim=0)
        e_dst_nn = torch.cat([v_u, u_u], dim=0) + N_ref
        e_w_nn = torch.cat([w_u, w_u], dim=0)
    else:
        e_src_nn = torch.empty(0, device=dev, dtype=torch.long)
        e_dst_nn = torch.empty(0, device=dev, dtype=torch.long)
        e_w_nn = torch.empty(0, device=dev, dtype=torch.float32)

    # New-to-frozen edges (symmetric unit weight alongside new-to-new fuzzy union edges)
    is_ref_dst = ~is_new_dst
    e_src = torch.cat([src_local[is_ref_dst], e_src_nn], dim=0)
    e_dst = torch.cat([dst_all[is_ref_dst], e_dst_nn], dim=0)
    e_w = torch.cat([w_all[is_ref_dst], e_w_nn], dim=0)

    if e_src.numel() == 0:
        return Y_new_init_t, nn_idx, nn_d

    with torch.no_grad():
        Y_new = Y_new_init_t.clone()
        N_tot = N_ref + M
        # Match MERIDIAN's per-particle attraction normalization: 4.0 * N / P_sum
        # Here e_w covers only the M new rows (half of a full symmetric graph's average degree per row -> 4.0 * M / sum)
        P_new = float(torch.clamp(e_w.sum(), min=1e-6).item())
        att_norm = 4.0 * float(M) / P_new
        beta_rep = float(getattr(model, "beta_eq_", 0.25))
        R_rms = max(float(torch.sqrt((Y_ref_t * Y_ref_t).sum(dim=1).mean()).item()), 1.0)

        m1 = torch.zeros_like(Y_new)
        v1 = torch.zeros_like(Y_new)
        b1, b2, eps = 0.85, 0.99, 1e-8
        auto_stop = n_epochs is None
        n_steps = int(model.n_epochs // 2) if auto_stop else max(1, int(n_epochs))
        n_steps = max(n_steps, 20) if auto_stop else n_steps
        cohesion_end = n_steps // 4
        Y_comb = torch.empty((N_tot, Y_ref_t.shape[1]), device=dev, dtype=torch.float32)
        Y_comb[:N_ref] = Y_ref_t
        settled = 0

        for epoch in range(1, n_steps + 1):
            prog = (epoch - 1) / max(n_steps - 1, 1)
            # Early cohesion so novel batches cohere before settling under equilibrium forces
            att_mult = 2.0 if epoch <= cohesion_end else 1.0
            lr = 0.0413 * R_rms * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            step_cap = 0.25 * R_rms

            Y_comb[N_ref:] = Y_new
            diff_e = Y_new[e_src] - Y_comb[e_dst]
            r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
            coercive = (1.0 / (1.0 + r2_e)) + (0.01 * torch.rsqrt(1.0 + r2_e))
            f_e = (att_mult * att_norm * e_w.unsqueeze(1) * coercive) * diff_e
            grad_att = torch.zeros_like(Y_new)
            grad_att.index_add_(0, e_src, f_e)

            # Full-map repulsion on [Y_ref_frozen, Y_new]; apply ONLY to Y_new!
            out_dim_r = Y_comb.shape[1]
            if out_dim_r == 2:
                grad_rep_all, _ = fft_cauchy_repulsion_2d(
                    Y_comb, grid_size=model.grid_size, beta_rep=beta_rep,
                    return_grid=False, mass_pt=None, core=model.core, step_size=lr,
                )
            elif out_dim_r == 3:
                from ._nd import fft_cauchy_repulsion_3d
                grad_rep_all, _ = fft_cauchy_repulsion_3d(
                    Y_comb, grid_size=min(int(model.grid_size), 80),
                    beta_rep=beta_rep, return_grid=False, mass_pt=None, core=model.core, step_size=lr,
                )
            else:
                from ._nd import rff_cauchy_repulsion_nd
                grad_rep_all, _ = rff_cauchy_repulsion_nd(
                    Y_comb, beta_rep=beta_rep, mass_pt=None, seed=model.seed, epoch=epoch,
                )
            grad_rep = grad_rep_all[N_ref:] * float(N_tot)

            g_tot = grad_att + grad_rep
            gn = torch.norm(g_tot, dim=1, keepdim=True)
            g_tot = torch.where(gn > 50.0, g_tot * (50.0 / torch.clamp(gn, min=1e-6)), g_tot)
            m1 = b1 * m1 + (1.0 - b1) * g_tot
            v1 = b2 * v1 + (1.0 - b2) * (g_tot * g_tot)
            m_hat = m1 / (1.0 - b1 ** epoch)
            v_hat = v1 / (1.0 - b2 ** epoch)
            step_vec = lr * m_hat / (torch.sqrt(v_hat) + eps)
            snorm = torch.norm(step_vec, dim=1, keepdim=True)
            step_vec = torch.where(snorm > step_cap, step_vec * (step_cap / torch.clamp(snorm, min=1e-6)), step_vec)
            Y_new = Y_new - step_vec
            if auto_stop and epoch > cohesion_end + 8:
                rel_move = float(torch.sqrt((step_vec * step_vec).sum(dim=1).mean()).item()) / R_rms
                if rel_move < 2e-3:
                    settled += 1
                    if settled >= 3:
                        break
                else:
                    settled = 0

    return Y_new, nn_idx, nn_d


def _partial_fit_frozen(model, X_new, *, atlas_size: int, n_update_epochs: int | None = None) -> object:
    """Zero-drift append: existing embedding_[:N_old] stays bit-for-bit unchanged."""
    metric = validate_metric(getattr(model, "metric", "euclidean"))
    dev = get_device(model.device_str)
    X_new_norm = preprocess_transform(X_new, metric, getattr(model, "_x_mean", None), float(getattr(model, "_x_scale", 1.0)))
    M = len(X_new_norm)

    # 1. Initial local-mode projection onto current reference
    diag_out = model.transform_with_diagnostics(X_new, compute_ift=False, return_diagnostics=True)
    Y_new = diag_out["Y"].astype(np.float32, copy=False)
    nov_batch = diag_out["novelty"]

    N_ref_old = len(model._X_ref)
    k = getattr(model, "_k_eff", min(model.n_neighbors, max(1, N_ref_old - 1)))

    cap = max(atlas_size, 4)
    X_ref_old_t = model._X_ref.to(dev)
    Y_ref_old_t = model._Y_ref.to(dev)
    ivf_c = model._ivf_centroids.to(dev)
    n_probe_eff = getattr(model, "_n_probe_eff", model.n_probe)

    # Always relax new points against the frozen reference in chunks <= cap so
    # placement physics is identical both below and above atlas_size (zero cliff).
    Y_new_chunks = []
    nn_idx_last = nn_d_last = None
    for s0 in range(0, M, cap):
        s1 = min(s0 + cap, M)
        X_ch = torch.as_tensor(X_new_norm[s0:s1], device=dev, dtype=torch.float32)
        Y_ch = torch.as_tensor(Y_new[s0:s1], device=dev, dtype=torch.float32)
        a_ch = _assign_to_centroids(X_ch, ivf_c)
        ivf_a_ch = torch.cat([model._ivf_assign.to(dev), a_ch], dim=0)
        Y_rel, nn_idx_last, nn_d_last = _frozen_reference_relax_new(
            model, X_ref_old_t, Y_ref_old_t, X_ch, Y_ch,
            ivf_c, ivf_a_ch, k, n_probe_eff, n_epochs=n_update_epochs,
        )
        Y_new_chunks.append(Y_rel.detach().cpu().numpy().astype(np.float32))
    Y_new = np.concatenate(Y_new_chunks, axis=0)
    model.embedding_ = np.concatenate([model.embedding_, Y_new], axis=0)

    if not getattr(model, "_is_atlas", False) and (N_ref_old + M) <= cap:
        X_new_t = torch.as_tensor(X_new_norm, device=dev, dtype=torch.float32)
        Y_new_relaxed = torch.as_tensor(Y_new, device=dev, dtype=torch.float32)
        new_ivf_a = _assign_to_centroids(X_new_t, ivf_c)
        ivf_a_all = torch.cat([model._ivf_assign.to(dev), new_ivf_a], dim=0)
        _, sigma_new, _ = calibrate_local_affinities(nn_d_last)
        X_ref_all = torch.cat([X_ref_old_t, X_new_t], dim=0)
        Y_ref_all = torch.cat([Y_ref_old_t, Y_new_relaxed], dim=0)
        model._X_ref = X_ref_all.detach().cpu()
        model._Y_ref = Y_ref_all.detach().cpu()
        model._ivf_assign = ivf_a_all.detach().cpu()
        model._ood_state = _merge_ood_state_append(model._ood_state, nn_idx_last, nn_d_last)
        model._n_ref = len(X_ref_all)
        _refresh_atlas_auxiliary(model, dev)
    else:
        # Pure memory-cap step: keep _X_ref <= atlas_size while absorbing relaxed new populations
        model._is_atlas = True
        N_total = len(model.embedding_)
        rng = np.random.default_rng(model.seed + N_total)

        if M > cap:
            sub_idx = np.sort(rng.choice(M, size=cap, replace=False))
            X_new_t = torch.as_tensor(X_new_norm[sub_idx], device=dev, dtype=torch.float32)
            Y_new_t = torch.as_tensor(Y_new[sub_idx], device=dev, dtype=torch.float32)
        else:
            X_new_t = torch.as_tensor(X_new_norm, device=dev, dtype=torch.float32)
            Y_new_t = torch.as_tensor(Y_new, device=dev, dtype=torch.float32)

        if N_ref_old + len(X_new_t) <= cap:
            X_ref_all = torch.cat([model._X_ref.to(dev), X_new_t], dim=0)
            Y_ref_all = torch.cat([model._Y_ref.to(dev), Y_new_t], dim=0)
        else:
            # Joint density-tempered exponential-clock selection (same physics as _choose_atlas):
            # old atlas points and new batch points compete purely by sqrt(cell_population),
            # naturally absorbing sparse/novel regions without arbitrary quota caps.
            X_pool = torch.cat([model._X_ref.to(dev), X_new_t], dim=0)
            Y_pool = torch.cat([model._Y_ref.to(dev), Y_new_t], dim=0)
            cells_pool = _assign_to_centroids(X_pool, model._ivf_centroids.to(dev)).cpu().numpy()
            counts_pool = np.bincount(cells_pool, minlength=len(model._ivf_centroids))
            times = rng.standard_exponential(len(X_pool)) * np.sqrt(np.maximum(counts_pool[cells_pool], 1))
            pick = np.sort(np.argpartition(times, cap - 1)[:cap])
            pick_t = torch.as_tensor(pick, device=dev, dtype=torch.long)
            X_ref_all = X_pool[pick_t]
            Y_ref_all = Y_pool[pick_t]

        ivf_c = model._ivf_centroids.to(dev)
        ivf_a_all = _assign_to_centroids(X_ref_all, ivf_c)
        n_probe_eff = getattr(model, "_n_probe_eff", model.n_probe)
        knn_idx, knn_d = ivf_knn(
            X_ref_all, ivf_c, ivf_a_all, k=k, n_probe=n_probe_eff, exclude_self=True
        )
        _, sigma_all, _ = calibrate_local_affinities(knn_d)
        from ._atlas import fit_routes
        links, routed_idx, routed_d = fit_routes(X_ref_all, ivf_c, ivf_a_all, knn_idx, n_probe_eff)

        model._X_ref = X_ref_all.detach().cpu()
        model._Y_ref = Y_ref_all.detach().cpu()
        model._ivf_assign = ivf_a_all.detach().cpu()
        model._list_links = links.detach().cpu()
        model._ood_state = fit_ood_state(routed_idx, routed_d)
        model._k_eff = int(routed_idx.shape[1])
        model._n_ref = len(X_ref_all)
        _refresh_atlas_auxiliary(model, dev)

    model._dev_cache = None
    return model


def _warm_relax_reference(
    model,
    X_all_raw: np.ndarray,
    Y_init_np: np.ndarray,
    *,
    atlas: bool,
    population_size: int | None,
    n_update_epochs: int | None,
) -> None:
    """Warm-started Phase-B joint relaxation delegating to the unified meridian._run_optimization."""
    from .meridian import _compute_barycenters, _intrinsic_dim_w2d, _run_optimization
    from .primitives import calibrate_hybrid_affinities
    from .geodesic import compute_developable_macro_metric
    from ._macro import macro_target

    metric = validate_metric(getattr(model, "metric", "euclidean"))
    out_dim = int(getattr(model, "n_components", 2))
    dev = get_device(model.device_str)
    is_cuda = dev.type == "cuda"
    X_centered, x_mean, x_scale = preprocess_fit(X_all_raw, metric)
    model._x_mean = x_mean
    model._x_scale = x_scale
    X_t = torch.as_tensor(X_centered, device=dev, dtype=torch.float32)
    N, _ = X_t.shape
    model._n_ref = N
    model._is_atlas = atlas
    k_eff = min(model.n_neighbors, max(1, N - 1))
    k_shell = min(4 * k_eff, max(1, N - 1))
    model._k_eff = k_eff

    if model.n_macro is None:
        M_macro = min(384, max(48, int(round(1.5 * math.sqrt(N)))))
    else:
        M_macro = min(model.n_macro, max(8, N // 16))
    M_macro = min(M_macro, max(4, N // 2))
    M_ivf = min(model.n_ivf, max(4, N // 2))
    probes = max(model.n_probe, math.isqrt(M_ivf)) if not is_cuda else model.n_probe
    n_probe_eff = min(probes, M_ivf)
    model._n_probe_eff = n_probe_eff

    need_ivf = atlas or (not is_cuda)
    if not need_ivf:
        ivf_centroids = None
        ivf_assign = None
        knn_idx, knn_dists = ivf_knn(X_t, None, None, k=k_shell, n_probe=n_probe_eff, exclude_self=True)
    else:
        ivf_centroids, ivf_assign, _ = density_tempered_seeding(
            X_t, n_landmarks=M_ivf, alpha=model.alpha_seed, seed=model.seed, n_lloyd=2
        )
        knn_idx, knn_dists = ivf_knn(
            X_t, ivf_centroids, ivf_assign, k=k_shell, n_probe=n_probe_eff, exclude_self=True
        )
    knn_idx_loc = knn_idx[:, :k_eff].contiguous()
    knn_dists_loc = knn_dists[:, :k_eff].contiguous()
    edge_src, edge_dst, edge_w, _ = calibrate_hybrid_affinities(
        knn_idx, knn_dists, k_local=k_eff, perplexity=float(2 * k_eff), mix=0.5
    )

    d_lb, w_2d = _intrinsic_dim_w2d(knn_dists_loc, n_components=out_dim)
    model.intrinsic_dim_ = float(d_lb)
    model._w_iso = float(w_2d)

    macro_centroids, macro_assign, _ = density_tempered_seeding(
        X_t, n_landmarks=M_macro, alpha=model.alpha_seed, seed=model.seed + 5, n_lloyd=3
    )
    lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_t, macro_centroids, k_soft=4)

    alpha_pt = None
    if model.use_geodesic and out_dim == 2:
        D_macro, alpha_geo, geo_diag = compute_developable_macro_metric(
            macro_centroids, macro_assign, knn_idx_loc, lm_mass, X=X_t
        )
        if alpha_geo > 0.0:
            alpha_pt = (B_vals * geo_diag["alpha_patch"].to(dev)[lm_idx]).sum(dim=1)
    else:
        with torch.no_grad():
            cn = (macro_centroids * macro_centroids).sum(dim=1)
            D_macro = torch.sqrt(torch.clamp(cn.unsqueeze(1) + cn.unsqueeze(0) - 2.0 * (macro_centroids @ macro_centroids.T), min=0.0))
            D_macro.fill_diagonal_(0.0)
        alpha_geo = 0.0
        geo_diag = {"alpha_geo": 0.0, "components": []}
    model.alpha_geo_ = float(alpha_geo)
    model.geodesic_diag_ = geo_diag

    high_dim = (1.0 - w_2d) * (1.0 - alpha_geo)
    finite_macro = torch.isfinite(D_macro)
    off = D_macro[finite_macro & (D_macro > 1e-9)]
    med_d_macro = float(torch.median(off).item()) if off.numel() > 0 else 1.0
    m_tilde = torch.clamp(lm_mass, min=1.0)
    m_tilde = m_tilde / torch.clamp(m_tilde.mean(), min=1e-12)
    comp = float(getattr(model, "compression", 0.0))
    D_init = torch.where(finite_macro, D_macro, torch.full_like(D_macro, med_d_macro))

    with torch.no_grad():
        Y = torch.as_tensor(Y_init_np, device=dev, dtype=torch.float32).clone()
        Y = Y - Y.mean(dim=0, keepdim=True)
        if float(torch.sqrt((Y * Y).sum(dim=1).mean()).item()) < 1e-6:
            gen_cpu = torch.Generator(device="cpu").manual_seed(model.seed + 17)
            Y = torch.randn((N, out_dim), generator=gen_cpu, dtype=torch.float32).to(dev)

        use_global = float(model.gamma_macro) > 0.0 and N >= 8
        lm_pts = None; B_tgt = None; has_patch = False
        W_p = None; Bp_mat = None; inv_m_norm = None
        target_comp = None; W_comp = None
        if use_global:
            L = min(64, N)
            lm_pts = torch.randperm(N, generator=torch.Generator(device="cpu").manual_seed(model.seed + 23))[:L].to(dev)
            T_amb = torch.cdist(X_t, X_t[lm_pts], compute_mode="donot_use_mm_for_euclid_dist")
            if alpha_pt is not None:
                D_m_lm = (D_init[:, lm_idx[lm_pts]] * B_vals[lm_pts].unsqueeze(0)).sum(dim=2)
                T_geo = (B_vals.unsqueeze(2) * D_m_lm[lm_idx]).sum(dim=1)
                T_mat = (1.0 - alpha_pt.unsqueeze(1)) * T_amb + alpha_pt.unsqueeze(1) * T_geo
            else:
                T_mat = T_amb
            flat = T_mat.reshape(-1)
            order = torch.argsort(flat)
            ranks = torch.empty_like(flat)
            ranks[order] = torch.linspace(0.0, 1.0, flat.numel(), device=dev, dtype=torch.float32)
            B_rk = ranks.view(N, L)
            B_raw = torch.sqrt(T_mat + 1e-6)
            B_rk = (B_rk - B_rk.mean()) / B_rk.std().clamp_min(1e-6)
            B_raw = (B_raw - B_raw.mean()) / B_raw.std().clamp_min(1e-6)
            hd_w = (1.0 - w_2d) * (1.0 - alpha_pt.unsqueeze(1)) if alpha_pt is not None else high_dim
            B_tgt = (1.0 - hd_w) * B_raw + hd_w * B_rk
            B_tgt = ((B_tgt - B_tgt.mean()) / B_tgt.std().clamp_min(1e-6)).contiguous()

            m_w = lm_mass / lm_mass.sum().clamp_min(1e-12)
            W_p = (m_w.unsqueeze(1) * m_w.unsqueeze(0)) * (1.0 - torch.eye(M_macro, device=dev, dtype=torch.float32)) * finite_macro.to(torch.float32)
            w_p_sum = W_p.sum()
            has_patch = bool((w_p_sum > 1e-12).item()) and M_macro >= 4
            if has_patch:
                W_p = W_p / w_p_sum
                D_p_safe = torch.where(finite_macro, D_macro, torch.zeros_like(D_macro))
                Bp_lin = torch.sqrt(D_p_safe + 1e-6)
                Bp_log = torch.log1p(torch.sqrt(D_p_safe / max(med_d_macro, 1e-6) + 1e-6))
                mu_l = (W_p * Bp_lin).sum(); sig_l = torch.sqrt((W_p * (Bp_lin - mu_l).square()).sum() + 1e-12)
                mu_g = (W_p * Bp_log).sum(); sig_g = torch.sqrt((W_p * (Bp_log - mu_g).square()).sum() + 1e-12)
                Bp_comb = (1.0 - high_dim) * ((Bp_lin - mu_l) / sig_l) + high_dim * ((Bp_log - mu_g) / sig_g)
                mu_bp = (W_p * Bp_comb).sum()
                sig_bp = torch.sqrt((W_p * (Bp_comb - mu_bp).square()).sum() + 1e-12)
                Bp_mat = (Bp_comb - mu_bp) / sig_bp
                inv_m_norm = (1.0 / lm_mass.clamp_min(1.0)).unsqueeze(1)
                if comp > 0.0:
                    target_comp = macro_target(D_macro, lm_mass, blend=high_dim, exponent=1.0 - comp, n_components=out_dim)
                    W_comp = (m_tilde.unsqueeze(1) * m_tilde.unsqueeze(0)) * finite_macro.to(torch.float32)
                    W_comp.fill_diagonal_(0.0)

        n_steps = max(40, min(160, int(model.n_epochs // 4))) if n_update_epochs is None else max(1, int(n_update_epochs))
        R0 = float(getattr(model, "_R0", model.init_radius))
        Y = _run_optimization(
            Y=Y, N=N, out_dim=out_dim, dev=dev,
            edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
            lm_idx=lm_idx, B_vals=B_vals, lm_mass=lm_mass,
            lm_pts=lm_pts, B_tgt=B_tgt,
            has_patch=has_patch, W_p=W_p, Bp_mat=Bp_mat, inv_m_norm=inv_m_norm,
            comp=comp, target_comp=target_comp, W_comp=W_comp,
            n_total=n_steps, n_early=0, ramp_steps=1.0,
            early_exag=float(model.early_exag), gamma_macro=float(model.gamma_macro),
            grid_size=int(model.grid_size), core=bool(model.core), seed=int(model.seed),
            warm_start=True, self_stop_tol=5e-4,
        )

        if not atlas and N >= 4:
            from ._charts import refine_on_device
            Y = refine_on_device(X_t, Y, k_eff, steps=None, w_iso=None)

        Z_final = _compute_barycenters(Y, lm_idx, B_vals, lm_mass)
        zn = (Z_final * Z_final).sum(dim=1)
        zd = torch.sqrt(torch.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
        R0_final = float(torch.median(zd[zd > 1e-6]).item()) if (zd > 1e-6).any() else R0

    model._list_links = None
    if atlas:
        from ._atlas import fit_routes
        links, knn_idx_loc, knn_dists_loc = fit_routes(X_t, ivf_centroids, ivf_assign, knn_idx_loc, n_probe_eff)
        model._list_links = links.cpu()
    model._ood_state = fit_ood_state(knn_idx_loc, knn_dists_loc)
    model._macro_assign_ref = macro_assign.detach().cpu()
    model._shift_ref = None
    model.beta_eq_ = 1.0
    model.embedding_ = Y.detach().cpu().numpy().astype(np.float32)
    model._X_ref = X_t.detach().cpu()
    model._Y_ref = Y.detach().cpu()
    model._ivf_centroids = None if ivf_centroids is None else ivf_centroids.detach().cpu()
    model._ivf_assign = None if ivf_assign is None else ivf_assign.detach().cpu()
    model._macro_centroids = macro_centroids.detach().cpu()
    model._Z_ref = Z_final.detach().cpu()
    model._m_tilde = m_tilde.detach().cpu()
    model._med_d_macro = med_d_macro
    model._R0 = R0_final
    model._dev_cache = None


def _partial_fit_joint(model, X_new, *, n_update_epochs: int | None, atlas_size: int) -> object:
    """Warm-started joint update: old & new points relax together preserving orientation."""
    metric = validate_metric(getattr(model, "metric", "euclidean"))
    dev = get_device(model.device_str)
    steps = n_update_epochs

    # Place new points first for warm-start coordinates
    Y_old = model.embedding_.copy()
    Y_new_init = model.transform(X_new).astype(np.float32, copy=False)
    N_old = len(Y_old)
    M = len(Y_new_init)

    from scipy import sparse

    # Reconstruct old reference features in raw/metric-consistent space
    if metric == "euclidean":
        x_mean = getattr(model, "_x_mean", None)
        x_scale = float(getattr(model, "_x_scale", 1.0))
        X_old_ref = model._X_ref.numpy().astype(np.float64) * x_scale
        if x_mean is not None:
            X_old_ref = X_old_ref + x_mean[None, :]
        X_new_arr = X_new.toarray().astype(np.float64, copy=False) if sparse.issparse(X_new) else np.asarray(X_new, dtype=np.float64)
    else:
        X_old_ref = model._X_ref.numpy().astype(np.float64)
        X_new_arr = preprocess_transform(X_new, metric, None, 1.0).astype(np.float64)

    if not getattr(model, "_is_atlas", False) and (N_old + M) <= atlas_size and len(X_old_ref) == N_old:
        X_all = np.concatenate([X_old_ref, X_new_arr], axis=0)
        Y_init = np.concatenate([Y_old, Y_new_init], axis=0)
        _warm_relax_reference(model, X_all, Y_init, atlas=False, population_size=len(X_all), n_update_epochs=steps)
        return model

    # Bounded mega-scale joint update: warm-relax merged atlas, smoothly transfer shift to Y_old, project X_new
    cap = max(atlas_size, 4)
    N_total = N_old + M
    rng = np.random.default_rng(model.seed + N_total)
    N_ref_old = len(X_old_ref)
    if N_ref_old + M <= cap:
        keep_idx = np.arange(N_ref_old)
        add_idx = np.arange(M)
    else:
        prop = int(round(cap * float(M) / float(N_total)))
        n_add = min(M, max(prop, min(M, cap // 10)), cap // 2)
        n_keep = min(N_ref_old, cap - n_add)
        keep_idx = np.sort(rng.choice(N_ref_old, size=n_keep, replace=False))
        add_idx = np.sort(rng.choice(M, size=n_add, replace=False))

    Y_ref_old_kept = model._Y_ref.numpy()[keep_idx].copy()
    X_atlas = np.concatenate([X_old_ref[keep_idx], X_new_arr[add_idx]], axis=0)
    Y_atlas_init = np.concatenate([Y_ref_old_kept, Y_new_init[add_idx]], axis=0)

    _warm_relax_reference(model, X_atlas, Y_atlas_init, atlas=True, population_size=N_total, n_update_epochs=steps)

    # Smoothly transfer atlas displacement (Y_ref_new[:n_keep] - Y_ref_old_kept) onto Y_old via k-NN in 2D
    n_keep = len(keep_idx)
    delta_kept = model._Y_ref.numpy()[:n_keep] - Y_ref_old_kept
    # Use a compact sub-grid of up to 4096 anchor points in 2D for smooth O(N_old) warp
    step_sub = max(1, n_keep // 4096)
    anc_y = torch.as_tensor(Y_ref_old_kept[::step_sub], device=dev, dtype=torch.float32)
    anc_d = torch.as_tensor(delta_kept[::step_sub], device=dev, dtype=torch.float32)
    anc_n = (anc_y * anc_y).sum(dim=1)
    k_w = min(8, len(anc_y))
    Y_old_updated = np.empty_like(Y_old)
    with torch.no_grad():
        for start in range(0, N_old, 65536):
            sl = slice(start, min(start + 65536, N_old))
            yq = torch.as_tensor(Y_old[sl], device=dev, dtype=torch.float32)
            d2 = torch.clamp((yq * yq).sum(1, keepdim=True) + anc_n.unsqueeze(0) - 2.0 * (yq @ anc_y.T), min=0.0)
            vals, idx_w = torch.topk(d2, k=k_w, dim=1, largest=False)
            sig = vals[:, -1:].clamp_min(1e-6)
            w = torch.exp(-vals / sig)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            shift = (w[:, :, None] * anc_d[idx_w]).sum(dim=1)
            Y_old_updated[sl] = (yq + shift).cpu().numpy()

    from .megascale import project_atlas
    from ._charts import refine
    Y_new_proj = project_atlas(model, X_new, diagnostics=False)["Y"]
    if M >= 4:
        Y_new_proj = refine(
            X_new, Y_new_proj, model._k_eff, None, dev,
            model._x_mean, model._x_scale, metric=metric, w_iso=None,
        )
        n_add_atlas = len(add_idx)
        if n_add_atlas > 0 and model._Y_ref.shape[0] == n_keep + n_add_atlas:
            y_ref_np = model._Y_ref.numpy().copy()
            y_ref_np[n_keep:] = Y_new_proj[add_idx]
            model._Y_ref = torch.from_numpy(y_ref_np)
    model.embedding_ = np.concatenate([Y_old_updated, Y_new_proj], axis=0)
    model._dev_cache = None
    return model


def partial_fit_meridian(
    model,
    X_new,
    *,
    freeze_reference: bool = True,
    n_update_epochs: int | None = None,
    atlas_size: int = 200_000,
):
    """Incrementally append/update a MERIDIAN atlas with a new batch X_new."""
    from scipy import sparse

    metric = validate_metric(getattr(model, "metric", "euclidean"))
    if metric == "precomputed":
        raise NotImplementedError("partial_fit requires feature coordinates (metric='euclidean', 'cosine', or 'correlation').")

    if hasattr(model, "_ensure_ivf"):
        model._ensure_ivf(force=True)
    if not hasattr(model, "embedding_"):
        return model.fit(X_new)

    if sparse.issparse(X_new):
        if X_new.ndim != 2:
            raise ValueError(f"Expected 2D matrix (M, D), got shape {X_new.shape}")
        if X_new.shape[1] != model._X_ref.shape[1]:
            raise ValueError(f"Expected {model._X_ref.shape[1]} features, got {X_new.shape[1]}")
        if X_new.shape[0] == 0:
            return model
    else:
        X_arr = np.asarray(X_new)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (M, D), got shape {X_arr.shape}")
        if X_arr.shape[1] != model._X_ref.shape[1]:
            raise ValueError(f"Expected {model._X_ref.shape[1]} features, got {X_arr.shape[1]}")
        if len(X_arr) == 0:
            return model

    if freeze_reference:
        return _partial_fit_frozen(model, X_new, atlas_size=atlas_size, n_update_epochs=n_update_epochs)
    return _partial_fit_joint(model, X_new, n_update_epochs=n_update_epochs, atlas_size=atlas_size)
