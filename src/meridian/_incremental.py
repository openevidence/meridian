"""Incremental living-atlas updates (partial_fit) for MERIDIAN."""
from __future__ import annotations

import math
import numpy as np
from . import _arrays as xp

from ._apart import nearest_first
from ._graph_cuda import ListSearch
from ._metrics import preprocess_fit, preprocess_transform, validate_metric
from ._place import FinishedMap
from ._ranks import join
from ._relax import at_rest, relax
from .ood import _safe_log_ratio, _shell_weights, fit_ood_state
from .primitives import (
    robust_quantile_bounds,
    build_soft_barycenter_weights,
    calibrate_local_affinities,
    default_n_macro,
    density_tempered_seeding,
    fft_cauchy_repulsion_2d,
    get_device,
    ivf_knn,
)


def _assign_to_centroids(X_t: xp.Tensor, centroids: xp.Tensor) -> xp.Tensor:
    dev = X_t.device
    c_norm = (centroids * centroids).sum(dim=1)
    out = xp.empty(len(X_t), device=dev, dtype=xp.long)
    bs = 65536 if dev.type == "cuda" else 8192
    with xp.no_grad():
        _mm = None
        if X_t.device.type == "cpu":
            from ._host.ops import mm_bt as _mm
        for i in range(0, len(X_t), bs):
            xb = X_t[i:i + bs]
            if _mm is None:
                d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
            else:
                d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * _mm(xb, centroids)
            out[i:i + bs] = d2.argmin(dim=1)
    return out


def _refresh_atlas_auxiliary(model, dev: xp.device) -> None:
    """Refresh macro barycenters (_Z_ref) and open-space moves (_shift_ref) from current _X_ref/_Y_ref."""
    with xp.no_grad():
        xp.require_backend(dev)
        X_ref = model._X_ref.to(dev)
        Y_ref = model._Y_ref.to(dev)
        mac_c = model._macro_centroids.to(dev)
        M_macro = len(mac_c)
        macro_assign = _assign_to_centroids(X_ref, mac_c)
        lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_ref, mac_c, k_soft=4)
        out_dim = Y_ref.shape[1]
        Z_num = xp.zeros((M_macro, out_dim), device=dev, dtype=xp.float32)
        k_soft = lm_idx.shape[1]
        idx_flat = lm_idx.reshape(-1)
        w_flat = B_vals.reshape(-1)
        for c in range(out_dim):
            Z_num[:, c].scatter_add_(0, idx_flat, Y_ref[:, c:c + 1].expand(-1, k_soft).reshape(-1) * w_flat)
        Z_final = Z_num / xp.clamp(lm_mass.unsqueeze(1), min=1e-8)
        zn = (Z_final * Z_final).sum(dim=1)
        if Z_final.is_cuda:
            zd = xp.sqrt(xp.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
        else:
            from ._host.ops import mm_bt
            zd = xp.sqrt(xp.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * mm_bt(Z_final, Z_final), min=0.0))
        if (zd > 1e-6).any():
            model._R0 = float(xp.median(zd[zd > 1e-6]).item())
        model._Z_ref = Z_final.detach().cpu()
        model._macro_assign_ref = macro_assign.detach().cpu()
        model._shift_ref = None


def _merge_ood_state_append(
    ood_state: dict,
    new_knn_idx: xp.Tensor,
    new_knn_dists: xp.Tensor,
) -> dict:
    """Incrementally extend OOD calibration state for newly appended reference rows."""
    with xp.no_grad():
        dev, idx = new_knn_dists.device, new_knn_idx.long()
        d_ref_new = new_knn_dists.mean(dim=1).clamp_min(1e-12)
        d_ref_all = xp.cat([ood_state["d_ref"].to(dev), d_ref_new], dim=0)
        d_far_all = xp.cat([ood_state["d_far"].to(dev), new_knn_dists.amax(dim=1)], dim=0)
        n_old = len(ood_state["d_ref"])
        # A new row is listed by the new rows that have it among their neighbours, and by those of its own neighbours whose lists reach it
        listed = xp.cat([ood_state["listed"].to(dev), xp.zeros_like(d_ref_new)], dim=0)
        listed += xp.bincount(idx.reshape(-1), minlength=len(listed))
        listed[n_old:] += ((idx < n_old) & (new_knn_dists < d_far_all[idx])).sum(dim=1)

        scale_new = (d_ref_all[idx] * _shell_weights(new_knn_dists)).sum(dim=1).clamp_min(1e-12)
        st_i = ood_state["st_i"]
        nov_new = (_safe_log_ratio(d_ref_new, scale_new) - st_i[0]) / st_i[1]
        st_s = ood_state.get("st_s")
        if st_s is not None:
            nov_new = (xp.log(scale_new) - st_s[0]) / st_s[1] + nov_new
        null_all = xp.cat([ood_state["null"].to(dev), nov_new], dim=0).sort().values
        med = float(xp.median(null_all).item())
        spread = max(float((1.4826 * xp.median(xp.abs(null_all - med))).item()), 1e-6)
        out = {
            "d_ref": d_ref_all.detach().cpu(),
            "d_far": d_far_all.detach().cpu(),
            "listed": listed.detach().cpu(),
            "st_i": st_i,
            "null": null_all.detach().cpu(),
            "spread": spread,
        }
        if st_s is not None:
            out["st_s"] = st_s
        return out


class _FrozenRefField2D:
    """Precomputed 2D Cauchy repulsion potential/force grid for frozen reference points.

    Exploits linear superposition on Y_comb = [Y_ref_frozen, Y_new]:
        F(y_i) = F_ref(y_i) + F_new(y_i),   Z_tot = Z_ref_ref + 2 * Z_new_ref + Z_new_new.
    Precomputes the 2D FFT of Y_ref once (refreshing only if Y_new escapes the padded box),
    avoiding hundreds of redundant full-grid FFTs over static reference points.
    """

    def __init__(self, Y_ref: xp.Tensor, Y_new_init: xp.Tensor, grid_size: int, core: bool):
        self.Y_ref = Y_ref.float().contiguous()
        self.G = int(grid_size)
        self.core = bool(core)
        self.dev = self.Y_ref.device
        self._q_ref_lo, self._q_ref_hi = robust_quantile_bounds(self.Y_ref, q=0.001)
        self._build(Y_new_init)

    def _build(self, Y_new: xp.Tensor) -> None:
        G = self.G
        G2 = 2 * G
        dev = self.dev
        if len(Y_new) > 0:
            qn_lo, qn_hi = robust_quantile_bounds(Y_new.float(), q=0.001)
            y_min = xp.minimum(self._q_ref_lo, qn_lo)
            y_max = xp.maximum(self._q_ref_hi, qn_hi)
        else:
            y_min, y_max = self._q_ref_lo, self._q_ref_hi
        span = xp.clamp(y_max - y_min, min=1e-6)
        pad = 0.20 * span + 1e-2
        origin = y_min - pad
        extent = span + 2.0 * pad
        width = float(extent.max().item())
        h = width / (G - 1)
        inv_h = 1.0 / h

        self.origin, self.corner = origin, tuple(origin.tolist())
        self.h = h
        self.inv_h = inv_h
        top = G - 1.0001

        # Splat frozen Y_ref onto (G, G) with CIC weights (matching primitives.fft_cauchy_repulsion_2d)
        u_r = (self.Y_ref[:, 0] - origin[0]) * inv_h
        v_r = (self.Y_ref[:, 1] - origin[1]) * inv_h
        in_r = (u_r >= 0.0) & (u_r <= top) & (v_r >= 0.0) & (v_r <= top)
        u = xp.clamp(u_r, 0.0, top)
        v = xp.clamp(v_r, 0.0, top)
        ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
        w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
        m_in = in_r.to(xp.float32)
        idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)
        grid_flat = xp.zeros(G * G, device=dev, dtype=xp.float32)
        grid_flat.scatter_add_(0, idx00, w00 * m_in)
        grid_flat.scatter_add_(0, idx10, w10 * m_in)
        grid_flat.scatter_add_(0, idx01, w01 * m_in)
        grid_flat.scatter_add_(0, idx11, w11 * m_in)

        rho_pad = xp.zeros((G2, G2), device=dev, dtype=xp.float32)
        rho_pad[:G, :G] = grid_flat.view(G, G)
        rho_fft = xp.fft.rfft2(rho_pad)

        o = xp.arange(G2, device=dev, dtype=xp.float32)
        offs = xp.where(o < G, o, o - G2) * h
        dx = offs.unsqueeze(1); dy = offs.unsqueeze(0)
        r2 = dx * dx + dy * dy
        K = 1.0 / (1.0 + r2)
        dK = (K / (h * h + r2)) if self.core else (K * K)

        self.Phi_flat = xp.fft.irfft2(rho_fft * xp.fft.rfft2(K), s=(G2, G2))[:G, :G].reshape(-1).contiguous()
        self.Fx_flat = xp.fft.irfft2(rho_fft * xp.fft.rfft2(dx * dK), s=(G2, G2))[:G, :G].reshape(-1).contiguous()
        self.Fy_flat = xp.fft.irfft2(rho_fft * xp.fft.rfft2(dy * dK), s=(G2, G2))[:G, :G].reshape(-1).contiguous()

        phi_r = w00 * self.Phi_flat[idx00] + w10 * self.Phi_flat[idx10] + w01 * self.Phi_flat[idx01] + w11 * self.Phi_flat[idx11]
        h2 = float(h) * float(h)
        fx64 = fx.double(); fy64 = fy.double()
        px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64)
        q_ii = (1.0 - px) * (1.0 - py) + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h2) + (px * py) / (1.0 + 2.0 * h2)
        z_self_ref = float((m_in.double().square() * q_ii).sum().item())
        self.Z_ref_ref = max(float((phi_r.double() * m_in.double()).sum().item()) - z_self_ref, 0.0)
        self._new_box_cache: dict = {}

    def follow(self, Y_new: xp.Tensor) -> None:
        """Lays the mesh anew if new rows, and not only a few stray ones, have left it by more than a quarter of its width."""
        width = self.h * self.G
        left = lambda lo, hi: any(a < c - 0.25 * width or b > c + 1.25 * width for a, b, c in zip(lo.tolist(), hi.tolist(), self.corner))
        if left(Y_new.amin(0), Y_new.amax(0)) and left(*robust_quantile_bounds(Y_new, q=0.001)):
            self._build(Y_new)

    def repulsion_on_new(self, Y_new: xp.Tensor, beta_rep: float, lr: float) -> tuple[xp.Tensor, float]:
        G = self.G
        top = G - 1.0001
        Yn = Y_new.float()
        M = len(Yn)
        u_raw = (Yn[:, 0] - self.origin[0]) * self.inv_h
        v_raw = (Yn[:, 1] - self.origin[1]) * self.inv_h
        need_rebuild = False
        if M > 0:
            lo_bnd = -0.25 * G
            hi_bnd = 1.25 * G
            # Fast O(M) min/max screen avoids sorting quantiles every epoch when all points stay inside the padded box
            if (
                float(u_raw.min().item()) < lo_bnd
                or float(u_raw.max().item()) > hi_bnd
                or float(v_raw.min().item()) < lo_bnd
                or float(v_raw.max().item()) > hi_bnd
            ):
                qn_lo, qn_hi = robust_quantile_bounds(Yn, q=0.001)
                u_lo = float(((qn_lo[0] - self.origin[0]) * self.inv_h).item())
                u_hi = float(((qn_hi[0] - self.origin[0]) * self.inv_h).item())
                v_lo = float(((qn_lo[1] - self.origin[1]) * self.inv_h).item())
                v_hi = float(((qn_hi[1] - self.origin[1]) * self.inv_h).item())
                need_rebuild = (u_lo < lo_bnd or u_hi > hi_bnd or v_lo < lo_bnd or v_hi > hi_bnd)
        if need_rebuild:
            self._build(Yn)
            u_raw = (Yn[:, 0] - self.origin[0]) * self.inv_h
            v_raw = (Yn[:, 1] - self.origin[1]) * self.inv_h
        in_box = (u_raw >= 0.0) & (u_raw <= top) & (v_raw >= 0.0) & (v_raw <= top)
        u = xp.clamp(u_raw, 0.0, top)
        v = xp.clamp(v_raw, 0.0, top)
        ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
        w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
        idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)

        phi_nr = w00 * self.Phi_flat[idx00] + w10 * self.Phi_flat[idx10] + w01 * self.Phi_flat[idx01] + w11 * self.Phi_flat[idx11]
        fx_nr = w00 * self.Fx_flat[idx00] + w10 * self.Fx_flat[idx10] + w01 * self.Fx_flat[idx01] + w11 * self.Fx_flat[idx11]
        fy_nr = w00 * self.Fy_flat[idx00] + w10 * self.Fy_flat[idx10] + w01 * self.Fy_flat[idx01] + w11 * self.Fy_flat[idx11]
        d2_out = ((u_raw - u).square() + (v_raw - v).square()) * (self.h * self.h)
        decay_phi = 1.0 / (1.0 + d2_out)
        decay_grad = decay_phi * xp.sqrt(decay_phi)
        F_nr = xp.stack([fx_nr * decay_grad, fy_nr * decay_grad], dim=1)
        Z_new_ref = float((phi_nr * in_box.to(xp.float32)).sum().item())

        # Exact query-query repulsion: zero-alloc tiled Numba exact on CPU for M <= 4096 (closes #20),
        # exact PyTorch for CUDA M <= 1024, and full-G FFT (with exact CUDA small path) above!
        if M <= 1:
            F_nn = xp.zeros_like(Yn)
            Z_nn = 0.0
        elif (not Yn.is_cuda) and M <= 4096:
            from ._cpu import exact_cauchy_repulsion_2d_cpu
            F_nn, Z_nn = exact_cauchy_repulsion_2d_cpu(Yn, self.h * self.h, self.core)
        elif Yn.is_cuda and M <= 1024:
            diff = Yn.unsqueeze(1) - Yn.unsqueeze(0)
            r2 = (diff * diff).sum(dim=2)
            K = 1.0 / (1.0 + r2)
            K.fill_diagonal_(0.0)
            dK = (K / (self.h * self.h + r2)) if self.core else (K * K)
            F_nn = (dK.unsqueeze(2) * diff).sum(dim=1)
            Z_nn = float(K.sum().item())
        else:
            grad_nn, z_nn = fft_cauchy_repulsion_2d(
                Yn, grid_size=G, beta_rep=1.0, mass_pt=None,
                core=self.core, step_size=lr, box_cache=self._new_box_cache,
            )
            Z_nn = float(z_nn.item()) if isinstance(z_nn, xp.Tensor) else float(z_nn)
            F_nn = grad_nn * (-Z_nn / 4.0)

        Z_tot = max(self.Z_ref_ref + 2.0 * Z_new_ref + Z_nn, 1e-12)
        grad_rep = (-4.0 * float(beta_rep) / Z_tot) * (F_nr + F_nn)
        return grad_rep.to(dtype=Y_new.dtype), Z_tot


def _frozen_reference_relax_new(
    model,
    X_ref_t: xp.Tensor,
    Y_ref_t: xp.Tensor,
    X_new_t: xp.Tensor,
    Y_new_init_t: xp.Tensor,
    ivf_c: xp.Tensor,
    ivf_a_all: xp.Tensor,
    k: int,
    n_probe_eff: int,
    n_epochs: int | None = None,
    neighbors: tuple[xp.Tensor, xp.Tensor] | None = None,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Relax ONLY Y_new against frozen (X_ref, Y_ref) under MERIDIAN's attraction + PM repulsion.

    Existing reference coordinates Y_ref are strictly read-only (ref_drift == 0.0).
    In-distribution queries stay anchored to their frozen reference neighbors and are at
    rest on average, as the map is (`at_rest`), while coherent novel populations pull
    together via intra-batch k-NN edges and are pushed cleanly into open space by the
    frozen reference's particle-mesh repulsion field.
    """
    dev = X_new_t.device
    N_ref = len(Y_ref_t)
    M = len(X_new_t)
    if neighbors is not None:
        nn_idx, nn_d = neighbors
        k_eff = nn_idx.shape[1]
    else:
        X_all = xp.cat([X_ref_t, X_new_t], dim=0)
        k_eff = min(k, max(1, len(X_all) - 1))

        # Exact k-NN of every new point inside [X_ref, X_new] (excluding self at N_ref + i)
        k_search = min(k_eff + 1, len(X_all))
        nn_idx, nn_d = ivf_knn(
            X_all, ivf_c, ivf_a_all, k=k_search, n_probe=n_probe_eff, exclude_self=False, Q=X_new_t
        )
        self_ids = xp.arange(N_ref, N_ref + M, device=dev)[:, None]
        keep = nn_idx != self_ids
        if k_search > k_eff:
            keep[:, -1] &= ~keep.all(dim=1)
            nn_idx = nn_idx[keep].view(M, k_eff)
            nn_d = nn_d[keep].view(M, k_eff)

    _, sigma_new, p_dir = calibrate_local_affinities(nn_d)

    # Build directed edges from new points (0..M-1) -> all points (0..N_ref+M-1),
    # plus symmetrize new-to-new edges so novel clusters cohere strongly.
    src_local = xp.arange(M, device=dev, dtype=xp.long).unsqueeze(1).expand(M, k_eff).reshape(-1)
    dst_all = nn_idx.reshape(-1)
    w_all = p_dir.reshape(-1)

    is_new_dst = dst_all >= N_ref
    # Symmetrize new-to-new edges via fuzzy union
    if is_new_dst.any():
        src_nn = src_local[is_new_dst]
        dst_nn = dst_all[is_new_dst] - N_ref
        w_nn = w_all[is_new_dst]
        u = xp.minimum(src_nn, dst_nn)
        v = xp.maximum(src_nn, dst_nn)
        keys = u * M + v
        order = xp.argsort(keys)
        ks, us, vs, ws = keys[order], u[order], v[order], w_nn[order]
        same_next = xp.zeros(len(ks), device=dev, dtype=xp.bool)
        if len(ks) > 1:
            same_next[:-1] = ks[:-1] == ks[1:]
        same_prev = xp.zeros_like(same_next)
        if len(ks) > 1:
            same_prev[1:] = same_next[:-1]
        wm = ws.clone()
        dup = xp.nonzero(same_next, as_tuple=False).squeeze(1)
        if dup.numel() > 0:
            w1, w2 = ws[dup], ws[dup + 1]
            wm[dup] = w1 + w2 - w1 * w2
        k_mask = ~same_prev
        u_u, v_u, w_u = us[k_mask], vs[k_mask], wm[k_mask]
        e_src_nn = xp.cat([u_u, v_u], dim=0)
        e_dst_nn = xp.cat([v_u, u_u], dim=0) + N_ref
        e_w_nn = xp.cat([w_u, w_u], dim=0)
    else:
        e_src_nn = xp.empty(0, device=dev, dtype=xp.long)
        e_dst_nn = xp.empty(0, device=dev, dtype=xp.long)
        e_w_nn = xp.empty(0, device=dev, dtype=xp.float32)

    # New-to-frozen edges (symmetric unit weight alongside new-to-new fuzzy union edges)
    is_ref_dst = ~is_new_dst
    e_src = xp.cat([src_local[is_ref_dst], e_src_nn], dim=0)
    e_dst = xp.cat([dst_all[is_ref_dst], e_dst_nn], dim=0)
    e_w = xp.cat([w_all[is_ref_dst], e_w_nn], dim=0)

    if e_src.numel() == 0:
        return Y_new_init_t, nn_idx, nn_d

    with xp.no_grad():
        Y_new = Y_new_init_t.clone()
        N_tot = N_ref + M
        # Match MERIDIAN's per-particle attraction normalization: 4.0 * N / P_sum
        # Here e_w covers only the M new rows (half of a full symmetric graph's average degree per row -> 4.0 * M / sum)
        P_new = float(xp.clamp(e_w.sum(), min=1e-6).item())
        att_norm = 4.0 * float(M) / P_new
        beta_rep = float(getattr(model, "beta_eq_", 0.25))
        R_rms = max(float(xp.sqrt((Y_ref_t * Y_ref_t).sum(dim=1).mean()).item()), 1.0)

        m1 = xp.zeros_like(Y_new)
        v1 = xp.zeros_like(Y_new)
        b1, b2, eps = 0.85, 0.99, 1e-8
        auto_stop = n_epochs is None
        n_steps = int(model.n_epochs // 2) if auto_stop else max(1, int(n_epochs))
        n_steps = max(n_steps, 20) if auto_stop else n_steps
        cohesion_end = n_steps // 4
        Y_comb = xp.empty((N_tot, Y_ref_t.shape[1]), device=dev, dtype=xp.float32)
        Y_comb[:N_ref] = Y_ref_t
        settled = 0
        out_dim_r = Y_comb.shape[1]
        frozen_field_2d = None
        if out_dim_r == 2 and (dev.type != "cuda" or M <= 1024 or neighbors is not None):
            if model.grid_size is None:
                g_inc = 1024 if dev.type == "cuda" else (256 if N_tot <= 16384 else 512)
                while neighbors is not None and g_inc < 4096 and g_inc * g_inc < 2 * N_tot:
                    g_inc *= 2                                                           # a map of every row grows with their number
            else:
                g_inc = int(model.grid_size)
            frozen_field_2d = _FrozenRefField2D(Y_ref_t, Y_new, grid_size=g_inc, core=model.core)
            if dev.type == "cuda":                                                       # the same steps as below, an epoch per call of one kernel
                return at_rest(Y_new, relax(
                    Y_ref_t, Y_new, frozen_field_2d, e_src, e_dst, e_w, pull=att_norm, push=-4.0 * beta_rep * N_tot, tail=0.01, steps=n_steps, together=cohesion_end,
                    settles=auto_stop, rate=lambda epoch: 0.0413 * R_rms * (0.04 + 0.48 * (1.0 + math.cos(math.pi * (epoch - 1) / max(n_steps - 1, 1)))),
                    cap=0.25 * R_rms, b1=b1, b2=b2, still=5e-4 * R_rms,
                ).to(Y_new.dtype), nn_idx, N_ref), nn_idx, nn_d

        for epoch in range(1, n_steps + 1):
            prog = (epoch - 1) / max(n_steps - 1, 1)
            # Early cohesion so novel batches cohere before settling under equilibrium forces
            att_mult = 2.0 if epoch <= cohesion_end else 1.0
            lr = 0.0413 * R_rms * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            step_cap = 0.25 * R_rms

            Y_comb[N_ref:] = Y_new
            diff_e = Y_new[e_src] - Y_comb[e_dst]
            r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
            coercive = (1.0 / (1.0 + r2_e)) + (0.01 * xp.rsqrt(1.0 + r2_e))
            f_e = (att_mult * att_norm * e_w.unsqueeze(1) * coercive) * diff_e
            grad_att = xp.zeros_like(Y_new)
            grad_att.index_add_(0, e_src, f_e)

            # Full-map repulsion on [Y_ref_frozen, Y_new]; apply ONLY to Y_new!
            if frozen_field_2d is not None:
                grad_rep_new, _ = frozen_field_2d.repulsion_on_new(Y_new, beta_rep=beta_rep, lr=lr)
                grad_rep = grad_rep_new * float(N_tot)
            elif out_dim_r == 2:
                g_inc = (1024 if Y_comb.is_cuda else (256 if N_tot <= 16384 else 512)) if model.grid_size is None else int(model.grid_size)
                grad_rep_all, _ = fft_cauchy_repulsion_2d(
                    Y_comb, grid_size=g_inc, beta_rep=beta_rep,
                    mass_pt=None, core=model.core, step_size=lr,
                )
                grad_rep = grad_rep_all[N_ref:] * float(N_tot)
            elif out_dim_r == 3:
                from ._nd import fft_cauchy_repulsion_3d
                g_inc3 = min(1024 if model.grid_size is None else int(model.grid_size), 80)
                grad_rep_all, _ = fft_cauchy_repulsion_3d(
                    Y_comb, grid_size=g_inc3,
                    beta_rep=beta_rep, mass_pt=None, core=model.core, step_size=lr,
                )
                grad_rep = grad_rep_all[N_ref:] * float(N_tot)
            else:
                from ._nd import rff_cauchy_repulsion_nd
                grad_rep_all, _ = rff_cauchy_repulsion_nd(
                    Y_comb, beta_rep=beta_rep, mass_pt=None, seed=model.seed, epoch=epoch,
                )
                grad_rep = grad_rep_all[N_ref:] * float(N_tot)

            g_tot = grad_att + grad_rep
            gn = xp.norm(g_tot, dim=1, keepdim=True)
            g_tot = xp.where(gn > 50.0, g_tot * (50.0 / xp.clamp(gn, min=1e-6)), g_tot)
            m1 = b1 * m1 + (1.0 - b1) * g_tot
            v1 = b2 * v1 + (1.0 - b2) * (g_tot * g_tot)
            m_hat = m1 / (1.0 - b1 ** epoch)
            v_hat = v1 / (1.0 - b2 ** epoch)
            step_vec = lr * m_hat / (xp.sqrt(v_hat) + eps)
            snorm = xp.norm(step_vec, dim=1, keepdim=True)
            step_vec = xp.where(snorm > step_cap, step_vec * (step_cap / xp.clamp(snorm, min=1e-6)), step_vec)
            Y_new = Y_new - step_vec
            if auto_stop and epoch > cohesion_end + 8:
                rel_move = float(xp.sqrt((step_vec * step_vec).sum(dim=1).mean()).item()) / R_rms
                if rel_move < 5e-4:
                    settled += 1
                    if settled >= 3:
                        break
                else:
                    settled = 0

    return at_rest(Y_new_init_t, Y_new, nn_idx, N_ref), nn_idx, nn_d


def _nearest_in_batch(x: xp.Tensor, centers: xp.Tensor, lists: xp.Tensor, k: int, probes: int) -> xp.Tensor:
    """The k nearest rows of every row of a batch within it, found in the same way as its nearest fitted rows: by exact distances to the rows of as many inverted lists.

    In noise the lists miss some of the fitted neighbours; if none of the new ones were missed, every row of the batch would have too many of these and look like one of a
    new kind. Distances from products of single precision would not tell rows apart that differ only in their last digits.
    """
    order = lists.argsort(stable=True)
    ids = order[ListSearch(x[order], lists[order], centers, probes)(x, k + 1)[0]]
    other = ids != xp.arange(len(x), device=x.device)[:, None]
    other[:, -1] &= ~other.all(1)                                                         # of more than k copies a row need not find itself
    return ids[other].view(len(x), k)


@xp.no_grad()
def _append_every_row(model, X_new, *, step: int, n_update_epochs: int | None) -> object:
    """Zero-drift append to a reference that holds every row: new rows are placed, relaxed against the frozen map, and all kept, `step` at a time."""
    import warnings
    metric = validate_metric(getattr(model, "metric", "euclidean"))
    X_new = X_new.tocsr() if hasattr(X_new, "tocsr") else np.asarray(X_new)
    X_norm = preprocess_transform(X_new, metric, getattr(model, "_x_mean", None), float(getattr(model, "_x_scale", 1.0)))
    k = model._k_eff

    def _run_chunk(x_chunk_np: np.ndarray, y_init_np: np.ndarray, run_dev: xp.device):
        xp.require_backend(run_dev)
        centers = model._ivf_centroids.to(run_dev)
        x = xp.as_tensor(x_chunk_np, device=run_dev, dtype=xp.float32)
        y = xp.as_tensor(y_init_np, device=run_dev, dtype=xp.float32)
        st = model._get_dev_state(run_dev)
        lists = _assign_to_centroids(x, centers)
        n_ref = len(st["Y_ref"])
        known = min(4 * k, n_ref)                                                         # the last step works on neighbourhoods of up to 4 k rows
        near, _ = st["row_search"](x, known)
        among = _nearest_in_batch(x, centers, lists, min(4 * k, len(x) - 1), model._n_probe_eff)
        # New rows count from n_ref on. Where both are equally near, fitted rows come before new ones: however many copies of a fitted row arrive at once, each has the original
        near, far = nearest_first(x, st["X_ref"], xp.cat([near.long(), among.long() + n_ref], 1), known)
        among = among[:, :k].contiguous()
        idx, d = near[:, :k].contiguous(), far[:, :k].contiguous()
        y, idx, d = _frozen_reference_relax_new(
            model, None, st["Y_ref"], x, y, None, None, k, 0, n_epochs=n_update_epochs, neighbors=(idx, d),
        )
        # Now that rows of a new kind have found their own room, every new row takes the place that transform() would give it among all others
        ood = _merge_ood_state_append(st["ood_state"], idx, d)
        joint = FinishedMap(st["X_ref"], xp.cat([st["Y_ref"], y.float()]), ood["d_ref"].to(run_dev), ood["listed"].to(run_dev), k)
        y = joint.place(x, idx, d, 10, batch=True)[0]
        if y.shape[1] == 2:
            y = join(st["Y_ref"].float(), y, near, among, k, model.n_epochs if n_update_epochs is None else n_update_epochs, joint.copied)
        return x.cpu(), y.cpu(), ood, lists.cpu()

    for a in range(0, len(X_norm), step):
        x_slice_np = X_norm[a:a + step]
        y_init_np = model.transform(X_new[a:a + step])
        dev = model._query_device(n_queries=len(x_slice_np))
        try:
            x_cpu, y, ood, lists = _run_chunk(x_slice_np, y_init_np, dev)
        except Exception as exc:
            if not xp.allocation_error(exc) or dev.type != "cuda":
                raise
            model._dev_cache = None
            xp.cuda.empty_cache()
            warnings.warn(
                "GPU ran out of memory while appending new rows to the every-row reference; "
                "retrying chunk on the CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            dev = xp.device("cpu")
            x_cpu, y, ood, lists = _run_chunk(x_slice_np, y_init_np, dev)
        lists = xp.cat([model._ivf_assign.long(), lists])
        order = lists.argsort(stable=True)                                                # the reference stays in the order of its lists
        n_ref = len(model._Y_ref)
        at = xp.empty_like(order)
        at[order] = xp.arange(len(order))
        model.__dict__.update(dict(                                                       # all at once, so that a failure leaves the model as it was
            _X_ref=xp.cat([model._X_ref, x_cpu])[order],
            _Y_ref=xp.cat([model._Y_ref, y])[order],
            _ivf_assign=lists[order].to(xp.int32),
            _row_ref=at[xp.cat([model._row_ref.long(), xp.arange(n_ref, n_ref + len(y))])].to(xp.int32),
            _ref_ht_weights=np.concatenate([np.asarray(model._ref_ht_weights), np.ones(len(y))])[order.numpy()],
            _ood_state={**ood, **{name: ood[name][order] for name in ("d_ref", "d_far", "listed")}},
            embedding_=np.concatenate([model.embedding_, y.numpy()], axis=0),
            _n_ref=len(order), _dev_cache=None,
        ))
    aux_dev = model._query_device()
    try:
        _refresh_atlas_auxiliary(model, aux_dev)
    except Exception as exc:
        if not xp.allocation_error(exc) or aux_dev.type != "cuda":
            raise
        model._dev_cache = None
        xp.cuda.empty_cache()
        warnings.warn(
            "GPU ran out of memory while refreshing every-row auxiliary state; retrying on the CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        _refresh_atlas_auxiliary(model, xp.device("cpu"))
    return model


def _partial_fit_frozen(model, X_new, *, atlas_size: int, n_update_epochs: int | None = None) -> object:
    """Zero-drift append: existing embedding_[:N_old] stays bit-for-bit unchanged."""
    if getattr(model, "_every_row", False):
        return _append_every_row(model, X_new, step=max(model.atlas_size, 4), n_update_epochs=n_update_epochs)
    sp_ref = getattr(model, "_X_ref_sparse", None)
    if sp_ref is not None:
        from scipy import sparse as _sp
        from ._sparse_knn import SparseNormalizedCSR, sparse_density_tempered_seeding, sparse_knn
        xp.require_backend(xp.device("cpu"))
        diag_out = model.transform_with_diagnostics(X_new, compute_ift=False, return_diagnostics=True)
        Y_new = diag_out["Y"].astype(np.float32, copy=False)
        M = len(Y_new)
        model.embedding_ = np.concatenate([model.embedding_, Y_new], axis=0)
        q_sp = SparseNormalizedCSR.from_query(X_new, sp_ref)
        cap = max(int(atlas_size), 4)
        stacked_raw = _sp.vstack([sp_ref.raw_csr_for_stack(), q_sp.raw_csr_for_stack()], format="csr")
        Y_all = xp.cat([model._Y_ref.cpu(), xp.as_tensor(Y_new, dtype=xp.float32)], dim=0)
        new_sp = SparseNormalizedCSR.from_csr(
            stacked_raw, sp_ref.metric, sp_ref.x_mean, sp_ref.x_scale,
            keep_raw=True, active_cols=sp_ref.active_cols, infer_active=False,
        )
        if len(new_sp) > cap:
            from .megascale import select_rare_preserving_pool_indices
            model._is_atlas = True
            rng = np.random.default_rng(model.seed + len(model.embedding_))
            ivf_c = model._ivf_centroids
            if ivf_c is None:
                m_cb = min(model.n_ivf, max(4, len(new_sp) // 2))
                ivf_c, _, _ = sparse_density_tempered_seeding(new_sp, n_landmarks=m_cb, alpha=model.alpha_seed, seed=model.seed, n_lloyd=1)
                model._ivf_centroids = ivf_c.cpu()
            keep_idx, _, _ = select_rare_preserving_pool_indices(new_sp, ivf_c, cap, rng)
            new_sp = new_sp.select(keep_idx)
            Y_all = Y_all[xp.as_tensor(keep_idx, dtype=xp.long)]
        model._X_ref_sparse = new_sp
        model._X_ref = None
        model._Y_ref = Y_all.cpu()
        model._n_ref = len(new_sp)
        if model._ivf_centroids is not None:
            C_np = model._ivf_centroids.cpu().numpy()
            a_all = np.empty(len(new_sp), dtype=np.int64)
            step = max(256, min(4096, (1 << 23) // max(len(C_np), 1)))
            c_cache = new_sp.prepare_centroid_cache(C_np)
            for a0 in range(0, len(new_sp), step):
                b0 = min(a0 + step, len(new_sp))
                a_all[a0:b0] = np.argmin(new_sp.dense_sqdist_slice(a0, b0, C_np, cache=c_cache), axis=1)
            model._ivf_assign = xp.as_tensor(a_all, dtype=xp.long).cpu()
        if getattr(model, "_macro_centroids", None) is not None:
            MC_np = model._macro_centroids.cpu().numpy()
            ma_all = np.empty(len(new_sp), dtype=np.int64)
            step = max(256, min(4096, (1 << 23) // max(len(MC_np), 1)))
            mc_cache = new_sp.prepare_centroid_cache(MC_np)
            for a0 in range(0, len(new_sp), step):
                b0 = min(a0 + step, len(new_sp))
                ma_all[a0:b0] = np.argmin(new_sp.dense_sqdist_slice(a0, b0, MC_np, cache=mc_cache), axis=1)
            model._macro_assign_ref = xp.as_tensor(ma_all, dtype=xp.long).cpu()
        k = getattr(model, "_k_eff", min(model.n_neighbors, max(1, len(new_sp) - 1)))
        k_idx, k_d = sparse_knn(
            new_sp, new_sp, k=k, ivf_centroids=model._ivf_centroids, ivf_assign=model._ivf_assign,
            n_probe=getattr(model, "_n_probe_eff", model.n_probe), exclude_self=True,
        )
        model._ood_state = fit_ood_state(k_idx, k_d)
        model.__dict__.pop("_conformal_cal_novelty_", None)
        model._dev_cache = None
        return model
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
        X_ch = xp.as_tensor(X_new_norm[s0:s1], device=dev, dtype=xp.float32)
        Y_ch = xp.as_tensor(Y_new[s0:s1], device=dev, dtype=xp.float32)
        a_ch = _assign_to_centroids(X_ch, ivf_c)
        ivf_a_ch = xp.cat([model._ivf_assign.to(dev), a_ch], dim=0)
        Y_rel, nn_idx_last, nn_d_last = _frozen_reference_relax_new(
            model, X_ref_old_t, Y_ref_old_t, X_ch, Y_ch,
            ivf_c, ivf_a_ch, k, n_probe_eff, n_epochs=n_update_epochs,
        )
        Y_new_chunks.append(Y_rel.detach().cpu().numpy().astype(np.float32))
    Y_new = np.concatenate(Y_new_chunks, axis=0)
    model.embedding_ = np.concatenate([model.embedding_, Y_new], axis=0)

    if not getattr(model, "_is_atlas", False) and (N_ref_old + M) <= cap:
        X_new_t = xp.as_tensor(X_new_norm, device=dev, dtype=xp.float32)
        Y_new_relaxed = xp.as_tensor(Y_new, device=dev, dtype=xp.float32)
        new_ivf_a = _assign_to_centroids(X_new_t, ivf_c)
        ivf_a_all = xp.cat([model._ivf_assign.to(dev), new_ivf_a], dim=0)
        _, sigma_new, _ = calibrate_local_affinities(nn_d_last)
        X_ref_all = xp.cat([X_ref_old_t, X_new_t], dim=0)
        Y_ref_all = xp.cat([Y_ref_old_t, Y_new_relaxed], dim=0)
        model._X_ref = X_ref_all.detach().cpu()
        model._Y_ref = Y_ref_all.detach().cpu()
        model._ivf_assign = ivf_a_all.detach().cpu()
        model._ood_state = _merge_ood_state_append(model._ood_state, nn_idx_last, nn_d_last)
        w_old_f = getattr(model, "_ref_ht_weights", None)
        n_old_pop = len(model.embedding_) - M
        if w_old_f is None or len(w_old_f) != N_ref_old:
            w_old_f = np.full(N_ref_old, float(n_old_pop) / max(N_ref_old, 1), dtype=np.float64)
        else:
            w_old_f = np.asarray(w_old_f, dtype=np.float64)
        model._ref_ht_weights = np.concatenate([w_old_f, np.ones(M, dtype=np.float64)])
        model._n_ref = len(X_ref_all)
        _refresh_atlas_auxiliary(model, dev)
    else:
        # Pure memory-cap step: keep _X_ref <= atlas_size while absorbing relaxed new populations
        model._is_atlas = True
        N_total = len(model.embedding_)
        rng = np.random.default_rng(model.seed + N_total)

        from .megascale import select_rare_preserving_pool_indices
        X_new_full_t = xp.as_tensor(X_new_norm, device=dev, dtype=xp.float32)
        Y_new_full_t = xp.as_tensor(Y_new, device=dev, dtype=xp.float32)

        w_old_f = getattr(model, "_ref_ht_weights", None)
        n_old_pop = N_total - M
        if w_old_f is None or len(w_old_f) != N_ref_old:
            w_old_f = np.full(N_ref_old, float(n_old_pop) / max(N_ref_old, 1), dtype=np.float64)
        else:
            w_old_f = np.asarray(w_old_f, dtype=np.float64)
        w_new_full = np.ones(M, dtype=np.float64)

        # Evaluate ALL M incoming rows directly alongside the reference (ZERO blind rng.choice pre-truncation!)
        X_pool = xp.cat([model._X_ref.to(dev), X_new_full_t], dim=0)
        Y_pool = xp.cat([model._Y_ref.to(dev), Y_new_full_t], dim=0)
        w_pool = np.concatenate([w_old_f, w_new_full])
        if len(X_pool) <= cap:
            X_ref_all = X_pool
            Y_ref_all = Y_pool
            w_ref_new = w_pool
        else:
            pick, cells_pool, n_cells = select_rare_preserving_pool_indices(
                X_pool, model._ivf_centroids.to(dev), cap, rng
            )
            pick_t = xp.as_tensor(pick, device=dev, dtype=xp.long)
            X_ref_all = X_pool[pick_t]
            Y_ref_all = Y_pool[pick_t]
            cell_mass = np.bincount(cells_pool, weights=w_pool, minlength=n_cells)
            pick_cells = cells_pool[pick]
            pick_counts = np.bincount(pick_cells, minlength=n_cells)
            w_ref_new = cell_mass[pick_cells] / np.maximum(pick_counts[pick_cells], 1).astype(np.float64)
            w_sum_f = float(w_ref_new.sum())
            if w_sum_f > 1e-12:
                w_ref_new = w_ref_new * (float(w_pool.sum()) / w_sum_f)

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
        model._sinkhorn_dual = None
        model._sinkhorn_gamma = 0.0
        model._ood_state = fit_ood_state(routed_idx, routed_d)
        model._ref_ht_weights = w_ref_new
        model._k_eff = int(routed_idx.shape[1])
        model._n_ref = len(X_ref_all)
        _refresh_atlas_auxiliary(model, dev)

    model._dev_cache = None
    return model


def _waterfill_ht_sample(
    w_cat: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    *,
    score: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-constant Horvitz-Thompson water-filling PPS reservoir sample.

    Solves sum_i min(1, c * s_i) == cap in closed form O(K log K) on inclusion scores
    ``s_i`` (defaulting to population weights ``w_i``), draws an exact size-``cap``
    systematic PPS sample with pi_i = min(1, c * s_i), and returns
    ``(selected_indices, ht_weights)`` with ht_weights = w_i / pi_i so
    E[sum_{i in S} ht_w_i f(x_i)] == sum_{i=1}^K w_i f(x_i) exactly.
    """
    w_arr = np.asarray(w_cat, dtype=np.float64)
    if w_arr.ndim != 1:
        raise ValueError(f"Expected 1-D weight vector, got shape {w_arr.shape}")
    if int(cap) < 0:
        raise ValueError(f"Expected non-negative cap, got {cap}")
    if w_arr.size > 0 and (not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0)):
        raise ValueError("Weights must be finite and non-negative")
    if score is not None:
        s_arr = np.asarray(score, dtype=np.float64)
        if s_arr.ndim != 1 or s_arr.size != w_arr.size:
            raise ValueError(f"Expected 1-D score vector of length {w_arr.size}, got shape {s_arr.shape}")
        if s_arr.size > 0 and (not np.all(np.isfinite(s_arr)) or np.any(s_arr < 0.0)):
            raise ValueError("Scores must be finite and non-negative")
    else:
        s_arr = w_arr
    k_n = int(w_arr.size)
    cap_eff = min(int(cap), k_n)
    if k_n == 0 or cap_eff == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    w_pos = np.maximum(w_arr, 1e-12)
    if cap_eff == k_n:
        return np.arange(k_n, dtype=np.int64), w_pos.copy()
    s_pos = np.maximum(s_arr, 1e-12)
    ord_i = np.argsort(s_pos, kind="mergesort")
    ss = s_pos[ord_i]
    cs = np.cumsum(ss)
    c_sol = float(cap_eff) / float(cs[-1])
    for j in range(k_n - 1, -1, -1):
        rem_cap = float(cap_eff) - float(k_n - 1 - j)
        if rem_cap <= 0.0:
            continue
        c_try = rem_cap / float(cs[j])
        if c_try * ss[j] <= 1.0 + 1e-12 and (j == k_n - 1 or c_try * ss[j + 1] >= 1.0 - 1e-12):
            c_sol = c_try
            break
    pi = np.minimum(1.0, c_sol * s_pos)
    perm = rng.permutation(k_n)
    cum = np.cumsum(pi[perm])
    # Exact endpoint scaling eliminates any floating-point tie-block collision at u0 -> 1
    cum = cum * (float(cap_eff) / float(cum[-1]))
    u0 = float(rng.random())
    targets = u0 + np.arange(cap_eff, dtype=np.float64)
    picks = np.searchsorted(cum, targets, side="right").clip(0, k_n - 1)
    # Guarantee strict uniqueness under extreme rounding edge cases
    for idx_p in range(1, cap_eff):
        if picks[idx_p] <= picks[idx_p - 1]:
            picks[idx_p] = min(k_n - 1, picks[idx_p - 1] + 1)
    for idx_p in range(cap_eff - 2, -1, -1):
        if picks[idx_p] >= picks[idx_p + 1]:
            picks[idx_p] = picks[idx_p + 1] - 1
    sel = np.sort(perm[picks])
    ht_w = w_pos[sel] / np.maximum(pi[sel], 1e-12)
    return sel, ht_w



def _sample_stratum_dt(
    X_raw: np.ndarray,
    w_arr: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    dev: xp.device,
    metric: str,
    alpha_seed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Density-tempered water-filling Horvitz-Thompson sample within one stratum."""
    k_n = int(len(w_arr))
    b = min(max(int(budget), 0), k_n)
    if b == 0 or k_n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if b >= k_n:
        return np.arange(k_n, dtype=np.int64), np.asarray(w_arr, dtype=np.float64).copy()
    with xp.no_grad():
        if metric == "euclidean":
            X_pre, _, _ = preprocess_fit(X_raw, metric)
        else:
            X_pre = np.asarray(X_raw, dtype=np.float32)
        X_t = xp.as_tensor(X_pre, device=dev, dtype=xp.float32)
        del X_pre
        n_cells = max(1, min(k_n, max(4, k_n // 2), max(8, min(2048, math.isqrt(min(k_n, 1_500_000))))))
        cb_centroids, assign_t, _ = density_tempered_seeding(
            X_t, n_landmarks=n_cells, alpha=float(alpha_seed),
            seed=int(rng.integers(0, 2**31 - 1)), n_lloyd=2,
        )
        assign_np = assign_t.cpu().numpy()
        n_cb = len(cb_centroids)
        del X_t, cb_centroids, assign_t
    cell_mass = np.bincount(assign_np, weights=w_arr, minlength=n_cb).astype(np.float64)
    score_dt = w_arr / np.power(np.maximum(cell_mass[assign_np], 1e-12), float(alpha_seed))
    sel, w_sel = _waterfill_ht_sample(w_arr, b, rng, score=score_dt)
    w_sum = float(w_sel.sum())
    if w_sum > 1e-12:
        w_sel = w_sel * (float(w_arr.sum()) / w_sum)
    return sel, w_sel


def _warm_relax_reference(
    model,
    X_all_raw: np.ndarray,
    Y_init_np: np.ndarray,
    *,
    atlas: bool,
    population_size: int | None,
    n_update_epochs: int | None,
    mass_pt_np: np.ndarray | None = None,
    f_new_frac: float = 0.0,
    from_every_row: bool = False,
) -> None:
    """Warm-started Phase-B joint relaxation delegating to the unified meridian._run_optimization. from_every_row: Y_init is part of a map of every row."""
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
    X_t = xp.as_tensor(X_centered, device=dev, dtype=xp.float32)
    N, _ = X_t.shape
    model._n_ref = N
    model._is_atlas = atlas
    k_eff = min(model.n_neighbors, max(1, N - 1))
    k_shell = min(4 * k_eff, max(1, N - 1))
    model._k_eff = k_eff

    M_macro = default_n_macro(N, model.n_macro)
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
    mass_pt_t = (xp.as_tensor(mass_pt_np, device=dev, dtype=xp.float32) if mass_pt_np is not None else None)
    if mass_pt_t is not None:
        mass_pt_t = mass_pt_t * (float(N) / mass_pt_t.sum().clamp_min(1e-12))
    edge_src, edge_dst, edge_w, _ = calibrate_hybrid_affinities(
        knn_idx, knn_dists, k_local=k_eff, mass_pt=mass_pt_t,
    )

    d_lb, w_2d = _intrinsic_dim_w2d(knn_dists_loc, n_components=out_dim)
    model.intrinsic_dim_ = float(d_lb)
    model._w_iso = float(w_2d)

    macro_centroids, macro_assign, _ = density_tempered_seeding(
        X_t, n_landmarks=M_macro, alpha=model.alpha_seed, seed=model.seed + 5, n_lloyd=3
    )
    lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t)

    alpha_pt = None
    if model.use_geodesic and out_dim == 2:
        D_macro, alpha_geo, geo_diag = compute_developable_macro_metric(
            macro_centroids, macro_assign, knn_idx_loc, lm_mass, X=X_t, mass_pt=mass_pt_t
        )
        sp_c = geo_diag.pop("_split_centroids", None)
        sp_a = geo_diag.pop("_split_assign", None)
        geo_diag.pop("_D_z0", None)
        if alpha_geo > 0.0:
            if sp_c is not None and sp_a is not None:
                macro_centroids = sp_c
                macro_assign = sp_a
                M_macro = int(macro_centroids.shape[0])
                lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t)
            alpha_pt = (B_vals * geo_diag["alpha_patch"].to(dev)[lm_idx]).sum(dim=1)
    else:
        with xp.no_grad():
            cn = (macro_centroids * macro_centroids).sum(dim=1)
            if is_cuda:
                dots_m = macro_centroids @ macro_centroids.T
            else:
                from ._host.ops import mm_bt
                dots_m = mm_bt(macro_centroids, macro_centroids)
            D_macro = xp.sqrt(xp.clamp(cn.unsqueeze(1) + cn.unsqueeze(0) - 2.0 * dots_m, min=0.0))
            D_macro.fill_diagonal_(0.0)
        alpha_geo = 0.0
        geo_diag = {"alpha_geo": 0.0, "components": []}
    model.alpha_geo_ = float(alpha_geo)
    model.geodesic_diag_ = geo_diag

    high_dim = (1.0 - w_2d) * (1.0 - alpha_geo)
    finite_macro = xp.isfinite(D_macro)
    off = D_macro[finite_macro & (D_macro > 1e-9)]
    med_d_macro = float(xp.median(off).item()) if off.numel() > 0 else 1.0
    m_tilde = xp.clamp(lm_mass, min=1.0)
    m_tilde = m_tilde / xp.clamp(m_tilde.mean(), min=1e-12)
    comp = float(getattr(model, "compression", 0.0))
    D_init = xp.where(finite_macro, D_macro, xp.full_like(D_macro, med_d_macro))

    with xp.no_grad():
        Y = xp.as_tensor(Y_init_np, device=dev, dtype=xp.float32).clone()
        Y = Y - Y.mean(dim=0, keepdim=True)
        # Zero-constant exact 1-D Cauchy KL equilibrium scale s* = argmin_{s<=1} KL(P || Q(s*Y)):
        # converts an oversized map of every row (std ~ sqrt(N_old)) handed into a capped atlas update
        # to the M-atom Cauchy stationary radius, leaving direct-start and landmark fits untouched.
        _dsum = (lambda t: t.sum()) if dev.type == "cuda" else __import__("meridian._host.ops", fromlist=["det_sum"]).det_sum
        _dmean = (lambda t: t.mean()) if dev.type == "cuda" else __import__("meridian._host.ops", fromlist=["det_mean"]).det_mean
        _dstd = (lambda t: t.std()) if dev.type == "cuda" else __import__("meridian._host.ops", fromlist=["det_std"]).det_std
        if atlas and from_every_row and N >= 8 and edge_src.numel() > 0:
            d2_e = (Y[edge_src] - Y[edge_dst]).square().sum(dim=1).double()
            w_e = edge_w.double()
            w_e_sum = _dsum(w_e).clamp_min(1e-30)
            gen_s = xp.Generator(device="cpu").manual_seed(int(model.seed) + 31)
            n_rp = min(32768, N * 8)
            ri = xp.randint(0, N, (n_rp,), generator=gen_s).to(dev)
            rj = xp.randint(0, N - 1, (n_rp,), generator=gen_s).to(dev)
            rj = rj + (rj >= ri).long()
            d2_r = (Y[ri] - Y[rj]).square().sum(dim=1).double()
            w_r = (mass_pt_t[ri].double() * mass_pt_t[rj].double()) if mass_pt_t is not None else xp.ones_like(d2_r)
            def _kl_dlog(ls2: float) -> float:
                s2 = math.exp(ls2)
                sd_e = s2 * d2_e
                att_g = float((_dsum(w_e * (sd_e / (1.0 + sd_e))) / w_e_sum).item())
                sd_r = s2 * d2_r
                q_r = 1.0 / (1.0 + sd_r)
                num_r = float(_dsum(w_r * sd_r * q_r * q_r).item())
                den_r = float(_dsum(w_r * q_r).clamp_min(1e-30).item())
                return att_g - (num_r / den_r)
            # Shrink-only stationary scale: only rescale when dKL/d(log s^2)|_{s=1} > 0
            # (oversized all-rows warm start wider than the M-atom Cauchy equilibrium radius;
            # never inflates already-equilibrated or well-separated clusters outward against global springs).
            if _kl_dlog(0.0) > 0.0:
                grid_ls = [-14.0 + 2.0 * gi for gi in range(8)]  # [-14, -12, ..., 0]
                g_vals = [_kl_dlog(gv) for gv in grid_ls]
                lo_ls = hi_ls = None
                for gi in range(len(grid_ls) - 1):
                    if g_vals[gi] < 0.0 <= g_vals[gi + 1]:
                        lo_ls, hi_ls = grid_ls[gi], grid_ls[gi + 1]
                        break
                if lo_ls is not None and hi_ls is not None:
                    for _ in range(24):
                        mid_ls = 0.5 * (lo_ls + hi_ls)
                        if _kl_dlog(mid_ls) > 0.0:
                            hi_ls = mid_ls
                        else:
                            lo_ls = mid_ls
                    Y = Y * float(math.exp(0.25 * (lo_ls + hi_ls)))
        if float(xp.sqrt(_dmean((Y * Y).sum(dim=1))).item()) < 1e-6:
            gen_cpu = xp.Generator(device="cpu").manual_seed(model.seed + 17)
            Y = xp.randn((N, out_dim), generator=gen_cpu, dtype=xp.float32).to(dev)

        use_global = float(model.gamma_macro) > 0.0 and N >= 8
        lm_pts = None; B_tgt = None; has_patch = False
        W_p = None; Bp_mat = None; inv_m_norm = None
        target_comp = None; W_comp = None
        pop_state = None
        if use_global:
            if comp == 0.0 and M_macro >= 4:
                from ._population import build_population_state
                pop_state = build_population_state(
                    X_t=X_t, D_init=(D_init if alpha_pt is not None else None),
                    alpha_pt=alpha_pt, w_iso=float(w_2d), lm_idx=lm_idx, B_vals=B_vals,
                    L=int(M_macro), edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
                    k_knn=int(k_eff), t_var=1.0, blur=1.0,
                    use_spectral=True, col_major=(dev.type == "cuda"), out_dim=out_dim,
                )
            else:
                L = min(64, N)
                lm_pts = xp.randperm(N, generator=xp.Generator(device="cpu").manual_seed(model.seed + 23))[:L].to(dev)
                T_amb = xp.cdist(X_t, X_t[lm_pts], compute_mode="donot_use_mm_for_euclid_dist")
                if alpha_pt is not None:
                    D_m_lm = (D_init[:, lm_idx[lm_pts]] * B_vals[lm_pts].unsqueeze(0)).sum(dim=2)
                    T_geo = (B_vals.unsqueeze(2) * D_m_lm[lm_idx]).sum(dim=1)
                    alpha_pair = 0.5 * (alpha_pt.unsqueeze(1) + alpha_pt[lm_pts].unsqueeze(0))
                    T_mat = (1.0 - alpha_pair) * T_amb + alpha_pair * T_geo
                else:
                    T_mat = T_amb
                flat = T_mat.reshape(-1)
                order = xp.argsort(flat)
                ranks = xp.empty_like(flat)
                hd_w = (1.0 - w_2d) * (1.0 - alpha_pair) if alpha_pt is not None else high_dim
                if mass_pt_t is not None:
                    wf_row = mass_pt_t / _dsum(mass_pt_t).clamp_min(1e-12)
                    wf_flat = wf_row.unsqueeze(1).expand(N, L).reshape(-1)
                    ws = wf_flat[order].double()
                    ranks[order] = ((xp.cumsum(ws, dim=0) - 0.5 * ws) / _dsum(ws).clamp_min(1e-12)).to(flat.dtype)
                    w2 = (wf_row / float(L)).unsqueeze(1)
                    def _wz(mat: xp.Tensor) -> xp.Tensor:
                        mu_m = _dsum(w2 * mat)
                        sd_m = xp.sqrt(_dsum(w2 * (mat - mu_m).square()) + 1e-12)
                        return (mat - mu_m) / sd_m
                    B_rk = _wz(ranks.view(N, L))
                    B_raw = _wz(xp.sqrt(T_mat + 1e-6))
                    B_tgt = _wz((1.0 - hd_w) * B_raw + hd_w * B_rk).contiguous()
                else:
                    ranks[order] = xp.linspace(0.0, 1.0, flat.numel(), device=dev, dtype=xp.float32)
                    B_rk = ranks.view(N, L)
                    B_raw = xp.sqrt(T_mat + 1e-6)
                    B_rk = (B_rk - _dmean(B_rk)) / _dstd(B_rk).clamp_min(1e-6)
                    B_raw = (B_raw - _dmean(B_raw)) / _dstd(B_raw).clamp_min(1e-6)
                    B_tgt = (1.0 - hd_w) * B_raw + hd_w * B_rk
                    B_tgt = ((B_tgt - _dmean(B_tgt)) / _dstd(B_tgt).clamp_min(1e-6)).contiguous()


            _ps = (lambda t: t.sum()) if dev.type == "cuda" else __import__("meridian._host.ops", fromlist=["det_sum"]).det_sum
            m_w = lm_mass / _ps(lm_mass).clamp_min(1e-12)
            W_p = (m_w.unsqueeze(1) * m_w.unsqueeze(0)) * (1.0 - xp.eye(M_macro, device=dev, dtype=xp.float32)) * finite_macro.to(xp.float32)
            w_p_sum = _ps(W_p)
            has_patch = bool((w_p_sum > 1e-12).item()) and M_macro >= 4
            if has_patch:
                W_p = W_p / w_p_sum
                D_patch_target = D_macro
                med_d_macro_fit = med_d_macro
                D_p_safe = xp.where(finite_macro, D_patch_target, xp.zeros_like(D_patch_target))
                Bp_lin = xp.sqrt(D_p_safe + 1e-6)
                Bp_log = xp.log1p(xp.sqrt(D_p_safe / max(med_d_macro_fit, 1e-6) + 1e-6))
                mu_l = _ps(W_p * Bp_lin); sig_l = xp.sqrt(_ps(W_p * (Bp_lin - mu_l).square()) + 1e-12)
                mu_g = _ps(W_p * Bp_log); sig_g = xp.sqrt(_ps(W_p * (Bp_log - mu_g).square()) + 1e-12)
                Bp_comb = (1.0 - high_dim) * ((Bp_lin - mu_l) / sig_l) + high_dim * ((Bp_log - mu_g) / sig_g)
                mu_bp = _ps(W_p * Bp_comb)
                sig_bp = xp.sqrt(_ps(W_p * (Bp_comb - mu_bp).square()) + 1e-12)
                Bp_mat = (Bp_comb - mu_bp) / sig_bp
                inv_m_norm = (1.0 / lm_mass.clamp_min(1.0)).unsqueeze(1)
                if comp > 0.0:
                    target_comp = macro_target(D_macro, lm_mass, blend=high_dim, exponent=1.0 - comp, n_components=out_dim)
                    W_comp = (m_tilde.unsqueeze(1) * m_tilde.unsqueeze(0)) * finite_macro.to(xp.float32)
                    W_comp.fill_diagonal_(0.0)

        base_steps = max(40, min(160, int(model.n_epochs // 4)))
        n_steps = max(1, int(n_update_epochs)) if n_update_epochs is not None else base_steps
        n_early_w = 0
        warm_flag = True
        ramp_w = 1.0
        R0 = float(getattr(model, "_R0", model.init_radius))
        Y = _run_optimization(
            Y=Y, N=N, out_dim=out_dim, dev=dev,
            edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
            lm_idx=lm_idx, B_vals=B_vals, lm_mass=lm_mass,
            lm_pts=lm_pts, B_tgt=B_tgt, pop_state=pop_state,
            has_patch=has_patch, W_p=W_p, Bp_mat=Bp_mat, inv_m_norm=inv_m_norm,
            comp=comp, target_comp=target_comp, W_comp=W_comp,
            n_total=n_steps, n_early=n_early_w, ramp_steps=ramp_w,
            early_exag=float(model.early_exag), gamma_macro=float(model.gamma_macro),
            grid_size=model.grid_size, core=bool(model.core), seed=int(model.seed),
            warm_start=warm_flag, self_stop_tol=5e-4, mass_pt=mass_pt_t,
        )

        if not atlas and N >= 4:
            from ._charts import refine_on_device
            Y = refine_on_device(X_t, Y, k_eff, steps=None, w_iso=None)

        B_vals_zf = (B_vals * mass_pt_t.unsqueeze(1)) if mass_pt_t is not None else B_vals
        Z_final = _compute_barycenters(Y, lm_idx, B_vals_zf, lm_mass)
        zn = (Z_final * Z_final).sum(dim=1)
        if Z_final.is_cuda:
            zd = xp.sqrt(xp.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
        else:
            from ._host.ops import mm_bt
            zd = xp.sqrt(xp.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * mm_bt(Z_final, Z_final), min=0.0))
        R0_final = float(xp.median(zd[zd > 1e-6]).item()) if (zd > 1e-6).any() else R0

    model._list_links = None
    model._sinkhorn_dual = None
    model._sinkhorn_gamma = 0.0
    if atlas:
        from ._atlas import fit_routes, fit_atlas_sinkhorn_dual, fit_atlas_sinkhorn_gamma
        model._sinkhorn_dual = fit_atlas_sinkhorn_dual(
            knn_idx, knn_dists, sample_weights=mass_pt_t, k_tau=k_eff
        ).cpu()
        model._sinkhorn_gamma = fit_atlas_sinkhorn_gamma(knn_idx_loc, knn_dists_loc)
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



def _anchor_nn_sq(X_c: xp.Tensor) -> xp.Tensor:
    """Exact float64 local 2-NN squared spacing per anchor, floored at 1e-4 * median(pos)."""
    na = int(X_c.shape[0])
    dev = X_c.device
    if na <= 1:
        return xp.ones(na, device=dev, dtype=xp.float64)
    k_t = min(2, na - 1)
    chunk = max(512, min(8192, 32_000_000 // max(na, 1)))
    nn_sq = xp.empty(na, device=dev, dtype=xp.float64)
    for start in range(0, na, chunk):
        end = min(start + chunk, na)
        d2 = xp.cdist(X_c[start:end], X_c).square()
        rows = xp.arange(end - start, device=dev)
        d2[rows, rows + start] = float("inf")
        vals, _ = xp.topk(d2, k=k_t, dim=1, largest=False)
        nn_sq[start:end] = vals[:, -1]
    pos = nn_sq[nn_sq > 0.0]
    med_pos = float(xp.median(pos).item()) if pos.numel() > 0 else 1.0
    floor_v = max(1e-4 * med_pos, 1e-30)
    return nn_sq.clamp_min(floor_v)


def _local_anchor_warp(
    Y_pts: np.ndarray,
    a0_np: np.ndarray,
    a2_np: np.ndarray,
    dev: xp.device,
    *,
    kw: int = 12,
) -> np.ndarray:
    """Closed-form Variance-Preserving Global Procrustes + Cauchy-Bilateral Local Similarity MLS
    with Bessel-corrected weighted residual variance Wiener coherence gating.

    Single closed-form pass (zero iterations, zero regime switches, exact shift/scale/rotation
    equivariance in 2-D and d >= 3).
    """
    n_pts = len(Y_pts)
    na = len(a0_np)
    if n_pts == 0 or na == 0:
        return Y_pts.copy()
    if na == 1:
        delta0 = np.asarray(a2_np[0:1], dtype=np.float64) - np.asarray(a0_np[0:1], dtype=np.float64)
        return (np.asarray(Y_pts, dtype=np.float64) + delta0).astype(Y_pts.dtype, copy=False)

    out = np.empty_like(Y_pts)
    with xp.no_grad():
        a0 = xp.as_tensor(a0_np, device=dev, dtype=xp.float64)
        a2 = xp.as_tensor(a2_np, device=dev, dtype=xp.float64)
        d = int(a0.shape[1])
        mu0 = a0.mean(dim=0, keepdim=True)
        mu2 = a2.mean(dim=0, keepdim=True)
        a0c = a0 - mu0
        a2c = a2 - mu2
        v0 = float((a0c * a0c).sum().item())
        v2 = float((a2c * a2c).sum().item())
        if v0 > 1e-30 and v2 > 1e-30:
            U_g, _, Vh_g = xp.linalg.svd(a0c.T @ a2c)
            det_g = xp.linalg.det(U_g @ Vh_g)
            s_fix = xp.ones(d, device=dev, dtype=xp.float64)
            s_fix[-1] = xp.where(det_g < 0.0, -1.0, 1.0)
            R_g = (U_g * s_fix) @ Vh_g
            M_g = math.sqrt(v2 / v0) * R_g
        else:
            M_g = xp.eye(d, device=dev, dtype=xp.float64)

        chunk = max(1024, min(32768, 64_000_000 // max(na, 1)))
        if na < d + 1 or v0 <= 1e-30:
            for start in range(0, n_pts, chunk):
                sl = slice(start, min(start + chunk, n_pts))
                yqc = xp.as_tensor(Y_pts[sl], device=dev, dtype=xp.float64) - mu0
                out[sl] = (mu2 + yqc @ M_g).cpu().numpy().astype(Y_pts.dtype, copy=False)
            return out

        nn_a0 = _anchor_nn_sq(a0c)
        nn_a2 = _anchor_nn_sq(a2c)
        scale_g2 = (v2 / v0) if v2 > 1e-30 else 1.0
        tau_g = float(xp.median(nn_a0).item()) * scale_g2
        eps_r = max(1e-4 * tau_g, 1e-30)
        a0c_g = a0c @ M_g
        kw_eff = min(int(kw), na)
        kw_f = float(kw_eff)
        eye_d = xp.eye(d, device=dev, dtype=xp.float64).unsqueeze(0) if d != 2 else None

        for start in range(0, n_pts, chunk):
            sl = slice(start, min(start + chunk, n_pts))
            yqc = xp.as_tensor(Y_pts[sl], device=dev, dtype=xp.float64) - mu0
            d2_all = xp.cdist(yqc, a0c).square()
            _, idx = xp.topk(d2_all, k=kw_eff, dim=1, largest=False)
            p_nb = a0c[idx]
            p_nb_g = a0c_g[idx]
            q_nb = a2c[idx]

            vals = (yqc.unsqueeze(1) - p_nb).square().sum(dim=2)
            d2_q0 = (q_nb - q_nb[:, :1, :]).square().sum(dim=2)
            sig0 = xp.minimum(
                vals[:, -1:], kw_f * xp.maximum(vals[:, :1], nn_a0[idx[:, 0]].unsqueeze(1))
            ).clamp_min(1e-30)
            sig2 = (kw_f * nn_a2[idx[:, 0]].unsqueeze(1)).clamp_min(1e-30)
            w = xp.exp(-(vals - vals[:, :1]) / sig0) / (1.0 + d2_q0 / sig2).square()
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-30)

            p_star_g = (w.unsqueeze(2) * p_nb_g).sum(dim=1)
            q_star = (w.unsqueeze(2) * q_nb).sum(dim=1)
            dp_g = p_nb_g - p_star_g.unsqueeze(1)
            dq = q_nb - q_star.unsqueeze(1)
            y_base_c = yqc @ M_g
            dy_g = y_base_c - p_star_g
            mu_pg = (w * dp_g.square().sum(dim=2)).sum(dim=1)

            if d == 2:
                c_re = (w * (dp_g[:, :, 0] * dq[:, :, 0] + dp_g[:, :, 1] * dq[:, :, 1])).sum(dim=1)
                c_im = (w * (dp_g[:, :, 0] * dq[:, :, 1] - dp_g[:, :, 1] * dq[:, :, 0])).sum(dim=1)
                denom = mu_pg + eps_r
                a_loc = (c_re + eps_r) / denom
                b_loc = c_im / denom
                y_mls_c = q_star + xp.stack(
                    [a_loc * dy_g[:, 0] - b_loc * dy_g[:, 1], b_loc * dy_g[:, 0] + a_loc * dy_g[:, 1]], dim=1
                )
                dq_hat = xp.stack(
                    [
                        a_loc.unsqueeze(1) * dp_g[:, :, 0] - b_loc.unsqueeze(1) * dp_g[:, :, 1],
                        b_loc.unsqueeze(1) * dp_g[:, :, 0] + a_loc.unsqueeze(1) * dp_g[:, :, 1],
                    ],
                    dim=2,
                )
            else:
                H = xp.einsum("bk,bki,bkj->bij", w, dp_g, dq) + eps_r * eye_d
                U_l, S_l, Vh_l = xp.linalg.svd(H)
                det_l = xp.linalg.det(U_l @ Vh_l)
                sgn = xp.ones((len(yqc), d), device=dev, dtype=xp.float64)
                sgn[:, -1] = xp.where(det_l < 0.0, -1.0, 1.0)
                R_l = xp.einsum("bik,bk,bkj->bij", U_l, sgn, Vh_l)
                s_loc = (S_l * sgn).sum(dim=1) / (mu_pg + float(d) * eps_r)
                y_mls_c = q_star + s_loc.unsqueeze(1) * xp.einsum("bi,bij->bj", dy_g, R_l)
                dq_hat = s_loc[:, None, None] * xp.einsum("bki,bij->bkj", dp_g, R_l)

            v_num = (w * (dq - dq_hat).square().sum(dim=2)).sum(dim=1)
            v_res = v_num / (1.0 - (w * w).sum(dim=1)).clamp_min(1e-30)
            e_sig = (q_star - p_star_g).square().sum(dim=1)
            gamma = (e_sig / (e_sig + v_res).clamp_min(1e-30)).square()
            y_out_c = (1.0 - gamma).unsqueeze(1) * y_base_c + gamma.unsqueeze(1) * y_mls_c
            out[sl] = (mu2 + y_out_c).cpu().numpy().astype(Y_pts.dtype, copy=False)
    return out


def _refit_every_row(model, X_new, n_update_epochs: int | None) -> bool:
    """Joint update of a model that keeps every row: a fit over old and new rows that starts from the present map. False if the memory does not allow it."""
    x_new = preprocess_transform(X_new, model.metric, model._x_mean, float(model._x_scale))
    X = np.concatenate([model._X_ref[model._row_ref.long()].numpy(), np.asarray(x_new, dtype=np.float32)])
    Y = np.concatenate([model.embedding_, model.transform(X_new)])
    before = dict(model.__dict__)
    model._fit_streamed = False
    reason = model._optimize_every_row(X, start=Y, n_epochs=n_update_epochs)
    if reason is not None:
        model.__dict__.clear()
        model.__dict__.update(before)
    model.fit_backend_ = "native" if xp.native() else ("native" if model._every_row_device().type == "cuda" else "cpu")
    model.fit_route_ = {"rows": "landmarks" if reason else "all", "reason": reason}
    if reason is None and getattr(model, "_fit_streamed", False):
        model.fit_route_["streamed"] = True
    return reason is None


def _partial_fit_joint(model, X_new, *, n_update_epochs: int | None, atlas_size: int) -> object:
    """Warm-started joint update: old & new points relax together preserving orientation."""
    every_row = getattr(model, "_every_row", False)
    if every_row and _refit_every_row(model, X_new, n_update_epochs):
        return model
    every_row = every_row or (getattr(model, "_is_atlas", False) and (getattr(model, "fit_route_", None) or {}).get("rows") == "all")      # or it was one, and its reference was cut down since
    metric = validate_metric(getattr(model, "metric", "euclidean"))
    dev = get_device(model.device_str)
    steps = n_update_epochs

    # Place new points first for warm-start coordinates
    Y_old = model.embedding_.copy()
    Y_new_init = model.transform(X_new).astype(np.float32, copy=False)
    N_old = len(Y_old)
    M = len(Y_new_init)
    if getattr(model, "_every_row", False):
        model._keep_landmarks(atlas_size)                                                # old and new rows relax together on a bounded set

    from scipy import sparse

    sp_ref = getattr(model, "_X_ref_sparse", None)
    if sp_ref is not None:
        from ._sparse_knn import SparseNormalizedCSR, sparse_density_tempered_seeding
        xp.require_backend(xp.device("cpu"))
        X_new_csr = X_new.tocsr() if sparse.issparse(X_new) else sparse.csr_matrix(np.asarray(X_new, dtype=np.float32))
        cap = max(int(atlas_size), 4)
        ep = max(10, int(steps or 40))
        if not getattr(model, "_is_atlas", False) and (N_old + M) <= cap and len(sp_ref) == N_old:
            X_all_csr = sparse.vstack([sp_ref.raw_csr_for_stack(), X_new_csr.astype(np.float32, copy=False)], format="csr")
            model._fit_reference(X_all_csr, atlas=False, all_rows=False, n_epochs=ep)
            Y_refit = model.embedding_.astype(np.float64)
            Y_warm = np.concatenate([Y_old, Y_new_init], axis=0).astype(np.float64)
            c_r, c_w = Y_refit.mean(axis=0), Y_warm.mean(axis=0)
            U, _, Vt = np.linalg.svd((Y_refit - c_r).T @ (Y_warm - c_w), full_matrices=False)
            R_mat = U @ Vt
            Y_aligned = ((Y_refit - c_r) @ R_mat + c_w).astype(np.float32)
            model.embedding_ = Y_aligned
            model._Y_ref = xp.as_tensor(Y_aligned, dtype=xp.float32)
            if getattr(model, "_Z_ref", None) is not None:
                Z_r = model._Z_ref.detach().cpu().numpy().astype(np.float64)
                model._Z_ref = xp.as_tensor(((Z_r - c_r) @ R_mat + c_w).astype(np.float32), dtype=xp.float32)
            model._dev_cache = None
            model.__dict__.pop("_conformal_cal_novelty_", None)
            return model

        Y_ref_prev = model._Y_ref.detach().cpu().numpy().astype(np.float64, copy=True)
        stacked_raw = sparse.vstack([sp_ref.raw_csr_for_stack(), X_new_csr.astype(np.float32, copy=False)], format="csr")
        if stacked_raw.shape[0] > cap:
            from .megascale import select_rare_preserving_pool_indices
            comb_sp = SparseNormalizedCSR.from_csr(
                stacked_raw, sp_ref.metric, sp_ref.x_mean, sp_ref.x_scale,
                keep_raw=True, active_cols=sp_ref.active_cols, infer_active=False,
            )
            ivf_c = model._ivf_centroids
            if ivf_c is None:
                m_cb = min(model.n_ivf, max(4, len(comb_sp) // 2))
                ivf_c, _, _ = sparse_density_tempered_seeding(comb_sp, n_landmarks=m_cb, alpha=model.alpha_seed, seed=model.seed, n_lloyd=1)
            rng = np.random.default_rng(model.seed + N_old + M)
            keep_idx, _, _ = select_rare_preserving_pool_indices(comb_sp, ivf_c, cap, rng)
            pool_csr = stacked_raw[keep_idx].tocsr()
            Y_pool_warm = np.concatenate([Y_ref_prev, Y_new_init.astype(np.float64)], axis=0)[keep_idx]
        else:
            pool_csr = stacked_raw
            Y_pool_warm = np.concatenate([Y_ref_prev, Y_new_init.astype(np.float64)], axis=0)
        model._fit_reference(pool_csr, atlas=True, all_rows=False, n_epochs=ep)
        Y_new_atlas = model._Y_ref.detach().cpu().numpy().astype(np.float64)
        c_a, c_w = Y_new_atlas.mean(axis=0), Y_pool_warm.mean(axis=0)
        U, _, Vt = np.linalg.svd((Y_new_atlas - c_a).T @ (Y_pool_warm - c_w), full_matrices=False)
        R_mat = U @ Vt
        Y_atlas_al = ((Y_new_atlas - c_a) @ R_mat + c_w).astype(np.float32)
        model._Y_ref = xp.as_tensor(Y_atlas_al, dtype=xp.float32)
        if getattr(model, "_Z_ref", None) is not None:
            Z_a = model._Z_ref.detach().cpu().numpy().astype(np.float64)
            model._Z_ref = xp.as_tensor(((Z_a - c_a) @ R_mat + c_w).astype(np.float32), dtype=xp.float32)
        model._is_atlas = True
        model._dev_cache = None
        Y_new_proj = model.transform(X_new).astype(np.float32, copy=False)
        model.embedding_ = np.concatenate([Y_old.astype(np.float32, copy=False), Y_new_proj], axis=0)
        model.__dict__.pop("_conformal_cal_novelty_", None)
        return model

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
        model._ref_ht_weights = np.ones(len(X_all), dtype=np.float64)
        _warm_relax_reference(model, X_all, Y_init, atlas=False, population_size=len(X_all), n_update_epochs=steps)
        return model

    # Bounded mega-scale joint update: warm-relax merged atlas, smoothly transfer shift to Y_old, project X_new
    cap = max(atlas_size, 4)
    N_total = N_old + M
    rng = np.random.default_rng(model.seed + N_total)
    N_ref_old = len(X_old_ref)
    w_old = getattr(model, "_ref_ht_weights", None)
    if w_old is None or len(w_old) != N_ref_old:
        w_old = np.full(N_ref_old, float(N_old) / max(N_ref_old, 1), dtype=np.float64)
    else:
        w_old = np.asarray(w_old, dtype=np.float64)
    w_new = np.ones(M, dtype=np.float64)
    f_new_frac = float(M) / max(float(w_old.sum()) + float(M), 1.0)
    if N_ref_old + M <= cap:
        keep_idx = np.arange(N_ref_old)
        add_idx = np.arange(M)
        w_atlas = np.concatenate([w_old, w_new])
    else:
        w_old_tot = max(float(w_old.sum()), 1e-12)
        w_new_tot = max(float(w_new.sum()), 1e-12)
        p_exp = 1.0 - float(model.alpha_seed)
        share_new = (w_new_tot ** p_exp) / (w_old_tot ** p_exp + w_new_tot ** p_exp)
        min_b_new = max(1 if (M > 0 and cap >= 2 and N_ref_old >= cap) else 0, cap - N_ref_old)
        max_b_new = min(M, cap - 1) if (N_ref_old >= 1 and cap >= 2) else min(M, cap)
        b_new = int(np.clip(int(round(cap * share_new)), min_b_new, max(min_b_new, max_b_new)))
        b_old = cap - b_new
        keep_idx, w_keep = _sample_stratum_dt(
            X_old_ref, w_old, b_old, rng, dev, metric, float(model.alpha_seed)
        )
        add_idx, w_add = _sample_stratum_dt(
            X_new_arr, w_new, b_new, rng, dev, metric, float(model.alpha_seed)
        )
        w_atlas = np.concatenate([w_keep, w_add])
    model._ref_ht_weights = w_atlas

    Y_ref_old_kept = model._Y_ref.numpy()[keep_idx].copy()
    X_atlas = np.concatenate([X_old_ref[keep_idx], X_new_arr[add_idx]], axis=0)
    Y_atlas_init = np.concatenate([Y_ref_old_kept, Y_new_init[add_idx]], axis=0)

    _warm_relax_reference(
        model, X_atlas, Y_atlas_init, atlas=True, population_size=N_total,
        n_update_epochs=steps, mass_pt_np=w_atlas.astype(np.float32), f_new_frac=f_new_frac, from_every_row=every_row,
    )
    if every_row:
        model.fit_backend_ = "native" if xp.native() else ("native" if model._every_row_device().type == "cuda" else "cpu")
        model.fit_route_ = {"rows": "landmarks", "reason": (getattr(model, "fit_route_", None) or {}).get("reason") or "the reference had been cut down to landmarks"}

    from .megascale import project_atlas
    from ._charts import refine
    n_keep = len(keep_idx)
    n_add_atlas = len(add_idx)
    if N_ref_old == N_old:
        # All old features are still in memory: project and refine old and new cells symmetrically
        # through the updated atlas instead of warping old cells from sparse surviving anchors.
        X_all_proj = np.concatenate([X_old_ref, X_new_arr], axis=0)
        if metric != "euclidean":
            X_all_proj = X_all_proj.astype(np.float32, copy=False)
        Y_all_proj = project_atlas(model, X_all_proj, diagnostics=False)["Y"]
        if len(X_all_proj) >= 4:
            Y_all_proj = refine(
                X_all_proj, Y_all_proj, model._k_eff, None, dev,
                model._x_mean, model._x_scale, metric=metric, w_iso=None,
            )
            if model._Y_ref.shape[0] == n_keep + n_add_atlas:
                y_ref_np = model._Y_ref.numpy().copy()
                if n_keep > 0:
                    y_ref_np[:n_keep] = Y_all_proj[keep_idx]
                if n_add_atlas > 0:
                    y_ref_np[n_keep:] = Y_all_proj[N_old + add_idx]
                model._Y_ref = xp.from_numpy(y_ref_np)
        model.embedding_ = Y_all_proj
    else:
        # Model was already an atlas (old non-atlas features are not stored): transfer smooth 2-D
        # displacement from surviving anchors onto Y_old, and project+refine X_new onto the new atlas.
        if n_keep == 0:
            Y_old_updated = Y_old
        else:
            a2_full = model._Y_ref.numpy()[:n_keep]
            step_sub = max(1, n_keep // 4096)
            Y_old_updated = _local_anchor_warp(Y_old, Y_ref_old_kept[::step_sub], a2_full[::step_sub], dev)

        Y_new_proj = project_atlas(model, X_new, diagnostics=False)["Y"]
        if M >= 4:
            Y_new_proj = refine(
                X_new, Y_new_proj, model._k_eff, None, dev,
                model._x_mean, model._x_scale, metric=metric, w_iso=None,
            )
            if n_add_atlas > 0 and model._Y_ref.shape[0] == n_keep + n_add_atlas:
                y_ref_np = model._Y_ref.numpy().copy()
                y_ref_np[n_keep:] = Y_new_proj[add_idx]
                model._Y_ref = xp.from_numpy(y_ref_np)
        model.embedding_ = np.concatenate([Y_old_updated, Y_new_proj], axis=0)
    model._dev_cache = None
    return model


def partial_fit_meridian(
    model,
    X_new,
    *,
    freeze_reference: bool = True,
    n_update_epochs: int | None = None,
    atlas_size: int | None = None,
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

    sp_ref = getattr(model, "_X_ref_sparse", None)
    ref_d = sp_ref.shape[1] if sp_ref is not None else model._X_ref.shape[1]
    if sparse.issparse(X_new):
        if X_new.ndim != 2:
            raise ValueError(f"Expected 2D matrix (M, D), got shape {X_new.shape}")
        if X_new.shape[1] != ref_d:
            raise ValueError(f"Expected {ref_d} features, got {X_new.shape[1]}")
        if X_new.shape[0] == 0:
            return model
    else:
        X_arr = np.asarray(X_new)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (M, D), got shape {X_arr.shape}")
        if X_arr.shape[1] != ref_d:
            raise ValueError(f"Expected {ref_d} features, got {X_arr.shape[1]}")
        if len(X_arr) == 0:
            return model

    cap = model.atlas_size if atlas_size is None else int(atlas_size)
    if cap < 4:
        raise ValueError(f"atlas_size must be >= 4, got {cap}")
    if freeze_reference:
        _partial_fit_frozen(model, X_new, atlas_size=cap, n_update_epochs=n_update_epochs)
    else:
        _partial_fit_joint(model, X_new, n_update_epochs=n_update_epochs, atlas_size=cap)
    if atlas_size is not None and getattr(model, "_every_row", False) and len(model._X_ref) > cap:
        model._keep_landmarks(cap, X_new.shape[0] if sparse.issparse(X_new) else len(X_arr))                # the caller wants a smaller reference; the map stays as it is
    model.__dict__.pop("_conformal_cal_novelty_", None)
    return model
