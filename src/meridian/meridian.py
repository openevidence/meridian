"""MERIDIAN: Universal Multi-Scale Particle-Mesh Manifold Embedding.

Unified continuous formulation with zero dataset-specific tuning knobs:
  1. Multi-scale hybrid local affinities (50/50 Shannon-Gaussian on 4k shell +
     sharp fuzzy exponential on k neighbors) with exact Student-t KL + coercive
     pseudo-Huber tail and outlier-safe robust quantile particle-mesh FFT repulsion.
  2. Scale-balanced Gauss-developable point-to-landmark and mass-weighted
     patch-centroid correlation (unrolling flat coiled sheets while preserving
     global pairwise and centroid geometry across arbitrary high-D data).
  3. Dimensionless self-stopping Jacobs momentum optimizer (shared by fit() and
     incremental partial_fit()) followed by per-chart local intrinsic-dimension
     overlapping Morton chart refinement (nu_c = 1 + w_iso_c).
  4. Streaming dense & sparse CSR megascale atlas + zero-drift online transform().
"""
from __future__ import annotations

import math
import pickle
import threading
import warnings
import numpy as np
from . import _arrays as xp

from ._apart import nearest_first
from ._macro import macro_target, pair_scale
from ._metrics import (
    _center_rows,
    _is_backed_dataset,
    _is_sparse,
    _materialize_backed,
    _validate_real_dtype,
    normalize_chunk_torch,
    normalize_rows_float32,
    parse_precomputed_fit,
    parse_precomputed_query,
    preprocess_fit_stats,
    preprocess_transform,
    validate_metric,
)
from .geodesic import compute_developable_macro_metric
from .ood import fit_ood_state, fit_open_space, place_queries_with_diagnostics
from .primitives import (
    build_soft_barycenter_weights,
    burer_monteiro_init,
    calibrate_hybrid_affinities,
    default_n_macro,
    density_tempered_seeding,
    fft_cauchy_repulsion_2d,
    get_device,
    ivf_knn,
)


_CUDA_GRAPH_TLS = threading.local()


def _get_cuda_graph_ctx(dev: xp.device):
    """Return a thread-local (pool, stream) kept alive by a 1-op anchor graph.

    Keeping one tiny anchor graph on the pool guarantees PyTorch's caching allocator
    use_count stays >= 1 across repeated capture/reset cycles, preventing both
    per-fit reserved-VRAM growth and PyTorch's pool-reuse assertion.
    """
    di = dev.index if dev.index is not None else xp.cuda.current_device()
    cache = getattr(_CUDA_GRAPH_TLS, "ctx", None)
    if cache is None:
        cache = {}
        _CUDA_GRAPH_TLS.ctx = cache
    entry = cache.get(di)
    if entry is not None:
        return entry[0], entry[1]
    with xp.cuda.device(dev):
        g_pool = xp.cuda.graph_pool_handle()
        s_cap = xp.cuda.Stream(device=dev)
        anchor_t = xp.empty(1, device=dev, dtype=xp.float32)
        anchor_g = xp.cuda.CUDAGraph()
        with xp.cuda.stream(s_cap):
            anchor_g.capture_begin(pool=g_pool)
            anchor_t.zero_()
            anchor_g.capture_end()
    cache[di] = (g_pool, s_cap, anchor_g, anchor_t)
    return g_pool, s_cap


def _compute_barycenters(
    Y: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor, lm_mass: xp.Tensor
) -> xp.Tensor:
    M = lm_mass.shape[0]
    d = Y.shape[1]
    Z = xp.zeros((M, d), device=Y.device, dtype=Y.dtype)
    for c in range(lm_idx.shape[1]):
        Z.index_add_(0, lm_idx[:, c], Y * B_vals[:, c].unsqueeze(1))
    return Z / xp.clamp(lm_mass, min=1e-8).unsqueeze(1)


def _macro_cauchy_grad(
    Z: xp.Tensor, d_hat: xp.Tensor, W_base: xp.Tensor,
    r0_override: xp.Tensor | None = None,
):
    """Scale-invariant Cauchy KL macro gradient used when opt-in compression > 0."""
    from ._macro import pair_scale_tensor
    M0 = Z.shape[0]
    with xp.no_grad():
        z_norm = (Z * Z).sum(dim=1)
        r2 = xp.clamp(z_norm.unsqueeze(1) + z_norm.unsqueeze(0) - 2.0 * (Z @ Z.T), min=0.0)
        r2.fill_diagonal_(0.0)
        r = xp.sqrt(r2 + 1e-12)
        step = 1 if M0 <= 512 else max(1, M0 // 256)
        if Z.is_cuda:
            R0 = r0_override.clamp_min(1e-4) if r0_override is not None else pair_scale_tensor(r[::step, ::step], W_base[::step, ::step], floor=1e-6).clamp_min(1e-4)
        else:
            R0 = max(pair_scale(r[::step, ::step], W_base[::step, ::step], floor=1e-6), 1e-4)
        inv_R02 = 1.0 / (R0 * R0)
        r_hat2 = r2 * inv_R02
        d_hat2 = d_hat * d_hat
        W_sum = xp.clamp(W_base.sum(), min=1e-12)
        coeff = (r_hat2 - d_hat2) / ((r_hat2 + 0.25) * (1.0 + r_hat2) * (1.0 + d_hat2))
        coeff = W_base * coeff * (4.0 * inv_R02 / W_sum)
        row_s = coeff.sum(dim=1, keepdim=True)
        grad_Z = row_s * Z - (coeff @ Z)
    return grad_Z, R0


def _intrinsic_dim_w2d(
    knn_dists: xp.Tensor, valid: xp.Tensor | None = None, n_components: int = 2, block: int = 1 << 20
) -> tuple[float, float]:
    """Levina-Bickel intrinsic dimension and smooth isometry weight w_iso = min(1, (d / d_hat)^d), over blocks of rows."""
    with xp.no_grad():
        N, k = knn_dists.shape
        if k < 3:
            return float(n_components), 1.0
        parts = []                                                                              # mean inverse dimension of every block, and its number of rows
        for a in range(0, N, block):
            dists = knn_dists[a:a + block]
            if valid is None:
                rk = dists[:, -1].clamp_min(1e-12)
                dup_cut = 2e-3 * rk.unsqueeze(1)
                d_pos = dists[:, :-1]
                v_pos = d_pos > dup_cut
                log_ratios = xp.where(v_pos, xp.log(rk.unsqueeze(1) / d_pos.clamp_min(1e-12)), xp.zeros_like(d_pos))
            else:
                v = valid[a:a + block]
                rk = xp.where(v, dists, xp.zeros_like(dists)).max(dim=1).values.clamp_min(1e-12)
                dup_cut = 2e-3 * rk.unsqueeze(1)
                v_pos = v & (dists > dup_cut) & (dists < rk.unsqueeze(1) * (1.0 - 1e-6))
                log_ratios = xp.where(v_pos, xp.log(rk.unsqueeze(1) / dists.clamp_min(1e-12)), xp.zeros_like(dists))
            cnt = v_pos.sum(dim=1).clamp_min(1).float()
            good = (v_pos.sum(dim=1) > 0) & (rk > 1e-12)
            inv_d = log_ratios.sum(dim=1) / cnt
            if bool(good.any()):
                if inv_d.is_cuda:
                    parts.append((float(inv_d[good].mean().item()), int(good.sum())))
                else:
                    from ._host.ops import det_mean
                    parts.append((float(det_mean(inv_d[good]).item()), int(good.sum())))
        if parts:
            mean_inv = parts[0][0] if len(parts) == 1 else sum(m * n for m, n in parts) / sum(n for _, n in parts)
            d_hat = max(1.0, min(200.0, 1.0 / max(mean_inv, 1e-6)))
        else:
            d_hat = float(n_components)
        d = float(n_components)
        w_iso = min(1.0, (d / max(d, d_hat)) ** d)
        return d_hat, w_iso


def _resolve_grid_size(grid_size: int | None, n: int, is_cuda: bool) -> int:
    """Resolve 2D mesh resolution: 1024 on CUDA; 256 (n <= 16384) / 512 on CPU when None."""
    if grid_size is not None:
        return int(grid_size)
    if is_cuda:
        return 1024
    return 256 if n <= 16384 else 512


def _normal_rows(source, metric, mean, scale, device, pages):
    """Materialize the normalized rows in source order, in bounded tiles."""
    from ._stream import Rows
    n, d = source.shape
    if _is_sparse(source) and int(n) * int(d) * 4 >= 256 * 1024 * 1024:
        mib = int(n) * int(d) * 4 / (1024.0 * 1024.0)
        warnings.warn(
            f"Materializing a sparse ({n}, {d}) matrix as dense float32 (~{mib:.0f} MiB); "
            "for large single-cell count matrices, pass PCA or reduced features (e.g. use_rep='X_pca').",
            UserWarning,
            stacklevel=3,
        )
    rows = xp.empty((n, d), device=device, dtype=xp.float32) if pages is None else Rows(pages, (n, d))
    step = max(256, (1 << 26) // max(d * 8, 1))
    for a in range(0, n, step):
        b = min(a + step, n)
        part = source if a == 0 and b == n else source[a:b]
        block = normalize_rows_float32(part, metric, mean, scale)
        rows[a:b] = xp.as_tensor(block, device=device, dtype=xp.float32)
    return rows


def _all_rows_memory(N: int, D: int, k: int, n_patch: int, grid_size: int | None = None) -> int:
    """GPU memory, in bytes, that a fit over all rows takes at its peak (accounts for G=4096 refinement & explicit grid_size)."""
    from ._far_links import level_sizes
    from ._order import memory
    from ._repulsion_cuda import _MAX_MESH, finest_mesh
    levels, s = level_sizes(N, k)
    near, far = 40 * k, 9 * levels * s                                                          # bytes per row: the closed neighbour graph, and the far links both ways
    building = 4 * D + max(75 * k, 55 * k + far, 4 * D + 48 * k + far, near + far + 1.06 * n_patch) + 100       # the data, and the open graph, or closing it, or a copy of the data, or the order targets
    mapping = near + far + 1.1 * n_patch + 230                                                  # without the data
    g_peak = max(finest_mesh(N), _MAX_MESH if N >= 500_000 else finest_mesh(N))
    if grid_size is not None:
        g_peak = max(g_peak, int(grid_size))
    return int(max(N * building + 1.05e9 + 60 * n_patch**2, N * mapping + 1.8e9 * (g_peak / 4096) ** 2 + 0.3e9, N * memory(D, k) + 0.3e9))


def _general_all_rows_memory(N: int, D: int, k: int, out_dim: int, *, is_sparse: bool = False, nnz: int = 0) -> int:
    """Memory estimate (bytes) for all-rows optimization when n_components >= 3, n_neighbors > 64, or sparse CSR."""
    k_shell = min(4 * max(1, k), max(1, N - 1))
    data_bytes = (12 * int(nnz) + 16 * N + 16 * D) if is_sparse else (4 * N * D)
    graph_bytes = N * (40 * k_shell + 32 * out_dim + 192)
    return int(data_bytes + graph_bytes + 256 * 1024 * 1024)


def free_memory(
    *,
    meminfo_path: str = "/proc/meminfo",
    cgroup_v2_dir: str = "/sys/fs/cgroup",
    cgroup_v1_dir: str = "/sys/fs/cgroup/memory",
    proc_cgroup_path: str = "/proc/self/cgroup",
) -> float:
    """Bytes of main memory that this process can still take; infinity where the system does not tell."""
    def number(path, key=None, scale=1.0):
        try:
            with open(path) as f:
                text = f.read()
            if key is None:
                return float(text.strip()) * scale
            for line in text.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") == key:
                    return float(parts[1]) * scale
            return None
        except (OSError, ValueError, IndexError):
            return None

    def _ancestors(root: str, sub: str) -> list[str]:
        parts = [p for p in sub.strip("/").split("/") if p]
        out = []
        while True:
            out.append(root if not parts else f"{root}/{'/'.join(parts)}")
            if not parts:
                break
            parts.pop()
        return out

    free = [number(meminfo_path, "MemAvailable", 1024.0)]
    v2_subs, v1_subs = [""], [""]
    try:
        with open(proc_cgroup_path) as f:
            for line in f:
                bits = line.strip().split(":", 2)
                if len(bits) != 3:
                    continue
                _, ctrl, path = bits
                if ctrl == "":
                    v2_subs.insert(0, path)
                elif "memory" in ctrl.split(","):
                    v1_subs.insert(0, path)
    except OSError:
        pass

    seen_v2: set[str] = set()
    for sub in v2_subs:
        for d in _ancestors(cgroup_v2_dir, sub):
            if d in seen_v2:
                continue
            seen_v2.add(d)
            limit = number(f"{d}/memory.max")
            used = number(f"{d}/memory.current")
            if limit is not None and used is not None and math.isfinite(limit):
                reclaim = number(f"{d}/memory.stat", "inactive_file") or 0.0
                free.append(max(0.0, limit - max(0.0, used - reclaim)))

    seen_v1: set[str] = set()
    for sub in v1_subs:
        for d in _ancestors(cgroup_v1_dir, sub):
            if d in seen_v1:
                continue
            seen_v1.add(d)
            lim1 = number(f"{d}/memory.limit_in_bytes")
            use1 = number(f"{d}/memory.usage_in_bytes")
            if lim1 is not None and use1 is not None and lim1 < 1e18:
                rec1 = (
                    number(f"{d}/memory.stat", "total_inactive_file")
                    or number(f"{d}/memory.stat", "inactive_file")
                    or 0.0
                )
                free.append(max(0.0, lim1 - max(0.0, use1 - rec1)))

    return min([f for f in free if f is not None], default=math.inf)

def _run_optimization(
    *,
    Y: xp.Tensor,
    N: int,
    out_dim: int,
    dev: xp.device,
    edge_src: xp.Tensor,
    edge_dst: xp.Tensor,
    edge_w: xp.Tensor,
    lm_idx: xp.Tensor,
    B_vals: xp.Tensor,
    lm_mass: xp.Tensor,
    lm_pts: xp.Tensor | None,
    B_tgt: xp.Tensor | None,
    has_patch: bool,
    W_p: xp.Tensor | None,
    Bp_mat: xp.Tensor | None,
    inv_m_norm: xp.Tensor | None,
    comp: float,
    target_comp: xp.Tensor | None,
    W_comp: xp.Tensor | None,
    n_total: int,
    n_early: int,
    ramp_steps: float,
    early_exag: float,
    gamma_macro: float,
    grid_size: int | None,
    core: bool,
    seed: int,
    warm_start: bool = False,
    self_stop_tol: float = 5e-4,
    mass_pt: xp.Tensor | None = None,
    B_mask: xp.Tensor | None = None,
    pop_state: dict | None = None,
) -> xp.Tensor:
    """Unified Phase-A/B particle-mesh Student-t KL + landmark/patch correlation optimizer.

    Shared identically by MERIDIAN._fit_reference() (cold start with Phase A) and
    _incremental._warm_relax_reference() (warm start in Phase B only).
    """
    is_cuda = dev.type == "cuda"
    use_global = gamma_macro > 0.0 and (pop_state is not None or (B_tgt is not None and lm_pts is not None))
    L = int(pop_state['L']) if pop_state is not None else (int(lm_pts.shape[0]) if lm_pts is not None else 0)

    if out_dim == 3:
        from ._nd import _fft_cauchy_repulsion_3d_impl
    elif out_dim > 3:
        from ._nd import rff_cauchy_repulsion_nd

    attraction = None
    landmarks = None
    if dev.type == "cpu" and out_dim in (2, 3):
        from ._spatial_cpu import Attraction, Landmarks, jacobs_step_cpu, lmc_grad_bal_cpu, lmc_pop_grad_cpu
        if edge_src.numel() > 0:
            attraction = Attraction(N, edge_src, edge_dst, edge_w)
        landmarks = Landmarks(lm_idx, B_vals, lm_mass)
    elif dev.type == "cpu":
        from ._spatial_cpu import jacobs_step_cpu, lmc_grad_bal_cpu, lmc_pop_grad_cpu

    cuda_att = None
    grad_att_buf = None
    g_pt_buf = None
    y_lm_buf = None
    sums3 = None
    B_tgt_T = None
    p_sums3 = None
    gz_buf = None
    patch_grad_2d_cuda = None
    bary_reduce_cuda = None
    bary_var_cuda = None
    bary_moments_cuda = None
    pop_grad_cuda = None
    _pop_moments_torch = None
    _pop_grad_torch = None
    if pop_state is not None:
        from ._population import compute_patch_moments_y_torch as _pop_moments_torch, compute_pop_grad_torch as _pop_grad_torch
    lmc_pop_grad_cpu = locals().get('lmc_pop_grad_cpu')
    inv_lm_mass = (1.0 / lm_mass.clamp_min(1e-8)).contiguous()
    if mass_pt is None:
        inv_lm_cnt = inv_lm_mass
    else:
        _lm_cnt = xp.zeros_like(lm_mass, dtype=xp.float64)
        _lm_cnt.index_add_(0, lm_idx.long().reshape(-1), B_vals.reshape(-1).double())
        inv_lm_cnt = (1.0 / _lm_cnt.clamp_min(1e-8)).float().contiguous()
    v_live_buf = xp.empty((int(lm_mass.shape[0]),), device=dev, dtype=Y.dtype) if (is_cuda and pop_state is not None) else None
    mom_live_buf = xp.empty((int(lm_mass.shape[0]), out_dim + 2), device=dev, dtype=xp.float64) if (is_cuda and pop_state is not None and out_dim <= 3 and int(lm_mass.shape[0]) <= 512) else None
    _pop_sum_offs = []
    _pop_sum_tot = 0
    if pop_state is not None:
        for _lv in pop_state['levels']:
            _pop_sum_offs.append(_pop_sum_tot)
            _pop_sum_tot += 3 * max(1, int(_lv['n_comp']))
    pop_sums = xp.zeros((max(3, _pop_sum_tot),), device=dev, dtype=xp.float64) if (is_cuda and pop_state is not None) else None
    _pop_sum_views = [pop_sums[_pop_sum_offs[i]:_pop_sum_offs[i] + 3 * max(1, int(lv['n_comp']))] for i, lv in enumerate(pop_state['levels'])] if (pop_sums is not None and pop_state is not None) else []
    g_pool_buf = xp.empty_like(Y) if (is_cuda and pop_state is not None and any(lv['cp'] is None for lv in pop_state['levels'][1:])) else None
    z_live_buf = xp.empty((int(lm_mass.shape[0]), out_dim), device=dev, dtype=Y.dtype) if is_cuda else None
    g_patch_buf = xp.empty((int(lm_mass.shape[0]), out_dim), device=dev, dtype=Y.dtype) if is_cuda else None
    B_vals_w = (B_vals * mass_pt.unsqueeze(1)).contiguous() if mass_pt is not None else B_vals
    w_frac = (mass_pt / mass_pt.sum().clamp_min(1e-12)).unsqueeze(1) if mass_pt is not None else None
    inv_mass_col = (1.0 / mass_pt.clamp_min(1e-6)).unsqueeze(1) if mass_pt is not None else None
    if is_cuda:
        from ._opt_cuda import (
            CudaAttraction,
            bary_reduce_cuda as _bary_reduce_cuda,
            bary_spread_cuda,
            bary_moments_cuda as _bary_moments_cuda,
            bary_var_cuda as _bary_var_cuda,
            jacobs_step_cuda,
            lmc_grad_bal_cuda,
            patch_grad_2d_cuda,
            pop_grad_cuda as _pop_grad_cuda,
        )
        bary_reduce_cuda = _bary_reduce_cuda
        bary_moments_cuda = _bary_moments_cuda
        bary_var_cuda = _bary_var_cuda
        pop_grad_cuda = _pop_grad_cuda
        if out_dim in (2, 3) and edge_src.numel() > 0:
            cuda_att = CudaAttraction(N, edge_src, edge_dst, edge_w)
            grad_att_buf = xp.empty_like(Y)
        if use_global and out_dim in (2, 3):
            g_pt_buf = xp.empty_like(Y)
            sums3 = xp.empty(3, device=dev, dtype=xp.float64)
            if lm_pts is not None:
                y_lm_buf = xp.empty((int(lm_pts.shape[0]), out_dim), device=dev, dtype=Y.dtype)
            B_tgt_T = B_tgt.T.contiguous() if (out_dim == 2 and B_tgt is not None and B_mask is None) else None
            p_sums3 = xp.empty(3, device=dev, dtype=xp.float64) if (out_dim == 2 and has_patch) else None
            gz_buf = xp.empty((int(W_p.shape[0]), 2), device=dev, dtype=Y.dtype) if (out_dim == 2 and has_patch and W_p is not None) else None


    vel = xp.zeros_like(Y)
    gains = xp.ones_like(Y)
    lr = max(float(N) / 12.0, 1.0)
    w_glob_eff = 4.8 * gamma_macro
    w_patch_eff = 1.5 * gamma_macro
    G_main_2d = _resolve_grid_size(grid_size, N, is_cuda)
    grid_3d = min(1024 if grid_size is None else int(grid_size), 64)
    box_cache: dict = {}

    mom_switch = min(15, n_total // 3) if warm_start else (n_early + 25)
    refresh_until = 20 if warm_start else (n_early + 60)
    stop_after = 20 if warm_start else (n_early + max(100, int(math.ceil(ramp_steps)) + 50))
    steady_after = max(mom_switch, refresh_until, (0 if warm_start else n_early + int(math.ceil(ramp_steps))))
    settled = 0
    can_graph = (
        is_cuda
        and out_dim in (2, 3)
        and B_mask is None
        and (comp == 0.0)
        and (bary_reduce_cuda is not None)
        and (pop_state is None or (bary_var_cuda is not None and pop_grad_cuda is not None and Y.dtype == xp.float32 and lm_idx.dtype == xp.int64))
        and ((cuda_att is not None or not edge_src.numel()) if xp.native() else not xp.cuda.is_current_stream_capturing())
    )
    cuda_graph: xp.cuda.CUDAGraph | None = None
    cuda_graph_ref: xp.cuda.CUDAGraph | None = None
    graph_failed = False
    graph_ref_failed = False
    refresh_only = None
    if can_graph and xp.native():
        from ._native.graph import Refresh
        refresh_only = Refresh()

    def _run_steady_phase_b_step(refresh_box: bool = False):
        if out_dim == 2:
            gr, _ = fft_cauchy_repulsion_2d(
                Y, grid_size=G_main_2d, beta_rep=1.0,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=refresh_box,
                exact_small=True,
            )
            zp3, mh3 = 1.0, 0.0
        else:
            gr, zp3, mh3, _ = _fft_cauchy_repulsion_3d_impl(
                Y, grid_size=grid_3d, beta_rep=1.0,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=False,
                exact_small=True,
            )
        use_p3m = out_dim == 3 and not core and (isinstance(mh3, xp.Tensor) or mh3 > 0.0)
        if cuda_att is not None:
            if use_p3m:
                z_den = zp3.clamp_min(1e-6) if isinstance(zp3, xp.Tensor) else xp.tensor(max(float(zp3), 1e-6), device=dev, dtype=xp.float32)
                rsc_vec = (-4.0 / z_den).reshape(1).contiguous()
                h3_vec = mh3.reshape(1).contiguous() if isinstance(mh3, xp.Tensor) else xp.tensor([float(mh3)], device=dev, dtype=xp.float32)
                cuda_att.with_cauchy_p3m_3d(Y, 4.0, 0.010, rsc_vec, h3_vec, grad_att_buf, gr)
            else:
                cuda_att(Y, 4.0, grad_att_buf, c_tail=0.010)
            grad_att_buf.add_(gr)
            g = grad_att_buf
        else:
            g = gr
        if inv_mass_col is not None:
            g.mul_(inv_mass_col)
        zl_pop = None
        if use_global:
            if pop_state is not None:
                if mom_live_buf is not None and bary_moments_cuda is not None and bary_moments_cuda(Y, lm_idx, B_vals, inv_lm_cnt, mom_live_buf, z_live_buf, v_live_buf, t_var=pop_state['t_var'], b2=0.0):
                    zl_pop = z_live_buf
                else:
                    zl_pop = bary_reduce_cuda(Y, lm_idx, B_vals, inv_lm_cnt, z_live_buf)
                    if zl_pop is None or not bary_var_cuda(Y, zl_pop, lm_idx, B_vals, inv_lm_cnt, v_live_buf, t_var=pop_state['t_var'], b2=0.0):
                        raise RuntimeError('bary_var_cuda failed inside steady Phase-B step')
                pop_sums.zero_()
                if not (len(pop_state['levels']) > 0 and pop_state['levels'][0]['cp'] is None):
                    g_pt_buf.zero_()
                for li_k, lv in enumerate(pop_state['levels']):
                    if lv['cp'] is not None and lv['n_comp'] <= 0:
                        continue
                    if lv['cp'] is not None:
                        ok_lv = pop_grad_cuda(Y, zl_pop, v_live_buf, lv['q_n'], lv['B_tgt'], lv['p_n'], _pop_sum_views[li_k], g_pt_buf, comp_pt=lv['cp'], comp_lm=lv['cl'], n_comp=lv['n_comp'], comp_off=lv.get('comp_off'), comp_cols=lv.get('comp_cols'), b2=pop_state['b2'], sw_sb=lv.get('sw_sb'), pt_w=lv['pt_w'], accum=(li_k > 0), zero_sums=False)
                        if not ok_lv:
                            raise RuntimeError('pop_grad_cuda failed inside steady Phase-B step')
                    else:
                        dst_b = g_pt_buf if li_k == 0 else g_pool_buf
                        ok_lv = pop_grad_cuda(Y, zl_pop, v_live_buf, lv['q_n'], lv['B_tgt'], lv['p_n'], _pop_sum_views[li_k], dst_b, b2=pop_state['b2'], sw_sb=lv.get('sw_sb'), zero_sums=False)
                        if not ok_lv:
                            raise RuntimeError('pop_grad_cuda failed inside steady Phase-B step')
                        if lv['pt_w'] is not None:
                            dst_b.mul_(lv['pt_w'])
                        if li_k > 0:
                            g_pt_buf.add_(dst_b)
                gp = g_pt_buf
            else:
                y_lm = xp.index_select(Y, 0, lm_pts, out=y_lm_buf)
                if B_tgt_T is not None:
                    ok_lmc = lmc_grad_bal_cuda(Y, y_lm, B_tgt_T, sums3, g_pt_buf, w_row=mass_pt, b_col=True)
                else:
                    ok_lmc = lmc_grad_bal_cuda(Y, y_lm, B_tgt, sums3, g_pt_buf, w_row=mass_pt)
                if not ok_lmc:
                    raise RuntimeError('lmc_grad_bal_cuda failed inside steady Phase-B step')
                gp = g_pt_buf
            gpb = bary_reduce_cuda(gp, lm_idx, B_vals_w, inv_lm_mass, g_patch_buf)
            bary_spread_cuda(gpb, lm_idx, B_vals, gp, alpha_self=0.5, alpha_spread=0.5)
            if w_frac is not None:
                gp.sub_((w_frac * gp).sum(dim=0, keepdim=True))
            else:
                gp.sub_(gp.mean(dim=0, keepdim=True))
            g.add_(gp, alpha=w_glob_eff)
            if has_patch and W_p is not None and Bp_mat is not None and inv_m_norm is not None:
                zl = zl_pop if (zl_pop is not None and mass_pt is None) else bary_reduce_cuda(Y, lm_idx, B_vals_w, inv_lm_mass, z_live_buf)
                if patch_grad_2d_cuda is not None and gz_buf is not None and p_sums3 is not None and patch_grad_2d_cuda(zl, W_p, Bp_mat, inv_m_norm, p_sums3, gz_buf):
                    gz = gz_buf
                else:
                    zn = (zl * zl).sum(dim=1)
                    if zl.device.type == "cpu":
                        from ._host.ops import mm_bt
                        zdot = mm_bt(zl, zl)
                    else:
                        zdot = zl @ zl.T
                    rz_d = xp.sqrt((zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * zdot).clamp_min_(0.0) + 1e-6)
                    az = xp.sqrt(rz_d + 1e-2)
                    if zl.is_cuda:
                        az_c = az - (W_p * az).sum()
                        sz = xp.sqrt((W_p * az_c.square()).sum() + 1e-12)
                        rc = (W_p * az_c * Bp_mat).sum() / sz
                    else:
                        from ._host.ops import det_sum
                        az_c = az - det_sum(W_p * az)
                        sz = xp.sqrt(det_sum(W_p * az_c.square()) + 1e-12)
                        rc = det_sum(W_p * az_c * Bp_mat) / sz
                    wz = (-W_p * (Bp_mat - rc * (az_c / sz))) / (az * (rz_d + 1e-2))
                    wzl = mm_bt(wz, zl.T.contiguous()) if zl.device.type == "cpu" else (wz @ zl)
                    gz = (wz.sum(dim=1, keepdim=True) * zl - wzl) * inv_m_norm
                bary_spread_cuda(gz, lm_idx, B_vals, g, alpha_self=1.0, alpha_spread=w_patch_eff)
        jacobs_step_cuda(Y, vel, gains, g.contiguous(), lr, 0.8)
        if w_frac is not None:
            Y.sub_((w_frac * Y).sum(dim=0, keepdim=True))
        else:
            Y.sub_(Y.mean(dim=0, keepdim=True))

    has_exact_cuda = False
    if is_cuda and out_dim == 2 and (not core) and Y.dtype == xp.float32:
        from ._opt_cuda import _get_driver
        has_exact_cuda = _get_driver() is not None
    Y = Y.contiguous()
    for epoch in range(1, n_total + 1):
        if refresh_only is not None and epoch > refresh_until:
            refresh_only.clear()
            refresh_only = None
        if not warm_start and epoch == n_early + 1:
            vel.zero_()
            gains.fill_(1.0)
        phase_b = True if warm_start else (epoch > n_early)
        att_scale = 4.0 if phase_b else (4.0 * early_exag)
        c_tail = 0.010 if phase_b else 0.0
        mom = 0.5 if epoch <= mom_switch else 0.8
        use_exact_2d = (N <= 16384) if has_exact_cuda else (is_cuda and out_dim == 2 and (not core) and N <= 3072)
        refresh = (epoch <= refresh_until) or ((not use_exact_2d) and ((epoch % 8) == 1))
        if can_graph and epoch > steady_after and refresh and out_dim == 2 and (not graph_ref_failed) and ("origin" in box_cache) and ("_ker_fft" in box_cache):
            ran_ref = False
            if cuda_graph_ref is not None:
                with xp.cuda.device(dev):
                    cuda_graph_ref.replay()
                ran_ref = True
            elif xp.native():
                from ._native.graph import steady
                cuda_graph_ref = steady(_run_steady_phase_b_step, refresh_box=True)
                graph_ref_failed = cuda_graph_ref is None
                ran_ref = True
            else:
                s_cap = None
                try:
                    from ._opt_cuda import _get_driver
                    if _get_driver() is None or (cuda_att is None and edge_src.numel() > 0):
                        raise RuntimeError("CUDA graph unavailable")
                    with xp.cuda.device(dev):
                        g_pool, s_cap = _get_cuda_graph_ctx(dev)
                        s_cap.wait_stream(xp.cuda.current_stream(dev))
                        with xp.cuda.stream(s_cap):
                            _run_steady_phase_b_step(refresh_box=True)
                        xp.cuda.current_stream(dev).wait_stream(s_cap)
                        ran_ref = True
                        g_cap = xp.cuda.CUDAGraph()
                        with xp.cuda.stream(s_cap):
                            g_cap.capture_begin(pool=g_pool)
                            try:
                                _run_steady_phase_b_step(refresh_box=True)
                            finally:
                                g_cap.capture_end()
                        cuda_graph_ref = g_cap
                except RuntimeError:
                    if s_cap is not None:
                        xp.cuda.current_stream(dev).wait_stream(s_cap)
                    graph_ref_failed = True
                    cuda_graph_ref = None
            if ran_ref:
                if self_stop_tol > 0.0 and epoch >= stop_after and (epoch % 10) == 0:
                    if w_frac is not None:
                        v_rms = float(xp.sqrt((w_frac.squeeze(1) * (vel * vel).sum(dim=1)).sum()).item())
                        y_rms = max(float(xp.sqrt((w_frac.squeeze(1) * (Y * Y).sum(dim=1)).sum()).item()), 1e-6)
                    else:
                        v_rms = float(xp.sqrt((vel * vel).sum(dim=1).mean()).item())
                        y_rms = max(float(xp.sqrt((Y * Y).sum(dim=1).mean()).item()), 1e-6)
                    if (v_rms / y_rms) < self_stop_tol:
                        settled += 1
                        if settled >= 3:
                            break
                    else:
                        settled = 0
                continue
        if can_graph and (not graph_failed) and (not refresh) and epoch > steady_after:
            ran_step = False
            if cuda_graph is not None:
                with xp.cuda.device(dev):
                    cuda_graph.replay()
                ran_step = True
            elif xp.native():
                from ._native.graph import steady
                cuda_graph = steady(_run_steady_phase_b_step, refresh_box=False)
                graph_failed = cuda_graph is None
                ran_step = True
            else:
                s_cap = None
                try:
                    # Capture on a dedicated non-default stream (required by PyTorch CUDAGraph API)
                    from ._opt_cuda import _get_driver
                    if _get_driver() is None or (cuda_att is None and edge_src.numel() > 0):
                        raise RuntimeError("CUDA graph unavailable")
                    with xp.cuda.device(dev):
                        g_pool, s_cap = _get_cuda_graph_ctx(dev)
                        s_cap.wait_stream(xp.cuda.current_stream(dev))
                        with xp.cuda.stream(s_cap):
                            _run_steady_phase_b_step()
                        xp.cuda.current_stream(dev).wait_stream(s_cap)
                        ran_step = True
                        g_cap = xp.cuda.CUDAGraph()
                        with xp.cuda.stream(s_cap):
                            g_cap.capture_begin(pool=g_pool)
                            try:
                                _run_steady_phase_b_step()
                            finally:
                                g_cap.capture_end()
                        cuda_graph = g_cap
                except RuntimeError:
                    if s_cap is not None:
                        xp.cuda.current_stream(dev).wait_stream(s_cap)
                    graph_failed = True
                    cuda_graph = None
            if ran_step:
                if self_stop_tol > 0.0 and epoch >= stop_after and (epoch % 10) == 0:
                    if w_frac is not None:
                        v_rms = float(xp.sqrt((w_frac.squeeze(1) * (vel * vel).sum(dim=1)).sum()).item())
                        y_rms = max(float(xp.sqrt((w_frac.squeeze(1) * (Y * Y).sum(dim=1)).sum()).item()), 1e-6)
                    else:
                        v_rms = float(xp.sqrt((vel * vel).sum(dim=1).mean()).item())
                        y_rms = max(float(xp.sqrt((Y * Y).sum(dim=1).mean()).item()), 1e-6)
                    if (v_rms / y_rms) < self_stop_tol:
                        settled += 1
                        if settled >= 3:
                            break
                    else:
                        settled = 0
                continue

        # (a) Repulsion: exact O(N^2) GEMM for small N on CUDA, robust quantile FFT mesh above
        mesh_h3 = 0.0
        z_part3 = 1.0
        if out_dim == 2:
            G_cur = G_main_2d if phase_b else min(128, G_main_2d)
            if refresh_only is not None and refresh and not use_exact_2d:
                grad_rep = refresh_only(fft_cauchy_repulsion_2d, Y, G_cur, box_cache, mass_pt, core)
            else:
                grad_rep, _ = fft_cauchy_repulsion_2d(
                    Y, grid_size=G_cur, beta_rep=1.0,
                    mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=refresh,
                    exact_small=True,
                )
        elif out_dim == 3:
            G_cur3 = grid_3d if phase_b else min(32, grid_3d)
            grad_rep, z_part3, mesh_h3, _ = _fft_cauchy_repulsion_3d_impl(
                Y, grid_size=G_cur3, beta_rep=1.0,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=refresh,
                exact_small=True,
            )
        else:
            grad_rep, _ = rff_cauchy_repulsion_nd(
                Y, beta_rep=1.0, mass_pt=mass_pt, seed=seed, epoch=epoch,
            )

        # (b) Exact Student-t + coercive pseudo-Huber k-NN attraction (+ 3D Cauchy P3M correction)
        use_p3m_3d = (
            phase_b
            and out_dim == 3
            and not core
            and (isinstance(mesh_h3, xp.Tensor) or mesh_h3 > 0.0)
        )
        if edge_src.numel() == 0:
            grad_att = xp.zeros_like(Y)
        elif attraction is not None:
            if use_p3m_3d:
                p3m_scale = -4.0 / max(float(z_part3), 1e-6)
                grad_att, grad_p3m = attraction.with_cauchy_p3m_3d(
                    Y, att_scale, c_tail, p3m_scale, float(mesh_h3),
                )
                grad_rep = grad_rep + grad_p3m
            else:
                grad_att = attraction(Y, att_scale, c_tail=c_tail)
        elif cuda_att is not None:
            Y_c = Y.contiguous()
            if use_p3m_3d:
                z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, xp.Tensor) else xp.tensor(max(float(z_part3), 1e-6), device=dev, dtype=xp.float32)
                rsc_vec = (-4.0 / z_den).reshape(1).contiguous()
                h3_vec = mesh_h3.reshape(1).contiguous() if isinstance(mesh_h3, xp.Tensor) else xp.tensor([float(mesh_h3)], device=dev, dtype=xp.float32)
                ok_att = cuda_att.with_cauchy_p3m_3d(Y_c, att_scale, c_tail, rsc_vec, h3_vec, grad_att_buf, grad_rep)
            else:
                ok_att = cuda_att(Y_c, att_scale, grad_att_buf, c_tail=c_tail)
            if ok_att:
                grad_att = grad_att_buf
            else:
                diff_e = Y[edge_src] - Y[edge_dst]
                r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
                inv_e = 1.0 / (1.0 + r2_e)
                f_e = (att_scale * edge_w.unsqueeze(1) * (inv_e + c_tail * xp.sqrt(inv_e))) * diff_e
                grad_att = xp.zeros_like(Y).index_add_(0, edge_src, f_e)
                if use_p3m_3d:
                    invh_e = 1.0 / (1.0 + mesh_h3 * mesh_h3 + r2_e)
                    z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, xp.Tensor) else max(float(z_part3), 1e-6)
                    grad_rep.index_add_(0, edge_src, ((-4.0 / z_den) * (inv_e * inv_e - invh_e * invh_e)) * diff_e)
        else:
            diff_e = Y[edge_src] - Y[edge_dst]
            r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
            inv_e = 1.0 / (1.0 + r2_e)
            f_e = (att_scale * edge_w.unsqueeze(1) * (inv_e + c_tail * xp.sqrt(inv_e))) * diff_e
            grad_att = xp.zeros_like(Y).index_add_(0, edge_src, f_e)
            if use_p3m_3d:
                invh_e = 1.0 / (1.0 + mesh_h3 * mesh_h3 + r2_e)
                z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, xp.Tensor) else max(float(z_part3), 1e-6)
                grad_rep.index_add_(0, edge_src, ((-4.0 / z_den) * (inv_e * inv_e - invh_e * invh_e)) * diff_e)

        grad = grad_att + grad_rep
        if inv_mass_col is not None:
            # Exact Wasserstein-2 (mass-metric) natural-gradient preconditioning:
            # divides the local KL gradient (proportional to mass_pt) by mass_pt so dense
            # and rare atlas atoms share uniform O(1/A) step sizes under lr = A / 12.
            grad.mul_(inv_mass_col)

        # (c) Unified Coherent Point-to-Landmark & Mass-Weighted Patch-Centroid Correlation
        if phase_b and use_global:
            ramp = 1.0 if warm_start else min(1.0, float(epoch - n_early) / ramp_steps)
            zl_p = None
            if pop_state is not None:
                Yc_p = Y.contiguous()
                g_pt = None
                if is_cuda and g_pt_buf is not None and bary_reduce_cuda is not None and bary_var_cuda is not None and pop_grad_cuda is not None and out_dim in (2, 3) and Yc_p.dtype == xp.float32 and lm_idx.dtype == xp.int64:
                    if mom_live_buf is not None and bary_moments_cuda is not None and bary_moments_cuda(Yc_p, lm_idx, B_vals, inv_lm_cnt, mom_live_buf, z_live_buf, v_live_buf, t_var=pop_state['t_var'], b2=0.0):
                        zl_p = z_live_buf; ok_mom = True
                    else:
                        zl_p = bary_reduce_cuda(Yc_p, lm_idx, B_vals, inv_lm_cnt, z_live_buf)
                        ok_mom = zl_p is not None and bary_var_cuda(Yc_p, zl_p, lm_idx, B_vals, inv_lm_cnt, v_live_buf, t_var=pop_state['t_var'], b2=0.0)
                    if ok_mom:
                        pop_sums.zero_()
                        if not (len(pop_state['levels']) > 0 and pop_state['levels'][0]['cp'] is None):
                            g_pt_buf.zero_()
                        ok_all = True
                        for li_k, lv in enumerate(pop_state['levels']):
                            if lv['cp'] is not None and lv['n_comp'] <= 0:
                                continue
                            if lv['cp'] is not None:
                                if not pop_grad_cuda(Yc_p, zl_p, v_live_buf, lv['q_n'], lv['B_tgt'], lv['p_n'], _pop_sum_views[li_k], g_pt_buf, comp_pt=lv['cp'], comp_lm=lv['cl'], n_comp=lv['n_comp'], comp_off=lv.get('comp_off'), comp_cols=lv.get('comp_cols'), b2=pop_state['b2'], sw_sb=lv.get('sw_sb'), pt_w=lv['pt_w'], accum=(li_k > 0), zero_sums=False):
                                    ok_all = False
                                    break
                            else:
                                dst_b = g_pt_buf if li_k == 0 else g_pool_buf
                                if not pop_grad_cuda(Yc_p, zl_p, v_live_buf, lv['q_n'], lv['B_tgt'], lv['p_n'], _pop_sum_views[li_k], dst_b, b2=pop_state['b2'], sw_sb=lv.get('sw_sb'), zero_sums=False):
                                    ok_all = False
                                    break
                                if lv['pt_w'] is not None:
                                    dst_b.mul_(lv['pt_w'])
                                if li_k > 0:
                                    g_pt_buf.add_(dst_b)
                        if ok_all:
                            g_pt = g_pt_buf
                if g_pt is None:
                    zl_t, vl_t = _pop_moments_torch(Yc_p, lm_idx, B_vals, inv_lm_cnt, t_var=pop_state['t_var'], b2=0.0)
                    g_acc = xp.zeros_like(Yc_p)
                    use_cpu_k = (dev.type == "cpu" and lmc_pop_grad_cpu is not None and (not pop_state['col_major']))
                    for lv in pop_state['levels']:
                        if lv['cp'] is not None and lv['n_comp'] <= 0:
                            continue
                        if use_cpu_k:
                            gl = lmc_pop_grad_cpu(Yc_p, zl_t, vl_t, lv['q_n'], lv['B_tgt'], lv['p_n'], comp_pt=lv['cp'], comp_lm=lv['cl'], n_comp=lv['n_comp'], comp_off=lv.get('comp_off'), comp_cols=lv.get('comp_cols'), b2=pop_state['b2'])
                        else:
                            gl = _pop_grad_torch(Yc_p, zl_t, vl_t, lv['q_n'], lv['B_tgt'], lv['p_n'], col_major=pop_state['col_major'], comp_pt=lv['cp'], comp_lm=lv['cl'], n_comp=lv['n_comp'], b2=pop_state['b2'])
                        if lv['pt_w'] is not None:
                            gl.mul_(lv['pt_w'])
                        g_acc.add_(gl)
                    g_pt = g_acc
            elif (Y_lm := Y[lm_pts].contiguous()) is not None and B_mask is not None:
                # Exact masked landmark correlation for disconnected precomputed graphs:
                # unreachable pairs are strictly excluded from mu_a, sig_a, r_c, and g_pt.
                diff_l = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
                R_l = xp.sqrt((diff_l * diff_l).sum(dim=-1) + 1e-6)
                A_l = xp.sqrt(R_l + 1e-2)
                mf = B_mask.to(xp.float32)
                _ms = (lambda t: t.sum()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_sum"]).det_sum
                cnt_m = _ms(mf).clamp_min(1.0)
                mu_a = _ms(A_l * mf) / cnt_m
                A_c = (A_l - mu_a) * mf
                sig_a = xp.sqrt(_ms(A_c * A_c) / cnt_m + 1e-12)
                r_c = (_ms(A_c * B_tgt) / cnt_m) / sig_a
                w_l = (-(B_tgt - r_c * (A_c / sig_a)) * mf / cnt_m) / (2.0 * A_l * (R_l + 1e-2))
                g_pt = (w_l.unsqueeze(-1) * diff_l).sum(dim=1)
            elif is_cuda and g_pt_buf is not None and (lmc_grad_bal_cuda(Y.contiguous(), Y_lm, B_tgt_T, sums3, g_pt_buf, w_row=mass_pt, b_col=True) if B_tgt_T is not None else lmc_grad_bal_cuda(Y.contiguous(), Y_lm, B_tgt, sums3, g_pt_buf, w_row=mass_pt)):
                g_pt = g_pt_buf
            elif dev.type == "cpu":
                g_pt = lmc_grad_bal_cpu(Y.contiguous(), Y_lm, B_tgt, w_row=mass_pt)
            else:
                diff_l = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
                R_l = xp.sqrt((diff_l * diff_l).sum(dim=-1) + 1e-6)
                A_l = xp.sqrt(R_l + 1e-2)
                if w_frac is not None:
                    wf2 = w_frac / float(L)
                    mu_a = (wf2 * A_l).sum()
                    A_c = A_l - mu_a
                    sig_a = xp.sqrt((wf2 * (A_c * A_c)).sum() + 1e-12)
                    r_c = (wf2 * A_c * B_tgt).sum() / sig_a
                else:
                    A_c = A_l - A_l.mean()
                    sig_a = xp.sqrt((A_c * A_c).mean() + 1e-12)
                    r_c = (A_c * B_tgt).mean() / sig_a
                # Under Wasserstein-2 preconditioning (dividing by mass_pt), row weight cancels.
                w_l = (-(B_tgt - r_c * (A_c / sig_a)) / float(N * L)) / (2.0 * A_l * (R_l + 1e-2))
                g_pt = (w_l.unsqueeze(-1) * diff_l).sum(dim=1)

            if is_cuda:
                g_patch_b = bary_reduce_cuda(g_pt, lm_idx, B_vals_w, inv_lm_mass, g_patch_buf)
                if g_patch_b is None:
                    g_patch_b = _compute_barycenters(g_pt, lm_idx, B_vals_w, lm_mass)
                if bary_spread_cuda(g_patch_b, lm_idx, B_vals, g_pt, alpha_self=0.5, alpha_spread=0.5):
                    g_mac = g_pt
                else:
                    g_mac = 0.5 * g_pt + 0.5 * (B_vals.unsqueeze(2) * g_patch_b[lm_idx]).sum(dim=1)
            elif landmarks is not None and mass_pt is None:
                g_patch_b = landmarks.reduce(g_pt)
                g_mac = 0.5 * g_pt + 0.5 * landmarks.spread(g_patch_b)
            else:
                g_patch_b = _compute_barycenters(g_pt, lm_idx, B_vals_w, lm_mass)
                g_mac = 0.5 * g_pt + 0.5 * (B_vals.unsqueeze(2) * g_patch_b[lm_idx]).sum(dim=1)
            if w_frac is not None:
                g_mac.sub_((w_frac * g_mac).sum(dim=0, keepdim=True))
            else:
                g_mac.sub_(g_mac.mean(dim=0, keepdim=True))
            grad.add_(g_mac, alpha=w_glob_eff * (1.0 - comp) * ramp)

            if has_patch and W_p is not None and Bp_mat is not None and inv_m_norm is not None:
                if is_cuda:
                    Z_live = zl_p if (zl_p is not None and mass_pt is None) else bary_reduce_cuda(Y, lm_idx, B_vals_w, inv_lm_mass, z_live_buf)
                    if Z_live is None:
                        Z_live = _compute_barycenters(Y, lm_idx, B_vals_w, lm_mass)
                elif landmarks is not None and mass_pt is None:
                    Z_live = landmarks.reduce(Y)
                else:
                    Z_live = _compute_barycenters(Y, lm_idx, B_vals_w, lm_mass)
                if patch_grad_2d_cuda is not None and gz_buf is not None and p_sums3 is not None and patch_grad_2d_cuda(Z_live, W_p, Bp_mat, inv_m_norm, p_sums3, gz_buf):
                    gZ_pt = gz_buf
                else:
                    zn = (Z_live * Z_live).sum(dim=1)
                    if Z_live.device.type == "cpu":
                        from ._host.ops import mm_bt
                        zldot = mm_bt(Z_live, Z_live)
                    else:
                        zldot = Z_live @ Z_live.T
                    Rz = xp.sqrt((zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * zldot).clamp_min_(0.0) + 1e-6)
                    Az = xp.sqrt(Rz + 1e-2)
                    if Z_live.is_cuda:
                        Az_c = Az - (W_p * Az).sum()
                        sig_z = xp.sqrt((W_p * Az_c.square()).sum() + 1e-12)
                        rz = (W_p * Az_c * Bp_mat).sum() / sig_z
                    else:
                        from ._host.ops import det_sum
                        Az_c = Az - det_sum(W_p * Az)
                        sig_z = xp.sqrt(det_sum(W_p * Az_c.square()) + 1e-12)
                        rz = det_sum(W_p * Az_c * Bp_mat) / sig_z
                    wz = (-W_p * (Bp_mat - rz * (Az_c / sig_z))) / (Az * (Rz + 1e-2))
                    wzl_l = mm_bt(wz, Z_live.T.contiguous()) if Z_live.device.type == "cpu" else (wz @ Z_live)
                    gZ = wz.sum(dim=1, keepdim=True) * Z_live - wzl_l
                    gZ_pt = gZ * inv_m_norm
                if is_cuda and bary_spread_cuda(gZ_pt, lm_idx, B_vals, grad, alpha_self=1.0, alpha_spread=w_patch_eff * ramp):
                    pass
                elif landmarks is not None:
                    grad.add_(landmarks.spread(gZ_pt), alpha=w_patch_eff * ramp)
                else:
                    grad.add_((B_vals.unsqueeze(2) * gZ_pt[lm_idx]).sum(dim=1), alpha=w_patch_eff * ramp)

                if comp > 0.0 and target_comp is not None and W_comp is not None:
                    g_mc, _ = _macro_cauchy_grad(Z_live, target_comp, W_comp)
                    g_mc_z = g_mc * inv_m_norm
                    if is_cuda and bary_spread_cuda(g_mc_z, lm_idx, B_vals, grad, alpha_self=1.0, alpha_spread=6.0 * comp * gamma_macro * ramp):
                        pass
                    elif landmarks is not None:
                        grad.add_(landmarks.spread(g_mc_z), alpha=6.0 * comp * gamma_macro * ramp)
                    else:
                        grad.add_((B_vals.unsqueeze(2) * g_mc_z[lm_idx]).sum(dim=1), alpha=6.0 * comp * gamma_macro * ramp)

        # (d) Exact Jacobs adaptive-gain momentum update
        lr_cur = (0.5 * lr) if not phase_b else lr
        if is_cuda:
            Y = Y.contiguous()
            if not jacobs_step_cuda(Y, vel, gains, grad.contiguous(), lr_cur, mom):
                same = (grad * vel) < 0.0
                gains = xp.where(same, gains + 0.2, gains * 0.8).clamp_min(0.01)
                vel = mom * vel - lr_cur * (gains * grad)
                Y = Y + vel
        elif dev.type == "cpu":
            jacobs_step_cpu(Y, vel, gains, grad, lr_cur, mom)
        else:
            same = (grad * vel) < 0.0
            gains = xp.where(same, gains + 0.2, gains * 0.8).clamp_min(0.01)
            vel = mom * vel - lr_cur * (gains * grad)
            Y = Y + vel
        if w_frac is not None:
            Y.sub_((w_frac * Y).sum(dim=0, keepdim=True))
        else:
            Y.sub_(Y.mean(dim=0, keepdim=True))

        # (e) Dimensionless self-stopping convergence test (checked every 10 epochs -> zero per-epoch sync)
        if self_stop_tol > 0.0 and epoch >= stop_after and (epoch % 10) == 0:
            if w_frac is not None:
                v_rms = float(xp.sqrt((w_frac.squeeze(1) * (vel * vel).sum(dim=1)).sum()).item())
                y_rms = max(float(xp.sqrt((w_frac.squeeze(1) * (Y * Y).sum(dim=1)).sum()).item()), 1e-6)
            else:
                v_rms = float(xp.sqrt((vel * vel).sum(dim=1).mean()).item())
                y_rms = max(float(xp.sqrt((Y * Y).sum(dim=1).mean()).item()), 1e-6)
            if (v_rms / y_rms) < self_stop_tol:
                settled += 1
                if settled >= 3:
                    break
            else:
                settled = 0

    if cuda_graph is not None:
        with xp.cuda.device(dev):
            cuda_graph.reset()
        cuda_graph = None
    if cuda_graph_ref is not None:
        with xp.cuda.device(dev):
            cuda_graph_ref.reset()
        cuda_graph_ref = None
    return Y


class MERIDIAN:
    """MERIDIAN: Universal Multi-Scale Particle-Mesh Manifold Embedding."""

    def __init__(
        self,
        n_neighbors: int = 15,
        n_components: int = 2,
        n_macro: int | None = None,
        n_ivf: int = 1024,
        atlas_size: int = 200_000,
        core: bool = False,
        gamma_macro: float = 1.0,
        early_exag: float = 12.0,
        init_radius: float = 1.0,
        grid_size: int | None = None,
        n_epochs: int = 700,
        init: str = "pca",
        n_probe: int = 32,
        alpha_seed: float = 0.5,
        use_geodesic: bool = True,
        metric: str = "euclidean",
        compression: float = 0.0,
        seed: int = 42,
        device: str = "auto",
        n_jobs: int | None = None,
    ):
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or int(n_components) < 2:
            raise ValueError(f"n_components must be an integer >= 2, got {n_components!r}")
        if atlas_size < 4:
            raise ValueError(f"atlas_size must be >= 4, got {atlas_size}")
        if grid_size is not None and grid_size < 4:
            raise ValueError(f"grid_size must be >= 4, got {grid_size}")
        if not (0.0 <= float(compression) < 1.0):
            raise ValueError(f"compression must be in [0, 1), got {compression}")
        if n_jobs is not None:
            if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or (int(n_jobs) != -1 and int(n_jobs) < 1):
                raise ValueError(f"n_jobs must be None, -1, or a positive integer, got {n_jobs!r}")
            n_jobs = int(n_jobs)
        self.n_neighbors = n_neighbors
        self.n_components = int(n_components)
        self.n_macro = n_macro
        self.n_ivf = n_ivf
        self.atlas_size = int(atlas_size)
        self.core = core
        self.gamma_macro = gamma_macro
        self.early_exag = early_exag
        self.init_radius = init_radius
        self.grid_size = grid_size
        self.n_epochs = n_epochs
        self.init = init
        self.n_probe = n_probe
        self.alpha_seed = alpha_seed
        self.use_geodesic = use_geodesic
        self.metric = validate_metric(metric)
        self.compression = float(compression)
        self.seed = seed
        self.device = device
        self.device_str = device
        self.n_jobs = n_jobs

    def get_params(self, deep: bool = True) -> dict:
        """Return constructor parameters for scikit-learn Pipeline/clone compatibility."""
        del deep
        return {
            "n_neighbors": self.n_neighbors,
            "n_components": self.n_components,
            "n_macro": self.n_macro,
            "n_ivf": self.n_ivf,
            "atlas_size": self.atlas_size,
            "core": self.core,
            "gamma_macro": self.gamma_macro,
            "early_exag": self.early_exag,
            "init_radius": self.init_radius,
            "grid_size": self.grid_size,
            "n_epochs": self.n_epochs,
            "init": self.init,
            "n_probe": self.n_probe,
            "alpha_seed": self.alpha_seed,
            "use_geodesic": self.use_geodesic,
            "metric": self.metric,
            "compression": self.compression,
            "seed": self.seed,
            "device": getattr(self, "device", self.device_str),
            "n_jobs": getattr(self, "n_jobs", None),
        }

    def set_params(self, **params) -> "MERIDIAN":
        """Set estimator parameters in place (scikit-learn compatible)."""
        valid = self.get_params(deep=False)
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for MERIDIAN.")
            if key == "n_jobs" and value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or (int(value) != -1 and int(value) < 1):
                    raise ValueError(f"n_jobs must be None, -1, or a positive integer, got {value!r}")
                value = int(value)
            elif key == "metric":
                value = validate_metric(value)
            elif key == "n_components":
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 2:
                    raise ValueError(f"n_components must be an integer >= 2, got {value!r}")
                value = int(value)
            elif key == "n_neighbors":
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
                    raise ValueError(f"n_neighbors must be >= 1, got {value!r}")
                value = int(value)
            elif key == "atlas_size":
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 4:
                    raise ValueError(f"atlas_size must be >= 4, got {value!r}")
                value = int(value)
            elif key == "grid_size" and value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 4:
                    raise ValueError(f"grid_size must be >= 4, got {value!r}")
                value = int(value)
            elif key == "compression":
                if not (0.0 <= float(value) < 1.0):
                    raise ValueError(f"compression must be in [0, 1), got {value!r}")
                value = float(value)
            elif key == "n_macro" and value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 2:
                    raise ValueError(f"n_macro must be None or an integer >= 2, got {value!r}")
                value = int(value)
            elif key == "n_epochs":
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
                    raise ValueError(f"n_epochs must be >= 1, got {value!r}")
                value = int(value)
            setattr(self, key, value)
            if key == "device":
                self.device_str = value
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Report fitted state for scikit-learn >= 1.6 Pipeline.transform() / check_is_fitted()."""
        return hasattr(self, "embedding_")

    def __sklearn_tags__(self):
        """Return scikit-learn >= 1.6 estimator tags without making scikit-learn a hard dependency."""
        try:
            from sklearn.utils._tags import InputTags, Tags, TargetTags, TransformerTags
            return Tags(
                estimator_type="transformer",
                target_tags=TargetTags(required=False),
                transformer_tags=TransformerTags(),
                input_tags=InputTags(sparse=True, two_d_array=True),
            )
        except Exception:
            return None

    @property
    @xp.entry
    def _shift_ref(self) -> xp.Tensor:
        """Lazily computed open-space offsets (only materialized on demand or for edgeless precomputed rows)."""
        val = self.__dict__.get("_shift_ref_cache")
        if val is None:
            dev = get_device(self.device_str)
            Y_ref = self._Y_ref.to(dev)
            assign = self.__dict__.get("_macro_assign_ref")
            if assign is not None:
                patch = assign.to(dev)
                n_patch = int(self._Z_ref.shape[0])
            elif hasattr(self, "_macro_centroids") and self._macro_centroids is not None and hasattr(self, "_X_ref") and self._X_ref is not None:
                X = self._X_ref.to(dev)
                mc = self._macro_centroids.to(dev)
                patch = xp.cat([xp.cdist(X[i:i + 8192], mc).argmin(1) for i in range(0, len(X), 8192)])
                n_patch = len(mc)
            else:
                patch = xp.zeros(len(Y_ref), device=dev, dtype=xp.long)
                n_patch = 1
            val = fit_open_space(Y_ref, patch, n_patch).detach().cpu()
            self.__dict__["_shift_ref_cache"] = val
        return val

    @_shift_ref.setter
    def _shift_ref(self, value: xp.Tensor | None) -> None:
        self.__dict__["_shift_ref_cache"] = value

    @xp.entry
    def fit(self, X, y=None) -> "MERIDIAN":
        del y
        from ._pbx import is_pbx_source, load_pbx_with_provenance
        self._pbx_latent_fingerprint_ = None
        if is_pbx_source(X):
            X, _pbx_prov = load_pbx_with_provenance(X)
            self._pbx_latent_fingerprint_ = _pbx_prov["latent_fingerprint"]
        metric = validate_metric(getattr(self, "metric", "euclidean"))
        self.fit_backend_ = "native" if xp.native() else ("native" if self._every_row_device().type == "cuda" else "cpu")
        self.fit_route_ = {"rows": "all", "reason": None}
        if metric == "precomputed":
            from . import _host
            n_rows = int(X.shape[0]) if hasattr(X, "shape") and len(X.shape) >= 1 else None
            with _host.use_threads(getattr(self, "n_jobs", None), n_rows=n_rows):
                return self._fit_reference(X, atlas=False)

        is_backed = _is_backed_dataset(X)
        if _is_sparse(X) or is_backed:
            if len(X.shape) != 2:
                raise ValueError(f"Expected 2D sparse matrix (N, D), got shape {X.shape}")
        else:
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError(f"Expected 2D array (N, D), got shape {X.shape}")
        _validate_real_dtype(X, "X")
        if X.shape[1] == 0:
            raise ValueError("Input must have at least 1 feature (got 0).")
        if X.shape[0] < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={X.shape[0]}")
        from . import _host
        with _host.use_threads(getattr(self, "n_jobs", None), n_rows=int(X.shape[0])):
            return self._fit_rows(_materialize_backed(X) if is_backed and X.shape[0] > self.atlas_size else X)

    def _fit_rows(self, X) -> "MERIDIAN":
        """Optimise every row under the law of `_allrows`, if it covers the options and the memory allows.

        Otherwise the direct fit takes up to atlas_size rows, and of more rows atlas_size landmarks are fitted.
        fit_route_ tells whether all rows were optimised, and why not under that law.
        """
        from .megascale import fit_meridian_megascale

        N = int(X.shape[0])
        self._fit_streamed = False
        reason = self._optimize_every_row(X)
        self.fit_backend_ = "native" if xp.native() else ("native" if self._every_row_device().type == "cuda" else "cpu")
        self.fit_route_ = {"rows": "all", "reason": reason}
        if reason is None:
            if self._fit_streamed:
                self.fit_route_["streamed"] = True
            return self
        if N <= self.atlas_size:
            if "need about" in reason or "memory" in reason or "crowding" in reason:
                warnings.warn(
                    f"{reason[0].upper()}{reason[1:]}; falling back to the direct reference optimizer instead.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            self._fit_reference(X, atlas=False)
            return self
        if "need about" in reason or "memory" in reason or "crowding" in reason:
            warnings.warn(f"{reason[0].upper()}{reason[1:]}; fitting {self.atlas_size:,} landmarks and projecting the other rows instead.",
                          RuntimeWarning, stacklevel=3)
        fit_meridian_megascale(self, X, atlas_size=self.atlas_size)
        self.fit_route_["rows"] = "landmarks"
        return self

    def _every_row_device(self) -> xp.device:
        """Return the host if the CUDA driver cannot launch the every-row kernels."""
        from ._opt_cuda import _get_driver

        dev = get_device(self.device_str)
        return xp.device("cpu") if dev.type == "cuda" and _get_driver() is None else dev

    def _optimize_every_row(self, X, **options) -> str | None:
        """Fit all rows of X, or return the reason why not."""
        from ._repulsion_cuda import MeshCrowdingFallback

        if getattr(self, "compression", 0.0) != 0.0 or self.core:
            return "only without compression and core"
        metric = validate_metric(getattr(self, "metric", "euclidean"))
        is_sp = _is_sparse(X)
        # Native sparse CSR activates strictly when CSR storage (12*nnz + 4*N bytes) is smaller than dense float32 (4*N*D bytes)
        use_native_sparse = (
            is_sp
            and metric in ("euclidean", "cosine")
            and (12 * int(getattr(X, "nnz", 0)) + 4 * int(X.shape[0]) < 4 * int(X.shape[0]) * int(X.shape[1]))
        )
        use_general_all_rows = (
            self.n_components != 2
            or 4 * self.n_neighbors > 256
            or use_native_sparse
        )
        if use_general_all_rows:
            N, D = int(X.shape[0]), int(X.shape[1])
            nnz = int(getattr(X, "nnz", 0)) if use_native_sparse else 0
            dev = get_device(self.device_str)
            if use_native_sparse:
                # Native sparse CSR k-NN & optimization runs cleanly on CPU without dense (N, D) VRAM/RAM!
                dev = xp.device("cpu")
            xp.require_backend(dev)
            need = _general_all_rows_memory(N, D, self.n_neighbors, int(self.n_components), is_sparse=use_native_sparse, nnz=nnz)
            if dev.type == "cuda":
                raw_free = xp.cuda.mem_get_info(dev)[0]
                free = raw_free + xp.cuda.memory_reserved(dev) - xp.cuda.memory_allocated(dev)
            else:
                free = free_memory()
            if need > free:
                return f"all {N:,} rows need about {need / 2**30:.1f} GB of memory, {free / 2**30:.1f} GB are free"
            try:
                self._fit_reference(X, atlas=False, all_rows=False, **options)
                return None
            except (MemoryError, RuntimeError) as exc:
                if isinstance(exc, MemoryError) or xp.allocation_error(exc) or "out of memory" in str(exc).lower():
                    return f"out of memory with all {N:,} rows ({type(exc).__name__}), {free / 2**30:.1f} GB were free"
                raise
        dev, N, D = self._every_row_device(), int(X.shape[0]), int(X.shape[1])
        if dev != get_device(self.device_str):
            warnings.warn('The CUDA driver is unavailable; fitting on the CPU instead.', RuntimeWarning, stacklevel=4)
        xp.require_backend(dev)
        need = _all_rows_memory(N, D, self.n_neighbors, default_n_macro(N, self.n_macro), grid_size=self.grid_size)
        if dev.type == "cuda":
            from ._allrows import kernel_sources
            from ._cuda import compile_ahead
            compile_ahead(xp.cuda.current_device() if dev.index is None else dev.index, kernel_sources(N, self.n_neighbors))
            raw_free = xp.cuda.mem_get_info(dev)[0]
            free = raw_free + xp.cuda.memory_reserved(dev) - xp.cuda.memory_allocated(dev)
        else:
            from . import _host
            if not _host.available():
                from ._kernels_cpu import compile_ahead
                compile_ahead(free_memory())
            raw_free = free = free_memory()
        if dev.type != "cuda":
            if need > free:
                return f"all {N:,} rows need about {need / 2**30:.1f} GB of memory, {free / 2**30:.1f} GB are free"
            if abs(float(self.early_exag) - 12.0) > 1e-12:
                warnings.warn(
                    "`early_exag` is unused by the default 2-D all-rows layout; it applies only to 3-D/n-D or landmark layouts.",
                    UserWarning,
                    stacklevel=4,
                )
            try:
                self._fit_reference(X, atlas=False, all_rows=True, **options)
                return None
            except (MeshCrowdingFallback, MemoryError, RuntimeError) as exc:
                if isinstance(exc, MeshCrowdingFallback):
                    return str(exc)
                if isinstance(exc, MemoryError) or xp.allocation_error(exc) or "out of memory" in str(exc).lower():
                    return f"out of main memory with all {N:,} rows ({type(exc).__name__}), {free / 2**30:.1f} GB were free"
                raise

        from ._stream import HostMemoryShortage, Transfer, allocation_failure, possible_reason
        n_mac = default_n_macro(N, self.n_macro)
        reason = f"all {N:,} rows need about {need / 2**30:.1f} GB of GPU memory, {free / 2**30:.1f} GB are free"
        for streamed in (False, True):
            if not streamed and need > free:
                continue
            if streamed or need > raw_free:
                xp.cuda.empty_cache()
            if streamed:
                # First the features, graph and common targets. Check the full
                # hierarchy before encoding it, when its sizes are known.
                ok_s, s_reason = possible_reason(N, D, dev, self.grid_size, k_local=self.n_neighbors, n_macro=n_mac, depths=1)
                if not ok_s:
                    if s_reason:
                        reason = s_reason
                    break
                warnings.warn(
                    f"GPU memory is tight for all {N:,} rows ({free / 2**30:.1f} GB free); "
                    "streaming host-backed tables onto the GPU to keep every row.",
                    RuntimeWarning,
                    stacklevel=4,
                )
            try:
                if streamed:
                    Transfer.build(dev, lambda pages: self._fit_reference(
                        X, atlas=False, all_rows=True, pages=pages, **options))
                    self._fit_streamed = True
                else:
                    self._fit_reference(X, atlas=False, all_rows=True, **options)
                    self._fit_streamed = False
                if abs(float(self.early_exag) - 12.0) > 1e-12:
                    warnings.warn(
                        "`early_exag` is unused by the default 2-D all-rows layout; it applies only to 3-D/n-D or landmark layouts.",
                        UserWarning,
                        stacklevel=4,
                    )
                return None
            except (xp.cuda.OutOfMemoryError, MeshCrowdingFallback, HostMemoryShortage, OSError, RuntimeError) as exc:
                if isinstance(exc, MeshCrowdingFallback):
                    reason = str(exc)
                    break
                if isinstance(exc, HostMemoryShortage):
                    reason = f"out of main memory while streaming all {N:,} rows ({exc})"
                    break
                if streamed and isinstance(exc, OSError):
                    reason = f"out of main memory while streaming all {N:,} rows ({exc})"
                    break
                if allocation_failure(exc):
                    reason = f"out of GPU memory with all {N:,} rows ({type(exc).__name__}), {free / 2**30:.1f} GB were free"
                else:
                    raise
            xp.cuda.empty_cache()
        xp.cuda.empty_cache()
        return reason

    def _fit_empty_latent(self, n_samples: int) -> "MERIDIAN":
        self.__dict__.pop("_conformal_cal_novelty_", None)
        warnings.warn(
            f"MERIDIAN received an empty ({n_samples}, 0) input latent (zero features); "
            "returning an empty (N, 0) embedding with has_latent_structure_=False and no invented layout.",
            UserWarning,
            stacklevel=3,
        )
        n = int(n_samples)
        self.has_latent_structure_ = False
        self.embedding_ = np.empty((n, 0), dtype=np.float32)
        self.intrinsic_dim_ = 0.0
        self.alpha_geo_ = 0.0
        self.geodesic_diag_ = {"alpha_geo": 0.0, "components": []}
        self._is_atlas = False
        self._X_ref = xp.empty((n, 0), dtype=xp.float32)
        self._Y_ref = xp.empty((n, 0), dtype=xp.float32)
        self._n_ref = n
        self._dev_cache = None
        return self

    @xp.entry
    def _fit_reference(
        self,
        X_arr,
        *,
        atlas: bool,
        population_size: int | None = None,
        sample_weights=None,
        x_mean_override=None,
        x_scale_override: float | None = None,
        all_rows: bool = False,
        start: np.ndarray | None = None,
        n_epochs: int | None = None,
        pages=None,
    ):
        """start: with all_rows, the map to start from; X_arr then holds rows as transform() prepares them, and n_epochs is the length of the whole run."""
        self._is_atlas = atlas
        self._X_ref_sparse = None
        self.has_latent_structure_ = True
        self.__dict__.pop("_conformal_cal_novelty_", None)
        out_dim = int(getattr(self, "n_components", 2))
        metric = getattr(self, "metric", "euclidean")
        dev = self._every_row_device() if all_rows else get_device(self.device_str)
        knn_valid = None
        rebuild = False
        is_cuda = dev.type == "cuda"
        mass_pt_t: xp.Tensor | None = None
        if sample_weights is not None:
            mass_pt_t = xp.as_tensor(sample_weights, device=dev, dtype=xp.float32).clamp_min(1e-6)

        if metric == "precomputed":
            pre = parse_precomputed_fit(X_arr, self.n_neighbors, self.n_macro, self.alpha_seed, self.seed, dev)
            N = pre["N"]
            k_eff = pre["k_eff"]
            M_macro = pre["M_macro"]
            knn_idx = pre["knn_idx"]
            knn_dists = pre["knn_dists"]
            knn_valid = pre["knn_valid"]
            macro_assign = pre["macro_assign"]
            lm_idx = pre["lm_idx"]
            B_vals = pre["B_vals"]
            lm_mass = pre["lm_mass"]
            D_macro = pre["D_macro"]
            X_t = None
            ivf_centroids = None
            ivf_assign = None
            macro_centroids = None
            self._x_mean = None
            self._x_scale = float(pre["d_scale"])
            self._k_eff = k_eff
            self._n_probe_eff = self.n_probe
            self._n_ref = N
            self._D_macro_ref = D_macro.detach().cpu()
            self._macro_assign_ref = macro_assign.detach().cpu()

            edge_src, edge_dst, edge_w, sigma = calibrate_hybrid_affinities(
                knn_idx, knn_dists, k_local=k_eff, valid=knn_valid
            )
            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists, valid=knn_valid, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)
            self._w_iso = float(w_2d)

            d_z0 = None
            alpha_pt = None
            alpha_geo = 0.0
            geo_diag = {"alpha_geo": 0.0, "components": []}
            knn_idx_loc = knn_idx
            knn_dists_loc = knn_dists
        else:
            # Chunked float64 statistics + single float32 device/host buffer (6x lower RAM/VRAM on wide dense & sparse CSR!)
            is_sp = _is_sparse(X_arr)
            is_backed_x = _is_backed_dataset(X_arr)
            if is_sp or is_backed_x:
                N, D = int(X_arr.shape[0]), int(X_arr.shape[1])
                X_src = X_arr.tocsr() if is_sp else X_arr
            else:
                X_src = np.asarray(X_arr)
                if X_src.ndim != 2:
                    raise ValueError(f"Expected 2D array (N, D), got shape {X_src.shape}")
                _validate_real_dtype(X_src, "X")
                N, D = int(X_src.shape[0]), int(X_src.shape[1])

            if start is not None:
                # A joint update receives old + new rows already normalized.
                # Their storage must agree with the graph's address space.
                if pages is None:
                    X_t = xp.as_tensor(X_src, device=dev, dtype=xp.float32).clone()
                else:
                    from ._stream import Rows
                    X_t = Rows(pages, (N, D))
                    X_t.source.host.copy_(xp.as_tensor(X_src, dtype=xp.float32))
            elif is_cuda and not is_sp and not is_backed_x:
                staged = None
                if pages is None and all_rows and metric == "euclidean" and x_mean_override is None and x_scale_override is None:
                    from ._affine import stage_rows
                    from ._screen import supported
                    if supported(N, D, dev):
                        staged = stage_rows(X_src, dev)
                if staged is not None:
                    rebuild = True
                    X_t, shift, self._x_scale = staged
                    self._x_mean = shift.cpu().numpy().astype(np.float64)
                    del staged, shift
                else:
                    # Chunked on-GPU float64 centering -> 65x faster than CPU NumPy AND <=128 MB transient VRAM!
                    step_n = max(512, (1 << 24) // max(D, 1))
                    from ._stream import Rows
                    X_t = xp.empty((N, D), device=dev, dtype=xp.float32) if pages is None else Rows(pages, (N, D))
                    if metric == "euclidean" and x_mean_override is not None and x_scale_override is not None:
                        x_mean = np.asarray(x_mean_override, dtype=np.float64)
                        x_scale = float(x_scale_override)
                        x_mean_t = xp.as_tensor(x_mean, device=dev, dtype=xp.float64)
                        for a in range(0, N, step_n):
                            b = min(a + step_n, N)
                            t_blk = xp.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                            t64 = t_blk.double()
                            if not bool(xp.isfinite(t64).all().item()):
                                raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                            X_t[a:b] = ((t64 - x_mean_t.unsqueeze(0)) / x_scale).float()
                    elif metric == "euclidean":
                        col_sum = xp.zeros(D, device=dev, dtype=xp.float64)
                        for a in range(0, N, step_n):
                            b = min(a + step_n, N)
                            t_blk = xp.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                            t64 = t_blk.double()
                            if not bool(xp.isfinite(t64).all().item()):
                                raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                            col_sum.add_(t64.sum(dim=0))
                        x_mean_t = col_sum / float(N)
                        sq_sum = xp.zeros((), device=dev, dtype=xp.float64)
                        for a in range(0, N, step_n):
                            b = min(a + step_n, N)
                            t_blk = xp.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                            c64 = t_blk.double() - x_mean_t.unsqueeze(0)
                            if c64.is_cuda:
                                sq_sum.add_((c64 * c64).sum())
                            else:
                                from ._host.ops import det_sum
                                sq_sum.add_(det_sum(c64 * c64))
                            X_t[a:b] = c64.float()
                        x_scale = math.sqrt(max(float(sq_sum.item()) / float(max(N, 1)), 0.0))
                        if not math.isfinite(x_scale) or x_scale == 0.0:
                            x_scale = 1.0
                        if all_rows or x_scale < 1e-30 or x_scale > 1e30:                    # rounded once, as transform() rounds its queries
                            for a in range(0, N, step_n):
                                b = min(a + step_n, N)
                                t_blk = xp.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                                X_t[a:b] = ((t_blk.double() - x_mean_t.unsqueeze(0)) / x_scale).float()
                        else:
                            X_t.div_(x_scale)
                        x_mean = x_mean_t.cpu().numpy().astype(np.float64)
                    else:
                        for a in range(0, N, step_n):
                            b = min(a + step_n, N)
                            t_blk = xp.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                            t64 = t_blk.double()
                            if not bool(xp.isfinite(t64).all().item()):
                                raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                            if metric == "correlation":
                                t64 = _center_rows(t64)
                            norms = t64.norm(dim=1, keepdim=True)
                            t64 = t64 / xp.where(norms > 0.0, norms, xp.ones_like(norms))
                            X_t[a:b] = t64.float()
                        x_mean, x_scale = None, 1.0
                    self._x_mean = x_mean
                    self._x_scale = x_scale
                    t_blk = t64 = c64 = None                                                 # the last chunk would stay on the device during the whole fit
            elif (
                is_sp
                and metric in ("euclidean", "cosine")
                and not all_rows
                and (12 * int(getattr(X_src, "nnz", 0)) + 4 * N < 4 * N * D)
            ):
                from ._sparse_knn import SparseNormalizedCSR
                if metric == "euclidean" and x_mean_override is not None and x_scale_override is not None:
                    x_mean = np.asarray(x_mean_override, dtype=np.float64)
                    x_scale = float(x_scale_override)
                else:
                    x_mean, x_scale = preprocess_fit_stats(X_src, metric)
                self._x_mean = x_mean
                self._x_scale = x_scale
                X_t = SparseNormalizedCSR.from_csr(X_src, metric, x_mean, x_scale, keep_raw=True)
                dev = xp.device("cpu")
                xp.require_backend(dev)
                is_cuda = False
                if mass_pt_t is not None and mass_pt_t.device != dev:
                    mass_pt_t = mass_pt_t.cpu()
            else:
                if metric == "euclidean" and x_mean_override is not None and x_scale_override is not None:
                    x_mean = np.asarray(x_mean_override, dtype=np.float64)
                    x_scale = float(x_scale_override)
                else:
                    x_mean, x_scale = preprocess_fit_stats(X_src, metric)
                self._x_mean = x_mean
                self._x_scale = x_scale
                X_t = _normal_rows(X_src, metric, x_mean, x_scale, dev, pages)

            first = copy_of = None
            if all_rows:
                from ._graph_cuda import distinct_rows
                first, copy_of = distinct_rows(X_t)                                      # copies of a row are fitted once and share its place
                if copy_of is not None:
                    from ._affine import AffineRows
                    from ._stream import Rows
                    X_t, N = (X_t.select(first) if isinstance(X_t, (AffineRows, Rows)) else X_t[first]), len(first)
            k_eff = min(self.n_neighbors, max(1, N - 1))
            k_shell = min(4 * k_eff, max(1, N - 1))
            self._k_eff = k_eff
            self._n_ref = N

            M_macro = default_n_macro(N, self.n_macro)
            M_ivf = min(self.n_ivf, max(4, N // 2))
            probes = max(self.n_probe, math.isqrt(M_ivf)) if not is_cuda else self.n_probe
            n_probe_eff = min(probes, M_ivf)
            self._n_probe_eff = n_probe_eff

            # 1. Multi-scale k-NN graph (4k shell -> 50/50 Shannon-Gaussian + sharp fuzzy local affinities)
            need_ivf = atlas or (not is_cuda)
            links = None
            if all_rows:
                from ._graph_cuda import SharedNeighborGraph, probe_knn
                if is_cuda:
                    from ._screen import fit_graph
                    row_of, knn_idx, knn_dists, row_list, found, links = fit_graph(X_t, k_shell, k_eff, seed=self.seed)
                else:
                    row_of, knn_idx, knn_dists, row_list, found = probe_knn(X_t, k_shell, seed=self.seed)
                ivf_centroids, ivf_assign, self._n_probe_eff = found.centers.cpu(), row_list.to(xp.int32).cpu(), found.probes
                del found
            elif getattr(X_t, "is_sparse_ref", False):
                from ._sparse_knn import sparse_density_tempered_seeding, sparse_knn
                ivf_centroids, ivf_assign, _ = sparse_density_tempered_seeding(
                    X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2, dev=dev
                )
                n_probe_eff = min(n_probe_eff, int(ivf_centroids.shape[0]))
                self._n_probe_eff = n_probe_eff
                knn_idx, knn_dists = sparse_knn(
                    X_t, X_t, k=k_shell, ivf_centroids=ivf_centroids, ivf_assign=ivf_assign,
                    n_probe=n_probe_eff, exclude_self=True, dev=dev
                )
            elif not need_ivf:
                ivf_centroids = None
                ivf_assign = None
                knn_idx, knn_dists = ivf_knn(
                    X_t, None, None, k=k_shell, n_probe=n_probe_eff, exclude_self=True
                )
            else:
                ivf_centroids, ivf_assign, _ = density_tempered_seeding(
                    X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
                )
                knn_idx, knn_dists = ivf_knn(
                    X_t, ivf_centroids, ivf_assign, k=k_shell, n_probe=n_probe_eff, exclude_self=True
                )

            if pages is not None:
                knn_idx_loc, knn_dists_loc = knn_idx.head(k_eff), knn_dists.head(k_eff)
            else:
                knn_idx_loc = knn_idx[:, :k_eff] if all_rows else knn_idx[:, :k_eff].contiguous()
                knn_dists_loc = knn_dists[:, :k_eff] if all_rows else knn_dists[:, :k_eff].contiguous()
            self._ref_ht_weights = None if (atlas or all_rows) else np.ones(N, dtype=np.float64)
            if atlas:
                from ._atlas import fit_atlas_sinkhorn_dual, fit_atlas_sinkhorn_gamma
                self._sinkhorn_dual = fit_atlas_sinkhorn_dual(
                    knn_idx, knn_dists, sample_weights=mass_pt_t, k_tau=k_eff
                ).cpu()
                self._sinkhorn_gamma = fit_atlas_sinkhorn_gamma(knn_idx_loc, knn_dists_loc)
            else:
                self._sinkhorn_dual = None
                self._sinkhorn_gamma = 0.0
                if all_rows:
                    self._ood_state = fit_ood_state(knn_idx_loc, knn_dists_loc)          # now: the graph does not keep the distances
            if mass_pt_t is not None:
                mass_pt_t = mass_pt_t * (float(N) / mass_pt_t.sum().clamp_min(1e-12))
            if not all_rows:
                edge_src, edge_dst, edge_w, sigma = calibrate_hybrid_affinities(
                    knn_idx, knn_dists, k_local=k_eff, mass_pt=mass_pt_t,
                )

            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists_loc, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)
            self._w_iso = float(w_2d)
            if all_rows:
                del knn_dists_loc
                if pages is not None:
                    graph = SharedNeighborGraph.from_pages(knn_idx, knn_dists, k_eff, pages)
                    pages.drop(knn_dists)
                    del knn_dists
                else:
                    graph = SharedNeighborGraph(knn_idx, knn_dists, k_eff, reuse_distances=True)
                    del knn_dists, graph.sigma
            else:
                # Only the local prefix is used for the remaining geometry
                # and query diagnostics. It already owns its storage.
                del knn_idx, knn_dists

            # 2. Unified density-tempered macro patches across CPU and GPU (closes backend centroid gap!)
            if getattr(X_t, "is_sparse_ref", False):
                from ._sparse_knn import sparse_density_tempered_seeding, sparse_soft_barycenters
                macro_centroids, macro_assign, _ = sparse_density_tempered_seeding(
                    X_t, n_landmarks=M_macro, alpha=self.alpha_seed, seed=self.seed + 5, n_lloyd=3, dev=dev
                )
                M_macro = int(macro_centroids.shape[0])
                lm_idx, B_vals, lm_mass = sparse_soft_barycenters(
                    X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t, dev=dev
                )
            else:
                macro_centroids, macro_assign, _ = density_tempered_seeding(
                    X_t, n_landmarks=M_macro, alpha=self.alpha_seed, seed=self.seed + 5, n_lloyd=3
                )
                lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(
                    X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t,
                )
            self._macro_assign_ref = macro_assign.detach().cpu()

            # 3. Single-pass developable-sheet Gauss metric (with exact algebraic short-circuit)
            d_z0 = None
            alpha_pt = None
            charts = ()
            stretch = added = None
            if self.use_geodesic and out_dim == 2:
                # The smallest fragment of a patch that counts is 4 rows; of more than 200,000 rows, the same share.
                fragments = dict(min_fragment=max(4, math.ceil(N / 50_000)), on_device=True) if all_rows else {}
                is_sp_ref_fit = bool(getattr(X_t, "is_sparse_ref", False))
                D_macro, alpha_geo, geo_diag = compute_developable_macro_metric(
                    macro_centroids, macro_assign, knn_idx_loc, lm_mass,
                    X=None if is_sp_ref_fit else X_t,
                    mass_pt=mass_pt_t,
                    apply_1d_guards=True if is_sp_ref_fit else None,
                    **fragments,
                )
                sp_c = geo_diag.pop("_split_centroids", None)
                sp_a = geo_diag.pop("_split_assign", None)
                d_z0 = geo_diag.pop("_D_z0", None)
                charts = geo_diag.pop("_charts", ())
                if alpha_geo > 0.0:
                    if sp_c is not None and sp_a is not None:
                        macro_centroids = sp_c
                        macro_assign = sp_a
                        M_macro = int(macro_centroids.shape[0])
                        self._macro_assign_ref = macro_assign.detach().cpu()
                    if all_rows:
                        straight = xp.cdist(macro_centroids.double(), macro_centroids.double()).to(D_macro.dtype).double()     # rounded as D_macro is: no sheet, nothing added
                        added = xp.nan_to_num(D_macro.double().square() - straight.square(), nan=0.0, posinf=0.0)
                        straight = straight.fill_diagonal_(1.0).clamp_min(1e-30)
                        stretch = xp.nan_to_num(D_macro.double() / straight, posinf=1e6).clamp_(1.0, 1e6).fill_diagonal_(1.0)
                    if all_rows or sp_c is not None and sp_a is not None:
                        if getattr(X_t, "is_sparse_ref", False):
                            from ._sparse_knn import sparse_soft_barycenters
                            lm_idx, B_vals, lm_mass = sparse_soft_barycenters(
                                X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t, dev=dev
                            )
                        else:
                            lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(
                                X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t, stretch=stretch,
                            )
                    alpha_pt = (B_vals * xp.migrate(geo_diag["alpha_patch"]).to(dev)[lm_idx]).sum(dim=1)
            else:
                with xp.no_grad():
                    cn = (macro_centroids * macro_centroids).sum(dim=1)
                    D_macro = xp.sqrt(
                        xp.clamp(cn.unsqueeze(1) + cn.unsqueeze(0) - 2.0 * (macro_centroids @ macro_centroids.T if macro_centroids.is_cuda else __import__("meridian._host.ops", fromlist=["mm_bt"]).mm_bt(macro_centroids, macro_centroids)), min=0.0)
                    )
                    D_macro.fill_diagonal_(0.0)
                alpha_geo = 0.0
                geo_diag = {"alpha_geo": 0.0, "components": []}
            if all_rows:
                from ._far_links import FarLinks
                knn_idx_loc = None
                if links is None or stretch is not None:
                    if pages is not None and links is not None and links.levels:
                        pages.drop(links.to)
                    links = FarLinks(X_t, row_list, k_eff, seed=self.seed, patch=macro_assign, stretch=stretch, defer_reverse=True)

        self.alpha_geo_ = float(alpha_geo)
        self.geodesic_diag_ = geo_diag

        high_dim = (1.0 - w_2d) * (1.0 - alpha_geo)
        finite_macro = xp.isfinite(D_macro)
        off = D_macro[finite_macro & (D_macro > 1e-9)]
        med_d_macro = float(xp.median(off).item()) if off.numel() > 0 else 1.0
        m_tilde = xp.clamp(lm_mass, min=1.0)
        m_tilde = m_tilde / xp.clamp(m_tilde.mean(), min=1e-12)

        # 4. Globally unique rank-d Gram scaffold + convex-hull soft barycenter start (outlier-proof)
        R0_init = float(self.init_radius)
        comp = float(getattr(self, "compression", 0.0))
        D_init = xp.where(finite_macro, D_macro, xp.full_like(D_macro, med_d_macro))
        D_sc_base = d_z0 if (d_z0 is not None and comp == 0.0) else D_init
        D_scaffold = D_sc_base.clamp_min(0.0).pow(1.0 - comp) if comp > 0.0 else D_sc_base
        if out_dim == 2:
            Z0 = burer_monteiro_init(
                D_scaffold, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )
            # When geodesic.py replaced ambient distances with non-Euclidean geodesic distances
            # (alpha_geo > 0), classical MDS on D^2 can fold a sheet in the presence of far blobs;
            # 40 mass-weighted SMACOF steps on D_scaffold (small macro graph, ~2 ms) yield a metric-faithful start.
            if alpha_geo > 0.0 and not all_rows and self.init == "pca" and D_scaffold.shape[0] >= 4:
                with xp.no_grad():
                    M_s = D_scaffold.shape[0]
                    ws = lm_mass / lm_mass.sum().clamp_min(1e-12)
                    ws = ws.clamp_min(0.1 / M_s)
                    ws = (ws / ws.sum()).double()
                    cached_sm = geo_diag.get("smacof_Z") if comp == 0.0 else None
                    if cached_sm is not None and cached_sm.shape == (M_s, 2):
                        Z_sm = cached_sm.to(device=dev, dtype=xp.float32)
                    else:
                        Ws = ws[:, None] * ws[None, :]
                        Ws.fill_diagonal_(0.0)
                        Ds = D_scaffold.double()
                        Ls = xp.diag(Ws.sum(1)) - Ws + ws[:, None] * ws[None, :]
                        L_ch = xp.linalg.cholesky(Ls + 1e-10 * xp.eye(M_s, device=dev, dtype=xp.float64))
                        WDs = Ws * Ds
                        Z64 = Z0.double()
                        dz0 = xp.cdist(Z64, Z64)
                        Z64 = Z64 * float((Ws * Ds).sum() / (Ws * dz0).sum().clamp_min(1e-12))
                        for _ in range(40):
                            dz = xp.cdist(Z64, Z64)
                            B_off = xp.where(dz > 1e-12, -WDs / dz.clamp_min(1e-12), xp.zeros_like(WDs))
                            B_off.fill_diagonal_(0.0)
                            Bs = B_off + xp.diag(-B_off.sum(1))
                            Z_n = xp.cholesky_solve(Bs @ Z64, L_ch)
                            Z_n -= (ws[:, None] * Z_n).sum(0, keepdim=True)
                            if float(xp.norm(Z_n - Z64) / xp.norm(Z64).clamp_min(1e-12)) < 1e-4:
                                Z64 = Z_n
                                break
                            Z64 = Z_n
                        Z_sm = Z64.float()
                    zn0 = (Z_sm * Z_sm).sum(1)
                    zd0 = xp.sqrt((zn0[:, None] + zn0[None, :] - 2.0 * (Z_sm @ Z_sm.T)).clamp_min(0.0))
                    off0 = zd0[zd0 > 1e-6]
                    if off0.numel() > 0:
                        Z_sm = Z_sm * (R0_init / float(xp.median(off0).item()))
                    # Procrustes-align Z_sm onto Z0 and blend continuously with alpha_geo in [0, 1]
                    # so alpha_geo -> 0+ converges continuously to classical MDS with zero cliff.
                    ws_f = ws.float()[:, None]
                    Z_pca_c = Z0 - (ws_f * Z0).sum(0, keepdim=True)
                    Z_sm_c = Z_sm - (ws_f * Z_sm).sum(0, keepdim=True)
                    H_proc = (Z_sm_c * ws_f).T @ Z_pca_c
                    U_p, _, Vt_p = xp.linalg.svd(H_proc)
                    R_proc = U_p @ Vt_p
                    Z_sm_aligned = Z_sm_c @ R_proc
                    a_blend = float(max(0.0, min(1.0, alpha_geo)))
                    Z_blend = Z0 + a_blend * (Z_sm_aligned - Z_pca_c)
                    zn1 = (Z_blend * Z_blend).sum(1)
                    zd1 = xp.sqrt((zn1[:, None] + zn1[None, :] - 2.0 * (Z_blend @ Z_blend.T)).clamp_min(0.0))
                    off1 = zd1[zd1 > 1e-6]
                    if off1.numel() > 0:
                        Z0 = Z_blend * (1.0 + a_blend * (R0_init / float(xp.median(off1).item()) - 1.0))
                    else:
                        Z0 = Z_blend
        else:
            from ._nd import burer_monteiro_init_nd
            Z0 = burer_monteiro_init_nd(
                D_scaffold, out_dim, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )

        if all_rows and start is None:
            from ._allrows import ranked_distances, stress_layout
            sheets = geo_diag.get("alpha_patch")
            if sheets is None:
                part = high_dim
            else:
                sheets = xp.migrate(sheets).to(dev).double()
                part = (1.0 - w_2d) * (1.0 - 0.5 * (sheets[:, None] + sheets[None]))
            Z0 = stress_layout(ranked_distances(D_scaffold, lm_mass, part), lm_mass, Z0, charts if comp == 0.0 else ())
        with xp.no_grad():
            if start is not None:
                Y = xp.as_tensor(start, device=dev, dtype=xp.float32)[row_of if first is None else first[row_of]]
            else:
                Y = (B_vals.unsqueeze(2) * Z0[lm_idx]).sum(dim=1)
                Y = Y - Y.mean(dim=0, keepdim=True)
                if Y.is_cuda:
                    y_std = Y.std().clamp_min(1e-6)
                else:
                    from ._host.ops import det_std
                    y_std = det_std(Y).clamp_min(1e-6)
                Y = Y * (R0_init / y_std)
                gen_cpu = xp.Generator(device="cpu").manual_seed(self.seed + 17)
                Y = Y + xp.randn((N, out_dim), generator=gen_cpu, dtype=xp.float32).to(dev) * (0.01 * R0_init)

            # 5. Prepare unified Gauss-developable point-to-landmark & patch-centroid targets
            use_global = float(self.gamma_macro) > 0.0 and N >= 8
            lm_pts = None
            B_tgt = None
            B_mask = None
            has_patch = False
            W_p = None
            Bp_mat = None
            inv_m_norm = None
            target_comp = None
            W_comp = None

            pop_state = None
            if all_rows:
                from ._allrows import linked_reach
                from ._bodies import hang_together, links_between, typical_body
                between = links_between(graph.patch_weights(lm_idx[:, 0], M_macro, keep=True), N)
                if is_cuda:
                    del knn_idx
                else:
                    # The last read of the directed graph was patch_weights.
                    # Finalize both adjacencies before allocating targets, so
                    # their temporary arrays never overlap the target table.
                    graph.symmetrise()
                    graph.p = None
                    graph.compact_host()
                    mask = graph.host_mask
                    if links.levels:
                        links._reverse()
                        links.compact()
                together = hang_together(between, lm_mass)
                # A group is torn under a kernel wider than itself: the first kernel stays one level of links, a factor 4, below the typical one. The patches of a
                # finished map keep their arrangement.
                patch = lm_idx[:, 0].long()
                widest = min(N / M_macro if start is not None else linked_reach(between, patch, Z0), 0.25 * typical_body(together, lm_mass, patch))
                del patch
            if use_global:
                D_macro_fit = D_macro
                med_d_macro_fit = med_d_macro
                if all_rows:
                    from ._targets_cuda import PatchTargets, code_bytes
                    if is_cuda:
                        required = code_bytes(N, M_macro)
                        if pages is None:
                            self._check_target_memory(required, dev, N, X_t)
                        else:
                            pages.check_pending(graph, links, required)
                    pop_state = PatchTargets(
                        X_t, lm_idx, B_vals, M_macro, float(w_2d), together,
                        added=added, alpha_pt=alpha_pt,
                    )
                elif X_t is not None and comp == 0.0 and M_macro >= 4:
                    from ._population import build_population_state
                    pop_state = build_population_state(
                        X_t=X_t, D_init=(D_init if alpha_pt is not None else None),
                        alpha_pt=alpha_pt, w_iso=float(w_2d), lm_idx=lm_idx, B_vals=B_vals,
                        L=int(M_macro), edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
                        k_knn=int(k_eff), t_var=1.0, blur=1.0,
                        use_spectral=True, col_major=(dev.type == 'cuda'), out_dim=out_dim,
                    )
                else:
                    # Scale landmark count by Kish's effective-sample-size design effect mean(w^2)
                    # (since mean(w) == 1) when sample weights are skewed, capped at 256, keeping
                    # uniform sampling over the density-tempered atlas so minor lineages stay covered.
                    if mass_pt_t is not None:
                        deff = float((mass_pt_t.double().square()).mean().item())
                        L = min(N, min(256, max(64, int(round(64.0 * max(deff, 1.0))))))
                    else:
                        L = min(64, N)
                    lm_pts = xp.randperm(
                        N, generator=xp.Generator(device="cpu").manual_seed(self.seed + 23)
                    )[:L].to(dev)
                    if X_t is not None:
                        if getattr(X_t, "is_sparse_ref", False):
                            lm_c = X_t.row_to_dense(lm_pts.detach().cpu().numpy())
                            T_amb = xp.as_tensor(
                                np.sqrt(np.maximum(X_t.dense_sqdist_slice(0, N, lm_c), 0.0)),
                                device=dev,
                                dtype=xp.float32,
                            )
                        else:
                            T_amb = xp.cdist(X_t, X_t[lm_pts], compute_mode="donot_use_mm_for_euclid_dist")
                        if alpha_pt is not None:
                            D_m_lm = (D_init[:, lm_idx[lm_pts]] * B_vals[lm_pts].unsqueeze(0)).sum(dim=2)
                            T_geo = (B_vals.unsqueeze(2) * D_m_lm[lm_idx]).sum(dim=1)
                            alpha_pair = 0.5 * (alpha_pt.unsqueeze(1) + alpha_pt[lm_pts].unsqueeze(0))
                            T_mat = (1.0 - alpha_pair) * T_amb + alpha_pair * T_geo
                        else:
                            T_mat = T_amb
                        fin_T = xp.ones_like(T_mat, dtype=xp.bool)
                    else:
                        # Precomputed graph: mask unreachable (infinite) inter-component pairs cleanly!
                        D_fin_mask = finite_macro.to(xp.float32)
                        D_zero = xp.where(finite_macro, D_macro, xp.zeros_like(D_macro))
                        b_lm = B_vals[lm_pts]
                        reach_m_lm = (D_fin_mask[:, lm_idx[lm_pts]] * b_lm.unsqueeze(0)).sum(dim=2)
                        num_m_lm = (D_zero[:, lm_idx[lm_pts]] * b_lm.unsqueeze(0)).sum(dim=2)
                        d_m_lm = xp.where(reach_m_lm > 1e-6, num_m_lm / reach_m_lm.clamp_min(1e-6), xp.zeros_like(num_m_lm))
                        r_pt = (B_vals.unsqueeze(2) * (reach_m_lm > 1e-6).to(xp.float32)[lm_idx]).sum(dim=1)
                        t_num = (B_vals.unsqueeze(2) * d_m_lm[lm_idx]).sum(dim=1)
                        fin_T = r_pt > 1e-6
                        T_mat = xp.where(fin_T, t_num / r_pt.clamp_min(1e-6), xp.zeros_like(t_num))

                    if bool(fin_T.all()):
                        flat = T_mat.reshape(-1)
                        order = xp.argsort(flat)
                        ranks = xp.empty_like(flat)
                        hd_w = (1.0 - w_2d) * (1.0 - alpha_pair) if (alpha_pt is not None and X_t is not None) else ((1.0 - w_2d) * (1.0 - alpha_pt.unsqueeze(1)) if alpha_pt is not None else high_dim)
                        _dsum = (lambda t: t.sum()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_sum"]).det_sum
                        _dmean = (lambda t: t.mean()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_mean"]).det_mean
                        _dstd = (lambda t: t.std()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_std"]).det_std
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
                    else:
                        # Disconnected precomputed graph: rank & standardize strictly over reachable finite pairs
                        B_mask = fin_T
                        idx_f = xp.nonzero(fin_T.reshape(-1), as_tuple=False).squeeze(1)
                        B_tgt = xp.zeros((N, L), device=dev, dtype=xp.float32)
                        if idx_f.numel() >= 4:
                            vals_f = T_mat.reshape(-1)[idx_f]
                            ord_f = xp.argsort(vals_f)
                            rk_f = xp.empty_like(vals_f)
                            rk_f[ord_f] = xp.linspace(0.0, 1.0, vals_f.numel(), device=dev, dtype=xp.float32)
                            _dm = (lambda t: t.mean()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_mean"]).det_mean
                            _ds = (lambda t: t.std()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_std"]).det_std
                            rk_f = (rk_f - _dm(rk_f)) / _ds(rk_f).clamp_min(1e-6)
                            raw_f = xp.sqrt(vals_f + 1e-6)
                            raw_f = (raw_f - _dm(raw_f)) / _ds(raw_f).clamp_min(1e-6)
                            comb_f = (1.0 - high_dim) * raw_f + high_dim * rk_f
                            comb_f = (comb_f - _dm(comb_f)) / _ds(comb_f).clamp_min(1e-6)
                            B_tgt.reshape(-1)[idx_f] = comb_f
                        B_tgt = B_tgt.contiguous()

                if not all_rows:                                                                  # the terms among patches belong to fits on landmarks
                    _ps = (lambda t: t.sum()) if is_cuda else __import__("meridian._host.ops", fromlist=["det_sum"]).det_sum
                    m_w = lm_mass / _ps(lm_mass).clamp_min(1e-12)
                    W_p = (m_w.unsqueeze(1) * m_w.unsqueeze(0)) * (1.0 - xp.eye(M_macro, device=dev, dtype=xp.float32)) * finite_macro.to(xp.float32)
                    w_p_sum = _ps(W_p)
                    has_patch = bool((w_p_sum > 1e-12).item()) and M_macro >= 4
                    if has_patch:
                        W_p = W_p / w_p_sum
                        D_p_safe = xp.where(finite_macro, D_macro_fit, xp.zeros_like(D_macro_fit))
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

            # 6. Unified Phase-A + dimensionless self-stopping Phase-B optimization
            n_total = max(int(self.n_epochs), 1)
            n_early = min(50, max(1, int(round(0.2 * n_total)))) if n_total < 250 else 50
            ramp_steps = min(50.0, max(5.0, 0.15 * max(1, n_total - n_early)))
            if all_rows:
                from ._allrows import optimize_all_rows
                from ._order import descend
                from ._ranks import kept_ranks
                known = graph.k
                ranks = kept_ranks(k_eff, known)[0]
                how = dict(
                    widest=widest, between=between, together=together, apart=D_sc_base, lm_idx=lm_idx.int() if is_cuda else lm_idx, B_vals=B_vals, lm_mass=lm_mass, targets=pop_state,
                    gamma=float(self.gamma_macro), n_epochs=n_total, seed=int(self.seed), grid_size=self.grid_size, length=n_epochs,
                )
                lm_idx = how["lm_idx"]
                if pages is not None:
                    from ._stream import close_graph, close_links
                    del row_list, first, macro_assign, pop_state
                    reference = X_t.source.host
                    aside = None
                    close_graph(graph, pages)
                    close_links(links, pages)
                    Y = pages.solve(optimize_all_rows)(Y, graph, links, **how)
                    near = graph.idx
                    del how, graph, links
                    Y = descend(Y, X_t, near, k_eff, known, n_total if n_epochs is None else n_epochs, pages)
                    del near
                    pages.finish(X_t.source)
                elif is_cuda:
                    from ._affine import AffineRows, materialize, on_device
                    from ._edge_storage import compress, rank_columns
                    from ._screen import supported
                    if (xp.native() and self._n_probe_eff == len(ivf_centroids)
                            and xp.is_tensor(X_t) and X_t.is_contiguous()
                            and supported(*X_t.shape, dev)):
                        # With every list probed, projection uses this exact
                        # layout. Do not transfer the rows twice.
                        from ._native.reference import Reference
                        saved = Reference(X_t)
                        rebuild = False
                    elif xp.native() and isinstance(X_t, AffineRows) and X_t.index is None:
                        # Every raw entry has already round-tripped through
                        # half exactly, and the list order is now physical.
                        from ._native.reference import Reference
                        saved = Reference(X_t.raw.cpu().numpy(), self._x_mean, self._x_scale)
                        rebuild = False
                    elif rebuild:
                        # Same double shift, reciprocal and rounding. Build the
                        # checkpoint in parallel, never reread a backed source.
                        ref_src_rows = (row_of if first is None else first[row_of]).to(xp.int32).cpu()
                        saved = X_src, ref_src_rows.numpy(), self._x_mean, self._x_scale
                    else:
                        saved = X_t.cpu()
                    del X_t, row_list, first, macro_assign, pop_state
                    aside = None
                    with materialize(saved) as ready:
                        graph.symmetrise()
                        graph.p = None
                        graph.held()
                        compress(graph)
                        if links.levels:
                            links._reverse()
                            links.compact()
                        Y = optimize_all_rows(Y, graph, links, **how)
                        near = rank_columns(graph, ranks)
                        del how, graph, links
                        reference = xp.from_numpy(ready.result()) if rebuild else saved
                        Y = descend(Y, on_device(reference, dev), near, k_eff, known, n_total if n_epochs is None else n_epochs)
                    del ready, near, saved
                else:
                    # Dense source rows are already resident. Materialize their
                    # normalized copy for the last phase, after the forces, using the same
                    # source-order tiles (including the same FP reductions).
                    # Do not make another pass over a backed or sparse source.
                    rebuild = not is_sp and not is_backed_x
                    aside = [None if rebuild else X_t, row_of, copy_of]
                    del X_t, row_list, macro_assign, pop_state
                    Y = optimize_all_rows(Y, graph, links, **how)
                    del how, graph, links
                    # Decode only the requested ranks after releasing all
                    # other force tables and Fourier fields.
                    near = knn_idx[:, ranks]
                    if mask is not None:
                        near.bitwise_and_(mask)
                    del knn_idx
                    if rebuild:
                        in_order = (xp.as_tensor(X_src, dtype=xp.float32) if start is not None
                                    else _normal_rows(X_src, metric, x_mean, x_scale, dev, None))
                        aside[0] = in_order[row_of if first is None else first[row_of]]
                        del in_order
                    Y = descend(Y, aside[0], near, k_eff, known, n_total if n_epochs is None else n_epochs)
                    del near, first
            else:
                Y = _run_optimization(
                    Y=Y, N=N, out_dim=out_dim, dev=dev,
                    edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
                    lm_idx=lm_idx, B_vals=B_vals, lm_mass=lm_mass,
                    lm_pts=lm_pts, B_tgt=B_tgt,
                    has_patch=has_patch, W_p=W_p, Bp_mat=Bp_mat, inv_m_norm=inv_m_norm,
                    comp=comp, target_comp=target_comp, W_comp=W_comp,
                    n_total=n_total, n_early=n_early, ramp_steps=ramp_steps,
                    early_exag=float(self.early_exag), gamma_macro=float(self.gamma_macro),
                    grid_size=self.grid_size, core=bool(self.core), seed=int(self.seed),
                    warm_start=False, self_stop_tol=5e-4,
                    mass_pt=mass_pt_t, B_mask=B_mask, pop_state=pop_state,
                )

            # 7. Unified per-chart local intrinsic-dimension overlapping Morton chart polish
            if not atlas and not all_rows and N >= 4 and X_t is not None:
                if getattr(X_t, "is_sparse_ref", False):
                    from ._charts import refine
                    Y_ref_np = refine(
                        X_t.active_raw_csr(),
                        Y.detach().cpu().numpy().astype(np.float32, copy=False),
                        k_eff,
                        None,
                        dev,
                        X_t.active_x_mean(),
                        X_t.x_scale,
                        metric=X_t.metric,
                        w_iso=None,
                    )
                    Y = xp.as_tensor(Y_ref_np, device=dev, dtype=xp.float32)
                else:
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
            R0_final = float(xp.median(zd[zd > 1e-6]).item()) if (zd > 1e-6).any() else R0_init

        self._med_d_macro = med_d_macro
        self._R0 = R0_final
        self._macro_centroids = None if macro_centroids is None else macro_centroids.detach().cpu()
        self._Z_ref = Z_final.detach().cpu()
        self._m_tilde = m_tilde.detach().cpu()
        self.beta_eq_ = 1.0
        self._every_row = all_rows
        self._list_links = None
        if all_rows:
            # Every different row is the reference of transform(), in the order of the inverted lists: row i of the data is its row _row_ref[i]
            at = xp.empty_like(row_of)
            at[row_of] = xp.arange(N, device=dev)
            at = at if copy_of is None else at[copy_of]
            self._row_ref = at.to(xp.int32).cpu()
            self._ref_ht_weights = xp.bincount(at, minlength=N).double().cpu().numpy()                 # rows of the data that it stands for
            self.embedding_ = Y[at].cpu().numpy()
            self._X_ref, self._Y_ref = (reference if aside is None else aside[0]), Y.cpu()
            self._ivf_centroids, self._ivf_assign = ivf_centroids, ivf_assign
            self.__dict__["_shift_ref_cache"] = None
            self._dev_cache = None
            return self

        if not atlas or X_t is None:
            self._sinkhorn_dual = None
            self._sinkhorn_gamma = 0.0
        if atlas and X_t is not None and not getattr(X_t, "is_sparse_ref", False):
            from ._atlas import fit_routes
            links, knn_idx_loc, knn_dists_loc = fit_routes(X_t, ivf_centroids, ivf_assign, knn_idx_loc, n_probe_eff)
            self._list_links = links.cpu()
        self._ood_state = fit_ood_state(knn_idx_loc, knn_dists_loc, valid=knn_valid)
        self.__dict__["_shift_ref_cache"] = None
        self.embedding_ = Y.detach().cpu().numpy().astype(np.float32)
        if getattr(X_t, "is_sparse_ref", False):
            self._X_ref_sparse = X_t
            self._X_ref = None
        else:
            self._X_ref_sparse = None
            self._X_ref = None if X_t is None else X_t.detach().cpu()
        self._Y_ref = Y.detach().cpu()
        self._ivf_centroids = None if ivf_centroids is None else ivf_centroids.detach().cpu()
        self._ivf_assign = None if ivf_assign is None else ivf_assign.detach().cpu()
        self._dev_cache = None
        return self

    def _check_target_memory(self, target_bytes, dev, N: int, X_t) -> None:
        """Check the remaining targets and mesh before device allocation."""
        from ._repulsion_cuda import finest_mesh
        g_peak = finest_mesh(N, dev.type) if self.grid_size is None else int(self.grid_size)
        from ._affine import AffineRows
        if isinstance(X_t, AffineRows):
            x_bytes = int(X_t.raw.numel() * X_t.raw.element_size())
        else:
            x_bytes = int(X_t.numel() * X_t.element_size()) if X_t is not None else 0
        mesh_bytes = int(1.8e9 * (g_peak / 4096) ** 2 + 0.3e9)
        opt_extra = max(target_bytes + int(0.25e9), target_bytes + mesh_bytes + 120 * N - x_bytes)
        raw_free_now = xp.cuda.mem_get_info(dev)[0]
        free_now = raw_free_now + xp.cuda.memory_reserved(dev) - xp.cuda.memory_allocated(dev)
        if opt_extra > free_now:
            xp.cuda.empty_cache()
            raw_free_now = xp.cuda.mem_get_info(dev)[0]
            free_now = raw_free_now + xp.cuda.memory_reserved(dev) - xp.cuda.memory_allocated(dev)
        if opt_extra > free_now:
            raise xp.cuda.OutOfMemoryError(
                f"post-partition targets ({target_bytes / 2**30:.2f} GiB) + mesh need {opt_extra / 2**30:.2f} GiB, only {free_now / 2**30:.2f} GiB free"
            )
        if opt_extra > raw_free_now:
            xp.cuda.empty_cache()

    @property
    @xp.legacy_caller
    def _ref_rows(self) -> xp.Tensor:
        """For every row of a reference that holds every row, the first row of the data that is equal to it."""
        rows = xp.arange(len(self._row_ref))
        return xp.full((len(self._X_ref),), len(rows)).scatter_reduce_(0, self._row_ref.long(), rows, "amin")

    @xp.legacy_caller
    @xp.no_grad()
    def _keep_landmarks(self, atlas_size: int, n_new: int = 0) -> "MERIDIAN":
        """Reduce a reference of every row to atlas_size landmarks.

        Rows are drawn without replacement with weight 1 / sqrt(rows in their inverted list), as on the landmark
        route; the inverse inclusion probabilities weight the Sinkhorn marginals. The last n_new rows of the data came
        as a batch: they and the older rows share the landmarks in proportion to the roots of their numbers, so that a
        few cells of a new kind are not lost among many old ones.
        """
        from ._atlas import fit_atlas_sinkhorn_dual, fit_atlas_sinkhorn_gamma, fit_routes

        dev = get_device(self.device_str)
        N, lists = len(self._X_ref), self._ivf_assign.to(dev).long()
        new = (self._ref_rows >= len(self.embedding_) - n_new).to(dev)
        lists = 2 * lists + new                                                                      # the rows of a batch in a list of their own
        in_list = xp.bincount(lists)
        gen = xp.Generator(device=dev).manual_seed(self.seed + 29)
        clock = xp.empty(N, device=dev, dtype=xp.float64).exponential_(generator=gen) * in_list[lists].double().sqrt()
        size, among_new = min(max(int(atlas_size), 4), N), int(new.sum())
        share = math.sqrt(among_new) / (math.sqrt(among_new) + math.sqrt(N - among_new))
        take = min(max(round(size * share), size - (N - among_new)), among_new)
        pick = xp.cat([clock.masked_fill(new, math.inf).topk(size - take, largest=False).indices, clock.masked_fill(~new, math.inf).topk(take, largest=False).indices])
        k = self._k_eff = min(self._k_eff, max(1, len(pick) - 1))
        kept = xp.bincount(lists[pick], minlength=len(in_list))
        weight = (in_list / kept.clamp_min(1))[lists[pick]]
        weight = (weight * (len(pick) / weight.sum())).float()
        chosen = pick.cpu()
        by_row = self._ref_rows[chosen].argsort()
        pick, weight, chosen = pick[by_row.to(dev)], weight[by_row.to(dev)], chosen[by_row]           # in the order of the data
        x, y = self._X_ref[chosen].to(dev), self._Y_ref[chosen].to(dev)
        centers, cell, _ = density_tempered_seeding(
            x, n_landmarks=min(self.n_ivf, max(4, len(x) // 2)), alpha=self.alpha_seed, seed=self.seed, n_lloyd=2,
        )
        probes = self.n_probe if dev.type == "cuda" else max(self.n_probe, math.isqrt(len(centers)))
        self._n_probe_eff = min(probes, len(centers))
        nb, d = ivf_knn(x, centers, cell, k=min(4 * k, len(x) - 1), n_probe=self._n_probe_eff, exclude_self=True)
        self._sinkhorn_dual = fit_atlas_sinkhorn_dual(nb, d, sample_weights=weight, k_tau=k).cpu()
        nb, d = nb[:, :k].contiguous(), d[:, :k].contiguous()
        self._sinkhorn_gamma = fit_atlas_sinkhorn_gamma(nb, d)
        links, nb, d = fit_routes(x, centers, cell, nb, self._n_probe_eff)
        self._list_links = links.cpu()
        self._ood_state = fit_ood_state(nb, d)
        self.__dict__["_shift_ref_cache"] = None
        self._macro_assign_ref = self._macro_assign_ref[chosen]
        self._ivf_centroids, self._ivf_assign = centers.cpu(), cell.cpu()
        self._X_ref, self._Y_ref = x.cpu(), y.cpu()
        self._every_row, self._is_atlas, self._n_ref, self._row_ref = False, True, len(pick), None
        stands_for = weight.double().cpu().numpy() * np.asarray(self._ref_ht_weights)[chosen.numpy()]
        self._ref_ht_weights = stands_for * (len(self.embedding_) / stands_for.sum())                 # rows of the data that each landmark stands for
        self._dev_cache = None
        return self

    @xp.legacy_caller
    def _ensure_ivf(self, dev: xp.device | None = None, *, force: bool = False) -> None:
        """Build the IVF partition lazily only when CPU, atlas, or partial_fit actually needs it."""
        if getattr(self, "metric", "euclidean") == "precomputed" or getattr(self, "_X_ref", None) is None:
            return
        if self._ivf_centroids is not None:
            return
        if dev is None:
            dev = get_device(self.device_str)
        if not force and dev.type == "cuda" and not getattr(self, "_is_atlas", False):
            return
        X_t = self._X_ref.to(dev)
        M_ivf = min(self.n_ivf, max(4, len(X_t) // 2))
        ivf_centroids, ivf_assign, _ = density_tempered_seeding(
            X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
        )
        self._ivf_centroids = ivf_centroids.detach().cpu()
        self._ivf_assign = ivf_assign.detach().cpu()

    def _query_device(self, n_queries: int = 0) -> xp.device:
        """The device of transform(): the CPU if the GPU has no room for the reference, which may be every fitted row."""
        if getattr(self, "_X_ref_sparse", None) is not None:
            return xp.device("cpu")
        want = get_device(self.device_str)
        dev = self._every_row_device() if getattr(self, "_every_row", False) else want
        if dev != want:
            warnings.warn('The CUDA driver is unavailable; placing new rows on the CPU instead.', RuntimeWarning, stacklevel=4)
        if dev.type != "cuda" or not getattr(self, "_every_row", False):
            return dev
        N, D = self._X_ref.shape
        # Queries stream in chunks of at most min(1 << 18, (1 << 25) // D) rows; size GPU headroom for one chunk.
        q_stream = min(max(0, int(n_queries)), max(64, min(1 << 18, (1 << 25) // max(D, 1))))
        q_bytes = q_stream * (4 * D + 128)
        free = max(0, int(xp.cuda.mem_get_info(dev)[0]) + int(xp.cuda.memory_reserved(dev)) - int(xp.cuda.memory_allocated(dev)))
        if self._dev_cache is not None and self._dev_cache["dev"].type == "cuda":
            if q_bytes == 0 or q_bytes + 3e8 <= free:
                return self._dev_cache["dev"]
            warnings.warn(f"Query chunk ({q_stream:,} of {n_queries:,} rows) needs about {(q_bytes + 3e8) / 2**30:.1f} GB of GPU memory, {free / 2**30:.1f} GB are free; "
                          "placing new rows on the CPU.", RuntimeWarning, stacklevel=4)
            return xp.device("cpu")
        copy_width = 4 * D
        if xp.native():
            from ._native.reference import resident
            if resident(self._X_ref, dev) is not None:
                copy_width = 0
        need = N * (copy_width + 110) + q_bytes + 3e8
        if need <= free:
            return dev
        warnings.warn(f"The {N:,} reference rows need about {need / 2**30:.1f} GB of GPU memory, {free / 2**30:.1f} GB are free; "
                      "placing new rows on the CPU.", RuntimeWarning, stacklevel=4)
        return xp.device("cpu")

    @xp.legacy_caller
    def _get_dev_state(self, dev: xp.device) -> dict:
        if self._dev_cache is not None and self._dev_cache["dev"] == dev:
            return self._dev_cache
        self._ensure_ivf(dev)
        is_pre = getattr(self, "metric", "euclidean") == "precomputed"
        old = getattr(self, "_ood_state", {})
        if "null" in old and "listed" not in old and self._X_ref is None:                # of a version that did not count it, and there are no features to count it from
            self._ood_state = {**old, "listed": xp.ones_like(old["d_ref"])}
        elif "null" not in old or ("listed" not in old and not getattr(self, "_is_atlas", False)):
            self._rebuild_query_state(dev)
        sr = self._shift_ref.to(dev) if is_pre else self.__dict__.get("_shift_ref_cache")
        if sr is not None and sr.device != dev:
            sr = xp.migrate(sr).to(dev)
        if getattr(self, "_every_row", False) and dev.type == "cuda":
            from ._list_search import transfer_reference
            from ._screen import supported
            # A full product consumes rows. Selected lists consume
            # columns. Never transpose a complete matrix just to undo it.
            dense = (xp.native() and self._n_probe_eff >= len(self._ivf_centroids)
                     and supported(*self._X_ref.shape, dev))
            if dense:
                from ._native.reference import resident
                reference = resident(self._X_ref, dev)
                if reference is None:
                    from ._native.reference import unpack_into
                    reference = xp.empty(self._X_ref.shape, device=dev, dtype=xp.float32)
                    if not unpack_into(self._X_ref, reference):
                        reference.copy_(self._X_ref)
            else:
                reference = transfer_reference(self._X_ref, dev)
        else:
            reference = getattr(self, "_X_ref_sparse", None) if self._X_ref is None else self._X_ref.to(dev)
        st = {
            "dev": dev,
            "X_ref": reference,
            "Y_ref": self._Y_ref.to(dev),
            "ivf_c": None if self._ivf_centroids is None else self._ivf_centroids.to(dev),
            "ivf_a": None if self._ivf_assign is None else self._ivf_assign.to(dev),
            "mac_c": None if self._macro_centroids is None else self._macro_centroids.to(dev),
            "Z_ref": self._Z_ref.to(dev),
            "m_tilde": self._m_tilde.to(dev),
            "shift_ref": sr,
            "list_links": None if getattr(self, "_list_links", None) is None else self._list_links.to(dev),
            "sinkhorn_dual": None if getattr(self, "_sinkhorn_dual", None) is None else self._sinkhorn_dual.to(dev),
            "sinkhorn_gamma": float(getattr(self, "_sinkhorn_gamma", 0.5)),
            "D_macro": None if getattr(self, "_D_macro_ref", None) is None else self._D_macro_ref.to(dev),
            "macro_assign": None if getattr(self, "_macro_assign_ref", None) is None else self._macro_assign_ref.to(dev),
            "ood_state": {k: (v.to(dev) if isinstance(v, xp.Tensor) else v) for k, v in self._ood_state.items()},
        }
        if not getattr(self, "_is_atlas", False):
            from ._place import FinishedMap
            st["map"] = FinishedMap(st["X_ref"], st["Y_ref"], st["ood_state"]["d_ref"], st["ood_state"]["listed"], int(getattr(self, "_k_eff", min(self.n_neighbors, len(st["Y_ref"])))))
        if getattr(self, "_every_row", False):
            from ._graph_cuda import ListSearch
            st["row_search"] = ListSearch(st["X_ref"], st["ivf_a"], st["ivf_c"], self._n_probe_eff)
        self._dev_cache = st
        return st

    def fit_transform(self, X, y=None) -> np.ndarray:
        del y
        self.fit(X)
        return self.embedding_.copy()

    @xp.entry
    def transform_with_diagnostics(
        self,
        X_new,
        n_newton: int = 10,
        compute_ift: bool = True,
        return_diagnostics: bool = True,
        chunk_size: int = 4096,
    ) -> dict[str, np.ndarray]:
        """Zero-drift online local-mode projection, calibrated novelty, and distortion diagnostics."""
        from . import _host
        n_rows = int(X_new.shape[0]) if hasattr(X_new, "shape") and len(X_new.shape) >= 1 else None
        with _host.use_threads(getattr(self, "n_jobs", None), n_rows=n_rows):
            return self._transform_with_diagnostics_impl(
                X_new,
                n_newton=n_newton,
                compute_ift=compute_ift,
                return_diagnostics=return_diagnostics,
                chunk_size=chunk_size,
            )

    def _transform_with_diagnostics_impl(
        self,
        X_new,
        n_newton: int = 10,
        compute_ift: bool = True,
        return_diagnostics: bool = True,
        chunk_size: int = 4096,
    ) -> dict[str, np.ndarray]:
        if n_newton < 0 or chunk_size < 1:
            raise ValueError("Expected nonnegative n_newton and positive chunk_size")
        from ._pbx import check_pbx_latent_compatibility, is_pbx_source, load_pbx_with_provenance
        if is_pbx_source(X_new):
            X_new, _pbx_prov = load_pbx_with_provenance(X_new)
            check_pbx_latent_compatibility(self, _pbx_prov["latent_fingerprint"], op="transform")
        metric = getattr(self, "metric", "euclidean")
        n_q_est = int(X_new.shape[0]) if hasattr(X_new, "shape") and len(X_new.shape) >= 1 else 0
        dev = self._query_device(n_queries=n_q_est)
        xp.require_backend(dev)
        if metric == "precomputed":
            st = self._get_dev_state(dev)
            n_ref = int(getattr(self, "_n_ref", len(self._Y_ref)))
            k = getattr(self, "_k_eff", min(self.n_neighbors, n_ref))
            d_scale = float(getattr(self, "_x_scale", 1.0))
            q_idx, q_dists, q_valid = parse_precomputed_query(X_new, n_ref, k, dev, d_scale=d_scale)
            out = self._place_neighbors(None, q_idx, q_dists, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size, q_valid=q_valid)
            return {name: value.cpu().numpy() for name, value in out.items()}

        is_sp = _is_sparse(X_new)
        is_backed = _is_backed_dataset(X_new)
        if not getattr(self, "has_latent_structure_", True):
            shp = X_new.shape if (is_sp or is_backed) else np.asarray(X_new).shape
            if len(shp) != 2:
                raise ValueError(f"Expected 2D matrix (M, 0), got shape {shp}")
            if shp[1] != 0:
                raise ValueError(f"Expected 0 features for an empty-latent MERIDIAN model, got {shp[1]}")
            M = int(shp[0])
            warnings.warn(
                f"MERIDIAN model was fit on an empty (N, 0) latent; returning empty ({M}, 0) transform.",
                UserWarning,
                stacklevel=2,
            )
            out_e: dict[str, np.ndarray] = {"Y": np.empty((M, 0), dtype=np.float32)}
            if return_diagnostics:
                out_e["novelty"] = np.full(M, np.nan, dtype=np.float32)
                out_e["in_dist_support"] = np.zeros(M, dtype=bool)
                out_e["distortion_kl"] = np.full(M, np.nan, dtype=np.float32)
            return out_e
        sp_ref = getattr(self, "_X_ref_sparse", None)
        ref_d = sp_ref.shape[1] if sp_ref is not None else self._X_ref.shape[1]
        if is_sp or is_backed:
            if len(X_new.shape) != 2:
                raise ValueError(f"Expected 2D matrix (M, D), got shape {X_new.shape}")
            _validate_real_dtype(X_new, "X_new")
            if X_new.shape[1] != ref_d:
                raise ValueError(f"Expected {ref_d} features, got {X_new.shape[1]}")
            if sp_ref is None and getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(
                    self,
                    _materialize_backed(X_new) if is_backed else X_new,
                    n_newton=n_newton,
                    compute_ift=compute_ift,
                    diagnostics=return_diagnostics,
                )
            X_src = X_new.tocsr() if is_sp else (_materialize_backed(X_new) if sp_ref is not None else X_new)
            M, D = int(X_src.shape[0]), int(X_src.shape[1])
        else:
            X_src = np.asarray(X_new)
            if X_src.ndim != 2:
                raise ValueError(f"Expected 2D array (M, D), got shape {X_src.shape}")
            _validate_real_dtype(X_src, "X_new")
            if X_src.shape[1] != ref_d:
                raise ValueError(f"Expected {ref_d} features, got {X_src.shape[1]}")
            if sp_ref is None and getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(self, X_src, n_newton=n_newton, compute_ift=compute_ift, diagnostics=return_diagnostics)
            M, D = int(X_src.shape[0]), int(X_src.shape[1])

        if sp_ref is not None:
            from ._sparse_knn import SparseNormalizedCSR, sparse_knn
            run_dev = xp.device("cpu")
            xp.require_backend(run_dev)
            st = self._get_dev_state(run_dev)
            k = getattr(self, "_k_eff", min(self.n_neighbors, len(sp_ref)))
            n_probe_eff = getattr(self, "_n_probe_eff", self.n_probe)
            if M == 0:
                from scipy import sparse as _sp
                empty_q = SparseNormalizedCSR.from_query(
                    _sp.csr_matrix((0, sp_ref.full_dim), dtype=np.float32), sp_ref
                )
                empty_idx = xp.empty((0, k), device=run_dev, dtype=xp.long)
                empty_d = xp.empty((0, k), device=run_dev, dtype=xp.float32)
                out = self._place_neighbors(empty_q, empty_idx, empty_d, st, n_newton, compute_ift,
                                            return_diagnostics, chunk_size=chunk_size)
                return {name: value.cpu().numpy() for name, value in out.items()}
            Q_sp = SparseNormalizedCSR.from_query(X_src, sp_ref)
            q_idx, q_dists = sparse_knn(
                Q_sp, sp_ref, k=k, ivf_centroids=st["ivf_c"], ivf_assign=st["ivf_a"],
                n_probe=n_probe_eff, exclude_self=False, dev=run_dev,
            )
            out = self._place_neighbors(Q_sp, q_idx, q_dists, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size)
            return {name: value.cpu().numpy() for name, value in out.items()}

        def _run_on(run_dev: xp.device) -> dict[str, np.ndarray]:
            st = self._get_dev_state(run_dev)
            x_mean = getattr(self, "_x_mean", None)
            x_scale = float(getattr(self, "_x_scale", 1.0))
            k = getattr(self, "_k_eff", min(self.n_neighbors, st["X_ref"].shape[0]))
            n_probe_eff = getattr(self, "_n_probe_eff", self.n_probe)
            if M == 0:
                empty_q = xp.empty((0, D), device=run_dev, dtype=xp.float32)
                empty_idx = xp.empty((0, k), device=run_dev, dtype=xp.long)
                empty_d = xp.empty((0, k), device=run_dev, dtype=xp.float32)
                out = self._place_neighbors(empty_q, empty_idx, empty_d, st, n_newton, compute_ift,
                                            return_diagnostics, chunk_size=chunk_size)
                return {name: value.cpu().numpy() for name, value in out.items()}

            search, at_once, place_chunk = st.get("row_search"), chunk_size, chunk_size
            if search is None:
                def search(Q, k):
                    ids, _ = ivf_knn(st["X_ref"], st["ivf_c"], st["ivf_a"], k=k, n_probe=n_probe_eff, exclude_self=False, Q=Q)
                    return nearest_first(Q, st["X_ref"], ids, k)
            else:
                at_once = 1 << 18                                                        # one pass over the lists serves many queries
                if not return_diagnostics:
                    place_chunk = max(64, (1 << 26) // (2 * k * k))
            # Stream large/wide non-atlas query batches in memory-bounded chunks (never densify all at once!)
            q_chunk = min(M, max(64, min(at_once, (1 << 25) // max(D, 1))))

            def query_block(rows):
                if "row_search" in st and run_dev.type == "cuda" and metric == "euclidean" and not (is_sp or is_backed):
                    from ._list_search import transfer_euclidean
                    return transfer_euclidean(rows, x_mean, x_scale, run_dev)
                prepare = preprocess_transform if q_chunk >= M else normalize_rows_float32
                return xp.as_tensor(prepare(rows, metric, x_mean, x_scale), device=run_dev, dtype=xp.float32)

            if q_chunk >= M:
                X_q = query_block(X_src)
                q_idx, q_dists = search(X_q, k)
                out = self._place_neighbors(X_q, q_idx, q_dists, st, n_newton, compute_ift,
                                            return_diagnostics, chunk_size=place_chunk)
                return {name: value.cpu().numpy() for name, value in out.items()}

            out_dim = int(st["Y_ref"].shape[1])
            keys = ["Y"]
            if return_diagnostics:
                keys.extend(["novelty", "in_dist_support", "distortion_kl"])
                if compute_ift and st.get("X_ref") is not None:
                    keys.extend(["crowding_anisotropy", "jacobian_norm"])
            res_np = {key: np.empty((M, out_dim) if key == "Y" else M, dtype=np.float32) for key in keys}
            for a in range(0, M, q_chunk):
                b = min(a + q_chunk, M)
                part = X_src if (is_sp and a == 0 and b == M) else X_src[a:b]
                X_q = query_block(part)
                q_idx, q_dists = search(X_q, k)
                part = self._place_neighbors(X_q, q_idx, q_dists, st, n_newton, compute_ift,
                                             return_diagnostics, chunk_size=place_chunk)
                for key in keys:
                    res_np[key][a:b] = part[key].cpu().numpy()
            return res_np

        try:
            return _run_on(dev)
        except RuntimeError as exc:
            if not xp.allocation_error(exc) or dev.type != "cuda" or not getattr(self, "_every_row", False):
                raise
            self._dev_cache = None
            xp.cuda.empty_cache()
            warnings.warn(
                "GPU ran out of memory while placing new rows against the every-row reference; "
                "retrying on the CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            if xp.native():
                raise xp.HostQuery
            return _run_on(xp.device("cpu"))

    def _place_neighbors(self, X_q, q_idx, q_dists, st, n_newton, compute_ift,
                         diagnostics, chunk_size=65536, q_valid=None):
        return place_queries_with_diagnostics(
            X_q=X_q,
            q_idx=q_idx,
            q_dists=q_dists,
            dev_state=st,
            ood_dev_state=st["ood_state"],
            med_d_macro=self._med_d_macro,
            R0=self._R0,
            n_newton=n_newton,
            compute_ift=compute_ift,
            return_diagnostics=diagnostics,
            chunk_size=chunk_size,
            q_valid=q_valid,
            landmarks=getattr(self, "_is_atlas", False),
        )

    @xp.entry
    def partial_fit(
        self,
        X_new,
        *,
        freeze_reference: bool = True,
        n_update_epochs: int | None = None,
        atlas_size: int | None = None,
    ) -> "MERIDIAN":
        from . import _host
        n_rows = int(X_new.shape[0]) if hasattr(X_new, "shape") and len(X_new.shape) >= 1 else None
        with _host.use_threads(getattr(self, "n_jobs", None), n_rows=n_rows):
            return self._partial_fit_impl(
                X_new,
                freeze_reference=freeze_reference,
                n_update_epochs=n_update_epochs,
                atlas_size=atlas_size,
            )

    def _partial_fit_impl(
        self,
        X_new,
        *,
        freeze_reference: bool = True,
        n_update_epochs: int | None = None,
        atlas_size: int | None = None,
    ) -> "MERIDIAN":
        """Incrementally stream/append a new batch into the atlas.

        With ``freeze_reference=True`` (default), existing coordinates stay bit-for-bit
        unchanged (zero reference drift) while the living search index and novelty calibration
        absorb the new batch. With ``freeze_reference=False``, old and new points undergo
        warm-started Phase-B relaxation preserving global orientation.

        A model that keeps every row as its reference keeps the new ones, too. With ``atlas_size``, it keeps no more than
        that many landmarks after the update.
        """
        from ._pbx import check_pbx_latent_compatibility, is_pbx_source, load_pbx_with_provenance
        if is_pbx_source(X_new):
            X_new, _pbx_prov = load_pbx_with_provenance(X_new)
            check_pbx_latent_compatibility(self, _pbx_prov["latent_fingerprint"], op="partial_fit")
        if not getattr(self, "has_latent_structure_", True):
            from scipy import sparse as _sp
            shp = X_new.shape if _sp.issparse(X_new) else np.asarray(X_new).shape
            if len(shp) != 2:
                raise ValueError(f"Expected 2D matrix (M, 0), got shape {shp}")
            if shp[1] != 0:
                raise ValueError(f"Expected 0 features for an empty-latent MERIDIAN model, got {shp[1]}")
            n_tot = int(getattr(self, "_n_ref", 0)) + int(shp[0])
            return self._fit_empty_latent(n_tot)
        from ._incremental import partial_fit_meridian
        return partial_fit_meridian(
            self,
            X_new,
            freeze_reference=freeze_reference,
            n_update_epochs=n_update_epochs,
            atlas_size=None if atlas_size is None else int(atlas_size),
        )

    def transform(self, X_new) -> np.ndarray:
        return self.transform_with_diagnostics(X_new, compute_ift=False, return_diagnostics=False)["Y"]

    def calibrate_novelty(self, X_cal, n_newton: int = 10, chunk_size: int = 4096) -> "MERIDIAN":
        """Calibrate split-conformal novelty p-values on a held-out exchangeable calibration set.

        Scores ``X_cal`` via :meth:`transform_with_diagnostics` and stores sorted float64
        calibration novelty scores in ``self._conformal_cal_novelty_`` (persisted cleanly
        across :meth:`save` / :meth:`load` with zero effect on existing embeddings).
        """
        if not hasattr(self, "embedding_"):
            raise ValueError("MERIDIAN model must be fitted before calling calibrate_novelty().")
        diag = self.transform_with_diagnostics(
            X_cal, n_newton=n_newton, compute_ift=False, return_diagnostics=True, chunk_size=chunk_size
        )
        cal_scores = np.asarray(diag["novelty"], dtype=np.float64)
        if cal_scores.ndim != 1 or cal_scores.size < 1:
            raise ValueError("X_cal must contain at least 1 calibration observation.")
        if not np.isfinite(cal_scores).all():
            raise ValueError("Calibration novelty scores must be finite.")
        self._conformal_cal_novelty_ = np.sort(cal_scores)
        return self

    def novelty_pvalues(
        self,
        X_query,
        X_cal=None,
        *,
        alpha: float = 0.10,
        n_newton: int = 10,
        chunk_size: int = 4096,
    ) -> dict[str, Any]:
        """Project ``X_query`` and return split-conformal novelty p-values and BH FDR calls.

        Uses ``X_cal`` if supplied (without mutating ``self``), otherwise the sorted calibration
        scores stored by :meth:`calibrate_novelty`. Raises ``ValueError`` if neither is available.
        """
        from ._conformal import conformal_novelty_pvalues

        if not hasattr(self, "embedding_"):
            raise ValueError("MERIDIAN model must be fitted before calling novelty_pvalues().")
        if X_cal is not None:
            cal_diag = self.transform_with_diagnostics(
                X_cal, n_newton=n_newton, compute_ift=False, return_diagnostics=True, chunk_size=chunk_size
            )
            cal_scores = np.asarray(cal_diag["novelty"], dtype=np.float64)
        else:
            cal_scores = getattr(self, "_conformal_cal_novelty_", None)
            if cal_scores is None:
                raise ValueError(
                    "Model has no novelty calibration scores; call calibrate_novelty(X_cal) or pass X_cal=."
                )
        diag = self.transform_with_diagnostics(
            X_query, n_newton=n_newton, compute_ift=False, return_diagnostics=True, chunk_size=chunk_size
        )
        conf = conformal_novelty_pvalues(diag["novelty"], cal_scores, alpha=alpha)
        return {
            "embedding": diag["Y"],
            "novelty": diag["novelty"],
            "p_values": conf["p_values"],
            "q_values": conf["q_values"],
            "is_novel": conf["is_novel"],
            "in_dist_support": diag["in_dist_support"],
            "distortion_kl": diag["distortion_kl"],
            "alpha": conf["alpha"],
            "n_cal": conf["n_cal"],
        }

    def save(self, path: str) -> None:
        state = {k: v for k, v in self.__dict__.items() if k != "_dev_cache"}
        with open(path, "wb") as f:
            # Protocol 5 writes contiguous NumPy storage directly. Earlier
            # protocols materialize a second reference as a bytes object.
            pickle.dump(state, f, protocol=5)

    @staticmethod
    @xp.on_host
    def _migrate_state(raw: dict) -> dict:
        raw.pop("_dev_cache", None)
        raw = xp.migrate(raw)
        # Backward compatibility for pre-v0.8 pickles storing "_shift_ref" directly in __dict__
        if "_shift_ref" in raw:
            raw["_shift_ref_cache"] = raw.pop("_shift_ref")
        # Backward compatibility for v0.19/v0.20 every-row pickles storing "_ref_rows" instead of "_row_ref"
        if raw.get("_every_row") and "_row_ref" not in raw and "_ref_rows" in raw:
            first = xp.as_tensor(raw.pop("_ref_rows"), dtype=xp.int64)
            emb = np.asarray(raw["embedding_"], dtype=np.float32)
            at = xp.full((len(emb),), -1, dtype=xp.int64)
            at[first] = xp.arange(len(first), dtype=xp.int64)
            missing = (at < 0).nonzero().flatten().tolist()
            if missing:
                y_ref = np.asarray(raw["_Y_ref"], dtype=np.float32)
                place = {np.ascontiguousarray(y_ref[r]).tobytes(): r for r in range(len(y_ref))}
                for i in missing:
                    key = np.ascontiguousarray(emb[i]).tobytes()
                    if key in place:
                        at[i] = place[key]
                    else:
                        at[i] = int(np.argmin(np.sum((y_ref - emb[i]) ** 2, axis=1)))
            raw["_row_ref"] = at.to(xp.int32)
        return raw

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(self._migrate_state(dict(state)))
        self._dev_cache = None

    @classmethod
    def _load_legacy_torch_pickle(cls, f):
        """Decode legacy pre-0.25.0 PyTorch CPU tensor pickles without PyTorch installed."""
        import collections
        import io
        import struct
        import zipfile

        _STORAGES = {
            "FloatStorage": np.float32,
            "DoubleStorage": np.float64,
            "HalfStorage": np.float16,
            "LongStorage": np.int64,
            "IntStorage": np.int32,
            "ShortStorage": np.int16,
            "ByteStorage": np.uint8,
            "CharStorage": np.int8,
            "BoolStorage": np.bool_,
            "UntypedStorage": np.uint8,
        }

        class _Storage:
            def __init__(self, data: np.ndarray):
                self.data = data

        class _TypedStorage:
            def __init__(self, dtype):
                self.dtype = np.dtype(dtype)

        def _storage_dtype(st_cls) -> np.dtype:
            if isinstance(st_cls, _TypedStorage):
                return st_cls.dtype
            return np.dtype(np.uint8)

        def _load_from_bytes(blob: bytes):
            bio = io.BytesIO(blob)
            if zipfile.is_zipfile(bio):
                bio.seek(0)
                with zipfile.ZipFile(bio, "r") as zf:
                    names = zf.namelist()
                    pkl_name = next((n for n in names if n.endswith("/data.pkl") or n == "data.pkl"), None)
                    if pkl_name is None:
                        raise RuntimeError("Unrecognized legacy PyTorch checkpoint archive (missing data.pkl).")
                    prefix = pkl_name[:-len("data.pkl")]
                    loaded = {}

                    class _ZipInner(pickle.Unpickler):
                        def find_class(self, module, name):
                            if module == "torch" and name in _STORAGES:
                                return _TypedStorage(_STORAGES[name])
                            if module == "torch" and name == "Size":
                                return tuple
                            if module == "collections" and name == "OrderedDict":
                                return collections.OrderedDict
                            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                                return _rebuild
                            return super().find_class(module, name)

                        def persistent_load(self, pid):
                            if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                                _, st_cls, key, _loc, numel = pid[:5]
                                if key not in loaded:
                                    raw_bytes = zf.read(f"{prefix}data/{key}")
                                    dt = _storage_dtype(st_cls)
                                    loaded[key] = _Storage(np.frombuffer(raw_bytes, dtype=dt, count=int(numel)).copy())
                                return loaded[key]
                            raise RuntimeError(f"Unsupported legacy PyTorch persistent storage record: {pid!r}")

                    return _ZipInner(io.BytesIO(zf.read(pkl_name))).load()

            # PyTorch's standard pickle.dump(tensor) legacy 5-record stream inside _load_from_bytes
            bio.seek(0)
            _magic = pickle.load(bio)
            _proto = pickle.load(bio)
            _sysinfo = pickle.load(bio)
            specs = {}

            class _LegacyInner(pickle.Unpickler):
                def find_class(self, module, name):
                    if module == "torch" and name in _STORAGES:
                        return _TypedStorage(_STORAGES[name])
                    if module == "torch" and name == "Size":
                        return tuple
                    if module == "collections" and name == "OrderedDict":
                        return collections.OrderedDict
                    if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                        return _rebuild
                    return super().find_class(module, name)

                def persistent_load(self, pid):
                    if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                        _, st_cls, key, _loc, numel = pid[:5]
                        if key not in specs:
                            specs[key] = _Storage(np.empty(0, dtype=_storage_dtype(st_cls)))
                            specs[key]._dt = _storage_dtype(st_cls)
                            specs[key]._numel = int(numel)
                        return specs[key]
                    raise RuntimeError(f"Unsupported legacy PyTorch stream storage record: {pid!r}")

            result = _LegacyInner(bio).load()
            keys = pickle.load(bio)
            for key in keys:
                st = specs[key]
                n_read = struct.unpack("<q", bio.read(8))[0]
                dt = st._dt
                raw_bytes = bio.read(n_read * dt.itemsize)
                st.data = np.frombuffer(raw_bytes, dtype=dt, count=n_read).copy()
            return result

        def _rebuild(storage, storage_offset, size, stride, *rest):
            if not isinstance(storage, _Storage):
                raise RuntimeError("Unsupported legacy PyTorch tensor storage type.")
            arr = storage.data
            item = arr.dtype.itemsize
            shape = tuple(int(s) for s in size)
            strides = tuple(int(st) * item for st in stride)
            base = arr[int(storage_offset):]
            if 0 in shape:
                view = np.empty(shape, dtype=arr.dtype)
            else:
                view = np.lib.stride_tricks.as_strided(base, shape=shape, strides=strides).copy()
            return xp.as_tensor(view)

        class _Outer(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch.storage" and name == "_load_from_bytes":
                    return _load_from_bytes
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return _rebuild
                if module == "torch" and name == "Size":
                    return tuple
                if module == "torch" and name == "device":
                    return lambda *a, **kw: "cpu"
                if module == "torch" and name in _STORAGES:
                    return _TypedStorage(_STORAGES[name])
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                return super().find_class(module, name)

        return _Outer(f).load()

    @classmethod
    def load(cls, path: str) -> "MERIDIAN":
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            try:
                raw = pickle.load(f)
            except ModuleNotFoundError as exc:
                if exc.name != "torch" and not (exc.name or "").startswith("torch."):
                    raise
                f.seek(0)
                try:
                    raw = cls._load_legacy_torch_pickle(f)
                except Exception as legacy_exc:
                    raise RuntimeError(
                        "Failed to load a legacy PyTorch checkpoint without PyTorch installed. "
                        "Load and re-save it once in an environment with PyTorch installed to "
                        f"migrate it to the torch-free format ({legacy_exc})."
                    ) from exc
        obj.__dict__.update(cls._migrate_state(dict(raw.__dict__ if isinstance(raw, cls) else raw)))
        obj._dev_cache = None
        return obj

    def _rebuild_query_state(self, dev: xp.device) -> None:
        """Recompute novelty calibration for a model saved before v0.3."""
        with xp.no_grad():
            self._ensure_ivf(dev)
            X = self._X_ref.to(dev)
            cells = None if self._ivf_centroids is None else self._ivf_centroids.to(dev)
            cell_of = None if self._ivf_assign is None else self._ivf_assign.to(dev)
            k, n = self._k_eff, len(X)
            atlas = getattr(self, "_is_atlas", False) and getattr(self, "_list_links", None) is not None
            if atlas:
                from ._atlas import AtlasIndex
                routed = AtlasIndex(dict(X_ref=X, ivf_c=cells, ivf_a=cell_of, list_links=self._list_links.to(dev)),
                                    k + 1, self._n_probe_eff)
                ids, dist = routed(X)
                keep = ids != xp.arange(n, device=dev)[:, None]
                keep[:, -1] &= ~keep.all(1)
                ids, dist = ids[keep].view(n, k), dist[keep].view(n, k)
            else:
                k_sh = min(4 * k, max(1, n - 1))
                ids_all, dist_all = ivf_knn(X, cells, cell_of, k=k_sh, n_probe=self._n_probe_eff, exclude_self=True)
                ids, dist = ids_all[:, :k].contiguous(), dist_all[:, :k].contiguous()
            self._ood_state = fit_ood_state(ids, dist)
            self.__dict__["_shift_ref_cache"] = None
