"""Developable-sheet macro metric via Gauss's Theorema Egregium.

A two-dimensional sheet coiled or folded in higher-dimensional space has zero
intrinsic Gaussian curvature: its graph geodesics admit a low-distortion
isometric chart in R^2 while diverging strongly from ambient Euclidean chords.
Curved non-developable surfaces (spheres, tori, saddles) and higher-dimensional
clouds incur intrinsic distortion whenever flattened into R^2.

For each connected component of the symmetric mutual-kNN patch graph, this
module fits one 2D isometric chart Z by stress majorization on shortest-path
distances G and measures five dimensionless ratios:

  e_chart : ||D(Z) - G|| / ||G||         (global geodesic-to-chart distortion)
  e_edge  : ||D_E(Z) - D_E(X)|| / ||D_E|| (local edge-length distortion)
  e_thick : median_u sqrt(E_{>2} / E_all) (local out-of-2D-tangent-plane ratio)
  e_1d    : max(e_topo, e_spec) where e_topo = max(0, 1 - (|E|-|V|+1)/|V|) (Euler Betti-1)
            and e_spec = (1 - H_2(p))^2, p = lam_2/(lam_1+lam_2) (2-hop tangent entropy deficit)
  e_bend  : ||G - D(X)|| / ||G||          (extrinsic bending vs ambient chords)

The continuous developability weight is simply:

    alpha = sqrt(max(0, 1 - (e_chart + e_edge + e_thick + e_1d) / e_bend))

with minimal structural connectivity guards (MIN_MUTUAL = 2, >= 6 patches, >= 4 points for rank-3 SVD) and zero degree vetoes or retry ladders:
whenever flattening into R^2 costs at least as much intrinsic distortion as the
extrinsic bending it removes, alpha is exactly 0 and ambient distances are kept
unchanged.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path

MIN_MUTUAL = 2
_CPU_BATCH_BUDGET_BYTES = 128 * 1024 * 1024

try:
    from numba import njit as _njit

    @_njit(cache=True)
    def _uf_roots(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Path-halving union-find with min-index roots (matches SciPy CC order)."""
        p = np.arange(n, dtype=np.int64)
        for i in range(u.shape[0]):
            a = u[i]
            b = v[i]
            while p[a] != a:
                p[a] = p[p[a]]
                a = p[a]
            while p[b] != b:
                p[b] = p[p[b]]
                b = p[b]
            if a != b:
                if a < b:
                    p[b] = a
                else:
                    p[a] = b
        for i in range(n):
            r = i
            while p[r] != r:
                r = p[r]
            p[i] = r
        return p
except Exception:
    _uf_roots = None


def _cov_chunk_rows(budget_bytes: int, k_patches: int, mat_cov_bytes: int) -> int:
    """Max point rows per covariance outer-product chunk fitting inside budget_bytes."""
    return max(1, (budget_bytes - k_patches * mat_cov_bytes) // max(mat_cov_bytes, 1))


def _batch_budget_bytes(dev: torch.device, override: int | None = None) -> int:
    """Memory budget for batched float64 eigendecompositions (free VRAM // 8 on CUDA)."""
    if override is not None:
        return max(0, int(override))
    if dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            return max(0, min(int(free_b) // 8, 64 * 1024 * 1024))
        except Exception:
            return _CPU_BATCH_BUDGET_BYTES
    return _CPU_BATCH_BUDGET_BYTES


def _pairdist(X: np.ndarray) -> np.ndarray:
    s = (X * X).sum(1)
    d2 = np.maximum(s[:, None] + s[None, :] - 2.0 * (X @ X.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def _pairdist_t(X: torch.Tensor) -> torch.Tensor:
    s = (X * X).sum(1)
    d2 = (s.unsqueeze(1) + s.unsqueeze(0) - 2.0 * (X @ X.T)).clamp_min_(0.0)
    d2.fill_diagonal_(0.0)
    return torch.sqrt(d2)


def _classical_mds2(G: np.ndarray, m: np.ndarray, dev: torch.device | None = None) -> np.ndarray:
    w = m / max(m.sum(), 1e-12)
    if dev is not None and dev.type == "cuda":
        G_t = torch.as_tensor(G, device=dev, dtype=torch.float64)
        w_t = torch.as_tensor(w, device=dev, dtype=torch.float64)
        D2 = G_t * G_t
        row = D2 @ w_t
        B = -0.5 * (D2 - row.unsqueeze(1) - row.unsqueeze(0) + (w_t @ row))
        sw = torch.sqrt(w_t)
        vals, vecs = torch.linalg.eigh((sw.unsqueeze(1) * B) * sw.unsqueeze(0))
        top_v = vals[-2:].flip(0).clamp_min(0.0)
        top_u = vecs[:, -2:].flip(1)
        return ((top_u / sw.unsqueeze(1).clamp_min(1e-12)) * torch.sqrt(top_v).unsqueeze(0)).cpu().numpy()
    D2 = G * G
    row = D2 @ w
    B = -0.5 * (D2 - row[:, None] - row[None, :] + float(w @ row))
    sw = np.sqrt(w)
    vals, vecs = np.linalg.eigh((sw[:, None] * B) * sw[None, :])
    top = np.argsort(vals)[::-1][:2]
    lam = np.maximum(vals[top], 0.0)
    return (vecs[:, top] / np.maximum(sw[:, None], 1e-12)) * np.sqrt(lam)[None, :]


def _smacof(G: np.ndarray, W: np.ndarray, Z0: np.ndarray, steps: int = 80, dev: torch.device | None = None) -> np.ndarray:
    if dev is not None and dev.type == "cuda":
        G_t = torch.as_tensor(G, device=dev, dtype=torch.float64)
        W_t = torch.as_tensor(W, device=dev, dtype=torch.float64)
        Z = torch.as_tensor(Z0, device=dev, dtype=torch.float64).clone()
        L = torch.diag(W_t.sum(1)) - W_t
        vals, vecs = torch.linalg.eigh(L)
        tol_v = float(vals.max().item()) * 1e-12
        inv_v = torch.where(vals > tol_v, 1.0 / vals.clamp_min(1e-30), torch.zeros_like(vals))
        L_pinv = (vecs * inv_v.unsqueeze(0)) @ vecs.T
        WG = W_t * G_t
        for st in range(steps):
            D = _pairdist_t(Z)
            B_off = torch.where(D > 1e-12, -WG / D.clamp_min(1e-30), torch.zeros_like(D))
            B_off.fill_diagonal_(0.0)
            B_off.diagonal().copy_(-B_off.sum(1))
            Z_new = L_pinv @ (B_off @ Z)
            Z_new -= Z_new.mean(dim=0, keepdim=True)
            if (st + 1) % 10 == 0 and float(torch.linalg.norm(Z_new - Z).item()) <= 1e-6 * max(float(torch.linalg.norm(Z).item()), 1.0):
                Z = Z_new
                break
            Z = Z_new
        return Z.cpu().numpy()

    Z = Z0.astype(np.float64, copy=True)
    deg = W.sum(1)
    L = np.diag(deg) - W
    L_pinv = np.linalg.pinv(L, rcond=1e-12, hermitian=True)
    WG = W * G
    for _ in range(steps):
        D = _pairdist(Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            B_off = np.where(D > 1e-12, -WG / D, 0.0)
        np.fill_diagonal(B_off, 0.0)
        B = B_off + np.diag(-B_off.sum(1))
        Z_new = L_pinv @ (B @ Z)
        Z_new -= Z_new.mean(0, keepdims=True)
        if np.linalg.norm(Z_new - Z) <= 1e-6 * max(np.linalg.norm(Z), 1.0):
            Z = Z_new
            break
        Z = Z_new
    return Z


def _mutual_edges(nb: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return undirected mutual k-NN edge endpoints (u < v, no self-loops)."""
    N, k = nb.shape
    dev = nb.device
    src = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k).reshape(-1)
    dst = nb.reshape(-1).long()
    lo = torch.minimum(src, dst)
    hi = torch.maximum(src, dst)
    ok = lo != hi
    lo = lo[ok]
    hi = hi[ok]
    keys = lo * N + hi
    order = torch.argsort(keys)
    ks = keys[order]
    same = ks[1:] == ks[:-1]
    idx = order[:-1][same]
    return lo[idx].cpu().numpy(), hi[idx].cpu().numpy()


def _two_largest(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The two largest eigenvalues of every positive semidefinite matrix of a batch, ascending, as shares of its trace, and the traces.

    Large ones by Rayleigh-Ritz on a block Krylov space, which is doubled until they no longer change. It starts from two random
    vectors, so that two equal eigenvalues are both found.
    """
    B, n, _ = A.shape
    trace = A.diagonal(dim1=1, dim2=2).sum(1)
    A = A / trace.clamp_min(1e-300)[:, None, None]
    if B * n**3 < 3e7:                                                                   # then all eigenvalues take less time, on the host
        return torch.linalg.eigvalsh(A.cpu())[:, -2:].clamp_min(0.0).to(A.device), trace

    def unit(v):
        norm = v.norm(dim=1, keepdim=True)
        return torch.where(norm > 1e-12, v / norm.clamp_min(1e-300), 0.0)
    w = torch.randn((n, 2), generator=torch.Generator().manual_seed(0), dtype=A.dtype).to(A.device).expand(B, n, 2)
    V, AV = w[:, :, :0], w[:, :, :0]
    top, check, full = None, 8, (n + 1) // 2
    for step in range(1, full + 1):
        for _ in range(2):                                                               # once more, for what rounding leaves
            w = w - V @ (V.transpose(1, 2) @ w)
        a, b = unit(w[:, :, :1]), w[:, :, 1:]
        for _ in range(2):
            b = b - a * (a * b).sum(1, keepdim=True)
        q = torch.cat([a, unit(b)], 2)
        w = A @ q
        V, AV = torch.cat([V, q], 2), torch.cat([AV, w], 2)
        if step == check or step == full:
            last, check = top, 2 * check
            H = (V.transpose(1, 2) @ AV).cpu()                                           # small: a GPU takes longer to start on them
            top = torch.linalg.eigvalsh(0.5 * (H + H.transpose(1, 2)))[:, -2:].clamp_min(0.0)
            if last is not None and float((top - last).abs().max()) < 1e-12:
                break
    return top.to(A.device), trace


def _outside_plane(A: torch.Tensor) -> np.ndarray:
    """For a batch of scatter matrices, the root of the share of the trace that the two largest eigenvalues leave over."""
    if A.shape[1] <= 2:
        return np.zeros(len(A))
    top, trace = _two_largest(A)
    return torch.where(trace > 1e-12, (1.0 - top.sum(1)).clamp_min(0.0).sqrt(), 0.0).cpu().numpy()


def _batched_patch_thickness(
    X: torch.Tensor,
    vp_idx_t: torch.Tensor,
    asg_t: torch.Tensor,
    mu_unw: torch.Tensor,
    cnt_sub: np.ndarray,
    active_pu: np.ndarray,
    M: int,
    budget_bytes: int,
) -> np.ndarray:
    """Compute unweighted out-of-2D-plane RMS thickness for active patches on X.device.

    Chooses the smaller side per patch (covariance D x D when n_p >= D, zero-padded
    Gram n_p x n_p when n_p < D) with zero fixed-D switch, chunked by budget_bytes.
    Patches that do not fit in budget_bytes (or with budget_bytes == 0) remain -1.0
    for the single-patch host fallback.
    """
    local_thick = np.full(M, -1.0, dtype=np.float64)
    if len(active_pu) == 0 or budget_bytes <= 0:
        return local_thick
    dev = X.device
    D_x = int(X.shape[1])
    if D_x <= 2:
        local_thick[active_pu] = np.where(cnt_sub[active_pu] >= 4.0, 0.0, 1.0)
        return local_thick

    # Mark active patches with < 4 points as 1.0 immediately
    cnt_act = cnt_sub[active_pu].astype(np.int64)
    small_m = cnt_act < 4
    if small_m.any():
        local_thick[active_pu[small_m]] = 1.0
    act = active_pu[~small_m]
    cnt_a = cnt_act[~small_m]
    if len(act) == 0:
        return local_thick

    p_cov = act[cnt_a >= D_x]
    p_gram = act[cnt_a < D_x]

    # 1. Covariance side (D_x <= n_p), in batches of patches of about equal size
    mat_cov_bytes = D_x * D_x * 8
    if len(p_cov) > 0 and dev.type == "cuda" and 2 * mat_cov_bytes <= budget_bytes:
        cc = cnt_sub[p_cov].astype(np.int64)
        ord_c = np.argsort(cc, kind="mergesort")
        p_cov_s = p_cov[ord_c]
        cc = cc[ord_c]
        lut = np.full(M, -1, dtype=np.int64)
        lut[p_cov_s] = np.arange(len(p_cov_s), dtype=np.int64)
        lid = torch.as_tensor(lut, device=dev, dtype=torch.long)[asg_t]
        mk = lid >= 0
        if bool(mk.any().item()):
            idx_s = vp_idx_t[mk]
            lid_s = lid[mk]
            so = torch.argsort(lid_s, stable=True)
            idx_s = idx_s[so]
            off_c = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(cc)])
            nc = len(p_cov_s)
            i = 0
            while i < nc:
                ni = int(cc[i])
                if ni * D_x * 8 + mat_cov_bytes > budget_bytes:
                    # Single patch exceeding bmm buffer: honor strict _cov_chunk_rows budget via streaming 3D index_add_
                    pu_i = int(p_cov_s[i])
                    p0, p1 = int(off_c[i]), int(off_c[i + 1])
                    cov_1 = torch.zeros((1, D_x, D_x), device=dev, dtype=torch.float64)
                    mu_i = mu_unw[pu_i].unsqueeze(0)
                    st = _cov_chunk_rows(budget_bytes, 1, mat_cov_bytes)
                    for s0 in range(p0, p1, st):
                        s1 = min(p1, s0 + st)
                        xc = X.index_select(0, idx_s[s0:s1]).to(torch.float64) - mu_i
                        cov_1.index_add_(0, torch.zeros((s1 - s0,), device=dev, dtype=torch.long), xc.unsqueeze(2) * xc.unsqueeze(1))
                    local_thick[pu_i] = _outside_plane(cov_1)[0]
                    i += 1
                    continue
                j = i + 1
                while j < nc and int(cc[j]) <= 2 * ni:
                    nj = int(cc[j])
                    B_try = j - i + 1
                    if B_try * (nj * D_x * 8 + mat_cov_bytes) > budget_bytes:
                        break
                    j += 1
                B = j - i
                max_n = int(cc[j - 1])
                p0, p1 = int(off_c[i]), int(off_c[j])
                sub_p = p_cov_s[i:j]
                sub_c = cc[i:j]
                sub_c_t = torch.as_tensor(sub_c, device=dev, dtype=torch.long)
                b_t = torch.repeat_interleave(torch.arange(B, device=dev, dtype=torch.long), sub_c_t)
                r_t = torch.arange(p1 - p0, device=dev, dtype=torch.long) - torch.repeat_interleave(
                    torch.as_tensor(off_c[i:j] - p0, device=dev, dtype=torch.long), sub_c_t
                )
                sub_p_t = torch.as_tensor(sub_p, device=dev, dtype=torch.long)
                P = torch.zeros((B, max_n, D_x), device=dev, dtype=torch.float64)
                P[b_t, r_t] = X.index_select(0, idx_s[p0:p1]).to(torch.float64) - mu_unw.index_select(0, sub_p_t).index_select(0, b_t)
                local_thick[sub_p] = _outside_plane(torch.bmm(P.transpose(1, 2), P))
                i = j

    # 2. Gram side (n_p < D_x): sort by ascending n_p, zero-pad within size buckets (zero rows preserve non-zero spectrum)
    if len(p_gram) > 0:
        cg = cnt_sub[p_gram].astype(np.int64)
        ord_g = np.argsort(cg, kind="mergesort")
        p_gram = p_gram[ord_g]
        cg = cg[ord_g]
        # Build single device-side CSR over points belonging to p_gram
        lut = np.full(M, -1, dtype=np.int64)
        lut[p_gram] = np.arange(len(p_gram), dtype=np.int64)
        lut_t = torch.as_tensor(lut, device=dev, dtype=torch.long)
        gid = lut_t[asg_t]
        mk = gid >= 0
        if bool(mk.any().item()):
            idx_g = vp_idx_t[mk]
            gid_g = gid[mk]
            sort_o = torch.argsort(gid_g, stable=True)
            idx_g = idx_g[sort_o]
            off_g = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(cg)])
            i = 0
            ng = len(p_gram)
            while i < ng:
                ni = int(cg[i])
                single_b = ni * (D_x + ni) * 16
                if single_b > budget_bytes:
                    i += 1
                    continue
                j = i + 1
                while j < ng and int(cg[j]) <= 2 * ni and (j - i + 1) < 128:
                    nj = int(cg[j])
                    if (j - i + 1) * nj * (D_x + nj) * 16 > budget_bytes:
                        break
                    j += 1
                B = j - i
                max_n = int(cg[j - 1])
                p0, p1 = int(off_g[i]), int(off_g[j])
                pt_idx = idx_g[p0:p1]
                sub_p = p_gram[i:j]
                sub_c = cg[i:j]
                b_ids = np.repeat(np.arange(B, dtype=np.int64), sub_c)
                r_ids = np.arange(p1 - p0, dtype=np.int64) - np.repeat(off_g[i:j] - p0, sub_c)
                p_rep = np.repeat(sub_p, sub_c)
                b_t = torch.as_tensor(b_ids, device=dev, dtype=torch.long)
                r_t = torch.as_tensor(r_ids, device=dev, dtype=torch.long)
                pr_t = torch.as_tensor(p_rep, device=dev, dtype=torch.long)
                P = torch.zeros((B, max_n, D_x), device=dev, dtype=torch.float64)
                P[b_t, r_t] = X.index_select(0, pt_idx).to(torch.float64) - mu_unw.index_select(0, pr_t)
                local_thick[sub_p] = _outside_plane(torch.bmm(P, P.transpose(1, 2)))
                i = j

    return local_thick


def _batched_centroid_thickness(C_t: torch.Tensor, ii: np.ndarray, sub: csr_matrix, budget_bytes: int) -> float:
    """Compute median centroid-neighborhood thickness e_thick_c via smaller-side Gram/cov."""
    indptr = sub.indptr
    indices = sub.indices
    degs = np.diff(indptr)
    ok_u = np.flatnonzero(degs >= 4)
    if len(ok_u) == 0:
        return 1.0
    dev = C_t.device
    D_x = int(C_t.shape[1])
    if D_x <= 2:
        return 0.0
    max_d = int(degs[ok_u].max())
    per_item_bytes = max_d * (D_x + max_d) * 16
    if budget_bytes <= 0 or per_item_bytes > budget_bytes:
        C_np = C_t.detach().cpu().numpy()
        tc = []
        for u in ok_u:
            nb = indices[int(indptr[u]):int(indptr[u + 1])]
            sv = np.linalg.svd(C_np[ii[nb]] - C_np[int(ii[u])], compute_uv=False)
            tot = float(np.sum(sv * sv))
            rest = float(np.sum(sv[2:] * sv[2:])) if len(sv) > 2 else 0.0
            tc.append(math.sqrt(rest / max(tot, 1e-12)))
        return float(np.median(tc))
    B = len(ok_u)
    b_list, r_list, nb_list, ctr_list = [], [], [], []
    for bi, u in enumerate(ok_u):
        s0, s1 = int(indptr[u]), int(indptr[u + 1])
        d_u = s1 - s0
        b_list.append(np.full(d_u, bi, dtype=np.int64))
        r_list.append(np.arange(d_u, dtype=np.int64))
        nb_list.append(ii[indices[s0:s1]])
        ctr_list.append(np.full(d_u, int(ii[u]), dtype=np.int64))
    b_t = torch.as_tensor(np.concatenate(b_list), device=dev, dtype=torch.long)
    r_t = torch.as_tensor(np.concatenate(r_list), device=dev, dtype=torch.long)
    nb_t = torch.as_tensor(np.concatenate(nb_list), device=dev, dtype=torch.long)
    ctr_t = torch.as_tensor(np.concatenate(ctr_list), device=dev, dtype=torch.long)
    step_b = max(1, budget_bytes // max(per_item_bytes, 1))
    vals = np.empty(B, dtype=np.float64)
    for b0 in range(0, B, step_b):
        b1 = min(B, b0 + step_b)
        mk = (b_t >= b0) & (b_t < b1)
        P = torch.zeros((b1 - b0, max_d, D_x), device=dev, dtype=torch.float64)
        P[b_t[mk] - b0, r_t[mk]] = C_t.index_select(0, nb_t[mk]) - C_t.index_select(0, ctr_t[mk])
        if max_d <= D_x:
            M_sym = torch.bmm(P, P.transpose(1, 2))
        else:
            M_sym = torch.bmm(P.transpose(1, 2), P)
        vals[b0:b1] = _outside_plane(M_sym)
    return float(np.median(vals))


def _apsp_gpu(sub: csr_matrix, dev: torch.device) -> np.ndarray:
    """Exact float64 all-pairs shortest paths via edge-batched GPU Bellman-Ford (bit-identical to Dijkstra)."""
    n = int(sub.shape[0])
    coo = sub.tocoo()
    u = torch.as_tensor(coo.row, device=dev, dtype=torch.long)
    v = torch.as_tensor(coo.col, device=dev, dtype=torch.long)
    w = torch.as_tensor(coo.data, device=dev, dtype=torch.float64)
    D = torch.full((n, n), float("inf"), device=dev, dtype=torch.float64)
    D.fill_diagonal_(0.0)
    if len(u) == 0:
        return D.cpu().numpy()
    bs_max = min(n, max(1, (8 * 1024 * 1024) // max(int(len(u)), 1)))
    idx_v = v.unsqueeze(0)
    for s0 in range(0, n, bs_max):
        s1 = min(n, s0 + bs_max)
        ds = D[s0:s1]
        vi = idx_v.expand(s1 - s0, -1)
        for _ in range(n):
            cand = ds.index_select(1, u) + w
            prev = ds.clone()
            ds.scatter_reduce_(1, vi, cand, reduce="amin", include_self=True)
            if torch.equal(ds, prev):
                break
    return D.cpu().numpy()


def _centroid_1d_deficit(mu_c_np: np.ndarray, sub: csr_matrix, mu_c_t: torch.Tensor | None = None) -> float:
    """Dimensionless squared Shannon binary-entropy deficit e_1d = (1 - H_2(p))^2 on 2-hop centroid neighborhoods.

    Symmetric with e_thick = sigma_{>2} / sigma_all: 0 on an isotropic 2-D tangent plane,
    1 on a 1-D curve or degenerate/collinear component (replaces hard degree vetoes).
    """
    n_c = len(mu_c_np)
    if n_c < 4 or mu_c_np.ndim < 2 or int(mu_c_np.shape[1]) < 2:
        return 1.0
    # 1- and 2-hop closed neighborhood via sparse boolean product (identical node sets to nested union)
    A1 = csr_matrix((np.ones(sub.nnz, dtype=bool), sub.indices, sub.indptr), shape=(n_c, n_c))
    deg1 = np.diff(A1.indptr)
    A1_closed = A1 + eye(n_c, dtype=bool, format="csr")
    A2 = A1_closed @ A1_closed
    indptr2, indices2 = A2.indptr, A2.indices
    deg2 = np.diff(indptr2)
    ok_u = np.flatnonzero((deg1 > 0) & (deg2 >= 4))
    if len(ok_u) == 0:
        return 1.0
    D_x = int(mu_c_np.shape[1])
    max_d = int(deg2[ok_u].max())
    B = len(ok_u)
    if mu_c_t is not None and mu_c_t.device.type == "cuda" and B * max_d * (D_x + max_d) * 8 <= 64 * 1024 * 1024:
        dev = mu_c_t.device
        b_list = np.repeat(np.arange(B, dtype=np.int64), deg2[ok_u])
        r_list = np.concatenate([np.arange(int(deg2[u]), dtype=np.int64) for u in ok_u])
        idx_list = np.concatenate([indices2[int(indptr2[u]):int(indptr2[u + 1])] for u in ok_u])
        b_t = torch.as_tensor(b_list, device=dev, dtype=torch.long)
        r_t = torch.as_tensor(r_list, device=dev, dtype=torch.long)
        i_t = torch.as_tensor(idx_list, device=dev, dtype=torch.long)
        P = torch.zeros((B, max_d, D_x), device=dev, dtype=torch.float64)
        P[b_t, r_t] = mu_c_t.index_select(0, i_t).to(torch.float64)
        cnt_t = torch.as_tensor(deg2[ok_u], device=dev, dtype=torch.float64).view(B, 1, 1)
        mean_t = P.sum(dim=1, keepdim=True) / cnt_t
        mask_t = (torch.arange(max_d, device=dev).unsqueeze(0) < torch.as_tensor(deg2[ok_u], device=dev).unsqueeze(1)).unsqueeze(2)
        P = torch.where(mask_t, P - mean_t, torch.zeros_like(P))
        M_sym = torch.bmm(P, P.transpose(1, 2)) if max_d <= D_x else torch.bmm(P.transpose(1, 2), P)
        top, trace = (t.cpu().numpy() for t in _two_largest(M_sym))
        valid = top[:, 1] * trace > 1e-12
        if not valid.any():
            return 1.0
        s2_arr = np.clip(top[valid, 0] / top[valid, 1], 0.0, 1.0)
        s_med = float(np.median(s2_arr))
    else:
        s2_c: list[float] = []
        for u in ok_u:
            n2 = indices2[int(indptr2[u]):int(indptr2[u + 1])]
            pts = mu_c_np[n2].astype(np.float64, copy=False)
            pc = pts - pts.mean(axis=0, keepdims=True)
            gram = pc @ pc.T if pc.shape[0] < pc.shape[1] else pc.T @ pc
            ev = np.sort(np.maximum(np.linalg.eigvalsh(gram), 0.0))
            if len(ev) >= 2 and ev[-1] > 1e-12:
                s2_c.append(min(1.0, max(0.0, float(ev[-2] / ev[-1]))))
        if not s2_c:
            return 1.0
        s_med = min(1.0, max(0.0, float(np.median(s2_c))))
    p = s_med / (1.0 + s_med)
    h = 0.0 if (p <= 1e-15 or p >= 1.0 - 1e-15) else -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    return (1.0 - h) ** 2


@torch.no_grad()
def _device_components(nb: torch.Tensor, patch: torch.Tensor, min_size: int, budget: int = 1 << 24) -> tuple[np.ndarray, int, csr_matrix] | None:
    """Connected components of the mutual k-NN graph inside every patch, and the mutual edges between them.

    Returns (component of every point or -1, number of components, upper-triangular edge counts), numbered by
    their smallest member, or None when no two components of at least min_size points are linked.
    """
    N = len(nb)
    dev = nb.device
    step = max(1, budget // nb.shape[1] ** 2)                                   # rows at once: the lists of all their neighbours are compared
    ends = []
    for a in range(0, N, step):
        j = nb[a:a + step].long()
        i = torch.arange(a, a + len(j), device=dev)[:, None].expand_as(j)
        up = j > i
        i, j = i[up], j[up]
        both = (nb[j] == i[:, None]).any(1)
        ends.append(torch.stack([i[both], j[both]]).to(torch.int32))
    u, v = torch.cat(ends, 1).long()
    del ends
    inside = patch[u] == patch[v]
    root = torch.arange(N, device=dev)
    p, q = u[inside], v[inside]
    while True:                                                                 # hook the larger root under the smaller, then compress all paths
        a, b = root[p], root[q]
        open_ = a != b
        if not bool(open_.any()):
            break
        root.scatter_reduce_(0, torch.maximum(a, b)[open_], torch.minimum(a, b)[open_], "amin")
        while True:
            hop = root[root]
            if torch.equal(hop, root):
                break
            root = hop
    keep = torch.bincount(root, minlength=N) >= min_size
    M = int(keep.sum())
    if M == 0:
        return None
    name = torch.full((N,), -1, device=dev, dtype=torch.long)
    name[keep] = torch.arange(M, device=dev)
    comp = name[root]
    a, b = comp[u], comp[v]
    link = (a >= 0) & (b >= 0) & (a != b)
    if not bool(link.any()):
        return None
    key, count = torch.unique(torch.minimum(a, b)[link] * M + torch.maximum(a, b)[link], return_counts=True)
    key = key.cpu().numpy()
    return comp.cpu().numpy(), M, csr_matrix((count.double().cpu().numpy(), (key // M, key % M)), shape=(M, M))


def compute_developable_macro_metric(
    centroids: torch.Tensor,
    assign: torch.Tensor,
    knn_idx: torch.Tensor,
    mass: torch.Tensor,
    X: torch.Tensor | None = None,
    mass_pt: torch.Tensor | None = None,
    _batch_budget: int | None = None,
    min_fragment: int = 4,
    on_device: bool = False,
) -> tuple[torch.Tensor, float, dict]:
    """Return (D_macro, alpha_geo, diag) for the macro-landmark graph.

    Within-patch components of fewer than min_fragment points are left out (at least 4, for the
    rank-3 thickness). on_device finds the components on knn_idx.device, with identical results.

    When X is provided, each Euclidean Voronoi patch is first split into its
    within-patch mutual-kNN connected components (so a single Voronoi cell cannot
    straddle two disconnected turns of a tightly coiled or high-aspect-ratio sheet),
    and local out-of-2D-tangent-plane thickness e_thick is measured directly from each
    patch's own points in X. Uses minimal structural connectivity guards (MIN_MUTUAL = 2,
    >= 6 patches, >= 4 points for rank-3 SVD) and continuous Euler-Betti + Shannon
    1-D deficit with zero degree vetoes or retry ladders.
    """
    dev = centroids.device
    dtype = centroids.dtype
    C0_t = centroids.detach().to(torch.float64)
    M0 = int(C0_t.shape[0])
    m0 = np.maximum(mass.detach().cpu().double().numpy(), 1.0)
    if dev.type == "cuda":
        D_amb0_t = _pairdist_t(C0_t)
        def _ret_amb0(comps: list[dict] | None = None):
            return D_amb0_t.to(dtype), 0.0, {"alpha_geo": 0.0, "components": comps or []}
    else:
        C0 = C0_t.numpy()
        D_amb0 = _pairdist(C0)
        def _ret_amb0(comps: list[dict] | None = None):
            return torch.as_tensor(D_amb0, device=dev, dtype=dtype), 0.0, {"alpha_geo": 0.0, "components": comps or []}

    if M0 < 6 or knn_idx is None or assign is None:
        return _ret_amb0()

    mu_u, mu_v = (None, None) if on_device else _mutual_edges(knn_idx)
    asg0 = assign.detach().cpu().numpy().astype(np.int64)
    has_X = X is not None
    w_pt = mass_pt.detach().cpu().double().numpy() if mass_pt is not None else None
    did_split = False

    if on_device:
        pre = _device_components(knn_idx, assign, min_fragment)
        if pre is None:
            return _ret_amb0()
        asg, M, C_up = pre
    elif has_X and int(X.shape[0]) == asg0.shape[0] and len(mu_u) > 0:
        N_pts = asg0.shape[0]
        same_p = asg0[mu_u] == asg0[mu_v]
        su = mu_u[same_p]
        sv = mu_v[same_p]
        if len(su) == 0:
            return _ret_amb0()
        if _uf_roots is not None:
            lab_pt = _uf_roots(N_pts, np.ascontiguousarray(su, dtype=np.int64), np.ascontiguousarray(sv, dtype=np.int64))
            nc_pt = N_pts
        else:
            Aw = csr_matrix(
                (np.ones(2 * len(su), dtype=np.int8), (np.concatenate([su, sv]), np.concatenate([sv, su]))),
                shape=(N_pts, N_pts),
            )
            nc_pt, lab_pt = connected_components(Aw, directed=False)
        sz_pt = np.bincount(lab_pt, minlength=nc_pt)
        # Keep every within-patch connected component with at least min_fragment points
        keep_sub = sz_pt >= min_fragment
        if not keep_sub.any():
            return _ret_amb0()
        remap = np.full(nc_pt, -1, dtype=np.int64)
        remap[keep_sub] = np.arange(int(keep_sub.sum()), dtype=np.int64)
        asg = remap[lab_pt]
        M = int(keep_sub.sum())
    else:
        asg = asg0
        M = M0
        m = m0
        valid_pt = np.ones(asg0.shape[0], dtype=bool)
        cnt_sub = None

    if asg is not asg0:
        valid_pt = asg >= 0
        cnt_sub = np.bincount(asg[valid_pt], minlength=M).astype(np.float64)
        m = np.bincount(asg[valid_pt], weights=w_pt[valid_pt], minlength=M).astype(np.float64) if w_pt is not None else cnt_sub
        m = np.maximum(m, 1e-12)
        did_split = True

    # Sparse mutual-edge count matrix (avoids O(M^2) dense allocation when splitting produces many sub-patches)
    if not on_device:
        au = asg[mu_u]
        av = asg[mu_v]
        diff = (au >= 0) & (av >= 0) & (au != av)
        if not diff.any():
            return _ret_amb0()
        a_e = np.minimum(au[diff], av[diff])
        b_e = np.maximum(au[diff], av[diff])
        C_up = csr_matrix((np.ones(len(a_e), dtype=np.float64), (a_e, b_e)), shape=(M, M))
        C_up.sum_duplicates()
    C_sym = C_up + C_up.T
    deg_patch = np.asarray(C_sym.sum(axis=1)).ravel()
    c2_sum = np.asarray(C_sym.multiply(C_sym).sum(axis=1)).ravel()
    k_eff = np.where(c2_sum > 0.0, (deg_patch * deg_patch) / np.maximum(c2_sum, 1.0), 1.0)
    patch_floor = np.where(deg_patch > 0.0, np.minimum(deg_patch / (k_eff * k_eff), deg_patch), 0.0)
    coo = C_up.tocoo()
    min_req_e = np.maximum(MIN_MUTUAL, np.ceil(np.minimum(patch_floor[coo.row], patch_floor[coo.col])).astype(np.int64))
    keep_e = coo.data >= min_req_e
    u_e = coo.row[keep_e].astype(np.int64)
    v_e = coo.col[keep_e].astype(np.int64)
    if len(u_e) == 0:
        return _ret_amb0()

    # Purely topological component check BEFORE computing split centroids or copying X
    A_topo = csr_matrix(
        (np.ones(2 * len(u_e), dtype=np.int8), (np.concatenate([u_e, v_e]), np.concatenate([v_e, u_e]))),
        shape=(M, M),
    )
    n_comp, labels = connected_components(A_topo, directed=False)
    deg_all = np.diff(A_topo.indptr)
    cand_comps: list[np.ndarray] = []
    for c in range(n_comp):
        ii_c = np.where(labels == c)[0]
        if len(ii_c) >= 6:
            if has_X:
                # Exact algebraic short-circuit: a tree has beta_1 = |E| - |V| + 1 = 0 -> e_topo = 1.0 >= e_bend
                # (since G >= D by Euclidean triangle inequality, e_bend = ||G - D|| / ||G|| <= 1.0 always).
                n_e_c = int(A_topo[ii_c][:, ii_c].nnz // 2)
                if (n_e_c - len(ii_c) + 1) <= 0:
                    continue
            cand_comps.append(ii_c)
    if not cand_comps:
        return _ret_amb0()

    if did_split:
        vp_idx_t = torch.as_tensor(np.flatnonzero(valid_pt), device=X.device, dtype=torch.long)
        asg_t = torch.as_tensor(asg[valid_pt], device=X.device, dtype=torch.long)
        D_x = int(X.shape[1])
        budget = _batch_budget_bytes(X.device, _batch_budget)
        C_t = torch.zeros((M, D_x), device=X.device, dtype=torch.float64)
        w_full = mass_pt.to(X.device, dtype=torch.float64) if mass_pt is not None else None
        su_t = torch.zeros((M, D_x), device=X.device, dtype=torch.float64) if w_full is not None else None
        step = max(1, (budget if budget > 0 else 4 * 1024 * 1024) // max(D_x * 16, 1))
        for s0 in range(0, int(vp_idx_t.numel()), step):
            idx_c = vp_idx_t[s0:s0 + step]
            asg_c = asg_t[s0:s0 + step]
            xc = X.index_select(0, idx_c).to(torch.float64)
            if w_full is not None:
                su_t.index_add_(0, asg_c, xc)
                C_t.index_add_(0, asg_c, xc * w_full.index_select(0, idx_c).unsqueeze(1))
            else:
                C_t.index_add_(0, asg_c, xc)
        m_t = torch.as_tensor(m, device=X.device, dtype=torch.float64).unsqueeze(1)
        mu_t = (C_t / m_t).to(dev)
        mu_unw = (su_t / torch.as_tensor(np.maximum(cnt_sub, 1.0), device=X.device, dtype=torch.float64).unsqueeze(1)) if su_t is not None else mu_t.to(X.device)
    else:
        mu_t = C0_t
        vp_idx_t = asg_t = mu_unw = None

    # Compute edge lengths strictly for kept edges (O(|E|), no M x M matrix until alpha > 0!)
    u_t = torch.as_tensor(u_e, device=dev, dtype=torch.long)
    v_t = torch.as_tensor(v_e, device=dev, dtype=torch.long)
    w_e = torch.linalg.norm(mu_t.index_select(0, u_t) - mu_t.index_select(0, v_t), dim=1).cpu().numpy()
    A = csr_matrix(
        (np.concatenate([w_e, w_e]), (np.concatenate([u_e, v_e]), np.concatenate([v_e, u_e]))),
        shape=(M, M),
    )

    # Point-level thickness is computed lazily only for components surviving e_topo < e_bend
    local_thick: np.ndarray | None = None
    lt_computed = False

    D_out: np.ndarray | None = None
    anchor: np.ndarray | None = None
    C_np: np.ndarray | None = None
    D_amb_np: np.ndarray | None = None
    alpha_patch = np.zeros(M, dtype=np.float64)
    comp_diags: list[dict] = []
    full_smacof_Z: np.ndarray | None = None
    Xp: np.ndarray | None = None
    ord_p: np.ndarray | None = None
    splits: np.ndarray | None = None

    def _ensure_full_arrays():
        nonlocal C_np, D_amb_np, D_out, anchor
        if D_out is None:
            C_np = mu_t.cpu().numpy() if (did_split or dev.type == "cuda") else C0
            D_amb_np = _pairdist_t(mu_t).cpu().numpy() if dev.type == "cuda" else (D_amb0 if not did_split else _pairdist(C_np))
            D_out = D_amb_np.copy()
            anchor = C_np.copy()

    for ii in cand_comps:
        sub = A[ii][:, ii]
        degs_c = np.diff(sub.indptr)
        G_geo = _apsp_gpu(sub, dev) if (dev.type == "cuda" and 48 <= len(ii) <= 2048) else shortest_path(sub, directed=False)
        if not np.isfinite(G_geo).all():
            continue
        ii_t = torch.as_tensor(ii, device=dev, dtype=torch.long)
        D_sub = _pairdist_t(mu_t.index_select(0, ii_t)).cpu().numpy() if dev.type == "cuda" else _pairdist(mu_t.index_select(0, ii_t).numpy())
        m_sub = m[ii]
        W_sub = m_sub[:, None] * m_sub[None, :]
        np.fill_diagonal(W_sub, 0.0)

        iu = np.triu_indices(len(ii), 1)
        g_u = G_geo[iu]
        da_u = D_sub[iu]
        g_norm2 = max(float(np.sum(g_u * g_u)), 1e-12)
        e_bend = math.sqrt(float(np.sum((g_u - da_u) ** 2)) / g_norm2)

        if has_X:
            eu_c, ev_c = sub.nonzero()
            n_e_sub = int(np.count_nonzero(eu_c < ev_c))
            n_v_sub = len(ii)
            e_topo = max(0.0, 1.0 - float(max(0, n_e_sub - n_v_sub + 1)) / float(max(n_v_sub, 1)))
        else:
            e_topo = 0.0

        # Exact algebraic short-circuit: e_thick >= 0, so e_topo >= e_bend guarantees alpha = 0 without patch SVD
        e_1d = e_topo
        if e_topo >= e_bend or e_bend <= 1e-12:
            e_thick = _batched_centroid_thickness(mu_t, ii, sub, _batch_budget_bytes(dev, _batch_budget))
            comp_diags.append({
                "n": len(ii), "mass": round(float(m_sub.sum() / m.sum()), 4),
                "e_chart": 0.0, "e_edge": 0.0, "e_thick": round(e_thick, 4),
                "e_1d": round(e_1d, 4), "e_bend": round(e_bend, 4), "alpha": 0.0,
            })
            continue

        # Out-of-2D-tangent-plane RMS thickness ratio (computed lazily only when e_topo < e_bend)
        if did_split and has_X and cnt_sub is not None:
            if not lt_computed and vp_idx_t is not None and asg_t is not None and mu_unw is not None:
                act_list = [ii_c[deg_all[ii_c] >= 2] for ii_c in cand_comps]
                active_pu = np.unique(np.concatenate(act_list)) if act_list else np.empty(0, dtype=np.int64)
                local_thick = _batched_patch_thickness(
                    X, vp_idx_t, asg_t, mu_unw, cnt_sub, active_pu, M, _batch_budget_bytes(X.device, _batch_budget)
                )
                lt_computed = True
            if local_thick is None:
                local_thick = np.full(M, -1.0, dtype=np.float64)
            thick = []
            for u in range(len(ii)):
                if degs_c[u] < 2:
                    continue
                pu = int(ii[u])
                if local_thick[pu] < 0.0:
                    if Xp is None:
                        Xp = X.detach().cpu().float().numpy()
                    if ord_p is None:
                        vp_idx = np.flatnonzero(valid_pt)
                        ord_p = vp_idx[np.argsort(asg[vp_idx], kind="mergesort")]
                        splits = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(cnt_sub.astype(np.int64))])
                    pts = Xp[ord_p[splits[pu]:splits[pu + 1]]]
                    if len(pts) >= 4:
                        pc = pts.astype(np.float64, copy=False) - pts.mean(axis=0, dtype=np.float64, keepdims=True)
                        ev = np.linalg.eigvalsh(pc @ pc.T if pc.shape[0] < pc.shape[1] else pc.T @ pc)
                        ev = np.maximum(ev, 0.0)
                        tot = float(ev.sum())
                        rest = float(ev[:-2].sum()) if len(ev) > 2 else 0.0
                        local_thick[pu] = math.sqrt(rest / max(tot, 1e-12))
                    else:
                        local_thick[pu] = 1.0
                thick.append(local_thick[pu])
            e_thick_x = float(np.median(thick)) if thick else 1.0
            e_thick_c = _batched_centroid_thickness(mu_t, ii, sub, _batch_budget_bytes(dev, _batch_budget))
            e_thick = math.sqrt(e_thick_x * e_thick_c)
        else:
            e_thick = _batched_centroid_thickness(mu_t, ii, sub, _batch_budget_bytes(dev, _batch_budget))

        if (e_thick + e_topo) >= e_bend or e_bend <= 1e-12:
            e_chart = 0.0
            e_edge = 0.0
            a = 0.0
        else:
            e_spec = _centroid_1d_deficit(mu_t.index_select(0, ii_t).cpu().numpy(), sub, mu_c_t=mu_t.index_select(0, ii_t)) if has_X else 0.0
            e_1d = max(e_topo, e_spec)
            if (e_thick + e_1d) >= e_bend:
                e_chart = 0.0
                e_edge = 0.0
                a = 0.0
            else:
                where = dev if len(m_sub) > 128 else None                                # small matrices take less time on the CPU
                Z = _smacof(G_geo, W_sub, _classical_mds2(G_geo, m_sub, dev=where), dev=where)
                Dz = _pairdist(Z)
                dz_u = Dz[iu]
                e_chart = math.sqrt(float(np.sum((dz_u - g_u) ** 2)) / g_norm2)

                eu, ev = sub.nonzero()
                keep = eu < ev
                eu, ev = eu[keep], ev[keep]
                if len(eu) > 0:
                    de_x = D_sub[eu, ev]
                    de_z = Dz[eu, ev]
                    e_edge = math.sqrt(float(np.sum((de_z - de_x) ** 2)) / max(float(np.sum(de_x * de_x)), 1e-12))
                else:
                    e_edge = 1.0

                a = math.sqrt(max(0.0, 1.0 - (e_chart + e_edge + e_thick + e_1d) / max(e_bend, 1e-12)))
        alpha_patch[ii] = a
        if a > 0.0:
            _ensure_full_arrays()
            assert D_out is not None and anchor is not None and C_np is not None
            D_out[np.ix_(ii, ii)] = (1.0 - a) * D_sub + a * Dz
            mu_c = (m_sub[:, None] * C_np[ii]).sum(axis=0, keepdims=True) / m_sub.sum()
            anchor[ii] = (1.0 - a) * C_np[ii] + a * mu_c
            if len(ii) == M:
                z_full = np.empty((M, 2), dtype=np.float64)
                z_full[ii] = Z
                full_smacof_Z = z_full

        comp_diags.append({
            "n": int(len(ii)),
            "mass": round(float(m_sub.sum() / m.sum()), 4),
            "e_chart": round(e_chart, 4),
            "e_edge": round(e_edge, 4),
            "e_thick": round(e_thick, 4),
            "e_1d": round(e_1d, 4),
            "e_bend": round(e_bend, 4),
            "alpha": round(a, 4),
        })

    alpha_eff = float((alpha_patch * m).sum() / max(m.sum(), 1e-12))
    if did_split and alpha_eff <= 0.0:
        return _ret_amb0(sorted(comp_diags, key=lambda d: -d["mass"])[:6])
    _ensure_full_arrays()
    assert D_out is not None and anchor is not None and C_np is not None

    # Selective parent splitting: keep split sub-patches ONLY for parent Voronoi cells that participate in an
    # unrolling component (alpha_patch > 0); collapse non-unrolling parent patches back to their unsplit centroids
    # so mixed datasets (e.g. a small curved sheet beside a large cloud) stay compact on the fast path.
    if did_split:
        # Map each sub-patch s in [0, M) back to its unique parent Voronoi patch p in [0, M0)
        parent_of_sub = np.full(M, -1, dtype=np.int64)
        vp_arr = np.flatnonzero(valid_pt)
        parent_of_sub[asg[vp_arr]] = asg0[vp_arr]
        split_parent_mask = np.zeros(M0, dtype=bool)
        split_parent_mask[parent_of_sub[alpha_patch > 0.0]] = True
        keep_parents = np.flatnonzero(~split_parent_mask)
        if len(keep_parents) > 0:
            kept_subs = np.flatnonzero(split_parent_mask[parent_of_sub])
            n_ks = len(kept_subs)
            n_kp = len(keep_parents)
            M_sel = n_ks + n_kp
            C0_np = C0_t.cpu().numpy() if dev.type == "cuda" else C0
            C_sel = np.vstack([C_np[kept_subs], C0_np[keep_parents]])
            D_sel = _pairdist(C_sel)
            D_sel[:n_ks, :n_ks] = D_out[np.ix_(kept_subs, kept_subs)]
            anc_sel = np.vstack([anchor[kept_subs], C0_np[keep_parents]])
            ap_sel = np.zeros(M_sel, dtype=np.float64)
            ap_sel[:n_ks] = alpha_patch[kept_subs]
            # Remap component labels for cross-component anchor Z0 initialization
            lab_sel = np.empty(M_sel, dtype=np.int64)
            lab_sel[:n_ks] = labels[kept_subs]
            lab_sel[n_ks:] = int(n_comp) + np.arange(n_kp, dtype=np.int64)
            # Remap point assignments: non-unrolling parents keep original parent directly; split parents use sub-patches
            asg_sel = np.empty_like(asg)
            kp_lut = np.full(M0, -1, dtype=np.int64)
            kp_lut[keep_parents] = n_ks + np.arange(n_kp, dtype=np.int64)
            ks_lut = np.full(M, -1, dtype=np.int64)
            ks_lut[kept_subs] = np.arange(n_ks, dtype=np.int64)
            in_kp = ~split_parent_mask[asg0]
            asg_sel[in_kp] = kp_lut[asg0[in_kp]]
            in_sp_valid = (~in_kp) & valid_pt
            asg_sel[in_sp_valid] = ks_lut[asg[in_sp_valid]]
            miss_sp = (~in_kp) & (~valid_pt)
            if miss_sp.any():
                if Xp is None:
                    Xp = X.detach().cpu().float().numpy()
                miss = np.flatnonzero(miss_sp)
                c2_ks = (C_np[kept_subs] * C_np[kept_subs]).sum(axis=1)[None, :]
                Ck = C_np[kept_subs]
                for s0 in range(0, len(miss), 4096):
                    sl = miss[s0:s0 + 4096]
                    xm = Xp[sl].astype(np.float64, copy=False)
                    d2 = (xm * xm).sum(axis=1, keepdims=True) + c2_ks - 2.0 * (xm @ Ck.T)
                    asg_sel[sl] = np.argmin(d2, axis=1)
            C_np, D_out, anchor, alpha_patch, labels, asg = C_sel, D_sel, anc_sel, ap_sel, lab_sel, asg_sel
            full_smacof_Z = None
            n_comp = int(n_comp) + n_kp
        else:
            if not valid_pt.all():
                if Xp is None:
                    Xp = X.detach().cpu().float().numpy()
                miss = np.flatnonzero(~valid_pt)
                c2 = (C_np * C_np).sum(axis=1)[None, :]
                for s0 in range(0, len(miss), 4096):
                    sl = miss[s0:s0 + 4096]
                    xm = Xp[sl].astype(np.float64, copy=False)
                    d2 = (xm * xm).sum(axis=1, keepdims=True) + c2 - 2.0 * (xm @ C_np.T)
                    asg[sl] = np.argmin(d2, axis=1)

    diag = {
        "alpha_geo": round(alpha_eff, 4),
        "alpha_patch": torch.as_tensor(alpha_patch, dtype=torch.float32),
        "components": sorted(comp_diags, key=lambda d: -d["mass"])[:6],
    }
    if did_split:
        diag["_split_centroids"] = torch.as_tensor(C_np, device=dev, dtype=dtype)
        diag["_split_assign"] = torch.as_tensor(asg, device=dev, dtype=torch.long)
    if n_comp > 1 and float(alpha_patch.max()) > 0.0:
        # Orientation-averaged anchor distances (no rad2 inflation) used solely to initialize Z0
        # without coiled-3D torque between disconnected developable sheets; D_out[cross] stays ambient.
        D_z0 = D_out.copy()
        cross = labels[:, None] != labels[None, :]
        D_z0[cross] = _pairdist(anchor)[cross]
        diag["_D_z0"] = torch.as_tensor(D_z0, device=dev, dtype=dtype)
    if full_smacof_Z is not None:
        diag["smacof_Z"] = torch.as_tensor(full_smacof_Z, dtype=torch.float32)
    return torch.as_tensor(D_out, device=dev, dtype=dtype), alpha_eff, diag
