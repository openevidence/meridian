"""Input metric preprocessing and sparse precomputed k-NN graph primitives."""
from __future__ import annotations

import math
import sys
import numpy as np
from . import _arrays as xp
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scipy import sparse

VALID_METRICS = ("euclidean", "cosine", "correlation", "precomputed")


def validate_metric(metric: str) -> str:
    if not isinstance(metric, str) or metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric={metric!r}; expected one of {VALID_METRICS}")
    return metric


def _backed_dataset_types() -> tuple[type, ...]:
    """Return loaded backed HDF5/AnnData dataset classes without importing optional deps."""
    types: list[type] = []
    ad = sys.modules.get("anndata")
    if ad is not None:
        abc = getattr(ad, "abc", None)
        for name in ("CSRDataset", "CSCDataset"):
            cls = getattr(abc, name, None)
            if isinstance(cls, type):
                types.append(cls)
        if not types:
            sd = sys.modules.get("anndata._core.sparse_dataset")
            if sd is not None:
                for name in ("BaseCompressedSparseDataset", "CSRDataset", "CSCDataset"):
                    cls = getattr(sd, name, None)
                    if isinstance(cls, type):
                        types.append(cls)
    h5py = sys.modules.get("h5py")
    if h5py is not None:
        ds = getattr(h5py, "Dataset", None)
        if isinstance(ds, type):
            types.append(ds)
    return tuple(types)


def _is_sparse(X) -> bool:
    """NumPy arrays need neither a sparse matrix nor a second BLAS."""
    if isinstance(X, np.ndarray):
        return False
    from scipy import sparse
    return sparse.issparse(X)


def _is_backed_dataset(X) -> bool:
    """True only for live backed AnnData CSR/CSC datasets or h5py.Dataset instances."""
    if isinstance(X, np.ndarray) or _is_sparse(X):
        return False
    types = _backed_dataset_types()
    return bool(types) and isinstance(X, types)


def _materialize_backed(X):
    """Materialize a backed AnnData/h5py dataset to an in-memory sparse matrix or ndarray."""
    return X.to_memory() if hasattr(X, "to_memory") else np.asarray(X[:])


def _read_backed_rows(X, a: int, b: int, *, check_finite: bool = False):
    """Read row slice [a:b] from a backed dataset. Note: backed CSC row slicing may scan full arrays per chunk."""
    from scipy import sparse
    part = X[a:b]
    if check_finite:
        if sparse.issparse(part):
            if not np.isfinite(part.data).all():
                raise ValueError("Input sparse matrix X contains NaN or Inf values.")
        elif not np.isfinite(np.asarray(part)).all():
            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
    return part


def _validate_real_dtype(X, name: str = "X") -> None:
    """Reject complex and temporal dtypes fail-closed without ComplexWarning or timestamp coercion."""
    if isinstance(X, xp.Tensor):
        if X.is_complex():
            raise ValueError(f"Input {name} must be real-valued numeric data, got dtype {X.dtype}.")
        return
    dt = getattr(X, "dtype", None)
    if dt is not None:
        kind = getattr(dt, "kind", None)
        if kind is None:
            try:
                kind = np.dtype(dt).kind
            except TypeError:
                kind = None
        if kind in ("c", "m", "M"):
            raise ValueError(f"Input {name} must be real-valued numeric data, got dtype {dt}.")


def _validate_2d(X, name: str = "X") -> tuple[int, int, bool]:
    from scipy import sparse
    is_sp = sparse.issparse(X)
    if is_sp:
        if X.ndim != 2:
            raise ValueError(f"Expected 2D matrix (N, D), got shape {X.shape}")
        _validate_real_dtype(X, name)
        if not np.isfinite(X.data).all():
            raise ValueError(f"Input sparse matrix {name} contains NaN or Inf values.")
        return int(X.shape[0]), int(X.shape[1]), True
    if _is_backed_dataset(X):
        if len(X.shape) != 2:
            raise ValueError(f"Expected 2D matrix (N, D), got shape {X.shape}")
        _validate_real_dtype(X, name)
        return int(X.shape[0]), int(X.shape[1]), False
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {arr.shape}")
    _validate_real_dtype(arr, name)
    return int(arr.shape[0]), int(arr.shape[1]), False


def preprocess_fit_stats(X, metric: str, chunk_bytes: int = 1 << 26) -> tuple[np.ndarray | None, float]:
    """Stream exact float64 centering mean and RMS scale over dense, sparse CSR, or backed HDF5/AnnData datasets.

    Note: backed support provides backed-input compatibility with chunked float64 stats rather than
    full out-of-core execution (preprocess_fit allocates an (N, D) float32 buffer, atlas/megascale
    paths materialize via _materialize_backed, and backed CSC row slices may read full arrays per chunk).
    """
    from scipy import sparse
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_fit_stats does not apply to metric='precomputed'")
    N, D, is_sp = _validate_2d(X, "X")
    if N == 0 or D == 0:
        return (np.zeros(D, dtype=np.float64) if metric == "euclidean" else None), 1.0

    if metric != "euclidean":
        if not is_sp:
            backed = _is_backed_dataset(X)
            arr = X if backed else np.asarray(X)
            step = max(1, chunk_bytes // max(D * 8, 1))
            for a in range(0, N, step):
                if backed:
                    _read_backed_rows(arr, a, a + step, check_finite=True)
                elif not np.isfinite(arr[a:a + step]).all():
                    raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
        return None, 1.0

    if is_sp:
        X_csr = X if X.format == "csr" else X.tocsr()
        if not X_csr.has_canonical_format:
            X_csr = X_csr.copy()
            X_csr.sum_duplicates()
            X_csr.sort_indices()
        nnz = int(X_csr.nnz)
        if nnz > 0 and not np.isfinite(X_csr.data).all():
            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
        col_sum = np.zeros(D, dtype=np.float64)
        col_nnz = np.zeros(D, dtype=np.int64)
        step_nnz = max(1, chunk_bytes // 16)
        for p in range(0, nnz, step_nnz):
            q = min(p + step_nnz, nnz)
            idx_pq = X_csr.indices[p:q]
            col_sum += np.bincount(
                idx_pq,
                weights=np.asarray(X_csr.data[p:q], dtype=np.float64),
                minlength=D,
            )
            col_nnz += np.bincount(idx_pq, minlength=D)
        x_mean = col_sum / float(N)
        # Exact cancellation-free O(nnz + D) sum of squared deviations (both terms >= 0, zero .toarray()!):
        # sum_{i,j} (x_ij - mu_j)^2 = sum_{(i,j) in nz} (x_ij - mu_j)^2 + sum_j (N - nnz_j) * mu_j^2.
        sq_nz = 0.0
        for p in range(0, nnz, step_nnz):
            q = min(p + step_nnz, nnz)
            diff = np.asarray(X_csr.data[p:q], dtype=np.float64) - x_mean[X_csr.indices[p:q]]
            sq_nz += float(np.dot(diff, diff))
        zero_cnt = (N - col_nnz).astype(np.float64)
        sq_sum = sq_nz + float(np.dot(zero_cnt, x_mean * x_mean))
        x_scale = math.sqrt(max(sq_sum / float(N), 0.0))
        if not math.isfinite(x_scale) or x_scale == 0.0:
            x_scale = 1.0
        return x_mean, x_scale

    if _is_backed_dataset(X):
        step = max(256, chunk_bytes // max(D * 8, 1))
        col_sum = np.zeros(D, dtype=np.float64)
        x0 = None
        for a in range(0, N, step):
            part = _read_backed_rows(X, a, a + step, check_finite=True)
            blk = (part.toarray() if sparse.issparse(part) else np.asarray(part)).astype(np.float64, copy=False)
            if x0 is None:
                x0 = blk[0].copy()
            col_sum += (blk - x0[None, :]).sum(axis=0, dtype=np.float64)
        x_mean = x0 + col_sum / float(N)
        sq_sum = 0.0
        for a in range(0, N, step):
            part = _read_backed_rows(X, a, a + step, check_finite=False)
            blk = (part.toarray() if sparse.issparse(part) else np.asarray(part)).astype(np.float64, copy=False)
            blk = blk - x_mean[None, :]
            sq_sum += float(np.sum(blk * blk))
    else:
        arr = np.asarray(X)
        step = max(256, chunk_bytes // max(D * 8, 1))
        col_sum = np.zeros(D, dtype=np.float64)
        x0 = None
        for a in range(0, N, step):
            blk = arr[a:a + step].astype(np.float64, copy=False)
            if not np.isfinite(blk).all():
                raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
            if x0 is None:
                x0 = blk[0].copy()
            col_sum += (blk - x0[None, :]).sum(axis=0, dtype=np.float64)
        x_mean = x0 + col_sum / float(N)
        sq_sum = 0.0
        for a in range(0, N, step):
            blk = arr[a:a + step].astype(np.float64, copy=False) - x_mean[None, :]
            sq_sum += float(np.sum(blk * blk))
    x_scale = math.sqrt(max(sq_sum / float(N), 0.0))
    if not math.isfinite(x_scale) or x_scale == 0.0:
        x_scale = 1.0
    return x_mean, x_scale


def _center_rows(x):
    """Subtract each row's mean (NumPy or torch); a constant row centers to exactly zero.

    The rounded mean of a constant row can miss its value by an ulp, and unit-normalizing
    that residual would turn a zero-variance row into an arbitrary unit vector.
    """
    if 0 in x.shape:
        return x
    if isinstance(x, xp.Tensor):
        const = x.amin(dim=1, keepdim=True) == x.amax(dim=1, keepdim=True)
        return (x - x.mean(dim=1, keepdim=True)).masked_fill_(const, 0.0)
    const = (x == x[:, :1]).all(axis=1)
    x = x - x.mean(axis=1, keepdims=True, dtype=np.float64)
    if const.any():
        x[const] = 0.0
    return x


def normalize_rows_float32(
    X_slice,
    metric: str,
    x_mean: np.ndarray | None,
    x_scale: float,
) -> np.ndarray:
    """Normalize one bounded dense or sparse slice in float64 precision into a float32 array."""
    from scipy import sparse
    if _is_backed_dataset(X_slice):
        X_slice = _materialize_backed(X_slice)
    if sparse.issparse(X_slice):
        _validate_real_dtype(X_slice, "X")
        if not np.isfinite(X_slice.data).all():
            raise ValueError("Input sparse matrix contains NaN or Inf values.")
        blk = X_slice.toarray().astype(np.float64, copy=False)
    else:
        arr = np.asarray(X_slice)
        _validate_real_dtype(arr, "X")
        blk = arr.astype(np.float64, copy=False)
        if not np.isfinite(blk).all():
            raise ValueError("Input contains NaN or Inf values; clean or impute before calling fit/transform().")
    if metric == "euclidean":
        s = x_scale if x_scale > 0.0 else 1.0
        if x_mean is not None:
            blk = blk - x_mean[None, :]
        scaled = blk / s
        f32_max = float(np.finfo(np.float32).max)
        if scaled.size > 0 and not (float(np.abs(scaled).max()) <= f32_max):
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        return scaled.astype(np.float32)
    if metric == "correlation":
        blk = _center_rows(blk)
    norms = np.linalg.norm(blk, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return (blk / safe).astype(np.float32)


def preprocess_fit(X, metric: str) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Normalize feature matrix X according to metric in bounded float64 chunks into one float32 array.

    Peak transient memory is bounded by ~64 MB regardless of N * D, avoiding 3x float64 densification.
    """
    from scipy import sparse
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_fit does not apply to metric='precomputed'")
    N, D, is_sp = _validate_2d(X, "X")
    x_mean, x_scale = preprocess_fit_stats(X, metric)
    out = np.empty((N, D), dtype=np.float32)
    if N == 0 or D == 0:
        return out, x_mean, x_scale
    backed = (not is_sp) and _is_backed_dataset(X)
    src = (X.tocsr() if not sparse.isspmatrix_csr(X) else X) if is_sp else (X if backed else np.asarray(X))
    step = max(256, (1 << 26) // max(D * 8, 1))
    for a in range(0, N, step):
        b = min(a + step, N)
        chunk = _read_backed_rows(src, a, b) if backed else src[a:b]
        out[a:b] = normalize_rows_float32(chunk, metric, x_mean, x_scale)
    return out, x_mean, x_scale


def preprocess_transform(
    X_new,
    metric: str,
    x_mean: np.ndarray | None,
    x_scale: float,
) -> np.ndarray:
    """Normalize query feature matrix X_new in bounded float64 chunks consistently with fit()."""
    from scipy import sparse
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_transform does not apply to metric='precomputed'")
    M, D, is_sp = _validate_2d(X_new, "X_new")
    out = np.empty((M, D), dtype=np.float32)
    if M == 0 or D == 0:
        return out
    backed = (not is_sp) and _is_backed_dataset(X_new)
    src = (X_new.tocsr() if not sparse.isspmatrix_csr(X_new) else X_new) if is_sp else (X_new if backed else np.asarray(X_new))
    step = max(256, (1 << 26) // max(D * 8, 1))
    for a in range(0, M, step):
        b = min(a + step, M)
        chunk = _read_backed_rows(src, a, b) if backed else src[a:b]
        out[a:b] = normalize_rows_float32(chunk, metric, x_mean, x_scale)
    return out


def normalize_chunk_torch(
    chunk: xp.Tensor,
    metric: str,
    mean: xp.Tensor | None,
    scale: float,
) -> xp.Tensor:
    """Device-side float64 chunk normalization bounded in transient VRAM for wide D."""
    _validate_real_dtype(chunk, "X")
    N, D = chunk.shape
    if N == 0 or D == 0:
        return chunk.float()
    # Cap float64 temporary to ~64 MB even when D is 30,000+
    max_rows = max(64, (1 << 23) // max(D, 1))
    if N <= max_rows:
        q64 = chunk.double()
        if not xp.isfinite(q64).all():
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        if metric == "euclidean":
            s = scale if scale > 0.0 else 1.0
            q = ((q64 - mean) / s).float() if mean is not None else (q64 / s).float()
        else:
            if metric == "correlation":
                q64 = _center_rows(q64)
            norms = q64.norm(dim=1, keepdim=True)
            safe = xp.where(norms > 0.0, norms, xp.ones_like(norms))
            q = (q64 / safe).float()
        if not xp.isfinite(q).all():
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        return q
    out = xp.empty((N, D), device=chunk.device, dtype=xp.float32)
    for a in range(0, N, max_rows):
        b = min(a + max_rows, N)
        out[a:b] = normalize_chunk_torch(chunk[a:b], metric, mean, scale)
    return out


# ---------------------------------------------------------------------------
# Precomputed sparse CSR / dense distance graph support
# ---------------------------------------------------------------------------

# Treat the same effectively zero radius and cumulative probability as
# the original sparse seeder, independently of which executor is loaded.
_SEED_ZERO = 1e-15
_SEED_MASS = 1e-30


def _extract_csr_topk(indptr, indices, data, k, exclude_diag):
    from . import _host
    if _host.available():
        shape = (len(indptr) - 1, k)
        output = np.empty(shape, np.int64), np.empty(shape, np.float64), np.empty(shape, bool)
        if _host.invoke("sparse_neighbors", (indptr, indices, data, *output), (exclude_diag,)):
            return output
    from ._sparse_graph import _extract_csr_topk as extract
    return extract(indptr, indices, data, k, exclude_diag)


def _seed_graph_landmarks(indptr, indices, data, labels, count, n_macro, alpha, order, uniforms):
    from . import _host
    if _host.available():
        out = np.empty(n_macro, np.int64)
        args = indptr, indices, data, labels, order, uniforms, out
        if _host.invoke("graph_landmarks", args, (count, alpha, _SEED_ZERO, _SEED_MASS)):
            return out
    from ._sparse_graph import _seed_graph_landmarks as choose
    return choose(indptr, indices, data, labels, count, n_macro, alpha, order, uniforms)


def _distances_from(indptr, indices, data, sources):
    from . import _host
    if _host.available():
        out = np.empty((len(sources), len(indptr) - 1), dtype=np.float32)
        if _host.invoke("source_distances", (indptr, indices, data, sources, out)):
            return out
    from ._cpu import _compute
    from ._sparse_graph import _parallel_dijkstra_chunk
    return _compute(_parallel_dijkstra_chunk, indptr, indices, data, sources)


def _build_sym_distance_csr(G_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """Build an undirected symmetrized distance CSR graph using min(w_ij, w_ji)."""
    from scipy import sparse
    n = G_csr.shape[0]
    coo = G_csr.tocoo()
    mask = (coo.row != coo.col) & np.isfinite(coo.data)
    r = coo.row[mask].astype(np.int64, copy=False)
    c = coo.col[mask].astype(np.int64, copy=False)
    w = np.maximum(coo.data[mask].astype(np.float64, copy=False), 1e-9)
    if len(r) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    # Canonical undirected edges (u < v), keeping minimum distance across duplicates
    u = np.minimum(r, c)
    v = np.maximum(r, c)
    keys = u * np.int64(n) + v
    order = np.lexsort((w, keys))
    keys_s = keys[order]
    keep = np.empty(len(keys_s), dtype=np.bool_)
    keep[0] = True
    if len(keys_s) > 1:
        keep[1:] = keys_s[1:] != keys_s[:-1]
    u_u = u[order[keep]]
    v_u = v[order[keep]]
    w_u = w[order[keep]]
    rows = np.concatenate([u_u, v_u])
    cols = np.concatenate([v_u, u_u])
    vals = np.concatenate([w_u, w_u])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def parse_precomputed_fit(
    X,
    n_neighbors: int,
    n_macro: int | None,
    alpha_seed: float,
    seed: int,
    device: xp.device,
) -> dict:
    """Parse a precomputed sparse CSR k-NN graph or dense (N, N) distance matrix.

    Returns tensors needed by MERIDIAN._fit_reference without ever densifying a
    sparse (N, N) graph.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    is_sp = sparse.issparse(X)
    if is_sp:
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError(f"Expected square (N, N) precomputed sparse distance matrix, got shape {X.shape}")
        _validate_real_dtype(X, "X")
        G = X.tocsr()
        N = G.shape[0]
        if N < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N}")
        if G.nnz == 0:
            raise ValueError("Precomputed sparse distance matrix has no edges.")
        if not np.isfinite(G.data).all():
            raise ValueError("Precomputed sparse distance matrix contains NaN or Inf values.")
        if float(G.data.min()) < -1e-7:
            raise ValueError("Precomputed distance matrix contains negative distances.")

        # Determine effective k from row degrees (excluding self-loops)
        k_req = min(n_neighbors, max(1, N - 1))
        # Peek max non-self degree
        row_nnz = np.diff(G.indptr)
        max_deg = int(row_nnz.max()) if len(row_nnz) else 0
        k_eff = min(k_req, max(1, max_deg))
        knn_idx_np, knn_dists_np, knn_valid_np = _extract_csr_topk(
            G.indptr.astype(np.int64, copy=False),
            G.indices.astype(np.int64, copy=False),
            G.data.astype(np.float64, copy=False),
            k_eff,
            True,
        )
        if not knn_valid_np.any():
            raise ValueError("Precomputed sparse distance matrix has no off-diagonal edges.")
        # Trim trailing all-False columns if every row had self-loops reducing degree below k_eff
        last_valid_col = int(np.where(knn_valid_np.any(axis=0))[0][-1]) + 1
        if last_valid_col < k_eff:
            k_eff = last_valid_col
            knn_idx_np = knn_idx_np[:, :k_eff]
            knn_dists_np = knn_dists_np[:, :k_eff]
            knn_valid_np = knn_valid_np[:, :k_eff]
        # Unit-scale invariance: normalize all finite distances by median finite neighbor distance
        fin_kn = knn_dists_np[knn_valid_np]
        pos_kn = fin_kn[fin_kn > 0.0]
        d_scale = float(np.median(pos_kn)) if len(pos_kn) > 0 else 1.0
        if not math.isfinite(d_scale) or d_scale <= 0.0:
            d_scale = 1.0
        knn_dists_np = (knn_dists_np / d_scale).astype(np.float32)
        G_scaled = sparse.csr_matrix(
            (G.data.astype(np.float64, copy=False) / d_scale, G.indices, G.indptr),
            shape=G.shape,
        )
        G_sym = _build_sym_distance_csr(G_scaled)
    else:
        D_raw = np.asarray(X)
        _validate_real_dtype(D_raw, "X")
        D_arr = D_raw.astype(np.float64, copy=False)
        del D_raw
        if D_arr.ndim != 2 or D_arr.shape[0] != D_arr.shape[1]:
            raise ValueError(f"Expected square (N, N) precomputed distance matrix, got shape {D_arr.shape}")
        N = D_arr.shape[0]
        if N < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N}")
        if np.isnan(D_arr).any():
            raise ValueError("Precomputed distance matrix contains NaN values.")
        finite_mask = np.isfinite(D_arr)
        if finite_mask.any() and float(D_arr[finite_mask].min()) < -1e-7:
            raise ValueError("Precomputed distance matrix contains negative distances.")
        D_work = np.where(finite_mask, np.maximum(D_arr, 0.0), np.inf)
        np.fill_diagonal(D_work, np.inf)
        k_eff = min(n_neighbors, max(1, N - 1))
        part_idx = np.argpartition(D_work, kth=min(k_eff, N - 1) - 1, axis=1)[:, :k_eff]
        part_d = np.take_along_axis(D_work, part_idx, axis=1)
        order = np.argsort(part_d, axis=1)
        knn_idx_np = np.take_along_axis(part_idx, order, axis=1).astype(np.int64)
        knn_dists_np = np.take_along_axis(part_d, order, axis=1)
        knn_valid_np = np.isfinite(knn_dists_np)
        if not knn_valid_np.any():
            raise ValueError("Precomputed distance matrix has no finite off-diagonal distances.")
        # Clean non-finite entries in knn_dists_np
        for i in range(N):
            v_cnt = int(knn_valid_np[i].sum())
            if 0 < v_cnt < k_eff:
                knn_idx_np[i, v_cnt:] = knn_idx_np[i, v_cnt - 1]
                knn_dists_np[i, v_cnt:] = knn_dists_np[i, v_cnt - 1]
            elif v_cnt == 0:
                knn_idx_np[i, :] = i
                knn_dists_np[i, :] = 0.0
        fin_kn = knn_dists_np[knn_valid_np]
        pos_kn = fin_kn[fin_kn > 0.0]
        d_scale = float(np.median(pos_kn)) if len(pos_kn) > 0 else 1.0
        if not math.isfinite(d_scale) or d_scale <= 0.0:
            d_scale = 1.0
        knn_dists_np = (knn_dists_np / d_scale).astype(np.float32)
        D_work = D_work / d_scale

    from .primitives import default_n_macro
    M_macro = default_n_macro(N, n_macro)

    # Build landmarks, macro_assign, soft barycenters, and D_macro
    rng = np.random.default_rng(seed)
    k_soft = min(4, M_macro)

    if is_sp:
        n_comp, comp_labels = connected_components(G_sym, directed=False)
        # Prioritize larger components when seeding initial component representatives
        comp_sizes = np.bincount(comp_labels, minlength=n_comp)
        perm = rng.permutation(N).astype(np.int64)
        # Stable sort so nodes from larger components appear first
        seed_order = perm[np.argsort(-comp_sizes[comp_labels[perm]], kind="stable")]
        uniforms = rng.random(M_macro * 2 + 16, dtype=np.float64)
        landmarks = _seed_graph_landmarks(
            G_sym.indptr.astype(np.int64, copy=False),
            G_sym.indices.astype(np.int64, copy=False),
            G_sym.data.astype(np.float64, copy=False),
            comp_labels.astype(np.int64, copy=False),
            int(n_comp),
            int(M_macro),
            float(alpha_seed),
            seed_order,
            uniforms,
        )
        M_macro = len(landmarks)
        k_soft = min(4, M_macro)

        # Chunked parallel Dijkstra to avoid O(M * N) peak RAM when N is large
        D_macro_np = np.full((M_macro, M_macro), np.inf, dtype=np.float32)
        best_d = np.full((N, k_soft), np.inf, dtype=np.float32)
        best_m = np.zeros((N, k_soft), dtype=np.int64)
        bytes_per_heap = 16 * max(4 * N, G_sym.nnz + N + 16)
        chunk_m = max(1, min(64, int((1 << 30) // max(bytes_per_heap, 1))))
        indptr64 = G_sym.indptr.astype(np.int64, copy=False)
        indices64 = G_sym.indices.astype(np.int64, copy=False)
        data64 = G_sym.data.astype(np.float64, copy=False)
        for start in range(0, M_macro, chunk_m):
            stop = min(start + chunk_m, M_macro)
            d_chunk = _distances_from(indptr64, indices64, data64, landmarks[start:stop])
            D_macro_np[start:stop, :] = d_chunk[:, landmarks]
            # Merge chunk (c, N) into top-k_soft per node
            c_len = stop - start
            cand_d = np.concatenate([best_d, d_chunk.T], axis=1)
            cand_m = np.concatenate([
                best_m,
                np.broadcast_to(np.arange(start, stop, dtype=np.int64)[None, :], (N, c_len)),
            ], axis=1)
            sel = np.argpartition(cand_d, kth=k_soft - 1, axis=1)[:, :k_soft]
            best_d = np.take_along_axis(cand_d, sel, axis=1)
            best_m = np.take_along_axis(cand_m, sel, axis=1)
        # Sort top-k_soft ascending per row
        ord_s = np.argsort(best_d, axis=1)
        best_d = np.take_along_axis(best_d, ord_s, axis=1)
        best_m = np.take_along_axis(best_m, ord_s, axis=1)
        D_macro_np = 0.5 * (D_macro_np + D_macro_np.T)
        np.fill_diagonal(D_macro_np, 0.0)
    else:
        # Dense (N, N) precomputed distance matrix: fast D^alpha seeding directly on D_work
        D_sym = 0.5 * (D_work + D_work.T)
        np.fill_diagonal(D_sym, 0.0)
        chosen = [int(rng.integers(0, N))]
        nearest = D_sym[chosen[0]].copy()
        is_chosen = np.zeros(N, dtype=np.bool_)
        is_chosen[chosen[0]] = True
        while len(chosen) < M_macro:
            finite = np.isfinite(nearest) & (~is_chosen)
            if finite.any():
                max_d = float(nearest[finite].max())
                if max_d > 1e-12:
                    w = np.zeros(N, dtype=np.float64)
                    w[finite] = (nearest[finite] / max_d) ** (2.0 * alpha_seed)
                    s = float(w.sum())
                    nxt = int(rng.choice(N, p=w / s)) if s > 0 else int(np.flatnonzero(~is_chosen)[0])
                else:
                    nxt = int(np.flatnonzero(~is_chosen)[0])
            else:
                nxt = int(np.flatnonzero(~is_chosen)[0])
            chosen.append(nxt)
            is_chosen[nxt] = True
            nearest = np.minimum(nearest, D_sym[nxt])
        landmarks = np.asarray(chosen, dtype=np.int64)
        D_macro_np = D_sym[np.ix_(landmarks, landmarks)].astype(np.float32)
        D_to_lm = D_sym[:, landmarks].astype(np.float32)
        sel = np.argpartition(D_to_lm, kth=k_soft - 1, axis=1)[:, :k_soft]
        best_d = np.take_along_axis(D_to_lm, sel, axis=1)
        best_m = sel.astype(np.int64)
        ord_s = np.argsort(best_d, axis=1)
        best_d = np.take_along_axis(best_d, ord_s, axis=1)
        best_m = np.take_along_axis(best_m, ord_s, axis=1)

    # Keep infinite inter-component distances as inf so disconnected components
    # receive zero macro weight instead of a fabricated inter-component distance.
    D_macro_np = np.minimum(D_macro_np, D_macro_np.T)
    np.fill_diagonal(D_macro_np, 0.0)

    # Soft barycenter weights (zero weight for unreachable inf landmarks)
    macro_assign_np = best_m[:, 0].copy()
    fin_b = np.isfinite(best_d)
    d0 = np.where(fin_b[:, 0:1], best_d[:, 0:1], 0.0)
    # Find farthest finite distance per row for bandwidth sigma
    d_fin_vals = np.where(fin_b, best_d, -1.0)
    d_max_row = np.maximum(d_fin_vals.max(axis=1, keepdims=True), d0)
    sigma_b = np.maximum(d_max_row - d0, 1e-6)
    safe_diff = np.where(fin_b, np.maximum(best_d - d0, 0.0), 0.0)
    w_b = np.where(fin_b, np.exp(-(safe_diff / sigma_b) * 2.0), 0.0).astype(np.float32)
    # Isolated nodes with no finite landmark distances keep zero barycenter weight
    # (no artificial gluing to landmark 0).
    row_sum = w_b.sum(axis=1, keepdims=True)
    w_b = np.where(row_sum > 1e-12, w_b / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)

    lm_mass_np = np.zeros(M_macro, dtype=np.float32)
    np.add.at(lm_mass_np, best_m.reshape(-1), w_b.reshape(-1))

    all_valid = bool(knn_valid_np.all())
    return {
        "N": N,
        "k_eff": k_eff,
        "M_macro": M_macro,
        "knn_idx": xp.as_tensor(knn_idx_np, device=device, dtype=xp.long),
        "knn_dists": xp.as_tensor(knn_dists_np, device=device, dtype=xp.float32),
        "knn_valid": None if all_valid else xp.as_tensor(knn_valid_np, device=device, dtype=xp.bool),
        "macro_assign": xp.as_tensor(macro_assign_np, device=device, dtype=xp.long),
        "lm_idx": xp.as_tensor(best_m, device=device, dtype=xp.long),
        "B_vals": xp.as_tensor(w_b, device=device, dtype=xp.float32),
        "lm_mass": xp.as_tensor(lm_mass_np, device=device, dtype=xp.float32),
        "D_macro": xp.as_tensor(D_macro_np, device=device, dtype=xp.float32),
        "landmarks": xp.as_tensor(landmarks, dtype=xp.long),
        "d_scale": d_scale,
    }


def parse_precomputed_query(
    X_new,
    n_ref: int,
    k_eff: int,
    device: xp.device,
    d_scale: float = 1.0,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor | None]:
    """Parse an (M, N_ref) sparse CSR or dense query-to-reference distance matrix."""
    from scipy import sparse
    if sparse.issparse(X_new):
        if X_new.ndim != 2 or X_new.shape[1] != n_ref:
            raise ValueError(f"Expected 2D sparse matrix (M, {n_ref}), got shape {X_new.shape}")
        _validate_real_dtype(X_new, "X_new")
        G = X_new.tocsr()
        M = G.shape[0]
        if M == 0:
            return (
                xp.empty((0, k_eff), device=device, dtype=xp.long),
                xp.empty((0, k_eff), device=device, dtype=xp.float32),
                None,
            )
        if G.nnz > 0:
            if not np.isfinite(G.data).all():
                raise ValueError("Input sparse query distance matrix contains NaN or Inf values.")
            if float(G.data.min()) < -1e-7:
                raise ValueError("Input sparse query distance matrix contains negative distances.")
        q_idx_np, q_dists_np, q_valid_np = _extract_csr_topk(
            G.indptr.astype(np.int64, copy=False),
            G.indices.astype(np.int64, copy=False),
            G.data.astype(np.float64, copy=False),
            k_eff,
            False,
        )
        s_inv = 1.0 / d_scale if (d_scale > 0.0 and math.isfinite(d_scale)) else 1.0
        q_dists_np = (q_dists_np * s_inv).astype(np.float32)
        all_valid = bool(q_valid_np.all())
        return (
            xp.as_tensor(q_idx_np, device=device, dtype=xp.long),
            xp.as_tensor(q_dists_np, device=device, dtype=xp.float32),
            None if all_valid else xp.as_tensor(q_valid_np, device=device, dtype=xp.bool),
        )

    D_raw = np.asarray(X_new)
    _validate_real_dtype(D_raw, "X_new")
    D_arr = D_raw.astype(np.float64, copy=False)
    del D_raw
    if D_arr.ndim != 2 or D_arr.shape[1] != n_ref:
        raise ValueError(f"Expected 2D array (M, {n_ref}), got shape {D_arr.shape}")
    M = D_arr.shape[0]
    if M == 0:
        return (
            xp.empty((0, k_eff), device=device, dtype=xp.long),
            xp.empty((0, k_eff), device=device, dtype=xp.float32),
            None,
        )
    if np.isnan(D_arr).any():
        raise ValueError("Input query distance matrix contains NaN values.")
    fin = np.isfinite(D_arr)
    if fin.any() and float(D_arr[fin].min()) < -1e-7:
        raise ValueError("Input query distance matrix contains negative distances.")
    D_work = np.where(fin, np.maximum(D_arr, 0.0), np.inf)
    k_use = min(k_eff, n_ref)
    part_idx = np.argpartition(D_work, kth=k_use - 1, axis=1)[:, :k_use]
    part_d = np.take_along_axis(D_work, part_idx, axis=1)
    order = np.argsort(part_d, axis=1)
    q_idx_np = np.take_along_axis(part_idx, order, axis=1).astype(np.int64)
    q_dists_np = np.take_along_axis(part_d, order, axis=1)
    q_valid_np = np.isfinite(q_dists_np)
    for i in range(M):
        vc = int(q_valid_np[i].sum())
        if 0 < vc < k_use:
            q_idx_np[i, vc:] = q_idx_np[i, vc - 1]
            q_dists_np[i, vc:] = q_dists_np[i, vc - 1]
        elif vc == 0:
            q_idx_np[i, :] = 0
            q_dists_np[i, :] = 0.0
    s_inv = 1.0 / d_scale if (d_scale > 0.0 and math.isfinite(d_scale)) else 1.0
    if s_inv != 1.0:
        q_dists_np = q_dists_np * s_inv
    all_valid = bool(q_valid_np.all())
    return (
        xp.as_tensor(q_idx_np, device=device, dtype=xp.long),
        xp.as_tensor(q_dists_np.astype(np.float32), device=device, dtype=xp.float32),
        None if all_valid else xp.as_tensor(q_valid_np, device=device, dtype=xp.bool),
    )
