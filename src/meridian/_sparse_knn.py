"""Native sparse CSR exact k-NN, distances, seeding, tangent charts, and patch moments without dense (N, D) allocation.

Eliminates eager `(N, D)` dense float32/float64 materialization for genuinely sparse feature
matrices while preserving exact Euclidean centering/row-RMS scale, exact Cosine unit-norm
distances, exact zero-column padding invariance, exact local linear tangent charts, and
float64 tile accumulation for shift invariance.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy import sparse

from . import _arrays as xp
from . import _host


def _canonical_csr(X: Any) -> sparse.csr_matrix:
    """Convert to a canonical (summed-duplicates, sorted-indices) CSR without mutating caller."""
    csr = X.tocsr() if not sparse.isspmatrix_csr(X) else X
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
        csr.sort_indices()
    return csr


def _csr_row_sq_norms_f64(csr: sparse.csr_matrix) -> np.ndarray:
    """Exact float64 squared L2 norm of every row of a canonical CSR matrix."""
    n = int(csr.shape[0])
    if n == 0 or csr.nnz == 0:
        return np.zeros(n, dtype=np.float64)
    d64 = np.asarray(csr.data, dtype=np.float64)
    sq = d64 * d64
    indptr = csr.indptr
    out = np.zeros(n, dtype=np.float64)
    nz_rows = np.flatnonzero(indptr[1:] > indptr[:-1])
    if nz_rows.size:
        out[nz_rows] = np.add.reduceat(sq, indptr[nz_rows])
    return out


def _csr_row_max_abs(csr: sparse.csr_matrix) -> np.ndarray:
    """Exact per-row max(|x_ij|) of a CSR matrix in O(nnz)."""
    n = int(csr.shape[0])
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or csr.nnz == 0:
        return out
    av = np.abs(np.asarray(csr.data, dtype=np.float32))
    indptr = csr.indptr
    nz_rows = np.flatnonzero(indptr[1:] > indptr[:-1])
    if nz_rows.size:
        out[nz_rows] = np.maximum.reduceat(av, indptr[nz_rows])
    return out


def _csr_row_scale_f64(csr: sparse.csr_matrix, row_factors: np.ndarray) -> sparse.csr_matrix:
    """Scale each row i of a CSR matrix by row_factors[i], storing float32 data."""
    n = int(csr.shape[0])
    if n == 0 or csr.nnz == 0:
        return sparse.csr_matrix(csr.shape, dtype=np.float32)
    counts = np.diff(csr.indptr)
    data64 = np.asarray(csr.data, dtype=np.float64) * np.repeat(row_factors.astype(np.float64), counts)
    out = sparse.csr_matrix(
        (data64.astype(np.float32, copy=False), csr.indices.copy(), csr.indptr.copy()),
        shape=csr.shape,
        dtype=np.float32,
    )
    out.has_canonical_format = True
    return out


def _csr_slice_cols(csr: sparse.csr_matrix, col_map: np.ndarray, d_act: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Project canonical CSR onto active columns via O(nnz) col_map (-1 for inactive); return (active_csr, inactive_sq_f64)."""
    n = int(csr.shape[0])
    if csr.nnz == 0:
        return sparse.csr_matrix((n, d_act), dtype=np.float32), np.zeros(n, dtype=np.float64)
    mapped = col_map[csr.indices]
    keep = mapped >= 0
    if bool(keep.all()):
        out = sparse.csr_matrix(
            (np.array(csr.data, dtype=np.float32, copy=True), mapped.astype(np.int32, copy=False), csr.indptr.copy()),
            shape=(n, d_act),
            dtype=np.float32,
        )
        out.has_canonical_format = True
        return out, np.zeros(n, dtype=np.float64)

    # Inactive query columns contribute exact ||q_inactive||^2 to squared distances (reference is 0 there)
    row_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(csr.indptr))
    d64 = np.asarray(csr.data, dtype=np.float64)
    inact = ~keep
    inact_sq = np.bincount(row_ids[inact], weights=d64[inact] * d64[inact], minlength=n).astype(np.float64, copy=False)

    k_rows = row_ids[keep]
    k_cols = mapped[keep].astype(np.int32, copy=False)
    k_data = np.asarray(csr.data[keep], dtype=np.float32)
    indptr_new = np.zeros(n + 1, dtype=np.int64)
    if k_rows.size:
        np.cumsum(np.bincount(k_rows, minlength=n), out=indptr_new[1:])
    if indptr_new[-1] < (1 << 31):
        indptr_new = indptr_new.astype(np.int32)
    out = sparse.csr_matrix((k_data, k_cols, indptr_new), shape=(n, d_act), dtype=np.float32)
    out.has_canonical_format = True
    return out, inact_sq


def _worker_count() -> int:
    t = getattr(_host._THREAD_STATE, "threads", None)
    if t is not None and int(t) > 0:
        return int(t)
    return max(1, min(8, _host.resolve_threads(None)))


class SparseCentroidCache:
    """Precomputed float64 centroid norms and mean corrections for repeated sparse distance slices."""

    def __init__(self, C64: np.ndarray, c_sq: np.ndarray, c_dot_m: np.ndarray | None, m_sq: float):
        self.C64 = C64
        self.C_T32 = np.ascontiguousarray(C64.T, dtype=np.float32)
        self.c_sq = c_sq
        self.c_dot_m = c_dot_m
        self.m_sq = m_sq


class SparseNormalizedCSR:
    """Normalized sparse CSR feature store supporting exact Euclidean & Cosine operations without dense (N, D).

    Active-column compression stores `X_scaled` over strictly the columns that carry at least
    one nonzero in the fitted reference (`active_cols`), guaranteeing exact `0.0` invariance to
    appending arbitrary empty zero columns while preserving full `D`-dimensional distances on
    queries that contain nonzeros in previously unseen columns via `extra_sq`.
    """

    is_sparse_ref: bool = True

    def __init__(
        self,
        X_scaled: sparse.csr_matrix,
        metric: str,
        x_mean: np.ndarray | None,
        x_scale: float,
        sq_raw: np.ndarray,
        sq_norm: np.ndarray,
        mean_s: np.ndarray | None,
        mean_sq: float,
        *,
        full_dim: int,
        active_cols: np.ndarray | None = None,
        extra_sq: np.ndarray | None = None,
        raw_csr: sparse.csr_matrix | None = None,
    ):
        self.X_scaled = X_scaled  # (N, D_act) canonical CSR (float64 for Euclidean, float32 for Cosine)
        self.metric = str(metric)
        self.x_mean = None if x_mean is None else np.asarray(x_mean, dtype=np.float64)
        self.x_scale = float(x_scale)
        self.sq_raw = np.asarray(sq_raw, dtype=np.float64)
        self.sq_norm = np.asarray(sq_norm, dtype=np.float64)
        self.mean_s = None if mean_s is None else np.asarray(mean_s, dtype=np.float64)
        self.mean_sq = float(mean_sq)
        self.full_dim = int(full_dim)
        self.active_cols = active_cols  # None when D_act == full_dim, else int32 array of length D_act
        self.extra_sq = np.zeros(X_scaled.shape[0], dtype=np.float64) if extra_sq is None else np.asarray(extra_sq, dtype=np.float64)
        self.raw_csr = raw_csr
        self.shape = (int(X_scaled.shape[0]), self.full_dim)
        self.active_dim = int(X_scaled.shape[1])
        self.device = xp.device("cpu")
        self.dtype = xp.float32

    def __len__(self) -> int:
        return int(self.shape[0])

    def _x_scaled_f64(self) -> sparse.csr_matrix:
        if self.X_scaled.dtype == np.float64:
            return self.X_scaled
        return self.X_scaled.astype(np.float64, copy=False)

    @classmethod
    def from_csr(
        cls,
        X: Any,
        metric: str,
        x_mean: np.ndarray | None,
        x_scale: float,
        *,
        keep_raw: bool = True,
        active_cols: np.ndarray | None = None,
        infer_active: bool = True,
    ) -> "SparseNormalizedCSR":
        csr = _canonical_csr(X)
        if csr.nnz > 0 and not np.isfinite(csr.data).all():
            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
        n, full_d = int(csr.shape[0]), int(csr.shape[1])

        if active_cols is not None:
            active_cols_eff = np.asarray(active_cols, dtype=np.int32)
            col_map = np.full(full_d, -1, dtype=np.int32)
            col_map[active_cols_eff] = np.arange(len(active_cols_eff), dtype=np.int32)
            csr_act, inact_sq_raw = _csr_slice_cols(csr, col_map, len(active_cols_eff))
        elif infer_active:
            if csr.nnz > 0:
                col_cnt = np.bincount(csr.indices, minlength=full_d)
                act = np.flatnonzero(col_cnt > 0).astype(np.int32)
            else:
                act = np.empty(0, dtype=np.int32)
            if len(act) == full_d or len(act) == 0:
                active_cols_eff = None
                csr_act = csr
                inact_sq_raw = np.zeros(n, dtype=np.float64)
            else:
                active_cols_eff = act
                col_map = np.full(full_d, -1, dtype=np.int32)
                col_map[act] = np.arange(len(act), dtype=np.int32)
                csr_act, inact_sq_raw = _csr_slice_cols(csr, col_map, len(act))
        else:
            active_cols_eff = None
            csr_act = csr
            inact_sq_raw = np.zeros(n, dtype=np.float64)

        raw_keep = csr.astype(np.float32, copy=False) if (keep_raw and metric == "cosine" and csr.nnz <= 200_000) else None
        scale_f = float(x_scale) if (x_scale is not None and float(x_scale) > 0.0) else 1.0

        if metric == "cosine":
            # Full-D row norms (including inactive columns for exact cosine normalization on queries)
            sq_full = _csr_row_sq_norms_f64(csr)
            norms = np.sqrt(sq_full)
            inv = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0)
            X_sc = _csr_row_scale_f64(csr_act, inv)
            extra_sq = inact_sq_raw * (inv * inv)
            sq_raw = _csr_row_sq_norms_f64(X_sc) + extra_sq
            return cls(
                X_sc, metric, None, 1.0, sq_raw, sq_raw.copy(), None, 0.0,
                full_dim=full_d, active_cols=active_cols_eff, extra_sq=extra_sq,
                raw_csr=raw_keep,
            )

        # Euclidean: store scaled active CSR directly in float64 (zero precision mismatch & zero nnz cliff!)
        inv_s = 1.0 / scale_f
        data64 = np.asarray(csr_act.data, dtype=np.float64) * inv_s if csr_act.nnz else np.empty(0, dtype=np.float64)
        X_sc = sparse.csr_matrix(
            (data64, csr_act.indices.copy(), csr_act.indptr.copy()),
            shape=csr_act.shape,
            dtype=np.float64,
        )
        X_sc.has_canonical_format = True
        extra_sq = inact_sq_raw * (inv_s * inv_s)
        sq_act64 = np.zeros(n, dtype=np.float64)
        if csr_act.nnz:
            nz_r = np.flatnonzero(csr_act.indptr[1:] > csr_act.indptr[:-1])
            if nz_r.size:
                sq_act64[nz_r] = np.add.reduceat(data64 * data64, csr_act.indptr[nz_r])
        sq_raw = sq_act64 + extra_sq

        if x_mean is not None:
            xm_full = np.asarray(x_mean, dtype=np.float64)
            mean_s_act = (xm_full[active_cols_eff] if active_cols_eff is not None else xm_full) * inv_s
            mean_sq = float(np.dot(xm_full, xm_full)) * (inv_s * inv_s)
            dot_m = np.asarray(X_sc.dot(mean_s_act), dtype=np.float64) if csr_act.nnz else np.zeros(n, dtype=np.float64)
            sq_norm = np.maximum(sq_raw - 2.0 * dot_m + mean_sq, 0.0)
        else:
            mean_s_act = None
            mean_sq = 0.0
            sq_norm = sq_raw.copy()
        return cls(
            X_sc, metric, x_mean, scale_f, sq_raw, sq_norm, mean_s_act, mean_sq,
            full_dim=full_d, active_cols=active_cols_eff, extra_sq=extra_sq,
            raw_csr=raw_keep,
        )

    @classmethod
    def from_query(cls, X_q: Any, ref: "SparseNormalizedCSR") -> "SparseNormalizedCSR":
        if isinstance(X_q, SparseNormalizedCSR):
            if (
                X_q.metric == ref.metric
                and X_q.full_dim == ref.full_dim
                and np.array_equal(X_q.active_cols, ref.active_cols)
            ):
                return X_q
            X_q = X_q.raw_csr_for_stack()
        if sparse.issparse(X_q):
            csr = X_q
        else:
            arr = np.asarray(X_q, dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError("Input X_new contains NaN or Inf values.")
            csr = sparse.csr_matrix(arr)
        return cls.from_csr(
            csr, ref.metric, ref.x_mean, ref.x_scale,
            keep_raw=False, active_cols=ref.active_cols, infer_active=False,
        )

    def select(self, indices: np.ndarray) -> "SparseNormalizedCSR":
        idx = np.asarray(indices, dtype=np.int64)
        sub_sc = self.X_scaled[idx].tocsr()
        sub_sc.has_canonical_format = True
        sub_raw = self.raw_csr[idx].tocsr() if self.raw_csr is not None else None
        return SparseNormalizedCSR(
            sub_sc,
            self.metric,
            self.x_mean,
            self.x_scale,
            self.sq_raw[idx].copy(),
            self.sq_norm[idx].copy(),
            self.mean_s,
            self.mean_sq,
            full_dim=self.full_dim,
            active_cols=self.active_cols,
            extra_sq=self.extra_sq[idx].copy(),
            raw_csr=sub_raw,
        )

    def slice_rows(self, sl: slice) -> "SparseNormalizedCSR":
        idx = np.arange(*sl.indices(len(self)), dtype=np.int64)
        return self.select(idx)

    def active_raw_csr(self) -> sparse.csr_matrix:
        """Raw CSR projected onto active columns (for bounded _charts.refine streaming)."""
        if self.metric == "cosine":
            return self.X_scaled
        inv_back = self.x_scale
        if inv_back == 1.0:
            return self.X_scaled.astype(np.float32, copy=False)
        out = sparse.csr_matrix(
            ((self.X_scaled.data.astype(np.float64) * inv_back).astype(np.float32),
             self.X_scaled.indices.copy(), self.X_scaled.indptr.copy()),
            shape=self.X_scaled.shape,
            dtype=np.float32,
        )
        out.has_canonical_format = True
        return out

    def active_x_mean(self) -> np.ndarray | None:
        if self.x_mean is None:
            return None
        return self.x_mean[self.active_cols] if self.active_cols is not None else self.x_mean

    def row_to_dense(self, idx: int | np.ndarray) -> np.ndarray:
        """Materialize a small subset of normalized rows in active-column space as float32."""
        if np.ndim(idx) == 0:
            sub = self.X_scaled[int(idx)].toarray().astype(np.float64)
            if self.mean_s is not None:
                sub -= self.mean_s[None, :]
            return sub[0].astype(np.float32)
        idx_arr = np.asarray(idx, dtype=np.int64)
        sub = self.X_scaled[idx_arr].toarray().astype(np.float64)
        if self.mean_s is not None:
            sub -= self.mean_s[None, :]
        return sub.astype(np.float32)

    def max_abs_entry(self) -> float:
        """Exact max_{i,j} |x_norm[i,j]| in O(nnz + D_act) without dense allocation."""
        if self.X_scaled.nnz == 0:
            return float(np.max(np.abs(self.mean_s))) if (self.mean_s is not None and self.mean_s.size) else 0.0
        if self.mean_s is None:
            return float(np.max(np.abs(self.X_scaled.data)))
        m_act = float(np.max(np.abs(self.mean_s))) if self.mean_s.size else 0.0
        vals = np.abs(self.X_scaled.data.astype(np.float64) - self.mean_s[self.X_scaled.indices])
        return max(m_act, float(np.max(vals)))

    def row_max_abs(self) -> np.ndarray:
        """Per-row max_j |x_norm[i, j]| as float32 (N,) in O(nnz)."""
        if self.mean_s is None:
            return _csr_row_max_abs(self.X_scaled)
        n = len(self)
        m_max = float(np.max(np.abs(self.mean_s))) if self.mean_s.size else 0.0
        out = np.full(n, m_max, dtype=np.float32)
        if self.X_scaled.nnz == 0:
            return out
        vals = np.abs(self.X_scaled.data.astype(np.float64) - self.mean_s[self.X_scaled.indices]).astype(np.float32)
        indptr = self.X_scaled.indptr
        nz_r = np.flatnonzero(indptr[1:] > indptr[:-1])
        if nz_r.size:
            np.maximum(out[nz_r], np.maximum.reduceat(vals, indptr[nz_r]), out=out[nz_r])
        return out

    def prepare_centroid_cache(self, centroids_np: np.ndarray) -> SparseCentroidCache:
        C64 = np.asarray(centroids_np, dtype=np.float64)
        c_sq = np.sum(C64 * C64, axis=1)
        c_dot_m = (C64 @ self.mean_s) if self.mean_s is not None else None
        return SparseCentroidCache(C64, c_sq, c_dot_m, self.mean_sq)

    def dense_sqdist_slice(
        self,
        a: int,
        b: int,
        centroids_np: np.ndarray,
        cache: SparseCentroidCache | None = None,
    ) -> np.ndarray:
        """Exact squared Euclidean distances from normalized rows [a:b] to dense centroids (M, D_act) in float64."""
        if cache is None:
            cache = self.prepare_centroid_cache(centroids_np)
        sub = self._x_scaled_f64()[a:b]
        dots = np.asarray(sub.dot(cache.C64.T), dtype=np.float64)
        if cache.c_dot_m is not None:
            dots -= cache.c_dot_m[None, :]
        d2 = self.sq_norm[a:b, None] + cache.c_sq[None, :] - 2.0 * dots
        np.maximum(d2, 0.0, out=d2)
        return d2

    def exact_match_mask(self, query_sp: "SparseNormalizedCSR", q_rows: np.ndarray, ref_ids: np.ndarray) -> np.ndarray:
        """Exact row-equality check between sparse query rows and sparse reference rows in O(nnz_candidates)."""
        n_cand = len(q_rows)
        hits = np.zeros(n_cand, dtype=bool)
        if n_cand == 0:
            return hits
        Q_sc = query_sp.X_scaled
        R_sc = self.X_scaled
        q_ip, q_idx, q_dat = Q_sc.indptr, Q_sc.indices, Q_sc.data
        r_ip, r_idx, r_dat = R_sc.indptr, R_sc.indices, R_sc.data
        q_ex = query_sp.extra_sq
        for k_i in range(n_cand):
            qi = int(q_rows[k_i])
            ri = int(ref_ids[k_i])
            if q_ex[qi] != 0.0:
                continue
            qa, qb = int(q_ip[qi]), int(q_ip[qi + 1])
            ra, rb = int(r_ip[ri]), int(r_ip[ri + 1])
            if (qb - qa) != (rb - ra):
                continue
            if qb == qa or (np.array_equal(q_idx[qa:qb], r_idx[ra:rb]) and np.array_equal(q_dat[qa:qb], r_dat[ra:rb])):
                hits[k_i] = True
        return hits

    def chart_products(
        self,
        query_sp: "SparseNormalizedCSR",
        ids_np: np.ndarray,
        weight_np: np.ndarray,
        reach_np: np.ndarray,
        first: int,
        scale_x_np: np.ndarray,
    ) -> np.ndarray:
        """Exact local tangent chart centered Gram products `(M, k, k + 1)` matching `_apart.products()`.

        Because `sum_b w_b == 1`, any global Euclidean column mean `mean_s` cancels identically
        in `(x_a - sum_b w_b x_b)`. Each query evaluates only a `(k+1, k+1)` sparse CSRxCSC
        product (`k <= 32`) in exact float64 — zero dense `(N, D)` allocation at any `D`.
        """
        m_q, k = int(ids_np.shape[0]), int(ids_np.shape[1])
        out = np.empty((m_q, k, k + 1), dtype=np.float32)
        if m_q == 0 or k == 0:
            return out
        R64 = self._x_scaled_f64()
        Q64 = query_sp._x_scaled_f64()
        q_ex = query_sp.extra_sq
        for i in range(m_q):
            ids_i = ids_np[i]
            w = np.asarray(weight_np[i], dtype=np.float64)
            sx = max(float(scale_x_np[i]), 1e-30)
            rc = max(float(reach_np[i]), 1e-30)
            qi = first + i
            U = sparse.vstack([R64[ids_i], Q64[qi:qi + 1]], format="csr")
            G = (U @ U.T).toarray()
            if q_ex[qi] > 0.0:
                G[k, k] += float(q_ex[qi])
            gw = G[:, :k] @ w
            c_ww = float(w @ gw[:k])
            C = G - gw[:, None] - gw[None, :] + c_ww
            sw = np.sqrt(np.maximum(w, 0.0))
            inv_sx = 1.0 / sx
            inv_rc = 1.0 / rc
            S_kk = (C[:k, :k] * (sw[:, None] * sw[None, :])) * (inv_sx * inv_sx)
            S_kq = (C[:k, k] * sw) * (inv_sx * inv_rc)
            out[i, :, :k] = S_kk.astype(np.float32, copy=False)
            out[i, :, k] = S_kq.astype(np.float32, copy=False)
        return out

    def raw_csr_for_stack(self) -> sparse.csr_matrix:
        """Return full-D raw float32 CSR suitable for exact vertical stacking in partial_fit."""
        if self.raw_csr is not None:
            return self.raw_csr
        base = self.active_raw_csr()
        if self.active_cols is None:
            return base
        mapped_idx = self.active_cols[base.indices]
        out = sparse.csr_matrix((base.data.copy(), mapped_idx, base.indptr.copy()), shape=self.shape, dtype=np.float32)
        out.has_canonical_format = True
        return out


def sparse_density_tempered_seeding(
    X_sp: SparseNormalizedCSR,
    n_landmarks: int,
    alpha: float = 0.5,
    seed: int = 42,
    n_lloyd: int = 2,
    dev: xp.device | None = None,
    mass_pt: xp.Tensor | None = None,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Density-tempered k-means++ seeding in active-column space on SparseNormalizedCSR."""
    n = len(X_sp)
    d_act = X_sp.active_dim
    M_eff = max(1, min(int(n_landmarks), n))
    if d_act == 0:
        dev_out = dev if dev is not None else xp.device("cpu")
        asg_z = xp.zeros(n, device=dev_out, dtype=xp.long)
        cnt_z = xp.zeros(M_eff, device=dev_out, dtype=xp.float32)
        if M_eff > 0:
            cnt_z[0] = float(n)
        return xp.zeros((M_eff, 0), device=dev_out, dtype=xp.float32), asg_z, cnt_z

    # Size centroids against active columns so appending arbitrary empty zero columns has ZERO effect!
    max_m_mem = max(16, (10 << 20) // max(d_act * 4, 1))
    M_eff = min(M_eff, max_m_mem)

    rng = np.random.default_rng(int(seed))
    w_pt = None if mass_pt is None else mass_pt.detach().cpu().numpy().astype(np.float64)

    first = int(rng.integers(0, n))
    chosen = np.empty(M_eff, dtype=np.int64)
    chosen[0] = first
    centroids = np.empty((M_eff, d_act), dtype=np.float32)
    centroids[0] = X_sp.row_to_dense(first)

    chunk = max(512, min(4096, (1 << 23) // max(d_act, 1)))
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    assign = np.zeros(n, dtype=np.int64)

    def _update_min_d2(c_vec: np.ndarray, cid: int) -> None:
        c2 = c_vec[None, :]
        cache = X_sp.prepare_centroid_cache(c2)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            d2 = X_sp.dense_sqdist_slice(a, b, c2, cache=cache)[:, 0]
            better = d2 < min_d2[a:b]
            if np.any(better):
                min_d2[a:b][better] = d2[better]
                assign[a:b][better] = cid

    _update_min_d2(centroids[0], 0)
    gamma = float(alpha)
    for m_idx in range(1, M_eff):
        d_pos = np.maximum(min_d2, 0.0)
        if gamma == 1.0:
            probs = d_pos
        elif gamma == 0.0:
            probs = np.ones(n, dtype=np.float64)
        else:
            probs = np.power(d_pos, gamma)
        if w_pt is not None:
            probs = probs * w_pt
        probs[chosen[:m_idx]] = 0.0
        s = float(probs.sum())
        if not math.isfinite(s) or s <= 0.0:
            rem = np.setdiff1d(np.arange(n, dtype=np.int64), chosen[:m_idx], assume_unique=True)
            nxt = int(rem[int(rng.integers(0, len(rem)))]) if len(rem) else 0
        else:
            cdf = np.cumsum(probs)
            nxt = int(np.searchsorted(cdf, float(rng.random()) * cdf[-1], side="right"))
            nxt = min(max(nxt, 0), n - 1)
        chosen[m_idx] = nxt
        centroids[m_idx] = X_sp.row_to_dense(nxt)
        _update_min_d2(centroids[m_idx], m_idx)

    # Lloyd refinement passes in active-column space using exact sparse row sums
    if M_eff < n and n <= 500_000 and int(n_lloyd) > 0:
        for _ in range(int(n_lloyd)):
            counts = np.bincount(assign, weights=w_pt, minlength=M_eff).astype(np.float64)
            nz = counts > 0.0
            if not np.all(nz):
                break
            W = sparse.csr_matrix(
                (w_pt if w_pt is not None else np.ones(n, dtype=np.float64), (assign, np.arange(n))),
                shape=(M_eff, n),
            )
            summed = (W @ X_sp._x_scaled_f64()).toarray()
            new_c = summed / counts[:, None]
            if X_sp.mean_s is not None:
                new_c -= X_sp.mean_s[None, :]
            centroids = new_c.astype(np.float32, copy=False)
            c_cache = X_sp.prepare_centroid_cache(centroids)
            blk = max(256, min(4096, (1 << 22) // max(M_eff, 1)))
            for a in range(0, n, blk):
                b = min(a + blk, n)
                d2 = X_sp.dense_sqdist_slice(a, b, centroids, cache=c_cache)
                assign[a:b] = np.argmin(d2, axis=1)

    dev_out = dev if dev is not None else xp.device("cpu")
    counts_out = np.bincount(assign, minlength=M_eff).astype(np.float32)
    return (
        xp.as_tensor(centroids, device=dev_out, dtype=xp.float32),
        xp.as_tensor(assign, device=dev_out, dtype=xp.long),
        xp.as_tensor(counts_out, device=dev_out, dtype=xp.float32),
    )


def sparse_soft_barycenters(
    X_sp: SparseNormalizedCSR,
    centroids: xp.Tensor,
    k_soft: int = 4,
    mass_pt: xp.Tensor | None = None,
    dev: xp.device | None = None,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Soft barycentric coordinates matching `primitives.build_soft_barycenter_weights` identically."""
    n = len(X_sp)
    C_np = centroids.detach().cpu().numpy().astype(np.float64, copy=False)
    m = int(C_np.shape[0])
    kb = max(1, min(int(k_soft), m))
    lm_idx = np.empty((n, kb), dtype=np.int64)
    B_vals = np.empty((n, kb), dtype=np.float32)

    blk = max(256, min(4096, (1 << 22) // max(m, 1)))
    c_cache = X_sp.prepare_centroid_cache(C_np)
    for a in range(0, n, blk):
        b = min(a + blk, n)
        d2 = X_sp.dense_sqdist_slice(a, b, C_np, cache=c_cache)
        if kb < m:
            part = np.argpartition(d2, kb - 1, axis=1)[:, :kb]
            row_ar = np.arange(b - a)[:, None]
            d2_k = d2[row_ar, part]
            ord_k = np.argsort(d2_k, axis=1, kind="mergesort")
            idx_k = part[row_ar, ord_k]
            d_k = np.sqrt(np.maximum(d2_k[row_ar, ord_k], 0.0))
        else:
            ord_k = np.argsort(d2, axis=1, kind="mergesort")
            idx_k = ord_k[:, :kb]
            d_k = np.sqrt(np.maximum(np.take_along_axis(d2, idx_k, axis=1), 0.0))
        d0 = d_k[:, :1]
        sigma = np.maximum(d_k[:, -1:] - d0, 1e-6)
        w = np.exp(-2.0 * (d_k - d0) / sigma)
        w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        lm_idx[a:b] = idx_k
        B_vals[a:b] = (w / w_sum).astype(np.float32)

    dev_out = dev if dev is not None else xp.device("cpu")
    lm_mass_np = np.zeros(m, dtype=np.float64)
    if mass_pt is not None:
        w_m = mass_pt.detach().cpu().numpy().astype(np.float64)
        bw = B_vals.astype(np.float64) * w_m[:, None]
    else:
        bw = B_vals.astype(np.float64)
    np.add.at(lm_mass_np, lm_idx.ravel(), bw.ravel())
    lm_mass_np = np.maximum(lm_mass_np, 1e-6)
    return (
        xp.as_tensor(lm_idx, device=dev_out, dtype=xp.long),
        xp.as_tensor(B_vals, device=dev_out, dtype=xp.float32),
        xp.as_tensor(lm_mass_np.astype(np.float32), device=dev_out, dtype=xp.float32),
    )


def sparse_knn(
    Q_sp: SparseNormalizedCSR,
    R_sp: SparseNormalizedCSR,
    k: int,
    *,
    ivf_centroids: xp.Tensor | None = None,
    ivf_assign: xp.Tensor | None = None,
    n_probe: int = 16,
    exclude_self: bool = False,
    dev: xp.device | None = None,
) -> tuple[xp.Tensor, xp.Tensor]:
    """Exact tiled CSRxCSC SpMM k-NN (with optional IVF pruning) in float64 — deterministic & shift-invariant."""
    nq = len(Q_sp)
    nr = len(R_sp)
    k_eff = min(int(k), max(0, nr - (1 if exclude_self else 0)))
    dev_out = dev if dev is not None else xp.device("cpu")
    if nq == 0 or k_eff == 0:
        return (
            xp.empty((nq, k_eff), device=dev_out, dtype=xp.long),
            xp.empty((nq, k_eff), device=dev_out, dtype=xp.float32),
        )

    Q64 = Q_sp._x_scaled_f64()
    R64 = R_sp._x_scaled_f64()
    q_sq = Q_sp.sq_raw
    r_sq = R_sp.sq_raw
    n_workers = _worker_count()

    use_ivf = (
        ivf_centroids is not None
        and ivf_assign is not None
        and int(ivf_centroids.shape[0]) > 1
        and nr > 4096
        and int(n_probe) < int(ivf_centroids.shape[0])
    )

    out_idx = np.empty((nq, k_eff), dtype=np.int64)
    out_d = np.empty((nq, k_eff), dtype=np.float32)

    if not use_ivf:
        q_blk = max(64, min(256, nq))
        c_blk = max(512, min(2048, (1 << 20) // max(q_blk, 1)))
        blocks = [(a, min(a + q_blk, nq)) for a in range(0, nq, q_blk)]

        def _solve_exact(ab: tuple[int, int]):
            a, b = ab
            bn = b - a
            best_d2 = np.full((bn, k_eff), np.inf, dtype=np.float64)
            best_i = np.full((bn, k_eff), -1, dtype=np.int64)
            Qb = Q64[a:b]
            q_s = q_sq[a:b, None]
            for c0 in range(0, nr, c_blk):
                c1 = min(c0 + c_blk, nr)
                Rc_t = R64[c0:c1].T
                d2 = (Qb @ Rc_t).toarray()
                d2 *= -2.0
                d2 += q_s
                d2 += r_sq[None, c0:c1]
                np.maximum(d2, 0.0, out=d2)
                if exclude_self:
                    lo = max(a, c0)
                    hi = min(b, c1)
                    if hi > lo:
                        diag = np.arange(lo, hi, dtype=np.int64)
                        d2[diag - a, diag - c0] = np.inf
                m_c = c1 - c0
                cand_k = min(k_eff, m_c)
                if cand_k < m_c:
                    part = np.argpartition(d2, cand_k - 1, axis=1)[:, :cand_k]
                    row_ar = np.arange(bn)[:, None]
                    cd2 = d2[row_ar, part]
                    ci = part + c0
                else:
                    cd2 = d2
                    ci = np.broadcast_to(np.arange(c0, c1, dtype=np.int64)[None, :], (bn, m_c))
                comb_d2 = np.concatenate([best_d2, cd2], axis=1)
                comb_i = np.concatenate([best_i, ci], axis=1)
                p2 = np.argpartition(comb_d2, k_eff - 1, axis=1)[:, :k_eff]
                row_ar = np.arange(bn)[:, None]
                best_d2 = comb_d2[row_ar, p2]
                best_i = comb_i[row_ar, p2]
            ord_f = np.lexsort((best_i, best_d2), axis=1)
            row_ar = np.arange(bn)[:, None]
            fi = best_i[row_ar, ord_f]
            fd = np.sqrt(np.maximum(best_d2[row_ar, ord_f], 0.0)).astype(np.float32)
            return a, b, fi, fd

        if n_workers > 1 and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for a, b, fi, fd in pool.map(_solve_exact, blocks):
                    out_idx[a:b] = fi
                    out_d[a:b] = fd
        else:
            for ab in blocks:
                a, b, fi, fd = _solve_exact(ab)
                out_idx[a:b] = fi
                out_d[a:b] = fd
    else:
        C_np = ivf_centroids.detach().cpu().numpy().astype(np.float64, copy=False)
        asg_np = ivf_assign.detach().cpu().numpy().astype(np.int64, copy=False)
        n_lists = int(C_np.shape[0])
        np_eff = max(1, min(int(n_probe), n_lists))

        order = np.argsort(asg_np, kind="mergesort")
        counts = np.bincount(asg_np, minlength=n_lists)
        starts = np.empty(n_lists + 1, dtype=np.int64)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        R_ord = R64[order].tocsr()
        r_sq_ord = r_sq[order]

        q_blk = max(64, min(256, nq))
        blocks = [(a, min(a + q_blk, nq)) for a in range(0, nq, q_blk)]
        c_ivf_cache = Q_sp.prepare_centroid_cache(C_np)

        def _solve_ivf(ab: tuple[int, int]):
            a, b = ab
            bn = b - a
            d2_c = Q_sp.dense_sqdist_slice(a, b, C_np, cache=c_ivf_cache)
            if np_eff < n_lists:
                top_l = np.argpartition(d2_c, np_eff - 1, axis=1)[:, :np_eff]
            else:
                top_l = np.broadcast_to(np.arange(n_lists, dtype=np.int64)[None, :], (bn, n_lists))

            best_d2 = np.full((bn, k_eff), np.inf, dtype=np.float64)
            best_i = np.full((bn, k_eff), -1, dtype=np.int64)
            list_to_q: dict[int, list[int]] = {}
            for qi in range(bn):
                for lid in top_l[qi]:
                    li = int(lid)
                    if counts[li] > 0:
                        list_to_q.setdefault(li, []).append(qi)

            for li, q_local_list in list_to_q.items():
                q_loc = np.asarray(q_local_list, dtype=np.int64)
                p0, p1 = int(starts[li]), int(starts[li + 1])
                cand_orig = order[p0:p1]
                Qb = Q64[a + q_loc]
                Rc_t = R_ord[p0:p1].T
                d2 = (Qb @ Rc_t).toarray()
                d2 *= -2.0
                d2 += q_sq[a + q_loc, None]
                d2 += r_sq_ord[None, p0:p1]
                np.maximum(d2, 0.0, out=d2)
                if exclude_self:
                    self_mask = cand_orig[None, :] == (a + q_loc)[:, None]
                    if np.any(self_mask):
                        d2[self_mask] = np.inf
                m_c = p1 - p0
                cand_k = min(k_eff, m_c)
                if cand_k < m_c:
                    part = np.argpartition(d2, cand_k - 1, axis=1)[:, :cand_k]
                    r_ar = np.arange(len(q_loc))[:, None]
                    cd2 = d2[r_ar, part]
                    ci = cand_orig[part]
                else:
                    cd2 = d2
                    ci = np.broadcast_to(cand_orig[None, :], (len(q_loc), m_c))
                comb_d2 = np.concatenate([best_d2[q_loc], cd2], axis=1)
                comb_i = np.concatenate([best_i[q_loc], ci], axis=1)
                p2 = np.argpartition(comb_d2, k_eff - 1, axis=1)[:, :k_eff]
                r_ar = np.arange(len(q_loc))[:, None]
                best_d2[q_loc] = comb_d2[r_ar, p2]
                best_i[q_loc] = comb_i[r_ar, p2]

            need = np.flatnonzero(~np.isfinite(best_d2[:, -1]))
            if need.size:
                for qi in need:
                    q_row = Q64[a + qi:a + qi + 1]
                    d2_row = np.full(nr, np.inf, dtype=np.float64)
                    for c0 in range(0, nr, 4096):
                        c1 = min(c0 + 4096, nr)
                        dots = (q_row @ R64[c0:c1].T).toarray()[0]
                        d2_row[c0:c1] = np.maximum(q_sq[a + qi] + r_sq[c0:c1] - 2.0 * dots, 0.0)
                    if exclude_self:
                        d2_row[a + qi] = np.inf
                    p2 = np.argpartition(d2_row, k_eff - 1)[:k_eff]
                    best_d2[qi] = d2_row[p2]
                    best_i[qi] = p2

            ord_f = np.lexsort((best_i, best_d2), axis=1)
            row_ar = np.arange(bn)[:, None]
            fi = best_i[row_ar, ord_f]
            fd = np.sqrt(np.maximum(best_d2[row_ar, ord_f], 0.0)).astype(np.float32)
            return a, b, fi, fd

        if n_workers > 1 and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for a, b, fi, fd in pool.map(_solve_ivf, blocks):
                    out_idx[a:b] = fi
                    out_d[a:b] = fd
        else:
            for ab in blocks:
                a, b, fi, fd = _solve_ivf(ab)
                out_idx[a:b] = fi
                out_d[a:b] = fd

    return xp.as_tensor(out_idx, device=dev_out, dtype=xp.long), xp.as_tensor(out_d, device=dev_out, dtype=xp.float32)


def compute_patch_moments_sparse(
    X_sp: SparseNormalizedCSR,
    lm_idx: xp.Tensor,
    B_vals: xp.Tensor,
    L: int,
    dev: xp.device | None = None,
) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor]:
    """Exact pivot-centered float64 unweighted soft-barycenter patch moments (z, v, q) without dense (N, D)."""
    n = len(X_sp)
    L_i = int(L)
    idx_np = lm_idx.detach().cpu().numpy().astype(np.int64, copy=False)
    b_np = B_vals.detach().cpu().numpy().astype(np.float64, copy=False)
    rows_rep = np.repeat(np.arange(n, dtype=np.int64), idx_np.shape[1])
    W = sparse.csr_matrix((b_np.ravel(), (idx_np.ravel(), rows_rep)), shape=(L_i, n))
    denom = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    denom_safe = np.maximum(denom, 1e-12)

    sum_x = (W @ X_sp._x_scaled_f64()).toarray()
    z = sum_x / denom_safe[:, None]
    if X_sp.mean_s is not None:
        z -= X_sp.mean_s[None, :]
    z[denom <= 0.0] = 0.0

    # Exact weighted variance & fourth-moment via sparse centroid distance slices
    c_cache = X_sp.prepare_centroid_cache(z)
    v_acc = np.zeros(L_i, dtype=np.float64)
    q_acc = np.zeros(L_i, dtype=np.float64)
    blk = max(256, min(4096, (1 << 22) // max(L_i, 1)))
    for a in range(0, n, blk):
        b = min(a + blk, n)
        d2_all = X_sp.dense_sqdist_slice(a, b, z, cache=c_cache)
        r_loc = np.arange(b - a)[:, None]
        ib = idx_np[a:b]
        wb = b_np[a:b]
        d2_sel = d2_all[r_loc, ib]
        np.add.at(v_acc, ib.ravel(), (wb * d2_sel).ravel())
        np.add.at(q_acc, ib.ravel(), (wb * (d2_sel * d2_sel)).ravel())
    v = np.maximum(v_acc / denom_safe, 0.0)
    q = np.maximum(q_acc / denom_safe, 0.0)
    v[denom <= 0.0] = 0.0
    q[denom <= 0.0] = 0.0

    dev_out = dev if dev is not None else xp.device("cpu")
    return (
        xp.as_tensor(z, device=dev_out, dtype=xp.float64),
        xp.as_tensor(v, device=dev_out, dtype=xp.float64),
        xp.as_tensor(q, device=dev_out, dtype=xp.float64),
    )
