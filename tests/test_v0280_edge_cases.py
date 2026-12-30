"""Torch-free regression tests for MERIDIAN v0.28.0 geodesic Gram skip & AnnData SHA-256 edge cases."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
from scipy import sparse

from meridian import _arrays as xp
from meridian.anndata import _input_sha256, embed_anndata
from meridian import _apart
from meridian.geodesic import _batched_patch_thickness


def test_batched_patch_thickness_gram_budget_skip_torch_free():
    """Budget-skipped high-D Gram patches must stay -1.0 (never silently 0.0) in torch-free builds."""
    rng = np.random.default_rng(123)
    counts = np.array([100, 120, 140, 160, 180, 200, 220, 240], dtype=np.int64)
    D = 8000
    N = int(counts.sum())
    M = len(counts)
    X_np = rng.normal(size=(N, D)).astype(np.float32)
    assign = np.repeat(np.arange(M, dtype=np.int64), counts)
    mu = np.stack([X_np[assign == p].mean(axis=0, dtype=np.float64) for p in range(M)])
    budget = 25 * 1024 * 1024
    got = _batched_patch_thickness(
        xp.as_tensor(X_np),
        xp.as_tensor(np.arange(N, dtype=np.int64), dtype=xp.long),
        xp.as_tensor(assign, dtype=xp.long),
        xp.as_tensor(mu, dtype=xp.float64),
        counts,
        np.arange(M, dtype=np.int64),
        M,
        budget,
    )
    assert np.any(got == -1.0) and not np.any(got == 0.0)
    for p in range(M):
        if got[p] >= 0.0:
            sv = np.linalg.svd(X_np[assign == p].astype(np.float64) - mu[p], compute_uv=False)
            exact = np.sqrt(max(float(np.sum(sv[2:] * sv[2:])) / max(float(np.sum(sv * sv)), 1e-12), 0.0))
            assert abs(got[p] - exact) < 1e-6
        else:
            assert got[p] == -1.0

    # All-skipped edge case (filled_gram.any() == False) must also stay -1.0 everywhere!
    got_all = _batched_patch_thickness(
        xp.as_tensor(X_np),
        xp.as_tensor(np.arange(N, dtype=np.int64), dtype=xp.long),
        xp.as_tensor(assign, dtype=xp.long),
        xp.as_tensor(mu, dtype=xp.float64),
        counts,
        np.arange(M, dtype=np.int64),
        M,
        8 * 1024 * 1024,
    )
    assert np.all(got_all == -1.0)


def test_input_sha256_all_degenerate_shapes_and_full_byte_sensitivity():
    """_input_sha256 handles every degenerate shape, layout, dtype, and >4 MiB single-cell flip."""
    rng = np.random.default_rng(7)
    X_base = rng.normal(size=(20, 12)).astype(np.float32)

    # Empty / degenerate shapes (never raise memoryview TypeError!)
    for mat in (
        np.empty((0, 0), dtype=np.float32),
        np.empty((20, 0), dtype=np.float32),
        np.empty((0, 20), dtype=np.float32),
        np.empty((20,), dtype=np.float32),
        sparse.csr_matrix((20, 0), dtype=np.float32),
        sparse.csc_matrix((20, 0), dtype=np.float32),
        sparse.csr_matrix((0, 20), dtype=np.float32),
        sparse.csr_matrix((20, 10), dtype=np.float32),  # all-zero sparse (nnz == 0)
        sparse.csc_matrix((20, 10), dtype=np.float32),
    ):
        digest = _input_sha256(mat)
        assert isinstance(digest, str) and len(digest) == 64

    # Layout, strided view, read-only, dtype, and object-value determinism
    h_c = _input_sha256(X_base)
    assert _input_sha256(np.asfortranarray(X_base)) == h_c
    ro = X_base.copy()
    ro.flags.writeable = False
    assert _input_sha256(ro) == h_c
    view = X_base[::2, ::2]
    assert _input_sha256(view) == _input_sha256(view.copy())
    for dt in (np.int32, np.float16, np.float64):
        assert len(_input_sha256(X_base.astype(dt))) == 64
    obj_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=object)
    obj_b = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=object)
    assert _input_sha256(obj_a) == _input_sha256(obj_b)

    # Full-byte sensitivity above 4 MiB (5.0 MiB float32, interior single-cell flip)
    X_big = rng.normal(size=(25000, 50)).astype(np.float32)
    h0 = _input_sha256(X_big)
    X_big_mod = X_big.copy()
    X_big_mod[100, 17] += 1.0
    assert _input_sha256(X_big_mod) != h0


def test_embed_anndata_zero_feature_and_backed_hdf5_torch_free(tmp_path):
    """embed_anndata preserves (N, 0) contract and deterministic backed HDF5 SHA-256 without torch."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(19)

    # 1. (20, 0) zero-feature dense & CSR inputs hash deterministically and raise ValueError in embed_anndata!
    for tag, mat in (
        ("dense_n0", np.empty((20, 0), dtype=np.float32)),
        ("csr_n0", sparse.csr_matrix((20, 0), dtype=np.float32)),
        ("csc_n0", sparse.csc_matrix((20, 0), dtype=np.float32)),
    ):
        h_mem = _input_sha256(mat)
        assert len(h_mem) == 64
        with pytest.raises(ValueError, match="at least 1 feature"):
            embed_anndata(anndata.AnnData(X=mat), device="cpu", seed=0)

        p_h5 = tmp_path / f"{tag}.h5ad"
        anndata.AnnData(X=mat).write_h5ad(p_h5)
        b1 = anndata.read_h5ad(p_h5, backed="r")
        b2 = anndata.read_h5ad(p_h5, backed="r")
        try:
            assert _input_sha256(b1.X) == _input_sha256(b2.X) == h_mem
            with pytest.raises(ValueError, match="at least 1 feature"):
                embed_anndata(b1, copy=True, device="cpu", seed=0)
        finally:
            b1.file.close()
            b2.file.close()

    # 2. Non-empty backed HDF5 dense, CSR, CSC determinism & in-memory parity
    X = rng.normal(size=(60, 12)).astype(np.float32)
    for tag, mat in (
        ("dense", X),
        ("csr", sparse.csr_matrix(X)),
        ("csc", sparse.csc_matrix(X)),
    ):
        p_h5 = tmp_path / f"backed_{tag}.h5ad"
        anndata.AnnData(X=mat).write_h5ad(p_h5)
        h_mem = _input_sha256(mat)
        b1 = anndata.read_h5ad(p_h5, backed="r")
        b2 = anndata.read_h5ad(p_h5, backed="r")
        try:
            assert _input_sha256(b1.X) == _input_sha256(b2.X) == h_mem
        finally:
            b1.file.close()
            b2.file.close()


def test_row_products_far_origin_shift_and_outlier_query_no_cancellation_torch_free():
    """Anchor subtraction in row_products preserves <1e-5 accuracy at far=+1000 and q=1e4 without torch."""
    rng = np.random.default_rng(0)
    N, M, k, D = 90, 37, 15, 50
    for far, q_scale in ((1000.0, 1.0), (1000.0, 1e4)):
        X = (rng.normal(size=(N, D)) + far).astype(np.float32)
        x = (rng.normal(size=(M, D)) * q_scale + far).astype(np.float32)
        ids = rng.integers(0, N, size=(M, k), dtype=np.int64)
        w = rng.uniform(0.0, 1.0, size=(M, k)) * (rng.uniform(0.0, 1.0, size=(M, k)) > 0.2)
        w = (w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
        scale_x = np.full(M, max(float(np.abs(X).max()), 1.0), dtype=np.float32)
        reach = (np.abs(x).max(axis=1) + np.abs(X).max()).astype(np.float32)
        got = _apart.products(
            xp.as_tensor(x), xp.as_tensor(X), xp.as_tensor(ids, dtype=xp.long),
            xp.as_tensor(w), xp.as_tensor(reach), scale_x=xp.as_tensor(scale_x),
        ).numpy()
        w64 = w.astype(np.float64)
        w64 = w64 / w64.sum(axis=1, keepdims=True)
        Xn = X.astype(np.float64)[ids]
        xb = np.einsum("mk,mkd->md", w64, Xn)
        ux = np.sqrt(w64)[:, :, None] * ((Xn - xb[:, None, :]) / scale_x.astype(np.float64)[:, None, None])
        uq = (x.astype(np.float64) - xb) / reach.astype(np.float64)[:, None]
        exact = np.concatenate([np.einsum("mid,mjd->mij", ux, ux), np.einsum("mid,md->mi", ux, uq)[:, :, None]], axis=2)
        rel_err = float(np.max(np.abs(got - exact).max(axis=(1, 2)) / np.maximum(np.abs(exact).max(axis=(1, 2)), 1e-12)))
        assert rel_err < 1e-5, f"far={far}, q_scale={q_scale}: rel_err={rel_err:.3e}"
