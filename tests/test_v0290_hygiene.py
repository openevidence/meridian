"""PyTorch-free regression tests for v0.29.0 hygiene: zero-column invariance, translation stability, k=0 guard, partial_fit validation, OOD pre-masking, and signed AnnData X."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from meridian import MERIDIAN


def test_euclidean_row_rms_and_plus50_zero_column_invariance_torch_free():
    """Appending +50 zero columns must leave preprocess_fit_stats x_scale and MERIDIAN embedding bit/1e-6 invariant."""
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(91)
    N, D = 300, 32
    centers = rng.normal(0.0, 3.0, size=(5, D))
    X = np.vstack([centers[i % 5] + 0.4 * rng.normal(size=(N // 5, D)) for i in range(5)]).astype(np.float32)
    X_pad = np.hstack([X, np.zeros((N, 50), dtype=np.float32)])

    _, s_dn = preprocess_fit_stats(X, "euclidean")
    _, s_dn_pad = preprocess_fit_stats(X_pad, "euclidean")
    _, s_sp = preprocess_fit_stats(sparse.csr_matrix(X), "euclidean")
    _, s_sp_pad = preprocess_fit_stats(sparse.csr_matrix(X_pad), "euclidean")
    assert abs(s_dn_pad - s_dn) <= 1e-12 * max(s_dn, 1.0)
    assert abs(s_sp_pad - s_sp) <= 1e-12 * max(s_sp, 1.0)
    assert abs(s_sp - s_dn) <= 1e-12 * max(s_dn, 1.0)

    from meridian import _host
    m1 = MERIDIAN(device="cpu", seed=7, n_epochs=60).fit(X)
    m2 = MERIDIAN(device="cpu", seed=7, n_epochs=60).fit(X_pad)
    assert abs(float(m2._x_scale) - float(m1._x_scale)) <= 1e-12 * max(float(m1._x_scale), 1.0)
    x1 = m1._X_ref.detach().cpu().numpy() if hasattr(m1._X_ref, "detach") else np.asarray(m1._X_ref)
    x2 = m2._X_ref.detach().cpu().numpy() if hasattr(m2._X_ref, "detach") else np.asarray(m2._X_ref)
    assert float(np.abs(x2[:, :D] - x1).max()) <= 1e-7
    span = max(float(np.ptp(m1.embedding_)), 1.0)
    y_diff = float(np.abs(m2.embedding_ - m1.embedding_).max())
    Q = (centers[:3] + 0.2 * rng.normal(size=(3, D))).astype(np.float32)
    Q_pad = np.hstack([Q, np.zeros((3, 50), dtype=np.float32)])
    q_diff = float(np.abs(m2.transform(Q_pad) - m1.transform(Q)).max())
    if _host.available() or not hasattr(m1._X_ref, "detach"):
        assert y_diff <= 1e-6 and q_diff <= 1e-6
    else:
        assert y_diff / span < 0.01 and q_diff / span < 0.01


def test_preprocess_fit_stats_extreme_translation_stability_torch_free():
    """Shifting a float64 matrix by +1e12 must preserve centering and row-RMS scale to <1e-5 relative error."""
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(12)
    X0 = rng.normal(0.0, 1.0, size=(2000, 16))
    X_shift = X0 + 1e12
    m0, s0 = preprocess_fit_stats(X0, "euclidean")
    ms, ss = preprocess_fit_stats(X_shift, "euclidean")
    assert float(np.abs((ms - 1e12) - m0).max()) < 1e-3
    assert abs(ss - s0) / s0 < 1e-5


def test_apart_products_and_host_row_products_k_zero_never_segfault_torch_free():
    """Private _apart.products and compiled _host row_products must safely guard k == 0 without OOB reads."""
    from meridian import _apart, _arrays as xp, _host

    M, N, D = 8, 12, 16
    x = xp.zeros((M, D), dtype=xp.float32)
    X = xp.zeros((N, D), dtype=xp.float32)
    ids = xp.zeros((M, 0), dtype=xp.long)
    w = xp.zeros((M, 0), dtype=xp.float32)
    reach = xp.ones((M,), dtype=xp.float32)
    out = _apart.products(x, X, ids, w, reach)
    assert tuple(out.shape) == (M, 0, 1)

    if _host.available():
        out_np = np.empty((M, 0, 1), dtype=np.float32)
        ok = _host.invoke(
            "row_products",
            (
                np.zeros((M, D), np.float32),
                np.zeros((N, D), np.float32),
                np.zeros((M, 0), np.int64),
                np.zeros((M, 0), np.float32),
                np.ones((M,), np.float32),
                np.ones((M,), np.float32),
                out_np,
            ),
            (M, N, 0, 0, D, 0, D),
        )
        assert ok is False


def test_partial_fit_rejects_atlas_size_below_4_torch_free():
    """partial_fit(atlas_size < 4) must fail closed with ValueError matching MERIDIAN.__init__."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 8)).astype(np.float32)
    X_new = rng.normal(size=(10, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=20).fit(X)
    for bad in (-1, 0, 1, 3):
        with pytest.raises(ValueError, match="atlas_size must be >= 4"):
            m.partial_fit(X_new, atlas_size=bad)
        with pytest.raises(ValueError, match="atlas_size must be >= 4"):
            m.partial_fit(X_new, freeze_reference=False, atlas_size=bad)


def test_ood_valid_premasking_handles_oob_indices_and_inf_nan_slots_torch_free():
    """fit_ood_state and score_ood must pre-mask invalid slots before indexing d_ref or multiplying dists."""
    from meridian import _arrays as xp
    from meridian.ood import fit_ood_state, score_ood

    N, k = 32, 6
    rng = np.random.default_rng(5)
    idx = rng.integers(0, N, size=(N, k), dtype=np.int64)
    dists = rng.uniform(0.5, 1.5, size=(N, k)).astype(np.float32)
    valid = np.ones((N, k), dtype=bool)
    valid[:, -2:] = False
    idx[: N // 2, -2:] = -1
    idx[N // 2 :, -2:] = N + 99
    dists[: N // 2, -2:] = np.inf
    dists[N // 2 :, -2:] = np.nan

    st = fit_ood_state(xp.as_tensor(idx, dtype=xp.long), xp.as_tensor(dists), valid=xp.as_tensor(valid))
    assert np.all(np.isfinite(st["d_ref"].numpy()))
    assert np.all(np.isfinite(st["null"].numpy()))

    q_idx = idx[:10].copy()
    q_d = dists[:10].copy()
    q_v = valid[:10].copy()
    q_v[-1, :] = False
    nov, sup = score_ood(xp.as_tensor(q_idx, dtype=xp.long), xp.as_tensor(q_d), st, valid=xp.as_tensor(q_v))
    assert np.all(np.isfinite(nov.numpy()))
    assert np.all(np.isfinite(sup.numpy()))
    assert float(sup.numpy()[-1]) == 0.0


def test_embed_anndata_zscored_negative_x_with_layers_counts_and_raw_torch_free():
    """embed_anndata must embed signed z-scored adata.X cleanly without touching layers['counts'] or .raw."""
    anndata = pytest.importorskip("anndata")
    from meridian.anndata import embed_anndata

    rng = np.random.default_rng(19)
    counts = rng.poisson(3.0, size=(60, 16)).astype(np.float32)
    z = (counts - counts.mean(axis=0)) / np.maximum(counts.std(axis=0), 1e-6)
    assert float(z.min()) < 0.0
    ad = anndata.AnnData(X=z.copy(), layers={"counts": counts.copy()})
    ad.raw = anndata.AnnData(X=counts.copy())

    embed_anndata(ad, device="cpu", seed=0, n_epochs=25)
    assert ad.obsm["X_meridian"].shape == (60, 2)
    assert np.all(np.isfinite(ad.obsm["X_meridian"]))
    assert ad.uns["meridian"]["params"]["source"] == "X"
    assert len(ad.uns["meridian_provenance"]["input_sha256"]) == 64
    np.testing.assert_array_equal(ad.layers["counts"], counts)
    np.testing.assert_array_equal(ad.raw.X, counts)


def test_readonly_0555_site_packages_fit_and_transform(tmp_path):
    """MERIDIAN fits and transforms cleanly with zero PermissionError when installed in a 0555 read-only package tree."""
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    import meridian

    pkg_src = Path(meridian.__file__).resolve().parent
    ro_site = tmp_path / "ro_site"
    ro_pkg = ro_site / "meridian"
    shutil.copytree(pkg_src, ro_pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi"))

    def _chmod_tree(root: Path, dmode: int, fmode: int) -> None:
        for dirpath, _, filenames in os.walk(root, topdown=False):
            for fn in filenames:
                os.chmod(os.path.join(dirpath, fn), fmode)
            os.chmod(dirpath, dmode)

    _chmod_tree(ro_site, 0o555, 0o444)
    try:
        env = {k: v for k, v in os.environ.items() if k not in ("NUMBA_CACHE_DIR", "PYTHONPATH")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["NUMBA_NUM_THREADS"] = "2"
        code = (
            f"import os, sys, numpy as np; sys.path.insert(0, {str(ro_site)!r}); import meridian; "
            f"assert os.path.realpath(meridian.__file__).startswith(os.path.realpath({str(ro_pkg)!r})); "
            "X = np.random.default_rng(0).standard_normal((120, 12)).astype(np.float32); "
            "m = meridian.MERIDIAN(device='cpu', seed=0, n_epochs=25).fit(X); "
            "Q = m.transform(X[:16]); "
            "assert m.embedding_.shape == (120, 2) and Q.shape == (16, 2) and np.isfinite(m.embedding_).all() and np.isfinite(Q).all()"
        )
        p = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=180)
        assert p.returncode == 0, f"Read-only 0555 site-packages failed (rc={p.returncode}):\nSTDOUT:{p.stdout[-400:]}\nSTDERR:{p.stderr[-800:]}"
    finally:
        for dirpath, _, filenames in os.walk(ro_site, topdown=True):
            os.chmod(dirpath, 0o755)
            for fn in filenames:
                os.chmod(os.path.join(dirpath, fn), 0o644)


def test_early_exag_2d_warning_zero_features_error_and_large_sparse_warning():
    """API guards: non-default early_exag warns on 2-D all-rows, D==0 raises ValueError, large sparse warns."""
    from unittest import mock
    from meridian.meridian import _normal_rows
    from meridian import _arrays as xp

    X = np.random.default_rng(0).standard_normal((80, 12)).astype(np.float32)

    # 1. Non-default early_exag warns on default 2-D all-rows path
    with pytest.warns(UserWarning, match="early_exag"):
        m = MERIDIAN(device="cpu", seed=0, n_epochs=20, early_exag=4.0).fit(X)
    assert m.embedding_.shape == (80, 2)

    # 2. D == 0 raises ValueError on both dense and sparse CSR
    with pytest.raises(ValueError, match="at least 1 feature"):
        MERIDIAN(device="cpu", seed=0).fit(np.empty((20, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="at least 1 feature"):
        MERIDIAN(device="cpu", seed=0).fit(sparse.csr_matrix((20, 0), dtype=np.float32))

    # 3. Large sparse CSR (>= 256 MiB dense float32) emits one clear densification UserWarning
    big_sp = sparse.csr_matrix((8192, 8192), dtype=np.float32)
    with mock.patch.object(xp, "empty", side_effect=RuntimeError("stop_after_warn")):
        with pytest.warns(UserWarning, match="use_rep='X_pca'"):
            with pytest.raises(RuntimeError, match="stop_after_warn"):
                _normal_rows(big_sp, "euclidean", None, 1.0, xp.device("cpu"), None)
