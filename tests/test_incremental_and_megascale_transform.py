"""Tests for incremental partial_fit living atlases and sharper mega-scale transform."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
import torch

from meridian import MERIDIAN
from meridian.megascale import fit_meridian_megascale


def _make_clusters(n_clusters=6, pts_per=160, d=20, seed=19):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 6.0, size=(n_clusters, d))
    Xs, ys = [], []
    for c in range(n_clusters):
        Xs.append((centers[c] + 0.7 * rng.normal(size=(pts_per, d))).astype(np.float32))
        ys.append(np.full(pts_per, c, dtype=np.int32))
    return np.vstack(Xs), np.concatenate(ys)


def _procrustes_r2(A, B):
    A = A.astype(np.float64) - A.mean(0, keepdims=True)
    B = B.astype(np.float64) - B.mean(0, keepdims=True)
    A /= max(np.linalg.norm(A), 1e-12)
    B /= max(np.linalg.norm(B), 1e-12)
    R, _ = orthogonal_procrustes(B, A)
    return float(max(0.0, 1.0 - np.sum((A - B @ R) ** 2)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_partial_fit_frozen_zero_drift_novel_absorption_and_save_load(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    X, y = _make_clusters(n_clusters=6, pts_per=160, d=20, seed=31)
    # Initial fit on classes 0..3
    X0, y0 = X[y < 4], y[y < 4]
    X_c4, y_c4 = X[y == 4], y[y == 4]
    X_c4_tr, X_c4_te = X_c4[:120], X_c4[120:]
    X_c5 = X[y == 5]

    # 1. partial_fit on unfitted model fits cleanly
    m = MERIDIAN(n_epochs=80, seed=42, device=device)
    m.partial_fit(X0, freeze_reference=True)
    Y0 = m.embedding_.copy()
    assert Y0.shape == (len(X0), 2) and np.isfinite(Y0).all()

    # Class 4 is initially OOD
    before_c4 = m.transform_with_diagnostics(X_c4_te, compute_ift=False)
    assert float(before_c4["in_dist_support"].mean()) < 0.30

    # Save & load before streaming batch 1 (class 4)
    p1 = tmp_path / "atlas_v1.meridian"
    m.save(str(p1))
    m = MERIDIAN.load(str(p1))

    # 2. Stream class 4 with freeze_reference=True -> EXACT zero drift on X0!
    m.partial_fit(X_c4_tr, freeze_reference=True)
    assert len(m.embedding_) == len(X0) + len(X_c4_tr)
    assert np.array_equal(m.embedding_[:len(X0)], Y0)

    # Held-out class 4 is NOW absorbed (in-distribution & matches class 4 train points!)
    after_c4 = m.transform_with_diagnostics(X_c4_te, compute_ift=False)
    assert float(after_c4["in_dist_support"].mean()) > 0.70
    y_all = np.concatenate([y0, np.full(len(X_c4_tr), 4, dtype=np.int32)])
    nn = np.argsort(cdist(after_c4["Y"], m.embedding_), axis=1)[:, :15]
    assert float((y_all[nn] == 4).mean()) >= 0.90

    # Second unseen class 5 is still detected as OOD!
    diag_c5 = m.transform_with_diagnostics(X_c5, compute_ift=False)
    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(X_c4_te)), np.ones(len(X_c5))]),
        np.concatenate([after_c4["novelty"], diag_c5["novelty"]]),
    )
    assert auroc >= 0.95, f"Expected second novel class OOD AUROC >= 0.95, got {auroc:.4f}"

    # Empty batch is a safe no-op; wrong D raises ValueError
    m.partial_fit(X0[:0], freeze_reference=True)
    assert len(m.embedding_) == len(X0) + len(X_c4_tr)
    with pytest.raises(ValueError):
        m.partial_fit(X0[:, :-1], freeze_reference=True)

    # Save & load after partial_fit preserves exact transform()
    p2 = tmp_path / "atlas_v2.meridian"
    m.save(str(p2))
    m2 = MERIDIAN.load(str(p2))
    np.testing.assert_array_equal(m2.embedding_, m.embedding_)
    np.testing.assert_allclose(m2.transform(X_c4_te), after_c4["Y"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_partial_fit_joint_preserves_orientation_and_quality(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    X, y = _make_clusters(n_clusters=6, pts_per=140, d=20, seed=43)
    X0, y0 = X[y < 4], y[y < 4]
    X1, y1 = X[y >= 4], y[y >= 4]

    m = MERIDIAN(n_epochs=80, seed=42, device=device).fit(X0)
    Y0 = m.embedding_.copy()

    m.partial_fit(X1, freeze_reference=False, n_update_epochs=60)
    Y_joint = m.embedding_
    assert Y_joint.shape == (len(X0) + len(X1), 2) and np.isfinite(Y_joint).all()

    # Global orientation of original points is preserved (no random flip)
    r2 = _procrustes_r2(Y0, Y_joint[:len(X0)])
    assert r2 >= 0.85, f"Joint partial_fit drifted too far from initial layout: R^2={r2:.4f}"

    # All 6 clusters cleanly separated
    y_all = np.concatenate([y0, y1])
    dY = cdist(Y_joint, Y_joint)
    np.fill_diagonal(dY, np.inf)
    nn = np.argsort(dY, axis=1)[:, :15]
    purity = float((y_all[:, None] == y_all[nn]).mean())
    assert purity >= 0.96, f"Joint partial_fit purity too low: {purity:.4f}"


def test_partial_fit_bounded_atlas_and_cosine_metric(tmp_path):
    X, y = _make_clusters(n_clusters=6, pts_per=220, d=16, seed=61)
    # Fit bounded megascale atlas (atlas_size=300) on first 800 points, then stream 2 batches
    m = MERIDIAN(metric="cosine", seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=35)
    fit_meridian_megascale(m, X[:800], atlas_size=300, n_polish_epochs=6, chunk_size=256)
    Y0 = m.embedding_.copy()

    # Frozen append keeps atlas bounded <= 300 and zero drift on Y0
    m.partial_fit(X[800:1060], freeze_reference=True, atlas_size=300)
    assert len(m._X_ref) <= 300
    assert np.array_equal(m.embedding_[:800], Y0)
    assert len(m.embedding_) == 1060 and np.isfinite(m.embedding_).all()

    # Second batch with freeze_reference=False also stays bounded and finite
    m.partial_fit(X[1060:], freeze_reference=False, n_update_epochs=25, atlas_size=300)
    assert len(m._X_ref) <= 300
    assert len(m.embedding_) == len(X) and np.isfinite(m.embedding_).all()

    p = tmp_path / "stream_mega.meridian"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    Yq = m2.transform(X[:50])
    assert Yq.shape == (50, 2) and np.isfinite(Yq).all()


def test_megascale_sharp_transform_batch_independent_and_ood():
    X, y = _make_clusters(n_clusters=6, pts_per=260, d=16, seed=88)
    X_tr, X_ood = X[y < 5], X[y == 5]
    m = MERIDIAN(seed=42, device="cpu", n_ivf=32, n_macro=16, n_epochs=45)
    fit_meridian_megascale(m, X_tr, atlas_size=400, n_polish_epochs=8, chunk_size=300)

    # Batch-independent single-query vs multi-query transform
    Y_batch = m.transform(X_tr[:20])
    Y_single = m.transform(X_tr[7:8])
    np.testing.assert_allclose(Y_single, Y_batch[7:8], atol=1e-5, rtol=1e-5)

    # OOD novelty still separates unseen cluster cleanly
    ri = m.transform_with_diagnostics(X_tr[:60], compute_ift=False)
    ro = m.transform_with_diagnostics(X_ood[:60], compute_ift=False)
    auroc = roc_auc_score(
        np.concatenate([np.zeros(60), np.ones(60)]),
        np.concatenate([ri["novelty"], ro["novelty"]]),
    )
    assert auroc >= 0.95, f"Megascale sharp transform OOD AUROC={auroc:.4f}"


def test_partial_fit_sparse_input_large_batch_and_tiny_precomputed():
    from scipy import sparse
    from scipy.spatial.distance import cdist

    X, _ = _make_clusters(n_clusters=4, pts_per=60, d=12, seed=97)
    # 1. Sparse CSR feature batch in partial_fit(freeze_reference=False)
    m = MERIDIAN(n_epochs=40, seed=42, device="cpu").fit(X[:140])
    m.partial_fit(sparse.csr_matrix(X[140:]), freeze_reference=False, n_update_epochs=25)
    assert m.embedding_.shape == (len(X), 2) and np.isfinite(m.embedding_).all()

    # 2. Frozen partial_fit with batch larger than atlas_size (bounded memory path)
    m2 = MERIDIAN(n_epochs=30, seed=42, device="cpu", n_ivf=16, n_macro=8)
    fit_meridian_megascale(m2, X[:120], atlas_size=60, n_polish_epochs=4, chunk_size=120)
    Y0 = m2.embedding_.copy()
    m2.partial_fit(X[120:], freeze_reference=True, atlas_size=60)  # M=120 > cap=60
    assert len(m2._X_ref) <= 60
    assert np.array_equal(m2.embedding_[:120], Y0)
    assert np.isfinite(m2.embedding_).all()

    # 3. Tiny N=4 precomputed distance matrix (both sparse CSR and dense)
    D4 = cdist(X[:4], X[:4]).astype(np.float32)
    Y_d4 = MERIDIAN(metric="precomputed", n_epochs=25, seed=42, device="cpu").fit_transform(D4)
    Y_s4 = MERIDIAN(metric="precomputed", n_epochs=25, seed=42, device="cpu").fit_transform(sparse.csr_matrix(D4))
    assert Y_d4.shape == (4, 2) and np.isfinite(Y_d4).all()
    assert Y_s4.shape == (4, 2) and np.isfinite(Y_s4).all()


def test_megascale_sharp_transform_handles_exact_and_near_duplicates():
    rng = np.random.default_rng(123)
    X_base, _ = _make_clusters(n_clusters=6, pts_per=220, d=12, seed=123)
    # Exact duplicates + float32-noise near-duplicates across multi-chart dataset (N=2310 > 1024)
    X_dup = np.vstack([
        X_base,
        X_base[:660],
        X_base[660:990] + rng.normal(0.0, 1e-6, size=(330, 12)).astype(np.float32),
    ])
    # Unpolished exact-replay contract under heavy exact + near-duplicate atlas twins
    m0 = MERIDIAN(seed=42, device="cpu", n_ivf=32, n_macro=16, n_epochs=35)
    fit_meridian_megascale(m0, X_dup, atlas_size=400, n_polish_epochs=0, chunk_size=512)
    np.testing.assert_allclose(m0.transform(X_dup), m0.embedding_, atol=1e-4, rtol=1e-4)

    # Polished contract: distinct-pair h2 avoids zero-collapse under duplicates
    m = MERIDIAN(seed=42, device="cpu", n_ivf=32, n_macro=16, n_epochs=40)
    fit_meridian_megascale(m, X_dup, atlas_size=400, n_polish_epochs=6, chunk_size=512)
    span = float(np.ptp(m.embedding_, axis=0).max())
    Y_rep = m.transform(X_dup)
    assert np.isfinite(Y_rep).all()
    rel_err = np.linalg.norm(m.embedding_ - Y_rep, axis=1) / max(span, 1e-12)
    assert float(np.median(rel_err)) < 0.02
    # Queries between distinct points stay finite and strictly scale-invariant
    X_mid = 0.5 * (X_base[:30] + X_base[1:31])
    Y_mid = m.transform(X_mid)
    assert np.isfinite(Y_mid).all()
    # Exact scale invariance of sharp placement: scaling Y_ref by 7x scales placed Y by exact 7x
    Y_ref_orig = m._Y_ref.clone()
    shift_orig = m._shift_ref.clone()
    Z_orig = m._Z_ref.clone()
    R0_orig = m._R0
    m._Y_ref = Y_ref_orig * 7.0
    m._shift_ref = shift_orig * 7.0
    m._Z_ref = Z_orig * 7.0
    m._R0 = R0_orig * 7.0
    m._dev_cache = None
    Y_mid_7x = m.transform(X_mid)
    np.testing.assert_allclose(Y_mid_7x, Y_mid * 7.0, rtol=1e-4, atol=1e-4)


def test_sharp_projection_tight_cluster_ignores_far_outlier():
    """Regression test: a distant neighbor must not mask tight-cluster spacing in sharp Weiszfeld h2."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics

    # 10 reference points: 8 tightly clustered near [50, 80] (spacing ~0.01), 2 far away near [-50, -80]
    rng = np.random.default_rng(7)
    Y_ref = np.vstack([
        np.array([[50.0, 80.0]]) + 0.005 * rng.normal(size=(8, 2)),
        np.array([[-50.0, -80.0], [-50.1, -80.1]]),
    ]).astype(np.float32)
    # Build dummy ood_state and dev_state with atlas_sharp=True
    ref_idx = torch.arange(10).unsqueeze(0).expand(10, 10)[:, :5].clone()
    ref_d = torch.full((10, 5), 0.5, dtype=torch.float32)
    ood_st = fit_ood_state(ref_idx, ref_d)
    dev_st = {
        "Y_ref": torch.from_numpy(Y_ref),
        "X_ref": None,
        "Z_ref": torch.zeros((2, 2)),
        "m_tilde": torch.ones(2),
        "sigma_ref": torch.ones(10),
        "shift_ref": torch.zeros((10, 2)),
        "patch_size": 5.0,
        "atlas_sharp": True,
    }
    # Query has 4 tight neighbors (indices 0..3) and 1 far outlier (index 8)
    q_idx = torch.tensor([[0, 1, 2, 3, 8]], dtype=torch.long)
    q_d = torch.tensor([[0.10, 0.12, 0.13, 0.14, 0.18]], dtype=torch.float32)
    out = place_queries_with_diagnostics(None, q_idx, q_d, dev_st, ood_st, 1.0, 1.0, return_diagnostics=False)
    y_q = out["Y"][0].numpy()
    assert np.linalg.norm(y_q - np.array([50.0, 80.0])) < 0.05, f"Outlier dragged query to {y_q}"


def test_partial_fit_small_batch_no_cliff():
    rng = np.random.default_rng(77)
    X = rng.normal(size=(200, 12)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=42, n_epochs=40).fit(X[:180])
    m.partial_fit(X[180:181], freeze_reference=True, n_update_epochs=10)
    m.partial_fit(X[181:184], freeze_reference=True, n_update_epochs=10)
    assert m.embedding_.shape == (184, 2)
    assert np.isfinite(m.embedding_).all()


def test_atlas_size_respected_and_frozen_partial_fit_continuous():
    """Regression: atlas_size is honored in landmark fits and in partial_fit, and frozen partial_fit relaxes across atlas_size."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(300, 12)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(atlas_size=100, n_epochs=40, device="cpu", seed=42), X, atlas_size=100)
    assert m._is_atlas is True and len(m._X_ref) == 100

    # Below vs above atlas_size must both relax the novel batch (no 9x/80x spread cliff)
    X_base = rng.normal(size=(160, 12)).astype(np.float32)
    X_nov = (rng.normal(size=(40, 12)) + 10.0).astype(np.float32)
    m_below = MERIDIAN(atlas_size=220, n_epochs=40, device="cpu", seed=42).fit(X_base)
    m_above = MERIDIAN(atlas_size=180, n_epochs=40, device="cpu", seed=42).fit(X_base)
    m_below.partial_fit(X_nov, freeze_reference=True, n_update_epochs=25, atlas_size=220)
    m_above.partial_fit(X_nov, freeze_reference=True, n_update_epochs=25, atlas_size=180)
    assert len(m_below._X_ref) == 200 and len(m_above._X_ref) == 180
    assert np.array_equal(m_below.embedding_, m_above.embedding_)                        # the bound is on the reference that is kept, not on the map


def test_cpu_multithreaded_transform_and_fit_no_sigabrt():
    """Regression: concurrent CPU transform() and fit() must not abort under Numba workqueue."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(7)
    X = rng.normal(size=(240, 10)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=20, seed=42).fit(X)
    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(lambda _: m.transform(X[:32]), range(8)))
    assert all(o.shape == (32, 2) and np.isfinite(o).all() for o in outs)


@pytest.mark.parametrize("cap", [10, 15, 16])
def test_partial_fit_frozen_shrink_atlas_updates_k_eff_for_transform_and_reload(cap, tmp_path):
    """Shrinking atlas_size below/equal to _k_eff during frozen partial_fit must update _k_eff to match routed_idx."""
    rng = np.random.default_rng(2027)
    X = rng.normal(size=(70, 10)).astype(np.float32)

    m = MERIDIAN(n_neighbors=15, n_epochs=25, seed=42, device="cpu").fit(X[:50])
    assert m._k_eff == 15
    Y0 = m.embedding_.copy()
    m.partial_fit(X[50:], freeze_reference=True, atlas_size=cap, n_update_epochs=5)
    assert len(m._X_ref) == cap
    assert np.array_equal(m.embedding_[:50], Y0)
    res = m.transform_with_diagnostics(X[:8], compute_ift=False)
    assert m.n_neighbors == 15 and m._k_eff == min(15, cap - 1)
    for key in ("Y", "novelty", "in_dist_support", "distortion_kl"):
        assert np.isfinite(res[key]).all()
    p = tmp_path / f"shrunk_{cap}.meridian"
    m.save(str(p))
    m_ld = MERIDIAN.load(str(p))
    assert m_ld._k_eff == min(15, cap - 1)
    np.testing.assert_allclose(m_ld.transform(X[:8]), res["Y"], atol=1e-5, rtol=1e-5)
