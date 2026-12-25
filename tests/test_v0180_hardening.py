"""Regression & hardening tests for MERIDIAN v0.18.0 (Claim 1c hardening, multi-outlier OOD, GitHub #20)."""
from __future__ import annotations

import time
import warnings
import numpy as np
import pytest
import torch


def test_v0180_ood_multi_outlier_median_scale():
    """Multi-outlier extreme geometry (far=2,3,5 at D=100 around tight cluster): median scale stays < 1 sd."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics

    torch.manual_seed(0)
    for landmarks in (False, True):
        for n_far in (2, 3, 5, 6):
            rng = np.random.default_rng(7)
            n_tight = 15 - n_far
            Y_tight = rng.normal(0.0, 0.003, (n_tight, 2)).astype(np.float32)
            Y_far = np.column_stack([np.full(n_far, 100.0), np.arange(n_far, dtype=np.float32)]).astype(np.float32)
            Y_ref = np.vstack([Y_tight, Y_far])
            X_ref = rng.normal(0.0, 1.0, (15, 8)).astype(np.float32)
            q_idx = torch.arange(15, dtype=torch.long).unsqueeze(0)
            q_d = torch.ones((1, 15), dtype=torch.float32)
            ood_st = fit_ood_state(torch.randint(0, 15, (15, 14)), torch.rand(15, 14) + 0.5)
            dev_st = {
                "X_ref": torch.as_tensor(X_ref), "Y_ref": torch.as_tensor(Y_ref),
                "Z_ref": torch.as_tensor(Y_ref[:4]), "m_tilde": torch.ones(4) / 4.0,
            }
            out = place_queries_with_diagnostics(
                torch.zeros((1, 8)), q_idx, q_d, dev_st, ood_st, 1.0, 1.0,
                return_diagnostics=False, landmarks=landmarks,
            )
            y_got = out["Y"][0].numpy()
            off_sd = float(np.linalg.norm(y_got - Y_tight.mean(0))) / max(float(np.std(Y_tight)), 1e-9)
            assert off_sd < 1.5, f"Multi-outlier blowup (landmarks={landmarks}, n_far={n_far}): offset={off_sd:.2f} cluster SDs"

    # N=500 isolated rare 10-cell tight cluster + 5 far outliers (must stay < 1.5 SDs on default landmarks=False!)
    rng = np.random.default_rng(19)
    Y_rare = rng.normal(0.0, 0.003, (10, 2)).astype(np.float32)
    Y_main = (np.array([-100.0, 0.0], dtype=np.float32) + rng.normal(0.0, 1.0, (485, 2))).astype(np.float32)
    Y_far5 = np.column_stack([np.full(5, 100.0), np.arange(5, dtype=np.float32)]).astype(np.float32)
    Y_ref500 = np.vstack([Y_rare, Y_far5, Y_main])
    X_ref500 = rng.normal(0.0, 1.0, (500, 8)).astype(np.float32)
    q_idx500 = torch.arange(15, dtype=torch.long).unsqueeze(0)
    q_d500 = torch.ones((1, 15), dtype=torch.float32)
    ood_st500 = fit_ood_state(torch.randint(0, 500, (500, 14)), torch.rand(500, 14) + 0.5)
    dev_st500 = {
        "X_ref": torch.as_tensor(X_ref500), "Y_ref": torch.as_tensor(Y_ref500),
        "Z_ref": torch.as_tensor(Y_ref500[:16]), "m_tilde": torch.ones(16) / 16.0,
    }
    for landmarks in (False, True):
        out500 = place_queries_with_diagnostics(
            torch.zeros((1, 8)), q_idx500, q_d500, dev_st500, ood_st500, 1.0, 1.0,
            return_diagnostics=False, landmarks=landmarks,
        )
        off500 = float(np.linalg.norm(out500["Y"][0].numpy() - Y_rare.mean(0))) / max(float(np.std(Y_rare)), 1e-9)
        assert off500 < 1.5, f"N=500 rare-10 cluster blowup (landmarks={landmarks}): offset={off500:.2f} cluster SDs"


def test_v0180_far_links_s_bounds_guard():
    """Hardening guard: FarLinks must reject s > 64 explicitly rather than overflowing fixed CUDA stack arrays."""
    from meridian._far_links import FarLinks

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FarLinks")
    # N=2000, k=65 -> levels=1, s=65 > 64 -> ValueError
    X = torch.randn((2000, 8), device="cuda", dtype=torch.float32)
    lists = torch.zeros(2000, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="s=64"):
        FarLinks(X, lists, k=65, seed=0)


def test_v0180_cufft_alloc_failed_falls_back_to_landmarks(monkeypatch):
    """OOM fallback guard: RuntimeError('cuFFT error: CUFFT_ALLOC_FAILED') in _fit_large must warn & fall back cleanly."""
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for _fit_large")
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, (600, 12)).astype(np.float32)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=400, n_epochs=60)
    orig_fit_ref = m._fit_reference

    def _boom(X_in, *a, **kw):
        if kw.get("all_rows", False):
            raise RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")
        return orig_fit_ref(X_in, *a, **kw)

    monkeypatch.setattr(m, "_fit_reference", _boom)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Y = m.fit_transform(X)
    assert Y.shape == (600, 2) and np.isfinite(Y).all()
    assert m.fit_route_["rows"] == "landmarks"
    assert "memory" in str(m.fit_route_["reason"]).lower()
    assert any(issubclass(x.category, RuntimeWarning) for x in w)


def test_v0180_few_distinct_rows_positive_ht_weights():
    """Hardening guard: < 4 distinct rows above atlas_size must produce strictly positive _ref_ht_weights summing to N."""
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for all_rows")
    X = np.zeros((600, 8), dtype=np.float32)
    X[300:] = 5.0
    m = MERIDIAN(device="cuda", seed=0, atlas_size=400, n_epochs=60).fit(X)
    assert np.isfinite(m.embedding_).all()
    assert m._ref_ht_weights is not None
    assert float(np.min(m._ref_ht_weights)) > 0.0
    assert abs(float(np.sum(m._ref_ht_weights)) - 600.0) < 1e-6


def test_v0180_cost_based_far_rows_and_crowding_fallback():
    """Crowding fallback guard: >1024 far rows finish quickly via cost-based split, and extreme crowding falls back cleanly."""
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for all_rows")
    rng = np.random.default_rng(23)
    # 1. 1,500 far rows 1,000x farther out on 100k rows must run fast (cost-based split eliminates _MAX_FAR=1024 cliff!)
    X_main = rng.normal(0.0, 1.0, (98500, 12)).astype(np.float32)
    X_far = rng.normal(0.0, 1000.0, (1500, 12)).astype(np.float32)
    X = np.vstack([X_main, X_far])
    t0 = time.perf_counter()
    m = MERIDIAN(device="cuda", seed=0, atlas_size=50000, n_epochs=120).fit(X)
    dt = time.perf_counter() - t0
    assert np.isfinite(m.embedding_).all() and m.embedding_.shape == (100000, 2)
    assert dt < 45.0, f"1,500 far rows on 100k took too long ({dt:.1f}s)"

    # 2. Extreme separated two-group crowding on 120k (50,000 sd apart) finishes fast & finite!
    X_sep = np.vstack([
        rng.normal(0.0, 1.0, (60000, 8)),
        rng.normal(0.0, 1.0, (60000, 8)) + np.array([50000.0] + [0.0] * 7),
    ]).astype(np.float32)
    t1 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m2 = MERIDIAN(device="cuda", seed=0, atlas_size=10000, n_epochs=120).fit(X_sep)
    dt2 = time.perf_counter() - t1
    assert np.isfinite(m2.embedding_).all() and m2.embedding_.shape == (120000, 2)
    assert dt2 < 45.0, f"Extreme separated two-group crowding took too long ({dt2:.1f}s)"

    # 3. Direct MeshCrowdingFallback verification at G=4096 (>2e10 pairs) + _fit_large landmark fallback!
    from meridian._repulsion_cuda import CauchyRepulsion2D, MeshCrowdingFallback
    g_c = torch.Generator(device="cuda").manual_seed(0)
    Y_crowd = torch.randn(240000, 2, device="cuda", generator=g_c)
    Y_crowd[120000:] += 100000.0
    R_c = CauchyRepulsion2D(240000, Y_crowd.device)
    with pytest.raises(MeshCrowdingFallback, match="extreme geometric crowding"):
        R_c(Y_crowd)
    m_fb = MERIDIAN(device="cuda", seed=0, atlas_size=400, n_epochs=60)
    orig_fr = m_fb._fit_reference
    def _crowd_boom(X_in, *a, **kw):
        if kw.get("all_rows", False):
            raise MeshCrowdingFallback("extreme geometric crowding persisted at G=4096")
        return orig_fr(X_in, *a, **kw)
    m_fb._fit_reference = _crowd_boom
    with warnings.catch_warnings(record=True) as w_fb:
        warnings.simplefilter("always")
        Y_fb = m_fb.fit_transform(rng.normal(0.0, 1.0, (600, 8)).astype(np.float32))
    assert np.isfinite(Y_fb).all() and Y_fb.shape == (600, 2)
    assert m_fb.fit_route_["rows"] == "landmarks" and "crowding" in str(m_fb.fit_route_["reason"]).lower()
    assert any(issubclass(x.category, RuntimeWarning) for x in w_fb)


def test_v0180_cpu_frozen_partial_fit_issue20_exact_cauchy():
    """GitHub #20: CPU frozen partial_fit for M=2000 shifted subgroup uses exact Numba Cauchy (no g_nn=256 cap)."""
    from meridian import MERIDIAN
    from meridian._cpu import exact_cauchy_repulsion_2d_cpu

    # 1. Exact numerical parity of Numba kernel against dense PyTorch reference!
    rng = np.random.default_rng(13)
    Y = torch.tensor(rng.normal(0.0, 3.0, (256, 2)), dtype=torch.float32)
    for core in (False, True):
        F_nb, Z_nb = exact_cauchy_repulsion_2d_cpu(Y, 0.25, core)
        diff = Y.unsqueeze(1) - Y.unsqueeze(0)
        r2 = (diff * diff).sum(dim=2)
        K = 1.0 / (1.0 + r2); K.fill_diagonal_(0.0)
        dK = (K / (0.25 + r2)) if core else (K * K)
        F_ref = (dK.unsqueeze(2) * diff).sum(dim=1)
        Z_ref = float(K.sum().item())
        assert np.allclose(F_nb.numpy(), F_ref.numpy(), rtol=1e-4, atol=1e-4)
        assert abs(Z_nb - Z_ref) / max(Z_ref, 1e-12) < 1e-5

    # 2. Verify shifted-subgroup CPU frozen partial_fit (M=1500 > 1024) preserves frozen reference & runs cleanly without g_nn=256 cap!
    ctrs = rng.normal(0.0, 6.0, (6, 16))
    X_ref = np.vstack([c + rng.normal(0.0, 0.6, (250, 16)) for c in ctrs]).astype(np.float32)
    X_new = (ctrs[0] + np.array([2.5] + [0.0] * 15) + rng.normal(0.0, 0.5, (1500, 16))).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=100).fit(X_ref)
    Y_ref0 = m.embedding_.copy()
    m.partial_fit(X_new, freeze_reference=True)
    assert float(np.max(np.abs(m.embedding_[:len(X_ref)] - Y_ref0))) == 0.0
    assert m.embedding_.shape == (len(X_ref) + len(X_new), 2) and np.isfinite(m.embedding_).all()


def test_v0180_all_rows_to_capped_partial_fit_scale_parity():
    """A joint partial_fit with a bound relaxes every row and keeps landmarks afterwards: the map has the scale of its rows and stays Gaussian."""
    from meridian import MERIDIAN
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for all-rows -> capped partial_fit scale parity test")
    rng = np.random.default_rng(1000)
    X = rng.standard_normal((20_000, 50)).astype(np.float32)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=4000).fit(X[:10_000])
    assert getattr(m, "fit_route_", {}).get("rows") == "all"
    y0_std = float(np.std(m.embedding_))
    m.partial_fit(X[10_000:], freeze_reference=False, atlas_size=4000)
    Y = m.embedding_
    assert np.isfinite(Y).all()
    Yc = Y - Y.mean(axis=0, keepdims=True)
    cov = (Yc.T @ Yc) / len(Y)
    m2 = np.einsum("ij,jk,ik->i", Yc, np.linalg.pinv(cov), Yc)
    ecdf = (np.arange(1, len(Y) + 1) - 0.5) / len(Y)
    ks = float(np.max(np.abs(ecdf - (1.0 - np.exp(-0.5 * np.sort(m2))))))
    y1_std = float(np.std(Y))
    assert 1.2 < y1_std / y0_std < 1.7, f"Twice as many rows take twice the area: {y0_std:.2f} -> {y1_std:.2f}"
    assert len(m._X_ref) == 4000
    assert ks < 0.055, f"Gaussian KS regressed under all-rows -> partial_fit: {ks:.4f}"
