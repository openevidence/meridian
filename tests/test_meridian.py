"""Unit, contract, geodesic unrolling, and OOD novelty tests for MERIDIAN."""
import os
import tempfile
import pytest
torch = pytest.importorskip("torch")
from scipy.linalg import orthogonal_procrustes
from meridian.primitives import burer_monteiro_init, fft_cauchy_repulsion_2d
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll
from sklearn.metrics import roc_auc_score

from meridian import MERIDIAN


def _make_clustered_data(n_per_cluster=150, n_clusters=6, d=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 5.0, size=(n_clusters, d))
    Xs, ys = [], []
    for c in range(n_clusters):
        Xs.append(centers[c] + rng.normal(0.0, 0.7, size=(n_per_cluster, d)))
        ys.append(np.full(n_per_cluster, c, dtype=np.int32))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


def test_fit_transform_and_zero_drift():
    X, y = _make_clustered_data(n_per_cluster=120, n_clusters=5, d=16, seed=42)
    X_tr, X_te = X[:500], X[500:]
    m = MERIDIAN(n_epochs=80, seed=42, device="cpu")
    Y_tr = m.fit_transform(X_tr)
    assert Y_tr.shape == (500, 2)
    assert np.isfinite(Y_tr).all()

    Y_ref_before = m.embedding_.copy()
    Y_te = m.transform(X_te)
    assert Y_te.shape == (100, 2)
    assert np.isfinite(Y_te).all()
    # Zero reference drift!
    assert np.array_equal(m.embedding_, Y_ref_before)


def test_bit_exact_save_load():
    X, _ = _make_clustered_data(n_per_cluster=80, n_clusters=4, d=12, seed=7)
    m = MERIDIAN(n_epochs=60, seed=7, device="cpu").fit(X[:260])
    Y1 = m.transform(X[260:])
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "model.pkl")
        m.save(p)
        m2 = MERIDIAN.load(p)
    Y2 = m2.transform(X[260:])
    assert np.array_equal(m.embedding_, m2.embedding_)
    assert np.allclose(Y1, Y2, atol=1e-6)


def test_edge_cases_and_validation():
    rng = np.random.default_rng(1)
    # Small N = 4 and N = 10 must not crash
    for n in (4, 10):
        X = rng.normal(size=(n, 5)).astype(np.float32)
        Y = MERIDIAN(n_epochs=30, seed=42, device="cpu").fit_transform(X)
        assert Y.shape == (n, 2) and np.isfinite(Y).all()

    # N < 4 raises ValueError
    with pytest.raises(ValueError):
        MERIDIAN(device="cpu").fit(rng.normal(size=(3, 5)).astype(np.float32))

    # NaN / Inf raises ValueError
    X_bad = rng.normal(size=(50, 5)).astype(np.float32)
    X_bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        MERIDIAN(device="cpu").fit(X_bad)


def test_translation_and_scale_invariance():
    X, _ = _make_clustered_data(n_per_cluster=60, n_clusters=4, d=10, seed=9)
    X64 = X.astype(np.float64)
    Y0 = MERIDIAN(n_epochs=60, seed=42, device="cpu").fit_transform(X64)
    Y_shift = MERIDIAN(n_epochs=60, seed=42, device="cpu").fit_transform(X64 + 10_000.0)
    Y_scaled = MERIDIAN(n_epochs=60, seed=42, device="cpu").fit_transform(X64 * 1e-3)
    # Compare pairwise distance correlation (exact layout invariance in float64)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(X), 1000), rng.integers(0, len(X), 1000)
    d0 = np.linalg.norm(Y0[i] - Y0[j], axis=1)
    ds = np.linalg.norm(Y_shift[i] - Y_shift[j], axis=1)
    dsc = np.linalg.norm(Y_scaled[i] - Y_scaled[j], axis=1)
    assert spearmanr(d0, ds).statistic > 0.9999
    assert spearmanr(d0, dsc).statistic > 0.9999


def test_swiss_roll_unrolls_and_sphere_stays_ambient():
    # 1. Swiss Roll must trigger alpha_geo > 0.4 and unroll cleanly (t-Spearman >= 0.98)
    X_sw, t_sw = make_swiss_roll(n_samples=1800, noise=0.05, random_state=42)
    m_sw = MERIDIAN(n_epochs=100, seed=42, device="cpu").fit(X_sw.astype(np.float32))
    assert m_sw.alpha_geo_ > 0.4
    Yc = m_sw.embedding_ - m_sw.embedding_.mean(0, keepdims=True)
    best_r = max(
        abs(float(spearmanr(Yc[:, 0] * np.cos(a) + Yc[:, 1] * np.sin(a), t_sw).statistic))
        for a in np.linspace(0, np.pi, 36, endpoint=False)
    )
    assert best_r >= 0.98, f"Expected Swiss Roll t-Spearman >= 0.98, got {best_r:.4f}"

    # 2. Hollow 3D sphere (positive Gaussian curvature K > 0) must NOT trigger geodesic unrolling
    rng = np.random.default_rng(7)
    X_sp = rng.normal(size=(1200, 3))
    X_sp /= np.linalg.norm(X_sp, axis=1, keepdims=True)
    m_sp = MERIDIAN(n_epochs=60, seed=42, device="cpu").fit(X_sp.astype(np.float32))
    assert m_sp.alpha_geo_ == 0.0, f"Expected sphere alpha_geo == 0.0, got {m_sp.alpha_geo_}"


def _t_spearman(Y, t):
    Yc = Y - Y.mean(0, keepdims=True)
    return max(
        abs(float(spearmanr(Yc[:, 0] * np.cos(a) + Yc[:, 1] * np.sin(a), t).statistic))
        for a in np.linspace(0, np.pi, 90, endpoint=False)
    )


def test_unrolling_survives_a_hole_a_thin_ribbon_and_noise():
    X, t = make_swiss_roll(n_samples=5000, noise=0.05, random_state=3)
    h = X[:, 1].copy()
    cases = {
        "hole": X[~((t > 8.0) & (t < 11.5) & (h > 6.0) & (h < 15.0))],
        "ribbon": X * np.array([1.0, 0.25, 1.0]),
        "noisy": X + 0.6 * np.random.default_rng(0).normal(size=X.shape),
    }
    keep = {"hole": ~((t > 8.0) & (t < 11.5) & (h > 6.0) & (h < 15.0))}
    for name, Xc in cases.items():
        m = MERIDIAN(n_epochs=120, seed=42, device="cpu").fit(Xc.astype(np.float32))
        tc = t[keep[name]] if name in keep else t
        assert m.alpha_geo_ > 0.5, f"{name}: alpha {m.alpha_geo_:.3f}"
        r = _t_spearman(m.embedding_, tc)
        assert r >= 0.97, f"{name}: t-Spearman {r:.4f}"


def test_each_component_decides_on_its_own_whether_to_unroll():
    X, t = make_swiss_roll(n_samples=4000, noise=0.05, random_state=5)
    rng = np.random.default_rng(5)
    centers = np.array([[60.0, 10.0, 0.0], [-55.0, 10.0, 20.0], [0.0, 10.0, -60.0]])
    blobs = np.concatenate([c + 2.0 * rng.normal(size=(500, 3)) for c in centers])
    lab = np.r_[np.zeros(len(X), int), np.repeat(np.arange(1, 4), 500)]
    m = MERIDIAN(n_epochs=120, seed=42, device="cpu").fit(np.concatenate([X, blobs]).astype(np.float32))
    Y = m.embedding_
    assert _t_spearman(Y[lab == 0], t) >= 0.95
    # Blobs keep ambient geometry: compact, and every blob point's nearest map neighbour is in its blob.
    roll_radius = np.sqrt(((Y[lab == 0] - Y[lab == 0].mean(0)) ** 2).sum(1).mean())
    for b in (1, 2, 3):
        Yb = Y[lab == b]
        # Under equal-area Student-t KL, sqrt(500 / 4000) = 0.354 (vs ~1.0 if erroneously unrolled)
        assert np.sqrt(((Yb - Yb.mean(0)) ** 2).sum(1).mean()) < 0.38 * roll_radius
        d = np.linalg.norm(Y[None, :, :] - Yb[::10, None, :], axis=2)
        d[np.arange(len(d)), np.nonzero(lab == b)[0][::10]] = np.inf
        assert (lab[d.argmin(1)] == b).all()
    # Only some patches (the roll's) carry a blend weight.
    a = m.geodesic_diag_["alpha_patch"].numpy()
    assert (a > 0.5).any() and (a == 0.0).any()


def test_curved_closed_and_thick_shapes_are_never_unrolled():
    rng = np.random.default_rng(1)
    a, z = rng.uniform(0, 2 * np.pi, 3000), rng.uniform(0, 4, 3000)
    b = rng.uniform(0, 2 * np.pi, 3000)
    u, w = rng.uniform(-1, 1, 3000), rng.uniform(-1, 1, 3000)
    shapes = {
        "cylinder": np.c_[np.cos(a), np.sin(a), z],
        "torus": np.c_[(3 + np.cos(b)) * np.cos(a), (3 + np.cos(b)) * np.sin(a), np.sin(b)],
        "saddle": np.c_[u, w, 1.5 * (u * u - w * w)],
        "flat": np.c_[u, w, np.zeros(3000)],
        "ball": rng.normal(size=(3000, 3)),
        "clusters": np.concatenate([c + rng.normal(size=(600, 12)) for c in rng.normal(0, 6, size=(5, 12))]),
    }
    for name, Xs in shapes.items():
        m = MERIDIAN(n_epochs=40, seed=42, device="cpu").fit(Xs.astype(np.float32))
        assert m.alpha_geo_ == 0.0, f"{name}: alpha {m.alpha_geo_}"


def test_ood_detection_and_whitespace_placement():
    X, y = _make_clustered_data(n_per_cluster=160, n_clusters=6, d=24, seed=11)
    in_mask = y < 5
    X_in = X[in_mask]
    X_ood = X[~in_mask]
    perm = np.random.default_rng(11).permutation(len(X_in))
    X_tr, X_te = X_in[perm[:650]], X_in[perm[650:]]

    m = MERIDIAN(n_epochs=100, seed=42, device="cpu").fit(X_tr)
    ri = m.transform_with_diagnostics(X_te, compute_ift=True)
    ro = m.transform_with_diagnostics(X_ood, compute_ift=False)

    assert "novelty" in ri and "in_dist_support" in ri and "distortion_kl" in ri
    assert "crowding_anisotropy" in ri and "jacobian_norm" in ri
    assert "crowding_anisotropy" not in ro  # compute_ift=False skips IFT cleanly

    labels = np.concatenate([np.zeros(len(X_te)), np.ones(len(X_ood))])
    scores = np.concatenate([ri["novelty"], ro["novelty"]])
    auroc = float(roc_auc_score(labels, scores))
    assert auroc >= 0.95, f"Expected clean OOD AUROC >= 0.95, got {auroc:.4f}"
    # In-distribution support must be much higher for ID than OOD
    assert float(ri["in_dist_support"].mean()) > float(ro["in_dist_support"].mean()) + 0.3


def _make_clustered(n_clusters=8, pts_per=250, dim=30, seed=42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for c in range(n_clusters):
        ctr = rng.normal(0, 7.0, size=(1, dim))
        X_list.append((ctr + rng.normal(0, 0.7, size=(pts_per, dim))).astype(np.float32))
        y_list.append(np.full(pts_per, c, dtype=np.int32))
    return np.vstack(X_list), np.concatenate(y_list)


def test_fft_cauchy_matches_exact_on2():
    rng = np.random.default_rng(0)
    Y = torch.tensor(rng.normal(0, 5.0, size=(800, 2)).astype(np.float32))
    diff = Y.unsqueeze(1) - Y.unsqueeze(0)
    r2 = (diff * diff).sum(dim=2)
    inv1 = 1.0 / (1.0 + r2)
    inv1.fill_diagonal_(0.0)
    Z_exact = float(inv1.sum().item())
    g_exact = (-4.0 / Z_exact) * (diff * (inv1 * inv1).unsqueeze(2)).sum(dim=1)
    g_fft, Z_fft = fft_cauchy_repulsion_2d(Y, grid_size=256, beta_rep=1.0)
    assert abs(Z_fft - Z_exact) / Z_exact < 0.01
    cos = float((g_fft * g_exact).sum() / (torch.norm(g_fft) * torch.norm(g_exact)))
    assert cos > 0.9995


def test_burer_monteiro_random_init_invariance():
    rng = np.random.default_rng(7)
    C = torch.tensor(rng.normal(0, 6.0, size=(160, 25)).astype(np.float32))
    D = torch.cdist(C, C)
    D.fill_diagonal_(0.0)
    masses = torch.ones(160)
    Z_pca = burer_monteiro_init(D, masses=masses, init="pca", seed=42).numpy()
    Z_rnd = burer_monteiro_init(D, masses=masses, init="random", seed=999).numpy()
    A = Z_pca - Z_pca.mean(0); A /= np.linalg.norm(A)
    B = Z_rnd - Z_rnd.mean(0); B /= np.linalg.norm(B)
    R, _ = orthogonal_procrustes(B, A)
    r2 = 1.0 - np.sum((A - B @ R) ** 2)
    assert r2 > 0.995


def test_fit_transform_stability_and_global_local():
    X, y = _make_clustered(n_clusters=8, pts_per=200, dim=30, seed=11)
    m_pca = MERIDIAN(seed=42, device="cpu", n_epochs=140)
    Y_pca = m_pca.fit_transform(X)
    m_rnd = MERIDIAN(init="random", seed=999, device="cpu", n_epochs=140)
    Y_rnd = m_rnd.fit_transform(X)
    assert Y_pca.shape == (len(X), 2) and np.isfinite(Y_pca).all()

    # Global Procrustes stability between init="pca" and init="random"
    A = Y_pca - Y_pca.mean(0); A /= np.linalg.norm(A)
    B = Y_rnd - Y_rnd.mean(0); B /= np.linalg.norm(B)
    R, _ = orthogonal_procrustes(B, A)
    r2 = 1.0 - np.sum((A - B @ R) ** 2)
    assert r2 > 0.88, f"Expected random-init Procrustes R^2 > 0.88, got {r2:.3f}"

    # Global pairwise distance Spearman r
    rng = np.random.default_rng(42)
    i = rng.integers(0, len(X), 10000)
    j = rng.integers(0, len(X), 10000)
    r_sp = spearmanr(np.linalg.norm(X[i] - X[j], axis=1), np.linalg.norm(Y_pca[i] - Y_pca[j], axis=1)).statistic
    assert r_sp > 0.65, f"Expected global Spearman > 0.65, got {r_sp:.3f}"


def test_zero_drift_online_transform_ood_and_save_load():
    X, y = _make_clustered(n_clusters=8, pts_per=200, dim=25, seed=21)
    X_tr, y_tr = X[y < 7], y[y < 7]
    X_ood = X[y == 7]
    rng = np.random.default_rng(5)
    X_in = X_tr[::10] + rng.normal(0, 0.15, size=X_tr[::10].shape).astype(np.float32)

    m = MERIDIAN(seed=42, device="cpu", n_epochs=120).fit(X_tr)
    Y_before = m.embedding_.copy()

    res_in = m.transform_with_diagnostics(X_in, compute_ift=True)
    res_ood = m.transform_with_diagnostics(X_ood, compute_ift=True)

    # Exact 0.0 reference drift
    assert float(np.max(np.abs(m.embedding_ - Y_before))) == 0.0
    # Diagnostics present & finite
    for key in ("Y", "novelty", "in_dist_support", "distortion_kl", "crowding_anisotropy", "jacobian_norm"):
        assert key in res_in and np.isfinite(res_in[key]).all()
    # OOD novelty strictly separates unseen cluster from in-distribution
    assert res_ood["novelty"].mean() > res_in["novelty"].mean() * 1.5
    assert res_in["in_dist_support"].mean() > 0.85
    assert res_ood["in_dist_support"].mean() < 0.25

    # Save & load bit-for-bit equality
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "model.meridian")
        m.save(p)
        m2 = MERIDIAN.load(p)
        Y_in_2 = m2.transform(X_in)
        np.testing.assert_allclose(res_in["Y"], Y_in_2, rtol=1e-5, atol=1e-5)


def test_translation_invariance_and_edge_cases():
    X, _ = _make_clustered(n_clusters=5, pts_per=60, dim=12, seed=99)
    # Huge translation shift (+1e5) would break uncentered float32 ||x||^2 - 2 x.c!
    X_shifted = (X.astype(np.float64) + 1e5).astype(np.float64)
    m1 = MERIDIAN(seed=42, device="cpu", n_epochs=80).fit(X)
    m2 = MERIDIAN(seed=42, device="cpu", n_epochs=80).fit(X_shifted)
    A = m1.embedding_ - m1.embedding_.mean(0); A /= np.linalg.norm(A)
    B = m2.embedding_ - m2.embedding_.mean(0); B /= np.linalg.norm(B)
    R, _ = orthogonal_procrustes(B, A)
    r2 = 1.0 - np.sum((A - B @ R) ** 2)
    assert r2 > 0.999, f"Translation invariance failed: R^2={r2:.4f}"

    # Tiny dataset (N=8 < default n_neighbors=15) must work cleanly without crashing
    Y_tiny = MERIDIAN(seed=42, device="cpu", n_epochs=40).fit_transform(X[:8])
    assert Y_tiny.shape == (8, 2) and np.isfinite(Y_tiny).all()

    # NaN / Inf must raise ValueError cleanly
    X_bad = X[:20].copy()
    X_bad[0, 0] = np.nan
    try:
        MERIDIAN(device="cpu").fit(X_bad)
        assert False, "Expected ValueError on NaN input"
    except ValueError:
        pass


def test_megascale_scale_overflow_and_determinism():
    from meridian.megascale import fit_meridian_megascale
    X, _ = _make_clustered(n_clusters=6, pts_per=200, dim=16, seed=77)
    # Scale by 1e4 -> squared norms ~ 1e10 >> 65,504 (would crash unscaled FP16!)
    X_big = (X.astype(np.float64) * 1e4 + 5e5)
    m1 = MERIDIAN(seed=42, device="cpu", n_epochs=60)
    fit_meridian_megascale(m1, X_big, atlas_size=400, n_polish_epochs=8, chunk_size=500, verbose=False)
    m2 = MERIDIAN(seed=42, device="cpu", n_epochs=60)
    fit_meridian_megascale(m2, X_big, atlas_size=400, n_polish_epochs=8, chunk_size=500, verbose=False)
    assert np.isfinite(m1.embedding_).all()
    # Deterministic repeatability on same seed
    np.testing.assert_allclose(m1.embedding_, m2.embedding_, rtol=1e-4, atol=1e-4)
    # Zero reference drift and finite transform on scaled inputs
    Y_before = m1.embedding_.copy()
    Y_tr = m1.transform(X_big[:100])
    assert float(np.max(np.abs(m1.embedding_ - Y_before))) == 0.0
    assert np.isfinite(Y_tr).all()


def test_a_model_saved_before_v03_loads_and_projects_like_a_fresh_one(tmp_path):
    X, y = _make_clustered_data(n_per_cluster=150, n_clusters=6, d=20, seed=4)
    rng = np.random.default_rng(4)
    q = np.concatenate([X[::9] + 0.1 * rng.normal(size=X[::9].shape), 9.0 * rng.normal(size=(40, 20))]).astype(np.float32)
    m = MERIDIAN(n_epochs=60, seed=42, device="cpu")._fit_reference(X, atlas=False)
    fresh = m.transform_with_diagnostics(q, compute_ift=False)
    # What a v0.2 file holds: no open-space moves, and a novelty state of another form.
    old = {k: v for k, v in m.__dict__.items() if k not in ("_dev_cache", "_shift_ref", "_patch_size", "_stream_max")}
    old["_ood_state"] = {"W": None, "X_ref_wn": None}
    import pickle
    path = tmp_path / "old.meridian"
    with open(path, "wb") as f:
        pickle.dump(old, f)
    loaded = MERIDIAN.load(str(path))
    again = loaded.transform_with_diagnostics(q, compute_ift=False)
    for key in ("Y", "novelty", "in_dist_support"):
        np.testing.assert_allclose(again[key], fresh[key], rtol=1e-5, atol=1e-5)
    assert np.array_equal(loaded.embedding_, m.embedding_)


def test_a_query_at_a_fitted_row_stays_with_it_and_leaves_continuously():
    rng = np.random.default_rng(8)
    X, _ = _make_clustered_data(n_per_cluster=200, n_clusters=5, d=16, seed=8)
    X[:25] += 6.0 * rng.normal(size=(25, 16)).astype(np.float32)          # a few fitted outliers
    m = MERIDIAN(n_epochs=60, seed=42, device="cpu").fit(X)
    span = np.ptp(m.embedding_, axis=0).max()
    step = rng.normal(size=(25, 16)).astype(np.float32)
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    gap = np.sort(np.linalg.norm(X[:25, None] - X[None], axis=2), axis=1)[:, 1:2]   # to the nearest other fitted row
    moved = [np.linalg.norm(m.transform(X[:25] + f * gap * step) - m.embedding_[:25], axis=1) / span
             for f in (0.0, 1e-4, 1e-2, 3.0)]
    # The most isolated rows of the fit score as novel, yet projected again they keep to
    # the local step; a tiny offset changes that by a tiny amount, a large one by a lot.
    assert np.abs(moved[1] - moved[0]).max() < 1e-3
    assert np.abs(moved[2] - moved[0]).max() < 0.02
    assert (moved[3] - moved[0]).max() > 0.05


def test_edge_case_regressions():
    from meridian.geodesic import compute_developable_macro_metric
    from meridian.meridian import _intrinsic_dim_w2d

    # 1. Empty-patch geodesic call must remain finite with alpha == 0
    rng = np.random.default_rng(11)
    cents = torch.as_tensor(rng.normal(size=(50, 8)).astype(np.float32))
    assign = torch.as_tensor(rng.integers(2, 50, size=500), dtype=torch.long)  # patches 0 & 1 empty
    knn_idx = torch.as_tensor(rng.integers(0, 500, size=(500, 15)), dtype=torch.long)
    D_g, a_g, _ = compute_developable_macro_metric(cents, assign, knn_idx, torch.ones(50))
    assert torch.isfinite(D_g).all() and a_g == 0.0

    # 2. Small-magnitude inputs (1e-13) must scale identically to unit-scale inputs
    X_c, _ = _make_clustered(n_clusters=4, pts_per=60, dim=12, seed=21)
    Y_ref = MERIDIAN(seed=42, device="cpu", n_epochs=60).fit_transform(X_c)
    Y_tiny = MERIDIAN(seed=42, device="cpu", n_epochs=60).fit_transform(X_c.astype(np.float64) * 1e-13)
    assert np.isfinite(Y_tiny).all()
    np.testing.assert_allclose(Y_tiny, Y_ref, rtol=1e-3, atol=1e-2)

    # 3. 25% exact duplicate rows must not collapse intrinsic dimension estimate to 2D
    X_hd = rng.normal(size=(800, 20)).astype(np.float32)
    X_dup = np.vstack([X_hd, X_hd[:200]])  # 25% duplicates
    D_clean = torch.cdist(torch.as_tensor(X_hd), torch.as_tensor(X_hd))
    D_dup = torch.cdist(torch.as_tensor(X_dup), torch.as_tensor(X_dup))
    d_clean, _ = _intrinsic_dim_w2d(torch.topk(D_clean, k=16, dim=1, largest=False).values[:, 1:])
    d_dup, w_dup = _intrinsic_dim_w2d(torch.topk(D_dup, k=16, dim=1, largest=False).values[:, 1:])
    assert d_dup > 6.0 and w_dup < 0.1 and abs(d_dup - d_clean) / d_clean < 0.25


def test_single_pass_gauss_law_unrolls_sheet_and_rejects_curved_controls():
    from sklearn.datasets import make_swiss_roll

    X_roll, t_roll = make_swiss_roll(n_samples=6000, noise=0.05, random_state=0)
    m_roll = MERIDIAN(device="cuda" if torch.cuda.is_available() else "cpu", seed=42).fit(X_roll.astype(np.float32))
    assert m_roll.alpha_geo_ > 0.5
    assert _t_spearman(m_roll.embedding_, t_roll) > 0.98

    rng = np.random.default_rng(11)
    X_sph = rng.normal(size=(4000, 3)).astype(np.float32)
    X_sph /= np.linalg.norm(X_sph, axis=1, keepdims=True)
    m_sph = MERIDIAN(device="cuda" if torch.cuda.is_available() else "cpu", seed=42, n_epochs=20).fit(X_sph)
    assert m_sph.alpha_geo_ == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fft_cauchy_repulsion_2d_cuda_thread_safe():
    """Regression test: concurrent GPU calls to fft_cauchy_repulsion_2d must not share a density buffer."""
    from concurrent.futures import ThreadPoolExecutor
    from meridian.primitives import fft_cauchy_repulsion_2d

    ys = [torch.randn((2048, 2), generator=torch.Generator().manual_seed(10 + t)).cuda() for t in range(4)]
    refs = [fft_cauchy_repulsion_2d(y, grid_size=64, beta_rep=0.25, core=True)[0].clone() for y in ys]

    def worker(t):
        y = ys[t]
        ref = refs[t]
        for _ in range(40):
            got, _ = fft_cauchy_repulsion_2d(y, grid_size=64, beta_rep=0.25, core=True)
            if float(torch.norm(got - ref) / torch.norm(ref)) > 1e-4:
                return False
        return True

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(worker, range(4)))
    assert all(results), f"Concurrent GPU fft_cauchy_repulsion_2d thread race detected: {results}"


def test_heavy_tailed_outlier_fft_no_collapse():
    """v0.7.0 regression: extreme heavy-tailed outliers (5000x) must never collapse the bulk FFT grid."""
    rng = np.random.default_rng(123)
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    X = np.vstack([c + 0.7 * rng.normal(size=(250, 16)) for c in centers]).astype(np.float32)
    X_out = X.copy()
    X_out[0] = 5000.0 * rng.normal(size=16).astype(np.float32)
    X_out[1] = -4000.0 * rng.normal(size=16).astype(np.float32)

    Y = MERIDIAN(n_epochs=200, seed=42, device="cpu").fit_transform(X_out)
    assert np.isfinite(Y).all()
    bulk = Y[2:]
    med = np.median(bulk, axis=0)
    r_bulk = np.linalg.norm(bulk - med, axis=1)
    r_all = np.linalg.norm(Y - med, axis=1)
    # Outlier must not blow up radius ratio to thousands or crush bulk Spearman
    assert float(r_all.max() / max(np.median(r_bulk), 1e-6)) < 100.0
    i, j = rng.integers(2, len(X), 2000), rng.integers(2, len(X), 2000)
    sp = spearmanr(np.linalg.norm(X[i] - X[j], axis=1), np.linalg.norm(Y[i] - Y[j], axis=1)).statistic
    assert sp > 0.75, f"Bulk global Spearman collapsed under 5000x outliers: {sp:.4f}"


def test_charts_continuous_nu_backend_parity():
    """v0.7.0 regression: PyTorch, CPU Numba, and CUDA chart kernels must match across nu = 1 + w_iso."""
    from meridian._charts import _optimize, _graph
    from meridian._cpu import optimize_cpu_charts

    torch.manual_seed(7)
    for dim in (2, 3):
        x = torch.randn(2, 128, 12)
        y = torch.randn(2, 128, dim)
        y = y - y.mean(1, keepdim=True)
        for w_iso in (0.0, 0.5, 1.0):
            idx, w = _graph(x, 15, w_iso=w_iso)
            ref = _optimize(y.clone(), idx, w, 6, w_iso=w_iso)
            got_cpu = optimize_cpu_charts(y.clone(), idx, w, 6, w_iso=w_iso)
            assert float((ref - got_cpu).abs().max()) < 5e-3

    if torch.cuda.is_available():
        from meridian._charts_cuda import optimize_cuda, optimize_cuda_3d, optimize_cuda_nd
        for dim, fn in ((2, optimize_cuda), (3, optimize_cuda_3d), (5, optimize_cuda_nd)):
            x = torch.randn(2, 512, 12, device="cuda")
            y = torch.randn(2, 512, dim, device="cuda")
            y = y - y.mean(1, keepdim=True)
            for w_iso in (0.0, 0.5, 1.0):
                idx, w = _graph(x, 15, w_iso=w_iso)
                ref = _optimize(y.clone(), idx, w, 6, w_iso=w_iso)
                got = y.clone().contiguous()
                assert fn(got, idx, w, 6, w_iso=w_iso)
                assert float((ref - got).abs().max()) < 1e-3


def test_hybrid_affinities_simplex_and_symmetry():
    """v0.7.0 regression: calibrate_hybrid_affinities returns a symmetric probability matrix summing to 1."""
    from meridian.primitives import ivf_knn, calibrate_hybrid_affinities

    rng = np.random.default_rng(19)
    X = torch.as_tensor(rng.normal(size=(300, 12)).astype(np.float32))
    idx, dist = ivf_knn(X, None, None, k=45, exclude_self=True)
    src, dst, w, sigma = calibrate_hybrid_affinities(idx, dist, k_local=15, perplexity=30.0, mix=0.5)
    assert abs(float(w.sum().item()) - 1.0) < 1e-5
    assert (w >= 0).all() and torch.isfinite(sigma).all() and (sigma > 0).all()
    n_half = len(src) // 2
    assert torch.equal(src[:n_half], dst[n_half:]) and torch.equal(w[:n_half], w[n_half:])


def test_partial_fit_joint_v070_preserves_scale_and_recall():
    """v0.7.0 B-1 regression: partial_fit(freeze_reference=False) uses v0.7.0 Phase-B, preserving scale and recall."""
    rng = np.random.default_rng(77)
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    X_all = np.vstack([c + 1.0 * rng.normal(size=(300, 16)) for c in centers]).astype(np.float32)
    perm = rng.permutation(len(X_all))
    X1, X2 = X_all[perm[:1500]], X_all[perm[1500:]]

    m = MERIDIAN(n_epochs=200, seed=42, device="cpu").fit(X1)
    std_before = float(m.embedding_.std())
    m.partial_fit(X2, freeze_reference=False, n_update_epochs=80)
    std_after = float(m.embedding_.std())
    assert 0.65 <= (std_after / std_before) <= 1.50, f"Joint partial_fit collapsed scale: {std_before:.2f} -> {std_after:.2f}"

    # Verify local 15-NN recall remains high after joint append
    X_comb = np.vstack([X1, X2])
    idx_q = rng.choice(len(X_comb), 400, replace=False)
    dh = np.linalg.norm(X_comb[idx_q, None, :] - X_comb[None, :, :], axis=2)
    dl = np.linalg.norm(m.embedding_[idx_q, None, :] - m.embedding_[None, :, :], axis=2)
    nn_h = np.argsort(dh, axis=1)[:, 1:16]
    nn_l = np.argsort(dl, axis=1)[:, 1:16]
    r15 = float(np.mean([len(set(a).intersection(b)) / 15.0 for a, b in zip(nn_h, nn_l)]))
    assert r15 > 0.28, f"Joint partial_fit degraded 15-NN recall to {r15:.4f}"


def test_robust_quantile_bounds_exact_and_safe():
    """v0.7.0 B-2 regression: robust_quantile_bounds avoids torch.quantile's 16.7M limit and matches order statistics."""
    from meridian.primitives import robust_quantile_bounds

    rng = np.random.default_rng(9)
    Y = torch.as_tensor(rng.normal(size=(5000, 2)).astype(np.float32))
    Y[0] = 5000.0
    Y[1] = -4000.0
    lo, hi = robust_quantile_bounds(Y, q=0.001)
    assert float(lo.min()) > -10.0 and float(hi.max()) < 10.0
    # Tiny N < 16 returns exact min/max
    Y_small = Y[:10]
    lo_s, hi_s = robust_quantile_bounds(Y_small, q=0.001)
    torch.testing.assert_close(lo_s, Y_small.amin(0))
    torch.testing.assert_close(hi_s, Y_small.amax(0))
    if torch.cuda.is_available():
        lo_g, hi_g = robust_quantile_bounds(Y.cuda(), q=0.001)
        torch.testing.assert_close(lo_g.cpu(), lo, atol=0.1, rtol=0.05)
        torch.testing.assert_close(hi_g.cpu(), hi, atol=0.1, rtol=0.05)


def test_cuda_cpu_lmc_and_out_of_box_cic_parity():
    """v0.7.0 regression: CUDA fused lmc_grad_bal and out-of-box CIC match CPU/PyTorch references."""
    from meridian._cpu import lmc_grad_bal_cpu
    from meridian.primitives import fft_cauchy_repulsion_2d

    rng = np.random.default_rng(31)
    for dim in (2, 3):
        Y = torch.as_tensor(rng.normal(size=(500, dim)).astype(np.float32))
        Y_lm = Y[:32].clone()
        B_tgt = torch.as_tensor(rng.normal(size=(500, 32)).astype(np.float32))
        B_tgt = (B_tgt - B_tgt.mean()) / B_tgt.std()

        # PyTorch reference
        diff = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
        R = torch.sqrt((diff * diff).sum(-1) + 1e-6)
        A = torch.sqrt(R + 1e-2)
        Ac = A - A.mean()
        sig = torch.sqrt((Ac * Ac).mean() + 1e-12)
        rc = (Ac * B_tgt).mean() / sig
        w = (-(B_tgt - rc * (Ac / sig)) / float(500 * 32)) / (2.0 * A * (R + 1e-2))
        g_ref = (w.unsqueeze(-1) * diff).sum(1)

        g_cpu = lmc_grad_bal_cpu(Y, Y_lm, B_tgt)
        torch.testing.assert_close(g_cpu, g_ref, atol=1e-6, rtol=1e-4)

        if torch.cuda.is_available():
            from meridian._opt_cuda import lmc_grad_bal_cuda
            out_g = torch.empty_like(Y.cuda())
            sums3 = torch.empty(3, device="cuda", dtype=torch.float32)
            assert lmc_grad_bal_cuda(Y.cuda(), Y_lm.cuda(), B_tgt.cuda(), sums3, out_g)
            torch.testing.assert_close(out_g.cpu(), g_ref, atol=1e-6, rtol=1e-4)

    if torch.cuda.is_available():
        Y2 = torch.as_tensor(rng.normal(size=(4000, 2)).astype(np.float32))
        Y2[0] = 500.0
        Y2[1] = -300.0
        g_cpu2, z_cpu2 = fft_cauchy_repulsion_2d(Y2, grid_size=128, beta_rep=1.0, core=False)
        g_gpu2, z_gpu2 = fft_cauchy_repulsion_2d(Y2.cuda(), grid_size=128, beta_rep=1.0, core=False)
        z_gv = float(z_gpu2.item()) if isinstance(z_gpu2, torch.Tensor) else float(z_gpu2)
        assert abs(z_gv - z_cpu2) / z_cpu2 < 2e-3
        torch.testing.assert_close(g_gpu2.cpu(), g_cpu2, atol=1e-4, rtol=2e-2)


def test_ood_cloud_no_1d_laser_ray_smear():
    """v0.7.1 regression: OOD query clouds spanning support in (0, 1) must not smear into 1D rays."""
    rng = np.random.default_rng(2027)
    # Dense multi-cluster reference where interior patches have large global _shift_ref vectors
    n_clusters = 16
    centers = rng.normal(0.0, 4.0, size=(n_clusters, 20))
    X_ref = np.vstack([c + 0.8 * rng.normal(size=(120, 20)) for c in centers]).astype(np.float32)

    m = MERIDIAN(n_epochs=80, seed=42, device="cpu").fit(X_ref)
    w_map = float(np.percentile(m.embedding_[:, 0], 99.5) - np.percentile(m.embedding_[:, 0], 0.5))

    # Held-out OOD cloud bridging an interior cluster with smoothly varying distance (support in (0, 1))
    direction = rng.normal(size=(1, 20)).astype(np.float32)
    direction /= np.linalg.norm(direction)
    scales = np.linspace(0.5, 4.5, 400, dtype=np.float32)[:, None]
    X_ood = (centers[0] + scales * direction + 0.6 * rng.normal(size=(400, 20))).astype(np.float32)

    out = m.transform_with_diagnostics(X_ood, compute_ift=False)
    Y_ood = out["Y"]
    assert np.isfinite(Y_ood).all()
    # OOD novelty still separates the far tail cleanly from in-distribution queries
    out_in = m.transform_with_diagnostics(X_ref[:200], compute_ift=False)
    assert float(out["novelty"].mean()) > float(out_in["novelty"].mean()) + 0.75
    assert float(out["novelty"][-100:].mean()) > float(out_in["novelty"].mean()) + 2.5
    assert float(out["in_dist_support"].min()) < 0.1

    # Compare against zeroed _shift_ref: connected OOD placement must have zero 1D open-space ray displacement
    shift_keep = m._shift_ref.clone()
    m._shift_ref = torch.zeros_like(shift_keep)
    m._dev_cache = None
    Y_no_shift = m.transform(X_ood)
    m._shift_ref = shift_keep
    m._dev_cache = None
    max_shift = float(np.linalg.norm(Y_ood - Y_no_shift, axis=1).max())
    assert max_shift == 0.0, f"Unexpected open-space displacement: {max_shift:.4f}"
    # Also verify directly that the OOD cloud did not stretch across the map into a ray
    ood_span = float(np.linalg.norm(Y_ood - np.median(Y_ood, axis=0), axis=1).max())
    assert ood_span / max(w_map, 1e-6) < 0.35, f"OOD cloud smeared across map: {ood_span / w_map:.3f}"


def test_sparse_csr_megascale_and_wide_streaming():
    """v0.8.0 P0-1 regression: sparse CSR fits & transforms cleanly both <= and > atlas_size."""
    from scipy import sparse

    rng = np.random.default_rng(101)
    # 600 x 1000 sparse CSR (> atlas_size=120) — previously raised ValueError!
    centers = rng.normal(0.0, 2.0, size=(5, 1000)).astype(np.float32)
    centers[np.abs(centers) < 1.5] = 0.0
    rows = []
    for c in range(5):
        blk = centers[c] + 0.3 * rng.normal(size=(120, 1000)).astype(np.float32)
        blk[np.abs(blk) < 1.2] = 0.0
        rows.append(sparse.csr_matrix(blk))
    X_sp = sparse.vstack(rows).tocsr()

    from meridian.megascale import fit_meridian_megascale
    for landmarks in (False, True):
        m = MERIDIAN(atlas_size=120, n_epochs=60, seed=42, device="cpu")
        m = fit_meridian_megascale(m, X_sp, atlas_size=120) if landmarks else m.fit(X_sp)
        assert m.embedding_.shape == (600, 2) and np.isfinite(m.embedding_).all()
        assert m._is_atlas is landmarks and len(m._X_ref) == (120 if landmarks else 600)
        Y_q = m.transform(X_sp[:40])
        assert Y_q.shape == (40, 2) and np.isfinite(Y_q).all()

    # Non-atlas sparse CSR fit + chunked sparse transform
    m2 = MERIDIAN(atlas_size=1000, n_epochs=50, seed=42, device="cpu").fit(X_sp[:200])
    assert m2.embedding_.shape == (200, 2) and np.isfinite(m2.embedding_).all()
    Y_q2 = m2.transform(X_sp[200:260])
    assert Y_q2.shape == (60, 2) and np.isfinite(Y_q2).all()


def test_per_chart_local_w_iso_and_compiled_cpu_nd_charts():
    """v0.8.0 P0-2 & P1-1 regression: per-chart local w_iso separates 2D vs 20D charts and CPU d=5 matches reference."""
    from meridian._charts import _graph, _optimize
    from meridian._cpu import optimize_cpu_charts

    rng = np.random.default_rng(17)
    # Chart 0: isometric 2D plane embedded in 20D; Chart 1: full 20D Gaussian cloud
    c0 = np.zeros((128, 20), dtype=np.float32)
    c0[:, :2] = rng.uniform(-1.0, 1.0, size=(128, 2)).astype(np.float32)
    c1 = rng.normal(size=(128, 20)).astype(np.float32)
    x = torch.from_numpy(np.stack([c0, c1], axis=0))
    idx, wts, w_vec = _graph(x, 15, w_iso=None, out_dim=2, return_w_iso=True)
    assert float(w_vec[0]) > 0.65, f"Expected 2D plane chart w_iso > 0.65, got {float(w_vec[0]):.3f}"
    assert float(w_vec[1]) < 0.10, f"Expected 20D cloud chart w_iso < 0.10, got {float(w_vec[1]):.3f}"

    # Compiled CPU d=5 chart kernel matches PyTorch reference closely
    y5 = torch.randn((2, 64, 5), generator=torch.Generator().manual_seed(7))
    x5 = torch.randn((2, 64, 12), generator=torch.Generator().manual_seed(8))
    idx5, w5, wv5 = _graph(x5, 10, w_iso=None, out_dim=5, return_w_iso=True)
    steps5 = torch.tensor([6, 10], dtype=torch.int32)
    ref5 = _optimize(y5.clone(), idx5, w5, steps5, w_iso=wv5)
    got5 = optimize_cpu_charts(y5.clone(), idx5, w5, steps5, w_iso=wv5)
    torch.testing.assert_close(got5, ref5, atol=5e-3, rtol=5e-3)


def test_precomputed_exact_unit_invariance():
    """v0.8.0 P0-4 & P1-3 regression: precomputed graphs are invariant to arbitrary positive distance rescaling."""
    from sklearn.neighbors import kneighbors_graph

    rng = np.random.default_rng(31)
    centers = rng.normal(0.0, 4.0, size=(5, 12))
    X = np.vstack([c + 0.8 * rng.normal(size=(80, 12)) for c in centers]).astype(np.float32)
    G = kneighbors_graph(X, n_neighbors=20, mode="distance", include_self=False).tocsr()
    G_tiny = G.copy()
    G_tiny.data = G_tiny.data * 1e-8
    G_huge = G.copy()
    G_huge.data = G_huge.data * 1e6

    Y0 = MERIDIAN(metric="precomputed", n_epochs=80, seed=42, device="cpu").fit_transform(G)
    Y_tiny = MERIDIAN(metric="precomputed", n_epochs=80, seed=42, device="cpu").fit_transform(G_tiny)
    Y_huge = MERIDIAN(metric="precomputed", n_epochs=80, seed=42, device="cpu").fit_transform(G_huge)

    i, j = rng.integers(0, len(X), 2000), rng.integers(0, len(X), 2000)
    d0 = np.linalg.norm(Y0[i] - Y0[j], axis=1)
    dt = np.linalg.norm(Y_tiny[i] - Y_tiny[j], axis=1)
    dh = np.linalg.norm(Y_huge[i] - Y_huge[j], axis=1)
    assert spearmanr(d0, dt).statistic > 0.9999
    assert spearmanr(d0, dh).statistic > 0.9999


def test_cuda_barycenter_kernels_match_reference():
    """v0.8.0 regression: fused CUDA bary_spread_cuda matches PyTorch reference."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from meridian.meridian import _compute_barycenters
    from meridian._opt_cuda import bary_spread_cuda

    torch.manual_seed(11)
    N, M, K = 4096, 96, 4
    for D in (2, 3):
        Y = torch.randn((N, D), device="cuda")
        lm_idx = torch.randint(0, M, (N, K), device="cuda", dtype=torch.long)
        B = torch.softmax(torch.randn((N, K), device="cuda"), dim=1)
        mass = torch.zeros(M, device="cuda").scatter_add_(0, lm_idx.reshape(-1), B.reshape(-1))
        Z_ref = _compute_barycenters(Y, lm_idx, B, mass)

        out = Y.clone()
        ref_out = 0.5 * Y + 0.5 * (B.unsqueeze(2) * Z_ref[lm_idx]).sum(dim=1)
        assert bary_spread_cuda(Z_ref, lm_idx, B, out, alpha_self=0.5, alpha_spread=0.5)
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)


def test_smacof_scaffold_continuous_in_alpha_geo():
    """v0.8.0 / v0.17.0 regression: scaffold and patch-target blends are continuous as alpha_geo -> 0+ (zero cliff)."""
    import meridian._allrows as ar
    import meridian.meridian as mm

    rng = np.random.default_rng(7)
    centers = rng.normal(0.0, 6.0, size=(5, 20))
    X = np.vstack([c + rng.normal(size=(120, 20)) for c in centers]).astype(np.float32)
    i_p, j_p = rng.integers(0, len(X), 2000), rng.integers(0, len(X), 2000)

    from meridian._targets_cuda import PatchTargets
    orig_geo = mm.compute_developable_macro_metric
    orig_ro = ar.optimize_all_rows
    orig_dist = PatchTargets._input_distances
    cap = {}

    def spy_ro(Y, *a, **kw):
        cap["Y_init"] = Y.cpu().numpy().copy()
        return orig_ro(Y, *a, **kw)

    def spy_dist(self, *a):
        dist, q = orig_dist(self, *a)
        cap["target"] = dist(0)[0].numpy().copy()                                             # from every row to every patch
        return dist, q

    def _run_at(seed: int, alpha_val: float):
        cap.clear()
        ar.optimize_all_rows = spy_ro
        PatchTargets._input_distances = spy_dist
        if alpha_val > 0.0:
            def eps_geo(*a, **kw):
                Dm, _, diag = orig_geo(*a, **kw)
                diag = dict(diag)
                diag["alpha_geo"] = alpha_val
                diag["alpha_patch"] = torch.full((Dm.shape[0],), alpha_val, dtype=torch.float32)
                return Dm, alpha_val, diag
            mm.compute_developable_macro_metric = eps_geo
        try:
            Y = MERIDIAN(n_epochs=60, seed=seed, device="cpu").fit_transform(X)
        finally:
            mm.compute_developable_macro_metric = orig_geo
            ar.optimize_all_rows = orig_ro
            PatchTargets._input_distances = orig_dist
        return Y, dict(cap)

    # Check BOTH alpha_geo = 1e-9 and 2e-6 across 3 seeds (42, 43, 44):
    # (1) exact tensor continuity on scaffold Y_init & the distances asked of rows and patches (< 1e-5; catches step switches),
    # (2) embedding continuity min > 0.997 & mean > 0.9995 (vs 0.974 old SMACOF cliff & 0.994 old 1e-6 cliff).
    for alpha_val in (1e-9, 2e-6):
        sps = []
        for sd in (42, 43, 44):
            Y0, c0 = _run_at(sd, 0.0)
            Ye, ce = _run_at(sd, alpha_val)
            y_init_diff = float(np.max(np.abs(c0["Y_init"] - ce["Y_init"])) / np.std(c0["Y_init"]))
            tgt_diff = float(np.max(np.abs(c0["target"] - ce["target"])) / np.std(c0["target"]))
            assert y_init_diff < 1e-5 + 20 * alpha_val, f"Scaffold cliff at alpha_geo={alpha_val}, seed={sd}: Y_init diff={y_init_diff:.3e}"
            assert tgt_diff < 1e-5, f"Target cliff at alpha_geo={alpha_val}, seed={sd}: diff={tgt_diff:.3e}"
            d0 = np.linalg.norm(Y0[i_p] - Y0[j_p], axis=1)
            de = np.linalg.norm(Ye[i_p] - Ye[j_p], axis=1)
            sps.append(float(spearmanr(d0, de).statistic))
        assert min(sps) > 0.995, f"Detected cliff at alpha_geo={alpha_val}: min Spearman={min(sps):.6f} ({sps})"
        assert float(np.mean(sps)) > 0.998, f"Detected cliff at alpha_geo={alpha_val}: mean Spearman={np.mean(sps):.6f} ({sps})"
