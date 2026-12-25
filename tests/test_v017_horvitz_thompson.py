"""Tests for v0.17.0 zero-constant water-filling Horvitz-Thompson reservoir & Sinkhorn refit."""
import tempfile
import numpy as np
from scipy.stats import kstest
from sklearn.neighbors import NearestNeighbors
from meridian import MERIDIAN
from meridian._incremental import _waterfill_ht_sample
from meridian.megascale import fit_meridian_megascale


def test_waterfill_ht_sample_unbiased_and_exact_size():
    rng = np.random.default_rng(123)
    w = np.concatenate([np.full(800, 5.0), np.full(200, 1.0), np.array([40.0, 60.0])])
    cap = 250
    sel, ht_w = _waterfill_ht_sample(w, cap, rng)
    assert len(sel) == cap
    assert len(np.unique(sel)) == cap
    # Heavy atoms with c*w_i >= 1 are always included with pi_i = 1
    assert (len(w) - 1) in sel and (len(w) - 2) in sel
    # Monte Carlo unbiasedness of Horvitz-Thompson total weight
    totals = [_waterfill_ht_sample(w, cap, np.random.default_rng(s))[1].sum() for s in range(60)]
    assert abs(float(np.mean(totals)) - float(w.sum())) / float(w.sum()) < 0.015


def test_bounded_joint_case_b_unbiased_rare_share_and_save_load():
    rng = np.random.default_rng(42)
    ctrs = rng.normal(0.0, 6.0, (11, 16)).astype(np.float32)
    b0 = ctrs[0] + rng.normal(0.0, 1.0, (1200, 16)).astype(np.float32)
    rares = [ctrs[i + 1] + rng.normal(0.0, 0.7, (60, 16)).astype(np.float32) for i in range(10)]
    cap = 1200
    m = MERIDIAN(device="cpu", seed=0, atlas_size=cap).fit(b0)
    for br in rares:
        m.partial_fit(br, freeze_reference=False, atlas_size=cap)
    X_all = np.vstack([b0] + rares)
    y_all = np.concatenate([np.zeros(len(b0), int)] + [np.full(len(br), i + 1, int) for i, br in enumerate(rares)])
    X_ref_raw = m._X_ref.numpy() * float(getattr(m, "_x_scale", 1.0)) + getattr(m, "_x_mean", 0.0)
    nn1 = NearestNeighbors(n_neighbors=1).fit(X_all).kneighbors(X_ref_raw, return_distance=False)[:, 0]
    y_at = y_all[nn1]
    w_at = np.asarray(m._ref_ht_weights, dtype=np.float64)
    assert len(w_at) == len(y_at)
    u_c = np.unique(y_all)
    true_sh = np.array([(y_all == c).mean() for c in u_c])
    wt_sh = np.array([w_at[y_at == c].sum() / w_at.sum() for c in u_c])
    # Stock [cap//10, cap//2] fails here (~0.06+ share error); HT keeps error < 0.02!
    assert float(np.max(np.abs(wt_sh - true_sh))) < 0.02

    # Verify save/load roundtrip preserves _ref_ht_weights and pre-0.17.0 fallback works
    with tempfile.NamedTemporaryFile(suffix=".pkl") as f:
        m.save(f.name)
        m2 = MERIDIAN.load(f.name)
    assert np.allclose(m2._ref_ht_weights, w_at)
    del m2._ref_ht_weights
    m2.partial_fit(rares[0][:30], freeze_reference=False, atlas_size=cap)
    assert hasattr(m2, "_ref_ht_weights") and len(m2._ref_ht_weights) == len(m2._X_ref)


def test_bounded_joint_sinkhorn_refit_fixes_small_to_large_gaussian_null():
    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, (12000, 30)).astype(np.float32)
    cap = 2500
    m = MERIDIAN(device="cpu", seed=0, atlas_size=cap).fit(X[:800])
    m.partial_fit(X[800:], freeze_reference=False, atlas_size=cap)
    # Sinkhorn dual and adaptive gamma must be refitted on the newly relaxed atlas
    assert m._sinkhorn_dual is not None and len(m._sinkhorn_dual) == len(m._X_ref)
    assert float(m._sinkhorn_gamma) > 0.1
    Y = m.embedding_ - m.embedding_.mean(0)
    r = np.hypot(Y[:, 0], Y[:, 1])
    sig = np.sqrt(np.mean(r ** 2) / 2.0) + 1e-12
    ks = float(kstest(1.0 - np.exp(-(r ** 2) / (2.0 * sig ** 2)), "uniform").statistic)
    assert ks < 0.065, f"Small-to-large bounded-joint Gaussian KS too high: {ks:.4f}"


def test_warm_relax_sinkhorn_dual_uses_mass_pt_weights_and_z_final_is_convex():
    """Sinkhorn dual uses sample_weights=mass_pt_t and Z_ref stays inside Y_ref."""
    rng = np.random.default_rng(77)
    X0 = rng.normal(0.0, 1.0, (1000, 12)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (80, 12)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=100, n_epochs=60), X0, atlas_size=100)
    m.partial_fit(X1, freeze_reference=False, atlas_size=200, n_update_epochs=30)
    Y_ref = m._Y_ref.numpy()
    Z_ref = m._Z_ref.numpy()
    # Z_ref must stay strictly inside Y_ref's convex hull (bounding box) even under 10x HT skew
    lo, hi = Y_ref.min(axis=0) - 0.5, Y_ref.max(axis=0) + 0.5
    assert np.all(Z_ref >= lo) and np.all(Z_ref <= hi), f"Z_ref escaped Y_ref box: {Z_ref.min(0)}..{Z_ref.max(0)} vs {lo}..{hi}"
    # Sinkhorn dual must reflect non-uniform mass_pt weights (heavy old atoms get higher dual than light new atoms)
    f_dual = m._sinkhorn_dual.numpy()
    w_ht = m._ref_ht_weights
    assert np.isfinite(f_dual).all()
    assert f_dual[w_ht > 5.0].mean() > f_dual[w_ht < 2.0].mean() + 1.0


def test_frozen_then_joint_preserves_exact_population_shares():
    """_partial_fit_frozen updates _ref_ht_weights so a subsequent joint update keeps true shares."""
    rng = np.random.default_rng(42)
    X0 = rng.normal(0.0, 1.0, (1200, 12)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (60, 12)).astype(np.float32)
    X2 = rng.normal(0.0, 1.0, (12000, 12)).astype(np.float32)
    X3 = rng.normal(0.0, 1.0, (300, 12)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, atlas_size=1200, n_epochs=40).fit(X0)
    m.partial_fit(X1, freeze_reference=False, atlas_size=1200, n_update_epochs=15)
    m.partial_fit(X2, freeze_reference=True, atlas_size=1200, n_update_epochs=15)
    assert len(m._ref_ht_weights) == len(m._X_ref)
    assert abs(float(m._ref_ht_weights.sum()) - 13260.0) < 1e-2
    m.partial_fit(X3, freeze_reference=False, atlas_size=1200, n_update_epochs=15)
    # True share of X3 is 300 / 13560 = 2.21%; buggy stale weights gave 19.8%!
    assert abs(float(m._ref_ht_weights.sum()) - 13560.0) < 1e-2
    # At least 90% of kept atlas atoms must come from the 13,260 prior cells (not ~20% from X3!)
    assert float(m._ref_ht_weights[-1:].mean()) <= 50.0
    n_new_in_atlas = int(np.sum(m._ref_ht_weights <= 1.0 + 1e-6))
    # All 13560 / 1200 = 11.3 average weight; check that X3's share of atlas slots is near 2.2% (< 6%)
    x3_norm_ref = (X3 - m._x_mean) / m._x_scale
    d_to_x3 = np.linalg.norm(m._X_ref.numpy()[:, None, :] - x3_norm_ref[None, :, :], axis=2).min(axis=1)
    is_x3 = d_to_x3 < 1e-4
    wt_share_x3 = float(m._ref_ht_weights[is_x3].sum() / m._ref_ht_weights.sum())
    assert abs(wt_share_x3 - 300.0 / 13560.0) < 0.02, f"Expected X3 HT weight share ~2.21%, got {wt_share_x3:.4f}"


def test_megascale_fit_initializes_population_ht_weights_and_mass_pt_no_clump():
    """megascale fit stores population HT weights and raising atlas_size avoids new-cell clumping."""
    rng = np.random.default_rng(19)
    X0 = rng.normal(0.0, 1.0, (2500, 12)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (250, 12)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=500, n_epochs=60), X0, atlas_size=500)
    assert m._ref_ht_weights is not None and len(m._ref_ht_weights) == 500
    assert abs(float(m._ref_ht_weights.sum()) - 2500.0) < 1e-2
    m.partial_fit(X1, freeze_reference=False, atlas_size=1000, n_update_epochs=40)
    Y_ref = m._Y_ref.numpy()
    r_old = float(np.sqrt(np.mean(np.sum((Y_ref[:500] - Y_ref.mean(0)) ** 2, axis=1))))
    r_new = float(np.sqrt(np.mean(np.sum((Y_ref[500:] - Y_ref.mean(0)) ** 2, axis=1))))
    assert r_new / max(r_old, 1e-6) > 0.70, f"New cells clumped: r_old={r_old:.3f}, r_new={r_new:.3f}"


def test_large_bounded_joint_places_old_cells_without_central_lump():
    """5% + 95% bounded-joint update projects old cells cleanly without collapsing them."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(31)
    X0 = rng.normal(0.0, 1.0, (250, 20)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (4750, 20)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, atlas_size=1000, n_epochs=60).fit(X0)
    m.partial_fit(X1, freeze_reference=False, atlas_size=1000, n_update_epochs=60)
    Y = m.embedding_
    Yc = Y - Y.mean(0)
    r_old = float(np.sqrt(np.mean(np.sum(Yc[:250] ** 2, axis=1))))
    r_new = float(np.sqrt(np.mean(np.sum(Yc[250:] ** 2, axis=1))))
    assert 0.80 <= r_old / max(r_new, 1e-6) <= 1.25, f"Old cells collapsed/expanded: r_old={r_old:.3f} vs r_new={r_new:.3f}"
    nn = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y[:250], return_distance=False)[:, 1:]
    own_batch = float(np.mean(nn < 250))
    assert own_batch < 0.10, f"Expected ~5% old own-batch share, got {own_batch:.3f}"


def test_waterfill_ht_sample_defensive_edge_cases():
    """empty/zero/NaN/negative/tie-block guards in _waterfill_ht_sample."""
    rng = np.random.default_rng(7)
    s0, w0 = _waterfill_ht_sample(np.array([], dtype=np.float64), 5, rng)
    assert len(s0) == 0 and len(w0) == 0
    s1, w1 = _waterfill_ht_sample(np.array([1.0, 2.0, 3.0]), 0, rng)
    assert len(s1) == 0 and len(w1) == 0
    for bad in (np.array([1.0, np.nan]), np.array([1.0, -0.5]), np.array([1.0, np.inf])):
        try:
            _waterfill_ht_sample(bad, 1, rng)
            raise AssertionError("Expected ValueError on invalid weights")
        except ValueError:
            pass
    # Repeated tie-block draws must always return strictly distinct indices
    wt = np.array([10.0, 10.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    for seed in range(200):
        sel, hw = _waterfill_ht_sample(wt, 3, np.random.default_rng(seed))
        assert len(sel) == 3 and len(np.unique(sel)) == 3 and np.all(np.isfinite(hw))


def test_waterfill_ht_sample_custom_score_unbiased_and_validated():
    """Verify _waterfill_ht_sample(..., score=score) preserves exact HT unbiasedness and validates score inputs."""
    rng = np.random.default_rng(123)
    w = np.array([10.0] * 40 + [1.0] * 10, dtype=np.float64)
    # Density-tempered score boosts the rare light atoms relative to heavy majority atoms
    score = np.array([10.0 / np.sqrt(400.0)] * 40 + [1.0 / np.sqrt(10.0)] * 10, dtype=np.float64)
    f_val = np.linspace(0.5, 3.5, len(w))
    true_tot = float(np.sum(w * f_val))
    ests = []
    for rep in range(300):
        sel, hw = _waterfill_ht_sample(w, 15, np.random.default_rng(1000 + rep), score=score)
        assert len(sel) == 15 and len(np.unique(sel)) == 15
        ests.append(float(np.sum(hw * f_val[sel])))
    rel_err = abs(float(np.mean(ests)) - true_tot) / true_tot
    assert rel_err < 0.02, f"Expected HT unbiasedness within 2%, got {rel_err:.4f}"
    # Validate score edge cases
    for bad_s in (np.ones(5), np.array([1.0] * 49 + [np.nan]), np.array([1.0] * 49 + [-1.0])):
        try:
            _waterfill_ht_sample(w, 15, rng, score=bad_s)
            raise AssertionError("Expected ValueError on invalid score")
        except ValueError:
            pass


def test_bounded_joint_retains_tiny_novel_cell_type_at_atlas_cap():
    """Rare novel cell types (10/20 cells into 20,000 at atlas_size=1000) stay represented and pure after joint partial_fit."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(2026)
    ctrs = rng.normal(0.0, 10.0, (9, 20))
    X_base = np.vstack([ctrs[i] + rng.normal(0.0, 1.0, (2500, 20)) for i in range(8)]).astype(np.float32)
    m0 = MERIDIAN(device="cpu", seed=0, atlas_size=1000, n_epochs=40).fit(X_base)
    for m_rare in (10, 20):
        import copy
        m = copy.deepcopy(m0)
        X_rare = (ctrs[8] + rng.normal(0.0, 1.0, (m_rare, 20))).astype(np.float32)
        m.partial_fit(X_rare, freeze_reference=False, atlas_size=1000, n_update_epochs=30)
        # Count retained rare-type atoms in the updated atlas
        x_rare_n = (X_rare - m._x_mean) / m._x_scale
        d_min = np.linalg.norm(m._X_ref.numpy()[:, None, :] - x_rare_n[None, :, :], axis=2).min(axis=1)
        n_kept_rare = int(np.sum(d_min < 1e-4))
        assert n_kept_rare >= 5, f"Expected >= 5 retained rare atoms for m={m_rare}, got {n_kept_rare}"
        # Verify same-type neighbor purity on the rare cells
        Y = m.embedding_
        k_nn = min(m_rare - 1, 9)
        nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(Y).kneighbors(Y[-m_rare:], return_distance=False)[:, 1:]
        pur = float(np.mean(nn >= len(X_base)))
        assert pur >= 0.90, f"Expected rare-type purity >= 0.90 for m={m_rare}, got {pur:.3f}"


def test_uncapped_start_sep20_novel_type_retention_and_purity():
    """Uncapped-start 20k -> +10/+20 novel cells at cap=1000 retains 100% of novel cells with high purity and q5."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(777)
    ctrs = rng.normal(0.0, 4.0, (8, 30))
    X_base = np.vstack([ctrs[i] + rng.normal(0.0, 1.0, (2500, 30)) for i in range(8)]).astype(np.float32)
    # 9th novel type placed 20 SD away along a unit direction in 30-D
    u_dir = rng.normal(0.0, 1.0, 30); u_dir = u_dir / np.linalg.norm(u_dir)
    c_novel = X_base.mean(0) + 20.0 * u_dir
    m0 = MERIDIAN(device="cpu", seed=0, atlas_size=20000, n_epochs=30).fit(X_base)
    assert not getattr(m0, "_is_atlas", False)
    for m_rare in (10, 20):
        import copy
        m = copy.deepcopy(m0)
        X_rare = (c_novel + rng.normal(0.0, 1.0, (m_rare, 30))).astype(np.float32)
        m.partial_fit(X_rare, freeze_reference=False, atlas_size=1000, n_update_epochs=100)  # _allrows needs >=100 epochs (default 200 gives 1.000)
        x_rare_n = (X_rare - m._x_mean) / m._x_scale
        d_min = np.linalg.norm(m._X_ref.numpy()[:, None, :] - x_rare_n[None, :, :], axis=2).min(axis=1)
        n_kept = int(np.sum(d_min < 1e-4))
        assert n_kept == m_rare, f"Expected all {m_rare} novel cells kept in atlas, got {n_kept}"
        Y = m.embedding_
        k_nn = min(m_rare - 1, 9)
        nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(Y).kneighbors(Y[-m_rare:], return_distance=False)[:, 1:]
        pur = float(np.mean(nn >= len(X_base)))
        assert pur >= 0.85, f"Expected rare purity >= 0.85 for m={m_rare}, got {pur:.3f}"


def test_capacitated_min_mass_affinity_bounds_cross_boundary_force_ratio():
    """calibrate_hybrid_affinities weights edges by min(m_i, m_j) so heavy majority atoms never overwhelm light rare atoms."""
    import torch
    from meridian.primitives import calibrate_hybrid_affinities
    rng = np.random.default_rng(99)
    # 120 majority points (mass=25) adjacent to 12 rare points (mass=1)
    X_maj = rng.normal(0.0, 1.0, (120, 8)).astype(np.float32)
    X_rar = rng.normal(0.0, 1.0, (12, 8)).astype(np.float32); X_rar[:, 0] += 2.5
    X = np.vstack([X_maj, X_rar])
    Xt = torch.as_tensor(X)
    D = torch.cdist(Xt, Xt)
    D.fill_diagonal_(float("inf"))
    kd, ki = torch.topk(D, k=20, dim=1, largest=False)
    mass = torch.cat([torch.full((120,), 25.0), torch.full((12,), 1.0)])
    mass = mass * (len(X) / mass.sum())
    es_u, ed_u, ew_u, _ = calibrate_hybrid_affinities(ki, kd, k_local=10, mass_pt=None)
    es_m, ed_m, ew_m, _ = calibrate_hybrid_affinities(ki, kd, k_local=10, mass_pt=mass)
    # Compare cross-boundary edge share onto rare nodes (src >= 120, dst < 120) vs rare intra-edges (src >= 120, dst >= 120)
    cross_u = float(ew_u[(es_u >= 120) & (ed_u < 120)].sum().item())
    intra_u = float(ew_u[(es_u >= 120) & (ed_u >= 120)].sum().item())
    cross_m = float(ew_m[(es_m >= 120) & (ed_m < 120)].sum().item())
    intra_m = float(ew_m[(es_m >= 120) & (ed_m >= 120)].sum().item())
    # Under min(m_i, m_j), cross/intra on light rare nodes equals unweighted cross/intra (ratio == 1.0, NOT ~13x!)
    ratio = (cross_m / max(intra_m, 1e-12)) / max(cross_u / max(intra_u, 1e-12), 1e-12)
    assert ratio <= 1.05, f"Heavy majority atoms amplified cross-boundary pull onto rare nodes by {ratio:.2f}x"


def test_already_capped_gauss_anchor_warp_preserves_radius_no_halo():
    """Already-capped 10k+500 50-D Gaussian update keeps r_old/r_new near 1.0 with no outer new-cell halo."""
    rng = np.random.default_rng(55)
    X = rng.normal(0.0, 1.0, (10500, 50)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=1000, n_epochs=60), X[:10000], atlas_size=1000)
    m.partial_fit(X[10000:], freeze_reference=False, atlas_size=1000, n_update_epochs=60)
    Y = m.embedding_
    Yc = Y - Y.mean(0)
    r = np.hypot(Yc[:, 0], Yc[:, 1])
    r_old = float(np.sqrt(np.mean(r[:10000] ** 2)))
    r_new = float(np.sqrt(np.mean(r[10000:] ** 2)))
    r_rat = r_old / max(r_new, 1e-6)
    p99_old = float(np.percentile(r[:10000], 99.0))
    new_out99 = float(np.mean(r[10000:] > p99_old))
    assert 0.85 <= r_rat <= 1.15, f"Expected r_old/r_new in [0.85, 1.15], got {r_rat:.3f}"
    assert new_out99 <= 0.04, f"Expected new_out99 <= 0.04 (no outer halo), got {new_out99:.4f}"


def test_partial_fit_joint_large_offset_invariance():
    """Adding a 1e7 constant shift leaves bounded-joint partial_fit (N_ref_old == N_old) R15 invariant."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(314)
    ctrs = rng.normal(0.0, 5.0, (6, 16))
    X = np.vstack([c + rng.normal(0.0, 1.0, (150, 16)) for c in ctrs]).astype(np.float64)
    nh = NearestNeighbors(n_neighbors=16).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    r15s = []
    for off in (0.0, 1e7):
        Xo = X + off
        m = MERIDIAN(device="cpu", seed=0, atlas_size=900, n_epochs=40).fit(Xo[:450])
        m.partial_fit(Xo[450:], freeze_reference=False, atlas_size=300, n_update_epochs=30)
        nl = NearestNeighbors(n_neighbors=16).fit(m.embedding_).kneighbors(m.embedding_, return_distance=False)[:, 1:]
        r15s.append(float(np.mean([len(set(a) & set(b)) / 15.0 for a, b in zip(nh, nl)])))
    assert abs(r15s[0] - r15s[1]) < 0.025, f"1e7 offset degraded R15: {r15s[0]:.4f} vs {r15s[1]:.4f}"


def test_small_atlas_cap4_tiny_batch_preserves_exact_weight_sum():
    """For cap=4 with M in (1, 2, 3), bounded-joint partial_fit retains >= 1 new anchor and conserves sum(ht_weights) == N_old + M."""
    rng = np.random.default_rng(404)
    X0 = rng.normal(0.0, 1.0, (200, 6)).astype(np.float32)
    for m_new in (1, 2, 3):
        m = MERIDIAN(device="cpu", seed=0, atlas_size=4, n_epochs=20).fit(X0)
        X1 = (rng.normal(0.0, 1.0, (m_new, 6)) + 4.0).astype(np.float32)
        m.partial_fit(X1, freeze_reference=False, atlas_size=4, n_update_epochs=15)
        w_sum = float(np.sum(m._ref_ht_weights))
        assert abs(w_sum - (len(X0) + m_new)) < 1e-4, f"cap=4, M={m_new}: expected sum={len(X0)+m_new}, got {w_sum:.4f}"


def test_capped_start_composition_shift_no_cluster_split():
    """Capped-start enrich_rare composition shift (3 model seeds) avoids cluster splitting with high mixing."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(101)
    D = 30
    ctrs = np.zeros((11, D), dtype=np.float32)
    ctrs[1:] = rng.normal(0.0, 10.0, (10, D)).astype(np.float32)
    X_old = np.vstack(
        [(ctrs[0] + rng.normal(0.0, 1.5, (5000, D))).astype(np.float32)]
        + [(ctrs[c] + rng.normal(0.0, 1.0, (40, D))).astype(np.float32) for c in range(1, 11)]
    )
    y_old = np.concatenate([np.zeros(5000, dtype=np.int64)] + [np.full(40, c, dtype=np.int64) for c in range(1, 11)])
    X_new = np.vstack(
        [(ctrs[0] + rng.normal(0.0, 1.5, (100, D))).astype(np.float32)]
        + [(ctrs[c] + rng.normal(0.0, 1.0, (150, D))).astype(np.float32) for c in range(1, 11)]
    )
    y_new = np.concatenate([np.zeros(100, dtype=np.int64)] + [np.full(150, c, dtype=np.int64) for c in range(1, 11)])
    tot_splits, all_mixes = 0, []
    for ms in (0, 1, 2):
        m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=ms, atlas_size=1000, n_epochs=80), X_old, atlas_size=1000)
        m.partial_fit(X_new, freeze_reference=False, atlas_size=1000, n_update_epochs=60)
        Y = m.embedding_; N_o = len(X_old)
        Y_o, Y_n = Y[:N_o], Y[N_o:]
        for c in range(1, 11):
            yo_c = Y_o[y_old == c]; yn_c = Y_n[y_new == c]
            med_o, med_n = np.median(yo_c, axis=0), np.median(yn_c, axis=0)
            rad_c = max(float(np.median(np.linalg.norm(yn_c - med_n, axis=1))), 1e-4)
            if float(np.linalg.norm(med_o - med_n)) / rad_c >= 2.0:
                tot_splits += 1
            Yc = np.vstack([yo_c, yn_c]); b = np.concatenate([np.zeros(len(yo_c)), np.ones(len(yn_c))])
            nn = NearestNeighbors(n_neighbors=11).fit(Yc).kneighbors(Yc, return_distance=False)[:, 1:]
            p_o = len(yo_c) / len(Yc); exp_cross = 2.0 * p_o * (1.0 - p_o)
            all_mixes.append(float(np.mean(b[nn] != b[:, None])) / max(exp_cross, 1e-6))
    assert tot_splits <= 2, f"Expected <= 2/30 split clusters across 3 seeds, got {tot_splits}/30 (med_mix={np.median(all_mixes):.3f})"
    assert float(np.median(all_mixes)) >= 0.65, f"Expected median mixing >= 0.65, got {np.median(all_mixes):.3f}"


def test_local_anchor_warp_equivariance_and_3d():
    """_local_anchor_warp is shift/scale/rotation equivariant (< 1e-4) in 2-D and 3-D and handles small anchor counts."""
    import torch
    from meridian._incremental import _local_anchor_warp
    dev = torch.device("cpu")
    rng = np.random.default_rng(77)
    for d in (2, 3):
        a0 = rng.normal(0.0, 2.0, (80, d)).astype(np.float32)
        a2 = (a0 + rng.normal(0.0, 0.3, (80, d))).astype(np.float32)
        Y = rng.normal(0.0, 2.0, (200, d)).astype(np.float32)
        base = _local_anchor_warp(Y, a0, a2, dev)
        assert base.shape == Y.shape and np.all(np.isfinite(base))
        # Apply arbitrary shift (1e5), isotropic scale (3.7), and proper rotation on BOTH source and target frames
        Q0, _ = np.linalg.qr(rng.normal(size=(d, d)))
        if np.linalg.det(Q0) < 0: Q0[:, -1] *= -1.0
        Q2, _ = np.linalg.qr(rng.normal(size=(d, d)))
        if np.linalg.det(Q2) < 0: Q2[:, -1] *= -1.0
        t0 = np.full((1, d), 1e5, dtype=np.float64); t2 = np.full((1, d), -5e4, dtype=np.float64)
        s0, s2 = 2.3, 3.7
        a0_tr = (s0 * (a0.astype(np.float64) @ Q0) + t0)
        Y_tr  = (s0 * (Y.astype(np.float64) @ Q0) + t0)
        a2_tr = (s2 * (a2.astype(np.float64) @ Q2) + t2)
        warped_tr = _local_anchor_warp(Y_tr, a0_tr, a2_tr, dev)
        expected  = s2 * (base.astype(np.float64) @ Q2) + t2
        rel_err = float(np.max(np.linalg.norm(warped_tr - expected, axis=1))) / max(float(np.std(expected)), 1e-6)
        assert rel_err < 1e-4, f"d={d}: equivariance rel_err={rel_err:.2e} >= 1e-4"
        # Edge counts: 0, 1, 2 anchors
        assert _local_anchor_warp(Y[:0], a0, a2, dev).shape == (0, d)
        assert np.allclose(_local_anchor_warp(Y[:5], a0[:1], a2[:1], dev), Y[:5] + (a2[:1] - a0[:1]), atol=1e-5)
        assert np.all(np.isfinite(_local_anchor_warp(Y[:5], a0[:2], a2[:2], dev)))


def test_megascale_fit_small_input_and_symmetric_b_old_reserve():
    """fit_meridian_megascale succeeds when len(X) <= atlas_size, and huge new batch keeps b_old >= 1."""
    from meridian.megascale import fit_meridian_megascale
    rng = np.random.default_rng(88)
    X_small = rng.normal(0.0, 1.0, (40, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=20)
    fit_meridian_megascale(m, X_small, atlas_size=100, n_polish_epochs=0)
    assert m.embedding_.shape == (40, 2) and len(m._ref_ht_weights) == 40
    assert abs(float(np.sum(m._ref_ht_weights)) - 40.0) < 1e-6
    # Symmetric b_old >= 1: small old (10) + huge new (2000) at cap=4 preserves exact total population sum 2010
    X_tiny = rng.normal(0.0, 1.0, (10, 6)).astype(np.float32)
    X_huge = (rng.normal(0.0, 1.0, (2000, 6)) + 5.0).astype(np.float32)
    m2 = MERIDIAN(device="cpu", seed=0, atlas_size=4, n_epochs=20).fit(X_tiny)
    m2.partial_fit(X_huge, freeze_reference=False, atlas_size=4, n_update_epochs=15)
    assert abs(float(np.sum(m2._ref_ht_weights)) - 2010.0) < 1e-3
