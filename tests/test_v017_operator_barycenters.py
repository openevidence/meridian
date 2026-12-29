"""Tests for patch-centroid save/load parity and fractional-alpha continuity."""
import tempfile
import numpy as np
from meridian import MERIDIAN


def test_raw_centroids_and_save_load_zero_drift_parity():
    rng = np.random.default_rng(19)
    X = np.vstack([rng.normal(0.0, 1.0, (250, 20)), rng.normal(8.0, 1.0, (250, 20))]).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0).fit(X)
    Xq = X[:32].copy()
    Yq1 = m.transform(Xq)
    with tempfile.NamedTemporaryFile(suffix=".pkl") as f:
        m.save(f.name)
        m2 = MERIDIAN.load(f.name)
    assert np.allclose(Yq1, m2.transform(Xq), atol=1e-6)
    Y_ref_before = m.embedding_.copy()
    _ = m.transform(Xq)
    assert float(np.max(np.abs(m.embedding_ - Y_ref_before))) == 0.0


def test_fractional_alpha_continuous_in_w2d():
    """R12 B3-1 regression: targets and map are continuous as w_2d -> 1.0 at real fractional alpha."""
    from scipy.stats import spearmanr
    from sklearn.datasets import make_swiss_roll
    import meridian.meridian as mm
    from meridian._targets_cuda import PatchTargets

    X, _ = make_swiss_roll(1500, noise=0.05, random_state=42)
    X = X.astype(np.float32)
    rng = np.random.default_rng(7)
    i_p, j_p = rng.integers(0, len(X), 1500), rng.integers(0, len(X), 1500)

    orig_dist = PatchTargets._input_distances
    orig_iw = mm._intrinsic_dim_w2d
    cap = {}

    def _run(forced_w2d: float):
        cap.clear()
        def spy_dist(self, *a):
            dist, q = orig_dist(self, *a)
            cap["target"] = [np.array(v) for v in dist(0)]                                    # from every row to every patch, and how much its rank counts
            return dist, q
        def spy_iw(*a, **kw):
            d_hat, _ = orig_iw(*a, **kw)
            return d_hat, forced_w2d
        PatchTargets._input_distances = spy_dist
        mm._intrinsic_dim_w2d = spy_iw
        try:
            m = MERIDIAN(n_epochs=80, seed=0, device="cpu").fit(X)
        finally:
            PatchTargets._input_distances = orig_dist
            mm._intrinsic_dim_w2d = orig_iw
        return m, dict(cap)

    m1, c1 = _run(1.0)
    m2, c2 = _run(1.0 - 1e-5)
    assert 0.2 < float(m1.alpha_geo_) < 0.99, f"Expected real fractional alpha_geo, got {m1.alpha_geo_}"
    tgt_diff = max(float(np.max(np.abs(a - b)) / max(np.std(a), 1.0)) for a, b in zip(c1["target"], c2["target"]))
    assert tgt_diff < 1e-4, f"Step jump at w_2d -> 1.0 (alpha={m1.alpha_geo_:.3f}): target diff={tgt_diff:.4e}"
    sp = float(spearmanr(
        np.linalg.norm(m1.embedding_[i_p] - m1.embedding_[j_p], axis=1),
        np.linalg.norm(m2.embedding_[i_p] - m2.embedding_[j_p], axis=1),
    ).statistic)
    assert sp > 0.999, f"Map jump at w_2d -> 1.0 (alpha={m1.alpha_geo_:.3f}): Spearman={sp:.6f}"


def test_small_roll_beside_large_cloud_no_double_blend():
    """R12 P1-1 regression: per-sheet (1 - a_ij) correction preserves unrolling of a small roll beside a large cloud."""
    from scipy.stats import spearmanr
    from sklearn.datasets import make_swiss_roll
    import meridian._allrows as ar
    from meridian._targets_cuda import PatchTargets

    # Restore original (1500, 4500) size and check mean flat Spearman across 5 seeds (single-seed variance at 1500 is high)
    nr, nc, d = 1500, 4500, 10
    rng = np.random.default_rng(11)
    Xr3, t = make_swiss_roll(nr, noise=0.05, random_state=11)
    h = Xr3[:, 1].copy()
    roll = np.zeros((nr, d), dtype=np.float32); roll[:, :3] = Xr3
    cloud = (rng.normal(0.0, 3.0, (nc, d)) + np.array([80.0] + [0.0] * (d - 1))).astype(np.float32)
    X = np.vstack([roll, cloud]).astype(np.float32)

    s_arc = 0.5 * (t * np.sqrt(1.0 + t * t) + np.arcsinh(t))
    flat = np.column_stack([s_arc, h]).astype(np.float64)
    ip, jp = rng.integers(0, nr, 3000), rng.integers(0, nr, 3000)
    d_flat = np.linalg.norm(flat[ip] - flat[jp], axis=1)

    orig_ro, orig_dist = ar.optimize_all_rows, PatchTargets._input_distances
    tgt_sps, map_sps = [], []
    for seed in range(5):
        cap = {}
        def spy_ro(*a, **kw):
            cap["lm_idx"] = kw["lm_idx"].cpu().numpy().copy()
            return orig_ro(*a, **kw)
        def spy_dist(self, *a):
            dist, q = orig_dist(self, *a)
            cap["target"] = np.array(dist(0)[0])                                              # from every row to every patch
            return dist, q
        ar.optimize_all_rows, PatchTargets._input_distances = spy_ro, spy_dist
        try:
            m = MERIDIAN(n_epochs=120, seed=seed, device="cpu").fit(X)
        finally:
            ar.optimize_all_rows, PatchTargets._input_distances = orig_ro, orig_dist
        cap["lm_idx"], cap["target"] = (cap[key][m._row_ref.numpy()] for key in ("lm_idx", "target"))
        assert 0.05 < float(m.alpha_geo_) < 0.50, f"Unexpected mixed alpha_geo={m.alpha_geo_}"
        p_roll = np.unique(cap["lm_idx"][:nr, 0])
        p_cloud = set(np.unique(cap["lm_idx"][nr:, 0]).tolist())
        p_pure = np.array([p for p in p_roll if int(p) not in p_cloud], dtype=int)
        assert len(p_pure) >= 6
        c_flat = np.array([flat[cap["lm_idx"][:nr, 0] == p].mean(0) for p in p_pure])
        iu, ju = np.triu_indices(len(p_pure), k=1)
        target = np.array([cap["target"][:nr][cap["lm_idx"][:nr, 0] == p].mean(0) for p in p_pure])[:, p_pure]
        tgt_sps.append(float(spearmanr(np.linalg.norm(c_flat[iu] - c_flat[ju], axis=1), target[iu, ju]).statistic))
        Y_roll = m.embedding_[:nr]
        map_sps.append(float(spearmanr(d_flat, np.linalg.norm(Y_roll[ip] - Y_roll[jp], axis=1)).statistic))

    assert float(np.mean(tgt_sps)) > 0.90, f"Roll patch-target degraded: mean={np.mean(tgt_sps):.4f} ({tgt_sps})"
    assert float(np.mean(map_sps)) > 0.88, f"Roll map degraded beside cloud at (1500,4500): mean={np.mean(map_sps):.4f} ({map_sps})"
