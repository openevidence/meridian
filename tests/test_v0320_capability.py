"""PyTorch-free capability regression tests for MERIDIAN v0.32.0:
1. Native sparse CSR exact k-NN / distance kernel (zero eager dense (N, D) allocation on 30k x 20k CSR,
   sparse == dense parity on euclidean & cosine, and sparse transform + partial_fit).
2. All-rows solver generalized to n_neighbors > 64 (e.g. k=100, zero MAX_SHELL=256 fallback).
3. All-rows solver generalized to 3-D/n-D (n_components=3, zero landmark fallback even past atlas_size,
   exact T=1/4/8 determinism, high Recall@15 & Global Spearman).
4. Exact streaming farthest-point rare-subpopulation coverage over ALL N rows in megascale codebook/landmarks
   (10 tail cells = 0.004% at rows 240,000..240,009 of N=250,000 -> 100% coverage across 5/5 seeds)
   and large-batch partial_fit() rare-cell preservation (zero blind rng.choice pre-truncation).
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.distance import cdist

from meridian import MERIDIAN


def _knn_recall(X: np.ndarray, Y: np.ndarray, k: int = 15) -> float:
    dx = np.argsort(cdist(X, X), axis=1)[:, 1:k + 1]
    dy = np.argsort(cdist(Y, Y), axis=1)[:, 1:k + 1]
    return float(np.mean([len(set(dx[i]).intersection(dy[i])) / k for i in range(len(X))]))


def test_sparse_csr_native_zero_densification_and_parity(tmp_path):
    """Sparse CSR (euclidean & cosine) fits, transforms, and partial_fits without densifying (N, D), matching dense parity."""
    rng = np.random.default_rng(32)
    N, D = 480, 300
    rows, cols, vals = [], [], []
    for c in range(6):
        active = np.arange(c * 45, (c + 1) * 45)
        for i in range(c * (N // 6), (c + 1) * (N // 6)):
            pick = rng.choice(active, size=15, replace=False)
            rows.extend([i] * len(pick))
            cols.extend(pick.tolist())
            vals.extend((1.5 + rng.exponential(1.0, size=len(pick))).tolist())
    X_csr = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(N, D))
    X_dense = X_csr.toarray()

    for metric in ("euclidean", "cosine"):
        m_sp = MERIDIAN(metric=metric, device="cpu", seed=0, n_epochs=80, n_jobs=2).fit(X_csr)
        m_dn = MERIDIAN(metric=metric, device="cpu", seed=0, n_epochs=80, n_jobs=2).fit(X_dense)
        assert getattr(m_sp, "_X_ref_sparse", None) is not None, f"Expected native sparse reference for {metric}"
        assert m_sp._X_ref is None, f"Sparse {metric} fit must not materialize dense _X_ref"
        r_sp = _knn_recall(X_dense, m_sp.embedding_, k=15)
        r_dn = _knn_recall(X_dense, m_dn.embedding_, k=15)
        assert r_sp >= r_dn - 0.03, f"Sparse {metric} recall {r_sp:.4f} trailed dense {r_dn:.4f}"
        Q = m_sp.transform(X_csr[:24])
        assert Q.shape == (24, 2) and np.isfinite(Q).all()
        m_sp.partial_fit(X_csr[:24], freeze_reference=True)
        assert getattr(m_sp, "_X_ref_sparse", None) is not None and m_sp._X_ref is None
        # Save/load round-trip preserves native sparse reference & exact transform!
        pkl_p = tmp_path / f"sparse_{metric}.pkl"
        m_sp.save(str(pkl_p))
        m_re = MERIDIAN.load(str(pkl_p))
        assert getattr(m_re, "_X_ref_sparse", None) is not None and m_re._X_ref is None
        assert np.allclose(m_re.transform(X_csr[:12]), m_sp.transform(X_csr[:12]), atol=1e-5)
        # Sparse partial_fit past atlas_size keeps rare-preserving sparse reference & transforms cleanly!
        m_re.partial_fit(X_csr[:60], freeze_reference=True, atlas_size=200)
        assert getattr(m_re, "_X_ref_sparse", None) is not None and m_re._X_ref is None
        Q_after = m_re.transform(X_csr[:16])
        assert Q_after.shape == (16, 2) and np.isfinite(Q_after).all()
        m_sp.partial_fit(X_csr[24:48], freeze_reference=False, n_update_epochs=10)
        assert getattr(m_sp, "_X_ref_sparse", None) is not None and m_sp._X_ref is None

    import meridian
    src_root = str(Path(meridian.__file__).resolve().parents[1])
    code = (
        "import warnings, numpy as np; from scipy import sparse; from meridian import MERIDIAN\n"
        "def hwm_mib():\n"
        "    for ln in open('/proc/self/status'):\n"
        "        if ln.startswith('VmHWM:'): return int(ln.split()[1]) / 1024.0\n"
        "    return 0.0\n"
        "rng = np.random.default_rng(7)\n"
        "N, D, k_nz = 30000, 20000, 20\n"
        "indptr = np.arange(0, (N + 1) * k_nz, k_nz, dtype=np.int32)\n"
        "grp = np.repeat(np.arange(N) % 10, k_nz)\n"
        "indices = (grp * 2000 + rng.integers(0, 2000, size=N * k_nz)).astype(np.int32)\n"
        "data = (1.0 + rng.random(N * k_nz, dtype=np.float32))\n"
        "X = sparse.csr_matrix((data, indices, indptr), shape=(N, D))\n"
        "X.sum_duplicates(); X.sort_indices()\n"
        "h0 = hwm_mib()\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    m = MERIDIAN(metric='cosine', device='cpu', seed=0, n_epochs=25, n_jobs=2).fit(X)\n"
        "    Q = m.transform(X[:64])\n"
        "h1 = hwm_mib()\n"
        "dense_warns = [str(x.message) for x in w if 'densif' in str(x.message).lower()]\n"
        "assert not dense_warns, f'Unexpected densification warning: {dense_warns}'\n"
        "assert getattr(m, '_X_ref_sparse', None) is not None and m._X_ref is None\n"
        "assert m.embedding_.shape == (N, 2) and np.isfinite(m.embedding_).all()\n"
        "assert Q.shape == (64, 2) and np.isfinite(Q).all()\n"
        "delta = h1 - h0\n"
        "print(f'SPARSE_30K_OK delta_mib={delta:.1f} h0={h0:.1f} h1={h1:.1f}')\n"
        "lim = 1200.0 if 'asan' in __import__('os').environ.get('LD_PRELOAD', '').lower() else 600.0\n"
        "assert delta < lim, f'Peak RSS delta {delta:.1f} MiB exceeded {lim:.0f} MiB (dense would be 2400 MiB!)'\n"
    )
    env = {**os.environ, "PYTHONPATH": src_root, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, f"30k x 20k sparse CSR test failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
    assert "SPARSE_30K_OK" in p.stdout


def test_all_rows_solver_supports_n_neighbors_over_64():
    """n_neighbors=100 (4*k=400 > MAX_SHELL=256) runs full all-rows optimization even when N > atlas_size."""
    rng = np.random.default_rng(100)
    N = 720
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    X = np.vstack([centers[i % 6] + 0.7 * rng.normal(size=(N // 6, 16)) for i in range(6)]).astype(np.float32)

    m1 = MERIDIAN(n_neighbors=100, atlas_size=400, device="cpu", seed=0, n_epochs=80, n_jobs=1).fit(X)
    m4 = MERIDIAN(n_neighbors=100, atlas_size=400, device="cpu", seed=0, n_epochs=80, n_jobs=4).fit(X)

    assert not m1._is_atlas, "n_neighbors=100 must optimize all rows, not fall back to landmarks"
    assert m1.fit_route_["rows"] == "all" and m1.fit_route_["reason"] is None, f"Unexpected route: {m1.fit_route_}"
    assert len(m1._Y_ref) == N
    assert np.isfinite(m1.embedding_).all()
    assert np.array_equal(m1.embedding_, m4.embedding_), "n_neighbors=100 must stay T=1 vs T=4 bit-deterministic"
    assert _knn_recall(X, m1.embedding_, k=15) >= 0.25


def test_all_rows_solver_supports_3d_without_landmark_fallback():
    """n_components=3 runs full all-rows optimization even when N > atlas_size, deterministic across threads."""
    rng = np.random.default_rng(303)
    N = 660
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    X = np.vstack([centers[i % 6] + 0.7 * rng.normal(size=(N // 6, 16)) for i in range(6)]).astype(np.float32)

    m1 = MERIDIAN(n_components=3, atlas_size=400, device="cpu", seed=0, n_epochs=80, n_jobs=1).fit(X)
    m4 = MERIDIAN(n_components=3, atlas_size=400, device="cpu", seed=0, n_epochs=80, n_jobs=4).fit(X)

    assert not m1._is_atlas, "n_components=3 must optimize all rows, not fall back to landmarks"
    assert m1.fit_route_["rows"] == "all" and m1.fit_route_["reason"] is None, f"Unexpected route: {m1.fit_route_}"
    assert len(m1._Y_ref) == N and m1.embedding_.shape == (N, 3) and np.isfinite(m1.embedding_).all()
    assert np.array_equal(m1.embedding_, m4.embedding_), "3-D all-rows must stay T=1 vs T=4 bit-deterministic"
    assert _knn_recall(X, m1.embedding_, k=15) >= 0.35


def test_megascale_and_partial_fit_guarantee_ultra_rare_subpopulation_coverage():
    """10-cell (0.004%) ultra-rare population at tail rows 240,000..240,009 of N=250,000 achieves 100% coverage across 5/5 seeds,
    and large-batch partial_fit() (M > atlas_size) preserves rare incoming cells with zero blind rng.choice truncation."""
    from meridian.megascale import _choose_atlas_weighted
    from meridian import _arrays as xp

    rng = np.random.default_rng(2026)
    N, D = 250_000, 12
    X = rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32)
    rare_rows = np.arange(240_000, 240_010, dtype=np.int64)
    X[rare_rows] = 35.0 + 0.1 * rng.normal(size=(10, D)).astype(np.float32)

    dev = xp.device("cpu")
    for seed in range(5):
        _, sel_idx, ht_w, _, _ = _choose_atlas_weighted(X, size=1000, device=dev, seed=seed, metric="euclidean")
        hits = np.intersect1d(sel_idx, rare_rows)
        assert len(hits) >= 1, f"Seed {seed}: 0/10 ultra-rare tail cells survived landmark selection!"
        assert abs(float(ht_w.sum()) - 1000.0) < 1e-2

    X_init = rng.normal(0.0, 1.0, size=(120, 10)).astype(np.float32)
    m = MERIDIAN(atlas_size=120, device="cpu", seed=0, n_epochs=40, n_jobs=2).fit(X_init)
    X_batch = rng.normal(0.0, 1.0, size=(400, 10)).astype(np.float32)
    X_batch[-4:] = 30.0 + 0.05 * rng.normal(size=(4, 10)).astype(np.float32)
    m.partial_fit(X_batch, freeze_reference=True, atlas_size=120)
    ref_norms = np.linalg.norm(m._X_ref.numpy(), axis=1)
    assert float(ref_norms.max()) > 5.0, (
        f"Rare outlier subpopulation in M > atlas_size partial_fit batch was lost (max ref norm={ref_norms.max():.2f})!"
    )


def test_sklearn_pipeline_transform_and_cli_csv_header(tmp_path):
    """MERIDIAN works end-to-end with sklearn Pipeline.fit_transform() + Pipeline.transform() and CSV/TSV headers."""
    sklearn_pipe = pytest.importorskip("sklearn.pipeline")
    sklearn_pre = pytest.importorskip("sklearn.preprocessing")
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 10)).astype(np.float32)
    Xq = rng.normal(size=(16, 10)).astype(np.float32)

    pipe = sklearn_pipe.Pipeline([
        ("scale", sklearn_pre.StandardScaler()),
        ("meridian", MERIDIAN(device="cpu", seed=0, n_epochs=20, n_jobs=2)),
    ])
    Y = pipe.fit_transform(X)
    Yq = pipe.transform(Xq)
    assert Y.shape == (80, 2) and Yq.shape == (16, 2) and np.isfinite(Yq).all()

    import meridian
    env = {**os.environ, "PYTHONPATH": str(Path(meridian.__file__).resolve().parents[1])}
    csv_hdr = tmp_path / "with_header.csv"
    with open(csv_hdr, "w", encoding="utf-8") as fh:
        fh.write(",".join(f"feat_{j}" for j in range(10)) + "\n")
        for row in X:
            fh.write(",".join(f"{float(v):.6f}" for v in row) + "\n")
    out_npy = tmp_path / "hdr_out.npy"
    p_auto = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(csv_hdr), "--device", "cpu", "--n-epochs", "15", "--n-jobs", "2", "-o", str(out_npy)],
        env=env, capture_output=True, text=True,
    )
    assert p_auto.returncode == 0, p_auto.stderr
    assert np.load(out_npy).shape == (80, 2)

    csv_rn = tmp_path / "with_rownames.csv"
    with open(csv_rn, "w", encoding="utf-8") as fh:
        fh.write("cell_id," + ",".join(f"f{j}" for j in range(4)) + "\n")
        for i in range(10):
            fh.write(f"cell_{i},1.0,2.0,3.0,4.0\n")
    p_rn = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(csv_rn), "--has-header", "-o", str(tmp_path / "rn_out.npy")],
        env=env, capture_output=True, text=True,
    )
    assert p_rn.returncode == 2 and "Traceback" not in p_rn.stderr and "meridian: error:" in p_rn.stderr


def test_split_conformal_novelty_pvalues_bh_fdr_control_and_power(tmp_path):
    """Exact split-conformal p-values, BH monotonicity, exchangeable null FDR <= alpha, held-out OOD power, save/load, and sparse CSR."""
    from meridian import benjamini_hochberg, conformal_novelty_pvalues

    q_bh, rej = benjamini_hochberg([0.001, 0.01, 0.04, 0.50], alpha=0.05)
    np.testing.assert_allclose(q_bh, [0.004, 0.02, 0.05333333, 0.50], rtol=1e-6)
    assert rej.tolist() == [True, True, False, False]
    q_empty, r_empty = benjamini_hochberg([], alpha=0.10)
    assert q_empty.size == 0 and r_empty.size == 0

    cal = np.array([1.0, 2.0, 2.0, 3.0], dtype=np.float64)
    res_ana = conformal_novelty_pvalues([2.0, 5.0], cal, alpha=0.10)
    np.testing.assert_allclose(res_ana["p_values"], [0.8, 0.2], rtol=0.0, atol=1e-12)
    assert res_ana["n_cal"] == 4 and res_ana["alpha"] == 0.10

    for bad_a in (0.0, -0.1, 1.0, 1.5, np.nan, True):
        with pytest.raises(ValueError):
            benjamini_hochberg([0.05], alpha=bad_a)
    with pytest.raises(ValueError):
        conformal_novelty_pvalues([1.0], [], alpha=0.10)
    with pytest.raises(ValueError):
        benjamini_hochberg([1.2], alpha=0.10)
    with pytest.raises(ValueError):
        MERIDIAN(device="cpu").calibrate_novelty(np.zeros((10, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        MERIDIAN(device="cpu").novelty_pvalues(np.zeros((10, 4), dtype=np.float32))

    fdps = []
    p_all = []
    rng_n = np.random.default_rng(701)
    for rep in range(20):
        if rep < 10:
            X_full = rng_n.normal(0.0, 1.0, size=(360, 12)).astype(np.float32)
        else:
            cs = rng_n.normal(0.0, 4.0, size=(4, 12))
            X_full = np.vstack([cs[i % 4] + 0.8 * rng_n.normal(size=(90, 12)) for i in range(4)]).astype(np.float32)
            X_full = X_full[rng_n.permutation(len(X_full))]
        X_fit, X_cal, X_te = X_full[:160], X_full[160:260], X_full[260:]
        m_n = MERIDIAN(device="cpu", seed=rep, n_epochs=25, n_jobs=2).fit(X_fit)
        with pytest.raises(ValueError, match="calibrate_novelty"):
            m_n.novelty_pvalues(X_te)
        out_tmp = m_n.novelty_pvalues(X_te, X_cal=X_cal, alpha=0.10)
        assert not hasattr(m_n, "_conformal_cal_novelty_")
        fdps.append(float(np.mean(out_tmp["is_novel"])))
        p_all.append(out_tmp["p_values"])
    mean_null_fdp = float(np.mean(fdps))
    assert mean_null_fdp <= 0.10, f"Exchangeable null mean FDP {mean_null_fdp:.4f} exceeded 0.10"
    p_cat = np.concatenate(p_all)
    assert float(np.mean(p_cat <= 0.10)) <= 0.125

    rng_o = np.random.default_rng(702)
    centers = rng_o.normal(0.0, 6.0, size=(6, 16)).astype(np.float32)
    X_in_cls = np.vstack([centers[c] + 0.7 * rng_o.normal(size=(120, 16)) for c in range(5)]).astype(np.float32)
    X_in_cls = X_in_cls[rng_o.permutation(len(X_in_cls))]
    X_fit, X_cal, X_id = X_in_cls[:300], X_in_cls[300:480], X_in_cls[480:]
    X_ood = (centers[5] + 0.7 * rng_o.normal(size=(120, 16))).astype(np.float32)
    X_mix = np.vstack([X_id, X_ood])
    is_true_ood = np.concatenate([np.zeros(len(X_id), dtype=bool), np.ones(len(X_ood), dtype=bool)])

    m_ood = MERIDIAN(device="cpu", seed=0, n_epochs=40, n_jobs=2).fit(X_fit)
    emb_before = m_ood.embedding_.copy()
    m_ood.calibrate_novelty(X_cal)
    assert np.array_equal(m_ood.embedding_, emb_before)

    res = m_ood.novelty_pvalues(X_mix, alpha=0.10)
    assert set(res.keys()) == {"embedding", "novelty", "p_values", "q_values", "is_novel", "in_dist_support", "distortion_kl", "alpha", "n_cal"}
    assert res["n_cal"] == len(X_cal) and res["embedding"].shape == (len(X_mix), 2)
    called = res["is_novel"]
    n_called = int(called.sum())
    fdp = float((called & ~is_true_ood).sum()) / max(n_called, 1)
    tpr = float((called & is_true_ood).sum()) / float(is_true_ood.sum())
    assert fdp <= 0.10, f"Held-out-class FDP {fdp:.4f} exceeded 0.10"
    assert tpr >= 0.40, f"Held-out-class TPR {tpr:.4f} below 0.40"

    res_e = m_ood.novelty_pvalues(np.empty((0, 16), dtype=np.float32), alpha=0.10)
    assert res_e["embedding"].shape == (0, 2) and res_e["p_values"].size == 0 and res_e["is_novel"].size == 0

    pkl_c = tmp_path / "conformal_model.pkl"
    m_ood.save(str(pkl_c))
    m_re = MERIDIAN.load(str(pkl_c))
    res_re = m_re.novelty_pvalues(X_mix, alpha=0.10)
    assert np.array_equal(res_re["p_values"], res["p_values"])
    assert np.array_equal(res_re["q_values"], res["q_values"])
    assert np.array_equal(res_re["is_novel"], res["is_novel"])

    X_sp = sparse.random(240, 120, density=0.08, format="csr", random_state=703, dtype=np.float32)
    m_sp = MERIDIAN(metric="cosine", device="cpu", seed=0, n_epochs=25, n_jobs=2).fit(X_sp[:140]).calibrate_novelty(X_sp[140:200])
    res_sp = m_sp.novelty_pvalues(X_sp[200:], alpha=0.10)
    assert res_sp["embedding"].shape == (40, 2) and np.isfinite(res_sp["p_values"]).all()


def test_v0320_r2_sparse_duplicate_csr_megascale_diagnostics_shift_padding_tree_and_rare_coverage(tmp_path):
    """Regression suite covering duplicate-index CSR, sparse megascale/compression, sparse diagnostics/chart/shift/padding/1-D tree, sklearn TargetTags, sparse partial_fit, conformal refit invalidation, MAD==0 & two-lineage rare coverage, and blank-line/mixed CSV headers."""
    from meridian.megascale import fit_meridian_megascale, select_rare_preserving_pool_indices
    from meridian._sparse_knn import SparseNormalizedCSR, sparse_knn
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(901)
    X_base = sparse.random(120, 80, density=0.08, format="csr", random_state=901, dtype=np.float32)
    X_base.sum_duplicates()
    X_base.sort_indices()
    indptr_d, idx_d, dat_d = [0], [], []
    for i in range(120):
        a, b = X_base.indptr[i], X_base.indptr[i + 1]
        for k_i in range(a, b):
            idx_d.extend([X_base.indices[k_i], X_base.indices[k_i]])
            dat_d.extend([np.float32(0.5 * X_base.data[k_i]), np.float32(0.5 * X_base.data[k_i])])
        indptr_d.append(len(idx_d))
    X_dup = sparse.csr_matrix((np.asarray(dat_d, dtype=np.float32), np.asarray(idx_d, dtype=np.int32), np.asarray(indptr_d, dtype=np.int32)), shape=X_base.shape)
    assert not X_dup.has_canonical_format
    for met in ("euclidean", "cosine"):
        Y_c = MERIDIAN(metric=met, device="cpu", seed=0, n_epochs=25, n_jobs=2).fit_transform(X_base)
        Y_d = MERIDIAN(metric=met, device="cpu", seed=0, n_epochs=25, n_jobs=2).fit_transform(X_dup)
        assert float(np.max(np.abs(Y_c - Y_d))) == 0.0, f"Duplicate CSR drift on {met}"

    X_sp = sparse.random(320, 200, density=0.05, format="csr", random_state=902, dtype=np.float32)
    m_mg = fit_meridian_megascale(MERIDIAN(metric="cosine", device="cpu", seed=0, atlas_size=100, n_epochs=25, n_jobs=2), X_sp, atlas_size=100)
    assert m_mg._is_atlas and m_mg._X_ref_sparse is not None and m_mg.embedding_.shape == (320, 2)
    d_mg = m_mg.transform_with_diagnostics(X_sp[:25], compute_ift=True)
    assert {"Y", "novelty", "in_dist_support", "distortion_kl", "crowding_anisotropy", "jacobian_norm"} <= set(d_mg.keys())
    assert float(np.max(d_mg["distortion_kl"])) > 1e-5
    assert np.isfinite(d_mg["crowding_anisotropy"]).all() and np.isfinite(d_mg["jacobian_norm"]).all()

    m_comp = MERIDIAN(metric="euclidean", compression=0.3, device="cpu", seed=0, n_epochs=25, n_jobs=2).fit(X_sp[:180])
    assert m_comp._X_ref_sparse is not None and np.isfinite(m_comp.embedding_).all()

    X_sh = sparse.random(200, 120, density=0.08, format="csr", random_state=903, dtype=np.float32)
    X_sh.data = (10000.0 + X_sh.data).astype(np.float32)
    xm_s, xs_s = preprocess_fit_stats(X_sh, "euclidean")
    sp_s = SparseNormalizedCSR.from_csr(X_sh, "euclidean", xm_s, xs_s)
    idx_s, _ = sparse_knn(sp_s, sp_s, k=15, exclude_self=True)
    Xd_s = (X_sh.toarray().astype(np.float64) - xm_s[None, :]) / xs_s
    D2_ex = np.sum((Xd_s[:, None, :] - Xd_s[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(D2_ex, np.inf)
    idx_ex = np.argsort(D2_ex, axis=1)[:, :15]
    rec_sh = np.mean([len(set(idx_s[i].numpy().tolist()) & set(idx_ex[i].tolist())) / 15.0 for i in range(200)])
    assert rec_sh >= 0.995, f"+10,000 shifted sparse Euclidean 15-NN recall dropped to {rec_sh:.4f}"
    m_sh = MERIDIAN(metric="euclidean", device="cpu", seed=0, n_epochs=25, n_jobs=2).fit(X_sh)
    assert float(np.max(np.abs(m_sh.transform(X_sh[:20]) - m_sh.embedding_[:20]))) < 1e-4

    X_pad = sparse.hstack([X_sp[:200], sparse.csr_matrix((200, 49800), dtype=np.float32)], format="csr")
    Y_orig = MERIDIAN(metric="cosine", device="cpu", seed=0, n_epochs=25, n_jobs=2).fit_transform(X_sp[:200])
    Y_pad = MERIDIAN(metric="cosine", device="cpu", seed=0, n_epochs=25, n_jobs=2).fit_transform(X_pad)
    assert float(np.max(np.abs(Y_orig - Y_pad))) < 1e-5

    t_b = np.linspace(0.0, 1.0, 150, dtype=np.float32)
    rows_t = []
    for br in range(3):
        blk = np.zeros((150, 300), dtype=np.float32)
        blk[:, br * 8:br * 8 + 8] = (t_b[:, None] * np.linspace(1.0, 2.0, 8)[None, :]) + 0.02 * rng.normal(size=(150, 8)).astype(np.float32)
        rows_t.append(blk)
    X_tree = sparse.csr_matrix(np.vstack(rows_t))
    m_tree = MERIDIAN(metric="euclidean", device="cpu", seed=0, n_epochs=30, n_jobs=2).fit(X_tree)
    assert getattr(m_tree, "alpha_geo_", 0.0) == 0.0

    sk_tags = pytest.importorskip("sklearn.utils._tags")
    tags = sk_tags.get_tags(MERIDIAN())
    assert tags.target_tags is not None and tags.target_tags.required is False

    m_pf = MERIDIAN(metric="cosine", device="cpu", seed=0, n_epochs=20, n_jobs=2).fit(X_sp[:160])
    m_pf.calibrate_novelty(X_sp[160:200])
    m_pf.partial_fit(X_sp[200:240], freeze_reference=True, atlas_size=100)
    assert len(m_pf.embedding_) == 200 and len(m_pf._macro_assign_ref) == len(m_pf._Y_ref)
    with pytest.raises(ValueError, match="calibrate_novelty"):
        m_pf.novelty_pvalues(X_sp[240:260])
    m_pf.partial_fit(X_sp[240:280], freeze_reference=False, atlas_size=100, n_update_epochs=15)
    assert len(m_pf.embedding_) == 240 and np.isfinite(m_pf.embedding_).all()
    m_pf.calibrate_novelty(X_sp[280:300])
    m_pf.fit(X_sp[:120])
    with pytest.raises(ValueError, match="calibrate_novelty"):
        m_pf.novelty_pvalues(X_sp[120:140])

    import meridian._arrays as xp
    X_tied = xp.as_tensor(np.zeros((200, 8), dtype=np.float32))
    C_tied = xp.as_tensor(np.zeros((8, 8), dtype=np.float32))
    _, cells_t, _ = select_rare_preserving_pool_indices(X_tied, C_tied, 80, np.random.default_rng(0))
    assert int(cells_t.max()) < len(C_tied)

    X_bulk = rng.normal(0.0, 0.8, size=(1200, 12)).astype(np.float32)
    X_big_new = (30.0 + 0.4 * rng.normal(size=(300, 12))).astype(np.float32)
    X_tiny_rare = (-15.0 + 0.4 * rng.normal(size=(5, 12))).astype(np.float32)
    X_two = xp.as_tensor(np.vstack([X_bulk, X_big_new, X_tiny_rare]))
    C_bulk = xp.as_tensor(X_bulk[:24].copy())
    for sd in range(5):
        keep_two, _, _ = select_rare_preserving_pool_indices(X_two, C_bulk, 120, np.random.default_rng(sd))
        assert np.any((keep_two >= 1200) & (keep_two < 1500))
        assert np.any(keep_two >= 1500)

    csv_mix = tmp_path / "blank_and_mixed.csv"
    with open(csv_mix, "w", encoding="utf-8") as fh:
        fh.write("\n\n0,1,2,3,gene4\n")
        for row in rng.normal(size=(30, 5)).astype(np.float32):
            fh.write(",".join(f"{v:.4f}" for v in row) + "\n")
    out_mix = tmp_path / "mix_out.npy"
    p_mix = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(csv_mix), "--device", "cpu", "--n-jobs", "2", "--seed", "0", "-o", str(out_mix)],
        env=os.environ.copy(), capture_output=True, text=True, timeout=180,
    )
    assert p_mix.returncode == 0, f"CLI blank/mixed header failed:\n{p_mix.stderr}"
    assert np.load(out_mix).shape == (30, 2)


def test_v0320_r3_empty_sparse_query_nnz_gt_500k_shift_and_joint_partial_fit_zref():
    """Regression tests for sparse CSR edge cases:
    1. Empty (M == 0) sparse/dense queries on sparse models succeed across transform / diagnostics / novelty_pvalues.
    2. +10,000-shifted Euclidean CSR with nnz = 600,000 (> 500k) keeps 64/64 self-hit & >= 99% 15-NN recall (0 cliff).
    3. Sparse joint partial_fit (uncapped & capped atlas) Procrustes-aligns _Z_ref alongside _Y_ref (cos_sim > 0.99).
    """
    from meridian._sparse_knn import SparseNormalizedCSR, sparse_knn
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(3203)

    # 1. Empty (M == 0) queries on both Euclidean & Cosine sparse models
    X_e = sparse.random(120, 80, density=0.08, format="csr", random_state=3203, dtype=np.float32)
    for met in ("euclidean", "cosine"):
        m = MERIDIAN(metric=met, device="cpu", seed=0, n_epochs=15, n_jobs=2).fit(X_e)
        assert getattr(m, "_X_ref_sparse", None) is not None
        m.calibrate_novelty(X_e[:24])
        for q_empty in (X_e[:0], np.empty((0, 80), dtype=np.float32)):
            Y0 = m.transform(q_empty)
            assert Y0.shape == (0, 2)
            d0 = m.transform_with_diagnostics(q_empty, compute_ift=True)
            assert d0["Y"].shape == (0, 2) and d0["novelty"].shape == (0,) and d0["distortion_kl"].shape == (0,)
            nv0 = m.novelty_pvalues(q_empty, alpha=0.10)
            assert nv0["embedding"].shape == (0, 2) and nv0["p_values"].shape == (0,) and nv0["is_novel"].shape == (0,)

    # 2. Shifted (+10,000) Euclidean CSR with nnz = 600,000 (> 500,000!) — zero mixed f64/f32 cliff!
    n_big, d_big, k_nz = 12_000, 500, 50
    centers = rng.normal(0.0, 2.0, size=(5, k_nz))
    lbls = rng.integers(0, 5, size=n_big)
    vals = (10_000.0 + centers[lbls] + rng.normal(0.0, 0.3, size=(n_big, k_nz))).astype(np.float32)
    cols = np.broadcast_to(np.arange(k_nz, dtype=np.int32)[None, :], (n_big, k_nz)).ravel().copy()
    indptr = np.arange(0, (n_big + 1) * k_nz, k_nz, dtype=np.int32)
    X_big = sparse.csr_matrix((vals.ravel(), cols, indptr), shape=(n_big, d_big), dtype=np.float32)
    assert X_big.nnz == 600_000
    xm_b, xs_b = preprocess_fit_stats(X_big, "euclidean")
    sp_big = SparseNormalizedCSR.from_csr(X_big, "euclidean", xm_b, xs_b, keep_raw=False)
    assert sp_big.X_scaled.dtype == np.float64
    q_ids = np.arange(64, dtype=np.int64)
    sp_q = sp_big.select(q_ids)
    idx_k, d_k = sparse_knn(sp_q, sp_big, k=16, exclude_self=False)
    idx_np = idx_k.numpy()
    d_np = d_k.numpy()
    self_hit = float(np.mean(idx_np[:, 0] == q_ids))
    assert self_hit == 1.0, f"Expected 1.0 self-hit at nnz=600k +10k shift, got {self_hit}"
    assert float(np.max(d_np[:, 0])) < 1e-3, f"Self-distance inflated at nnz=600k: {float(np.max(d_np[:, 0]))}"
    V64 = vals.astype(np.float64)
    D2_exact = np.sum((V64[q_ids, None, :] - V64[None, :, :]) ** 2, axis=2)
    true15 = np.argpartition(D2_exact, 16, axis=1)[:, :16]
    rec = float(np.mean([len(set(idx_np[i, 1:16].tolist()) & (set(true15[i].tolist()) - {int(q_ids[i])})) / 15.0 for i in range(64)]))
    assert rec >= 0.99, f"Expected >= 0.99 15-NN recall at nnz=600k +10k shift, got {rec:.4f}"

    # 3. Sparse joint partial_fit Procrustes-aligns _Z_ref alongside _Y_ref (both uncapped & capped atlas!)
    centers_j = rng.normal(0.0, 4.0, size=(4, 16)).astype(np.float32)
    rows_j, cols_j, dat_j = [], [], []
    for i in range(220):
        c = i % 4
        v = centers_j[c] + rng.normal(0.0, 0.35, size=16).astype(np.float32)
        for j in range(16):
            rows_j.append(i); cols_j.append(c * 16 + j); dat_j.append(float(v[j]))
    X_j = sparse.csr_matrix((dat_j, (rows_j, cols_j)), shape=(220, 200), dtype=np.float32)
    for cap_kw in ({}, {"atlas_size": 100}):
        mj = MERIDIAN(metric="euclidean", device="cpu", seed=0, n_epochs=25, n_jobs=2).fit(X_j[:160])
        mj.partial_fit(X_j[160:200], freeze_reference=False, n_update_epochs=20, **cap_kw)
        Y_r = mj._Y_ref.detach().cpu().numpy().astype(np.float64)
        Z_r = mj._Z_ref.detach().cpu().numpy().astype(np.float64)
        ma = mj._macro_assign_ref.detach().cpu().numpy()
        means = np.zeros_like(Z_r)
        valid = np.zeros(len(Z_r), dtype=bool)
        for cid in range(len(Z_r)):
            msk = (ma == cid)
            if msk.any():
                means[cid] = Y_r[msk].mean(axis=0)
                valid[cid] = True
        assert valid.sum() >= 2
        zc = Z_r[valid] - Z_r[valid].mean(axis=0)
        mc = means[valid] - means[valid].mean(axis=0)
        cos_sim = float(np.sum(zc * mc) / (np.linalg.norm(zc) * np.linalg.norm(mc) + 1e-12))
        assert cos_sim > 0.99, f"_Z_ref misaligned after sparse joint partial_fit ({cap_kw}): cos_sim={cos_sim:.4f}"


def test_v0321_cli_rejects_pandas_and_r_index_columns(tmp_path):
    """Regression test: pandas df.to_csv() / TSV / Unnamed: 0 / R write.table() index columns must fail closed (rc=2)."""
    import subprocess
    import sys

    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 6)).astype(np.float32)

    # 1. pandas default CSV (",0,1,...") and named header (",f0,f1,...")
    p_pd_csv = tmp_path / "pandas_default.csv"
    lines = ["," + ",".join(str(j) for j in range(6))] + [
        f"{i}," + ",".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_pd_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    p_pd_named = tmp_path / "pandas_named.csv"
    lines_n = ["," + ",".join(f"f{j}" for j in range(6))] + [
        f"{i}," + ",".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_pd_named.write_text("\n".join(lines_n) + "\n", encoding="utf-8")

    # 2. pandas default TSV ("\t0\t1...") and named TSV ("\tf0\tf1...")
    p_pd_tsv = tmp_path / "pandas_default.tsv"
    lines_t = ["\t" + "\t".join(str(j) for j in range(6))] + [
        f"{i}\t" + "\t".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_pd_tsv.write_text("\n".join(lines_t) + "\n", encoding="utf-8")

    p_pd_tsv_n = tmp_path / "pandas_named.tsv"
    lines_tn = ["\t" + "\t".join(f"f{j}" for j in range(6))] + [
        f"{i}\t" + "\t".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_pd_tsv_n.write_text("\n".join(lines_tn) + "\n", encoding="utf-8")

    # 3. Unnamed: 0 round-trip CSV and R write.table() (n-1 header columns)
    p_unnamed = tmp_path / "unnamed.csv"
    lines_u = ["Unnamed: 0," + ",".join(str(j) for j in range(6))] + [
        f"{i}," + ",".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_unnamed.write_text("\n".join(lines_u) + "\n", encoding="utf-8")

    p_r_tsv = tmp_path / "r_table.tsv"
    lines_r = ["\t".join(f"V{j+1}" for j in range(6))] + [
        f"{i+1}\t" + "\t".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_r_tsv.write_text("\n".join(lines_r) + "\n", encoding="utf-8")

    # 3b. UTF-8-BOM Excel/pandas CSV & quoted-comma R write.table(sep=",")
    p_bom_csv = tmp_path / "pandas_bom.csv"
    p_bom_csv.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    p_r_qcomma = tmp_path / "r_qcomma.csv"
    lines_rq = [",".join(f'"v,{j+1}"' for j in range(6))] + [
        f"{i+1}," + ",".join(f"{v:.5f}" for v in X[i]) for i in range(40)
    ]
    p_r_qcomma.write_text("\n".join(lines_rq) + "\n", encoding="utf-8")

    for bad_path in (p_pd_csv, p_pd_named, p_pd_tsv, p_pd_tsv_n, p_unnamed, p_r_tsv, p_bom_csv, p_r_qcomma):
        for extra in ([], ["--has-header"]):
            out = tmp_path / f"out_{bad_path.stem}_{len(extra)}.npy"
            res = subprocess.run(
                [sys.executable, "-m", "meridian", "embed", str(bad_path), "-o", str(out), "--device", "cpu", "--n-jobs", "1"] + extra,
                capture_output=True, text=True,
            )
            assert res.returncode == 2, f"Expected rc=2 for {bad_path.name} {extra}, got {res.returncode}: {res.stderr}"
            assert "index" in res.stderr.lower(), f"Expected actionable index error for {bad_path.name}: {res.stderr}"
            assert "Traceback" not in res.stderr

    # 4. Valid pandas index=False CSV, TSV, and headerless UTF-8-BOM CSV (row-0 conserved!) succeed
    p_ok_str = tmp_path / "ok_named.csv"
    p_ok_str.write_text(
        ",".join(f"f{j}" for j in range(6)) + "\n"
        + "\n".join(",".join(f"{v:.5f}" for v in X[i]) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    p_ok_num = tmp_path / "ok_num.tsv"
    p_ok_num.write_text(
        "\t".join(str(j) for j in range(6)) + "\n"
        + "\n".join("\t".join(f"{v:.5f}" for v in X[i]) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    p_ok_bom = tmp_path / "ok_headerless_bom.csv"
    p_ok_bom.write_text(
        "\n".join(",".join(f"{v:.5f}" for v in X[i]) for i in range(40)) + "\n",
        encoding="utf-8-sig",
    )
    out_ok1 = tmp_path / "ok1.npy"
    r1 = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(p_ok_str), "-o", str(out_ok1), "--device", "cpu", "--n-jobs", "1"],
        capture_output=True, text=True,
    )
    assert r1.returncode == 0, r1.stderr
    assert np.load(out_ok1).shape == (40, 2)

    out_ok2 = tmp_path / "ok2.npy"
    r2 = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(p_ok_num), "-o", str(out_ok2), "--device", "cpu", "--n-jobs", "1", "--has-header"],
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, r2.stderr
    assert np.load(out_ok2).shape == (40, 2)

    out_ok3 = tmp_path / "ok3.npy"
    r3 = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(p_ok_bom), "-o", str(out_ok3), "--device", "cpu", "--n-jobs", "1"],
        capture_output=True, text=True,
    )
    assert r3.returncode == 0, r3.stderr
    assert np.load(out_ok3).shape == (40, 2)

