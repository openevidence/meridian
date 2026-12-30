"""PyTorch-free regression tests for v0.31.0 CLI, HPC read-only Numba cache, AnnData graphs, and n_jobs/sklearn compatibility."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from meridian import MERIDIAN, _host, embed_anndata


def test_cli_embed_and_transform_h5ad_and_npy(tmp_path):
    """CLI `meridian embed` and `meridian transform` run cleanly on .h5ad and .npy with HDF5 round-trip."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(31)
    X = rng.normal(size=(80, 16)).astype(np.float32)
    X_q = rng.normal(size=(20, 16)).astype(np.float32)

    in_h5 = tmp_path / "sample.h5ad"
    out_h5 = tmp_path / "out.h5ad"
    q_h5 = tmp_path / "query.h5ad"
    q_out_h5 = tmp_path / "query_out.h5ad"
    in_npy = tmp_path / "sample.npy"
    out_npy = tmp_path / "out.npy"
    mdl_p = tmp_path / "model.pkl"

    np.save(in_npy, X)
    ad = anndata.AnnData(X=np.zeros((80, 4), dtype=np.float32))
    ad.obsm["X_pca"] = X
    ad.write_h5ad(in_h5)

    ad_q = anndata.AnnData(X=np.zeros((20, 4), dtype=np.float32))
    ad_q.obsm["X_pca"] = X_q
    ad_q.write_h5ad(q_h5)

    import meridian
    env = {**os.environ, "PYTHONPATH": str(Path(meridian.__file__).resolve().parents[1])}
    p1 = subprocess.run(
        [
            sys.executable, "-m", "meridian", "embed",
            str(in_h5), "--use-rep", "X_pca", "--device", "cpu",
            "--n-jobs", "2", "--n-epochs", "40", "--seed", "7",
            "--save-model", str(mdl_p), "-o", str(out_h5),
        ],
        env=env, capture_output=True, text=True,
    )
    assert p1.returncode == 0, f"CLI embed (.h5ad) failed: {p1.stderr}"
    ad_out = anndata.read_h5ad(out_h5)
    assert "X_meridian" in ad_out.obsm and ad_out.obsm["X_meridian"].shape == (80, 2)
    assert np.isfinite(ad_out.obsm["X_meridian"]).all()
    assert "meridian_provenance" in ad_out.uns and len(ad_out.uns["meridian_provenance"]["input_sha256"]) == 64

    p_npy = subprocess.run(
        [
            sys.executable, "-m", "meridian", "embed",
            str(in_npy), "--device", "cpu", "--n-jobs", "2",
            "--n-epochs", "40", "--seed", "7", "-o", str(out_npy),
        ],
        env=env, capture_output=True, text=True,
    )
    assert p_npy.returncode == 0, f"CLI embed (.npy) failed: {p_npy.stderr}"
    Y_npy = np.load(out_npy)
    assert np.array_equal(Y_npy, ad_out.obsm["X_meridian"])

    p2 = subprocess.run(
        [
            sys.executable, "-m", "meridian", "transform",
            str(q_h5), "--load-model", str(mdl_p), "--use-rep", "X_pca",
            "--diagnostics-prefix", "meridian_", "--n-jobs", "2", "-o", str(q_out_h5),
        ],
        env=env, capture_output=True, text=True,
    )
    assert p2.returncode == 0, f"CLI transform failed: {p2.stderr}"
    ad_qo = anndata.read_h5ad(q_out_h5)
    assert ad_qo.obsm["X_meridian"].shape == (20, 2) and np.isfinite(ad_qo.obsm["X_meridian"]).all()
    assert "meridian_novelty" in ad_qo.obs


def test_readonly_0555_portable_numba_4_concurrent_processes(tmp_path):
    """Portable Numba mode on chmod a-w (0555) site-packages with NUMBA_CACHE_DIR unset succeeds across 4 concurrent processes."""
    import meridian
    from meridian._numba_cache import is_writable_dir
    src_pkg = Path(meridian.__file__).resolve().parent
    ro_root = tmp_path / "ro_site"
    ro_pkg = ro_root / "meridian"
    shutil.copytree(
        src_pkg, ro_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi", "*.so", "*.pyd"),
    )
    for root_d, dirs, files in os.walk(ro_pkg, topdown=False):
        for fn in files:
            os.chmod(os.path.join(root_d, fn), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(root_d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.chmod(ro_root, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    assert not is_writable_dir(str(ro_pkg)), "0555 package dir must be detected as read-only"
    script = (
        "import numpy as np; "
        "from meridian import MERIDIAN, _host; "
        "assert not _host.available(), 'must exercise portable Numba path'; "
        "X = np.random.default_rng(0).standard_normal((120, 12)).astype(np.float32); "
        "Y = MERIDIAN(device='cpu', seed=3, n_epochs=30, n_jobs=1).fit_transform(X); "
        "assert Y.shape == (120, 2) and np.isfinite(Y).all(); "
        "print(f'{float(np.abs(Y).mean()):.6f}')"
    )
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_CACHE_DIR"}
    env["PYTHONPATH"] = str(ro_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"

    try:
        procs = [
            subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(4)
        ]
        outs = []
        for p in procs:
            so, se = p.communicate(timeout=180)
            assert p.returncode == 0, f"Read-only concurrent portable Numba failed (rc={p.returncode}):\n{se}"
            outs.append(so.strip())
        vals = [float(o) for o in outs]
        assert max(abs(v - vals[0]) for v in vals) <= 1e-4, f"Non-deterministic outputs across 4 concurrent procs: {vals}"
    finally:
        os.chmod(ro_root, 0o755)
        for root_d, dirs, files in os.walk(ro_pkg):
            os.chmod(root_d, 0o755)
            for fn in files:
                os.chmod(os.path.join(root_d, fn), 0o644)


def test_embed_anndata_connectivities_smart_obsm_backed_guard_and_h5ad_roundtrip(tmp_path):
    """embed_anndata handles BBKNN/WNN connectivities-only graphs, prefers X_ventris over raw X, guards backed='r', & round-trips h5ad."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(17)
    N = 100
    X_low = rng.normal(size=(N, 12)).astype(np.float32)

    from scipy.spatial.distance import cdist
    D = cdist(X_low, X_low)
    rows, cols, vals = [], [], []
    for i in range(N):
        nbrs = np.argsort(D[i])[1:16]
        for j in nbrs:
            w = float(np.exp(-D[i, j] / (np.median(D[i, nbrs]) + 1e-6)))
            rows.append(i); cols.append(int(j)); vals.append(w)
    conn = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=np.float32)
    conn = conn.maximum(conn.T)

    ad_bbknn = anndata.AnnData(X=np.zeros((N, 5), dtype=np.float32))
    ad_bbknn.obsp["connectivities"] = conn
    embed_anndata(ad_bbknn, neighbors_key="neighbors", device="cpu", seed=0, n_epochs=40)
    assert ad_bbknn.obsm["X_meridian"].shape == (N, 2) and np.isfinite(ad_bbknn.obsm["X_meridian"]).all()
    assert "connectivities" in ad_bbknn.uns["meridian"]["params"]["source"]
    p_bbknn = tmp_path / "bbknn_out.h5ad"
    ad_bbknn.write_h5ad(p_bbknn)
    assert anndata.read_h5ad(p_bbknn).obsm["X_meridian"].shape == (N, 2)

    ad_int = anndata.AnnData(X=sparse.csr_matrix((N, 50), dtype=np.float32))
    ad_int.obsm["X_ventris"] = X_low
    embed_anndata(ad_int, device="cpu", seed=0, n_epochs=40)
    assert ad_int.uns["meridian"]["params"]["source"] == "obsm:X_ventris"
    assert ad_int.obsm["X_meridian"].shape == (N, 2) and np.isfinite(ad_int.obsm["X_meridian"]).all()

    p_bk = tmp_path / "backed_ro.h5ad"
    ad_int.write_h5ad(p_bk)
    ad_ro = anndata.read_h5ad(p_bk, backed="r")
    try:
        with pytest.raises(ValueError, match="backed"):
            embed_anndata(ad_ro, device="cpu", seed=0, n_epochs=20)
        ad_cp = embed_anndata(ad_ro, copy=True, device="cpu", seed=0, n_epochs=20)
        assert ad_cp.obsm["X_meridian"].shape == (N, 2) and np.isfinite(ad_cp.obsm["X_meridian"]).all()
    finally:
        ad_ro.file.close()


def test_n_jobs_thread_cap_determinism_and_sklearn_estimator_compat():
    """n_jobs caps worker threads strictly, preserves bit-exact T=1 vs T=4 determinism, & supports sklearn clone/Pipeline."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 14)).astype(np.float32)

    with _host.use_threads(1, n_rows=10000):
        assert _host.workers() == 1
    with _host.use_threads(2, n_rows=10000):
        assert _host.workers() <= 2
    saved_env = {k: os.environ.pop(k, None) for k in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}
    try:
        assert _host.resolve_threads(None, n_rows=2000) <= 2
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v

    m1 = MERIDIAN(device="cpu", seed=5, n_epochs=40, n_jobs=1)
    m4 = MERIDIAN(device="cpu", seed=5, n_epochs=40, n_jobs=4)
    Y1 = m1.fit_transform(X)
    Y4 = m4.fit_transform(X)
    assert np.array_equal(Y1, Y4), f"n_jobs=1 vs n_jobs=4 drift: {float(np.abs(Y1 - Y4).max())}"

    with pytest.raises(ValueError, match="n_jobs"):
        MERIDIAN(n_jobs=0)
    with pytest.raises(ValueError, match="n_jobs"):
        MERIDIAN(n_jobs=-2)

    params = m1.get_params()
    assert params["n_jobs"] == 1 and params["n_neighbors"] == 15 and params["device"] == "cpu"
    m1.set_params(n_jobs=2, n_neighbors=10)
    assert m1.n_jobs == 2 and m1.n_neighbors == 10

    sk_base = pytest.importorskip("sklearn.base")
    sk_pipe = pytest.importorskip("sklearn.pipeline")
    cloned = sk_base.clone(m1)
    assert cloned.n_jobs == 2 and cloned.n_neighbors == 10 and cloned is not m1
    pipe = sk_pipe.Pipeline([("meridian", MERIDIAN(device="cpu", seed=5, n_epochs=30, n_jobs=2))])
    Yp = pipe.fit_transform(X)
    assert Yp.shape == (240, 2) and np.isfinite(Yp).all()


def test_n_jobs_caps_fresh_process_portable_and_precomputed(tmp_path):
    """Fresh-process portable Numba and precomputed graph fits strictly cap xp & numba threads to n_jobs."""
    import meridian
    src_root = str(Path(meridian.__file__).resolve().parents[1])
    # 1. Fresh-process precomputed graph with n_jobs=2
    code_pre = (
        "import numpy as np; from scipy import sparse; "
        "from meridian import MERIDIAN, _host; "
        "from meridian._native import api as xp; "
        "rng = np.random.default_rng(1); N = 80; X = rng.normal(size=(N, 10)).astype('f'); "
        "from scipy.spatial.distance import cdist; D = cdist(X, X); "
        "rr, cc, vv = [], [], []; "
        "[ (rr.append(i), cc.append(int(j)), vv.append(float(D[i,j]))) for i in range(N) for j in np.argsort(D[i])[1:12] ]; "
        "G = sparse.csr_matrix((vv, (rr, cc)), shape=(N, N), dtype=np.float32); "
        "seen = []; orig = xp.get_num_threads; "
        "xp.get_num_threads = lambda: (seen.append(orig()), seen[-1])[1]; "
        "MERIDIAN(metric='precomputed', device='cpu', seed=0, n_epochs=20, n_jobs=2).fit_transform(G); "
        "import numba; "
        "assert seen and max(seen) <= 2, f'xp threads exceeded 2: {seen}'; "
        "print('PRE_OK', max(seen), numba.get_num_threads())"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}
    env["PYTHONPATH"] = src_root
    p_pre = subprocess.run([sys.executable, "-c", code_pre], env=env, capture_output=True, text=True, timeout=120)
    assert p_pre.returncode == 0, f"Precomputed n_jobs cap failed:\n{p_pre.stderr}"
    assert "PRE_OK" in p_pre.stdout

    # 2. Fresh-process portable mode (_host.available() == False) with n_jobs=2
    code_port = (
        "import numpy as np\n"
        "from meridian import MERIDIAN, _host\n"
        "_host.available = lambda: False\n"
        "from meridian._native import api as xp\n"
        "seen_xp, seen_nb = [], []\n"
        "orig = xp.get_num_threads\n"
        "def spy():\n"
        "  t = orig(); seen_xp.append(t)\n"
        "  import sys; nb = sys.modules.get('numba')\n"
        "  if nb is not None: seen_nb.append(int(nb.get_num_threads()))\n"
        "  return t\n"
        "xp.get_num_threads = spy; "
        "X = np.random.default_rng(2).normal(size=(80, 10)).astype('f'); "
        "MERIDIAN(device='cpu', seed=0, n_epochs=20, n_jobs=2).fit_transform(X); "
        "assert seen_xp and max(seen_xp) <= 2, f'portable xp threads exceeded 2: {seen_xp}'; "
        "assert seen_nb and max(seen_nb) <= 2, f'portable numba threads exceeded 2: {seen_nb}'; "
        "print('PORT_OK', max(seen_xp), max(seen_nb))"
    )
    p_port = subprocess.run([sys.executable, "-c", code_port], env=env, capture_output=True, text=True, timeout=120)
    assert p_port.returncode == 0, f"Portable n_jobs cap failed:\n{p_port.stderr}"
    assert "PORT_OK" in p_port.stdout

    # 3. Tightened set_params validation & nested non-existent NUMBA_CACHE_DIR
    m = MERIDIAN()
    for bad in ({"n_neighbors": 0}, {"grid_size": 2}, {"compression": 1.5}, {"n_macro": 1}, {"n_epochs": 0}, {"atlas_size": 2}):
        with pytest.raises(ValueError):
            m.set_params(**bad)
    from meridian._numba_cache import is_writable_dir
    nested = tmp_path / "deep" / "nested" / "numba_cache"
    assert is_writable_dir(str(nested))


def test_connectivities_scale_invariance_quality_and_large_float64():
    """_connectivities_to_distances is strictly scale-invariant (0.0 diff for 100x), handles 1e50 float64, and avoids 1e-6 collapse."""
    from meridian.anndata import _connectivities_to_distances
    rng = np.random.default_rng(9)
    N = 180
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    X = np.vstack([centers[i % 6] + 0.6 * rng.normal(size=(N // 6, 16)) for i in range(6)]).astype(np.float32)
    from scipy.spatial.distance import cdist
    D = cdist(X, X)
    rr, cc, vv = [], [], []
    for i in range(N):
        nbrs = np.argsort(D[i])[1:16]
        d0 = float(D[i, nbrs[0]])
        sig = float(np.median(D[i, nbrs]) - d0) + 1e-6
        for j in nbrs:
            w = float(np.exp(-max(0.0, float(D[i, j]) - d0) / sig))
            rr.append(i); cc.append(int(j)); vv.append(w)
    conn = sparse.csr_matrix((vv, (rr, cc)), shape=(N, N), dtype=np.float32)
    conn = conn.maximum(conn.T)
    d1 = _connectivities_to_distances(conn)
    d100 = _connectivities_to_distances(conn.astype(np.float64) * 100.0)
    assert float(d1.data.min()) >= 0.69  # log(2) ~ 0.693, zero 1e-6 spike!
    assert float(np.abs(d1.data - d100.data).max()) == 0.0
    Y1 = MERIDIAN(metric="precomputed", device="cpu", seed=0, n_epochs=40, n_jobs=2).fit_transform(d1)
    Y100 = MERIDIAN(metric="precomputed", device="cpu", seed=0, n_epochs=40, n_jobs=2).fit_transform(d100)
    assert np.array_equal(Y1, Y100)
    # Finite large float64 dense weights (1e50) must NOT overflow to inf!
    big = np.zeros((10, 10), dtype=np.float64)
    big[0, 1] = 1e50
    big[1, 0] = 0.5e50
    d_big = _connectivities_to_distances(big)
    assert np.isfinite(d_big.data).all() and float(d_big.data.min()) >= 0.69


def test_cli_error_ux_key_added_diagnostics_and_pbx_h5ad_guard(tmp_path):
    """CLI exits cleanly (code 2, zero tracebacks) on errors, honors --key-added & --diagnostics-prefix on .npy->.h5ad, and blocks cross-file .pbx -> .h5ad."""
    anndata = pytest.importorskip("anndata")
    import meridian
    from tests.test_pbx_ingestion import _write_synthetic_pbx
    env = {**os.environ, "PYTHONPATH": str(Path(meridian.__file__).resolve().parents[1])}

    # 1. Clean error UX (no raw traceback!) on missing file, bad extension, corrupt .npy, bad flags
    for bad_args in (
        ["embed", str(tmp_path / "missing.npy"), "-o", str(tmp_path / "o.npy")],
        ["embed", str(tmp_path / "missing.npy"), "-o", str(tmp_path / "o.parquet")],
        ["embed", str(tmp_path / "missing.npy"), "--n-jobs", "0", "-o", str(tmp_path / "o.npy")],
    ):
        p = subprocess.run([sys.executable, "-m", "meridian", *bad_args], env=env, capture_output=True, text=True)
        assert p.returncode == 2, f"Expected rc=2 for {bad_args}, got {p.returncode}: {p.stderr}"
        assert "Traceback" not in p.stderr and "meridian: error:" in p.stderr

    bad_npy = tmp_path / "corrupt.npy"
    bad_npy.write_bytes(b"not a valid npy file at all")
    p_bad = subprocess.run([sys.executable, "-m", "meridian", "embed", str(bad_npy), "-o", str(tmp_path / "o.npy")], env=env, capture_output=True, text=True)
    assert p_bad.returncode == 2 and "Traceback" not in p_bad.stderr

    # 2. --key-added & --diagnostics-prefix honored on .npy -> .h5ad!
    rng = np.random.default_rng(77)
    X = rng.normal(size=(60, 10)).astype(np.float32)
    Xq = rng.normal(size=(16, 10)).astype(np.float32)
    in_npy, q_npy = tmp_path / "x.npy", tmp_path / "xq.npy"
    np.save(in_npy, X); np.save(q_npy, Xq)
    mdl = tmp_path / "m.pkl"
    out_h5, q_h5 = tmp_path / "x_custom.h5ad", tmp_path / "xq_custom.h5ad"
    p1 = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(in_npy), "--key-added", "X_custom", "--device", "cpu", "--n-epochs", "20", "--n-jobs", "2", "--save-model", str(mdl), "-o", str(out_h5)],
        env=env, capture_output=True, text=True,
    )
    assert p1.returncode == 0, p1.stderr
    assert "X_custom" in anndata.read_h5ad(out_h5).obsm
    p2 = subprocess.run(
        [sys.executable, "-m", "meridian", "transform", str(q_npy), "--load-model", str(mdl), "--key-added", "X_custom", "--diagnostics-prefix", "diag_", "--n-jobs", "2", "-o", str(q_h5)],
        env=env, capture_output=True, text=True,
    )
    assert p2.returncode == 0, p2.stderr
    ad_q = anndata.read_h5ad(q_h5)
    assert "X_custom" in ad_q.obsm and "diag_novelty" in ad_q.obs

    # 3. Cross-file .pbx -> .h5ad transform MUST fail closed identically to .npy!
    pbx1 = tmp_path / "ref.pbx"
    pbx2 = tmp_path / "other.pbx"
    c1 = sparse.random(64, 16, density=0.3, format="csr", random_state=1, dtype=np.float32)
    c2 = sparse.random(32, 16, density=0.3, format="csr", random_state=9, dtype=np.float32)
    l1 = np.random.default_rng(1).normal(size=(64, 12)).astype(np.float32)
    l2 = np.random.default_rng(9).normal(size=(32, 12)).astype(np.float32)
    _write_synthetic_pbx(pbx1, c1, latent=l1)
    _write_synthetic_pbx(pbx2, c2, latent=l2)
    mdl_pbx = tmp_path / "m_pbx.pkl"
    p_fit = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(pbx1), "--device", "cpu", "--n-epochs", "20", "--n-jobs", "2", "--save-model", str(mdl_pbx), "-o", str(tmp_path / "ref.h5ad")],
        env=env, capture_output=True, text=True,
    )
    assert p_fit.returncode == 0, p_fit.stderr
    # 3a. Same-file .pbx -> .h5ad CLI transform & direct embed_anndata(pbx1, model=...) MUST succeed!
    p_same = subprocess.run(
        [sys.executable, "-m", "meridian", "transform", str(pbx1), "--load-model", str(mdl_pbx), "-o", str(tmp_path / "same_q.h5ad")],
        env=env, capture_output=True, text=True,
    )
    assert p_same.returncode == 0, f"Same-file .pbx -> .h5ad failed: {p_same.stderr}"
    assert anndata.read_h5ad(tmp_path / "same_q.h5ad").obsm["X_meridian"].shape == (64, 2)
    m_loaded = MERIDIAN.load(str(mdl_pbx))
    ad_same = embed_anndata(str(pbx1), model=m_loaded, copy=True)
    assert ad_same.obsm["X_meridian"].shape == (64, 2)

    # 3b. Cross-file .pbx -> .h5ad transform MUST fail closed identically to .npy (and clean op name)!
    p_xfile = subprocess.run(
        [sys.executable, "-m", "meridian", "transform", str(pbx2), "--load-model", str(mdl_pbx), "-o", str(tmp_path / "bad_q.h5ad")],
        env=env, capture_output=True, text=True,
    )
    assert p_xfile.returncode == 2 and "Traceback" not in p_xfile.stderr and "cell/latent" in p_xfile.stderr and "()()" not in p_xfile.stderr

    # 4. .h5ad -> .npz transform MUST preserve --key-added AND all 3 --diagnostics-prefix arrays!
    ad_qh5 = anndata.AnnData(X=np.zeros((16, 4), dtype=np.float32))
    ad_qh5.obsm["X_pca"] = Xq
    qh5_p = tmp_path / "q_in.h5ad"
    ad_qh5.write_h5ad(qh5_p)
    q_npz = tmp_path / "q_from_h5.npz"
    p_h5npz = subprocess.run(
        [sys.executable, "-m", "meridian", "transform", str(qh5_p), "--load-model", str(mdl), "--use-rep", "X_pca", "--key-added", "X_mykey", "--diagnostics-prefix", "diag_", "--n-jobs", "2", "-o", str(q_npz)],
        env=env, capture_output=True, text=True,
    )
    assert p_h5npz.returncode == 0, p_h5npz.stderr
    assert set(np.load(q_npz).files) == {"X_mykey", "diag_novelty", "diag_in_dist_support", "diag_distortion_kl"}

    # 5. --use-rep on .pbx -> .npy MUST be honored (bogus fails rc=2; X embeds counts matching .h5ad)!
    p_pbx_bogus = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(pbx1), "--use-rep", "NONEXISTENT", "--device", "cpu", "--n-epochs", "10", "-o", str(tmp_path / "pbx_bogus.npy")],
        env=env, capture_output=True, text=True,
    )
    assert p_pbx_bogus.returncode == 2 and "Traceback" not in p_pbx_bogus.stderr
    p_pbx_x_npy = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(pbx1), "--use-rep", "X", "--device", "cpu", "--seed", "0", "--n-epochs", "20", "--n-jobs", "2", "-o", str(tmp_path / "pbx_X.npy")],
        env=env, capture_output=True, text=True,
    )
    p_pbx_x_h5 = subprocess.run(
        [sys.executable, "-m", "meridian", "embed", str(pbx1), "--use-rep", "X", "--device", "cpu", "--seed", "0", "--n-epochs", "20", "--n-jobs", "2", "-o", str(tmp_path / "pbx_X.h5ad")],
        env=env, capture_output=True, text=True,
    )
    assert p_pbx_x_npy.returncode == 0 and p_pbx_x_h5.returncode == 0
    assert np.array_equal(np.load(tmp_path / "pbx_X.npy"), anndata.read_h5ad(tmp_path / "pbx_X.h5ad").obsm["X_meridian"])

    # 6. Corrupt .pkl and corrupt .npz exit cleanly (rc=2, zero raw tracebacks)!
    bad_pkl = tmp_path / "corrupt.pkl"; bad_pkl.write_bytes(b"not a pickle file")
    bad_npz = tmp_path / "corrupt.npz"; bad_npz.write_bytes(b"not a zip archive")
    p_bp = subprocess.run([sys.executable, "-m", "meridian", "transform", str(q_npy), "--load-model", str(bad_pkl), "-o", str(tmp_path / "o1.npy")], env=env, capture_output=True, text=True)
    p_bz = subprocess.run([sys.executable, "-m", "meridian", "embed", str(bad_npz), "-o", str(tmp_path / "o2.npy")], env=env, capture_output=True, text=True)
    assert p_bp.returncode == 2 and "Traceback" not in p_bp.stderr and "meridian: error:" in p_bp.stderr
    assert p_bz.returncode == 2 and "Traceback" not in p_bz.stderr and "meridian: error:" in p_bz.stderr
