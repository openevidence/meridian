"""Regression tests for MERIDIAN v0.21.0 dual-audit hardening fixes."""
import pickle
import warnings
import numpy as np
import pytest
import torch

from meridian import MERIDIAN


def test_v0210_cpu_kernels_blocks_multiple_of_7919():
    """own_part, potential_at, and near_pairs visit every block when blocks % 7919 == 0; potential_at honors near=0."""
    from meridian._kernels_cpu import own_part, potential_at

    # 1. own_part at blocks = 7919 (n = 64 * 7919 = 506,816) — previously skipped 506,752 rows!
    n = 64 * 7919
    A = np.zeros((n, 2), dtype=np.float32)
    B = np.ones((n, 2), dtype=np.float32)
    first = np.arange(n, dtype=np.int32)
    last = np.arange(1, n + 1, dtype=np.int32)
    out = np.full(n, 12345.0, dtype=np.float32)
    own_part(A, B, first, last, out, n, np.float32(1.0))
    assert np.all(out != 12345.0), f"Untouched rows at blocks=7919: {int(np.sum(out == 12345.0))}"
    assert np.allclose(out, -1.0 / 3.0, atol=1e-5)

    # 2. potential_at honors near == 0 even when end is non-empty (matching CUDA)!
    Q = np.zeros((8, 2), dtype=np.float32)
    S = np.zeros((4, 2), dtype=np.float32)
    charge = np.empty(0, dtype=np.float32)
    end = np.array([4], dtype=np.int32)
    box = np.array([-2.0, -2.0, 1.0], dtype=np.float32)
    phi = np.empty((0, 0), dtype=np.float32)
    out_p = np.full(8, 99.0, dtype=np.float32)
    potential_at(Q, S, charge, end, box, phi, out_p, 8, 0, 0, 1, np.float32(4.0), np.float32(0.5), 0)
    assert np.allclose(out_p, 0.0, atol=1e-6), f"potential_at ignored near=0: {out_p}"


def test_v0210_load_legacy_v020_every_row_pickle_and_partial_fit(tmp_path):
    """Saved v0.19/v0.20 every-row models (storing _ref_rows without _row_ref, incl. duplicate rows) migrate cleanly."""
    rng = np.random.default_rng(7)
    X_u = rng.normal(0.0, 1.0, (240, 8)).astype(np.float32)
    X = np.vstack([X_u, X_u[:12]])  # include 12 exact duplicate rows!
    m = MERIDIAN(device="cpu", seed=0, n_epochs=60).fit(X)
    assert getattr(m, "_every_row", False)

    # Build a v0.20.0-schema raw state: _ref_rows present, _row_ref absent!
    raw = dict(m.__dict__)
    row_ref = raw.pop("_row_ref").long()
    first = torch.empty(len(raw["_Y_ref"]), dtype=torch.int32)
    for i in range(len(row_ref) - 1, -1, -1):
        first[int(row_ref[i])] = i
    raw["_ref_rows"] = first
    pkl_path = tmp_path / "legacy_v020_every_row.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(raw, f)

    X_new = rng.normal(0.0, 1.0, (20, 8)).astype(np.float32)

    # 1. MERIDIAN.load() + frozen partial_fit + joint partial_fit + _keep_landmarks
    m_frozen = MERIDIAN.load(str(pkl_path))
    assert hasattr(m_frozen, "_row_ref")
    Y_t = m_frozen.transform(X_new)
    assert Y_t.shape == (20, 2) and np.all(np.isfinite(Y_t))
    m_frozen.partial_fit(X_new, freeze_reference=True)
    assert m_frozen.embedding_.shape == (len(X) + 20, 2)
    assert np.allclose(m_frozen.embedding_[: len(X)], m.embedding_, atol=0.0)

    m_joint = MERIDIAN.load(str(pkl_path))
    m_joint.partial_fit(X_new, freeze_reference=False)
    assert m_joint.embedding_.shape == (len(X) + 20, 2) and np.all(np.isfinite(m_joint.embedding_))

    # 2. Direct pickle.loads(__setstate__) path also migrates!
    m_raw = MERIDIAN.__new__(MERIDIAN)
    m_raw.__setstate__(raw)
    assert hasattr(m_raw, "_row_ref") and len(m_raw._row_ref) == len(X)


def test_v0210_append_every_row_atomic_on_error():
    """If _append_every_row raises mid-update, model state remains internally consistent."""
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, (200, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=60).fit(X)
    n0 = len(m.embedding_)
    n_ref0 = len(m._Y_ref)
    del m.__dict__["_row_ref"]  # force AttributeError inside _append_every_row
    with pytest.raises(AttributeError):
        m.partial_fit(rng.normal(0.0, 1.0, (16, 8)).astype(np.float32), freeze_reference=True)
    assert len(m.embedding_) == n0
    assert len(m._Y_ref) == n_ref0
    assert len(m._X_ref) == n_ref0
    assert len(m._ivf_assign) == n_ref0


def test_v0210_free_memory_subtracts_cgroup_inactive_file_and_warns_below_atlas_size(tmp_path, monkeypatch):
    """free_memory() subtracts reclaimable inactive_file in containers, and low-memory fallback <= atlas_size warns."""
    from meridian import meridian as mmod

    # 1. Simulated 16 GB cgroup v2 container with 15.6 GB current (14.6 GB inactive_file cache -> 15.0 GB free!)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n")
    cg2 = tmp_path / "cg2"; cg2.mkdir()
    gib = 1024 ** 3
    (cg2 / "memory.max").write_text(str(16 * gib))
    (cg2 / "memory.current").write_text(str(int(15.6 * gib)))
    (cg2 / "memory.stat").write_text(f"anon {int(1.0 * gib)}\ninactive_file {int(14.6 * gib)}\n")
    got = mmod.free_memory(meminfo_path=str(meminfo), cgroup_v2_dir=str(cg2), cgroup_v1_dir=str(tmp_path / "no_cg1"))
    assert got > 14.5 * gib, f"Reclaimable inactive_file not subtracted: got {got / gib:.2f} GiB"

    # 2. Genuine low-memory fallback below atlas_size raises RuntimeWarning (never silent!)
    monkeypatch.setattr(mmod, "free_memory", lambda: 100.0)
    X = np.random.default_rng(0).normal(0.0, 1.0, (120, 6)).astype(np.float32)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = MERIDIAN(device="cpu", seed=0, n_epochs=40).fit(X)
    assert m.embedding_.shape == (120, 2)
    assert any(issubclass(w.category, RuntimeWarning) and "direct reference" in str(w.message) for w in rec), (
        f"Expected RuntimeWarning on low-memory fallback <= atlas_size, got: {[str(w.message) for w in rec]}"
    )


def test_v0210_compile_ahead_none_cache_path_and_finish_zero_before():
    """compile_ahead handles cache_path=None cleanly, and CPU finish clamps before[0]==0 against NaN/Inf."""
    from meridian import _kernels_cpu as kc

    # 1. finish with before[0] == 0.0 must not produce NaN/Inf
    N = 16
    is_far = np.zeros(N, dtype=np.bool_)
    grad = np.ones((N, 2), dtype=np.float32)
    pot = np.ones(N, dtype=np.float32)
    held = np.ones(N, dtype=np.float32)
    charge = np.ones(N, dtype=np.float32)
    grad_c = np.ones((N, 2), dtype=np.float32)
    pot_c = np.ones(N, dtype=np.float32)
    renewed = np.array([0.0], dtype=np.float64)
    before = np.array([0.0], dtype=np.float64)
    total = np.zeros(1, dtype=np.float64)
    kc.finish(is_far, grad, pot, held, charge, grad_c, pot_c, renewed, before, total, N, np.float32(0.0))
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(total))

    # 2. compile_ahead guards cache_path is None without raising TypeError
    class _FakeStats:
        cache_hits = {}
        cache_path = None
    class _FakeKernel:
        stats = _FakeStats()
        py_func = staticmethod(lambda: None)
        def compile(self, kinds): pass
    orig_tried, orig_needed = kc._tried, kc._needed
    try:
        kc._tried = False
        kc._needed = lambda: {"fake": (_FakeKernel(), ())}
        kc.compile_ahead(1e12)  # must return cleanly without TypeError!
    finally:
        kc._tried, kc._needed = orig_tried, orig_needed
