import pickle
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._atlas import fit_atlas_sinkhorn_gamma
from meridian.megascale import fit_meridian_megascale
from meridian.ood import fit_ood_state, place_queries_with_diagnostics


def test_fit_atlas_sinkhorn_gamma_exact_eb_formula_and_degenerate_guards():
    # Degenerate small / empty graphs return 0.0 cleanly
    assert fit_atlas_sinkhorn_gamma(torch.zeros((3, 2), dtype=torch.long), torch.ones((3, 2))) == 0.0
    assert fit_atlas_sinkhorn_gamma(torch.zeros((10, 0), dtype=torch.long), torch.ones((10, 0))) == 0.0

    # Perfectly regular cycle graph: every node has identical inbound occupancy -> CV_0 == 0 -> gamma == 0.0
    n = 32
    idx_cyc = torch.stack([
        (torch.arange(n) + 1) % n,
        (torch.arange(n) - 1) % n,
        (torch.arange(n) + 2) % n,
        (torch.arange(n) - 2) % n,
    ], dim=1)
    d_cyc = torch.tensor([[1.0, 1.0, 2.0, 2.0]] * n, dtype=torch.float32)
    g_cyc = fit_atlas_sinkhorn_gamma(idx_cyc, d_cyc)
    assert abs(g_cyc) < 1e-6, f"Expected 0.0 on symmetric cycle, got {g_cyc}"

    # Strong hub graph (all nodes point to node 0 with small distance) -> high CV_0 -> gamma close to 1
    idx_hub = torch.zeros((64, 4), dtype=torch.long)
    idx_hub[:, 1] = 1
    idx_hub[:, 2] = (torch.arange(64) + 2) % 64
    idx_hub[:, 3] = (torch.arange(64) + 3) % 64
    d_hub = torch.tensor([[0.1, 0.2, 1.0, 1.2]] * 64, dtype=torch.float32)
    g_hub = fit_atlas_sinkhorn_gamma(idx_hub, d_hub)
    assert 0.7 < g_hub < 1.0, f"Expected high gamma on hub graph, got {g_hub}"


def test_coord_eq_fixes_float32_cancellation_on_euclidean_and_cosine():
    rng = np.random.default_rng(7)
    X_ref = torch.as_tensor(rng.normal(0.0, 1.0, (200, 32)), dtype=torch.float32)
    Y_ref = torch.as_tensor(rng.normal(0.0, 2.0, (200, 2)), dtype=torch.float32)
    # Simulate float32 ||a||^2 + ||b||^2 - 2 a.b cancellation: exact self-match at col 0 with noisy d = 2e-3
    idx = torch.arange(200, dtype=torch.long).unsqueeze(1).repeat(1, 8)
    for j in range(1, 8):
        idx[:, j] = (torch.arange(200) + j) % 200
    d_noisy = torch.full((200, 8), 1.0, dtype=torch.float32)
    d_noisy[:, 0] = 2e-3  # > 1e-12 cancellation error

    f_dual = torch.linspace(-5.0, 5.0, 200, dtype=torch.float32)
    dev_state = {
        "X_ref": X_ref,
        "Y_ref": Y_ref,
        "Z_ref": Y_ref[:16],
        "macro_centroids": X_ref[:16],
        "sinkhorn_dual": f_dual,
        "sinkhorn_gamma": 0.7,
        "shift_ref": torch.zeros_like(Y_ref),
    }
    ood_state = fit_ood_state(idx, torch.ones_like(d_noisy))
    out_exact = place_queries_with_diagnostics(
        X_ref, idx, d_noisy, dev_state, ood_state, 1.0, 1.0,
        n_newton=1, return_diagnostics=True, compute_ift=False,
    )
    # With exact coord_eq zeroing d[:, 0] = 0.0, exact self-matches get identical placement regardless of f_dual!
    dev_state_zero = dict(dev_state, sinkhorn_dual=torch.zeros_like(f_dual))
    out_nodual = place_queries_with_diagnostics(
        X_ref, idx, d_noisy, dev_state_zero, ood_state, 1.0, 1.0,
        n_newton=1, return_diagnostics=True, compute_ift=False,
    )
    assert torch.allclose(out_exact["Y"], out_nodual["Y"], atol=1e-6)
    assert torch.isfinite(out_exact["Y"]).all()

    # Cosine-normalized exact self-match also triggers coord_eq cleanly
    X_cos = X_ref / X_ref.norm(dim=1, keepdim=True)
    dev_cos = dict(dev_state, X_ref=X_cos)
    dev_cos_zero = dict(dev_state_zero, X_ref=X_cos)
    o_c1 = place_queries_with_diagnostics(X_cos, idx, d_noisy, dev_cos, ood_state, 1.0, 1.0, n_newton=1, return_diagnostics=False, compute_ift=False)
    o_c2 = place_queries_with_diagnostics(X_cos, idx, d_noisy, dev_cos_zero, ood_state, 1.0, 1.0, n_newton=1, return_diagnostics=False, compute_ift=False)
    assert torch.allclose(o_c1["Y"], o_c2["Y"], atol=1e-6)


def test_sinkhorn_gamma_save_load_roundtrip_legacy_fallback_and_partial_fit(tmp_path):
    rng = np.random.default_rng(13)
    X = rng.normal(0.0, 1.0, (1200, 16)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=400, n_epochs=40), X, atlas_size=400)
    assert getattr(m, "_sinkhorn_dual", None) is not None
    g_fit = float(getattr(m, "_sinkhorn_gamma", -1.0))
    assert 0.0 < g_fit < 1.0

    # Save / load roundtrip preserves exact _sinkhorn_gamma and identical transform()
    ckpt = tmp_path / "m_v017.pkl"
    m.save(str(ckpt))
    m_loaded = MERIDIAN.load(str(ckpt))
    assert float(m_loaded._sinkhorn_gamma) == pytest.approx(g_fit, rel=0.0, abs=1e-12)
    Xq = rng.normal(0.0, 1.0, (50, 16)).astype(np.float32)
    np.testing.assert_allclose(m.transform(Xq), m_loaded.transform(Xq), atol=1e-6)

    # Legacy checkpoint lacking _sinkhorn_gamma falls back cleanly to 0.5
    raw = pickle.loads(ckpt.read_bytes())
    raw.pop("_sinkhorn_gamma", None)
    legacy = tmp_path / "m_legacy.pkl"
    legacy.write_bytes(pickle.dumps(raw))
    m_leg = MERIDIAN.load(str(legacy))
    st_leg = m_leg._get_dev_state(torch.device("cpu"))
    assert st_leg["sinkhorn_gamma"] == 0.5
    assert np.isfinite(m_leg.transform(Xq)).all()

    # Frozen partial_fit keeps ref_drift == 0.0 and clears/keeps sinkhorn consistent on joint partial_fit
    Y0 = m.embedding_.copy()
    m.partial_fit(Xq, freeze_reference=True)
    assert np.array_equal(m.embedding_[: len(X)], Y0)
    m_j = MERIDIAN.load(str(ckpt))
    old_dual_j = m_j._sinkhorn_dual.clone()
    m_j.partial_fit(Xq, freeze_reference=False, n_update_epochs=10)
    assert m_j._sinkhorn_dual is not None and len(m_j._sinkhorn_dual) == len(m_j._X_ref)
    assert not torch.equal(m_j._sinkhorn_dual, old_dual_j)
    assert 0.0 < float(m_j._sinkhorn_gamma) < 1.0


def test_coord_eq_all_columns_duplicate_symmetry_and_non_col0_self_match():
    rng = np.random.default_rng(11)
    X_bg = torch.as_tensor(rng.normal(0.0, 1.0, (48, 16)), dtype=torch.float32)
    base = torch.as_tensor(rng.normal(1e3, 1.0, (1, 16)), dtype=torch.float32)
    X_ref = torch.cat([base, base, X_bg], dim=0)
    Y_ref = torch.as_tensor(rng.normal(0.0, 1.0, (50, 2)), dtype=torch.float32)
    Y_a = Y_ref.clone()
    Y_a[0] = torch.tensor([10.0, 0.0])
    Y_a[1] = torch.tensor([-10.0, 0.0])
    Y_b = Y_a.clone()
    Y_b[0], Y_b[1] = Y_a[1].clone(), Y_a[0].clone()

    # Duplicate copies in cols 0 and 1 both suffer identical float32 cancellation > 0
    idx_dup = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    d_dup = torch.tensor([[2e-3, 2e-3, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5]], dtype=torch.float32)
    d_exact = d_dup.clone()
    d_exact[0, :2] = 0.0
    ood_state = fit_ood_state(
        torch.arange(50).unsqueeze(1).repeat(1, 8),
        torch.full((50, 8), 5.0, dtype=torch.float32),
    )
    st_a = {
        "X_ref": X_ref, "Y_ref": Y_a, "Z_ref": Y_a[:8],
        "macro_centroids": X_ref[:8], "shift_ref": torch.zeros_like(Y_a),
    }
    st_b = dict(st_a, Y_ref=Y_b, Z_ref=Y_b[:8])
    out_a = place_queries_with_diagnostics(base, idx_dup, d_dup, st_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    out_b = place_queries_with_diagnostics(base, idx_dup, d_dup, st_b, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    out_ex = place_queries_with_diagnostics(base, idx_dup, d_exact, st_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    # Swapping two identical reference rows must leave placement and novelty invariant
    assert torch.allclose(out_a["Y"], out_b["Y"], atol=1e-6)
    assert torch.allclose(out_a["Y"], out_ex["Y"], atol=1e-6)
    assert torch.allclose(out_a["novelty"], out_ex["novelty"], atol=1e-6)

    # Exact self-match displaced to column 3 (with d[:, 0] > 0) must still be zeroed,
    # bypassing Sinkhorn scaling and selecting its macro patch for triangle distortion_kl.
    idx_nc0 = torch.tensor([[2, 3, 4, 0, 5, 6, 7, 8]], dtype=torch.long)
    d_nc0 = torch.tensor([[1e-3, 1.1e-3, 1.2e-3, 2e-3, 5.0, 5.1, 5.2, 5.3]], dtype=torch.float32)
    f_dual = torch.linspace(-5.0, 5.0, 50, dtype=torch.float32)
    macro_assign = torch.zeros(50, dtype=torch.long)
    macro_assign[0] = 1
    D_macro = torch.tensor([[0.0, 10.0], [10.0, 0.0]], dtype=torch.float32)
    st_nc0 = {
        "X_ref": X_ref, "Y_ref": Y_ref, "Z_ref": Y_ref[:2],
        "D_macro": D_macro, "macro_assign": macro_assign,
        "m_tilde": torch.tensor([0.5, 0.5], dtype=torch.float32),
        "sinkhorn_dual": f_dual, "sinkhorn_gamma": 0.8,
        "shift_ref": torch.zeros_like(Y_ref),
    }
    st_nc0_nodual = dict(st_nc0, sinkhorn_dual=torch.zeros_like(f_dual))
    idx_col0 = torch.tensor([[0, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    d_col0 = torch.tensor([[0.0, 1e-3, 1.1e-3, 1.2e-3, 5.0, 5.1, 5.2, 5.3]], dtype=torch.float32)
    o1 = place_queries_with_diagnostics(base, idx_nc0, d_nc0, st_nc0, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o2 = place_queries_with_diagnostics(base, idx_nc0, d_nc0, st_nc0_nodual, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o_ex = place_queries_with_diagnostics(base, idx_col0, d_col0, st_nc0, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.allclose(o1["Y"], o2["Y"], atol=1e-6)
    assert torch.allclose(o1["Y"], o_ex["Y"], atol=1e-6)
    assert torch.allclose(o1["distortion_kl"], o_ex["distortion_kl"], atol=1e-3)

    # Edge cases: 1D features preserve duplicate symmetry, zero-width k=1 does not IndexError, NaN never matches
    st_1d_a = dict(st_a, X_ref=X_ref[:, :1], macro_centroids=X_ref[:8, :1])
    st_1d_b = dict(st_b, X_ref=X_ref[:, :1], macro_centroids=X_ref[:8, :1])
    o_1d_a = place_queries_with_diagnostics(base[:, :1], idx_dup, d_dup, st_1d_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    o_1d_b = place_queries_with_diagnostics(base[:, :1], idx_dup, d_dup, st_1d_b, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    assert torch.allclose(o_1d_a["Y"], o_1d_b["Y"], atol=1e-6)
    st_0d = dict(st_a, X_ref=X_ref[:, :0], macro_centroids=None)
    o_0d = place_queries_with_diagnostics(base[:, :0], idx_dup[:, :1], d_dup[:, :1], st_0d, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.isfinite(o_0d["Y"]).all()
    X_nan = X_ref.clone()
    X_nan[0, 0] = float("nan")
    q_nan = base.clone()
    q_nan[0, 0] = float("nan")
    st_nan = dict(st_a, X_ref=X_nan)
    o_nan = place_queries_with_diagnostics(q_nan, idx_dup[:, :1], d_dup[:, :1], st_nan, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o_pos = place_queries_with_diagnostics(base + 9.0, idx_dup[:, :1], d_dup[:, :1], st_a, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.allclose(o_nan["novelty"], o_pos["novelty"], atol=1e-6)


@pytest.mark.parametrize("metric,shift", [("euclidean", 1e3), ("cosine", 0.0), ("correlation", 0.0)])
def test_transform_duplicate_ref_row_permutation_symmetry(metric, shift):
    for seed in range(6):
        rng = np.random.default_rng(seed)
        base = rng.standard_normal(32).astype(np.float32) + shift
        X_bg = rng.standard_normal((50, 32)).astype(np.float32) + shift
        X = np.vstack([base, base, X_bg]).astype(np.float32)
        m = MERIDIAN(device="cpu", n_neighbors=10, metric=metric, n_epochs=20, seed=0)._fit_reference(X, atlas=False)           # its reference may hold equal rows
        Y_a = m._Y_ref.clone()
        Y_a[0] = torch.tensor([10.0, 0.0], dtype=Y_a.dtype)
        Y_a[1] = torch.tensor([-10.0, 0.0], dtype=Y_a.dtype)
        Y_b = Y_a.clone()
        Y_b[0], Y_b[1] = Y_a[1].clone(), Y_a[0].clone()
        m._Y_ref = Y_a
        m._dev_cache = None
        ya = m.transform(X[:1])
        m._Y_ref = Y_b
        m._dev_cache = None
        yb = m.transform(X[:1])
        np.testing.assert_allclose(ya, yb, atol=1e-5)


def test_sparse_zero_col0_cancellation_gate_chunked_and_near_miss():
    # 1) Distant neighbors sharing col 0 == 0.0 (and far OOD queries whose norm overflows
    #    float32) must be rejected by the cancellation bound without ever gathering X_ref.
    rng = np.random.default_rng(19)
    N, M, D = 200, 64, 1024
    X_np = rng.poisson(0.05, size=(N + M, D)).astype(np.float32)
    X_np[:, 0] = 0.0
    X_np[:, 1] = np.maximum(X_np[:, 1], 1.0)
    X_ref_base = torch.from_numpy(X_np[:N])
    X_q = torch.from_numpy(X_np[N:])
    Y_ref = torch.from_numpy(rng.normal(0.0, 1.0, (N, 2)).astype(np.float32))

    class _CountingRef(torch.Tensor):
        gather_calls = 0

        def __getitem__(self, key):
            type(self).gather_calls += 1
            return super().__getitem__(key)

    X_ref_counted = X_ref_base.as_subclass(_CountingRef)
    _CountingRef.gather_calls = 0
    idx1 = torch.arange(M, dtype=torch.long).unsqueeze(1)
    d1 = torch.full((M, 1), 2.5, dtype=torch.float32)
    ood1 = fit_ood_state(
        torch.arange(N).unsqueeze(1).repeat(1, 2),
        torch.full((N, 2), 2.5, dtype=torch.float32),
    )
    st1 = {
        "X_ref": X_ref_counted, "Y_ref": Y_ref, "Z_ref": Y_ref[:8],
        "macro_centroids": X_ref_base[:8], "shift_ref": torch.zeros_like(Y_ref),
    }
    # k=1 skips MLS (which itself gathers X_ref) so any X_ref gather would come only from exact-match checking.
    out_distant = place_queries_with_diagnostics(
        X_q, idx1, d1, st1, ood1, 1.0, 1.0, n_newton=1, return_diagnostics=True, compute_ift=False
    )
    assert _CountingRef.gather_calls == 0
    assert torch.isfinite(out_distant["Y"]).all()

    X_far = X_q * 1e25
    d_far = torch.full((M, 1), 1e25, dtype=torch.float32)
    out_far = place_queries_with_diagnostics(
        X_far, idx1, d_far, st1, ood1, 1.0, 1.0, n_newton=1, return_diagnostics=True, compute_ift=False
    )
    assert _CountingRef.gather_calls == 0
    assert torch.isfinite(out_far["Y"]).all()

    # 2) Multi-chunk candidate verification (> (1 << 20) // D = 1024 candidate pairs):
    #    exact zero-col-0 duplicates within tol are zeroed bit-identically to d == 0
    #    (preserving swap symmetry), while near-miss non-exact neighbors within tol are NOT zeroed.
    B_mc, k_mc = 80, 16  # 1280 candidate pairs > pair_chunk=1024 at D=1024
    X_mc = X_ref_base[:B_mc].clone()
    near_miss = X_mc.clone()
    near_miss[:, 1] += 1e-4
    X_ref_mc = torch.cat([X_mc, X_mc, near_miss], dim=0)
    N_mc = len(X_ref_mc)
    Y_mc_a = torch.zeros((N_mc, 2), dtype=torch.float32)
    Y_mc_a[:B_mc] = torch.tensor([10.0, 0.0])
    Y_mc_a[B_mc:2 * B_mc] = torch.tensor([-10.0, 0.0])
    Y_mc_a[2 * B_mc:] = torch.tensor([0.0, 2.0])
    Y_mc_b = Y_mc_a.clone()
    Y_mc_b[:B_mc], Y_mc_b[B_mc:2 * B_mc] = Y_mc_a[B_mc:2 * B_mc].clone(), Y_mc_a[:B_mc].clone()

    rows_ar = torch.arange(B_mc, dtype=torch.long)
    idx_mc = torch.empty((B_mc, k_mc), dtype=torch.long)
    for c in range(k_mc):
        idx_mc[:, c] = 2 * B_mc + rows_ar
    idx_mc[:, 2] = rows_ar
    idx_mc[:, 5] = B_mc + rows_ar
    # All 1280 pairs have positive distance well inside float32 cancellation bound tol
    d_mc = torch.full((B_mc, k_mc), 1e-3, dtype=torch.float32)
    d_mc_exact = d_mc.clone()
    d_mc_exact[:, 2] = 0.0
    d_mc_exact[:, 5] = 0.0

    ood_mc = fit_ood_state(
        torch.arange(N_mc).unsqueeze(1).repeat(1, k_mc),
        torch.full((N_mc, k_mc), 5.0, dtype=torch.float32),
    )
    st_mc_a = {
        "X_ref": X_ref_mc, "Y_ref": Y_mc_a, "Z_ref": Y_mc_a[2 * B_mc:2 * B_mc + 8],
        "macro_centroids": X_ref_mc[:8], "shift_ref": torch.zeros_like(Y_mc_a),
    }
    st_mc_b = dict(st_mc_a, Y_ref=Y_mc_b)
    o_a = place_queries_with_diagnostics(X_mc, idx_mc, d_mc, st_mc_a, ood_mc, 1.0, 1.0, n_newton=10, compute_ift=False)
    o_b = place_queries_with_diagnostics(X_mc, idx_mc, d_mc, st_mc_b, ood_mc, 1.0, 1.0, n_newton=10, compute_ift=False)
    o_ex = place_queries_with_diagnostics(X_mc, idx_mc, d_mc_exact, st_mc_a, ood_mc, 1.0, 1.0, n_newton=10, compute_ift=False)
    assert torch.equal(o_a["Y"], o_ex["Y"])
    assert torch.equal(o_a["novelty"], o_ex["novelty"])
    assert torch.allclose(o_a["Y"], o_b["Y"], atol=1e-4)

    # 3) Near-miss only (all columns are near_miss, 0 < d <= tol): must NOT be zeroed
    idx_nm = (2 * B_mc + rows_ar).unsqueeze(1).repeat(1, k_mc)
    d_nm = torch.full((B_mc, k_mc), 1e-3, dtype=torch.float32)
    o_nm = place_queries_with_diagnostics(X_mc, idx_nm, d_nm, st_mc_a, ood_mc, 1.0, 1.0, n_newton=1, compute_ift=False)
    o_nm_zero = place_queries_with_diagnostics(
        X_mc, idx_nm, torch.zeros_like(d_nm), st_mc_a, ood_mc, 1.0, 1.0, n_newton=1, compute_ift=False
    )
    assert not torch.allclose(o_nm["novelty"], o_nm_zero["novelty"], atol=1e-6)
    assert float((d_nm > 0.0).all().item()) == 1.0  # caller input not mutated


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "correlation"])
@pytest.mark.parametrize("use_atlas", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_transform_sparse_zero_col0_duplicates_direct_and_atlas(metric, use_atlas, device):
    rng = np.random.default_rng(23)
    D = 64
    N = 96 if use_atlas else 56
    X = rng.poisson(0.05, size=(N, D)).astype(np.float32)
    X[:, 0] = 0.0
    # Guarantee non-constant rows for cosine / correlation while keeping col 0 identically 0
    X[:, 1] += 1.0
    X[:, 2] += rng.uniform(0.1, 2.0, size=N).astype(np.float32)
    X[1] = X[0].copy()

    kwargs = dict(device=device, n_neighbors=10, metric=metric, n_epochs=20, seed=0)
    if use_atlas:
        kwargs["atlas_size"] = 48
    m = MERIDIAN(**kwargs)
    if use_atlas:                                                                       # these models may hold equal rows, which a fit over every row joins
        fit_meridian_megascale(m, X, atlas_size=48)
        assert getattr(m, "_is_atlas", False) is True
        from meridian._metrics import normalize_rows_float32
        X_norm = torch.from_numpy(normalize_rows_float32(X, metric, m._x_mean, m._x_scale))
        diffs = (X_norm - m._X_ref[0:1]).abs().amax(dim=1)
        r0 = int(diffs.argmin().item())
        assert float(diffs[r0].item()) == 0.0
        m._X_ref[1] = m._X_ref[0].clone()
        m._ivf_assign[1] = m._ivf_assign[0]
        q_row = X[r0:r0 + 1]
    else:
        m._fit_reference(X, atlas=False)
        q_row = X[:1]

    Y_a = m._Y_ref.clone()
    Y_a[0] = torch.tensor([10.0, 0.0], dtype=Y_a.dtype)
    Y_a[1] = torch.tensor([-10.0, 0.0], dtype=Y_a.dtype)
    Y_b = Y_a.clone()
    Y_b[0], Y_b[1] = Y_a[1].clone(), Y_a[0].clone()
    m._Y_ref = Y_a
    m._dev_cache = None
    ya = m.transform(q_row)
    m._Y_ref = Y_b
    m._dev_cache = None
    yb = m.transform(q_row)
    np.testing.assert_allclose(ya, yb, atol=1e-5)
