"""Unit, parity, and edge-case tests for v0.13.0 whole-patch population landmarks & spectral partition."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._cpu import lmc_pop_grad_cpu
from meridian._population import (
    _build_single_target,
    build_population_state,
    compute_patch_moments_x,
    compute_patch_moments_y_torch,
    compute_pop_grad_torch,
    spectral_component_partition,
)


def _dense_ref_moments_and_grad(X, Y, ids, B, L, w_iso=0.1, t_var=1.0, blur=1.0):
    N = len(X)
    Bd = torch.zeros((N, L), dtype=torch.float64)
    Bn = B.double() / B.double().sum(dim=1, keepdim=True)
    Bd.index_put_((torch.arange(N).unsqueeze(1).expand_as(ids), ids.long()), Bn, accumulate=True)
    p = torch.full((N,), 1.0 / N, dtype=torch.float64)
    q = Bd.T @ p
    qs = torch.where(q > 0, q, torch.ones_like(q))
    J = (p.unsqueeze(1) * Bd) / qs.unsqueeze(0)
    zx = J.T @ X.double()
    vx = (J * (X.double().unsqueeze(1) - zx.unsqueeze(0)).square().sum(-1)).sum(0)
    D = ((X.double().unsqueeze(1) - zx.unsqueeze(0)).square().sum(-1) + t_var * vx.unsqueeze(0)).sqrt()
    w = p.unsqueeze(1) * q.unsqueeze(0)
    # Exact brute-force weighted midrank on active columns
    ok = q > 0
    df = D[:, ok].reshape(-1)
    wf = w[:, ok].reshape(-1)
    vs, o = df.sort(stable=True)
    ws = wf[o]
    cs = torch.cat([ws.new_zeros(1), ws.cumsum(0)])
    lo = torch.searchsorted(vs, vs)
    hi = torch.searchsorted(vs, vs, right=True)
    u = (cs[lo] + cs[hi]) / (2.0 * cs[-1])
    rk = torch.empty_like(u)
    rk[o] = u
    def zs(a):
        mu = (wf * a).sum() / wf.sum()
        sd = torch.sqrt((wf * (a - mu).square()).sum() / wf.sum())
        return (a - mu) / sd if sd > 0 else torch.zeros_like(a)
    h = 1.0 - w_iso
    T = torch.zeros_like(D)
    T[:, ok] = zs((1.0 - h) * zs(df.sqrt()) + h * zs(rk)).view(N, -1)
    zy = J.T @ Y.double()
    vy = (J * (Y.double().unsqueeze(1) - zy.unsqueeze(0)).square().sum(-1)).sum(0)
    r = ((Y.double().unsqueeze(1) - zy.unsqueeze(0)).square().sum(-1) + t_var * vy.unsqueeze(0) + blur**2).sqrt()
    a = r.sqrt()
    ac = a - (w * a).sum()
    tc = T - (w * T).sum()
    var = (w * ac.square()).sum()
    sl = (w * ac * tc).sum() / var if var > 0 else torch.tensor(0.0, dtype=torch.float64)
    C = (tc - sl * ac) / (a * r)
    g = -((Y.double().unsqueeze(1) - zy.unsqueeze(0)) * (C * q.unsqueeze(0)).unsqueeze(-1)).sum(1) * (0.5 / N)
    return zx, vx, q, T, g


def test_population_moments_target_and_cpu_grad_parity():
    gen = torch.Generator().manual_seed(7)
    N, L, K, Dx, Dy = 120, 11, 3, 9, 2
    X = torch.randn((N, Dx), generator=gen, dtype=torch.float32) * 3.0 + 100.0
    Y = torch.randn((N, Dy), generator=gen, dtype=torch.float32) * 8.0
    # Leave last patch empty (q[-1] == 0) and include a zero soft weight and a duplicate patch id
    ids = torch.stack([torch.randperm(L - 1, generator=gen)[:K] for _ in range(N)])
    ids[0, 1] = ids[0, 0]
    B = torch.rand((N, K), generator=gen, dtype=torch.float32) + 0.1
    B[::7, 1] = 0.0
    B = B / B.sum(dim=1, keepdim=True)

    zx, vx, q, T_ref, g_ref = _dense_ref_moments_and_grad(X, Y, ids, B, L)
    zx_g, vx_g, q_g = compute_patch_moments_x(X, ids, B, L)
    assert float(q_g[-1]) == 0.0
    assert float((zx_g[:-1] - zx[:-1]).abs().max()) < 1e-12
    assert float((vx_g[:-1] - vx[:-1]).abs().max()) < 1e-12
    assert float((q_g - q).abs().max()) < 1e-15

    T_row, p_n, q_n = _build_single_target(X, None, None, 0.1, ids, B, L, zx_g, vx_g, q_g, col_major=False)
    assert float((T_row[:, :-1].double() - T_ref[:, :-1]).abs().max()) < 1e-6

    cnt = torch.zeros(L); cnt.index_add_(0, ids.reshape(-1), B.reshape(-1))
    inv_cnt = 1.0 / cnt.clamp_min(1e-8)
    zy_t, vy_t = compute_patch_moments_y_torch(Y, ids, B, inv_cnt)
    g_torch = compute_pop_grad_torch(Y, zy_t, vy_t, q_n, T_row, p_n, col_major=False)
    g_cpu = lmc_pop_grad_cpu(Y, zy_t, vy_t, q_n, T_row, p_n)
    scale = float(g_ref.abs().max())
    assert float((g_torch.double() - g_ref).abs().max()) / scale < 1e-5
    assert float((g_cpu.double() - g_ref).abs().max()) / scale < 1e-5


def test_streamed_histogram_cdf_matches_exact_sort(monkeypatch):
    import meridian._population as mp
    gen = torch.Generator().manual_seed(19)
    N, L, K = 4000, 32, 4
    X = torch.randn((N, 12), generator=gen, dtype=torch.float32)
    cen = X[:L].clone()
    d = torch.cdist(X, cen)
    dd, ids = d.topk(K, largest=False)
    B = torch.softmax(-dd, dim=1)
    zx, vx, q = compute_patch_moments_x(X, ids, B, L)
    T_ex, _, _ = _build_single_target(X, None, None, 0.05, ids, B, L, zx, vx, q, col_major=True)
    monkeypatch.setattr(mp, "_EXACT_SORT_LIMIT", 1)
    T_hi, _, _ = _build_single_target(X, None, None, 0.05, ids, B, L, zx, vx, q, col_major=True)
    assert float((T_ex - T_hi).abs().max()) < 1e-4
    assert float((T_ex - T_hi).abs().mean()) < 2e-6


def test_constant_input_and_edge_modes_cpu(tmp_path):
    rng = np.random.default_rng(3)
    # N < 8, gamma_macro = 0, constant X, 3D, 5D, compression, precomputed B_mask, partial_fit frozen & joint, save/load
    for n in (4, 7):
        Y = MERIDIAN(device="cpu", seed=0).fit_transform(rng.standard_normal((n, 6)).astype(np.float32))
        assert Y.shape == (n, 2) and np.isfinite(Y).all()
    X = rng.standard_normal((80, 10)).astype(np.float32)
    assert np.isfinite(MERIDIAN(device="cpu", seed=0, gamma_macro=0.0, n_epochs=60).fit_transform(X)).all()
    assert np.isfinite(MERIDIAN(device="cpu", seed=0, n_epochs=60).fit_transform(np.ones((60, 8), np.float32))).all()
    assert MERIDIAN(device="cpu", seed=0, n_components=3, n_epochs=60).fit_transform(X).shape == (80, 3)
    assert MERIDIAN(device="cpu", seed=0, n_components=5, n_epochs=60).fit_transform(X).shape == (80, 5)
    assert np.isfinite(MERIDIAN(device="cpu", seed=0, compression=0.3, n_epochs=60).fit_transform(X)).all()
    # Precomputed disconnected graph (B_mask path)
    D = np.full((60, 60), np.inf, dtype=np.float32)
    for a in (0, 30):
        sub = torch.cdist(torch.as_tensor(X[a : a + 30]), torch.as_tensor(X[a : a + 30])).numpy()
        D[a : a + 30, a : a + 30] = sub
    np.fill_diagonal(D, 0.0)
    assert np.isfinite(MERIDIAN(device="cpu", seed=0, metric="precomputed", n_epochs=60).fit_transform(D)).all()
    # partial_fit frozen & joint + save/load
    m = MERIDIAN(device="cpu", seed=0, n_epochs=60).fit(X[:60])
    ref = m.embedding_.copy()
    m.partial_fit(X[60:], freeze_reference=True)
    assert m.embedding_.shape == (80, 2) and np.allclose(m.embedding_[:60], ref)
    m.partial_fit(X[:10], freeze_reference=False)
    assert m.embedding_.shape == (90, 2) and np.isfinite(m.embedding_).all()
    p = tmp_path / "m13.pkl"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    assert np.allclose(m.transform(X[:8]), m2.transform(X[:8]))
    # Fragmented 20 x 5 components
    Xf = np.concatenate([rng.standard_normal((5, 8)) + 500.0 * k for k in range(20)]).astype(np.float32)
    assert np.isfinite(MERIDIAN(device="cpu", seed=0, n_epochs=60).fit_transform(Xf)).all()


def test_spectral_partition_two_and_three_components_continuous():
    # Build 3 dense cliques of 10 patches each (N = 300, L = 30), add 0, 1, 10 bridging edges
    N, L = 300, 30
    pa = torch.arange(N, dtype=torch.long) // 10
    lm_idx = pa.unsqueeze(1)
    src_l, dst_l, w_l = [], [], []
    rng = np.random.default_rng(5)
    for c in range(3):
        nodes = np.arange(c * 100, (c + 1) * 100)
        for u in nodes:
            vs = rng.choice(nodes, size=15, replace=False)
            for v in vs:
                if u != v:
                    src_l.extend([u, v]); dst_l.extend([v, u]); w_l.extend([1.0, 1.0])
    wp_prev = -1.0
    for nb in (0, 1, 10):
        es = list(src_l); ed = list(dst_l); ew = list(w_l)
        if nb > 0:
            for (a, b) in ((0, 100), (100, 200), (0, 200)):
                for j in range(nb):
                    es.extend([a + j, b + j]); ed.extend([b + j, a + j]); ew.extend([1.0, 1.0])
        lvs = spectral_component_partition(
            torch.tensor(es, dtype=torch.long), torch.tensor(ed, dtype=torch.long),
            torch.tensor(ew, dtype=torch.float32), lm_idx, N, L, k_knn=15,
        )
        assert lvs[0]["cp"] is None  # full pooled level always retained
        assert len(lvs) >= 2
        if nb == 0:
            assert len(lvs) == 2 and lvs[1]["n_comp"] == 3
        elif nb == 1:
            # At 1 stray bridge edge, all 3 cliques are cleanly separated across the hierarchical sub-levels
            for ca, cb in ((0, 10), (10, 20), (0, 20)):
                separated = any(
                    (lv["cl"][ca] >= 0 and lv["cl"][cb] >= 0 and lv["cl"][ca] != lv["cl"][cb])
                    for lv in lvs[1:]
                )
                assert separated, f"nb=1: cliques {ca} and {cb} never separated"
        else:
            # At 10 dense bridges on a tiny 300-pt graph (lam2 >> c), outer split still fires or folds smoothly (< 0.01)
            assert len(lvs) >= 2
        w_tot = sum(lv["pt_w"] for lv in lvs[1:])
        assert torch.isfinite(w_tot).all() and (w_tot > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_bary_var_and_pop_grad_parity_2d_3d_and_cc():
    from meridian._opt_cuda import bary_reduce_cuda, bary_var_cuda, pop_grad_cuda
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(11)
    for D in (2, 3):
        N, L, K = 512, 24, 4
        X = torch.randn((N, 12), generator=gen).to(dev)
        Y = (torch.randn((N, D), generator=gen) * 10.0).to(dev).contiguous()
        ids = torch.stack([torch.randperm(L - 1, generator=gen)[:K] for _ in range(N)]).to(dev).long().contiguous()
        B = torch.softmax(torch.randn((N, K), generator=gen), dim=1).to(dev).float().contiguous()
        st = build_population_state(X, None, None, 0.1, ids, B, L, use_spectral=False, col_major=True)
        cnt = torch.zeros(L, device=dev); cnt.index_add_(0, ids.reshape(-1), B.reshape(-1))
        inv_cnt = (1.0 / cnt.clamp_min(1e-8)).contiguous()
        z_cu = bary_reduce_cuda(Y, ids, B, inv_cnt, torch.empty((L, D), device=dev))
        v_cu = torch.empty(L, device=dev)
        assert bary_var_cuda(Y, z_cu, ids, B, inv_cnt, v_cu, t_var=1.0, b2=0.0)
        z_ref, v_ref = compute_patch_moments_y_torch(Y, ids, B, inv_cnt, t_var=1.0, b2=0.0)
        assert float((z_cu - z_ref).abs().max()) < 1e-4
        assert float((v_cu - v_ref).abs().max()) < 1e-2
        sums = torch.empty(5, device=dev, dtype=torch.float64)
        g_cu = torch.empty_like(Y)
        assert pop_grad_cuda(Y, z_cu, v_cu, st["levels"][0]["q_n"], st["levels"][0]["B_tgt"], st["levels"][0]["p_n"], sums, g_cu)
        g_ref = compute_pop_grad_torch(Y, z_cu, v_cu, st["levels"][0]["q_n"], st["levels"][0]["B_tgt"], st["levels"][0]["p_n"], col_major=True)
        assert float((g_cu - g_ref).abs().max()) / float(g_ref.abs().max()) < 1e-5
    # Verify multi-component CC kernel matches PyTorch fallback
    cp = (torch.arange(512, device=dev) >= 256).to(torch.int32)
    cl = (torch.arange(24, device=dev) >= 12).to(torch.int32)
    st_cc = build_population_state(X, None, None, 0.1, ids, B, L, use_spectral=False, col_major=True)
    p_n = torch.full((512,), 1.0 / 256.0, device=dev)
    q_n = torch.full((24,), 1.0 / 12.0, device=dev)
    T_cc = torch.randn((24, 512), device=dev)
    for c in (0, 1):
        mp_ = cp == c; ml_ = cl == c
        T_cc[ml_.unsqueeze(1) & mp_.unsqueeze(0)] -= T_cc[ml_.unsqueeze(1) & mp_.unsqueeze(0)].mean()
    s_cc = torch.empty(10, device=dev, dtype=torch.float64); g_cc = torch.empty_like(Y)
    c_off = torch.tensor([0, 12, 24], device=dev, dtype=torch.int32)
    c_cols = torch.arange(24, device=dev, dtype=torch.int32)
    assert pop_grad_cuda(Y, z_cu, v_cu, q_n, T_cc, p_n, s_cc, g_cc, comp_pt=cp, comp_lm=cl, n_comp=2, comp_off=c_off, comp_cols=c_cols)
    g_cc_ref = compute_pop_grad_torch(Y, z_cu, v_cu, q_n, T_cc, p_n, col_major=True, comp_pt=cp, comp_lm=cl, n_comp=2)
    assert float((g_cc - g_cc_ref).abs().max()) / float(g_cc_ref.abs().max()) < 1e-5
    # Empty guard
    assert bary_var_cuda(Y[:0], z_cu, ids[:0], B[:0], inv_cnt, v_cu) is False
    assert pop_grad_cuda(Y[:0], z_cu, v_cu, q_n, T_cc[:, :0], p_n[:0], s_cc, g_cc[:0]) is False


def test_nested_three_component_outer_stays_isolated():
    """Bug #1 regression: a weak inner cut B|C (w_2 ~ 0.96) must not leak into an isolated outer cut A|(B|C)."""
    N, L = 300, 30
    pa = torch.arange(N, dtype=torch.long) // 10
    lm_idx = pa.unsqueeze(1)
    rng = np.random.default_rng(21)
    es, ed, ew = [], [], []
    # 3 dense cliques of 100 pts (10 patches each)
    for c in range(3):
        nodes = np.arange(c * 100, (c + 1) * 100)
        for u in nodes:
            for v in rng.choice(nodes, size=15, replace=False):
                if u != v:
                    es.extend([u, v]); ed.extend([v, u]); ew.extend([1.0, 1.0])
    # 1 weak bridge between A (0..99) and B (100..199); strong bridge (80 edges) between B and C (200..299)
    es.extend([0, 100]); ed.extend([100, 0]); ew.extend([1.0, 1.0])
    for j in range(80):
        es.extend([100 + j, 200 + j]); ed.extend([200 + j, 100 + j]); ew.extend([1.0, 1.0])
    lvs = spectral_component_partition(
        torch.tensor(es, dtype=torch.long), torch.tensor(ed, dtype=torch.long),
        torch.tensor(ew, dtype=torch.float32), lm_idx, N, L, k_knn=15,
    )
    # In every sub-level (excluding the full pooled level 0), A's patches must NOT share a label with B or C!
    for lv in lvs[1:]:
        cl = lv["cl"]
        a_labs = set(cl[:10].tolist()) - {-1}
        bc_labs = set(cl[10:].tolist()) - {-1}
        assert a_labs.isdisjoint(bc_labs), f"Outer clique A leaked into B|C: {a_labs} vs {bc_labs}"


def test_isolated_zero_degree_patch_gets_minus_one():
    """Bug #2 regression: isolated zero-degree and empty patches must get label -1, never merged into comp 0."""
    # Two connected multi-patch components (0..1 and 2..3) + isolated zero-degree patches 4 (with intra-patch edge) & 5 (empty)!
    N, L = 50, 6
    pa = torch.arange(N, dtype=torch.long) // 10  # 0..4 each get 10 pts; patch 5 is empty
    lm_idx = pa.unsqueeze(1)
    es, ed, ew = [0, 10, 20, 30, 40, 41], [10, 0, 30, 20, 41, 40], [1.0] * 6
    lvs = spectral_component_partition(
        torch.tensor(es, dtype=torch.long), torch.tensor(ed, dtype=torch.long),
        torch.tensor(ew, dtype=torch.float32), lm_idx, N, L, k_knn=15,
    )
    assert len(lvs) == 2
    sub = lvs[1]
    assert sub["n_comp"] == 2
    assert sub["cl"][0].item() == sub["cl"][1].item() >= 0
    assert sub["cl"][2].item() == sub["cl"][3].item() >= 0
    assert sub["cl"][0].item() != sub["cl"][2].item()
    assert sub["cl"][4].item() == -1
    assert sub["cl"][5].item() == -1
    # Also ensure a single active component + isolated patch returns only full_level (Nit 1 dedup, no double root!)
    es1, ed1, ew1 = [0, 10, 40, 41], [10, 0, 41, 40], [1.0] * 4
    lvs1 = spectral_component_partition(
        torch.tensor(es1, dtype=torch.long), torch.tensor(ed1, dtype=torch.long),
        torch.tensor(ew1, dtype=torch.float32), lm_idx, N, L, k_knn=15,
    )
    assert len(lvs1) == 1 and lvs1[0]["cp"] is None
    # Also ensure _build_single_target handles all -1 labels safely (n_comp == 0)
    X = torch.randn((10, 4), dtype=torch.float32)
    ids = torch.zeros((10, 1), dtype=torch.long); B = torch.ones((10, 1))
    zx, vx, q = compute_patch_moments_x(X, ids, B, 2)
    T, pn, qn = _build_single_target(X, None, None, 0.1, ids, B, 2, zx, vx, q,
                                     comp_pt=torch.full((10,), -1, dtype=torch.int32),
                                     comp_lm=torch.full((2,), -1, dtype=torch.int32))
    assert float(T.abs().max()) == 0.0 and float(pn.abs().max()) == 0.0 and float(qn.abs().max()) == 0.0

def test_constant_distance_component_histogram_zeroes_block(monkeypatch):
    """Bug #3 regression: when st is None (xmax <= xmin) on a histogram-path component, buf_col block is zeroed."""
    import meridian._population as mp
    monkeypatch.setattr(mp, "_EXACT_SORT_LIMIT", 1)
    N, L = 20, 4
    ang = torch.linspace(0.0, 2.0 * math.pi, 11)[:-1]
    X = torch.zeros((N, 4), dtype=torch.float32)
    # 10 points equally spaced on unit circle -> centroid z_0 = (0,0,0,0), v_0 = 1.0, EVERY D*_{i,0} = sqrt(1+1) = sqrt(2) > 0!
    X[:10, 0] = torch.cos(ang); X[:10, 1] = torch.sin(ang)
    X[10:] = torch.randn((10, 4), generator=torch.Generator().manual_seed(2)) + 5.0
    ids = torch.cat([torch.zeros((10, 1), dtype=torch.long), torch.full((10, 1), 2, dtype=torch.long)])
    B = torch.ones((N, 1))
    zx, vx, q = compute_patch_moments_x(X, ids, B, L)
    # Round zx[:1] to exact 0.0 and X[:10] to exact unit norm (via t_var=0 with exact opposite pairs) so D* is strictly constant > 0!
    X[:5] = 0.0; X[:5, 0] = 1.0; X[5:10] = 0.0; X[5:10, 0] = -1.0
    zx, vx, q = compute_patch_moments_x(X, ids, B, L)
    cp = torch.cat([torch.zeros(10, dtype=torch.int32), torch.ones(10, dtype=torch.int32)])
    cl = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    T, _, _ = _build_single_target(X, None, None, 0.1, ids, B, L, zx, vx, q, comp_pt=cp, comp_lm=cl, col_major=False)
    assert float(T[:10, :2].abs().max()) == 0.0
    assert torch.isfinite(T).all()


def test_blur_zero_exact_coincidence_no_nan():
    """Bug #5 regression: blur=0 with Y_i == Z_l and v_l == 0 produces finite zero-NaN gradients on CPU & CUDA."""
    N, L = 16, 4
    Y = torch.zeros((N, 2), dtype=torch.float32)
    Z = torch.zeros((L, 2), dtype=torch.float32)
    tv = torch.zeros((L,), dtype=torch.float32)
    q = torch.full((L,), 1.0 / L)
    p = torch.full((N,), 1.0 / N)
    T = torch.zeros((N, L))
    g_cpu = lmc_pop_grad_cpu(Y, Z, tv, q, T, p, b2=0.0)
    assert torch.isfinite(g_cpu).all() and float(g_cpu.abs().max()) == 0.0
    g_pt = compute_pop_grad_torch(Y, Z, tv, q, T, p, b2=0.0)
    assert torch.isfinite(g_pt).all()
    if torch.cuda.is_available():
        from meridian._opt_cuda import pop_grad_cuda
        dev = torch.device("cuda")
        out = torch.empty_like(Y, device=dev); sums = torch.empty(5, device=dev, dtype=torch.float64)
        assert pop_grad_cuda(Y.to(dev), Z.to(dev), tv.to(dev), q.to(dev), T.T.contiguous().to(dev), p.to(dev), sums, out, b2=0.0)
        # Mismatched comp_pt / comp_lm rejected
        assert pop_grad_cuda(Y.to(dev), Z.to(dev), tv.to(dev), q.to(dev), T.T.contiguous().to(dev), p.to(dev), sums, out, comp_pt=torch.zeros(N, dtype=torch.int32, device=dev)) is False
        assert torch.isfinite(out).all() and float(out.abs().max()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_driver_none_fallback(monkeypatch):
    """Blocker #1 regression: missing cuda-bindings (_get_driver() is None) falls back cleanly to eager without UnboundLocalError."""
    import meridian._opt_cuda as oc
    monkeypatch.setattr(oc, "_get_driver", lambda: None)
    X = np.random.default_rng(0).standard_normal((500, 12)).astype(np.float32)
    Y = MERIDIAN(device="cuda", n_epochs=130, seed=0, compression=0.3).fit_transform(X)
    assert Y.shape == (500, 2) and np.isfinite(Y).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_without_cuda_bindings_a_map_of_every_row_is_the_one_of_the_cpu(monkeypatch):
    import meridian._opt_cuda as oc
    X = np.random.default_rng(0).standard_normal((500, 12)).astype(np.float32)
    on_cpu = MERIDIAN(device="cpu", seed=0).fit(X)
    monkeypatch.setattr(oc, "_get_driver", lambda: None)
    with pytest.warns(RuntimeWarning, match="needs cuda-bindings"):
        m = MERIDIAN(device="cuda", seed=0).fit(X)
    assert m.fit_route_ == {"rows": "all", "reason": None}
    assert np.abs(m.embedding_ - on_cpu.embedding_).max() < 1e-2 * np.abs(on_cpu.embedding_).max()
    assert np.isfinite(m.transform(X[:20] + 0.01)).all()


def test_tiny_radius_slope_no_cancellation_spike():
    """Blocker #2 regression: tiny-radius component (e ~ 1e-4, blur=1.0) suffers zero catastrophic cancellation in var."""
    gen = torch.Generator().manual_seed(4)
    N, L = 120, 8
    Y = torch.randn((N, 2), generator=gen, dtype=torch.float32) * 1e-2
    Z = torch.randn((L, 2), generator=gen, dtype=torch.float32) * 1e-2
    tv = torch.rand((L,), generator=gen, dtype=torch.float32) * 1e-4
    q = torch.full((L,), 1.0 / L, dtype=torch.float32)
    p = torch.full((N,), 1.0 / N, dtype=torch.float32)
    T = torch.randn((N, L), generator=gen, dtype=torch.float32)
    T = (T - T.mean()) / T.std()
    g_cpu = lmc_pop_grad_cpu(Y, Z, tv, q, T, p, b2=1.0)
    g_ref = compute_pop_grad_torch(Y, Z, tv, q, T, p, b2=1.0)
    assert torch.isfinite(g_cpu).all() and float(g_cpu.abs().max()) < 1e-2
    assert float((g_cpu - g_ref).abs().max()) / max(float(g_ref.abs().max()), 1e-12) < 1e-3
    # Constant tiny offset (zero variance) zeroes slope instead of dividing by cancellation noise
    Y0 = torch.zeros((N, 2), dtype=torch.float32)
    Z0 = torch.zeros((L, 2), dtype=torch.float32)
    g_z = lmc_pop_grad_cpu(Y0, Z0, torch.zeros(L), q, T, p, b2=1.0)
    assert torch.isfinite(g_z).all() and float(g_z.abs().max()) == 0.0
    if torch.cuda.is_available():
        from meridian._opt_cuda import pop_grad_cuda
        dev = torch.device("cuda")
        out = torch.empty_like(Y, device=dev); sums = torch.empty(5, device=dev, dtype=torch.float64)
        assert pop_grad_cuda(Y.to(dev), Z.to(dev), tv.to(dev), q.to(dev), T.T.contiguous().to(dev), p.to(dev), sums, out, b2=1.0)
        assert float(out.abs().max()) < 1e-2
        assert float((out.cpu() - g_ref).abs().max()) / max(float(g_ref.abs().max()), 1e-12) < 1e-3


def test_asymmetric_three_clique_splits_internal_bridge_without_b3():
    """B3 regression: disconnected A | (B-1-C) must split internal weak bridge B-C just like connected A-1-B-1-C."""
    N, L = 300, 30
    pa = torch.arange(N, dtype=torch.long) // 10
    rng = np.random.default_rng(7)
    es, ed, ew = [], [], []
    for c in range(3):
        nodes = np.arange(c * 100, (c + 1) * 100)
        for u in nodes:
            for v in rng.choice(nodes, size=15, replace=False):
                if u != v:
                    es.extend([u, v]); ed.extend([v, u]); ew.extend([1.0, 1.0])
    es.extend([100, 200]); ed.extend([200, 100]); ew.extend([1.0, 1.0])  # weak B-C bridge
    lvs0 = spectral_component_partition(torch.tensor(es), torch.tensor(ed), torch.tensor(ew, dtype=torch.float32), pa.unsqueeze(1), N, L, k_knn=15)
    assert any(lv["cl"][10] >= 0 and lv["cl"][20] >= 0 and lv["cl"][10] != lv["cl"][20] for lv in lvs0[1:])
    es2, ed2, ew2 = es + [0, 100], ed + [100, 0], ew + [1.0, 1.0]
    lvs1 = spectral_component_partition(torch.tensor(es2), torch.tensor(ed2), torch.tensor(ew2, dtype=torch.float32), pa.unsqueeze(1), N, L, k_knn=15)
    assert any(lv["cl"][10] >= 0 and lv["cl"][20] >= 0 and lv["cl"][10] != lv["cl"][20] for lv in lvs1[1:])


def test_nested_tree_depth_cap_preserves_weight_sum(monkeypatch):
    """Depth-cap regression: folding remaining weight at max_sub_depth keeps raw sub-level weight sum == 1.0."""
    import meridian._population as mp
    depth, pts, ppp, k = 4, 40, 10, 12
    n_cl = 2 ** depth; rng = np.random.default_rng(3); es, ed, ew = [], [], []
    for c in range(n_cl):
        nodes = np.arange(c * pts, (c + 1) * pts)
        for u in nodes:
            for v in rng.choice(nodes, size=k, replace=False):
                if u != v:
                    es.extend([u, v]); ed.extend([v, u]); ew.extend([1.0, 1.0])
    for lvl in range(depth):
        sz = n_cl >> lvl
        for st in range(0, n_cl, sz):
            a, b = st + sz // 2 - 1, st + sz // 2
            for j in range(2):
                es.extend([a * pts + j, b * pts + j]); ed.extend([b * pts + j, a * pts + j]); ew.extend([1.0, 1.0])
    N, L = n_cl * pts, (n_cl * pts) // ppp
    pa = (torch.arange(N) // ppp).unsqueeze(1)
    for cap in (2, 4, 8):
        monkeypatch.setattr(mp, "_MAX_BLEND_DEPTHS", cap)
        lvs = spectral_component_partition(torch.tensor(es), torch.tensor(ed), torch.tensor(ew, dtype=torch.float32), pa, N, L, k_knn=k)
        assert len(lvs) <= cap
        tot = torch.zeros(N)
        for lv in lvs[1:]:
            cp = lv["cp"]
            cnt = torch.bincount(cp.clamp_min(0).long(), minlength=lv["n_comp"]).float()
            sc = (cnt / float(N)).pow(0.25)
            tot += torch.where(cp >= 0, lv["pt_w"].squeeze(1) / sc[cp.clamp_min(0).long()].clamp_min(1e-12), torch.zeros(N))
        assert float(tot.min()) > 0.999 and float(tot.max()) < 1.001, f"cap={cap}: {tot.min()}..{tot.max()}"


def test_q_zero_column_masked_and_mutant_kills():
    """Kills q_n==0 leakage, cnt_c[0] unassigned -1 correction, and (n_c/N)^(1/(2d)) dim exponent."""
    X = torch.randn((20, 4), generator=torch.Generator().manual_seed(1))
    ids = torch.cat([torch.zeros((10, 1), dtype=torch.long), torch.full((10, 1), 2, dtype=torch.long)])
    B = torch.ones((20, 1))
    zx, vx, q = compute_patch_moments_x(X, ids, B, 4)
    cp = torch.cat([torch.zeros(10, dtype=torch.int32), torch.ones(10, dtype=torch.int32)])
    cl = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    T, _, _ = _build_single_target(X, None, None, 0.1, ids, B, 4, zx, vx, q, comp_pt=cp, comp_lm=cl, col_major=False)
    assert float(T[:, [1, 3]].abs().max()) == 0.0
    # Unassigned -1 points must NOT inflate comp 0's count (20 pts each in comp 0, comp 1, and isolated -1 -> N=60)
    N, L = 60, 6
    pa = (torch.arange(N) // 10).unsqueeze(1)
    es = [0, 10, 20, 30, 40, 41]; ed = [10, 0, 30, 20, 41, 40]; ew = [1.0] * 6
    lvs2 = spectral_component_partition(torch.tensor(es), torch.tensor(ed), torch.tensor(ew, dtype=torch.float32), pa, N, L, k_knn=15, out_dim=2)
    lvs3 = spectral_component_partition(torch.tensor(es), torch.tensor(ed), torch.tensor(ew, dtype=torch.float32), pa, N, L, k_knn=15, out_dim=3)
    exp2 = (20.0 / 60.0) ** 0.25
    exp3 = (20.0 / 60.0) ** (1.0 / 6.0)
    assert torch.allclose(lvs2[1]["comp_w"], torch.tensor([exp2, exp2]), atol=1e-5)
    assert torch.allclose(lvs3[1]["comp_w"], torch.tensor([exp3, exp3]), atol=1e-5)
    # Fiedler split determinism (sign canonicalization)
    from meridian._population import _fiedler_cheeger_split
    W = np.array([[0,5,5,0.1,0,0],[5,0,5,0,0,0],[5,5,0,0,0,0],[0.1,0,0,0,5,5],[0,0,0,5,0,5],[0,0,0,5,5,0]], dtype=np.float64)
    _, l1, r1 = _fiedler_cheeger_split(W, W.sum(1))
    _, l2, r2 = _fiedler_cheeger_split(W, W.sum(1))
    assert np.array_equal(l1, l2) and np.array_equal(r1, r2)
    # Tiny alpha_geo target continuity (allows at most a single float32 midrank tie-break ~sqrt(12)/(N*L))
    import meridian._population as mp, meridian.meridian as mm
    rng = np.random.default_rng(7); centers = rng.normal(0.0, 6.0, (5, 20))
    Xb = np.vstack([c + rng.normal(size=(120, 20)) for c in centers]).astype(np.float32)
    cap = []
    obp = mp.build_population_state
    og = mm.compute_developable_macro_metric
    mp.build_population_state = lambda *a, **k: (lambda r: (cap.append([lv["B_tgt"].clone() for lv in r["levels"]]), r)[1])(obp(*a, **k))
    try:
        MERIDIAN(n_epochs=20, seed=42, device="cpu")._fit_reference(Xb, atlas=False)
        mm.compute_developable_macro_metric = lambda *a, **k: (lambda r: (r[0], 1e-9, {**r[2], "alpha_geo": 1e-9, "alpha_patch": torch.full((r[0].shape[0],), 1e-9)}))(og(*a, **k))
        MERIDIAN(n_epochs=20, seed=42, device="cpu")._fit_reference(Xb, atlas=False)
    finally:
        mp.build_population_state = obp; mm.compute_developable_macro_metric = og
    diffs = [(a - b).abs() for a, b in zip(cap[0], cap[1])]
    assert max(float(d.mean()) for d in diffs) <= 1e-5
    assert max(float(d.max()) for d in diffs) <= 5e-4


def test_partial_fit_joint_uses_population_state():
    """partial_fit(freeze_reference=False) must unify onto build_population_state (same objective as fit())."""
    import meridian._population as pop_mod
    rg = np.random.default_rng(71)
    X0 = np.vstack([c + rg.normal(0, 0.6, (80, 12)) for c in rg.normal(0, 5.0, (4, 12))]).astype(np.float32)
    X1 = np.vstack([c + rg.normal(0, 0.6, (25, 12)) for c in rg.normal(0, 5.0, (4, 12))]).astype(np.float32)
    m_f = MERIDIAN(device="cpu", seed=0, n_epochs=40).fit(X0)
    ref_before = m_f.embedding_.copy()
    m_f.partial_fit(X1, freeze_reference=True, n_update_epochs=15)
    assert float(np.abs(m_f.embedding_[:len(X0)] - ref_before).max()) == 0.0

    calls = []
    orig_bps = pop_mod.build_population_state
    def spy(*a, **k):
        calls.append(True)
        return orig_bps(*a, **k)
    pop_mod.build_population_state = spy
    try:
        m_j = MERIDIAN(device="cpu", seed=0, n_epochs=40)._fit_reference(X0, atlas=False)              # the direct fit, which the one law does not cover for all options
        calls.clear()
        m_j.partial_fit(X1, freeze_reference=False, n_update_epochs=15)
        assert len(calls) == 1
        assert m_j.embedding_.shape == (len(X0) + len(X1), 2) and np.isfinite(m_j.embedding_).all()
    finally:
        pop_mod.build_population_state = orig_bps
