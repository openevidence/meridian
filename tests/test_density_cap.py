"""Regression, parity, null, and layout-artifact tests for retained 0.10.x features.

The 2D Cartesian density cap introduced in 0.10.0 was withdrawn in 0.10.1 because it
introduced axis-aligned striping, a four-fold lattice imprint on clustered layouts with
voids, and density flattening. This file retains the tests for weighted LMC, fused FFT
repulsion kernels, masked integer affinity distances, row/column/seed/role-swap nulls,
a deterministic 1D-ring triangle-rescue regression guard, and a unit-scale
structureless-input smoke guard (four-fold grid order and stripe anisotropy) through
the megascale path (the 2M/14.3M G=1024 imprint is enforced by release-gate metrics).
"""
from __future__ import annotations

import math
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from meridian import MERIDIAN, megascale, primitives
from meridian.geodesic import compute_developable_macro_metric
from meridian.primitives import (
    calibrate_hybrid_affinities,
    calibrate_local_affinities,
    fft_cauchy_repulsion_2d,
)


def _grid_four_fold_max(Y: np.ndarray, nb: int = 512, n_ang: int = 72) -> tuple[float, float]:
    """Return (max 4-fold angular power, max 4-fold / neighbor-mode ratio) over short waves (4..12 bins)."""
    Y64 = np.asarray(Y, dtype=np.float64)
    lo = np.percentile(Y64, 0.05, axis=0)
    hi = np.percentile(Y64, 99.95, axis=0)
    c = 0.5 * (lo + hi)
    half = 0.5 * max(float(np.max(hi - lo)), 1e-6) * 1.04
    H = np.histogram2d(Y64[:, 0], Y64[:, 1], bins=nb, range=[[c[0] - half, c[0] + half], [c[1] - half, c[1] + half]])[0]
    T = np.sqrt(H) - gaussian_filter(np.sqrt(H), nb / 64.0)
    w = np.hanning(nb)
    S = np.abs(np.fft.fftshift(np.fft.fft2(T * w[:, None] * w[None, :]))) ** 2
    ky, kx = np.indices(S.shape)
    ky -= nb // 2
    kx -= nb // 2
    r = np.hypot(kx, ky)
    th = np.arctan2(ky, kx) % np.pi
    edges = np.geomspace(4.0, 12.0, 7)
    f4_max, nb_max = 0.0, 0.0
    for wl0, wl1 in zip(edges[:-1], edges[1:]):
        m = (r > nb / wl1) & (r <= nb / wl0)
        if not np.any(m):
            continue
        b = (th[m] / np.pi * n_ang).astype(int).clip(0, n_ang - 1)
        a = np.bincount(b, weights=S[m], minlength=n_ang) / np.maximum(np.bincount(b, minlength=n_ang), 1)
        f = np.abs(np.fft.rfft(a)) / max(float(a.sum()), 1e-12)
        f4_max = max(f4_max, float(2.0 * f[2]))
        nb_max = max(nb_max, float(f[2] / max(float(0.5 * (f[4] + f[5])), 1e-12)))
    return f4_max, nb_max


def _island_stripe_two_fold_max(pts: np.ndarray, g: int = 128, n_ang: int = 36) -> float:
    """Return max 2-fold angular power (stripe anisotropy) across short-wave bands 4..10 bins."""
    P = np.asarray(pts, dtype=np.float64)
    lo = np.percentile(P, 1.0, axis=0)
    hi = np.percentile(P, 99.0, axis=0)
    c = 0.5 * (lo + hi)
    half = 0.5 * max(float(np.max(hi - lo)), 1e-6) * 1.05
    H = np.histogram2d(P[:, 0], P[:, 1], bins=g, range=[[c[0] - half, c[0] + half], [c[1] - half, c[1] + half]])[0]
    T = np.sqrt(H) - gaussian_filter(np.sqrt(H), max(4.0, g / 16.0))
    w = np.hanning(g)
    S = np.abs(np.fft.fftshift(np.fft.fft2(T * w[:, None] * w[None, :]))) ** 2
    ky, kx = np.indices(S.shape)
    ky -= g // 2
    kx -= g // 2
    r = np.hypot(kx, ky)
    th = np.arctan2(ky, kx) % np.pi
    best = 0.0
    for wl0, wl1 in ((4.0, 6.5), (6.5, 10.0)):
        m = (r > g / wl1) & (r <= g / wl0)
        if not np.any(m):
            continue
        b = (th[m] / np.pi * n_ang).astype(int).clip(0, n_ang - 1)
        a = np.bincount(b, weights=S[m], minlength=n_ang) / np.maximum(np.bincount(b, minlength=n_ang), 1)
        f = np.abs(np.fft.rfft(a)) / max(float(a.sum()), 1e-12)
        best = max(best, float(2.0 * f[1]))
    return best


def test_density_cap_withdrawn_from_modules():
    """Verify the withdrawn 0.10.0 2D Cartesian density-cap entry points are completely removed."""
    assert not hasattr(primitives, "density_cap_step_2d")
    assert not hasattr(primitives, "_density_cap_field_2d")
    assert not hasattr(primitives, "_binomial_smooth_2d")
    assert not hasattr(megascale, "stream_density_cap_2d")


def _lmc_reference(Y: torch.Tensor, Y_lm: torch.Tensor, B_tgt: torch.Tensor, w_row: torch.Tensor) -> torch.Tensor:
    N, L = B_tgt.shape
    diff = Y.double().unsqueeze(1) - Y_lm.double().unsqueeze(0)
    R = torch.sqrt((diff * diff).sum(-1) + 1e-6)
    A = torch.sqrt(R + 1e-2)
    wf = (w_row.double() / float(N * L)).unsqueeze(1)
    mu = (wf * A).sum()
    Ac = A - mu
    sig = torch.sqrt((wf * Ac * Ac).sum() + 1e-12)
    rc = (wf * Ac * B_tgt.double()).sum() / sig
    wl = (-(B_tgt.double() - rc * (Ac / sig)) / float(N * L)) / (2.0 * A * (R + 1e-2))
    return (wl.unsqueeze(-1) * diff).sum(1)


@pytest.mark.parametrize("dim", [2, 3])
def test_weighted_lmc_cuda_matches_reference(dim: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from meridian._opt_cuda import lmc_grad_bal_cuda

    gen = torch.Generator(device="cpu").manual_seed(11 + dim)
    N, L = 1024, 96
    Y = torch.randn(N, dim, generator=gen, dtype=torch.float32)
    Y_lm = torch.randn(L, dim, generator=gen, dtype=torch.float32)
    w = torch.exp(torch.randn(N, generator=gen, dtype=torch.float32) * 1.1)
    w = w * (float(N) / w.sum())
    B = torch.randn(N, L, generator=gen, dtype=torch.float32)
    wf = (w / float(N * L)).unsqueeze(1)
    B = (B - (wf * B).sum())
    B = B / torch.sqrt((wf * B * B).sum() + 1e-12)
    ref = _lmc_reference(Y, Y_lm, B, w)
    out = torch.empty((N, dim), device="cuda", dtype=torch.float32)
    sums3 = torch.empty(3, device="cuda", dtype=torch.float64)
    assert lmc_grad_bal_cuda(Y.cuda(), Y_lm.cuda(), B.cuda(), sums3, out, w_row=w.cuda())
    torch.testing.assert_close(out.cpu().double(), ref, rtol=2e-5, atol=2e-6)


def test_weighted_lmc_cpu_matches_reference():
    from meridian._cpu import lmc_grad_bal_cpu

    for dim in (2, 3):
        gen = torch.Generator(device="cpu").manual_seed(31 + dim)
        N, L = 512, 64
        Y = torch.randn(N, dim, generator=gen, dtype=torch.float32)
        Y_lm = torch.randn(L, dim, generator=gen, dtype=torch.float32)
        w = torch.exp(torch.randn(N, generator=gen, dtype=torch.float32) * 1.1)
        w = w * (float(N) / w.sum())
        B = torch.randn(N, L, generator=gen, dtype=torch.float32)
        wf = (w / float(N * L)).unsqueeze(1)
        B = B - (wf * B).sum()
        B = B / torch.sqrt((wf * B * B).sum() + 1e-12)
        ref = _lmc_reference(Y, Y_lm, B, w)
        out = lmc_grad_bal_cpu(Y, Y_lm, B, w_row=w)
        torch.testing.assert_close(out.double(), ref, rtol=2e-6, atol=1e-7)
        # Unweighted contract: w_row=None matches w_row=ones bit-for-bit
        B_u = (B - B.mean()) / B.std().clamp_min(1e-6)
        assert torch.equal(lmc_grad_bal_cpu(Y, Y_lm, B_u), lmc_grad_bal_cpu(Y, Y_lm, B_u, w_row=torch.ones(N)))


def test_masked_integer_distances_in_affinity_solvers():
    d_int = torch.tensor([[1, 2, 3, 99], [2, 3, 4, 99], [1, 3, 5, 99], [2, 2, 3, 99]], dtype=torch.int64)
    valid = torch.tensor([[True, True, True, False]] * 4)
    rho, sig, p = calibrate_local_affinities(d_int, valid=valid)
    assert torch.isfinite(rho).all() and torch.isfinite(sig).all() and torch.isfinite(p).all()
    idx = torch.tensor([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]], dtype=torch.long)
    es, ed, ew, sl = calibrate_hybrid_affinities(idx, d_int, k_local=2, valid=valid)
    assert torch.isfinite(ew).all() and torch.isfinite(sl).all() and len(es) == len(ed)


def test_geodesic_zero_alpha_exact_ambient_and_linked_1d_rings_do_not_trigger():
    rng = np.random.default_rng(7)
    C = torch.as_tensor(rng.normal(0.0, 2.0, size=(30, 20)), dtype=torch.float32)
    assign = torch.arange(30).repeat(20)
    X_pts = C[assign] + torch.as_tensor(rng.normal(0.0, 1.5, size=(600, 20)), dtype=torch.float32)
    d2 = torch.cdist(X_pts, X_pts)
    d2.fill_diagonal_(float("inf"))
    knn = torch.topk(d2, 15, dim=1, largest=False).indices
    mass = torch.full((30,), 20.0)
    D, a, _ = compute_developable_macro_metric(C, assign, knn, mass)
    assert a == 0.0
    D_amb = torch.cdist(C.double(), C.double()).float()
    torch.testing.assert_close(D, D_amb, rtol=1e-5, atol=1e-5)

    # Deterministic 1D-ring regression guard (fails on v0.10.0 on both CPU and CUDA):
    # ±1 ring edges carry 10 mutual links (above conductance floor); ±2 chord edges carry
    # 2 mutual links. v0.10.0 triangle rescue kept ±2 chords, pushing degree 2 -> 4 and
    # dropping e_thick from 1.0 to 0.0.
    M_r, P_r = 16, 14
    th = np.linspace(0.0, 2.0 * math.pi, M_r, endpoint=False)
    Cr = torch.tensor(np.c_[3.0 * np.cos(th), 3.0 * np.sin(th), np.zeros(M_r)], dtype=torch.float32)
    asg_r = torch.arange(M_r).repeat_interleave(P_r)
    adj = [[] for _ in range(M_r * P_r)]
    for i in range(M_r):
        j1 = (i + 1) % M_r
        for k_i in range(10):
            u, v = i * P_r + k_i, j1 * P_r + k_i
            adj[u].append(v)
            adj[v].append(u)
        j2 = (i + 2) % M_r
        for k_i in range(2):
            u, v = i * P_r + 10 + k_i, j2 * P_r + 10 + k_i
            adj[u].append(v)
            adj[v].append(u)
    kmax = max(len(a_l) for a_l in adj)
    knn_r = torch.tensor([a_l + [u] * (kmax - len(a_l)) for u, a_l in enumerate(adj)], dtype=torch.long)
    _, a_r, dg_r = compute_developable_macro_metric(Cr, asg_r, knn_r, torch.full((M_r,), float(P_r)))
    assert a_r == 0.0
    assert dg_r["components"][0]["e_thick"] == 1.0, f"1D ring chords rescued: {dg_r['components'][0]}"

    # Full 10k 3-ring CUDA regression guard (v0.10.0 gave alpha_geo_=0.4565 on CUDA; v0.10.1/v0.9.2 give 0.0).
    if torch.cuda.is_available():
        rng_c = np.random.default_rng(107)
        nr = 3333
        a1 = rng_c.uniform(0.0, 2.0 * np.pi, nr)
        a2 = rng_c.uniform(0.0, 2.0 * np.pi, nr)
        a3 = rng_c.uniform(0.0, 2.0 * np.pi, 10000 - 2 * nr)
        Xr = (
            np.vstack([
                np.column_stack([3.0 * np.cos(a1), 3.0 * np.sin(a1), np.zeros_like(a1)]),
                np.column_stack([3.0 * np.cos(a2) + 2.5, np.zeros_like(a2), 3.0 * np.sin(a2)]),
                np.column_stack([np.zeros_like(a3), 3.0 * np.cos(a3) + 2.5, 3.0 * np.sin(a3)]),
            ])
            + rng_c.normal(0.0, 0.08, (10000, 3))
        ).astype(np.float32)
        m = MERIDIAN(device="cuda", seed=0, n_epochs=20).fit(Xr)
        assert m.alpha_geo_ == 0.0, f"1D linked rings falsely triggered alpha_geo_={m.alpha_geo_}"


def test_rfft_spec_2d_cuda_matches_pytorch_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from meridian._opt_cuda import rfft_spec_2d_cuda

    G = 128
    G2 = 2 * G
    W = G + 1
    gen = torch.Generator(device="cpu").manual_seed(101)
    rho = torch.randn(G2, G2, generator=gen, dtype=torch.float32).cuda()
    ker = torch.randn(3, G2, W, generator=gen, dtype=torch.float32).cuda() + 1j * torch.randn(3, G2, W, generator=gen, dtype=torch.float32).cuda()
    for batched in (False, True):
        rf = torch.fft.rfft2(rho.unsqueeze(0))[0] if batched else torch.fft.rfft2(rho)
        spec_out = torch.empty((2, G2, W), device="cuda", dtype=rf.dtype)
        z_raw = torch.zeros(1, device="cuda", dtype=torch.float64)
        assert rfft_spec_2d_cuda(rf, ker, spec_out, z_raw, clear_z=False)
        spec_ref = rf.unsqueeze(0) * ker[1:]
        pw = (rf.real.square() + rf.imag.square()).double() * ker[0].real.double()
        z_ref = 2.0 * pw.sum() - pw[:, 0].sum() - pw[:, G].sum()
        torch.testing.assert_close(spec_out, spec_ref, rtol=1e-5, atol=1e-4)
        assert abs(float(z_raw.item()) - float(z_ref.item())) / max(abs(float(z_ref.item())), 1.0) < 1e-6


def test_fft_box_cache_and_double_gather_fallback(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from meridian import _opt_cuda

    gen = torch.Generator(device="cpu").manual_seed(77)
    Y = torch.randn(4096, 2, generator=gen, dtype=torch.float32).cuda() * 5.0
    g_ref, z_ref = fft_cauchy_repulsion_2d(Y, grid_size=256, beta_rep=1.0, exact_small=False)
    bc: dict = {}
    g_cached, z_cached = fft_cauchy_repulsion_2d(Y, grid_size=256, beta_rep=1.0, box_cache=bc, refresh_box=True, exact_small=False)
    torch.testing.assert_close(g_cached, g_ref, rtol=2e-5, atol=1e-5)
    assert abs(float(z_cached.item()) - float(z_ref.item())) / max(abs(float(z_ref.item())), 1.0) < 1e-5
    g_snap = g_cached.clone()
    monkeypatch.setattr(_opt_cuda, "cic_gather_2d_z_cuda", lambda *a, **k: False)
    monkeypatch.setattr(_opt_cuda, "cic_gather_2d_cuda", lambda *a, **k: False)
    g_fb, z_fb = fft_cauchy_repulsion_2d(Y, grid_size=256, beta_rep=1.0, box_cache=bc, refresh_box=False, exact_small=False)
    torch.testing.assert_close(g_fb, g_snap, rtol=2e-5, atol=1e-5)
    assert abs(float(z_fb.item()) - float(z_ref.item())) / max(abs(float(z_ref.item())), 1.0) < 1e-5


def test_row_col_shuffle_seed_role_swap_and_gaussian_null():
    rng = np.random.default_rng(19)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Isotropic Gaussian null across 3 seeds: 0 false unrolling
    for sd in (0, 1, 2):
        Xg = rng.normal(size=(600, 20)).astype(np.float32)
        mg = MERIDIAN(device=dev, seed=sd, n_epochs=150).fit(Xg)
        assert mg.alpha_geo_ == 0.0
    # Role-swap query/ref null on two split isotropic Gaussians (exact zero ref drift)
    Xa = rng.normal(size=(500, 12)).astype(np.float32)
    Xb = rng.normal(size=(500, 12)).astype(np.float32)
    for Xr, Xq in ((Xa, Xb), (Xb, Xa)):
        m = MERIDIAN(device=dev, seed=42, n_epochs=150).fit(Xr)
        y_snap = m.embedding_.copy()
        res = m.transform_with_diagnostics(Xq, compute_ift=False)
        assert np.array_equal(m.embedding_, y_snap)
        assert np.isfinite(res["Y"]).all() and float(np.median(res["novelty"])) < 1.5
    # Row & column shuffle invariance + seed agreement on clustered data
    ctrs = rng.normal(0.0, 6.0, (5, 16))
    Xc = np.vstack([c + rng.normal(size=(120, 16)) for c in ctrs]).astype(np.float32)
    Y0 = MERIDIAN(device=dev, seed=42, n_epochs=200).fit_transform(Xc)
    d0 = pdist(Y0.astype(np.float64))
    rp = rng.permutation(len(Xc))
    Yr = MERIDIAN(device=dev, seed=42, n_epochs=200).fit_transform(Xc[rp])[np.argsort(rp)]
    cp = rng.permutation(Xc.shape[1])
    Yc = MERIDIAN(device=dev, seed=42, n_epochs=200).fit_transform(Xc[:, cp])
    assert float(spearmanr(d0, pdist(Yr.astype(np.float64))).statistic) > 0.90
    assert float(spearmanr(d0, pdist(Yc.astype(np.float64))).statistic) > 0.90


def test_structureless_controls_smoke_in_megascale():
    """Unit-scale structureless-input smoke guard with positive lattice/stripe controls.

    Checks the 4-fold grid-order and 2-fold stripe-anisotropy statistics on three
    structureless megascale inputs at unit-test size (N = 8,000-12,000, atlas_size = 3,000),
    paired with injected positive controls proving both statistics fire on real patterns.
    Note: at N = 12,000 (G = 128) this fast test does not reproduce the 0.10.0 G = 1024
    grid imprint seen at 2M-14.3M scale (0.1433 vs 0.0423 on 2M blobs; 0.1418 vs 0.0505 on
    a 14.3M atlas), which is checked separately by the release-gate metrics file.
    """
    rng = np.random.default_rng(123)
    # 1. Positive control: synthetic square lattice triggers strong 4-fold power
    u = rng.uniform(-10.0, 10.0, (12000, 2))
    period = 20.0 / 64.0
    u_lat = u + 0.45 * (np.round(u / period) * period - u)
    f4_pos, _ = _grid_four_fold_max(u_lat, nb=512)
    assert f4_pos > 0.80, f"Positive lattice control did not fire: f4={f4_pos}"
    # 2. Positive control: sinusoidal parallel stripes trigger strong 2-fold power
    xs = rng.uniform(-5.0, 5.0, 20000)
    ys = rng.uniform(-5.0, 5.0, 20000)
    keep = rng.uniform(0.0, 1.0, 20000) < 0.5 * (1.0 + np.cos(2.0 * np.pi * xs / (10.0 / 20.0)))
    f2_pos = _island_stripe_two_fold_max(np.c_[xs[keep], ys[keep]], g=128)
    assert f2_pos > 1.20, f"Positive stripe control did not fire: f2={f2_pos}"

    # 3. Three structureless controls through the megascale path (atlas_size < N)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ctrs = rng.normal(0.0, 8.0, (8, 20))
    X_blobs = np.vstack([c + rng.normal(size=(1500, 20)) for c in ctrs]).astype(np.float32)
    X_g1 = rng.normal(size=(8000, 20)).astype(np.float32)
    th = rng.uniform(0.0, 2.0 * math.pi, 8000)
    rr = 10.0 * np.sqrt(rng.uniform(0.0, 1.0, 8000))
    X_disc = np.c_[rr * np.cos(th), rr * np.sin(th)].astype(np.float32)
    for name, X in (("blobs8_voids", X_blobs), ("gauss1", X_g1), ("disc2d", X_disc)):
        # Request the core solver explicitly. The default can optimise all rows above the cap.
        f4s, f2s = [], []
        for sd in (42, 43, 44, 45, 46):
            m = MERIDIAN(device=dev, seed=sd, atlas_size=3000, core=True)
            Y = m.fit_transform(X)
            assert m.fit_route_["rows"] == "landmarks" and len(m._X_ref) == 3000
            assert float(getattr(m, "alpha_geo_", 0.0)) == 0.0, f"{name} false unroll: alpha_geo={m.alpha_geo_}"
            if name == "blobs8_voids":
                # Measure 4-fold lattice power and 2-fold stripe power inside each blob (eliminates empty-void
                # shot noise between 8 small separated clusters in a global 512x512 histogram).
                f4_s = float(np.mean([_grid_four_fold_max(Y[i * 1500:(i + 1) * 1500], nb=512)[0] for i in range(8)]))
                f2_s = float(np.mean([_island_stripe_two_fold_max(Y[i * 1500:(i + 1) * 1500], g=128) for i in range(8)]))
            else:
                f4_s, _ = _grid_four_fold_max(Y, nb=512)
                f2_s = _island_stripe_two_fold_max(Y, g=128)
            f4s.append(f4_s)
            f2s.append(f2_s)
        f4_med, f2_med = float(np.median(f4s)), float(np.median(f2s))
        assert f4_med < 0.45, f"{name} showed 4-fold grid power: med f4={f4_med:.3f} ({f4s})"
        assert f2_med < 0.75, f"{name} showed stripe anisotropy: med f2={f2_med:.3f} ({f2s})"
