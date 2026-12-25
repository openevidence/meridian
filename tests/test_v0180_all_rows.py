"""Two-dimensional fits optimise every row under one law, on the CPU and on CUDA."""
import math

import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian.geodesic import compute_developable_macro_metric
from meridian.primitives import build_soft_barycenter_weights, calibrate_hybrid_affinities, density_tempered_seeding, ivf_knn


def _has_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    from meridian._opt_cuda import _get_driver
    return _get_driver() is not None


cuda = pytest.mark.skipif(not _has_cuda(), reason="needs a CUDA device and cuda-bindings")
devices = pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=cuda)])


def _blobs(n=3000, d=12, seed=0, gap=9.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    return (rng.standard_normal((n, d)) + gap * np.eye(5, d)[y]).astype(np.float32), y


def _swiss(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    return np.c_[t * np.cos(t), 21 * rng.random(n), t * np.sin(t)].astype(np.float32)


def _recall(X, Y, k=15, rows=None):
    """Share of the k nearest rows in X that are among the k nearest in Y, over all rows or over a sample of them."""
    X, Y = (torch.as_tensor(np.asarray(v)).double() for v in (X, Y))
    q = torch.arange(len(X)) if rows is None else torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:rows]
    a, b = (torch.cdist(v[q], v).scatter_(1, q[:, None], float("inf")).topk(k, largest=False).indices for v in (X, Y))
    return float((a[:, :, None] == b[:, None]).any(2).double().mean())


@pytest.mark.parametrize("X", [_blobs()[0], _swiss()], ids=["blobs", "swiss"])
@pytest.mark.parametrize("min_fragment", [4, 15])
def test_device_components_match_host(X, min_fragment):
    """The device-side component search changes nothing in the macro metric (runs on CPU tensors too)."""
    X = torch.as_tensor(X - X.mean(0))
    c, a, _ = density_tempered_seeding(X, n_landmarks=60, seed=5)
    _, _, mass = build_soft_barycenter_weights(X, c)
    nb = ivf_knn(X, k=15)[0]
    D0, a0, _ = compute_developable_macro_metric(c, a, nb, mass, X=X, min_fragment=min_fragment)
    D1, a1, _ = compute_developable_macro_metric(c, a, nb.int(), mass, X=X, min_fragment=min_fragment, on_device=True)
    assert a0 == a1 and torch.equal(D0, D1)


def _sheets(n, k=6, gap=40.0, seed=0):
    """k flat discs of radius 5, far apart in high dimension, and the coordinates on them."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    r, t = 5 * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    U = np.c_[r * np.cos(t), r * np.sin(t)]
    X = gap * np.eye(k, k + 2)[y]
    X[:, k:] += U
    return X.astype(np.float32), y, U


def _order(Y, y, U):
    """Per sheet: R^2 of its own coordinates as a linear function of the map."""
    out = []
    for c in np.unique(y):
        A, B = Y[y == c] - Y[y == c].mean(0), U[y == c] - U[y == c].mean(0)
        out.append(1 - ((B - A @ np.linalg.lstsq(A, B, rcond=None)[0]) ** 2).sum() / (B ** 2).sum())
    return np.array(out)


def test_stress_layout_orders_the_inside_of_separate_groups():
    from meridian._allrows import stress_layout
    from meridian.primitives import burer_monteiro_init
    X, y, U = _sheets(240)
    D = torch.cdist(torch.as_tensor(X), torch.as_tensor(X))
    m = torch.ones(240)
    Z = stress_layout(D, m, burer_monteiro_init(D, masses=m, init="pca"))
    assert _order(Z.numpy(), y, U).min() > 0.95


@devices
@pytest.mark.parametrize("n_neighbors", [5, 30, 60])
def test_other_neighbour_counts_fit(n_neighbors, dev):
    X, y = _blobs(20000 if dev == "cuda" else 6000, d=20)
    m = MERIDIAN(device=dev, seed=0, n_neighbors=n_neighbors)
    Y = m.fit_transform(X)
    c = np.stack([np.median(Y[y == j], 0) for j in range(5)])
    assert np.isfinite(Y).all() and (((Y[:, None] - c[None]) ** 2).sum(2).argmin(1) == y).mean() > 0.99


@devices
def test_any_number_of_patches(dev):
    """More than 512 patches, by n_macro or because folded sheets split them, exceed the shared memory of one kernel."""
    X, y = _blobs(20000 if dev == "cuda" else 12000, d=20)
    m = MERIDIAN(device=dev, seed=0, n_macro=700)
    Y = m.fit_transform(X)
    c = np.stack([np.median(Y[y == j], 0) for j in range(5)])
    assert len(m._macro_centroids) > 512
    assert np.isfinite(Y).all() and (((Y[:, None] - c[None]) ** 2).sum(2).argmin(1) == y).mean() > 0.99


@devices
def test_patch_positions_do_not_depend_on_the_path(monkeypatch, dev):
    from meridian import _allrows
    g = torch.Generator(device=dev).manual_seed(0)
    Y = 30 * torch.randn(5000, 2, device=dev, generator=g)
    idx = torch.randint(0, 90, (5000, 4), device=dev, generator=g)
    B = torch.rand(5000, 4, device=dev, generator=g)
    mass = torch.zeros(90, device=dev).index_add_(0, idx.reshape(-1), B.reshape(-1))
    out = []
    for kernel in (True, False):
        if not kernel:
            monkeypatch.setattr(_allrows, "bary_moments_cuda", lambda *a, **k: False)
        o = _allrows.GlobalOrder(None, idx, B, mass, None, 1.0)
        o.locate_patches(Y)
        out.append((o.z.clone(), o.v.clone()))
    assert torch.allclose(out[0][0], out[1][0], rtol=1e-5, atol=1e-4) and torch.allclose(out[0][1], out[1][1], rtol=1e-4)


@devices
def test_separate_sheets_stay_whole(dev):
    X, y, U = _sheets(30000 if dev == "cuda" else 8000)
    Y = MERIDIAN(device=dev, seed=0).fit_transform(X)
    assert _order(Y, y, U).min() > 0.95


@devices
def test_an_extreme_row_does_not_empty_the_canvas(dev):
    X, _ = _blobs(20000, d=20)
    X[7] = 1e4
    Y = MERIDIAN(device=dev, seed=0).fit_transform(X)
    r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
    assert r.max() < 10 * np.median(r)


@devices
def test_probe_knn_is_exact_where_it_searched(dev):
    from meridian._graph_cuda import probe_knn
    dev = torch.device(dev)
    X = torch.as_tensor(_blobs(6000)[0], device=dev)
    Z = X.clone()
    order, idx, dist, lists, _ = probe_knn(Z, 40, seed=0)
    assert torch.equal(Z, X[order]) and sorted(order.tolist()) == list(range(6000))
    assert bool((lists[1:] >= lists[:-1]).all())
    assert torch.allclose(dist, (Z[:, None] - Z[idx.long()]).norm(dim=2), rtol=2e-3, atol=2e-3)
    s = idx.sort(1).values
    assert not bool((s[:, 1:] == s[:, :-1]).any()) and not bool((idx == torch.arange(6000, device=dev)[:, None]).any())
    true = ivf_knn(Z, k=40)[0]
    assert float((idx.long()[:, :, None] == true[:, None]).any(2).float().mean()) > 0.97


@cuda
@pytest.mark.parametrize("k", [60, 240])
def test_probe_knn_returns_real_neighbours_at_size(k):
    """Every slot holds a valid row and its true distance (a missed barrier once left some slots unwritten, in one row of thousands)."""
    from meridian._graph_cuda import probe_knn
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    N, D = 400_000, 40
    size = torch.rand(300, device=dev, generator=g).pow(3)
    y = torch.multinomial(size, N, replacement=True, generator=g)
    X = 1.5 * torch.randn(300, D, device=dev, generator=g)[y] + torch.randn(N, D, device=dev, generator=g) * (0.1 + torch.rand(300, 1, device=dev, generator=g))[y]
    for seed in range(3):
        Z = X.clone()
        _, idx, dist, *_ = probe_knn(Z, k, seed=seed)
        assert int(idx.min()) >= 0 and int(idx.max()) < N
        assert bool(torch.isfinite(dist).all()) and bool((dist[:, 1:] >= dist[:, :-1]).all())
        for a in range(0, N, 50_000):
            true = (Z[idx[a:a + 50_000].long()] - Z[a:a + 50_000, None]).square().sum(2).sqrt()
            assert float((dist[a:a + 50_000] - true).abs().max()) < 1e-2


@devices
def test_probe_knn_keeps_its_precision_far_from_the_origin(dev):
    from meridian._graph_cuda import probe_knn
    X = _blobs(6000, d=20, gap=6.0)[0]
    far = X.copy()
    far[3000:] += 3000.0
    dev = torch.device(dev)
    Z = torch.as_tensor(far, device=dev)
    order, idx, *_ = probe_knn(Z, 15, seed=0)
    d = torch.cdist(torch.as_tensor(far[3000:], device=dev).double(), torch.as_tensor(far[3000:], device=dev).double()).fill_diagonal_(float("inf"))
    true = d.topk(15, largest=False).indices + 3000
    nb = torch.empty_like(idx, dtype=torch.long)
    nb[order] = order[idx.long()]
    assert float((nb[3000:, :, None] == true[:, None]).any(2).float().mean()) > 0.95


@cuda
def test_shared_neighbour_graph_matches_reference():
    from meridian._graph_cuda import SharedNeighborGraph, probe_knn
    from meridian._opt_cuda import CudaAttraction
    X = torch.as_tensor(_blobs(5000)[0], device="cuda")
    _, idx, dist, *_ = probe_knn(X, 60, seed=0)
    src, dst, w, sigma = calibrate_hybrid_affinities(idx.long(), dist, k_local=15)
    G = SharedNeighborGraph(idx, dist, 15).symmetrise()
    assert len(src) == idx.numel() + len(G.rev)
    assert torch.allclose(sigma, G.sigma)
    Y = 5 * torch.randn(5000, 2, device="cuda")
    a, b = torch.empty_like(Y), torch.empty_like(Y)
    CudaAttraction(5000, src, dst, w)(Y, 4.0, a, 0.0)
    G.attract(Y, b)
    assert float((a - b).norm() / a.norm()) < 1e-4
    mass = torch.zeros(5000, device="cuda", dtype=torch.float64).index_add_(0, src, w.double())
    assert torch.allclose(G.row_mass().double(), mass, rtol=1e-3)
    assert abs(float(G.row_mass().sum()) - 1.0) < 1e-3


@devices
@pytest.mark.parametrize("grid", [None, 512])
@pytest.mark.parametrize("far", [0, 40])
@pytest.mark.parametrize("scale", [0.5, 5.0, 60.0, 800.0])
def test_repulsion_matches_direct_sum_at_every_map_size(scale, far, grid, dev):
    """A mesh alone fails here once its spacing exceeds the kernel; far rows would stretch it. Without a given mesh so few rows are summed directly."""
    from meridian._repulsion_cuda import CauchyRepulsion2D
    g = torch.Generator(device=dev).manual_seed(0)
    Y = torch.cat([torch.randn(3000, 2, device=dev, generator=g), 0.1 * torch.randn(3000, 2, device=dev, generator=g) + 2]) * scale
    Y[:far] *= 200.0
    R = CauchyRepulsion2D(6000, Y.device, grid)
    d = Y.double()[:, None] - Y.double()[None]
    q = 1.0 / (1.0 + d.square().sum(2))
    z, held = float(q.sum()) - 6000, q.square().sum(1) - 1.0
    ref = -(4.0 / z) * (q.square()[:, :, None] * d).sum(1)
    for _ in range(2):                                                              # the second call finds the arrays of the first
        rep, Z = R(Y.contiguous(), count=True)
        assert grid is None or (R.G == 512 and (not far or R.max_far >= 40 or R.h < 2.0 * scale))            # far rows leave the mesh when it would be crowded
        assert abs(float(Z) - z) / z < 2e-3
        assert float((rep.double() - ref).norm() / ref.norm()) < 1e-2
        assert float((R.held.double() - held).norm() / held.norm()) < 1e-2


@devices
def test_repulsion_box_follows_the_map(dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D
    Y = 50 * torch.randn(5000, 2, device=dev)
    R = CauchyRepulsion2D(5000, Y.device, 256)
    R(Y)
    h = R.h
    R(8.0 * Y)
    assert R.h > 4 * h
    R(Y)
    assert R.h < 1.1 * h


@devices
@pytest.mark.parametrize("grid", [None, 256])
def test_a_map_that_is_not_finite_is_reported(grid, dev):
    """Sums over all pairs show it in Z, which the optimiser reads in every epoch; a mesh needs the outline of the map first."""
    from meridian._repulsion_cuda import CauchyRepulsion2D
    Y = torch.randn(3000, 2, device=dev)
    R = CauchyRepulsion2D(3000, Y.device, grid)
    R(Y)
    Y[5, 1] = float("nan")
    if R.G == 0:
        assert not math.isfinite(float(R(Y)[1]))
    else:
        with pytest.raises(FloatingPointError):
            R(Y)


@cuda
def test_the_choice_of_a_mesh_takes_the_least_time():
    from meridian._repulsion_cuda import _START, CauchyRepulsion2D, _transforms
    g = torch.Generator(device="cuda").manual_seed(0)
    Y = torch.randn(120_000, 2, device="cuda", generator=g)
    sizes = set()
    for shift, scale in ((0.0, 1.0), (4000.0, 1.0), (4000.0, 40.0), (0.0, 1000.0)):
        P = (scale * Y + shift * (torch.arange(120_000, device="cuda") < 60_000)[:, None]).contiguous()
        lo, hi = P.amin(0).tolist(), P.amax(0).tolist()
        times = {}
        for G in (1024, 2048, 4096):
            R = CauchyRepulsion2D(len(P), P.device, G)
            R._set_mesh(G)
            R._set_box(lo, hi, 0)
            times[G] = _transforms(G, "cuda") + 4 * _START["cuda"] + R._direct_pairs(P, R.nobody)
        R = CauchyRepulsion2D(len(P), P.device)
        R(P)
        sizes.add(R.G)
        assert R.G == (0 if len(P) ** 2 < min(times.values()) else min(times, key=times.get))
    assert len(sizes) > 1


@pytest.mark.parametrize("masked", [False, True])
def test_the_intrinsic_dimension_does_not_depend_on_the_blocks(masked):
    from meridian.meridian import _intrinsic_dim_w2d
    g = torch.Generator().manual_seed(0)
    d = torch.rand(5000, 15, generator=g).sort(1).values
    d[:7] = 0.0                                                                               # copies of a row say nothing
    valid = torch.rand(5000, 15, generator=g) > 0.2 if masked else None
    whole, blocks = _intrinsic_dim_w2d(d, valid), _intrinsic_dim_w2d(d, valid, block=701)
    assert np.allclose(whole, blocks, rtol=1e-5)


@cuda
@pytest.mark.parametrize("X", [_blobs(gap=60.0)[0], _swiss()], ids=["separate blobs", "swiss"])
def test_byte_targets_match_population_state(X):
    from meridian._opt_cuda import pop_grad_cuda
    from meridian._population import build_population_state, compute_patch_moments_y_torch, spectral_component_partition
    from meridian._targets_cuda import PatchTargets
    X = torch.as_tensor(X - X.mean(0), device="cuda")
    N, M = len(X), 60
    c, _, _ = density_tempered_seeding(X, n_landmarks=M, seed=5)
    li, B, mass = build_soft_barycenter_weights(X, c)
    idx, dist = ivf_knn(X, k=60)
    src, dst, w, _ = calibrate_hybrid_affinities(idx, dist, k_local=15)
    st = build_population_state(X, None, None, 0.3, li, B, M, src, dst, w)
    W = torch.zeros(M * M, device="cuda", dtype=torch.float64).index_add_(0, li[src, 0] * M + li[dst, 0], w.double()).view(M, M)
    T = PatchTargets(X, li, B, M, 0.3, spectral_component_partition(None, None, None, li, N, M, k_knn=15, patch_w=W))
    assert len(T.levels) == len([lv for lv in st["levels"] if lv["n_comp"] > 0])
    Y = (X[:, :2] + 0.5 * torch.randn(N, 2, device="cuda")).contiguous()
    z, v = compute_patch_moments_y_torch(Y, li, B, 1.0 / mass.clamp_min(1e-8))
    ref, tmp = torch.zeros_like(Y), torch.empty_like(Y)
    for lv in st["levels"]:
        kw = {} if lv["cp"] is None else dict(comp_pt=lv["cp"], comp_lm=lv["cl"], n_comp=lv["n_comp"], comp_off=lv["comp_off"], comp_cols=lv["comp_cols"], pt_w=lv["pt_w"], accum=False)
        assert pop_grad_cuda(Y, z, v, lv["q_n"], lv["B_tgt"], lv["p_n"], torch.zeros(3 * max(1, lv["n_comp"]), device="cuda", dtype=torch.float64), tmp, b2=1.0, sw_sb=lv["sw_sb"], **kw)
        ref += tmp
    out = T(Y, z, v, torch.empty_like(Y))
    assert float((out - ref).norm() / ref.norm()) < 1e-2


@devices
@pytest.mark.parametrize("kw", [{}, {"metric": "cosine"}, {"n_neighbors": 30}, {"n_neighbors": 5}, {"gamma_macro": 0.0}, {"n_epochs": 30}], ids=str)
def test_fit_over_all_rows(kw, dev):
    X, y = _blobs()
    m = MERIDIAN(device=dev, seed=0, **kw)
    Y = m.fit_transform(X)
    assert Y.shape == (3000, 2) and np.isfinite(Y).all()
    assert not m._is_atlas and m._n_ref == 3000 and len(m._X_ref) == 3000                     # every row is the reference of transform()
    if kw.get("n_epochs") is None:
        c = np.stack([Y[y == i].mean(0) for i in range(5)])
        near = ((Y[:, None] - c[None]) ** 2).sum(2).argmin(1)
        assert (near == y).mean() > 0.97


@devices
def test_all_rows_keep_finer_neighbourhoods_than_landmarks(dev):
    from meridian.megascale import fit_meridian_megascale
    X, _ = _blobs(4000, gap=6.0)
    every = _recall(X, MERIDIAN(device=dev, seed=0).fit_transform(X))
    landmarks = _recall(X, fit_meridian_megascale(MERIDIAN(device=dev, seed=0), X, atlas_size=600).embedding_)
    assert every > landmarks + 0.05


@devices
def test_reference_carries_final_coordinates_and_never_moves(tmp_path, dev):
    X, _ = _blobs(4000)
    m = MERIDIAN(device=dev, seed=0).fit(X[:3500])
    ref, emb = m._Y_ref.clone(), m.embedding_.copy()
    unit = ((X[:3500].astype(np.float64) - m._x_mean) / m._x_scale).astype(np.float32)                     # as transform() reads a query
    rows = m._ref_rows.numpy()
    assert sorted(rows) == list(range(3500)) and np.array_equal(unit[rows], m._X_ref.numpy()) and np.array_equal(emb[rows], ref.numpy())
    assert np.array_equal(m.transform(X[:3500]), emb)                                                      # a fitted row returns to its place
    Y = m.transform(X[3500:])
    assert torch.equal(ref, m._Y_ref) and np.array_equal(emb, m.embedding_)
    m.save(str(tmp_path / "m.pkl"))
    assert np.array_equal(MERIDIAN.load(str(tmp_path / "m.pkl")).transform(X[3500:]), Y)
    m.partial_fit(X[3500:], atlas_size=1000)
    assert np.isfinite(m.transform(X[:50])).all()


@devices
@pytest.mark.parametrize("kw", [{"metric": "cosine"}, {"metric": "correlation"}, {"n_macro": 2}, {"n_macro": 4}], ids=str)
def test_other_metrics_and_few_patches(kw, dev):
    X, y = _blobs(12_000 if dev == "cuda" else 4000, d=20)
    m = MERIDIAN(device=dev, seed=0, **kw)
    Y = m.fit_transform(X)
    assert m.fit_route_["rows"] == "all" and np.isfinite(Y).all() and np.isfinite(m.transform(X[:50])).all()
    c = np.stack([np.median(Y[y == j], 0) for j in range(5)])
    assert (((Y[:, None] - c[None]) ** 2).sum(2).argmin(1) == y).mean() > 0.95


@devices
@pytest.mark.parametrize("freeze", [True, False])
@pytest.mark.parametrize("bound", [None, 1000])
def test_partial_fit_after_a_fit_over_all_rows(freeze, bound, dev):
    X, y = _blobs(4000)
    m = MERIDIAN(device=dev, seed=0).fit(X[:3500])
    before = m.embedding_.copy()
    m.partial_fit(X[3500:], freeze_reference=freeze, atlas_size=bound)
    Y = m.embedding_
    assert Y.shape == (4000, 2) and np.isfinite(Y).all() and (not freeze or np.array_equal(Y[:3500], before))
    assert len(m._X_ref) == (bound or 4000) and np.isclose(np.sum(m._ref_ht_weights), 4000)
    if bound:                                                                           # the bound is on the reference alone: the map is the same
        w = MERIDIAN(device=dev, seed=0).fit(X[:3500]).partial_fit(X[3500:], freeze_reference=freeze)
        assert dev == "cuda" or np.array_equal(w.embedding_, Y)
        assert np.isfinite(m.transform(X[:50] + 0.01)).all()
    c = np.stack([np.median(Y[y == j], 0) for j in range(5)])
    assert (((Y[3500:, None] - c[None]) ** 2).sum(2).argmin(1) == y[3500:]).mean() > 0.95


@devices
def test_a_bounded_reference_keeps_the_few_cells_of_a_new_kind(dev):
    X, _ = _blobs(6000)
    few = np.random.default_rng(1).standard_normal((12, 12)).astype(np.float32) - 9.0
    m = MERIDIAN(device=dev, seed=0).fit(X).partial_fit(few, atlas_size=600)
    kept = m._X_ref.numpy() * m._x_scale + m._x_mean
    assert len(kept) == 600 and np.isclose(np.sum(m._ref_ht_weights), 6012)
    assert (np.abs(few[:, None] - kept[None]).max(2).min(1) < 1e-3).all()                      # the roots of 12 and 6000 are as 1 to 22


def test_a_joint_update_that_must_fall_back_to_landmarks_starts_at_their_scale(monkeypatch):
    """A map of every row is far too wide for a few landmarks: its scale is that of the number of rows."""
    from meridian import meridian as module
    X, _ = _blobs(4400)
    m = MERIDIAN(device="cpu", seed=0, atlas_size=300).fit(X[:4000])
    wide = m.embedding_.std()
    monkeypatch.setattr(module, "_all_rows_memory", lambda *a, **k: 1 << 60)
    m.partial_fit(X[4000:], freeze_reference=False)
    assert m.fit_route_["rows"] == "landmarks" and "need about" in m.fit_route_["reason"] and len(m._X_ref) == 300
    assert len(m.embedding_) == 4400 and m.embedding_.std() < 0.5 * wide


@devices
def test_in_a_longer_fit_the_slow_forces_are_no_older(dev, monkeypatch):
    """A force that is held for longer than the momentum remembers carries the map past its target, and flat sheets tear."""
    from meridian import _allrows as module
    seen = {"order": 0, "epochs": 0}
    order, run = module.GlobalOrder.__call__, module._run

    def counted_order(self, *args):
        seen["order"] += 1
        return order(self, *args)

    def counted_run(name, *args):
        seen["epochs"] += name == b"step"
        return run(name, *args)
    monkeypatch.setattr(module.GlobalOrder, "__call__", counted_order)
    monkeypatch.setattr(module, "_run", counted_run)
    MERIDIAN(device=dev, seed=0, n_epochs=2800).fit(_blobs(1500)[0])
    assert seen["epochs"] > 500 and seen["epochs"] < 6 * seen["order"]


def test_the_weight_of_all_scales_does_not_depend_on_their_step(monkeypatch):
    """The coarser scales are the steps of a sum over log scale: six factors of four between the neighbours and all rows weigh 6 / 6, in steps of any size."""
    from meridian import _far_links as module
    for step, levels in ((2.0, 12), (4.0, 6), (16.0, 3)):
        monkeypatch.setattr(module, "_STEP", step)
        links = object.__new__(module.FarLinks)
        links.N, links.k = 60 * 4 ** 6, 15
        links.levels, links.s = module.level_sizes(links.N, links.k)
        weights = [weight for weight, _ in links.passed(1.0)]
        assert links.levels == levels and links.reach == links.N and np.isclose(sum(weights), 1.0)


@devices
def test_a_joint_update_starts_from_the_present_map(dev):
    """Old and new rows relax together: as good as a new fit, and the map keeps its orientation."""
    X, y = _blobs(5000, gap=6.0)
    old, new = np.flatnonzero(y[:4000] != 4), np.r_[np.flatnonzero(y[:4000] == 4), np.arange(4000, 5000)]          # one group is new
    m = MERIDIAN(device=dev, seed=0).fit(X[old])
    before = m.embedding_.copy()
    m.partial_fit(X[new], freeze_reference=False)
    Y, both = m.embedding_, np.r_[old, new]
    assert m.fit_route_ == {"rows": "all", "reason": None} and len(m._X_ref) == len(Y) == 5000
    assert _recall(X[both], Y) > 0.95 * _recall(X[both], MERIDIAN(device=dev, seed=0).fit_transform(X[both]))
    a, b = before - before.mean(0), Y[:len(old)] - Y[:len(old)].mean(0)
    u, sv, v = np.linalg.svd(b.T @ a)
    turn = np.degrees(np.arccos(np.clip(np.trace(u @ v) / 2, -1, 1)))
    assert turn < 20 and sv.sum() ** 2 / ((a**2).sum() * (b**2).sum()) > 0.8
    near = np.stack([np.median(Y[y[both] == j], 0) for j in range(5)])
    assert (((Y[:, None] - near[None]) ** 2).sum(2).argmin(1) == y[both]).mean() > 0.95
    assert np.array_equal(m.transform(X[both][:200]), Y[:200])


@devices
@pytest.mark.parametrize("change", ["shift", "scale", "rotate", "permute"])
def test_input_transformations_leave_the_quality_unchanged(change, dev):
    X = _swiss(3000)
    rng = np.random.default_rng(3)
    p = rng.permutation(len(X)) if change == "permute" else np.arange(len(X))
    Z = {"shift": X + 1e3, "scale": X * 1e-6, "rotate": X @ np.linalg.qr(rng.standard_normal((3, 3)))[0].astype(np.float32), "permute": X[p]}[change]
    a = _recall(X, MERIDIAN(device=dev, seed=0).fit_transform(X))
    b = _recall(X[p], MERIDIAN(device=dev, seed=0).fit_transform(Z))
    assert abs(a - b) < 0.03


@devices
@pytest.mark.parametrize("kind", ["duplicates", "constant", "outlier", "sparse", "float16"])
def test_awkward_inputs(kind, dev):
    from scipy import sparse
    X, _ = _blobs(2500)
    if kind == "duplicates":
        X[:1500] = X[0]
    elif kind == "constant":
        X[:] = 1.0
    elif kind == "outlier":
        X[7] = 1e4
    elif kind == "sparse":
        X = sparse.csr_matrix(np.where(np.abs(X) > 1, X, 0))
    elif kind == "float16":
        X = X.astype(np.float16)
    Y = MERIDIAN(device=dev, seed=0).fit_transform(X)
    assert Y.shape == (2500, 2) and np.isfinite(Y).all()


@devices
@pytest.mark.parametrize("kw", [{"n_components": 3}, {"compression": 0.3}, {"n_neighbors": 70}, {"core": True}], ids=str)
def test_options_outside_the_route_use_landmarks(kw, monkeypatch, dev):
    import meridian._allrows as R
    monkeypatch.setattr(R, "optimize_all_rows", lambda *a, **k: pytest.fail("unexpected route"))
    X, _ = _blobs(1500)
    m = MERIDIAN(device=dev, seed=0, atlas_size=500, n_epochs=60, **kw).fit(X)
    assert np.isfinite(m.embedding_).all() and m._n_ref == 500


@devices
@pytest.mark.parametrize("when", ["before", "during"])
def test_too_little_memory_falls_back_to_landmarks(when, dev, monkeypatch):
    import meridian.meridian as mm
    X, _ = _blobs(1500)
    if when == "before":
        torch.cuda.empty_cache()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (0, 1 << 34))
        monkeypatch.setattr(mm, "free_memory", lambda: 0)
    else:
        import meridian._allrows as R

        def no_memory(*a, **k):
            raise torch.cuda.OutOfMemoryError("test")
        monkeypatch.setattr(R, "optimize_all_rows", no_memory)
    with pytest.warns(RuntimeWarning, match="landmarks"):
        m = MERIDIAN(device=dev, seed=0, atlas_size=500, n_epochs=60).fit(X)
    assert np.isfinite(m.embedding_).all() and m._n_ref == 500


@devices
@pytest.mark.parametrize("kind", ["gaussian", "disc"])
def test_structureless_input_gives_a_structureless_map(kind, dev):
    """No clumps or voids: occupation of equal-probability cells of the map is close to Poisson."""
    rng = np.random.default_rng(0)
    n = 40000 if dev == "cuda" else 12000
    if kind == "gaussian":
        X = rng.standard_normal((n, 30)).astype(np.float32)
    else:
        r, t = np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        X = np.c_[r * np.cos(t), r * np.sin(t)].astype(np.float32)
    Y = MERIDIAN(device=dev, seed=0).fit_transform(X)
    Y = Y - Y.mean(0)
    r, t = np.linalg.norm(Y, axis=1), np.arctan2(Y[:, 1], Y[:, 0])
    ring = np.argsort(np.argsort(r)) * 12 // n
    sector = np.minimum(((t + math.pi) / (2 * math.pi) * 24).astype(int), 23)
    h = np.zeros((12, 24))
    np.add.at(h, (ring, sector), 1)
    assert (h - n / 288).std() / math.sqrt(n / 288) < 4.0
    assert MERIDIAN(device=dev, seed=0).fit(X).alpha_geo_ == (0.0 if kind == "gaussian" else pytest.approx(0.0, abs=1.0))


# ---------------------------------------------------------------------------
# Copies of a row, awkward sizes, memory
# ---------------------------------------------------------------------------

@devices
@pytest.mark.parametrize("n_distinct", [6000, 700, 5])
def test_copies_of_a_row_share_its_place_and_cost_nothing(n_distinct, dev, monkeypatch):
    """Copies all lie in one inverted list and one cell of the mesh, where the work grows with the square of their number."""
    import meridian._allrows as R
    X, _ = _blobs(n_distinct)
    rng = np.random.default_rng(0)
    of = np.r_[np.arange(n_distinct), np.zeros(9000, int), rng.integers(0, n_distinct, 3000)]
    of = of[rng.permutation(len(of))]
    fitted, inner = [], R.optimize_all_rows
    monkeypatch.setattr(R, "optimize_all_rows", lambda Y, *a, **k: fitted.append(len(Y)) or inner(Y, *a, **k))
    m = MERIDIAN(device=dev, seed=0).fit(X[of])
    Y = m.embedding_
    assert Y.shape == (len(of), 2) and np.isfinite(Y).all() and fitted == [n_distinct]
    first = np.unique(of, return_index=True)[1]
    assert np.array_equal(Y, Y[first][of])                                              # equal rows, equal places
    weight = m._ref_ht_weights                                                          # the rows that each row of the reference stands for
    assert len(weight) == len(m._X_ref) == n_distinct and np.array_equal(np.sort(weight), np.sort(np.bincount(of)))
    assert np.array_equal(m._X_ref[m._row_ref.long()].numpy()[first][of], m._X_ref[m._row_ref.long()].numpy())
    if n_distinct > 5:
        assert _recall(X, Y[first]) > 0.9 * _recall(X, MERIDIAN(device=dev, seed=0).fit_transform(X))
    assert np.array_equal(m.transform(X[of[:50]]), Y[:50])


@devices
def test_distinct_rows(dev):
    from meridian._graph_cuda import distinct_rows
    rng = np.random.default_rng(0)
    A = rng.integers(0, 3, (5000, 6)).astype(np.float32)
    first, copy_of = distinct_rows(torch.as_tensor(A, device=dev))
    u, index = np.unique(A, axis=0, return_index=True)
    assert sorted(first.tolist()) == first.tolist() == sorted(index.tolist())
    assert np.array_equal(A[first.cpu()][copy_of.cpu()], A)
    B = rng.standard_normal((3000, 6)).astype(np.float32)
    assert distinct_rows(torch.as_tensor(B, device=dev)) == (None, None)
    B[7] = B[3]
    B[3, 2], B[7, 2] = 0.0, -0.0                                                        # the same number
    first, copy_of = distinct_rows(torch.as_tensor(B, device=dev))
    assert len(first) == 2999 and int(copy_of[7]) == 3
    first, copy_of = distinct_rows(torch.ones(50, 4, device=dev))                       # a map needs four rows
    assert len(first) == 4 and torch.bincount(copy_of).min() >= 1


@cuda
def test_probe_knn_with_most_rows_in_one_list(monkeypatch):
    """Every launch still takes many queries, not a few against all of the list."""
    import meridian._graph_cuda as G
    X = torch.randn(120_000, 10, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    X[:100_000] = X[0].clone()
    blocks, inner = [], G._launch_ex

    def launch(source, name, tensors, scalars, *a, **k):
        if name == b"merge_nearest":
            blocks.append(tuple(scalars[:2]))
        return inner(source, name, tensors, scalars, *a, **k)
    monkeypatch.setattr(G, "_launch_ex", launch)
    _, idx, dist, *_ = G.probe_knn(X, 30, seed=0)
    assert int(idx.min()) >= 0 and bool(torch.isfinite(dist).all())
    assert max(c for _, c in blocks) <= 1 << 14


@devices
def test_probe_knn_finds_the_rows_of_a_lost_list(monkeypatch, dev):
    """Where two centres tie exactly, their order can differ between two calls of topk, and a list be missed."""
    import meridian._graph_cuda as G
    X = torch.randn(300, 5, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    calls, inner = [], G.merge_rows

    def merge(x, query, cand, first, D, I):
        calls.append(len(cand))
        if len(calls) > 1:                                                              # the first list gets lost
            inner(x, query, cand, first, D, I)
    monkeypatch.setattr(G, "merge_rows", merge)
    order, idx, dist, *_ = G.probe_knn(X, 256, seed=0)
    assert calls[-1] == 300 and int(idx.min()) >= 0 and bool(torch.isfinite(dist).all())
    true = torch.cdist(X.double(), X.double()).fill_diagonal_(float("inf")).topk(256, largest=False).values
    assert torch.allclose(dist.double(), true, atol=1e-3)


@devices
@pytest.mark.parametrize("grid_size", [4, 5, 6, 7, 64])
def test_every_legal_mesh_size_fits(grid_size, dev):
    X, y = _blobs()
    Y = MERIDIAN(device=dev, seed=0, grid_size=grid_size).fit_transform(X)
    c = np.stack([np.median(Y[y == j], 0) for j in range(5)])
    assert np.isfinite(Y).all() and (((Y[:, None] - c[None]) ** 2).sum(2).argmin(1) == y).mean() > 0.97


@devices
@pytest.mark.parametrize("atlas_size", [4, 10, 15, 16])
def test_a_reference_smaller_than_the_neighbourhood(atlas_size, dev):
    X, _ = _blobs(400)
    m = MERIDIAN(device=dev, seed=0, atlas_size=atlas_size, n_neighbors=15).fit(X)
    assert len(m._X_ref) == 400
    m._keep_landmarks(atlas_size)                                                       # what a joint partial_fit() starts from
    assert len(m._X_ref) == atlas_size and m._k_eff < atlas_size
    assert np.isfinite(m.embedding_).all() and np.isfinite(m.transform(X[:20] + 0.01)).all()


@cuda
def test_component_search_takes_little_memory_with_many_neighbours():
    from meridian.geodesic import _device_components
    N, k = 300_000, 64
    nb = (torch.arange(N, device="cuda")[:, None] + torch.arange(1, k + 1, device="cuda") - k // 2 - 1).remainder(N).to(torch.int32)
    patch = torch.div(torch.arange(N, device="cuda"), 1000, rounding_mode="floor")
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    comp, n, _ = _device_components(nb, patch, 4)
    assert n == 300 and torch.cuda.max_memory_allocated() - before < 1000 << 20


@cuda
@pytest.mark.parametrize("card, n, rows", [(31.5, 14_273_214, "all"), (21.4, 14_273_214, "all"), (20.5, 14_273_214, "landmarks"), (11.5, 5_000_000, "all")])
def test_the_route_follows_the_memory_of_the_card(card, n, rows, monkeypatch):
    """50 dimensions, on cards of 32, 24 and 12 GB: all rows where they fit, else landmarks, and the model tells why."""
    import meridian.megascale as S
    calls = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(card * 2**30), int((card + 0.5) * 2**30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(MERIDIAN, "_fit_reference", lambda self, X, **k: calls.append("all" if k.get("all_rows") else "other"))
    monkeypatch.setattr(S, "fit_meridian_megascale", lambda *a, **k: calls.append("landmarks"))
    X = np.broadcast_to(np.float32(0), (n, 50))
    m = MERIDIAN(device="cuda")
    if rows == "all":
        m.fit(X)
        assert m.fit_route_ == {"rows": "all", "reason": None}
    else:
        with pytest.warns(RuntimeWarning, match="landmarks"):
            m.fit(X)
        assert m.fit_route_["rows"] == "landmarks" and "GB" in m.fit_route_["reason"]
    assert calls == [rows]


@cuda
@pytest.mark.parametrize("n, d, kw", [(100_000, 30, {}), (300_000, 10, {}), (100_000, 10, {"n_neighbors": 60}), (100_000, 800, {}), (100_000, 30, {"n_macro": 1536})], ids=str)
def test_the_memory_estimate_is_an_upper_bound(n, d, kw):
    from meridian.meridian import _all_rows_memory
    X, _ = _blobs(n, d=d)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    m = MERIDIAN(device="cuda", seed=0, atlas_size=n // 5, **kw).fit(X)
    peak = torch.cuda.max_memory_allocated() - before
    assert m.fit_route_ == {"rows": "all", "reason": None}
    assert peak < _all_rows_memory(n, d, kw.get("n_neighbors", 15), len(m._macro_centroids))


@devices
def test_rows_under_the_kernel_are_never_negative(dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D
    g = torch.Generator(device=dev).manual_seed(0)
    Y = 300 * torch.randn(50_000 if dev == "cuda" else 8000, 2, device=dev, generator=g)
    Y[1000:] *= 0.05                                                                    # a dense centre, and lone rows around it
    R = CauchyRepulsion2D(len(Y), Y.device)
    R(Y.contiguous(), count=True)
    assert float(R.held.min()) >= 0.0


def test_partition_leaves_the_patch_weights_alone():
    from meridian._population import spectral_component_partition
    W = torch.rand(20, 20, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    W = W + W.T
    before = W.clone()
    spectral_component_partition(None, None, None, torch.arange(200)[:, None] % 20, 200, 20, k_knn=15, patch_w=W)
    assert torch.equal(W, before)


@devices
def test_a_component_whose_distances_are_all_equal_has_no_slope(dev):
    """Its regression divides rounding by rounding."""
    from meridian._population import spectral_component_partition
    from meridian._targets_cuda import PatchTargets
    X, y = _blobs(4000, gap=60.0)
    X = torch.as_tensor(X - X.mean(0), device=dev)
    c, _, _ = density_tempered_seeding(X, n_landmarks=60, seed=5)
    li, B, _ = build_soft_barycenter_weights(X, c)
    idx, dist = ivf_knn(X, k=60)
    src, dst, w, _ = calibrate_hybrid_affinities(idx, dist, k_local=15)
    W = torch.zeros(3600, device=dev, dtype=torch.float64).index_add_(0, li[src, 0] * 60 + li[dst, 0], w.double()).view(60, 60)
    levels = spectral_component_partition(None, None, None, li, 4000, 60, k_knn=15, patch_w=W)
    T = PatchTargets(X, li, B, 60, 0.3, levels)
    y = torch.as_tensor(y, device=dev)
    group = torch.stack([y[li[:, 0] == j].float().mean() for j in range(60)]).round().long()
    g = torch.Generator(device=dev).manual_seed(0)
    place, angle = 700 * torch.randn(5, 2, device=dev, generator=g), 6.283 * torch.rand(4000, device=dev, generator=g)
    Y, Z = (place[y] + 7.3 * torch.stack([angle.cos(), angle.sin()], 1)).contiguous(), place[group].contiguous()     # rows on a circle around their patches
    for _ in range(3):
        out = T(Y, Z, torch.zeros(60, device=dev), torch.empty_like(Y))
    assert len(T.levels) > 1 and bool(torch.isfinite(out).all())
    assert all(float(lv["fit"][:, 1].abs().max()) < 1e3 for lv in T.levels) and float(out.abs().max()) < 1.0


# ---------------------------------------------------------------------------
# Far links, moves and the global-order force
# ---------------------------------------------------------------------------

def _clusters(n, d=12, k=40, seed=0, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    y = torch.randint(0, k, (n,), device=dev, generator=g)
    return 4 * torch.randn(k, d, device=dev, generator=g)[y] + torch.randn(n, d, device=dev, generator=g)


def _far_links(n=120_000, **kw):
    from meridian._far_links import FarLinks
    from meridian._graph_cuda import probe_knn
    X = _clusters(n, **kw)
    order, idx, dist, lists, _ = probe_knn(X, 60, seed=0)                                 # re-orders X
    return X, FarLinks(X, lists, 15, seed=0), idx, dist


@devices
def test_far_links_reach_as_far_as_their_level(dev):
    n = 120_000 if dev == "cuda" else 20_000
    X, F, _, _ = _far_links(n, dev=dev)
    assert (F.levels, F.s) == ((5, 3) if dev == "cuda" else (4, 4)) and F.to.shape == (n, F.levels * F.s)            # 60 x 4^levels rows are at most all
    m = F.to.shape[1]
    q = torch.arange(0, n, 600, device=dev)
    d = torch.cdist(X[q].double(), X.double())
    for l in range(F.levels):
        to = F.to[q, l * F.s:(l + 1) * F.s].long()
        rank = (d[:, None] < d.gather(1, to)[:, :, None]).sum(2).double()
        reach = 60 * 4 ** (l + 1)
        assert 0.25 * reach < float(rank.median()) < reach and float((rank > 4 * reach).double().mean()) < 0.05
    ends = torch.bincount(F.to.view(-1), minlength=n)
    assert float((F.to == torch.arange(n, device=dev)[:, None]).float().mean()) < 1e-3
    assert int(ends.max()) < 60 * m                                                        # no row is an anchor
    assert torch.equal(F.ptr[1:] - F.ptr[:-1], ends)
    source = torch.arange(n, device=dev).repeat_interleave(m) * F.levels + torch.arange(m, device=dev).div(F.s, rounding_mode="floor").repeat(n)
    target = torch.arange(n, device=dev).repeat_interleave(ends)
    mine = (F.to.view(-1).long() * n * F.levels + source).sort().values
    assert torch.equal(mine, (target * n * F.levels + F.rev.long() * F.levels + F.rev_level.long()).sort().values)


@devices
def test_far_links_follow_a_stretched_sheet(dev):
    """On a roll the nearest rows of a wide neighbourhood lie on other turns. With distances between patches along the sheet the links stay on their own."""
    from meridian._far_links import FarLinks
    from meridian._graph_cuda import probe_knn
    rng = np.random.default_rng(0)
    t = 1.5 * np.pi * (1 + 2 * rng.random(8000))
    arc = 0.5 * (t * np.sqrt(1 + t * t) + np.arcsinh(t))
    X = torch.as_tensor(np.c_[t * np.cos(t), 105 * rng.random(8000), t * np.sin(t)].astype(np.float32), device=dev)
    order, _, _, lists, _ = probe_knn(X, 60, seed=0)
    flat = torch.as_tensor(np.c_[arc, np.zeros(8000)], device=dev)[order]
    flat[:, 1] = X[:, 1]
    c, patch, _ = density_tempered_seeding(X, n_landmarks=120, seed=5)
    mean = lambda P: torch.zeros(120, P.shape[1], device=dev, dtype=torch.float64).index_add_(0, patch, P.double()) / torch.bincount(patch, minlength=120)[:, None]
    stretch = (torch.cdist(mean(flat), mean(flat)) / torch.cdist(mean(X), mean(X)).clamp_min(1e-9)).fill_diagonal_(1.0).clamp_min(1.0)
    across = {}
    for name, extra in (("straight", {}), ("along", dict(patch=patch, stretch=stretch))):
        F = FarLinks(X, lists, 15, seed=0, **extra)
        i = torch.arange(8000, device=dev).repeat_interleave(F.s)
        j = F.to[:, F.s:2 * F.s].reshape(-1).long()
        across[name] = float(((flat[i, 0] - flat[j, 0]).abs() > 25.0).double().mean())          # a turn is longer than this
    assert across["straight"] > 0.2 and across["along"] < 0.4 * across["straight"]


@devices
@pytest.mark.parametrize("wide", [False, True])
def test_far_links_pull_like_their_direct_sum(wide, dev):
    X, F, _, _ = _far_links(20_000, dev=dev)
    N, w, widths = len(X), [0.3, 0.7, 0.0, 0.2], [2.0, 9.0, 30.0, 70.0] if wide else None
    assert F.levels == 4
    Y = 20 * torch.randn(N, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    out, mass = torch.empty_like(Y), torch.empty(N, device=dev)
    F.attract(Y, w, out, mass, widths)
    i = torch.arange(N, device=dev).repeat_interleave(F.to.shape[1])
    j = F.to.view(-1).long()
    a = torch.tensor(w, device=dev).repeat_interleave(F.s).repeat(N).double() * 0.5 / F.s
    d = Y[i].double() - Y[j].double()
    s2 = torch.tensor(widths or [1.0] * 4, device=dev).double().square().repeat_interleave(F.s).repeat(N)
    f = (a / (s2 + d.square().sum(1)))[:, None] * d
    ref = 4.0 / N * torch.zeros(N, 2, device=dev, dtype=torch.float64).index_add_(0, i, f).index_add_(0, j, -f)
    assert float((out.double() - ref).norm() / ref.norm()) < 1e-4
    m = torch.zeros(N, device=dev, dtype=torch.float64).index_add_(0, i, a).index_add_(0, j, a)
    assert torch.allclose(mass.double(), m, rtol=1e-5)


def test_far_links_match_the_width_of_the_kernel():
    from meridian._far_links import FarLinks
    F = object.__new__(FarLinks)
    F.k, F.levels = 15, 3
    assert F.reach == 3840
    assert F.matching(60) == [0.0, 0.0, 0.0] and F.matching(240) == [1.0, 0.0, 0.0] and F.matching(10_000) == [0.0, 0.0, 1.0]
    assert np.allclose(F.matching(480), [0.5, 0.5, 0.0])


def test_a_scale_counts_once_the_kernel_has_passed_it():
    from meridian._far_links import _W_SCALE, FarLinks
    F = object.__new__(FarLinks)
    F.k, F.levels = 15, 3
    for count, weights in ((10_000, [0.0, 0.0, 0.0]), (3840, [0.0, 0.0, 0.0]), (1920, [0.0, 0.0, 0.5]), (960, [0.0, 0.0, 1.0]), (240, [0.0, 1.0, 1.0]), (15, [1.0] * 3)):
        assert np.allclose([w / _W_SCALE for w, _ in F.passed(count)], weights)
    assert np.allclose([s for _, s in F.passed(15)], [4.0, 8.0, 16.0])                         # as wide as holds what the level reaches


def _patches(X, M=24, seed=0):
    """Soft patches of the rows of X, and random affinities between them that mostly stay inside."""
    c, _, _ = density_tempered_seeding(X, n_landmarks=M, seed=seed)
    idx, B, _ = build_soft_barycenter_weights(X, c)
    W = torch.rand(M, M, device=X.device, dtype=torch.float64, generator=torch.Generator(device=X.device).manual_seed(seed)).pow(4)
    return idx, B, W + W.T + 5 * torch.eye(M, device=X.device, dtype=torch.float64)


def _log_potentials(Y, idx, B, W):
    """The mean over the rows of the log of their normaliser, written out: a patch with few rows borrows from where its links lead."""
    N, M = len(Y), len(W)
    p = (1.0 / (1.0 + (Y[:, None] - Y[None]).square().sum(2))).sum(1) - 1.0
    share = torch.zeros(N, M, device=Y.device, dtype=torch.float64).scatter_add_(1, idx.long(), B.double())
    m = share.sum(0)
    S = W / W.sum(1, keepdim=True)
    mean = torch.linalg.solve(torch.diag(m) + N / M * (torch.eye(M, device=Y.device, dtype=torch.float64) - S), share.T @ p)
    return (m * mean.log()).sum() / N


def test_the_normaliser_is_the_derivative_of_the_mean_log_potential():
    from meridian._repulsion_cuda import PatchNormaliser
    g = torch.Generator().manual_seed(0)
    X = torch.randn(600, 5, generator=g)
    X[0] = 1000.0                                                                             # a row with a patch of its own
    idx, B, W = _patches(X)
    Y = (4 * torch.randn(600, 2, generator=g, dtype=torch.float64)).requires_grad_(True)
    norm = PatchNormaliser(idx, B, W)
    assert float(norm.mass.min()) < 2.0
    assert torch.allclose(norm.mix.sum(1), torch.ones(24, dtype=torch.float64))               # means of means
    G, = torch.autograd.grad(_log_potentials(Y, idx, B, W), Y)
    d = (Y[:, None] - Y[None]).detach()
    q = 1.0 / (1.0 + d.square().sum(2))
    a = norm((q.sum(1) - 1.0).float()).double()
    push = -2.0 / 600 * ((a[:, None] + a[None])[:, :, None] * q.square()[:, :, None] * d).sum(1)
    assert float((push - G).norm() / G.norm()) < 1e-5


@devices
@pytest.mark.parametrize("scale, far, grid", [(0.5, 0, None), (5.0, 1, 512), (60.0, 0, 512), (800.0, 40, 512), (800.0, 40, None)])
def test_the_normalised_push_matches_automatic_differentiation(scale, far, grid, dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D, PatchNormaliser
    g = torch.Generator(device=dev).manual_seed(0)
    Y = torch.cat([torch.randn(1500, 2, device=dev, generator=g), 0.1 * torch.randn(1500, 2, device=dev, generator=g) + 2]) * scale
    Y[:far] *= 200.0
    parts = _patches(torch.cat([Y, torch.randn(3000, 2, device=dev, generator=g)], 1))
    R = CauchyRepulsion2D(3000, Y.device, grid, PatchNormaliser(*parts))
    for _ in range(2):
        R(Y.contiguous(), renew=True)
    R(Y / 3.0, normalised=False)                                                              # a coarser scale in between changes nothing
    rep, _ = R(Y.contiguous())
    at = Y.double().requires_grad_(True)
    G, = torch.autograd.grad(_log_potentials(at, *parts), at)
    assert float((rep.double() - G).norm() / G.norm()) < 1e-2


@devices
@pytest.mark.parametrize("grid", [None, 512])
@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("scale", [0.5, 40.0, 700.0])
def test_the_cost_of_a_jump_is_the_change_of_the_objective(scale, normalised, grid, dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D, PatchNormaliser
    g = torch.Generator(device=dev).manual_seed(0)
    Y = (scale * torch.randn(3000, 2, device=dev, generator=g)).contiguous()
    parts = _patches(torch.randn(3000, 6, device=dev, generator=g))
    R = CauchyRepulsion2D(3000, Y.device, grid, PatchNormaliser(*parts) if normalised else None)
    value = (lambda y: float(_log_potentials(y, *parts))) if normalised else (lambda y: math.log(float((1.0 / (1.0 + torch.cdist(y, y).square())).sum()) - 3000))
    R(Y, renew=normalised)
    row = torch.arange(0, 3000, 75, device=dev)
    Q = (0.8 * scale * torch.randn(len(row), 2, device=dev, generator=g)).contiguous()
    R(Y, keep=True)
    own = -1.0 / (1.0 + (Q - Y[row]).square().sum(1))                                         # of the row itself: none at its old place, this much at the new one
    cost, before, ref = R.cost(Q, row, own).double(), value(Y.double()), []
    for r, q in zip(row, Q):
        P = Y.double().clone()
        P[r] = q.double()
        ref.append((value(P) - before) * 3000 / 2)
    ref = torch.tensor(ref, device=dev, dtype=torch.float64)
    assert float((cost - ref).abs().max()) < 0.02 * max(1.0, float(ref.abs().max()))
    assert grid is None or bool(torch.isinf(R.cost(Q[:1] + 100 * scale, row[:1], own[:1])).all())             # outside the mesh


@devices
def test_potential_of_rows_outside_the_mesh(dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D
    g = torch.Generator(device=dev).manual_seed(0)
    Y = torch.randn(10_000, 2, device=dev, generator=g)
    Y[:40] = 1e5 * torch.randn(40, 2, device=dev, generator=g)                             # far out, and two of them together
    Y[1] = Y[0] + 1.0
    R = CauchyRepulsion2D(len(Y), Y.device, 512)
    R(Y.contiguous(), keep=True)
    ref = (1.0 / (1.0 + torch.cdist(Y[:40].double(), Y.double()).square())).sum(1) - 1.0
    assert abs(float(ref[0]) - 1.0 / 3.0) < 1e-3 and torch.allclose(R.here[0][:40].double(), ref, atol=1e-5)


@cuda
def test_the_mesh_gets_coarser_again():
    """The finest mesh takes gigabytes: it is given back when the map no longer needs it."""
    from meridian._repulsion_cuda import CauchyRepulsion2D
    Y = torch.randn(1_000_000, 2, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    R = CauchyRepulsion2D(len(Y), Y.device)
    R(Y)
    coarse, memory = R.G, torch.cuda.memory_allocated()
    wide = 1500 * Y
    wide[:500_000] *= 0.05                                                                    # half of the rows crowd in the middle
    R(wide.contiguous())
    assert R.G > coarse and torch.cuda.memory_allocated() > memory + 80e6
    R(Y)
    assert R.G == coarse and torch.cuda.memory_allocated() < memory + 40e6                    # the lists of near rows stay


def _placed(n=6000, seed=0, dev="cuda"):
    """Rows of separate clusters, their graph and their far links."""
    from meridian._graph_cuda import SharedNeighborGraph
    X, F, idx, dist = _far_links(n, k=6, seed=seed, dev=dev)
    return X, SharedNeighborGraph(idx, dist, 15).symmetrise(), F


def _objective(Y, G, F, far, scales=()):
    """N / 2 times the KL (up to a constant) with the far links at the weights far, plus that of the coarser scales, given by weight and width."""
    N, d2 = len(Y), lambda i, j: (Y[i].double() - Y[j].double()).square().sum(1)
    from meridian._graph_cuda import _decode
    i, j = torch.arange(N, device=Y.device).repeat_interleave(G.k), G.idx.view(-1).long()
    e = 0.5 * float((_decode(G.w).view(-1).double() * torch.log1p(d2(i, j))).sum())
    r = torch.arange(N, device=Y.device).repeat_interleave(G.ptr[1:] - G.ptr[:-1])
    e += 0.5 * float((_decode(G.rev_w).double() * torch.log1p(d2(r, G.rev.long()))).sum())
    if far:
        w = torch.tensor(far, device=Y.device, dtype=torch.float64).repeat_interleave(F.s).repeat(N) * 0.5 / F.s
        e += float((w * torch.log1p(d2(torch.arange(N, device=Y.device).repeat_interleave(F.to.shape[1]), F.to.view(-1).long()))).sum())
    r2 = torch.cdist(Y.double(), Y.double()).square()
    log_sum = lambda s2: 0.5 * N * math.log(float((s2 / (s2 + r2)).sum()) - N)
    i, j = torch.arange(N, device=Y.device).repeat_interleave(F.s), lambda l: F.to[:, l * F.s:(l + 1) * F.s].reshape(-1).long()
    for l, (w, s) in enumerate(scales):
        e += w * (0.5 / F.s * float(torch.log1p(d2(i, j(l)) / s**2).sum()) + log_sum(s * s))
    return e + log_sum(1.0)


@devices
def test_the_coarse_scales_pull_and_push_like_the_gradient_of_their_divergences(dev):
    from meridian._repulsion_cuda import CauchyRepulsion2D
    from meridian._scales import CoarseScales
    X, F, _, _ = _far_links(6000, k=6, dev=dev)
    assert F.levels == 3
    Y = 20 * torch.randn(6000, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    C, out = CoarseScales(F, CauchyRepulsion2D(6000, Y.device)), torch.empty_like(Y)
    C(Y.contiguous(), 100.0, out)
    assert C.now == F.passed(100.0) and 0.0 < C.now[0][0] < C.now[1][0]
    at, i = Y.double().requires_grad_(True), torch.arange(6000, device=dev).repeat_interleave(F.s)
    value = 0.0
    for l, (w, s) in enumerate(C.now):
        j = F.to[:, l * F.s:(l + 1) * F.s].reshape(-1).long()
        q = 1.0 / (1.0 + (at[:, None] - at[None]).square().sum(2) / s**2)
        value = value + w * (torch.log1p((at[i] - at[j]).square().sum(1) / s**2).sum() / (6000 * F.s) + (q.sum() - 6000).log())
    G, = torch.autograd.grad(value, at)
    assert float((out.double() - G).norm() / G.norm()) < 1e-2


@devices
@pytest.mark.parametrize("with_", ["near links", "far links", "coarse scales"])
def test_moves_lower_the_objective_and_bring_lone_rows_home(with_, dev, monkeypatch):
    from meridian import _moves
    from meridian._repulsion_cuda import CauchyRepulsion2D
    from meridian._scales import CoarseScales
    if with_ == "near links":
        monkeypatch.setattr(_moves, "_AT_ONCE", 1)                                            # as on large maps: one place after the other
    X, G, F = _placed(dev=dev)
    Y = MERIDIAN(device=dev, seed=0).fit_transform(X.cpu().numpy())
    Y = torch.as_tensor(Y, device=dev).contiguous()
    R = CauchyRepulsion2D(len(Y), Y.device)
    R(Y, count=True)
    count = float(R.held.median())
    g = torch.Generator(device=dev).manual_seed(0)
    lost = torch.randperm(len(Y), device=dev, generator=g)[:60]
    home = Y[lost].clone()
    r = float(Y.square().sum(1).sqrt().max())
    a = 6.283 * torch.rand(60, device=dev, generator=g)
    Y[lost] = 0.95 * r * torch.stack([a.cos(), a.sin()], 1)
    far, scales = [0.2, 0.1, 0.0] if with_ == "far links" else [0.0] * 3, None
    if with_ == "coarse scales":
        scales = CoarseScales(F, R)
        scales(Y, count, torch.empty_like(Y))
    now = scales.now if scales else ()
    M, vel = _moves.Moves(G, F, None, seed=0), torch.ones_like(Y)
    before = _objective(Y, G, F, far, now)
    for _ in range(8):
        old = Y.clone()
        n = M(Y, vel, R, scales, count, 1.0, far, 1.0)
        moved = (Y != old).any(1)
        assert int(moved.sum()) <= n and not bool(vel[moved].any())
        after = _objective(Y, G, F, far, now)
        assert after <= before + 1e-6 * abs(before)
        before = after
    near = torch.stack([(Y[G.idx[i].long()] - Y[i]).square().sum(1).sqrt().median() for i in lost])
    assert float((near < 0.25 * r).float().mean()) > 0.9 and float((Y[lost] - home).norm(dim=1).median()) < 0.25 * r


@devices
def test_pieces_are_the_rows_joined_by_short_links(dev):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from meridian._moves import Moves
    X, G, F = _placed(dev=dev)
    Y = (30 * torch.randn(len(X), 2, device=dev, generator=torch.Generator(device=dev).manual_seed(0))).contiguous()
    i, j = torch.arange(len(X), device=dev).repeat_interleave(G.k), G.idx.view(-1).long()
    d2 = (Y[i] - Y[j]).square().sum(1).double()
    near = d2[(d2 > 20) & (d2 < 30)].sort().values
    gap = int((near[1:] - near[:-1]).argmax())
    reach2 = float(near[gap] + near[gap + 1]) / 2                                             # no link within rounding of the limit
    on = d2 < reach2
    n, ref = connected_components(coo_matrix((np.ones(int(on.sum())), (i[on].cpu(), j[on].cpu())), shape=(len(X),) * 2), directed=False)
    piece, size = Moves(G, F, None, seed=0).pieces(Y, reach2)
    assert len(size) == n and int(size.sum()) == len(X)
    assert len(np.unique(ref.astype(np.int64) * len(X) + piece.cpu().numpy())) == n           # the same partition


@devices
def test_moves_leave_pieces_larger_than_the_kernel_holds(dev):
    from meridian._moves import Moves
    from meridian._repulsion_cuda import CauchyRepulsion2D
    X, G, F = _placed(dev=dev)
    Y = (0.05 * torch.randn(len(X), 2, device=dev, generator=torch.Generator(device=dev).manual_seed(0))).contiguous()      # every link is short
    M = Moves(G, F, None, seed=0)
    size = M.pieces(Y, G.k / 100.0)[1]
    assert int(size.min()) > 100
    assert M(Y, torch.zeros_like(Y), CauchyRepulsion2D(len(Y), Y.device), None, 100.0, 1.0, [0.0] * F.levels, 1.0) == 0


def _order_term(n=4000, gap=6.0, dev="cuda"):
    from meridian._population import spectral_component_partition
    from meridian._targets_cuda import PatchTargets
    X, _ = _blobs(n, gap=gap)
    X = torch.as_tensor(X - X.mean(0), device=dev)
    c, _, _ = density_tempered_seeding(X, n_landmarks=60, seed=5)
    li, B, mass = build_soft_barycenter_weights(X, c)
    idx, dist = ivf_knn(X, k=60)
    src, dst, w, _ = calibrate_hybrid_affinities(idx, dist, k_local=15)
    W = torch.zeros(3600, device=dev, dtype=torch.float64).index_add_(0, li[src, 0] * 60 + li[dst, 0], w.double()).view(60, 60)
    T = PatchTargets(X, li, B, 60, 0.3, spectral_component_partition(None, None, None, li, n, 60, k_knn=15, patch_w=W))
    return X, li, B, mass, T


@devices
@pytest.mark.parametrize("gap", [6.0, 60.0])
def test_change_of_the_order_term_is_the_integral_of_its_force(gap, dev):
    X, li, B, mass, T = _order_term(gap=gap, dev=dev)
    N = len(X)
    Y = (X[:, :2] + 0.5 * torch.randn(N, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(0))).contiguous()
    from meridian._population import compute_patch_moments_y_torch
    z, v = compute_patch_moments_y_torch(Y, li, B, 1.0 / mass.clamp_min(1e-8))
    T(Y, z, v, torch.empty_like(Y))
    fit = [lv["fit"].clone() for lv in T.levels]
    row = torch.arange(0, N, 7, device=dev, dtype=torch.int32)
    end = Y[torch.randperm(N, device=dev)[:len(row)]].contiguous()                         # far moves
    change, steps, total = T.change(Y[row.long()].contiguous(), end, row, z, v), 200, 0.0
    for t in range(steps):                                                                    # the regression held fixed
        P = Y.clone()
        P[row.long()] += (t + 0.5) / steps * (end - Y[row.long()])
        for lv, f in zip(T.levels, fit):
            lv["fit"] = f.clone()
        g = T(P.contiguous(), z, v, torch.empty_like(Y))
        total = total + N * (g[row.long()] * (end - Y[row.long()])).sum(1) / steps
    assert float((change - total).norm() / total.norm()) < 0.02


@devices
def test_order_force_follows_the_growth_of_the_map(dev):
    """The regression of the last epoch belongs to a smaller map; rescaled, it is that of the present one."""
    X, li, B, mass, T = _order_term(dev=dev)
    from meridian._population import compute_patch_moments_y_torch
    Y = (30 * X[:, :2]).contiguous()
    at = lambda Y_: compute_patch_moments_y_torch(Y_, li, B, 1.0 / mass.clamp_min(1e-8))
    big = (1.4 * Y).contiguous()
    T(big, *at(big), torch.empty_like(Y))
    exact = T(big, *at(big), torch.empty_like(Y)).clone()
    error = {}
    for how in ("rescaled", "stale"):
        for lv in T.levels:
            lv["fresh"] = False
        T(Y, *at(Y), torch.empty_like(Y))
        if how == "rescaled":
            T.rescaled(1.4)
        error[how] = float((T(big, *at(big), torch.empty_like(Y)) - exact).norm() / exact.norm())
    assert error["rescaled"] < 0.02 and error["stale"] > 5 * error["rescaled"]


@devices
def test_order_moves_rows_under_a_wide_kernel_and_patches_under_a_narrow_one(dev):
    from meridian._allrows import GlobalOrder
    X, li, B, mass, T = _order_term(dev=dev)
    hard = torch.zeros_like(B)
    hard[:, 0] = 1.0                                                                          # every row in one patch
    mass = torch.bincount(li[:, 0], minlength=60).float()
    O = GlobalOrder(T, li, hard, mass, None, 1.0)
    assert O.rows_per_patch == pytest.approx(len(X) / 60) and O.own(O.rows_per_patch) == pytest.approx(0.5)
    Y = (X[:, :2] + 0.5 * torch.randn(len(X), 2, device=dev)).contiguous()
    whole, single = O(Y, torch.empty_like(Y), 0.0).clone(), O(Y, torch.empty_like(Y), 1e12).clone()
    first = li[:, 0]
    mean = torch.zeros(60, 2, device=dev).index_add_(0, first, single) / mass.clamp_min(1.0)[:, None]
    assert float((whole - mean[first]).norm() / whole.norm()) < 1e-3
    half = O(Y, torch.empty_like(Y), O.rows_per_patch)
    assert float((half - 0.5 * (whole + single)).norm() / half.norm()) < 1e-3


def test_typical_group_is_that_of_the_median_row():
    from meridian._allrows import typical_group
    patch = torch.arange(12).repeat_interleave(torch.tensor([10] * 4 + [40] * 4 + [200] * 4))
    levels = [None, dict(cl=torch.tensor([0] * 4 + [1] * 4 + [2] * 4), n_comp=3, comp_w=(torch.tensor([40.0, 160.0, 800.0], dtype=torch.float64) / 1000) ** 0.25)]
    assert typical_group(levels, patch, 12) == pytest.approx(800.0)
    assert typical_group([None], patch, 12) == pytest.approx(1000.0)


@cuda
@pytest.mark.parametrize("seed", [0, 1])
def test_a_long_group_beside_a_large_one_is_not_cut(seed):
    """One normaliser for the whole map asks both for the same room per row: the large one inflates, and the long one cracks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100_000, 10))
    X[:8000, 0] += 4.0 + 30.0 * rng.random(8000)                                              # evenly along one axis, away from the others
    Y = torch.as_tensor(MERIDIAN(device="cuda", seed=seed).fit_transform(X.astype(np.float32))[:8000])
    G = torch.as_tensor(X[:8000])
    nb = torch.cdist(G, G).topk(16, largest=False).indices[:, 1:]
    length = (Y[:, None] - Y[nb]).norm(dim=2)
    i, j = (length < 5 * length.median()).nonzero(as_tuple=True)
    part = connected_components(coo_matrix((np.ones(len(i)), (i, nb[i, j])), shape=(8000, 8000)), directed=False)[1]
    assert np.bincount(part).max() > 0.95 * 8000


@cuda
def test_many_small_sheets_stay_whole():
    """A start under a kernel wider than the sheets pushes their patches over each other."""
    whole = 0
    for seed in range(3):
        X, y, U = _sheets(60_000, k=60, seed=seed)
        Y = MERIDIAN(device="cuda", seed=seed).fit_transform(X)
        whole += int((_order(Y, y, U) > 0.9).sum())
    assert whole >= 165                                                                       # of 180; 10 when the start may be wider than the sheets


@cuda
def test_a_few_bridging_rows_do_not_blow_up_the_map():
    """0.2% of the rows lie between the sheets and make one group of all. The global-order force squeezes the sheets; if growth alone answers that, the gaps grow without bound."""
    X, y, U = _sheets(100_000, k=12)
    rng = np.random.default_rng(1)
    w, a, b, t = rng.choice(100_000, 200, replace=False), *rng.integers(0, 100_000, (2, 200)), rng.random((200, 1))
    Z = X.copy()
    Z[w] = (1 - t) * X[a] + t * X[b]
    Y = MERIDIAN(device="cuda", seed=0).fit_transform(Z)
    y[w] = -1
    center = np.stack([np.median(Y[y == c], 0) for c in range(12)])
    radius = np.median([np.median(np.linalg.norm(Y[y == c] - center[c], axis=1)) for c in range(12)])
    gap = np.linalg.norm(center[:, None] - center[None], axis=2).max()
    assert gap / radius < 500                                                                 # 16 in the input; 40,000 without a bound on the squeeze
    assert _recall(Z, Y, rows=1000) > 0.85


@cuda
def test_islands_lie_beside_their_relatives():
    """Clusters in groups: nothing but far links and moves tells a cluster, once separate, where its group is."""
    rng = np.random.default_rng(0)
    group, sub = rng.integers(0, 8, 60_000), rng.integers(0, 12, 60_000)
    c = 30 * rng.standard_normal((8, 20))[group] + 8 * rng.standard_normal((8, 12, 20))[group, sub]
    X = (c + rng.standard_normal((60_000, 20))).astype(np.float32)
    Y = MERIDIAN(device="cuda", seed=0).fit_transform(X)
    lab = group * 12 + sub
    center = np.stack([np.median(Y[lab == j], 0) for j in range(96)])
    d = np.linalg.norm(center[:, None] - center[None], axis=2) + 1e9 * np.eye(96)
    assert (np.argsort(d, 1)[:, :6] // 12 == np.arange(96)[:, None] // 12).mean() > 0.9
