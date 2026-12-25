"""New rows on a finished map: every fitted row is their reference, and they land where their neighbours are densest on the map."""
import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from meridian import MERIDIAN
from meridian.ood import _sensitivity, map_radius2, place_among

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _curves(n, d=20, k=8, seed=0):
    """Rows along k smooth curves in d dimensions, with noise: near rows differ, and a map can keep them near each other."""
    r = np.random.default_rng(seed)
    y, t = r.integers(0, k, n), r.random(n)
    c, a, b = (np.random.default_rng(9).standard_normal((k, d)) * f for f in (6.0, 5.0, 5.0))
    return (c[y] + a[y] * np.cos(3 * t)[:, None] + b[y] * np.sin(3 * t)[:, None] + 0.35 * r.standard_normal((n, d))).astype(np.float32), y


def _recall(X, Y, Xq, Yq, k=15, own=False):
    """Share of the k nearest rows of X that are also among the k nearest on the map; own: the queries are rows of X."""
    a, b = (cKDTree(p).query(q, k=k + own)[1][:, own:] for p, q in ((X, Xq), (Y, Yq)))
    return float((a[:, :, None] == b[:, None]).any(2).mean())


def _evenness(Y, Yq, depth=8):
    """Variance over mean of the number of new rows in cells that hold equally many fitted rows: 1 if they spread alike."""
    cell, c = np.zeros(len(Y), np.int64), np.zeros(len(Yq), np.int64)
    for level in range(depth):
        ax = level % 2
        cut = np.array([np.median(Y[cell == j, ax]) for j in range(1 << level)])
        cell, c = 2 * cell + (Y[:, ax] > cut[cell]), 2 * c + (Yq[:, ax] > cut[c])
    n = np.bincount(c, minlength=1 << depth)
    return float(n.var() / n.mean())


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_keep_their_neighbours_as_well_as_fitted_rows_do(device):
    X, _ = _curves(6000)
    m = MERIDIAN(device=device, seed=0).fit(X[:4500])
    Y, Yq = m.embedding_, m.transform(X[4500:])
    assert _recall(X[:4500], Y, X[4500:], Yq) > 0.93 * _recall(X[:4500], Y, X[:1500], Y[:1500], own=True)


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_of_a_structureless_cloud_spread_like_the_fitted_ones(device):
    """A hub, which is among the nearest rows of very many others, must not collect new rows. (25 in version 0.18; in 0.19 what is left is a drift to the middle.)"""
    X = np.random.default_rng(0).standard_normal((18_000, 30)).astype(np.float32)
    m = MERIDIAN(device=device, seed=0, n_epochs=200).fit(X[:10_000])
    assert _evenness(m.embedding_, m.transform(X[10_000:])) < 11.0


def test_the_order_of_the_reference_does_not_matter():
    g = torch.Generator().manual_seed(0)
    P, r2, d, s = torch.randn(200, 15, 2, generator=g) * 3, 0.2 + torch.rand(200, 15, generator=g), 0.5 + torch.rand(200, 15, generator=g), 0.5 + torch.rand(200, 15, generator=g)
    d[:50, :2] = 0.0                                                                    # two copies of the new row, in two places
    P[:50, 1] = P[:50, 0] + 20.0
    p = torch.randperm(15, generator=g)
    a, b = place_among(P, r2, d, s, 10)[0], place_among(P[:, p], r2[:, p], d[:, p], s[:, p], 10)[0]
    assert torch.allclose(a, b, atol=1e-4)
    at = (a[:50, None] - P[:50, :2]).norm(dim=2).min(1).values
    assert float(at.max()) < 1e-3                                                       # in one of the two places, not between them


def test_new_rows_on_a_line_keep_their_order():
    x = torch.arange(100, dtype=torch.float32)
    Y = torch.stack([x, torch.zeros(100)], 1)
    q = torch.linspace(5.0, 94.0, 900)
    d, i = (q[:, None] - x[None]).abs().topk(15, largest=False)
    y = place_among(Y[i], map_radius2(Y, 15)[i], d, torch.full_like(d, 4.0), 10)[0]
    assert bool((y[1:, 0] - y[:-1, 0] > -1e-3).all()) and float((y[:, 0] - q).abs().max()) < 0.5 and float(y[:, 1].abs().max()) < 1e-6


def test_the_radius_on_the_map_follows_its_density():
    g = torch.Generator().manual_seed(0)
    for dim in (2, 3):
        Y = torch.cat([torch.randn(8000, dim, generator=g), 0.05 * torch.randn(4000, dim, generator=g) + 6, 30 * torch.randn(500, dim, generator=g)])
        exact = cKDTree(Y.numpy()).query(Y.numpy(), k=16)[0][:, -1]
        ratio = map_radius2(Y, 15).sqrt().numpy() / exact
        assert 0.7 < np.median(ratio) < 1.4 and np.quantile(ratio, 0.02) > 0.25 and np.quantile(ratio, 0.98) < 3.0


def test_the_derivative_of_a_place():
    g = torch.Generator().manual_seed(0)
    r = lambda *n: torch.randn(*n, dtype=torch.float64, generator=g)
    X = r(400, 6)
    P, s, R2 = 0.3 * r(400, 2) + 0.5 * X[:, :2], torch.cdist(X, X).topk(16, largest=False).values[:, 1:].mean(1), torch.full((400,), 0.4, dtype=torch.float64)

    def place(x):
        d, i = torch.cdist(x, X).topk(15, largest=False)
        return *place_among(P[i], R2[i], d, s[i], 400), i, d
    x = 0.7 * r(40, 6)
    y, w, i, d = place(x)
    G = _sensitivity(y, P[i], R2[i], w, x, X[i], d)
    J = torch.stack([(place(x + 1e-6 * e)[0] - place(x - 1e-6 * e)[0]) / 2e-6 for e in torch.eye(6, dtype=torch.float64)], 2)
    calm = J.flatten(1).norm(dim=1) < 100                                               # not where the place jumps to another group
    error = (G - J @ J.transpose(1, 2)).flatten(1).norm(dim=1) / G.flatten(1).norm(dim=1)
    assert int(calm.sum()) > 30 and float(error[calm].median()) < 1e-3
    at_a_row = _sensitivity(y, P[i], 1e-3 * R2[i], w, x, X[i], torch.zeros_like(d))
    assert bool((at_a_row == 0).all())                                                  # and finite: the map is flat at a fitted row


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_joins_a_frozen_map(device):
    """Ordinary rows land where transform() puts them; rows of a kind that the map has never seen find room of their own."""
    X, y = _curves(7000, k=9)
    old, new = np.flatnonzero(y[:5500] < 8), np.r_[np.flatnonzero(y == 8)[:300], 5500 + np.flatnonzero(y[5500:] < 8)]
    m = MERIDIAN(device=device, seed=0, atlas_size=2000 if device == "cuda" else 20_000).fit(X[old])
    before, known = m.embedding_.copy(), y[new] < 8
    straight = m.transform(X[new])
    m.partial_fit(X[new])
    Y = m.embedding_
    assert np.array_equal(Y[:len(old)], before) and len(m._X_ref) == len(Y)
    joined = Y[len(old):]
    ref = _recall(X[old], before, X[new][known], straight[known])
    assert _recall(X[old], before, X[new][known], joined[known]) > 0.85 * ref
    kind = y[np.r_[old, new]]
    near = cKDTree(Y).query(joined[~known], k=16)[1][:, 1:]
    assert (kind[near] == 8).mean() > 0.8


@cuda
def test_list_search_finds_the_nearest_rows():
    from meridian._graph_cuda import probe_knn
    X = torch.as_tensor(_curves(20_000)[0], device="cuda")
    q = torch.as_tensor(_curves(500, seed=5)[0], device="cuda")
    search = probe_knn(X, 60, seed=0)[4]
    i, d = search(q, 15)
    true = torch.cdist(q.double(), X.double()).topk(15, largest=False)
    assert float((i[:, :, None] == true.indices[:, None]).any(2).double().mean()) > 0.97
    assert torch.allclose(d.double(), (q[:, None].double() - X[i].double()).norm(dim=2), atol=1e-3)
    one = [search(q[j:j + 1], 15) for j in range(20)]                                       # few queries are searched in another way, with the same result
    assert torch.equal(torch.cat([a for a, _ in one]), i[:20]) and torch.equal(torch.cat([b for _, b in one]), d[:20])
    twin = X[:50] + 1e-5 * torch.randn_like(X[:50])                                     # closer to a row than products of coordinates can tell
    i2, d2 = search(twin, 15)
    assert torch.equal(i2[:, 0], torch.arange(50, device="cuda")) and bool((d2[:, 0] < 1e-3).all()) and bool((d2[:, 0] > 0).all())
    assert bool((search(X[:50].clone(), 15)[1][:, 0] == 0).all())
    far = q.clone()
    far[0] *= 1e20                                                                      # its squares overflow
    i, d = search(far, 15)
    assert bool(torch.isfinite(d).all()) and int(i.min()) >= 0 and int(i.max()) < 20_000


@cuda
def test_a_joint_update_draws_landmarks_from_the_full_reference():
    X, _ = _curves(5000)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=1500).fit(X[:4500])
    assert len(m._X_ref) == 4500 and np.allclose(m._ref_ht_weights, 1.0)
    m.partial_fit(X[4500:], freeze_reference=False, atlas_size=1500)
    assert m._is_atlas and len(m._X_ref) == 1500 and abs(float(np.sum(m._ref_ht_weights)) - 5000) < 1
    assert np.isfinite(m.embedding_).all() and np.isfinite(m.transform(X[:50])).all()


@pytest.mark.parametrize("options", ({"atlas_size": 300}, {}))
def test_diagnostics_with_a_single_neighbour(options):
    X = np.random.default_rng(0).standard_normal((900, 6)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_neighbors=1, **options).fit(X)
    assert all(np.isfinite(v).all() for v in m.transform_with_diagnostics(X[:20] + 0.01).values())


@cuda
def test_a_reference_too_large_for_the_card_is_searched_on_the_cpu(monkeypatch):
    X, _ = _curves(5000)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=1500).fit(X[:4500])
    on_gpu = m.transform(X[4500:])
    m._dev_cache = None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 20, 1 << 30))
    torch.cuda.empty_cache()
    with pytest.warns(RuntimeWarning, match="placing new rows on the CPU"):
        on_cpu = m.transform(X[4500:])
    assert m._dev_cache["dev"].type == "cpu"
    assert np.quantile(np.abs(on_cpu - on_gpu).max(1), 0.95) < 1e-2 * np.abs(on_gpu).max()
    m.partial_fit(X[4500:])
    assert len(m._X_ref) == 5000 and np.isfinite(m.embedding_).all()


def test_v0190_map_radius2_empty_and_high_dim_and_large_span():
    """Hardening Fix 2: map_radius2 must handle N=0, n_components=32, and large spans without float32 overflow."""
    from meridian import MERIDIAN
    from meridian.ood import map_radius2

    # N == 0 must return empty tensor rather than raising IndexError
    empty = map_radius2(torch.empty((0, 2), dtype=torch.float32), 15)
    assert empty.shape == (0,)

    # 3D span 1e13 and 2D span 1e20 must stay strictly finite (no float32 span**dim -> +Inf)
    rng = np.random.default_rng(3)
    Y3 = (rng.normal(0.0, 1.0, (200, 3)) * 1e13).astype(np.float32)
    r3 = map_radius2(torch.as_tensor(Y3), 15)
    assert torch.isfinite(r3).all() and (r3 > 0).all()

    Y2 = (rng.normal(0.0, 1.0, (200, 2)) * 1e20).astype(np.float32)
    r2 = map_radius2(torch.as_tensor(Y2), 15)
    assert torch.isfinite(r2).all() and (r2 > 0).all()

    # n_components=32 transform_with_diagnostics must produce finite non-degenerate radii & diagnostics
    X32 = rng.normal(0.0, 1.0, (120, 40)).astype(np.float32)
    r32 = map_radius2(torch.as_tensor(rng.normal(0.0, 1.0, (120, 32)).astype(np.float32)), 15)
    assert torch.isfinite(r32).all() and (r32 > 0).all()
    m = MERIDIAN(n_components=32, device="cpu", n_epochs=25, seed=0).fit(X32[:100])
    diag = m.transform_with_diagnostics(X32[100:], compute_ift=True)
    for k_d, v_d in diag.items():
        assert np.isfinite(v_d).all(), f"Non-finite {k_d} at n_components=32"


def test_v0190_place_among_all_inf_distances_stays_finite():
    """Hardening Fix 4: place_among must never produce NaN when all distances are +Inf with valid=None."""
    from meridian.ood import place_among

    places = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    r2 = torch.ones((1, 3), dtype=torch.float32)
    d_inf = torch.full((1, 3), float("inf"), dtype=torch.float32)
    s = torch.ones((1, 3), dtype=torch.float32)
    y, w = place_among(places, r2, d_inf, s, 5, valid=None)
    assert torch.isfinite(y).all() and torch.isfinite(w).all()


def test_v0190_transform_with_diagnostics_honors_chunk_size(monkeypatch):
    """Hardening Fix 1: transform_with_diagnostics on every-row CUDA must honor caller chunk_size (not override to 100k+)."""
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for every-row transform_with_diagnostics chunk_size check")
    rng = np.random.default_rng(21)
    X_fit = rng.normal(0.0, 1.0, (2500, 16)).astype(np.float32)
    X_q = rng.normal(0.0, 1.0, (5000, 16)).astype(np.float32)
    m = MERIDIAN(device="cuda", atlas_size=1000, n_epochs=40, seed=0).fit(X_fit)
    assert getattr(m, "_every_row", False)

    seen_chunks = []
    orig_place = m._place_neighbors
    def _spy(*args, **kwargs):
        seen_chunks.append(int(kwargs.get("chunk_size", -1)))
        return orig_place(*args, **kwargs)
    monkeypatch.setattr(m, "_place_neighbors", _spy)

    d_1024 = m.transform_with_diagnostics(X_q, chunk_size=1024, compute_ift=True)
    assert seen_chunks and all(c == 1024 for c in seen_chunks), f"chunk_size overridden: {seen_chunks}"
    for k_d, v_d in d_1024.items():
        assert np.isfinite(v_d).all(), f"Non-finite {k_d}"
    # Output must match default chunk_size=4096 within float32 rounding
    d_4096 = m.transform_with_diagnostics(X_q, chunk_size=4096, compute_ift=True)
    assert float(np.max(np.abs(d_1024["Y"] - d_4096["Y"]))) < 1e-5


def test_v0190_gpu_oom_falls_back_cleanly_to_cpu_on_transform_and_append(monkeypatch):
    """Hardening Fix 5: GPU OutOfMemoryError in every-row transform() or _append_every_row() must warn and retry on CPU."""
    import warnings
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for every-row OOM fallback test")
    rng = np.random.default_rng(29)
    X = rng.normal(0.0, 1.0, (2600, 12)).astype(np.float32)
    m = MERIDIAN(device="cuda", atlas_size=1000, n_epochs=35, seed=0).fit(X[:2200])
    assert getattr(m, "_every_row", False)

    # 1. Verify _query_device clamps negative free memory cleanly and includes query bytes
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (0, 1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 1 << 30)
    m._dev_cache = None
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        dev_got = m._query_device(n_queries=500)
    assert dev_got.type == "cpu"
    assert any("0.0 GB are free" in str(w.message) for w in ws)
    monkeypatch.undo()

    # 2. Verify actual torch.cuda.OutOfMemoryError during GPU transform retries cleanly on CPU
    m._dev_cache = None
    ref_y = m.transform(X[2200:2400])
    orig_get = m._get_dev_state
    raised = {"n": 0}
    def _oom_once(dev):
        if dev.type == "cuda" and raised["n"] == 0:
            raised["n"] += 1
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return orig_get(dev)
    monkeypatch.setattr(m, "_get_dev_state", _oom_once)
    m._dev_cache = None
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        y_fb = m.transform(X[2200:2400])
    assert raised["n"] == 1
    assert any("retrying on the CPU" in str(w.message) for w in ws)
    assert np.isfinite(y_fb).all() and float(np.max(np.abs(y_fb - ref_y))) < 1e-4

    # 3. Verify mid-loop GPU->CPU fallback during _append_every_row keeps reference intact & zero drift
    monkeypatch.undo()
    y_before = m.embedding_.copy()
    calls = {"n": 0}
    orig_qd = m._query_device
    def _flip_cpu(n_queries=0):
        calls["n"] += 1
        return torch.device("cpu") if calls["n"] >= 2 else orig_qd(n_queries=n_queries)
    monkeypatch.setattr(m, "_query_device", _flip_cpu)
    m.partial_fit(X[2400:], freeze_reference=True, atlas_size=100)
    assert np.array_equal(m.embedding_[:len(y_before)], y_before)
    assert np.isfinite(m.embedding_).all() and len(m.embedding_) == 2400


def test_v0190_t1a_direct_start_skips_all_rows_scale_shrink():
    """Target 1a: capped joint partial_fit from a direct start must not shrink Y_init with all-rows s*."""
    from meridian import MERIDIAN

    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, (600, 16)).astype(np.float32)
    m = MERIDIAN(device="cpu", atlas_size=300, n_epochs=40, seed=0).fit(X[:200])
    assert not getattr(m, "_is_atlas", False)
    m.partial_fit(X[200:], freeze_reference=False, atlas_size=300)
    assert m.embedding_.shape == (600, 2) and np.isfinite(m.embedding_).all()
