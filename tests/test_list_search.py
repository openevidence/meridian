"""Regression and exactness tests for query-time inverted-list selection."""
import pytest
import torch

from meridian._graph_cuda import ListSearch


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ties", [2, 41])
def test_float_rounding_cannot_drop_a_strictly_better_neighbor(device, ties):
    # Around rank 15, all these squared distances round to exactly 1 in float32,
    # but the rows nearest the origin have the largest indices. Concentrate the
    # contenders in one warp lane. Test one crossing and a dense tie separately.
    x = torch.full((8192, 3), 4.0, device=device)
    x[::128, :] = 0
    x[:14 * 128:128, 0] = 0.5
    x[14 * 128::128, 0] = 2
    contenders = x[14 * 128:(14 + ties) * 128:128]
    contenders[:, 0] = 1
    contenders[:, 1] = torch.arange(ties, 0, -1, device=device) * 1e-6
    q = torch.zeros(7, 3, device=device)
    assert torch.unique(contenders.square().sum(1)).item() == 1.0
    cent = torch.zeros(1, 3, device=device)
    assignment = torch.zeros(len(x), device=device, dtype=torch.int32)
    expected = torch.cat([torch.arange(14, device=device), torch.tensor([13 + ties], device=device)]) * 128
    for ref in [x, x.T.contiguous().T]:
        ids, d = ListSearch(ref, assignment, cent, 1)(q, 15)
        assert torch.equal(ids, expected.expand_as(ids))
        assert torch.equal(d, (q[:, None] - ref[ids]).norm(dim=-1))


@pytest.mark.parametrize("device", DEVICES)
def test_rows_at_equal_distances_are_kept_by_their_ids(device):
    # Counts: many rows at the same distance, whose distances in single precision differ from list to list.
    from meridian._graph_cuda import _query_lists
    from meridian._list_search import _exact_lists
    g = torch.Generator().manual_seed(5)
    x = torch.poisson(torch.full((6500, 8), 0.3), generator=g) - 0.3
    x, q = x[:6000], x[6000:].to(device)
    centers = x[torch.randperm(len(x), generator=g)[:6]] + 0.01 * torch.randn(6, 8, generator=g)
    labels, order = torch.cdist(x, centers).argmin(1).sort(stable=True)
    x, labels, centers = x[order].to(device), labels.to(device), centers.to(device)
    search = ListSearch(x, labels, centers, 3)
    ids, _ = search(q, 15)
    expected = _exact_lists(x, q, _query_lists(q, centers, 3)[0], search.ends, 15)
    assert torch.equal(ids.sort(1).values, expected.sort(1).values)


@pytest.mark.parametrize("device", DEVICES)
def test_many_winners_in_one_lane_and_exact_ties(device):
    x = torch.ones(16384, 5, device=device)
    x[::128] = 0
    centers = torch.zeros(3, 5, device=device)
    labels = torch.ones(len(x), dtype=torch.int32, device=device)
    q = torch.zeros(3, 5, device=device)
    ids, d = ListSearch(x, labels, centers, 3)(q, 60)
    assert torch.equal(ids, (torch.arange(60, device=device) * 128).expand_as(ids))
    assert not d.any()


@pytest.mark.parametrize("device", DEVICES)
def test_short_lists_and_distant_queries_cover_the_whole_reference(device):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1401, 13, generator=g).to(device)
    x[0] = 10.0
    centers = torch.stack([x[0], x[1:].mean(0)])
    labels = torch.ones(len(x), dtype=torch.int32, device=device)
    labels[0] = 0
    q = torch.randn(53, 13, generator=g).to(device)
    q[:2] = x[0]
    q[2:] *= torch.logspace(4, 25, len(q) - 2, device=device)[:, None]
    ids, d = ListSearch(x, labels, centers, 1)(q, 11)
    u, r = q.double(), x.double()
    ref = (r.square().sum(1) - 2 * (u[:, None] * r).sum(2)).argsort(dim=1)[:, :11]
    assert torch.equal(ids.sort().values, ref.sort().values)
    assert bool(torch.isfinite(d).all()) and int(ids.min()) >= 0 and int(ids.max()) < len(x)
    assert torch.equal(d, (u[:, None] - r[ids]).norm(dim=2).float())


@pytest.mark.parametrize("device", DEVICES)
def test_scan_selects_only_probed_rows_with_bounded_fallback(device, monkeypatch):
    from meridian import _list_search as search
    g = torch.Generator().manual_seed(22)
    x = torch.randn(850, 21, generator=g).to(device)
    q = torch.randn(5, 21, generator=g).to(device)
    ends = torch.tensor([0, 0, 3, 4, 200, len(x)], device=device, dtype=torch.int32)
    lists = torch.tensor([[0, 3], [1, 4], [1, 3], [4, 3], [2, 0]], device=device, dtype=torch.int16)
    d2 = (q.double()[:, None] - x.double()).square().sum(2)
    row = torch.arange(len(x), device=device)
    selected = torch.zeros_like(d2, dtype=torch.bool)
    for col in lists.long().T:
        selected |= (row >= ends[col, None]) & (row < ends[col + 1, None])
    a, i = d2.masked_fill(~selected, float("inf")).sort(dim=1)
    truth = torch.where(torch.isfinite(a[:, :8]), i[:, :8], -1).sort().values
    ref = search.transfer_reference(x.cpu(), torch.device(device))
    assert ref.stride() == (1, (len(x) + 3) // 4 * 4) and torch.equal(x, ref)
    for _ in range(2):
        ids = search.scan_lists(ref, q, lists, ends, 8)
        assert torch.equal(ids.sort().values, truth)
        monkeypatch.setattr(search, "_launch_ex", lambda *args: False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tiles_with_tails_and_unequal_lists():
    from meridian._list_search import scan_lists
    g = torch.Generator().manual_seed(31)
    x = torch.randn(1705, 13, generator=g).cuda().T.contiguous().T
    ends = torch.tensor([0, 5, 1471, 1471, len(x)], dtype=torch.int32, device=x.device)
    q = torch.randn(39, 13, generator=g).cuda()
    lists = torch.randint(0, 4, (len(q), 1), generator=g, dtype=torch.int16).cuda()
    row = torch.arange(len(x), device=x.device)
    c = lists.long()
    valid = (row >= ends[c]) & (row < ends[c + 1])
    d2 = (q.double()[:, None] - x.double()).square().sum(2)
    a, i = d2.masked_fill(~valid, float("inf")).sort(dim=1)
    for k in (1, 17, 64):
        expected = torch.where(torch.isfinite(a[:, :k]), i[:, :k], -1)
        got = scan_lists(x, q, lists, ends, k)
        assert torch.equal(got.sort().values, expected.sort().values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_reference_rows_do_not_disappear_in_a_dense_batch():
    # All the distinct points within each cloud round to a dot-product distance
    # of zero. The fitted point itself must still be the first hit for every row.
    half = torch.zeros(1024, 3, device="cuda")
    half[:, 0] = 1
    half[:, 1] = torch.arange(len(half), device="cuda") * 1e-8
    x = torch.cat((half, -half))
    labels = torch.zeros(len(x), dtype=torch.int32, device=x.device)
    search = ListSearch(x, labels, x.mean(0, keepdim=True), 1)
    ids, d = search(x, 15)
    assert torch.equal(ids[:, 0], torch.arange(len(x), device=x.device))
    assert not d[:, 0].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_center_screen_preserves_probes_and_far_decision():
    from meridian._graph_cuda import _query_lists, _squared_distances
    from meridian.primitives import far_norm_threshold

    g = torch.Generator().manual_seed(423)
    q = torch.randn(1503, 35, generator=g).cuda()
    centers = torch.randn(257, 35, generator=g).cuda()
    centers[1:45] = centers[0]
    q[:19] = centers[0]
    q[19:202] *= 1e22
    q[202:376] = 0
    q[202:376, 0] = far_norm_threshold(q.dtype) + torch.linspace(-1, 1, 174, device=q.device)
    _, exact = next(_squared_distances(q, centers))
    for p in (1, 33, len(centers)):
        v, expected = exact.topk(p, 1, largest=False)
        tab, ordinary = _query_lists(q, centers, p)
        assert torch.equal(ordinary, v[:, 0] <= far_norm_threshold(q.dtype) ** 2)
        assert torch.equal(tab.long().sort(1).values, expected.sort(1).values)
        with torch.autocast("cuda"):
            tab2, ordinary2 = _query_lists(q, centers, p)
        assert torch.equal(tab2.long(), expected)
        assert torch.equal(ordinary2, ordinary)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_vector_loads_do_not_read_outside_a_view():
    from meridian._list_search import scan_lists

    # End exactly at the last element, with no padding on the final feature.
    # Also try a pointer misaligned by one row, even with ample tail storage.
    g = torch.Generator().manual_seed(2)
    n, d = 101, 7
    q = torch.randn(17, d, generator=g).cuda()
    ends = torch.tensor([0, n], device=q.device, dtype=torch.int32)
    lists = torch.zeros((len(q), 1), device=q.device, dtype=torch.int16)
    for offset in (0, 1):
        storage = torch.randn(104 * (d - 1) + n + 8 * offset, generator=g).cuda()
        x = storage.as_strided((n, d), (1, 104), offset)
        exact = (q.double()[:, None] - x.double()).square().sum(2).argsort(1)[:, :15]
        found = scan_lists(x, q, lists, ends, 15)
        assert torch.equal(found.sort(1).values, exact.sort(1).values)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_feature_axis_rejected_before_planning(device):
    from meridian._list_search import scan_lists

    x = torch.empty(3, 0, device=device)
    ends = torch.tensor([0, 3], device=device, dtype=torch.int32)
    lists = torch.zeros((2, 1), device=device, dtype=torch.int16)
    with pytest.raises(AssertionError):
        scan_lists(x, x[:2], lists, ends, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dim", [24, 2000])
def test_rounding_band_uses_visible_candidates_only(dim, monkeypatch):
    from meridian import _list_search as search
    from meridian._opt_cuda import _get_driver

    if _get_driver() is None:
        pytest.skip("needs CUDA bindings")
    # Two contenders per list: 30 rows tied in float, with 15 to keep. Even at
    # high dimension, none of the other 3,825 rows needs to be read again.
    lists = torch.arange(15, device="cuda", dtype=torch.int16)[None].repeat(11, 1)
    ends = torch.arange(16, device="cuda", dtype=torch.int32) * 257
    x = torch.ones(15 * 257, dim, device="cuda")
    rows = (ends[:-1, None] + torch.arange(2, device=x.device)).flatten()
    x[rows, 1:] = 0
    if dim > 24:
        x[rows, 1] = torch.arange(30, 0, -1, device=x.device) * 1e-6
    q = torch.zeros(len(lists), dim, device=x.device)
    assert x[rows].square().sum(1).unique().item() == 1
    expected = (x[rows].double().square().sum(1)).argsort(stable=True)[:15]
    opened = []
    launch = search._launch_ex

    def observe(src, name, tensors, *args, **kwargs):
        if name == b"refine_pages":
            _, _, work, limit, lower, *_ = tensors
            opened.append(int((lower <= limit[work[:, 2].long()].view(torch.int32)).sum()))
        return launch(src, name, tensors, *args, **kwargs)

    def reject(*args, **kwargs):
        pytest.fail("a visible tie caused an exhaustive re-read")

    monkeypatch.setattr(search, "_launch_ex", observe)
    monkeypatch.setattr(search, "_exact_lists", reject)
    got = search.scan_lists(x, q, lists, ends, 15)
    assert torch.equal(got.sort(1).values, rows[expected].sort().values.expand_as(got))
    assert opened and sum(opened) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_short_and_concentrated_lists_share_the_paged_search(monkeypatch):
    from meridian import _graph_cuda as graph, _list_search as search
    from meridian._opt_cuda import _get_driver

    if _get_driver() is None:
        pytest.skip("needs CUDA bindings")
    g = torch.Generator().manual_seed(137)
    x = torch.randn(100003, 13, generator=g).cuda()
    x[:3] += 10
    labels = torch.ones(len(x), device=x.device, dtype=torch.int32)
    labels[:3] = 0
    s = ListSearch(x, labels, torch.stack([x[0], x[-1]]), 1)
    q = torch.stack([x[0], x[-1]])
    truth = torch.cdist(q.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist")
    truth[1, :3] = float("inf")
    expected = truth.topk(15, largest=False).indices

    def reject(*args, **kwargs):
        pytest.fail("short-list fallback abandoned the paged selector")

    monkeypatch.setattr(search, "_exact_lists", reject)
    monkeypatch.setattr(graph, "_exact_lists", reject, raising=False)
    ids, d = s(q, 15)
    assert torch.equal(ids.sort(1).values, expected.sort(1).values)
    assert not d[:, 0].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("api", ["backend", "legacy"])
def test_reduced_product_precision_uses_double_screen(api):
    # PyTorch disallows mixing some settings. Exercise each in a fresh process
    # so the tests neither inherit nor leak a global backend precision setting.
    import subprocess
    import sys

    if api == "backend" and not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        pytest.skip("no per-backend precision API")
    code = """
import sys
import torch
from meridian import _graph_cuda as g, _list_search as ls
from meridian.primitives import far_norm_threshold, far_rank_scores

if sys.argv[1] == 'backend':
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
else:
    torch.backends.cuda.matmul.allow_tf32 = True
rng = torch.Generator().manual_seed(13)
q = torch.randn(50, 17, generator=rng).cuda()
q[:9] *= 1e20
centers = torch.randn(173, 17, generator=rng).cuda()
_, d2 = next(g._squared_distances(q, centers))
v, i = d2.topk(11, largest=False)
found, near = g._query_lists(q, centers, 11)
assert torch.equal(found.long(), i)
assert torch.equal(near, v[:, 0] <= far_norm_threshold(q.dtype)**2)
x, u = centers.double(), q.double()
length = u.norm(dim=1).clamp_min(1.)
ref = far_rank_scores(u, x, x.square().sum(1), length).topk(15, largest=False).indices
assert torch.equal(ls.exhaustive_ids(centers, u, length, 15), ref)
"""
    subprocess.run([sys.executable, "-c", code, api], check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dense_panel_covers_rounding_overflow_and_low_memory(monkeypatch):
    from meridian import _list_search as search
    from meridian._opt_cuda import _get_driver

    if _get_driver() is None or not search._strict_fp32_matmul(True):
        pytest.skip("needs strict GPU matrix products and CUDA bindings")
    # Include two unaligned lists, near ties, exact ties and an overflowing
    # norm. Some queries fit in the compressed results, others need streaming.
    n, d, m, k = 8193, 257, 277, 15
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(n, d, generator=gen).cuda()
    q = torch.randn(m, d, generator=gen).cuda()
    x[:96] = q[0] = 1
    x[96:144] = q[1] = -1
    x[96:144, 0] += torch.arange(48, 0, -1, device=x.device) * 1e-6
    q[2] *= 1e24
    ends = torch.tensor([0, 4151, n], device=q.device, dtype=torch.int32)
    lists = torch.tensor([[0, 1]], device=q.device, dtype=torch.int16).repeat(m, 1)
    lists[1::2] = lists[1::2].flip(1)
    oracle = torch.cdist(q.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist")
    expected = oracle.argsort(dim=1, stable=True)[:, :k].sort(dim=1).values
    seen = []
    tile = search._matrix_tile

    def observe(*args):
        overflow = tile(*args)
        seen.append(len(overflow))
        return overflow

    def out_of_space(*args):
        raise torch.cuda.OutOfMemoryError("no room for product scratch")

    for fn in (observe, out_of_space):
        monkeypatch.setattr(search, "_matrix_tile", fn)
        ids = search.scan_lists(x, q, lists, ends, k)
        assert torch.equal(ids.sort(1).values, expected)
    assert 3 <= sum(seen) < m


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_euclidean_transfer_uses_exact_double_division():
    import numpy as np
    from meridian._metrics import normalize_rows_float32
    from meridian._list_search import transfer_euclidean

    rng = np.random.default_rng(7)
    device = torch.device("cuda")
    shift = 1e-4 * rng.standard_normal(43)
    scale = 1.123456789
    a = rng.standard_normal((1009, 43)).astype(np.float32)
    # Values exactly at (or one representable double from) the rounding
    # midpoint. Replacing division by a rounded reciprocal changes some.
    mid = (a.astype(np.float64) + np.nextafter(a, np.float32(np.inf)).astype(np.float64)) / 2
    mid = mid * scale + shift
    for x in (a, mid, mid[::-1, ::-1], np.nextafter(mid, np.inf), np.nextafter(mid, -np.inf)):
        before = x.copy()
        host = normalize_rows_float32(x, "euclidean", shift, scale)
        placed = transfer_euclidean(x, shift, scale, device).cpu().numpy()
        np.testing.assert_array_equal(placed.view(np.int32), host.view(np.int32))
        np.testing.assert_array_equal(x, before)
    limit = float(np.finfo(np.float32).max)
    for bad in (np.nan, np.inf, -np.inf, np.nextafter(limit, np.inf)):
        with pytest.raises(ValueError):
            transfer_euclidean(np.array([[0., bad]]), None, 1., device)
