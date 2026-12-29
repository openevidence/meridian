"""Independent checks of complete, bounded CUDA row operations."""
import pytest
torch = pytest.importorskip("torch")

from meridian._opt_cuda import _get_driver


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or _get_driver() is None,
                                 reason="needs a CUDA device and cuda-bindings")


class _Given:
    """Weights of the rows that no epoch changes."""

    def __init__(self, weight):
        self.weight = weight

    def update(self, load, count, total):
        pass


def _push(y, weight, grid):
    from meridian._repulsion_cuda import CauchyRepulsion2D
    # Freeze arbitrary positive weights, independent of the patch solver.
    p = CauchyRepulsion2D(len(y), y.device, grid, _Given(weight))
    p(y, keep=True)
    return p


def _kernel(a, b):
    """The Cauchy density of a plane, (1 + d^2 / a)^-a with a = 3 / 2."""
    return (1. + (a.double()[:, None] - b.double()).square().sum(2) / 1.5) ** -1.5


def test_trial_keeps_the_sources_outside_the_mesh():
    g = torch.Generator(device="cuda").manual_seed(9)
    n = 8192
    y = torch.rand(n, 2, device="cuda", generator=g) - 0.5
    y[:32, 0] += 60.
    c = torch.ones(n, device=y.device)
    c[:32] = 1.e6
    p = _push(y, c, 128)
    assert int(p._outside(y).sum()) == 32
    row = torch.arange(32, n, device=y.device)
    q, alone, cost = -y[row], torch.arange(len(row), device=y.device), torch.zeros((1, len(row)), device=y.device)
    p.add_cost(y[row].contiguous(), row, (q - y[row])[None].contiguous(), alone, alone.int(), alone.int() + 1, 1., 1., cost)
    cost = cost[0].double()
    for a in range(0, len(q), 256):
        sl = slice(a, a + 256)
        i = row[sl]
        diff = _kernel(q[sl], y) - _kernel(y[i], y)
        diff[torch.arange(len(i), device=y.device), i] = 0.
        ref = n / p.Z * c[i].double() * (diff * c.double()).sum(1)
        assert float((cost[sl] - ref).norm()) < 0.005 * float(ref.norm())


def test_piece_drops_each_moving_partner_at_its_own_weight():
    n, group = 4053, 17
    g = torch.Generator(device="cuda").manual_seed(236)
    y = (torch.rand(n, 2, device="cuda", generator=g) - 0.5) * 185.
    row = torch.randperm(n, device="cuda", generator=g)
    piece = torch.arange(n, device=y.device) // group
    first = (group * piece).int()
    last = (first + group).clamp_max(n).int()
    delta = (torch.rand(4, int(piece[-1])+1, 2, device=y.device, generator=g) - 0.5) * 10.
    delta[1].zero_()
    a = y[row[first.long()]] + (torch.rand(n, 2, device=y.device, generator=g) - 0.5) * 0.9
    y[row] = a
    c = torch.rand(n, device=y.device, generator=g).pow(3) + 0.02
    c[row[::group]] = 3.
    p = _push(y, c, 256)
    cost = torch.zeros((len(delta), n), device=y.device)
    p.add_cost(a, row, delta, piece, first, last, 1., 1., cost)
    assert bool(torch.isfinite(cost).all())
    ref = torch.empty_like(cost, dtype=torch.float64)
    for j in range(0, n, 256):
        sl = slice(j, j+256)
        keep = piece[sl, None] != piece[None]
        weight = n / p.Z * c[row[sl], None].double() * c[row].double()
        old = _kernel(a[sl], a)
        for t, shift in enumerate(delta):
            new = _kernel(a[sl] + shift[piece[sl]], a)
            ref[t, sl] = (weight * (new - old) * keep).sum(1)
    assert float((cost.double() - ref).norm()) < 0.001 * float(ref.norm())


def test_exact_storage_rejects_one_late_unrepresentable_value(monkeypatch):
    from meridian import _affine as rows
    dev = torch.device("cuda")
    monkeypatch.setattr(rows, "_step", lambda d: 113)
    x = torch.randn(3111, 39, generator=torch.Generator().manual_seed(91)).half().float()
    source = rows.pack_rows(x.numpy(), dev)
    assert source is not None
    expected = ((x.double().to(dev) - source.shift) / source.scale).float()
    assert torch.equal(expected, source[:len(x)])
    x[-1, -1] = 1.00001
    assert rows.pack_rows(x.numpy(), dev) is None


@pytest.mark.parametrize("binary", [False, True])
def test_complete_ranks_under_queue_spills(binary, monkeypatch):
    from meridian import _screen as s
    dev = torch.device("cuda")
    n, d, k = 1153, 65, 17
    if not s.supported(n, d, dev):
        pytest.skip("needs signed byte matrix instructions")
    g = torch.Generator(device=dev).manual_seed(14)
    x = torch.randn(n, d, generator=g, device=dev)
    if binary:
        x = (x > 0.).float()
        x[:76].zero_()
    else:
        x[:n//2] += 1.e5
    monkeypatch.setattr(s, "_ROWS", 359)
    monkeypatch.setattr(s, "_HITS", 1207)
    monkeypatch.setattr(s, "_TABLE", n)
    copy = x.clone()
    order, idx, dist, labels, plan = s.fit_knn(x, k, seed=91)
    assert plan.probes == len(plan.centers) and torch.equal(copy[order], x)
    assert not bool((idx == torch.arange(n, device=dev)[:, None]).any())
    ref = torch.cdist(x.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist")
    ref.fill_diagonal_(float("inf"))
    rank = ref.argsort(dim=1, stable=True)[:, :k]
    assert torch.equal(dist, ref.gather(1, rank).float())
    assert torch.equal(idx.long(), rank)


def test_sparse_edge_round_trip():
    from meridian import _edge_storage as edges
    from meridian._graph_cuda import SharedNeighborGraph
    dev = torch.device("cuda")
    n, k = 66041, 7
    row = torch.arange(n, device=dev)
    offset = torch.tensor([1, -1, 32767, 32768, -32768, -32769, 60600], device=dev)
    ids = ((row[:, None] + offset) % n).int()
    d = offset.abs().float()[None].expand(n, k).contiguous()
    graph = SharedNeighborGraph(ids.clone(), d, 4).symmetrise()
    y = torch.randn(n, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(9))
    f, m = graph.attract(y, torch.empty_like(y)), graph.row_mass()
    share = graph.among(y, 0.25, torch.empty_like(y))
    own, others = y.double(), y[ids[:, :4].long()].double()                                   # a row and its k_local = 4 nearest
    usual = 1.25 * others.var(1).sum(1)                                                       # how far one of them would be from the mean of four others
    keep = (0.25 + 0.75 * (1.0 - usual / (own - others.mean(1)).square().sum(1)).clamp_min(0.0))[:, None]
    assert float((share - (keep * own + (1.0 - keep) * (own + others.sum(1)) / 5.0)).abs().max()) < 2e-6
    edges.compress(graph)
    for j in range(k):
        assert torch.equal(edges.select(graph, row.int(), torch.full_like(row, j)), ids[:, j])
    assert torch.equal(m, graph.row_mass())
    assert torch.equal(f, graph.attract(y, torch.empty_like(y)))
    assert torch.equal(share, graph.among(y, 0.25, torch.empty_like(y)))


@pytest.mark.parametrize("offset", [2.**23 + 1., -(2.**23 + 2.)])
def test_narrow_mesh_keeps_the_spline_halo(offset):
    """The geometric centre need not be representable at the input precision."""
    from meridian._repulsion_cuda import CauchyRepulsion2D
    y = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], device="cuda")
    y.add_(offset)
    push = CauchyRepulsion2D(len(y), y.device, 128)
    push.for_trial = True
    push._set_box(y.amin(0).tolist(), y.amax(0).tolist(), 0)
    box = push.box
    # Inspect support before attempting to sample the field.
    local = y - box[3:] if len(box) > 3 else y
    u = (local - box[:2]) / box[2]
    assert bool((u >= 1).all() and (u < push.G - 2).all())
    push(y, count=True, keep=True)
    q = _kernel(y, y)
    q.fill_diagonal_(0.)
    torch.testing.assert_close(push.pot.double(), q.sum(1), rtol=1.e-4, atol=1.e-4)
    torch.testing.assert_close(push.held.double(), (q * q ** (2 / 3)).sum(1), rtol=1.e-4, atol=1.e-4)
