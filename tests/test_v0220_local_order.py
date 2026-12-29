"""The order among neighbours: a fit ends with an ascent of the recall at all small sizes. And the start: sheets enter it whole, under a kernel that is no wider than the start needs."""
import math

import numpy as np
import pytest
torch = pytest.importorskip("torch")
from scipy.spatial import cKDTree

from meridian import MERIDIAN
from meridian._allrows import linked_reach, stress_layout
from meridian._map_tree import MapTree
from meridian._ranks import _run, edge, kept_ranks, ladder, source

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


def _cloud(n, d=20, groups=5, seed=0):
    r = np.random.default_rng(seed)
    return (6 * r.standard_normal((groups, d))[r.integers(0, groups, n)] + r.standard_normal((n, d))).astype(np.float32)


def _near(A, k):
    return cKDTree(A).query(A, k=k + 1)[1][:, 1:]


def _recall(X, Y, k):
    return float((_near(X, k)[:, :, None] == _near(Y, k)[:, None]).any(2).mean())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3, 5])
def test_the_tree_finds_the_rows_nearest_on_the_map(dim, device):
    r = np.random.default_rng(0)
    Y = np.concatenate([r.standard_normal((3000, dim)), 1e-3 * r.standard_normal((1000, dim)) + 3, np.full((5, dim), 0.25)]).astype(np.float32)
    tree, Q = MapTree(torch.as_tensor(Y, device=device)), (2 * r.standard_normal((300, dim))).astype(np.float32)
    exact = torch.cdist(torch.as_tensor(Q).double(), torch.as_tensor(Y).double()).topk(20, largest=False).values
    got = tree.nearest(torch.as_tensor(Q, device=device), 20).long().cpu()
    assert torch.allclose((torch.as_tensor(Q).double()[:, None] - torch.as_tensor(Y).double()[got]).norm(dim=2), exact, rtol=1e-5, atol=1e-7)
    among = torch.cdist(torch.as_tensor(Y).double(), torch.as_tensor(Y).double()).fill_diagonal_(float("inf")).topk(40, largest=False).values
    own = tree.nearest(None, 40, [0, 1, 7, 39]).long().cpu()
    assert not bool((own == torch.arange(len(Y))[:, None]).any())                             # a row is not its own neighbour, not even among copies
    assert torch.allclose((torch.as_tensor(Y).double()[:, None] - torch.as_tensor(Y).double()[own]).norm(dim=2), among[:, [0, 1, 7, 39]], rtol=1e-4, atol=1e-6)


def _mean_recall(Y, near, around, sizes, ranked, weight, rank):
    """The mean chance of the rows to keep their neighbours, summed over the sizes, in double precision."""
    d = lambda ids: (Y[:, None] - Y[ids]).square().sum(2)
    own, true, total = d(around), d(near), 0.0
    own = torch.cat([own[:, :ranked].sort(1).values, own[:, ranked:]], 1)
    for s, a, b in sizes:
        R2 = own[:, a:b].log().mean(1).exp()                                                  # of the disc that holds s rows
        chance = 1.0 / (1.0 + true[:, rank <= s] / R2[:, None])
        beta = torch.special.gammaln(torch.tensor(2.0 * s)) - 2 * torch.special.gammaln(torch.tensor(float(s)))
        t = torch.linspace(0, 1, 4001, dtype=torch.float64)[1:-1]                             # I(s, s) by the trapezoid rule, with the exact slope for autograd
        density = (beta + (s - 1) * (t.log() + (1 - t).log())).exp()
        table = torch.cat([torch.zeros(1), torch.cumulative_trapezoid(density, t)])
        x = chance.detach()
        slope = (beta + (s - 1) * (x.log() + (1 - x).log())).exp()
        level = torch.as_tensor(np.interp(x.numpy(), t.numpy(), table.numpy()))
        total = total + ((level + slope * (chance - x)) * weight[rank <= s]).sum() / s
    return total


@pytest.mark.parametrize("device", DEVICES)
def test_the_forces_are_the_gradient_of_the_recall(device):
    n, k, known = 300, 15, 60
    X = torch.as_tensor(_cloud(n, d=6, groups=1)).double()
    order = torch.cdist(X, X).fill_diagonal_(float("inf")).argsort(1)[:, :known]
    ranks, weight = kept_ranks(k, known)
    near, Y = order[:, ranks].to(torch.int32), (X[:, :2] + 0.3 * X[:, 2:4]).float()
    sizes, columns, ranked = ladder(n, k, known)
    around = MapTree(Y).nearest(None, max(columns) + 1, columns)
    y = Y.double().requires_grad_()
    _mean_recall(y, near.long(), around.long(), sizes, ranked, torch.tensor(weight).double(), torch.tensor(ranks) + 1).backward()
    share = [math.exp(math.lgamma(2 * s) - 2 * math.lgamma(s) - s * math.log(4.0)) / s for s, _, _ in sizes]
    g, radius = torch.zeros((n, 2), device=device), torch.empty(n, device=device)
    put = lambda v, t: torch.tensor(v, dtype=t, device=device)
    _run(source(sizes, columns), b"rank_forces", (Y.to(device).contiguous(), near.to(device).contiguous(), around.to(device).contiguous(), put(sizes, torch.int32), put(share, torch.float32), put(ranks, torch.int32) + 1,
         put(weight, torch.float32), g, radius), (n, 0, len(ranks), len(columns), ranked, len(sizes), max(z for z, (s, _, _) in enumerate(sizes) if s <= k), 0.0), n)
    g = -2.0 * g.double().cpu()                                                               # the kernel leaves out the 2 of the squared distance
    assert float((g - y.grad).norm() / y.grad.norm()) < 1e-3
    assert torch.allclose(radius.cpu().double(), (Y.double()[:, None] - Y.double()[around.long()[:, edge(k)[0]:edge(k)[1]]]).square().sum(2).log().mean(1).mul(0.5).exp(), rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_a_row_moves_as_far_as_its_force_tells(device):
    """By the share |f| / (1 + |f|) of the longest step, f being the force in units of the row's own disc, or of a usual one if that is smaller."""
    r, n = np.random.default_rng(0), 500
    Y, g, radius = (torch.as_tensor(v.astype(np.float32)) for v in (r.standard_normal((n, 2)), r.standard_normal((n, 2)) * 10.0 ** r.uniform(-4, 3, (n, 1)), np.exp(r.standard_normal(n))))
    unit = radius.double().clamp_max(1.5)[:, None]
    f = g.double() * unit
    expected = Y.double() - 0.1 * unit * f / (1.0 + f.norm(dim=1, keepdim=True))
    sizes, columns, _ = ladder(n, 15, 60)
    y, g = Y.to(device, copy=True), g.to(device, copy=True)
    _run(source(sizes, columns), b"rank_step", (y, g, radius.to(device)), (n, 1.5, 0.1), n)
    assert torch.allclose(y.double().cpu(), expected, atol=1e-6) and not bool(g.any())


@pytest.mark.parametrize("device", DEVICES)
def test_noise_leaves_no_holes_in_the_map(device):
    """The rows that one expects in the largest empty disc at a place drawn at random: 1 in a random scatter. An ascent whose steps do not depend on the size of the forces pushes holes into the map of a
    Gaussian, 1.25 here."""
    empty = []
    for seed in range(3):
        r = np.random.default_rng(seed)
        Y = np.asarray(MERIDIAN(device=device, seed=seed).fit_transform(r.standard_normal((5000, 50)).astype(np.float32)), float)
        centre = np.median(Y, 0)
        size, angle = np.quantile(np.linalg.norm(Y - centre, axis=1), 0.9) * np.sqrt(r.random(20000)), 2 * np.pi * r.random(20000)
        d = cKDTree(Y).query(centre + np.c_[size * np.cos(angle), size * np.sin(angle)], k=[1, 200])[0]
        empty.append(np.mean(200 * (d[:, 0] / d[:, 1]) ** 2))
    assert np.mean(empty) < 1.1, empty


@pytest.mark.parametrize("device", DEVICES)
def test_a_fit_keeps_the_nearest_neighbours(device):
    X = _cloud(4000)
    Y = MERIDIAN(device=device, seed=0).fit_transform(X)
    assert _recall(X, Y, 1) > 0.35 and _recall(X, Y, 5) > 0.30


@pytest.mark.parametrize("n", [4, 5, 9, 17, 40])
def test_the_smallest_sets_have_an_end_too(n):
    X = _cloud(n, d=4, groups=1)
    Y = MERIDIAN(device="cpu", seed=0).fit_transform(X)
    assert np.isfinite(Y).all() and len(np.unique(Y, axis=0)) == n


def _strips(count=6, long=16, wide=4, apart=15.0):
    """Patches on long sheets, each sheet in two dimensions of its own and at the same distance from every other."""
    u = np.stack(np.meshgrid(np.arange(long), np.arange(wide), indexing="ij"), 2).reshape(-1, 2).astype(float)
    u, m = u - u.mean(0), long * wide
    P = np.zeros((count * m, 3 * count))
    for c in range(count):
        P[c * m:(c + 1) * m, 2 * c:2 * c + 2], P[c * m:(c + 1) * m, 2 * count + c] = u, apart / 2**0.5
    return torch.as_tensor(P), torch.as_tensor(u), [(np.arange(c * m, (c + 1) * m), u) for c in range(count)]


def _mirrored(Z, u):
    """Share of the patches around which the map has the other orientation than around most."""
    near = torch.cdist(u, u).topk(9, largest=False).indices
    turn = []
    for i in range(len(u)):
        A = torch.cat([u[near[i]] - u[near[i]].mean(0), torch.ones(9, 1, dtype=torch.float64)], 1)
        turn.append(float(torch.linalg.det(torch.linalg.lstsq(A, Z[near[i]].double()).solution[:2])) > 0)
    return min(np.mean(turn), 1 - np.mean(turn))


def test_sheets_enter_the_start_whole():
    """Side by side in one map, long sheets show their edges to its main axes. Unfolded from there they are twisted, and a map cannot turn half a sheet over."""
    P, u, charts = _strips()
    D, mass = torch.cdist(P, P), torch.ones(len(P), dtype=torch.float64)
    J = torch.eye(len(P), dtype=torch.float64) - 1.0 / len(P)
    # The largest five eigenvalues tie. Use the same pair of principal
    # axes as fit(), rather than a thread-dependent pair from LAPACK.
    from meridian.primitives import burer_monteiro_init
    axes = burer_monteiro_init(D, mass, init="pca")
    gram = -0.5 * J @ D.square() @ J
    top = torch.linalg.eigvalsh(gram)[-1]
    basis = axes / torch.linalg.vector_norm(axes, dim=0)
    tol = len(P) * torch.finfo(D.dtype).eps
    torch.testing.assert_close(basis.T @ basis, torch.eye(2, dtype=D.dtype), rtol=tol, atol=tol)
    assert torch.linalg.norm(gram @ basis - top * basis) <= tol * top * torch.linalg.norm(basis)
    stress = lambda Z: float((1 - torch.cdist(Z.double(), Z.double()) / D.clamp_min(1e-9)).square().triu(1).mean())
    before, now = stress_layout(D, mass, axes), stress_layout(D, mass, axes, charts)
    twisted = lambda Z: [_mirrored(Z[c * len(u):(c + 1) * len(u)], u) for c in range(6)]
    assert max(twisted(now)) == 0.0 and max(twisted(before)) > 0.1 and stress(now) < 1.05 * stress(before)             # the twisted start is as good to within a percent, by the machine


def test_the_first_kernel_reaches_as_far_as_the_start_layout_is_wrong():
    side = 12
    grid = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij"), 2).reshape(-1, 2).float()
    linked = (torch.cdist(grid, grid) < 1.1).double()                                         # every patch with the four beside it
    patch = torch.arange(side * side).repeat_interleave(50)
    right = linked_reach(linked, patch, grid)
    wrong = linked_reach(linked, patch, grid[torch.randperm(side * side, generator=torch.Generator().manual_seed(0))])
    assert 2 * 50 <= right <= 5.1 * 50 and wrong > 0.25 * len(patch)
    assert linked_reach(torch.eye(4), torch.arange(4).repeat_interleave(5), grid[:4]) == 20.0  # no links: nothing is known, all rows


@pytest.mark.parametrize("device", DEVICES)
def test_several_long_sheets_stay_whole_and_untwisted(device):
    r = np.random.default_rng(0)
    n, y = 9000, np.repeat(np.arange(3), 3000)
    t, h = 1.5 * np.pi * (1 + 2 * r.random(n)), 21 * r.random(n)
    X = np.zeros((n, 6), np.float32)
    X[:, 0], X[:, 1], X[:, 2], X[np.arange(n), 3 + y] = t * np.cos(t), h, t * np.sin(t), 60.0
    Y = MERIDIAN(device=device, seed=0).fit_transform(X)
    length = 0.5 * (t * np.sqrt(1 + t * t) + np.arcsinh(t))
    for c in range(3):
        u, Z = np.c_[length, h][y == c], Y[y == c]
        turn = []
        for a in np.array_split(np.argsort(u[:, 0]), 20):
            turn.append(np.linalg.det(np.linalg.lstsq(np.c_[u[a] - u[a].mean(0), np.ones(len(a))], Z[a], rcond=None)[0][:2]) > 0)
        assert min(np.mean(turn), 1 - np.mean(turn)) == 0.0
        assert _recall(u, Z, 15) > 0.75


def test_a_factor_of_the_data_changes_nothing():
    """Not even one whose product differs from the quotient in the last bit: data with many equal distances would answer with other neighbours."""
    X = np.random.default_rng(0).integers(0, 17, (1000, 40)).astype(np.float64)
    a, b, c = (MERIDIAN(device="cpu", seed=0).fit(f(X[:900])) for f in (lambda v: v, lambda v: v * 0.1, lambda v: v / 10.0))
    assert np.array_equal(a.embedding_, b.embedding_) and np.array_equal(a.embedding_, c.embedding_)
    places = a.transform(X[900:])
    assert np.array_equal(places, b.transform(X[900:] * 0.1)) and np.array_equal(places, c.transform(X[900:] / 10.0))
