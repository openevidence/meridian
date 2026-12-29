"""The end of a fit: the rows around every row come into the order that they have in the data, for neighbourhoods of all sizes alike."""
import itertools

import numpy as np
import pytest
torch = pytest.importorskip("torch")
from scipy.spatial import cKDTree
from scipy.special import digamma

from meridian import MERIDIAN
from meridian import _host, _order
from meridian._order import _Order, descend, separations, width
from meridian._ranks import kept_ranks

WIDE = [(3.0, 1.0, False)]                                                                 # one step: the rows added to every rank, its length, whether it is about the smallest sizes only
KERNELS = {"group_sums", "rank_profile", "ranks_around", "found_order", "found_ground", "rank_order", "carried_by", "pass_on", "order_step"}
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


def _cloud(n, d=20, groups=5, seed=0):
    r = np.random.default_rng(seed)
    return (6 * r.standard_normal((groups, d))[r.integers(0, groups, n)] + r.standard_normal((n, d))).astype(np.float32)


def _near(A, k):
    return cKDTree(A).query(A, k=k + 1)[1][:, 1:]


def _rough_map(X, noise=0.2, seed=1):
    """The two main axes, shaken."""
    axes = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2]
    return ((X - X.mean(0)) @ axes.T + noise * np.random.default_rng(seed).standard_normal((len(X), 2))).astype(np.float32)


def _put(X, Y, k, device):
    known = min(4 * k, len(X) - 1)
    near = _near(X, known)[:, kept_ranks(k, known)[0]].astype(np.int32)
    return torch.as_tensor(Y, device=device).contiguous(), torch.as_tensor(X, device=device), torch.as_tensor(near, device=device).contiguous(), k, known


def _forces(order, Y, t, far):
    """The forces of step t."""
    order.now.copy_(order.lines[t])
    order.divergence(Y, far)


def _ranks_of(A):
    d = torch.cdist(torch.as_tensor(A).double(), torch.as_tensor(A).double()).fill_diagonal_(-1.0)
    return d.argsort(1).argsort(1).numpy()


def _divergence(X, Y):
    """Per row, between 1 / rank in the data and 1 / rank on the map."""
    r, s = _ranks_of(X), _ranks_of(Y)
    off = ~np.eye(len(r), dtype=bool)
    r, s = r[off].astype(float), s[off].astype(float)
    return float(((1 / r - 1 / s) * (np.log(s) - np.log(r))).sum() / len(X))


@pytest.mark.parametrize("S", [0.0, 7.5])
def test_what_a_pair_feels_is_what_the_divergence_gains_if_the_two_change_places(S):
    r = np.random.default_rng(0)
    X = r.standard_normal((66, 5)).astype(np.float32)
    level = _Order(*_put(X, X[:, :2].copy(), 15, "cpu"), WIDE).levels[0]
    chance, dp, dl = level.pairs(np.array([S]), np.ones(1))[0].astype(float)
    apart, each = separations(level.w)
    s = np.arange(1, 66)
    for _ in range(5):
        rank = r.permutation(65) + 1.0
        p, q = 1 / (rank + S), 1 / (s + S)
        whole = lambda p: ((p - q) * np.log(p / q)).sum()
        for z, e in enumerate(apart):
            for a in range(0, level.w - e, 7):
                if not dp[z, a]:
                    continue                                                              # a pair of another level
                b, height = a + e, each[z] * np.sqrt(chance[z, a] / (4 * np.pi)) * np.exp(-0.125 / chance[z, a])
                other = p.copy()
                other[[a, b]] = p[[b, a]]
                told = ((p[a] - p[b]) * dp[z, a] + np.log(p[a] / p[b]) * dl[z, a]) / height
                assert abs(whole(other) - whole(p) - told) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shown", [True, False])
def test_the_forces_between_single_rows_are_those_of_the_definition(shown, device):
    """All pairs around every row in double precision; the kernel takes some of the distances between two ranks, each for several. As far as two rows cannot be shown their neighbours, one counts in neighbourhoods
    of more than k rows as near as it was on the map found, unless it is nearer in the data."""
    n, k = 64, 21
    X = _cloud(n, d=6, groups=1)
    Y, X_, near, k, known = _put(X, _rough_map(X, noise=0.6, seed=2), k, device)          # every other row is a known neighbour: the ranks are exact
    order = _Order(Y, X_, near, k, known, [(2.0, 1.0, False)])
    order.search(Y)
    s0, r = _ranks_of(Y.cpu()), _ranks_of(X)
    Y = torch.as_tensor(_rough_map(X), device=device)
    order.search(Y)
    level, share = order.levels[0], np.ones(n) if shown else np.linspace(0.0, 1.0, n)
    level.shown.copy_(torch.as_tensor(share, dtype=torch.float32, device=device))
    level.ground = None
    _forces(order, Y, 0, True)
    P = Y.double().cpu().numpy()
    target = 1.0 / (r + 2.0) + (1.0 - share)[:, None] * (1.0 - share) * (1.0 / (np.minimum(r, s0) + k) - 1.0 / (r + k))
    expected = np.zeros((n, 2))
    for i in range(n):
        d2 = ((P[i] - P) ** 2).sum(1)
        o = d2.argsort()[1:]
        d, p, s = d2[o], target[i, o], np.arange(1, n) * 1.0
        a, b = np.triu_indices(n - 1, 1)
        m = np.sqrt(s[a] * s[b])
        chance = np.sqrt(m / (4 * np.pi)) * np.exp(-0.125 / m) * (1 - ((d[b] - d[a]) / (d[b] + d[a])) ** 2) ** m
        w = chance / (b - a) * ((p[a] - p[b]) * np.log((s[b] + 2) / (s[a] + 2)) + np.log(p[a] / p[b]) * (1 / (s[a] + 2) - 1 / (s[b] + 2)))
        f = np.bincount(a, w, n - 1) - np.bincount(b, w, n - 1)
        pull = (f / d)[:, None] * (P[i] - P[o])
        expected[i] += pull.sum(0)
        expected[o] -= pull
    got = (order.g + order.beyond).double().cpu().numpy()
    assert (got * expected).sum() / np.linalg.norm(got) / np.linalg.norm(expected) > 0.98
    assert 0.9 < np.linalg.norm(got) / np.linalg.norm(expected) < 1.1


@pytest.mark.parametrize("device", DEVICES)
def test_blocks_follow_the_data_as_far_as_they_can_be_shown_these(device):
    """All pairs of blocks in double precision, on a map that has changed since it was found."""
    n, k, S = 500, 15, 4.0
    X = _cloud(n, groups=1)
    Y, X_, near, k, known = _put(X, _rough_map(X, noise=2.0, seed=2), k, device)
    order = _Order(Y, X_, near, k, known, [(S, 1.0, False)])
    order.search(Y)
    level, group = order.levels[1], order.groups[0]
    m, low = level.n, 6
    assert len(order.levels) == 2 and level.w == m - 1 and level.low == low
    before = group(Y, 2).double().cpu().numpy()
    Y = torch.as_tensor(_rough_map(X), device=device)
    order.search(Y)
    share = np.random.default_rng(3).uniform(0.0, 1.0, m)
    level.shown.copy_(torch.as_tensor(share, dtype=torch.float32, device=device))
    order.levels[0].counts.zero_()                                                        # no row draws another in, so that no block has to give way
    _forces(order, Y, 0, True)
    got = order.part[1][:m].double().cpu().numpy()
    P, mass = group(Y, 2).double().cpu().numpy(), group.mass.double().cpu().numpy()
    r, s0, S = np.maximum(_ranks_of(level.X.double().cpu()), level.least), _ranks_of(before), S / 8.0
    ends = []
    for c in ((1.0 - share)[:, None] * (1.0 - share), np.zeros((m, m))):                      # and as if all could be shown everything
        target, expected = (1.0 - c) / (r + S) + c / (s0 + S), np.zeros((m, 2))
        for i in range(m):
            d2 = ((P[i] - P) ** 2).sum(1)
            o = d2.argsort()[1:]
            d, p, s = d2[o], target[i, o], np.arange(1, m) * 1.0
            a, b = np.triu_indices(m - 1, 1)
            a, b = (v[s[a] * s[b] > low**2] for v in (a, b))
            q = np.sqrt(s[a] * s[b])
            chance = np.sqrt(q / (4 * np.pi)) * np.exp(-0.125 / q) * (1 - ((d[b] - d[a]) / (d[b] + d[a])) ** 2) ** q
            w = chance / (b - a) * ((p[a] - p[b]) * np.log((s[b] + S) / (s[a] + S)) + np.log(p[a] / p[b]) * (1 / (s[a] + S) - 1 / (s[b] + S)))
            f = np.bincount(a, w, m - 1) - np.bincount(b, w, m - 1)
            pull = (f / d)[:, None] * (P[i] - P[o])
            expected[i] += pull.sum(0)
            expected[o] -= pull * (mass[i] / mass[o])[:, None]
        ends.append(((got * expected).sum() / np.linalg.norm(got) / np.linalg.norm(expected), np.linalg.norm(got) / np.linalg.norm(expected)))
    assert ends[0][0] > 0.98 and 0.9 < ends[0][1] < 1.1 and ends[0][0] > ends[1][0] + 0.02, ends


@pytest.mark.parametrize("device", DEVICES)
def test_the_blocks_are_their_rows_and_no_force_comes_from_nothing(device):
    X = _cloud(3000)
    Y, X_, near, k, known = _put(X, _rough_map(X), 15, device)
    order = _Order(Y, X_, near, k, known, [(S, 1.0, False) for S in (15.0, 1.0, 0.0)])
    sizes = [level.n for level in order.levels]
    assert sizes[0] == 3000 and all(0.1 < b / a < 0.15 for a, b in zip(sizes, sizes[1:])) and sizes[-1] <= width(k) + 1
    first, mass = order.first, order.mass.double()
    assert all(abs(float(mass[a:b].sum()) - 3000) < 1e-2 for a, b in zip(first, first[1:]))
    assert torch.allclose((order.levels[1].X.double() * mass[first[1]:first[2], None]).sum(0) / 3000, X_.double().mean(0), atol=1e-4)
    order.search(Y)
    for t in range(3):
        _forces(order, Y, t, True)
        for g, m in (*((order.g[a:b], mass[a:b]) for a, b in zip(first, first[1:])), (order.beyond, mass[:3000])):
            g = g.double() * m[:, None]                                                  # a block feels what one of its rows feels on average
            assert float(g.abs().sum()) > 1.0 and float(g.sum(0).abs().max() / g.abs().sum()) < 1e-6
        order.g.zero_()


@pytest.mark.parametrize("compiled", [True, False])
def test_no_kernel_writes_to_memory_that_it_was_given_twice(compiled, monkeypatch):
    """A parallel loop is compiled on the promise that no two of its arguments share memory. Where two do, and one of them is written, a processor may lose a part of the result."""
    from meridian import _kernels_cpu

    if compiled and not _host.available():
        pytest.skip("needs the compiled kernels")
    home = _host._accelerator if compiled else _kernels_cpu
    run, faults, seen = home.run, set(), set()

    def watched(name, tensors, *rest):
        arrays = [t if isinstance(t, np.ndarray) else t.numpy() for t in tensors if t is not None]
        shared = []
        for a, b in itertools.combinations([a for a in arrays if a.size], 2):
            ends = [(x.ctypes.data, x.ctypes.data + x.nbytes) for x in (a, b)]
            low, high = max(ends[0][0], ends[1][0]), min(ends[0][1], ends[1][1])
            if low < high:
                both = a.reshape(-1).view(np.uint8)[low - ends[0][0]:high - ends[0][0]]
                shared.append((both, both.copy()))
        done = run(name, tensors, *rest)
        name = name.decode() if isinstance(name, bytes) else name
        seen.add(name)
        faults.update(name for now, before in shared if not np.array_equal(now, before))
        return done

    monkeypatch.setattr(home, "run", watched)
    if not compiled:
        monkeypatch.setattr(_host, "available", lambda: False)
    X = _cloud(6000)
    m = MERIDIAN(device="cpu", seed=0).fit(X[:5000])
    m.transform(X[5000:5400])
    m.partial_fit(X[5400:5700])
    m.partial_fit(X[5700:], freeze_reference=False)
    MERIDIAN(device="cpu", seed=0).fit(X[:300])
    assert not (faults & KERNELS if compiled else faults) and seen >= KERNELS                # some of the other compiled kernels work in place, and are written for it


@pytest.mark.parametrize("device", DEVICES)
def test_places_far_beyond_any_map(device):
    """Squares of such distances are no finite numbers in single precision."""
    X = _cloud(400)
    for scale in (1e12, 1e19, 1e25):
        Y, X_, near, k, known = _put(X, scale * _rough_map(X), 15, device)
        assert bool(torch.isfinite(descend(Y, X_, near, k, known, 40)).all())
    Y, X_, near, k, known = _put(X, _rough_map(X), 15, device)
    assert bool(torch.isfinite(descend(Y, 1e20 * X_, near, k, known, 40)).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_both_devices_feel_the_same():
    X = _cloud(5000, groups=3)
    ends = []
    for device in ("cpu", "cuda"):
        Y, X_, near, k, known = _put(X, _rough_map(X), 15, device)
        order = _Order(Y, X_, near, k, known, [(3.0, 1.0, False)])
        order.search(Y)
        _forces(order, Y, 0, True)
        ends.append([order.g.cpu() + torch.nn.functional.pad(order.beyond.cpu(), (0, 0, 0, len(order.g) - len(Y))), order.radius[0].cpu(), order.levels[0].ground.log().cpu(), *(level.shown.cpu() for level in order.levels)])
    assert float((ends[0][0] - ends[1][0]).norm() / ends[1][0].norm()) < 1e-3
    assert all(float((a - b).abs().mean()) < 1e-3 for a, b in zip(ends[0][1:], ends[1][1:]))                              # rounding decides which of two neighbours is farther if they are as far to the last bit


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [15, 60])
def test_the_descent_lowers_the_divergence_and_leaves_the_map_as_it_is(k, device):
    X = _cloud(3000)
    Y = _rough_map(X)
    args = _put(X, Y, k, device)
    Z = descend(*args, 700).cpu().numpy()
    assert _divergence(X, Z) < 0.9 * _divergence(X, Y)
    recall = lambda P, s: float((_near(X, s)[:, :, None] == _near(P, s)[:, None]).any(2).mean())
    for s, gain in ((1, 0.02), (5, 0.02), (15, 0.02), (50, 0.002)):                                 # at 50 rows part of the gain goes into an even map: 0.0036 on average over 12 such clouds, 0.0098 without that
        assert recall(Z, s) > recall(Y, s) + gain
    far = lambda P: np.linalg.norm(P[:1000, None] - P[1000:2000], axis=2).ravel()
    assert np.corrcoef(far(Y), far(Z))[0, 1] > 0.97
    assert np.array_equal(descend(*args, 0).cpu().numpy(), Y)


@pytest.mark.parametrize("device", DEVICES)
def test_what_blocks_feel_is_handed_down_to_what_belongs_together_in_the_data(device):
    """A row feels what its own block feels and the blocks of its nearest neighbours in the data, of those around it: neighbours in the data are carried alike, whatever blocks they are in."""
    n = 9000
    X = _cloud(n)
    Y, X_, near, k, known = _put(X, _rough_map(X), 15, device)
    order = _Order(Y, X_, near, k, known, WIDE)
    order.search(Y)
    feel = [torch.zeros((n, 2), device=device)] + [torch.randn((level.n, 2), generator=torch.Generator().manual_seed(a)).to(device) for a, level in enumerate(order.levels[1:])]
    order.g[n:] = torch.cat(feel[1:])
    order.beyond.zero_()
    for a in reversed(range(len(order.cells))):
        level, cell = order.levels[a], order.cells[a].long()
        blocks = torch.cat([cell[:, None], cell[level.around.long()]], 1)
        part = 1.0 / (8.0 + torch.cat([torch.zeros((level.n, 1), device=device), torch.exp2(((level.R.long() >> 16) & 0xffff).float() / 2048)], 1))
        first = (blocks[:, :, None] != blocks[:, None, :]).long().cumprod(2).sum(2) == torch.arange(blocks.shape[1], device=device)       # where a block comes for the first time
        among = first.long().cumsum(1).gather(1, (blocks[:, :, None] != blocks[:, None, :]).long().cumprod(2).sum(2)) <= 8                    # one of the eight nearest
        feel[a] = feel[a] + (feel[a + 1][blocks] * (part * among)[:, :, None]).sum(1) / (part * among).sum(1, keepdim=True)
    order.hand_down()
    assert torch.allclose(order.beyond, feel[0], atol=1e-3) and not bool(order.g.any())
    level, cell = order.levels[0], order.cells[0].long()
    nearest = level.around.long().gather(1, ((level.R.long() >> 16) & 0xffff).argmin(1, keepdim=True))[:, 0]
    apart = cell != cell[nearest]
    unlike = lambda v: float((v - v[nearest])[apart].norm(dim=1).median() / v.norm(dim=1).median())
    assert int(apart.sum()) > 1000 and unlike(order.beyond) < 0.6 * unlike(feel[1][cell])


def _ground(level, Y):
    """The area over pi that a row takes at every place, by the definition. ln of the area of the disc that reaches the 4th, the 8th and the 16th nearest of a row, less its mean for so many rows of an even cloud, one a
    unit; the mean over the 16 rows around. From one size to the next, the disc being e^step times as wide as the smaller ones say, the ground grows by step e^-step, or shrinks by the whole step."""
    P, sizes = Y.double().cpu().numpy(), [4, 8, 16]
    near = 2.0 * np.log(cKDTree(P).query(P, k=17)[0][:, sizes]) - digamma(sizes)
    area, *wider = near[level.around[:, :16].long().cpu().numpy()].mean(1).T
    for told in wider:
        step = told - area
        area = area + np.where(step > 0.0, step * np.exp(-step), step)
    return np.exp(area)


@pytest.mark.parametrize("device", DEVICES)
def test_the_ground_of_a_row_has_no_gaps_in_it(device):
    """A disc of 64 rows around a group of 40 far from all others reaches across the gap, as does one of 16 rows around a group of 12. The rows in them take no more ground for that."""
    n = 2000
    r = np.random.default_rng(0)
    group = np.repeat(np.arange(5), [1500, 288, 160, 40, 12])
    middle = np.array([[0.0, 0.0], [90.0, 0.0], [0.0, 80.0], [-60.0, -70.0], [80.0, 90.0]])
    X = (30.0 * r.standard_normal((5, 20))[group] + r.standard_normal((n, 20))).astype(np.float32)
    Y, X_, near, k, known = _put(X, (middle[group] + np.sqrt(np.bincount(group))[group, None] * 0.4 * r.standard_normal((n, 2))).astype(np.float32), 15, device)
    order = _Order(Y, X_, near, k, known, WIDE)
    order.search(Y)
    level, found = order.levels[0], order.levels[0].ground.double().cpu().numpy()
    assert np.allclose(found, _ground(level, Y), rtol=1e-3)
    P = Y.double().cpu().numpy()
    wide = ((P - P[level.around[:, -1].long().cpu().numpy()]) ** 2).sum(1) / level.w
    usual = [np.median(x[group == g]) for x in (found, wide) for g in (3, 4, 0)]
    assert max(usual[:2]) < 4 * usual[2] and min(usual[3:5]) > 20 * usual[5]


@pytest.mark.parametrize("device", DEVICES)
def test_a_group_of_fewer_rows_than_neighbours_stays_together(device):
    """Its rows have no disc of k rows of their own, and ranks do not mind if it swells as a whole. It is to be about as dense as large groups are."""
    r = np.random.default_rng(5)
    sizes = [300] * 12 + [8, 10, 12, 15] * 2
    group = np.repeat(np.arange(len(sizes)), sizes)
    X = (6.0 * r.standard_normal((len(sizes), 30))[group] + r.standard_normal((len(group), 30))).astype(np.float32)
    Y = MERIDIAN(device=device, seed=0).fit_transform(X)
    fifth = lambda P: np.median(cKDTree(P).query(P, k=6)[0][:, -1])
    assert np.median([fifth(Y[group == g]) for g in range(12, 20)]) < 1.5 * fifth(Y)          # of single groups a tenth is up to twice as loose


@pytest.mark.parametrize("device", DEVICES)
def test_near_copies_do_not_hide_the_ground(device):
    """Two rows that are nearly one leave no area between them. The rows around still fill their ground: of the 30 nearest rows, a quarter lies within half the distance to the next one."""
    r = np.random.default_rng(0)
    X = np.repeat((4.0 * r.standard_normal((10, 30))[r.integers(0, 10, 1500)] + r.standard_normal((1500, 30))), 2, 0) + 1e-3 * r.standard_normal((3000, 30))
    Y = MERIDIAN(device=device, seed=0).fit_transform(X.astype(np.float32))
    d = cKDTree(Y).query(Y, k=32)[0]
    inside = (d[:, 1:31] < 0.5 * d[:, 31:]).sum(1)
    assert ((inside - 7.5) ** 2).mean() < 1.5 * 30 * 3 / 16                                # a binomial count has 30 * 3 / 16


@pytest.mark.parametrize("device", DEVICES)
def test_rows_fill_their_place_evenly_where_the_data_say_nothing(device):
    """The disc around a row that reaches the s-th nearest one is as large as s rows take at that place: the likelihood of two counts of s rows, in an area t times as large and in this one, is largest at t = 1; of a wider
    disc only the share 1 / t is ground. Two rows that both have their neighbours around them are left to these, and the k nearest of others mostly."""
    n, k, S = 2000, 15, 3.0
    X = np.random.default_rng(0).standard_normal((n, 50)).astype(np.float32)
    Y, X_, near, k, known = _put(X, np.random.default_rng(1).standard_normal((n, 2)).astype(np.float32), k, device)
    order = _Order(Y, X_, near, k, known, [(S, 1.0, True)])
    order.search(Y)
    level = order.levels[0]
    held = level.shown
    assert float(held.median()) < 0.02                                                    # hardly a neighbour is where it should be
    P, around = Y.double().cpu().requires_grad_(), level.around.long().cpu()
    d2 = (P[:, None] - P[around]).square().sum(2)
    place = d2.detach().argsort(1).argsort(1) + 1.0
    w = around.shape[1]
    assert w == 64 and level.ground.shape == (n,)
    shuffled = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(device)
    held.copy_(torch.linspace(0.0, 1.0, n, device=device)[shuffled])                      # and other numbers, whose part in the force is as large
    level.ground *= torch.linspace(-1.0, 1.0, n, device=device)[shuffled.flip(0)].exp()
    seen = held.double().cpu()
    ground = place * level.ground.double().cpu()[:, None]
    _forces(order, Y, 0, False)
    both = order.g[:n].clone()
    order.g.zero_()
    level.ground = None
    _forces(order, Y, 0, False)
    t = d2 / ground
    worth = torch.where(t < 1.0, 2.0 * (1.0 + t).log() - t.log(), 2.0 * t.log() + 1.0 / t - 2.0 * (1.0 + t).log())         # the integrals over ln t of (t - 1) / (t + 1) and of 1 / t of it
    ((1.0 - seen)[:, None] * (1.0 - seen)[around] / (place + k) * place * worth).sum().backward()
    got = 2.0 * (both - order.g[:n]).double().cpu()
    assert float((got - P.grad).norm() / P.grad.norm()) < 2e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,k", [(900, 15), (60, 15), (900, 40), (150, 40)])
def test_a_row_knows_its_place_on_the_map_found(n, k, device):
    """Up to the last of the rows around it, however many these are: 64, 59, 192 and 149 here."""
    X = _cloud(n, groups=1)
    order = _Order(*_put(X, _rough_map(X), k, device), WIDE)
    order.search(torch.as_tensor(_rough_map(X), device=device))
    level = order.levels[0]
    assert level.w == min(width(k), n - 1)
    found = torch.exp2((level.R.long().cpu() & 0xffff).float() / 2048)
    place = (torch.as_tensor(_rough_map(X))[:, None] - torch.as_tensor(_rough_map(X))[level.around.long().cpu()]).norm(dim=2).argsort(1).argsort(1) + 1.0
    assert float((found / place).log().abs().quantile(0.99)) < 0.35 and abs(float((found[place == level.w] / level.w).log().abs().max())) < 1e-2


@pytest.mark.parametrize("device", DEVICES)
def test_the_blocks_farthest_off_give_way_too(device, monkeypatch):
    """The list of the last level is as long as there are other blocks. What is asked for farther out than that falls to the last of them."""
    X = _cloud(500, groups=1)
    order = _Order(*_put(X, _rough_map(X), 15, device), WIDE)
    order.search(torch.as_tensor(_rough_map(X), device=device))
    order.levels[0].counts.zero_()                                                        # no row draws another in: what blocks give way to is what the test writes
    ring, w, ends = order.ring, order.levels[1].w, []
    assert w < ring.shape[1]
    ask = torch.rand(ring.shape, generator=torch.Generator().manual_seed(0)).to(device)
    last = ask.clone()
    last[:, w - 1] = ask[:, w - 1:].sum(1)
    last[:, w:] = 0.0
    monkeypatch.setattr(ring, "zero_", lambda: ring, raising=False)
    for written in (ask, last, torch.zeros_like(ask)):
        ring.copy_(written)
        order.g.zero_()
        _forces(order, torch.as_tensor(_rough_map(X), device=device), 0, True)
        ends.append(order.part[1].clone())
    assert float((ends[0] - ends[1]).norm()) < 1e-4 * float((ends[1] - ends[2]).norm())


def test_what_lies_beyond_is_looked_at_anew_after_every_search(monkeypatch):
    """A row that has come among those around another one would else be drawn in twice for some steps."""
    seen, divergence = [], _Order.divergence
    monkeypatch.setattr(_Order, "divergence", lambda self, Y, far: (seen.append(far), divergence(self, Y, far))[1])
    X = _cloud(600)
    descend(*_put(X, _rough_map(X), 15, "cpu"), 100)
    steps, begin = 29, 22
    assert len(seen) == steps and [t for t in range(steps) if seen[t]] == sorted({*range(0, begin, 6), *(t for t in (0, 9, 19) if t < begin)})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [3, 4, 5, 9, 17, 40, 65, 66, 67, 90, 270])
def test_the_smallest_sets_have_an_end_too(n, device):
    X = _cloud(n, d=4, groups=1)
    args = _put(X, X[:, :2].copy(), min(15, n - 1), device)
    Z = descend(*args, 100)
    assert Z.shape == (n, 2) and bool(torch.isfinite(Z).all()) and len(Z.unique(dim=0)) == n
    if n > 3:
        Y = MERIDIAN(device=device, seed=0).fit_transform(X)
        assert np.isfinite(Y).all() and len(np.unique(Y, axis=0)) == n


@pytest.mark.parametrize("device", DEVICES)
def test_rows_on_one_place_do_no_harm(device):
    """Of the data or of the map: many copies, and more of them than there are rows around a row; all of them; or so few places that a level of blocks would have nothing to say."""
    X = _cloud(600)
    X[:200] = X[0]
    Y = _rough_map(X, noise=0.0)
    for places in (Y, np.zeros_like(Y), np.repeat(Y[-5:], 120, axis=0)):
        Z = descend(*_put(X, places, 15, device), 200)
        assert bool(torch.isfinite(Z).all())


@pytest.mark.parametrize("device", DEVICES)
def test_without_blocks_nobody_has_to_give_way(device):
    """All rows on five places: no level of blocks can be made, although known neighbours lie beyond the rows around. What has to give way to them would be written before the first block."""
    n = 600
    X = _cloud(n)
    Y, X_, near, k, known = _put(X, np.repeat(_rough_map(X)[-5:], n // 5, axis=0), 15, device)
    order = _Order(Y, X_, near, k, known, WIDE)
    order.search(Y)
    assert len(order.levels) == 1
    guard = torch.zeros((n + 8, order.ring.shape[1]), device=device)
    order.ring = guard[n + 2 : n + 3]
    _forces(order, Y, 0, True)
    assert float(order.beyond.abs().sum()) > 0.0 and not bool(guard[: n + 2].any())


@pytest.mark.parametrize("device", DEVICES)
def test_a_wide_neighbourhood(device):
    X = _cloud(1500, groups=3)
    Y = MERIDIAN(device=device, seed=0, n_neighbors=64).fit_transform(X)
    assert np.isfinite(Y).all()
    assert float((_near(X, 64)[:, :, None] == _near(np.asarray(Y), 64)[:, None]).any(2).mean()) > 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("room", [False, True])
def test_data_in_main_memory_say_the_same(room, monkeypatch):
    """Fetched piece by piece, with the tables in main memory too or on the device."""
    from meridian._stream import Rows, Transfer
    monkeypatch.setattr(_order, "_PIECE", 700)
    n, known = 3000, 60
    X = _cloud(n)
    Y, X_, near, k, _ = _put(X, _rough_map(X), 15, "cuda")
    whole = _Order(Y, X_, near, k, known, WIDE)
    whole.search(Y)
    with Transfer(torch.device("cuda")) as pages:
        pages.cache_enabled = room
        rows, table = Rows(pages, X.shape), pages.host((n, known), torch.int32)
        rows[:] = torch.as_tensor(X)
        table.host.copy_(torch.as_tensor(_near(X, known).astype(np.int32)))
        parts = _Order(Y, rows, table, k, known, WIDE, pages)
        parts.search(Y)
        pages.join()
        there = lambda t: (t if torch.is_tensor(t) else t.host).cpu()
        for a, b in zip(whole.levels, parts.levels):
            assert torch.equal(there(a.around), there(b.around))
            assert torch.allclose(there(a.line), there(b.line), atol=1e-4)                 # the last of the nearest blocks can be either of two that are equally far
            r, s = (there(t.R) for t in (a, b))
            assert float(((r >> 16) - (s >> 16)).abs().max()) <= 2 and float(((r & 0xffff) - (s & 0xffff)).abs().max()) <= 2
        assert all(torch.equal(a, b) for u, v in zip(whole.over, parts.over) for a, b in zip(u, v))
        _forces(whole, Y, 0, True)
        _forces(parts, Y, 0, True)
        assert torch.allclose(whole.g, parts.g, rtol=1e-3, atol=1e-4 * float(whole.g.abs().max()))
        assert np.isfinite(descend(Y, rows, table, k, known, 50, pages).cpu().numpy()).all()


@pytest.mark.parametrize("device", DEVICES)
def test_small_groups_far_from_all_others_stay_as_dense_as_they_were(device):
    """What lies beyond a small group is a gap, which says nothing about how much area its rows take."""
    r = np.random.default_rng(0)
    sizes = [1200, 25, 25, 40]
    group = np.repeat(np.arange(4), sizes)
    X = (30.0 * r.standard_normal((4, 20))[group] + r.standard_normal((len(group), 20))).astype(np.float32)
    middle = np.array([[0.0, 0.0], [60.0, 0.0], [0.0, 70.0], [-60.0, -40.0]])
    Y = (middle[group] + np.concatenate([np.sqrt(m) * 0.4 * r.standard_normal((m, 2)) for m in sizes])).astype(np.float32)
    Z = np.asarray(descend(*_put(X, Y, 15, device), 200).cpu())

    def width(places):
        return np.array([np.sqrt(((places[group == g] - places[group == g].mean(0)) ** 2).sum(1).mean()) for g in range(4)])
    before, after = width(Y), width(Z)
    assert np.all(np.abs(np.log((after / after[0]) / (before / before[0]))) < np.log(2.0))
