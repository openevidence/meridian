"""New rows that join a finished map: copies stay with their original, the last step raises what it says it raises, and it runs in the same way on both devices."""
import math

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from meridian import MERIDIAN
from meridian import _ranks, _relax
from meridian._map_tree import MapTree
from meridian._place import FinishedMap

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


def _groups(n, d=12, groups=2, seed=0):
    r = np.random.default_rng(seed)
    return (4 * r.standard_normal((groups, d))[r.integers(0, groups, n)] + r.standard_normal((n, d))).astype(np.float32)


def _near(Q, A, k, own=None):
    d = torch.cdist(torch.as_tensor(np.asarray(Q)).double(), torch.as_tensor(np.asarray(A)).double())
    if own is not None:
        d[torch.arange(len(d)), own] = float("inf")
    return d.topk(k, largest=False).indices


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("times", [1, 5, 13, 14, 15, 16, 40])
def test_copies_of_fitted_rows_land_on_them(times, device):
    """Also where they are so many that the original is not among the k nearest any more, or that all neighbours but one are copies."""
    X = _groups(1200)
    m = MERIDIAN(device=device, seed=0)
    Y = np.asarray(m.fit_transform(X)).copy()
    rows = [3, 500, 777]
    m.partial_fit(np.repeat(X[rows], times, 0))
    E = np.asarray(m.embedding_)
    assert np.array_equal(E[:len(X)], Y)
    size = np.median(np.linalg.norm(Y - Y.mean(0), axis=1))
    assert np.linalg.norm(E[len(X):] - np.repeat(Y[rows], times, 0), axis=1).max() < 1e-3 * size


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("apart", [0.0, 1e-7, 1e-5, 1e-3])
def test_the_chart_of_rows_that_are_nearly_the_same_is_finite(apart, device):
    """The products of features that differ by less than float32 can tell are no covariance: the chart must not take the root of a negative number."""
    r = np.random.default_rng(1)
    X = _groups(800, d=50).astype(np.float64) + 30.0
    x = torch.as_tensor((np.repeat(X[:40], 14, 0) + apart * r.standard_normal((560, 50))).astype(np.float32), device=device)
    X, Y = torch.as_tensor(X.astype(np.float32), device=device), torch.as_tensor(r.standard_normal((800, 2)).astype(np.float32), device=device)
    among = Y[torch.arange(40, device=device).repeat_interleave(14)] + 1e-6 * torch.as_tensor(r.standard_normal((560, 2)).astype(np.float32), device=device)
    d = torch.cdist(x, torch.cat([X, x]), compute_mode="donot_use_mm_for_euclid_dist")
    d[torch.arange(560), 800 + torch.arange(560)] = float("inf")
    d, idx = d.topk(15, largest=False)
    place, _ = FinishedMap(X, torch.cat([Y, among]), torch.ones(1360, device=device), torch.full((1360,), 15.0, device=device), 15).place(x, idx, d, 10, batch=True)
    slope = FinishedMap(X, Y, torch.ones(800, device=device), torch.full((800,), 15.0, device=device), 15).place(x, *reversed(torch.cdist(x, X, compute_mode="donot_use_mm_for_euclid_dist").topk(15, largest=False)), 10, gram=True)
    assert all(bool(torch.isfinite(v).all()) for v in (place, *slope))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("term", ["union", "batch"])
def test_the_forces_on_new_rows_are_the_gradient_of_their_recall(term, device):
    """And no force is put on a fitted row."""
    n, new, k = 400, 90, 15
    X = np.random.default_rng(0).standard_normal((n + new, 6))
    P, first = torch.as_tensor((X[:, :2] + 0.4 * X[:, 2:4]).astype(np.float32)), n
    if term == "batch":
        X, P, first = X[n:], P[n:], 0
    sizes = (1, round(math.sqrt(k)), k) if term == "union" else (k,)
    near = _near(X[first:], X, k, torch.arange(first, len(X)))
    recall = _ranks._Recall(near.to(device), first, k, k, sizes)
    assert [s for s, _, _ in recall.sizes] == list(sizes)
    recall.search(P.to(device))
    g = torch.zeros((new, 2), device=device)
    recall.forces(P.to(device).contiguous(), g)
    y = P.double().requires_grad_()
    d = (y[first:, None] - y[None]).square().sum(2)
    ranked = d.masked_fill(torch.arange(len(y))[None] == torch.arange(first, len(y))[:, None], float("inf")).sort(1).values
    total = 0.0
    for s, a, b in recall.sizes:
        R2 = ranked[:, recall.columns[a:b]].log().mean(1).exp()
        x = 1.0 / (1.0 + d.gather(1, near[:, :s]) / R2[:, None])                              # I(s, s) at x, for whole s the tail of a binomial distribution
        total = total + sum(math.comb(2 * s - 1, j) * x**j * (1.0 - x) ** (2 * s - 1 - j) for j in range(s, 2 * s)).sum() / s
        if s == 1:
            total = total + _ranks._ENTROPY * ranked[:, 0].log().sum()                        # the entropy of the map
    total.backward()
    g = -2.0 * g.double().cpu()                                                               # the kernel leaves out the 2 of the squared distance
    assert float((g - y.grad[first:]).norm() / y.grad[first:].norm()) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_find_each_other(device):
    """The last step raises the recall within the batch and among all rows, and the fitted rows stay where they are."""
    own, all_ = torch.arange(1200), torch.arange(3000, 4200)
    d_within, d_among = [], []
    for data_seed in (0, 1):
        X = _groups(4200, seed=data_seed)
        A, B = X[:3000], X[3000:]
        m = MERIDIAN(device=device, seed=0)
        Y = np.asarray(m.fit_transform(A)).copy()
        alone = np.asarray(m.transform(B))
        m.partial_fit(B)
        E = np.asarray(m.embedding_)
        assert np.array_equal(E[:3000], Y)
        within = lambda P: float((_near(B, B, 15, own)[:, :, None] == _near(P, P, 15, own)[:, None]).any(2).double().mean())
        among = lambda P: float((_near(B, X, 15, all_)[:, :, None] == _near(P, np.concatenate([Y, P]), 15, all_)[:, None]).any(2).double().mean())
        dw = within(E[3000:]) - within(alone)
        da = among(E[3000:]) - among(alone)
        assert dw > 0.03 and da > 0.015
        d_within.append(dw)
        d_among.append(da)
    assert float(np.mean(d_within)) > 0.03
    assert float(np.mean(d_among)) > 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_the_last_step_itself_brings_new_rows_together(device, monkeypatch):
    """Measured across that step alone: placement and relaxation before it are the same on both sides."""
    from meridian import _incremental
    seen, join = [], _incremental.join

    def watched(Y, new, *rest):
        seen.append(new.cpu().numpy().copy())
        result = join(Y, new, *rest)
        seen.append(result.cpu().numpy().copy())
        return result
    monkeypatch.setattr(_incremental, "join", watched)
    X = _groups(3000, groups=8)
    m = MERIDIAN(device=device, seed=0)
    Y = np.asarray(m.fit_transform(X[:2200])).copy()
    m.partial_fit(X[2200:])
    own, all_ = torch.arange(800), torch.arange(2200, 3000)
    recall = lambda P, k, data, places, skip: float((_near(X[2200:], data, k, skip)[:, :, None] == _near(P, places, k, skip)[:, None]).any(2).double().mean())
    for k, gain in ((1, 0.3), (5, 0.05)):                                                  # among all rows; 0.42 and 0.09 were measured
        before, after = (recall(P, k, X, np.concatenate([Y, P]), all_) for P in seen)
        assert after > before + gain
    before, after = (recall(P, 15, X[2200:], P, own) for P in seen)                        # within the batch; 0.02
    assert after > before + 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_a_joint_update_takes_the_epochs_it_is_given(device, monkeypatch):
    """None at all, too: the last step then leaves the map as it is."""
    from meridian import _order
    given, descend = [], _order.descend
    monkeypatch.setattr(_order, "descend", lambda Y, X, near, k, known, epochs, *rest: given.append(epochs) or descend(Y, X, near, k, known, epochs, *rest))
    X = _groups(900)
    for epochs in (0, 35):
        MERIDIAN(device=device, seed=0).fit(X[:800]).partial_fit(X[800:], freeze_reference=False, n_update_epochs=epochs)
        assert given.pop() == epochs and given.pop() == 700 and not given


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("exact", [True, False])
def test_the_relaxation_in_one_kernel_does_what_the_loop_does(exact, monkeypatch):
    """The CPU takes the steps one by one; the kernel sums the pairs of new rows or takes their push from a mesh."""
    from meridian import _incremental
    if not exact:
        monkeypatch.setattr(_relax, "_EXACT", 0)
    X = _groups(2600, d=20, groups=6)
    A, B = X[:2000], X[2000:]
    ends = []
    m = MERIDIAN(device="cpu", seed=0)
    Y = torch.as_tensor(np.asarray(m.fit_transform(A)).copy())
    y = torch.as_tensor(np.asarray(m.transform(B)))
    idx = _near(B, X, 15, torch.arange(2000, 2600))
    d = (torch.as_tensor(B)[:, None] - torch.as_tensor(X)[idx]).norm(dim=2)
    for device in ("cpu", "cuda"):
        ends.append(_incremental._frozen_reference_relax_new(m, None, Y.to(device), torch.as_tensor(B, device=device), y.to(device), None, None, 15, 0, n_epochs=40, neighbors=(idx.to(device), d.to(device)))[0].cpu())
    size = float((Y - Y.mean(0)).norm(dim=1).median())
    moved, gap = (ends[0] - y).norm(dim=1).median() / size, (ends[1] - ends[0]).norm(dim=1).median() / size
    assert float(gap) < 0.01 and float(gap) < 0.25 * float(moved)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_a_long_list_of_neighbours_is_that_of_a_full_sort(dim, device):
    """A GPU searches it in parts. Equal distances, of which copies and a grid have many, are told apart by the order of the tree."""
    r = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*[np.arange(12.0)] * dim), -1).reshape(-1, dim)
    Y = torch.as_tensor(np.concatenate([r.standard_normal((2000, dim)), np.repeat(r.standard_normal((20, dim)), 50, 0), grid + 5]).astype(np.float32))
    tree, there = MapTree(Y.to(device)), MapTree(Y)
    ranks = [0, 5, 31, 32, 33, 63, 64, 90]
    got = tree.nearest(None, 91, ranks).cpu()
    assert torch.equal(got, tree.nearest(None, 91).cpu()[:, ranks]) and torch.equal(got, there.nearest(None, 91, ranks))
    exact = torch.cdist(Y.double(), Y.double()).fill_diagonal_(float("inf")).sort(1).values[:, ranks]
    assert torch.allclose((Y.double()[:, None] - Y.double()[got.long()]).norm(dim=2), exact, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_known_rows_do_not_move_in_common_and_new_kinds_are_free(device):
    r = np.random.default_rng(0)
    N, M = 4000, 2000
    placed = torch.as_tensor(r.standard_normal((M, 2)).astype(np.float32), device=device)
    fitted = torch.as_tensor(r.integers(0, N, (M, 15)), device=device)
    own = 0.02 * torch.as_tensor(r.standard_normal((M, 2)).astype(np.float32), device=device)
    rest = _relax.at_rest(placed, 0.5 * placed + 1.0 + own, fitted, N)                       # all of them have shrunk and gone aside
    assert float((rest - placed - own).norm(dim=1).median()) < 0.025                         # 0.015: what the shrinking does within the disc of 16 rows, and the error of a mean over them
    assert abs(float(rest.std() / placed.std()) - 1.0) < 0.03 and float((rest.mean(0) - placed.mean(0)).norm()) < 0.01
    kind = fitted.clone()
    kind[:500] = N + torch.as_tensor(r.integers(0, 500, (500, 15)), device=device)            # 500 rows that have only each other
    moved = 0.5 * placed + 1.0
    rest = _relax.at_rest(placed, moved, kind, N)
    assert torch.equal(rest[:500], moved[:500]) and float((rest[500:] - placed[500:]).norm(dim=1).median()) < 0.05
    assert torch.allclose(_relax.at_rest(placed[:1], placed[:1] + 3.0, fitted[:1], N), placed[:1])       # one row alone takes the place that transform() gives it
    alone = 0.3 * torch.as_tensor(r.standard_normal((M, 2)).astype(np.float32), device=device)
    rest = _relax.at_rest(placed, placed + alone, fitted, N)
    assert float((rest - placed - alone).square().mean().sqrt()) < 0.2 * float(alone.square().mean().sqrt())      # 0.125: nothing in common, next to nothing is taken back


@pytest.mark.parametrize("device", DEVICES)
def test_a_structureless_batch_stays_as_wide_as_the_map(device):
    """Its links alone would draw it together to half the width."""
    X = np.random.default_rng(2).standard_normal((6000, 50)).astype(np.float32)
    m = MERIDIAN(device=device, seed=0)
    Y = np.asarray(m.fit_transform(X[:3000])).copy()
    m.partial_fit(X[3000:])
    assert np.asarray(m.embedding_)[3000:].std() > 0.75 * Y.std()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_new_rows_find_each_other_as_well_as_they_find_fitted_ones():
    """Where few of the lists are read, both searches miss as many: or new rows would look as if they had fewer fitted neighbours than they have."""
    from meridian._graph_cuda import ListSearch, probe_knn
    from meridian._incremental import _assign_to_centroids, _nearest_in_batch
    X, B = (torch.as_tensor(np.random.default_rng(seed).standard_normal((60_000, 50)).astype(np.float32), device="cuda") for seed in (0, 1))
    centers = probe_knn(X, 60, seed=0)[4].centers
    lists, own = _assign_to_centroids(X, centers), _assign_to_centroids(B, centers)
    order, some = lists.argsort(stable=True), torch.arange(1000, device="cuda")
    fitted = order[ListSearch(X[order], lists[order], centers, 8)(B[:1000], 15)[0]]
    new = _nearest_in_batch(B, centers, own, 15, 8)
    assert new.shape == (60_000, 15) and not bool((new == torch.arange(60_000, device="cuda")[:, None]).any())
    exact = lambda R, skip: torch.cdist(B[:1000].double(), R.double()).index_put_((some, skip), torch.tensor(float("inf"), device="cuda", dtype=torch.float64)).topk(15, largest=False).indices if skip is not None else torch.cdist(B[:1000].double(), R.double()).topk(15, largest=False).indices
    found = [float((a[:, :, None] == b[:, None]).any(2).double().mean()) for a, b in ((exact(X, None), fitted), (exact(B, some), new[:1000]))]
    assert found[1] < 0.9 and abs(found[0] - found[1]) < 0.03


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_that_differ_in_their_last_digit_find_their_nearest(device):
    """|x|^2 + |y|^2 - 2 x.y in single precision is 0 or noise for all of them."""
    from meridian._incremental import _assign_to_centroids, _nearest_in_batch
    r = np.random.default_rng(0)
    x = r.standard_normal((1500, 50)).astype(np.float32)
    x[1:] = x[0] + np.spacing(x[0]) * np.rint(x[1:])
    assert len(np.unique(x, axis=0)) == len(x)
    x = torch.as_tensor(x, device=device)
    centers = torch.as_tensor(r.standard_normal((40, 50)).astype(np.float32), device=device)
    found = _nearest_in_batch(x, centers, _assign_to_centroids(x, centers), 15, len(centers))
    d = (x.double()[:, None] - x.double()[None]).norm(dim=2).fill_diagonal_(float("inf"))
    assert torch.equal(d.gather(1, found).sort(1).values, d.topk(15, largest=False).values.sort(1).values)


@pytest.mark.parametrize("device", DEVICES)
def test_extreme_scale_batch_outlier_stays_finite(device):
    """A single >=1e20 batch outlier in partial_fit(freeze_reference=True) never propagates NaNs to normal rows."""
    r = np.random.default_rng(7)
    X_ref = r.standard_normal((300, 16)).astype(np.float32)
    X_new = r.standard_normal((150, 16)).astype(np.float32)
    X_new[0] = 1e20
    m = MERIDIAN(device=device, seed=0, n_epochs=60).fit(X_ref)
    y_ref_before = m.embedding_.copy()
    m.partial_fit(X_new, freeze_reference=True)
    assert m.embedding_.shape == (450, 2)
    assert np.isfinite(m.embedding_).all()
    assert float(np.max(np.abs(m.embedding_[:300] - y_ref_before))) == 0.0
