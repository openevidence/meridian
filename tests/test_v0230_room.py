"""The end of a fit keeps the room of every place and any two rows apart: those of tight groups are not drawn on top of each other."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from meridian import MERIDIAN

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


def _depth_only(n=3000, genes=1000, seed=5):
    """Counts that hold nothing but the depth of every cell, log-normalised, on 50 axes. The deepest cells are nearly the same."""
    r = np.random.default_rng(seed)
    share = r.lognormal(0, 1.5, genes)
    C = r.poisson(r.lognormal(8, 0.8, n)[:, None] * share[None] / share.sum()).astype(np.float64)
    L = np.log1p(C / np.maximum(C.sum(1, keepdims=True), 1) * 1e4)
    U, S, _ = np.linalg.svd(L - L.mean(0), full_matrices=False)
    return (U[:, :50] * S[:50]).astype(np.float32)


def _largest_pile(Y, cells=1000):
    cell = np.minimum(((Y - Y.min(0)) / np.ptp(Y, 0).max() * cells).astype(np.int64), cells - 1)
    return int(np.unique(cell[:, 0] * cells + cell[:, 1], return_counts=True)[1].max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1])
def test_no_pile_where_counts_hold_nothing_but_depth(seed, device):
    """Without the hold a pixel of a picture of 1,000 x 1,000 takes 25 to 40 of these 3,000 cells."""
    Y = np.asarray(MERIDIAN(device=device, seed=seed).fit_transform(_depth_only()))
    assert _largest_pile(Y) <= 15


@pytest.mark.parametrize("device", DEVICES)
def test_rows_with_the_same_neighbours_do_not_meet(device):
    """In noise the neighbours of a row are all over the map, and hardly anything but the entropy of the map keeps two rows apart that share them. Without it 2 % of the
    rows have one that is thirty times as near as usual, in an even scatter 0.1 %."""
    X = np.random.default_rng(0).standard_normal((3000, 50)).astype(np.float32)
    Y = torch.as_tensor(np.asarray(MERIDIAN(device=device, seed=0).fit_transform(X))).double()
    near = torch.cdist(Y, Y).fill_diagonal_(float("inf")).amin(1)
    assert float((near < 0.03 * near.median()).double().mean()) < 0.005


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("seed", [0, 1])
def test_no_two_rows_of_a_large_cloud_share_a_place(seed):
    X = np.random.default_rng(seed).standard_normal((50_000, 50)).astype(np.float32)
    Y = np.asarray(MERIDIAN(device="cuda", seed=seed).fit_transform(X))
    assert len(np.unique(Y, axis=0)) == len(Y)
