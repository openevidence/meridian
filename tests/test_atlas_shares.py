"""Coverage under post-stratification."""
from fractions import Fraction

import numpy as np
import pytest
from meridian.primitives import get_device

from meridian.megascale import _choose_atlas_weighted


def test_atlas_keeps_the_share_of_a_single_row_cell():
    """Cells of 4 and 1 rows, 4 places. Drawn freely, the single row is missed with probability
    (4/6)(3/5)(2/4)(1/3) = 1/15, and its expected share is 14/75 instead of 1/5."""
    miss = Fraction(1)
    for left in range(4, 0, -1):
        miss *= Fraction(left, left + 2)  # rates 1/2 per common row, 1 for the singleton
    assert 1 / (1 - miss) == Fraction(15, 14)
    assert (1 - miss) / 5 - Fraction(1, 5) == Fraction(-1, 75)
    X = np.array([[0.0], [0.0], [0.0], [0.0], [10.0]], dtype=np.float32)
    for seed in range(40):
        _, rows, w, *_ = _choose_atlas_weighted(X, 4, get_device("cpu"), seed)
        assert len(np.unique(rows)) == 4
        assert w[rows == 4].sum() / w.sum() == pytest.approx(1 / 5), seed


def test_atlas_shares_are_exact_and_choice_within_a_cell_is_even():
    sizes = np.array([400, 60, 3, 1, 1])
    label = np.repeat(np.arange(5), sizes)
    X = (label[:, None] * 100.0 + np.random.default_rng(0).normal(0, 1e-3, (len(label), 3))).astype(np.float32)
    drawn = np.zeros(len(label))
    for seed in range(60):
        _, rows, w, *_ = _choose_atlas_weighted(X, 40, get_device("cpu"), seed)
        assert len(rows) == 40 and np.all(np.diff(rows) > 0)
        np.testing.assert_allclose(np.bincount(label[rows], w, 5) / w.sum(), sizes / sizes.sum(), rtol=1e-5)
        drawn[rows] += 1
    first, second = drawn[:200].sum(), drawn[200:400].sum()
    assert abs(first - second) < 5 * np.sqrt(first + second)


def test_atlas_reports_population_outside_the_sample():
    x = np.arange(32, dtype=np.float32)[:, None]
    with pytest.warns(RuntimeWarning, match="Atlas omits cells containing"):
        _choose_atlas_weighted(x, 4, get_device("cpu"), 0)
