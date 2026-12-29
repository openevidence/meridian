"""Append uses the same statistic as a query, including the taper."""
import pytest
import numpy as np
from meridian import _arrays as xp

from meridian._incremental import _merge_ood_state_append
from meridian.ood import fit_ood_state, score_ood


def _assert_state_close(actual, expected):
    assert actual.keys() == expected.keys()
    for key, want in expected.items():
        got = actual[key]
        if isinstance(want, xp.Tensor):
            np.testing.assert_allclose(got.cpu().numpy(), want.cpu().numpy())
        else:
            assert got == want


def test_append_extends_null_with_query_score():
    ids = xp.as_tensor([[1, 2], [0, 2], [1, 0], [2, 1], [3, 2]])
    d = xp.as_tensor([[1., 4.], [1., 3.], [3., 4.], [5., 8.], [11., 16.]])
    state = fit_ood_state(ids, d)
    q, dist = xp.as_tensor([[0, 1]]), xp.as_tensor([[2., 3.]])
    novelty, _ = score_ood(q, dist, state)
    updated = _merge_ood_state_append(state, q, dist)
    np.testing.assert_allclose(updated["null"].cpu().numpy(), xp.cat([state["null"], novelty]).sort().values.cpu().numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pad", [float("nan"), float("inf")])
def test_masked_padding_is_ignored(pad):
    ids = xp.as_tensor([[1, 0], [0, 1], [1, 0]])
    d = xp.as_tensor([[1., 0.], [2., 0.], [3., 0.]])
    valid = xp.as_tensor([[True, False]] * 3)
    state = fit_ood_state(ids, d, valid)
    expected = score_ood(ids, d, state, valid)
    d[:, 1] = pad
    _assert_state_close(fit_ood_state(ids, d, valid), state)
    ids[:, 1] = 999
    _assert_state_close(fit_ood_state(ids, d, valid), state)
    for got, want in zip(score_ood(ids, d, state, valid), expected):
        np.testing.assert_allclose(got.cpu().numpy(), want.cpu().numpy())
