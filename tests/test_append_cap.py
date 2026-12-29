import numpy as np
import pytest

from meridian import MERIDIAN


def test_invalid_append_cap_leaves_the_fit_alone():
    x = np.random.default_rng(7).normal(size=(128, 2)).astype(np.float32)
    model = MERIDIAN(device="cpu", n_epochs=20).fit(x)
    before = model.embedding_.copy()
    for cap in (-1, 0, 1, 2, 3):
        with pytest.raises(ValueError, match="atlas_size"):
            model.partial_fit(x[:4], atlas_size=cap)
        np.testing.assert_array_equal(model.embedding_, before)
