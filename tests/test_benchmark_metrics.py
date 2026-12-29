"""The benchmark scorers measure geometry only."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist


_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "metrics.py"


@pytest.fixture(scope="module")
def metrics():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    if not _PATH.is_file():
        pytest.skip("benchmarks/ is not part of the source distribution")
    spec = importlib.util.spec_from_file_location("_benchmark_metrics", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _neighbors(X, k):
    d = cdist(X, X)
    np.fill_diagonal(d, np.inf)
    return np.sort(np.argsort(d, axis=1, kind="stable")[:, :k], axis=1)


@pytest.mark.parametrize("offset", [0.0, 1e4, 1e6])
def test_scores_ignore_translation(metrics, offset):
    X = np.random.default_rng(7).normal(size=(128, 2))
    np.testing.assert_array_equal(_neighbors(X, 15), _neighbors(X + offset, 15))  # the fixture itself is unharmed
    out = metrics.evaluate_embedding(X, X + offset, device="cpu")
    assert (out["trust15"], out["cont15"], out["knn15_recall"], out["meso100_recall"]) == (1.0, 1.0, 1.0, 1.0)


def test_neighbors_are_exact_in_groups_far_from_each_other(metrics):
    """Centering the whole table cannot repair this one: each group stays far from the common mean."""
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(size=(60, 8)), rng.normal(size=(60, 8)) + 1e5])
    got = metrics._exact_knn(X, X, 15, exclude_self=True, device="cpu")
    np.testing.assert_array_equal(np.sort(got, axis=1), _neighbors(X, 15))


def test_self_exclusion_uses_the_row_and_not_the_position(metrics):
    X = np.array([[0.0], [1.0], [4.0], [9.0]])
    with pytest.raises(ValueError, match="query_ids"):
        metrics._exact_knn(X, X[[2]], 1, exclude_self=True, device="cpu")
    assert metrics._exact_knn(X, X[[2]], 1, exclude_self=True, device="cpu", query_ids=[2]).tolist() == [[1]]
    assert metrics._exact_knn(X, X, 1, exclude_self=True, device="cpu").ravel().tolist() == [1, 0, 1, 2]


def test_macro_purity_reports_the_classes_it_leaves_out(metrics):
    X = np.random.default_rng(7).normal(size=(128, 2))
    y = np.zeros(128, dtype=int)
    y[-2:] = 1
    out = metrics.evaluate_embedding(X, X, y, device="cpu")
    assert out["knn15_macro_purity"] > 0.98                          # as before: the pair is not in it
    assert (out["knn15_macro_classes"], out["knn15_macro_classes_omitted"]) == (1.0, 1.0)
    assert out["knn15_macro_purity_all_probed"] == pytest.approx((out["knn15_macro_purity"] + 0.0) / 2)


def test_reordered_queries_and_invalid_ids(metrics):
    x = np.arange(4.)[:, None]
    for ids in (None, [0, 1, 2, -1], [0., 1., 2., 3.], [0, 1, 2, 4]):
        with pytest.raises(ValueError, match="query_ids"):
            metrics._exact_knn(x, x[[2, 0, 1, 3]], 1, True, "cpu", query_ids=ids)
    with pytest.raises(ValueError, match="k"):
        metrics._exact_knn(x, x, 4, True, "cpu")


def test_singleton_classes_have_no_silhouette(metrics):
    x = np.random.default_rng(1).normal(size=(40, 2))
    out = metrics.evaluate_embedding(x, x, np.arange(40), device="cpu")
    assert "silhouette_2d" not in out and out["knn15_macro_classes_omitted"] == 40
