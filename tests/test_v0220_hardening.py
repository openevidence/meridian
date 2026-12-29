"""Regression tests for MERIDIAN v0.22.0 operator and memory hardening."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from meridian import MERIDIAN
from meridian._opt_cuda import _get_driver


def _kernel_cpu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The Cauchy density of a plane, (1 + d^2 / a)^-a with a = 3 / 2."""
    return (1.0 + (a.double()[:, None] - b.double()).square().sum(2) / 1.5) ** -1.5


class _Given:
    """Weights of the rows that no epoch changes."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def update(self, load, count, total):
        pass


def test_cpu_trial_keeps_sources_outside_mesh():
    """CPU CauchyRepulsion2D.cost() includes out-of-mesh far rows (Bug Fix 1 on CPU)."""
    from meridian._repulsion_cuda import CauchyRepulsion2D
    g = torch.Generator(device="cpu").manual_seed(9)
    n = 4096
    y = torch.rand(n, 2, generator=g) - 0.5
    y[:16, 0] += 80.0
    c = torch.ones(n)
    c[:16] = 1.0e5
    p = CauchyRepulsion2D(n, torch.device("cpu"), 64, _Given(c))
    p(y, keep=True)
    assert p.fringe is not None and len(p.fringe) == 16
    row = torch.arange(16, 160)
    q = -y[row]
    own = -c[row] * _kernel_cpu(q, y[row]).diagonal().float()
    cost = p.cost(q, row, own).double()
    diff = _kernel_cpu(q, y) - _kernel_cpu(y[row], y)
    diff[torch.arange(len(row)), row] = 0.0
    ref = n / p.Z * c[row].double() * (diff * c.double()).sum(1)
    assert float((cost - ref).norm()) < 0.01 * float(ref.norm())


def test_cpu_piece_drops_each_moving_partner_at_its_own_weight():
    """CPU own_part + cost() removes each moving partner at its own weight (Bug Fix 2 on CPU)."""
    from meridian._kernels_cpu import own_part
    from meridian._repulsion_cuda import CauchyRepulsion2D
    g = torch.Generator(device="cpu").manual_seed(236)
    n, group = 512, 16
    y = (torch.rand(n, 2, generator=g) - 0.5) * 40.0
    row = torch.randperm(n, generator=g)
    piece = torch.arange(n) // group
    first = (group * piece).int()
    last = (first + group).clamp_max(n).int()
    a = y[row[first.long()]] + (torch.rand(n, 2, generator=g) - 0.5) * 0.6
    y[row] = a
    c = torch.rand(n, generator=g).pow(3) + 0.02
    c[row[::group]] = 4.0
    shift = (torch.rand(int(piece[-1]) + 1, 2, generator=g) - 0.5) * 4.0
    b = (a + shift[piece]).contiguous()
    p = CauchyRepulsion2D(n, torch.device("cpu"), 64, _Given(c))
    p(y, keep=True)
    own = torch.empty(n)
    own_part(a.numpy(), b.numpy(), first.numpy(), last.numpy(), c[row].numpy(), own.numpy(), n, np.float32(1.0))
    cost = p.cost(b, row, own).double()
    keep = piece[:, None] != piece[None]
    ref = n / p.Z * c[row].double() * ((_kernel_cpu(b, a) - _kernel_cpu(a, a)) * keep * c[row].double()).sum(1)
    assert float((cost - ref).norm()) < 0.01 * float(ref.norm())


def test_materialize_returns_single_float32_reference_without_raw_copy():
    """_affine._materialize returns only float32 reference (no duplicate float16 host copy)."""
    from meridian._affine import _materialize
    rng = np.random.default_rng(3)
    src = rng.normal(0.0, 1.0, (256, 16)).astype(np.float16)
    rows = np.arange(256, dtype=np.int32)[::-1].copy()
    shift = torch.tensor(src.astype(np.float64).mean(0), dtype=torch.float64)
    scale = float(np.sqrt(np.mean((src.astype(np.float64) - shift.numpy()) ** 2)))
    ref = _materialize(src, rows, shift, scale)
    assert isinstance(ref, torch.Tensor) and ref.dtype == torch.float32 and ref.shape == (256, 16)
    expected = ((src[rows].astype(np.float64) - shift.numpy()) / scale).astype(np.float32)
    np.testing.assert_allclose(ref.numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available() or _get_driver() is None, reason="needs CUDA + cuda-bindings")
def test_cuda_affine_rows_float16_rolled_sheet_with_isolated_points():
    """Float16-exact Swiss roll with isolated outliers fits cleanly via AffineRows."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(17)
    n = 12000
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.random(n))
    sheet = np.column_stack([t * np.cos(t), 21.0 * rng.random(n), t * np.sin(t)])
    isolated = rng.uniform(-12.0, 12.0, (32, 3))
    X = np.vstack([sheet, isolated]).astype(np.float16)
    m = MERIDIAN(device="cuda", seed=0).fit(X)
    assert np.isfinite(m.embedding_).all()
    assert m.fit_route_["rows"] == "all"
    assert m.alpha_geo_ > 0.5
    sp = max(abs(float(spearmanr(t, m.embedding_[:n, c]).statistic)) for c in (0, 1))
    assert sp > 0.995
    # And transform() stays exact on float16 queries
    Yq = m.transform(X[:64])
    assert np.isfinite(Yq).all() and float(np.max(np.abs(Yq - m.embedding_[:64]))) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available() or _get_driver() is None, reason="needs CUDA + cuda-bindings")
def test_screen_k_gt_256_raises_value_error():
    """_screen.fit_knn rejects k > 256 cleanly instead of overflowing shared memory."""
    from meridian._screen import fit_knn
    g = torch.Generator(device="cuda").manual_seed(5)
    X = torch.randn(400, 16, device="cuda", generator=g)
    with pytest.raises(ValueError, match="256"):
        fit_knn(X, 260, seed=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_edge_storage_encode_gt_2p31_edges():
    """Verify _edge_storage._encode handles >= 2^31 edges without signed 32-bit struct.error."""
    from meridian._edge_storage import _encode

    N, k = 1 << 24, 128  # 2,147,483,648 edges == 2^31 > INT32_MAX (~12 GiB total on L4)
    ids = torch.zeros((N, k), device="cuda", dtype=torch.int32)
    w = torch.zeros((N, k), device="cuda", dtype=torch.int16)
    out = _encode(ids, w, None, N, k)
    assert out is not None
    del ids, w, out
    torch.cuda.empty_cache()


def test_screen_fast_roofline_routes_wide_dimensions_to_cublas():
    """Verify screen_fast keeps D <= 1024 on int8-MMA screen and routes wide in-core D > 1024 to cuBLAS."""
    from unittest import mock
    from meridian._screen import screen_fast

    dev = torch.device("cuda")
    with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
        assert screen_fast(100_000, 1000, dev) is True
        assert screen_fast(100_000, 1024, dev) is True
        assert screen_fast(50_000, 2000, dev) is False
        assert screen_fast(10_000, 36601, dev) is False
        # Streamed out-of-core Rows still use the screen path above 1024 when supported
        assert screen_fast(50_000, 2000, dev, streamed=True) is True
