"""CPU array and solver checks independent of any tensor framework."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from meridian import _arrays as xp


def test_host_model_uses_no_tensor_runtime(tmp_path):
    script = """
import sys
import numpy as np
from scipy.spatial.distance import cdist

class Reject:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in {'torch', 'triton'}, name

sys.meta_path.insert(0, Reject())
from meridian import MERIDIAN
rng = np.random.default_rng(11)
x = rng.normal(size=(160, 12)).astype('f')
q = rng.normal(size=(21, 12)).astype('f')
for options in ({}, {'n_components': 3}, {'n_components': 4}, {'metric': 'precomputed'},
                {'compression': 0.2}, {'core': True}, {'n_neighbors': 65}):
    precomputed = options.get('metric') == 'precomputed'
    train, test = (cdist(x, x), cdist(q, x)) if precomputed else (x, q)
    model = MERIDIAN(device='cpu', n_epochs=8, seed=13, **options).fit(train)
    ref = model.embedding_.copy()
    assert ref.shape == (len(x), options.get('n_components', 2)) and np.isfinite(ref).all()
    query = model.transform(test)
    assert np.isfinite(query).all() and np.array_equal(ref, model.embedding_)
    model.save(sys.argv[1])
    restored = MERIDIAN.load(sys.argv[1])
    assert np.array_equal(query, restored.transform_with_diagnostics(test)['Y'])
    if not precomputed:
        restored.partial_fit(q, freeze_reference=True)
        assert np.array_equal(ref, restored.embedding_[:len(x)])
        model.partial_fit(q, freeze_reference=False, n_update_epochs=4)
        assert model.embedding_.shape == (len(x) + len(q), ref.shape[1])
        assert np.isfinite(model.embedding_).all()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run([sys.executable, "-Bc", script, str(tmp_path / "state")], check=True, env=env)


@pytest.mark.parametrize("width,keep", [(1, 0), (2, 1), (17, 9), (64, 32), (301, 4), (572, 33)])
def test_stable_row_prefix(width, keep):
    from meridian._native import api

    x = np.random.default_rng(3).integers(-4, 4, (47, width)).astype("f")
    x[0] = np.nan
    x[1::2, ::4] = np.inf
    x[2::3, ::5] = np.nan
    x[3, :2] = -np.inf
    actual, ids = api.from_numpy(x).topk(keep, largest=False)
    order = np.argsort(x, axis=1, kind="stable")[:, :keep]
    np.testing.assert_array_equal(ids.numpy(), order)
    np.testing.assert_array_equal(actual.numpy(), np.take_along_axis(x, order, axis=1))


def test_median_is_an_observation():
    from meridian._native import api

    x = api.from_numpy(np.array([6, 1, 2, 9, np.nan], "f"))
    assert np.isnan(float(x.median())) and float(x.nanmedian()) == 2
    assert float(x[:-1].median()) == 2 and float(x[:3].median()) == 2
    assert np.isnan(float(x[-1:].nanmedian()))


@xp.on_host
def test_sparse_reverse_edges_have_stable_payloads():
    from meridian._cpu import transpose
    from meridian._graph_cuda import _decode, _encode

    to = np.array([[1, 4, 1, 3], [2, 2, 3, 4], [1, 1, 1, 1], [1, 4, 2, 4], [3, 4, 1, 1]], "i")
    code = np.random.default_rng(7).integers(-32768, 32768, to.shape, dtype="i2")
    table = _encode(0.5 * _decode(xp.arange(1 << 16, dtype=xp.int32)))
    full = np.ones(to.shape, bool)
    for mask in [full, ~full, code < 0]:
        ptr, rev, val = transpose(xp.from_numpy(to), mask=xp.from_numpy(mask), codes=xp.from_numpy(code), lookup=table)
        for dest in range(len(to)):
            row, col = np.nonzero((to == dest) & mask)
            m = slice(int(ptr[dest]), int(ptr[dest + 1]))
            np.testing.assert_array_equal(rev.numpy()[m], row)
            np.testing.assert_array_equal(val.numpy()[m], table.numpy()[code[row, col].view(np.uint16)])
    ptr, rev, lv = transpose(xp.from_numpy(to), per_level=2)
    for dest in range(len(to)):
        row, col = np.nonzero(to == dest)
        m = slice(int(ptr[dest]), int(ptr[dest + 1]))
        np.testing.assert_array_equal(rev.numpy()[m], row)
        np.testing.assert_array_equal(lv.numpy()[m], col // 2)


@pytest.mark.parametrize("size", [7, 64, 96, 181])
def test_host_fields_equal_full_padded_convolution(size):
    from meridian._mesh_cpu import Mesh, spectrum

    r = np.random.default_rng(37)
    solver = Mesh()
    n = size
    source = r.normal(size=(n, n)).astype("f")
    kernels, explicit = [], []
    for power in (1, 2):
        u = (np.arange(n + 1, dtype="f") * np.float32(0.25)) ** 2
        spatial = (1 + u[:, None] + 2 * u[None, :]) ** -power
        adjust = (6.0 / (4.0 + 2.0 * np.cos(np.pi * np.arange(n + 1) / n))) ** 2
        kernels.append(spectrum(spatial, adjust.astype("f"), 1))
        idx = np.abs(np.arange(-n, n))
        idx = np.roll(idx, n)
        whole = spatial[np.ix_(idx, idx)].astype(float)
        weights = np.fft.rfft2(whole).real * adjust[idx, None] * adjust[None, :]
        signal = np.fft.rfft2(source.astype(float), s=(2 * n, 2 * n), axes=(0, 1))
        explicit.append(np.fft.irfft2(signal * weights)[:n, :n])
    for kernel, expected in zip(kernels, explicit):
        first = None
        for workers in (1, 2):
            rho = solver.density(n)
            rho[:] = source
            field = solver.convolve(rho, kernel, workers)
            assert np.linalg.norm(field - expected) / np.linalg.norm(expected) < 3e-6
            first = field.copy() if first is None else first
            np.testing.assert_array_equal(field, first)


@pytest.mark.parametrize('n', [32, 127, 512])
def test_planar_fields_do_not_depend_on_fft_workers(n):
    from meridian._mesh_cpu import Mesh, spectrum

    rng = np.random.default_rng(n)
    density = rng.standard_normal((n, n), dtype=np.float32)
    values = rng.standard_normal((n + 1, n + 1), dtype=np.float32)
    sharp = np.ones(n + 1, dtype='f')
    mesh = Mesh()

    def field(workers):
        kernel = spectrum(values, sharp, workers)
        rho = mesh.density(n)
        rho[:] = density
        return mesh.convolve(rho, kernel, workers).copy()

    reference = field(1)
    for count in (3, 4, 8):
        np.testing.assert_array_equal(field(count), reference)


@pytest.mark.parametrize("features", [1, 30, 127])
def test_list_scan_matches_matrix_join_with_ties(features):
    from meridian._cpu import mm_bt
    from meridian._kernels_cpu import run
    from meridian._search_cpu import merge

    @xp.on_host
    def check():
        rng = np.random.default_rng(97)
        x = xp.from_numpy(rng.integers(-2, 3, (59, features)).astype("f"))
        q = xp.from_numpy(rng.permutation(len(x)).astype("i"))
        a = rng.integers(-2, 3, (73, features)).astype("f")
        a[30:45] = a[:15]
        candidates = xp.from_numpy(a)
        best = xp.full((len(x), 24), float("inf")), xp.full((len(x), 24), -1, dtype=xp.int32)
        fused = tuple(t.clone() for t in best)
        for start in (0, len(a), 0):
            run(b"merge_nearest", (mm_bt(x, candidates), q, x.square().sum(1),
                                    candidates.square().sum(1), *best),
                (len(x), len(a), best[0].shape[1], start))
            merge(x, q, candidates, start, *fused)
            for actual, expected in zip(fused, best):
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    check()


def test_occupied_stencil_preserves_the_field_and_trial_window(monkeypatch):
    from meridian import _mesh_cpu as mesh
    from meridian._repulsion_cuda import CauchyRepulsion2D

    @xp.on_host
    def solve(y):
        y = xp.from_numpy(y)
        rep = CauchyRepulsion2D(len(y), xp.device("cpu"), 512)
        a, z = rep(y, count=True)
        arrays = [t.numpy().copy() for t in (a, z, rep.pot, rep.held)]
        shape = rep.grid
        a, z = rep(y, count=True, keep=True)
        assert rep.grid == (rep.G, rep.G) and rep.origin == (0, 0)
        return shape, arrays, [t.numpy().copy() for t in (a, z, rep.pot, rep.held)]

    sample = np.random.default_rng(67).normal(size=(2049, 2)).astype("f")
    sample *= [72, 6]
    shape, actual, trial = solve(sample)
    assert shape[1] < shape[0]
    monkeypatch.setattr(mesh, "window", lambda *a: ((512, 512), (0, 0)))
    _, expected, reference = solve(sample)
    for grid, full in zip(actual, expected):
        assert np.linalg.norm(grid - full) <= 1e-5 * np.linalg.norm(full)
    for grid, full in zip(trial, reference):
        np.testing.assert_array_equal(grid, full)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "correlation"])
def test_host_reconstructs_the_exact_rows_used_by_search(monkeypatch, metric):
    from meridian import MERIDIAN, _graph_cuda as graph

    original, observed = graph.probe_knn, []

    def capture(x, *args, **kw):
        result = original(x, *args, **kw)
        observed.append(x.numpy().copy())
        return result

    monkeypatch.setattr(graph, "probe_knn", capture)
    x = np.random.default_rng(183).normal(size=(1079, 19)).astype("f")[:, ::2]
    x[29::17] = x[0]
    model = MERIDIAN(device="cpu", seed=61, metric=metric, n_epochs=10).fit(x)
    assert len(observed[0]) < len(x)                      # the first search is that of the rows, later ones are of blocks
    np.testing.assert_array_equal(model._X_ref.numpy(), observed[0])


def test_graph_mass_uses_all_reverse_edges():
    from meridian import _graph_cuda as graph

    @xp.on_host
    def check():
        rng = np.random.default_rng(83)
        n, k = 127, 19
        cols = [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
        idx = xp.from_numpy(np.array(cols, dtype="i"))
        dist = xp.from_numpy(np.sort(rng.random((n, k), dtype="f"), axis=1))
        g = graph.SharedNeighborGraph(idx, dist, 15).symmetrise()
        ptr = g.ptr.numpy()
        for power in (1, 2):
            out = graph._decode(g.w).pow_(power).numpy()
            rev = graph._decode(g.rev_w).pow_(power).numpy()
            ref = [out[i].sum(dtype=float) + rev[ptr[i]:ptr[i + 1]].sum(dtype=float) for i in range(n)]
            np.testing.assert_allclose(g._sum(power).numpy(), ref, rtol=3e-15, atol=1e-15)

        from meridian import _host
        if _host.available():
            keep = g.held()
            g._held = None
            identities = idx.numpy().copy()
            reference = g._sum(1).numpy()
            g.compact_host()
            assert g.held() == keep
            np.testing.assert_array_equal(g._sum(1).numpy(), reference)
            np.testing.assert_array_equal(g.host_ids(slice(None), slice(None)).numpy(), identities)

    check()


def test_standalone_public_array_helpers():
    from scipy.spatial.distance import cdist
    from meridian import (
        compute_developable_macro_metric, fit_ood_state, place_queries_with_diagnostics, score_ood,
    )

    rng = np.random.default_rng(81)
    x = rng.normal(size=(63, 6)).astype("f")
    y = rng.normal(size=(len(x), 2)).astype("f")
    dist = cdist(x, x).astype("f")
    idx = np.argsort(dist, axis=1)[:, 1:9].astype("i")
    d = np.take_along_axis(dist, idx, axis=1)
    state = fit_ood_state(ref_knn_idx=idx, ref_knn_dists=d)
    np.testing.assert_array_equal(state["d_ref"], d.mean(1))
    np.testing.assert_array_equal(state["listed"], np.bincount(idx.ravel(), minlength=len(x)))
    qi, qd = idx[:14], d[:14]
    novelty, support = score_ood(qi, qd, state)
    assert isinstance(novelty, np.ndarray) and np.all(np.isfinite(novelty))
    assert isinstance(support, np.ndarray) and np.all((support >= 0) & (support <= 1))
    placed = place_queries_with_diagnostics(
        x[:14], qi, qd, {"X_ref": x, "Y_ref": y, "Z_ref": y[:3]}, state, 1.0, 1.0,
    )
    np.testing.assert_array_equal(placed["novelty"], novelty)
    np.testing.assert_array_equal(placed["in_dist_support"], support)
    assert isinstance(placed["Y"], np.ndarray) and np.all(np.isfinite(placed["Y"]))
    patch, alpha, info = compute_developable_macro_metric(x[:3], None, None, np.ones(3))
    assert isinstance(patch, np.ndarray) and alpha == info["alpha_geo"] == 0
    np.testing.assert_allclose(patch, dist[:3, :3], atol=np.finfo(np.float32).eps)


def test_double_replacement_limits_are_not_rounded_to_float():
    from meridian._native import api

    values = np.array([np.nan, -np.inf, np.inf, 1e180, -1e280])
    with np.errstate(over="raise"):
        result = api.nan_to_num(api.from_numpy(values))
    np.testing.assert_array_equal(result.numpy(), np.nan_to_num(values))


def test_extreme_finite_query_keeps_direction_without_cast_overflow():
    from meridian._graph_cuda import ListSearch

    @xp.on_host
    def check():
        ref = xp.from_numpy(np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype="f"))
        search = ListSearch(ref, xp.arange(len(ref)), ref, 1)
        q = xp.from_numpy(np.array([[1e34, 0], [-1e34, 0], [0, 2]], dtype="f"))
        with np.errstate(over="raise"):
            ids, distances = search(q, 1)
        np.testing.assert_array_equal(ids.numpy()[:, 0], [0, 1, 2])
        assert np.isfinite(distances.numpy()).all()

    check()


def test_affine_spline_contains_no_force_from_the_offset():
    from meridian import _host, _kernels_cpu

    # Both samples and field values are exact binary fractions. A cubic
    # B-spline reproduces a plane and differentiates constants to zero.
    n = 396
    u = np.random.default_rng(41).uniform(1.05, 28.95, (n, 2)).astype('f')
    box = np.array([0, 0, 0.125], 'f')
    y = u * box[2]
    far = np.zeros(n, dtype=bool)
    i, j = np.mgrid[:31, :31].astype('f')
    for shift, a, b in [(4096, 0, 0), (65536, 0.125, -0.25)]:
        phi = (np.float32(shift) + np.float32(a)*i + np.float32(b)*j).astype("f")
        grad, pot = np.empty_like(y), np.empty(n, 'f')
        inputs = y, far, box, phi, grad, pot
        _kernels_cpu.gather(*inputs, n, 62, 0, 0)
        expected = (np.array([a, b]) / box[2])[None, :] + np.zeros_like(y)
        np.testing.assert_allclose(grad, expected, rtol=2e-6, atol=0)
        np.testing.assert_allclose(pot, shift + a*u[:, 0].astype(float) + b*u[:, 1], rtol=2e-7)
        if _host.available():
            copy, values = grad.copy(), pot.copy()
            for count in (1, 4, 8):
                grad.fill(np.nan)
                pot.fill(np.nan)
                assert _host.invoke('gather', inputs, (n, 62, 0, 0), count)
                np.testing.assert_array_equal(grad, copy)
                np.testing.assert_array_equal(pot, values)


def test_portable_edge_readers_accept_a_packed_graph():
    # These direct calls deliberately add non-standard signatures. Do not
    # mix them with the JIT cache of the normal estimator in this process.
    folder = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(folder), str(folder.parent / "src")]))
    subprocess.run([sys.executable, "-Bc", "import test_host_arrays as t; t._check_edge_readers()"],
                   check=True, env=env)


def _check_edge_readers():
    # A non-contiguous trial view uses the portable operator even if its
    # graph was prepared by the optional compiled extension.
    from meridian import _kernels_cpu as cpu

    rng = np.random.default_rng(483)
    n, k = 123, 9
    coordinates = rng.normal(size=(n, 4)).astype('f')[:, ::2]
    ids = rng.integers(0, n, (n, k), dtype='i')
    codes = rng.integers(-32768, 32768, size=ids.shape, dtype='i2')
    ptr = np.arange(n + 1, dtype='i8') * 3
    rev = rng.integers(0, n, ptr[-1], dtype='i')
    weights = rng.integers(-32768, 32768, size=rev.shape, dtype='i2')

    def pack(idx, value):
        word = idx | (value.astype('i') << 24)
        return word, (value.view('u2') >> 8).astype('u1')

    def outputs(idx, w, back, tags):
        force = np.empty((n, 2), 'f')
        cpu.attract(coordinates, idx, w, ptr, back, tags, force, n, k, np.float32(1))
        parent = np.arange(n, dtype='i')
        cpu.join(coordinates, idx, parent, n, k, np.float32(0.375))
        cpu.flatten(parent, n)
        rows = np.arange(n, dtype='i')
        empty_i = np.empty(0, 'i')
        empty_float = np.empty(0, 'f')
        change = np.empty(n, 'f')
        cpu.link_change(coordinates, -coordinates, rows, parent, idx, w, ptr, back, tags,
                        empty_i.reshape(0, 0), np.empty(0, 'i8'), empty_i, np.empty(0, 'u1'),
                        empty_float, empty_float, empty_float, change, n, k, 0, 1)
        return force, parent, change

    def check_close(actual, expected):
        if actual.dtype.kind == "f":
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(actual, expected)

    want = outputs(ids, codes, rev, weights)
    have = outputs(*pack(ids, codes), *pack(rev, weights))
    for actual, expected in zip(have, want):
        check_close(actual, expected)

    def nibbles(idx, value):
        word = idx | (value.astype('i') << 20)
        tag = (value.view('u2') >> 12).astype('u1').ravel()
        packed = tag[::2].copy()
        packed[:len(tag) // 2] |= tag[1::2] << 4
        return word, packed.reshape(1, -1) if idx.ndim == 2 else packed

    rows = np.arange(n, dtype='i')
    nd, scale = 4, 2
    far = rng.integers(n, size=(n, nd), dtype='i')
    ends = np.arange(n + 1, dtype='i8') * nd
    back = rng.integers(n, size=n * nd, dtype='i')
    level = rng.integers(nd // scale, size=len(back), dtype='u1')
    tag = np.r_[(far.ravel() >> 16).astype('u1'), (level << 4) | (back >> 16).astype('u1')]
    old = (far, ends, back, level)
    small = (far.astype('i2'), ends, back.astype('i2'), tag)
    active = np.array([0.0, 0.25], 'f')
    width2 = np.array([2.5, 1.25], 'f')
    packed = (*nibbles(ids, codes), ptr, *nibbles(rev, weights))
    reference = (ids, codes, ptr, rev, weights)
    apply = outputs(*packed[:2], *packed[-2:])
    for actual, expected in zip(apply, want):
        check_close(actual, expected)
    for graph, distant in ((reference, old), (packed, small)):
        v, mass, score = np.empty((n, 2), 'f'), np.empty(n, 'f'), np.empty(n, 'f')
        cpu.attract_far(coordinates, *distant, active, width2, v, mass, n, nd, scale, np.float32(0.25))
        cpu.link_change(coordinates, -coordinates, rows, rows, *graph, *distant,
                        active, active[::-1].copy(), width2, score, n, k, nd, scale)
        if graph is reference:
            ref = (v, mass, score)
        else:
            for actual, expected in zip((v, mass, score), ref):
                check_close(actual, expected)


def test_compact_edges_mask_the_unused_high_nibble():
    from meridian import _host, _kernels_cpu
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(478)
    # Odd starts, a lone edge, empty reverse lists and both SIMD tails.
    n = 257
    xy = rng.normal(size=(n, 2)).astype('f')
    counts = rng.integers(0, 25, n)
    ptr = np.r_[0, counts.cumsum()].astype('i8')
    for k in (1, 3, 15, 16, 17, 32, 33):
        ids = rng.integers(n, size=(n, k), dtype='i')
        weights = rng.integers(65536, size=ids.shape, dtype='u2')
        back = rng.integers(n, size=ptr[-1], dtype='i')
        codes = rng.integers(65536, size=len(back), dtype='u2')
        plain = ids.copy(), np.empty_like(ids, dtype='u1'), ptr, back.copy(), np.empty(len(back), 'u1')
        small = ids.copy(), np.empty((1, (ids.size + 1) // 2), 'u1'), ptr, back.copy(), np.empty((len(back) + 1) // 2, 'u1')
        for graph in (plain, small):
            args = graph[0], weights, graph[1], graph[3], codes, graph[4]
            assert _host.invoke('fold_edges', args, (n,), 4)
            force = np.empty_like(xy)
            assert _host.invoke('attract', (xy, *graph, force), (n, k, 1.0), 4)
            if graph is plain:
                expected = force.copy()
            else:
                np.testing.assert_array_equal(force, expected)
            # The mean over a row and the first of its edges: the ids alone, from under the bits of the weights.
            # A row keeps the more for itself the less it is one of these.
            near = (k + 1) // 2
            own, others = xy.astype('d'), xy[ids[:, :near]].astype('d')
            usual = others.var(1, ddof=1).sum(1) * (1 + 1 / near) if near > 1 else np.zeros(n)
            away = ((own - others.mean(1)) ** 2).sum(1)
            keep = .25 + .75 * np.maximum(1 - usual / np.maximum(away, 1e-300), 0)[:, None] * (away > 0)[:, None]
            mean = (own + others.sum(1)) / (near + 1)
            for threads in (1, 3, 8):
                assert _host.invoke('among', (xy, graph[0], force), (n, k, near, 0.25), threads)
                np.testing.assert_allclose(force, keep * own + (1 - keep) * mean, rtol=0, atol=2e-6)
            twin = np.empty_like(xy)
            assert _kernels_cpu.run(b'among', [xp.from_numpy(a) for a in (xy, graph[0], twin)], (n, k, near, 0.25))
            np.testing.assert_allclose(twin, force, rtol=0, atol=2e-6)


@pytest.mark.parametrize("compiled", [True, False])
def test_the_eigen_solver_ends_a_sweep_whose_last_step_is_nil(compiled, monkeypatch):
    """In some small exact matrices the last number of a complete sweep is 0. It must not be taken for a matrix that falls apart there."""
    from meridian import _host
    from meridian._host.ops import det_eigh, det_eigvalsh_batch

    if compiled and not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    if not compiled:
        monkeypatch.setattr(_host, "invoke", lambda *args: False)
    r = np.random.default_rng(0)
    for n in (3, 4):
        A = r.integers(-2, 3, (3000, n, n)).astype(float)
        A = np.triu(A) + np.swapaxes(np.triu(A, 1), 1, 2)
        if n == 3:
            A[0] = [[1, 0, 1], [0, 0, 1], [1, 1, 0]]
        w = det_eigvalsh_batch(xp.from_numpy(A)).numpy()
        np.testing.assert_allclose(np.sort(w, 1), np.linalg.eigvalsh(A), rtol=0, atol=1e-9)
        for a in A[:300]:
            w, v = (x.numpy() for x in det_eigh(xp.from_numpy(a)))
            np.testing.assert_allclose(v @ np.diag(w) @ v.T, a, rtol=0, atol=1e-9)


def test_prebuilt_two_dimensional_fit_uses_compiled_kernels(monkeypatch):
    from meridian import MERIDIAN, _host
    from meridian._repulsion_cuda import CauchyRepulsion2D
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    used = set()
    call = _host.invoke

    def observe(name, *args):
        ok = call(name, *args)
        if ok:
            used.add(name)
        return ok

    monkeypatch.setattr(_host, "invoke", observe)
    rng = np.random.default_rng(0)
    x = (4 * rng.normal(size=(8, 12))[rng.integers(8, size=5000)] + rng.normal(size=(5000, 12))).astype("f")
    x[0] = 1000.0
    for size in (None, 512):
        y = MERIDIAN(device="cpu", seed=0, grid_size=size).fit_transform(x)
        assert np.isfinite(y).all()
    y[0] = 1e5                                                                               # no fit leaves a row that far out
    xp.on_host(lambda: CauchyRepulsion2D(len(y), xp.device("cpu"), 512)(xp.from_numpy(y)))()
    assert {"spread", "near_pairs", "potential_at", "finish", "balance", "step", "team_mates",
            "attract_far", "link_change", "far_on_all", "rank_order"} <= used


def _wide_registers():
    """Whether this processor has what x86-64-v4 asks for: some kernels exist for it alone, others have a second form."""
    try:
        flags = set(next(line for line in open("/proc/cpuinfo") if line.startswith("flags")).split())
    except (OSError, StopIteration):
        return False
    return {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"} <= flags


def test_no_compiled_kernel_gives_up_during_a_fit(monkeypatch):
    """A kernel that does not take what it is given leaves the work to its portable twin, without a word and many times slower."""
    from meridian import MERIDIAN, _host

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    invoke, asked, took = _host.invoke, set(), set()

    def observe(name, *args):
        done = invoke(name, *args)
        asked.add(name)
        if done:
            took.add(name)
        return done

    monkeypatch.setattr(_host, "invoke", observe)
    rng = np.random.default_rng(0)
    x = (4 * rng.normal(size=(8, 12))[rng.integers(8, size=5000)] + rng.normal(size=(5000, 12))).astype("f")
    for size in (None, 512):                                                                  # all pairs, and a mesh with direct pairs
        assert np.isfinite(MERIDIAN(device="cpu", seed=0, grid_size=size).fit_transform(x)).all()
    assert len(took) > 20 and asked - took <= (set() if _wide_registers() else {"weighted_pairs", "two_at_once", "sample_field"})


def test_a_call_without_all_of_its_arrays_is_an_error():
    """It is wrong, and not one that the portable kernel is for."""
    from meridian import _host

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    n = 40
    y, one = np.random.default_rng(0).normal(size=(n, 2)).astype("f"), np.ones(n, "f")
    args = y, np.zeros(n, bool), np.array([-6, -6, .5], "f"), one, np.zeros((n, 2), "f"), np.zeros(n, "f"), np.zeros(n, "f")
    assert _host.invoke("weighted_pairs", args, (n, 7, 4)) == _wide_registers()
    potential = np.zeros((3, 1)), one[:0]
    for name, arrays, numbers in (("order_step", (y, y.copy()), (n, 1.0, 1.0, 1.0)), ("order_step", (y, y.copy(), None, y.copy(), one, one), (n,)), ("weigh", potential, (3.0,))):
        with pytest.raises(RuntimeError, match="without all"):
            _host.invoke(name, arrays, numbers)


@pytest.mark.parametrize('dim', [2, 3])
def test_exact_tree_prefix_keeps_the_order_of_ties(dim):
    from meridian import _host
    from meridian._map_tree import MapTree

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")

    @xp.on_host
    def tree_for(points):
        return MapTree(xp.from_numpy(points))

    rng = np.random.default_rng(362)
    points = rng.integers(-3, 4, (521, dim)).astype('f')
    points[::3] = 0
    tree = tree_for(points)
    data, codes, order = (a.numpy() for a in (tree.places, tree.code, tree.order))
    # Integer coordinates make every pairwise square exact. Break equal
    # distances by position in the stable spatial order, not by input id.
    n = len(points)
    d = ((points[:, None] - data) ** 2).sum(axis=2)
    d[order, np.arange(n)] = np.inf
    expected = order[np.argsort(d, axis=1, kind='stable')]
    for k in (1, 13, 75, n - 1):
        cols = np.array([0, k // 2, k // 2, k - 1], 'i')
        actual = np.empty((n, len(cols)), 'i')
        args = None, data, codes, order, None, cols, None, actual
        for count in (1, 4, 8):
            actual.fill(-1)
            assert _host.invoke('nearest_in_tree', args, (n, n, dim, k, len(cols)), count)
            np.testing.assert_array_equal(actual, expected[:, cols])


def test_joint_field_sampling_includes_all_partial_packets():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(293)
    box = np.array([-3, 1, .25], 'f')
    field = rng.normal(32, 1, size=(73, 81)).astype('f')
    square = rng.normal(56, 2, size=field.shape).astype('f')
    offset = 8, 2
    for n in range(97, 113):
        at = rng.uniform([9, 3], [78.99, 80.99], size=(n, 2)).astype('f')
        y = box[:2] + box[2] * at
        outside = rng.random(n) < .1
        y[outside] = np.inf
        force, energy, mass = np.empty_like(y), np.empty(n, 'f'), np.empty(n, 'f')
        ref = force.copy(), energy.copy(), mass.copy()
        scalars = n, 172, *offset
        shape = y, outside, box
        assert _host.invoke('gather', (*shape, field, *ref[:2]), scalars, 1)
        assert _host.invoke('gather_value', (*shape, square, ref[2]), (n, 172, .25, *offset), 1)
        for nt in (1, 4, 8):
            both = *shape, field, force, energy, square, mass
            if not _host.invoke('sample_field', both, (*scalars, .25), nt):
                pytest.skip("this CPU uses the scalar field reader")
            for result, expected in zip((force, energy, mass), ref):
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(64, 96), (80, 64), (192, 256)])
def test_two_densities_from_one_pass_are_those_of_two(shape):
    from meridian import _host
    from meridian._mesh_cpu import Mesh

    if not _host.invoke("fourier_support", (), shape):
        pytest.skip("this CPU uses the portable field transform")
    n, box, offset = 1091, np.array([1, -3, .25], 'f'), (2, 4)
    rng = np.random.default_rng(494)
    points = rng.uniform([1., 1.], np.array(shape) - 2.01, size=(n, 2))
    y = box[:2] + box[2] * (points + offset).astype('f')
    outside = rng.random(n) < .125
    y[outside] = np.inf
    charges = rng.normal(1., .1, len(y)).astype('f')
    scalars = n, 2 * (max(shape) + 4), *offset
    expected = []
    for charge in (None, charges):
        image = np.zeros(shape, 'f')
        assert _host.invoke("spread", (y, outside, box, charge, image), scalars, 1)
        expected.append(image)
    weights = [rng.normal(size=(shape[1] + 1, shape[0] + 1)).astype('f') for _ in range(2)]
    mesh = Mesh()
    mesh.begin(*shape, 2)
    reserved = mesh.storage
    fields = [mesh.convolve(density, kernel, 1, slot=q).copy() for q, (density, kernel) in enumerate(zip(expected, weights))]
    for nt in (1, 4, 8):
        base = mesh.density(*shape)
        other = mesh.density(*shape, slot=1)
        if not _host.invoke("spread_pair", (y, outside, box, charges, base, other), scalars, nt):
            pytest.skip("this CPU uses separate assignments")
        np.testing.assert_array_equal(base, expected[0])
        np.testing.assert_array_equal(other, expected[1])
        np.testing.assert_array_equal(mesh.convolve(other, weights[1], nt, slot=1), fields[1])
        np.testing.assert_array_equal(base, expected[0])
        np.testing.assert_array_equal(mesh.convolve(base, weights[0], nt), fields[0])
        assert mesh.storage is reserved


def test_weighted_pairs_complete_the_open_part_of_the_mesh():
    """What the mesh leaves to the direct pairs: (1 + d^2 / a)^-a, a = 3 / 2, less its Taylor polynomial of degree 3 at the edge of their range, and the derivatives of both."""
    from scipy.special import binom
    from meridian import _host

    n = 719
    rng = np.random.default_rng(1974)
    y = rng.uniform(-6, 6, (n, 2)).astype("f")
    box = np.array([-6, -6, .5], "f")
    edge = (4 * .5) ** 2 / 1.5
    # Include coincident rows and the representable floats around the edge.
    y[:5] = 0
    y[2:5, 0] = np.nextafter(np.full(3, np.sqrt(1.5 * (edge - 1)), "f"), np.array([0, 2, 9], "f"))
    outside = np.zeros(n, bool)
    outside[-13:] = True
    weight = rng.uniform(.5, 2., size=n).astype("f")
    delta = y[:, None].astype(float) - y[None, :].astype(float)
    s = 1 + (delta ** 2).sum(2) / 1.5
    u = 1 - s / edge
    support = (u > 0) & ~outside[:, None] & ~outside[None, :] & ~np.eye(n, dtype=bool)
    value = support * (s ** -1.5 - edge ** -1.5 * sum(binom(q + .5, q) * u ** q for q in range(4)))
    slope = support * (s ** -2.5 - edge ** -2.5 * sum(binom(q + 1.5, q) * u ** q for q in range(3)))
    expected = -2 * ((slope * weight)[:, :, None] * delta).sum(1), value @ weight, slope.sum(1)
    if not _host.available() or not _wide_registers():
        pytest.skip("this CPU sorts the rows first")
    for nt in (1, 4, 8):
        actual = tuple(np.zeros_like(a, dtype="f") for a in expected)
        assert _host.invoke("weighted_pairs", (y, outside, box, weight, *actual), (n, 7, 4), nt)
        for a, b in zip(actual, expected):
            assert np.linalg.norm(a - b) < 3e-6 * np.linalg.norm(b)
        if nt == 1:
            first = actual
        else:
            for a, b in zip(actual, first):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("n,first,k,known", [(19, 0, 1, 1), (281, 11, 9, 36), (2013, 0, 15, 60), (529, 71, 65, 260)])
@xp.on_host
def test_full_rank_tables_keep_ties_and_do_not_push_frozen_rows(n, first, k, known):
    from meridian import _host, _ranks
    from meridian._host.ops import pack_map, rank_layout

    rng = np.random.default_rng(743)
    Y = rng.normal(size=(n + first, 2)).astype("f")
    Y[1:3] = Y[0]
    Y[-1] = Y[0]
    near = rng.integers(0, len(Y), (n, len(_ranks.kept_ranks(k, known)[0])), dtype=np.int32)
    rec = _ranks._Recall(xp.from_numpy(near), first, k, known)
    around = rng.integers(0, len(Y), (n, len(rec.columns)), dtype=np.int32)
    around[:, :min(2, around.shape[1])] = np.arange(min(2, around.shape[1]))
    rec.around = xp.from_numpy(around)
    packed = rank_layout(rec.near, len(rec.columns), first)
    if packed is None:
        pytest.skip("this CPU uses the portable rank tables")
    assert pack_map(packed, rec.around, first)
    prior = rng.normal(size=(n, 2)).astype("f")
    numbers = (n, first, near.shape[1], around.shape[1], rec.ranked, len(rec.sizes), rec.middle, _ranks._ENTROPY)
    scales = tuple(x.numpy() for x in rec.fixed)
    g, r = prior.copy(), np.empty(n, "f")
    assert _host.invoke("rank_forces", (Y, near, around, *scales, g, r), numbers, 1)
    for nt in (1, 4, 8):
        grad, radii = prior.copy(), np.empty(n, "f")
        args = (Y, *packed[:2], *scales, grad, radii, packed[2])
        assert _host.invoke("packed_forces", args, numbers, nt)
        assert np.linalg.norm((grad-g).astype(float)) <= 3e-6 * np.linalg.norm(g.astype(float))
        np.testing.assert_allclose(radii, r, atol=0, rtol=2e-6)
        if nt == 1:
            first_result = grad, radii
        else:
            np.testing.assert_array_equal(grad, first_result[0])
            np.testing.assert_array_equal(radii, first_result[1])


@pytest.mark.parametrize("n,patches", [(3, 1), (255, 3), (700, 4), (1111, 37), (6000, 90)])
@xp.on_host
def test_compiled_and_portable_kernels_of_the_order_force_do_the_same(n, patches, monkeypatch):
    """From the bytes of the ranks to the pull on every row and the worth of moves. The number of threads changes nothing."""
    from meridian import _host, _kernels_cpu
    from meridian._bodies import hang_together, links_between
    from meridian._targets_cuda import PatchTargets

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    names = {"body_ranks", "order_bins", "order_curve", "patch_pull", "patch_change", "changes"}
    run, seen = _host.run, set()

    def every_way(name, tensors, scalars):
        name = name.decode() if isinstance(name, bytes) else name
        if name not in names:
            return run(name, tensors, scalars)
        seen.add(name)
        arrays, numbers = [t.numpy() for t in tensors], [getattr(s, "value", s) for s in scalars]
        ends = []
        for threads in (1, 3, 8):
            ends.append([a.copy() for a in arrays])
            assert _host.invoke(name, ends[-1], numbers, threads), name
        for a, *others in zip(*ends):
            assert all(np.array_equal(a, b) for b in others), name
        if name != "changes":                                                                 # it has no twin: every proposal is a call of patch_change
            twin = [a.copy() for a in arrays]
            assert _kernels_cpu.run(name.encode(), [xp.from_numpy(a) for a in twin], numbers)
            for q, (a, b) in enumerate(zip(ends[0], twin)):
                assert np.linalg.norm((a - b).astype(float)) <= 2e-5 * np.linalg.norm(b.astype(float)), (name, q)
        for a, b in zip(arrays, ends[0]):
            if a.flags.writeable:
                a[...] = b
        return True

    monkeypatch.setattr(_host, "run", every_way)
    rng = np.random.default_rng(0)
    put = lambda a, kind: xp.from_numpy(np.ascontiguousarray(a, kind))
    x = 3 * rng.normal(size=(4, 7))[rng.integers(4, size=n)] + rng.normal(size=(n, 7))
    centre = x[rng.choice(n, patches, replace=n < patches)]
    order = np.argsort(((x[:, None] - centre) ** 2).sum(2), axis=1)[:, :min(3, patches)]
    share = np.array([.6, .3, .1])[:order.shape[1]]
    share = np.broadcast_to(share / share.sum(), order.shape)
    mass = np.bincount(order.ravel(), share.ravel(), patches)
    near = np.exp(-((centre[:, None] - centre) ** 2).sum(2) / 20) * np.sqrt(mass[:, None] * mass)
    together = hang_together(links_between(put(near + 1e-9, "d"), n), put(mass, "f"))
    T = PatchTargets(put(x, "f"), put(order, np.int64), put(share, "f"), patches, .3, together)
    y = put(2 * x[:, :2] + rng.normal(size=(n, 2)), "f")
    z, v = put(centre[:, :2] * 2, "f"), put(rng.random(patches), "f")
    assert np.isfinite(T(y, z, v, xp.empty_like(y)).numpy()).all()
    row = np.sort(rng.choice(n, max(1, n // 3), replace=False)).astype(np.int32)
    own, steps = rng.integers(0, 5, len(row)), rng.normal(size=(6, 5, 2)).astype("f") * 4
    a = y.numpy()[row]
    offered = T.trials(put(a, "f"), put(steps, "f"), put(own, np.int64), put(row, np.int32), z, v).numpy()
    for t in range(6):
        alone = T.change(put(a, "f"), put(a + steps[t, own], "f"), put(row, np.int32), z, v).numpy()
        np.testing.assert_allclose(offered[t], alone, atol=2e-5 * np.abs(alone).max(), rtol=1e-4)
    assert seen == names


@pytest.mark.parametrize("n,k,d", [(5, 2, 3), (12, 3, 2), (18, 4, 3), (70, 15, 17), (900, 15, 50), (2500, 21, 8), (700, 64, 20)])
@xp.on_host
def test_compiled_and_portable_kernels_of_the_descent_do_the_same(n, k, d, monkeypatch):
    """For the arguments of a whole descent, some of whose rows are copies of others. The number of threads changes nothing."""
    from scipy.spatial import cKDTree
    from meridian import _host, _kernels_cpu
    from meridian._order import descend, width
    from meridian._ranks import kept_ranks

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    names = {"group_sums", "rank_profile", "ranks_around", "found_order", "found_ground", "rank_order", "carried_by", "pass_on", "order_step"}
    run, seen = _host.run, set()

    def every_way(name, tensors, scalars):
        name = name.decode() if isinstance(name, bytes) else name
        if name not in names:
            return run(name, tensors, scalars)
        seen.add(name)
        arrays, numbers = [None if t is None else t.numpy() for t in tensors], [getattr(s, "value", s) for s in scalars]
        ends = []
        for threads in (1, 3, 8):
            ends.append([None if a is None else a.copy() for a in arrays])
            assert _host.invoke(name, ends[-1], numbers, threads), name
        twin = [None if a is None else a.copy() for a in arrays]
        assert _kernels_cpu.run(name.encode(), [None if a is None else xp.from_numpy(a) for a in twin], scalars)
        for q, (a, *others, b) in enumerate(zip(*ends, twin)):
            if a is None:
                continue
            assert all(np.array_equal(a, c) for c in others), (name, q)
            if name == "rank_order" and q in (2, 3):  # a list may come back in another order
                assert np.array_equal(np.sort(a, 1), np.sort(b, 1))
            elif name == "ranks_around" and q == 9:  # two packed ranks, each 2048 log2 of it; rounding decides which rank a row has that is as far away as several known neighbours, or a copy
                far = np.maximum(np.abs((a >> 16 & 0xffff) - (b >> 16 & 0xffff)), np.abs((a & 0xffff) - (b & 0xffff)))
                assert (far > 2).mean() < 1e-2
            elif a.dtype.kind == "f":  # rounding decides which of two rows is farther if they are as far to the last bit, and where in the ring a pull at a border goes
                limit = {12: 2e-2, 14: 1e-2}.get(q, 1e-4) if name == "rank_order" else 1e-4
                assert np.linalg.norm((a - b).astype(float)) <= limit * np.linalg.norm(b.astype(float)), (name, q)
                assert np.median(np.abs((a - b).astype(float))) <= 1e-5 * np.abs(b).max(), (name, q)
            else:
                assert np.array_equal(a, b), (name, q)
        for a, b in zip(arrays, ends[0]):
            if a is not None and a.flags.writeable:
                a[...] = b
        return True

    monkeypatch.setattr(_host, "run", every_way)
    rng = np.random.default_rng(0)
    x = (6 * rng.normal(size=(3, d))[rng.integers(0, 3, n)] + rng.normal(size=(n, d))).astype("f")
    x[n // 2: n // 2 + n // 20] = x[0]
    y = (x[:, :2] + .2 * rng.normal(size=(n, 2))).astype("f")
    known = min(4 * k, n - 1)
    near = cKDTree(x).query(x, k=known + 1)[1][:, 1:][:, kept_ranks(k, known)[0]].astype(np.int32)
    z = descend(xp.from_numpy(y), xp.from_numpy(x), xp.from_numpy(near.copy()), k, known, 40).numpy()
    assert np.isfinite(z).all() and seen >= names - ({"group_sums", "carried_by", "pass_on"} if n - 1 <= width(k) else set())


def test_query_products_keep_one_complete_chart_in_a_small_workspace(monkeypatch):
    from meridian import MERIDIAN, _place

    x = np.random.default_rng(1974).normal(size=(549, 11)).astype('f')
    model = MERIDIAN(device="cpu", n_components=4, n_epochs=16).fit(x[:537])
    original = model.embedding_.copy()
    expected = model.transform(x[537:])
    monkeypatch.setattr(_place, "_WORK_BYTES", 1)
    np.testing.assert_array_equal(model.transform(x[537:]), expected)
    np.testing.assert_array_equal(model.embedding_, original)


@pytest.mark.parametrize("dim,centers,width", [(1, 1, 1), (9, 71, 4), (30, 800, 33), (303, 129, 65)])
@xp.on_host
def test_host_projection_keeps_rounded_scores_and_stable_ties(dim, centers, width):
    from meridian import _host
    from meridian._host import ops

    if not _host.available():
        pytest.skip("optional CPU accelerator not installed")
    rng = np.random.default_rng(188)
    x = rng.standard_normal((131, dim), dtype=np.float32)
    z = rng.standard_normal((centers, dim), dtype=np.float32)
    x[::3] += np.float32(1000)
    z[1::5] = z[0]
    x[0] = z[0]
    a, c = xp.from_numpy(x), xp.from_numpy(z)
    c2 = c.square().sum(1)
    assigned = ops.project_patches(a, c, c2)
    soft = ops.project_patches(a, c, c2, width)
    for pair, scores, k in (
        (assigned, ops.addmm_bt(c2, a, c, alpha=-2.0), 1),
        (soft, (a.square().sum(1, keepdim=True) + c2 - 2 * ops.mm_bt(a, c)).clamp_min(0), width),
    ):
        expected = np.argsort(scores.numpy(), 1, kind="stable")[:, :k]
        np.testing.assert_array_equal(pair[1].numpy().reshape(-1, k), expected)
        values = np.take_along_axis(scores.numpy(), expected, axis=1)
        np.testing.assert_array_equal(pair[0].numpy().reshape(-1, k), values)
    label, order = ops.project_lists(a, c, width)
    ref = ops.center_distances(a.double(), c.double(), c.double().square().sum(1)).numpy()
    labels = ref.argmin(1)
    np.testing.assert_array_equal(label.numpy(), labels)
    ref[np.arange(len(x)), labels] = -1
    np.testing.assert_array_equal(order.numpy(), np.argsort(ref, axis=1, kind="stable")[:, :width])


@xp.on_host
def test_mutual_rows_keep_root_order_and_bridge_multiplicity():
    from meridian import _host
    from meridian.geodesic import _device_components
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    n, k = 257, 9
    rng = np.random.default_rng(87)
    ids = rng.integers(n, size=(n, k + 2), dtype="i")
    nb = ids[:, :k]
    nb[:, 0] = (np.arange(n) - 1) % n
    nb[:, 1] = nb[:, 2] = (np.arange(n) + 1) % n
    patch = np.arange(n, dtype='i8') // 17
    linked = np.zeros((n, n), bool)
    linked[np.arange(n)[:, None], nb] = True
    both = linked & linked.T
    local = both & (patch[:, None] == patch)
    count, expected = connected_components(csr_matrix(local), directed=False)
    bridges = np.zeros((count, count), 'i')
    for i, row in enumerate(nb):
        for j in row:
            if i < j and both[i, j] and expected[i] != expected[j]:
                a, b = sorted((expected[i], expected[j]))
                bridges[a, b] += 1
    for block in (k, 123 * k, n * k):
        values = _device_components(xp.from_numpy(nb), xp.from_numpy(patch), 1, block)
        assert values is not None and values[1] == count
        np.testing.assert_array_equal(values[0], expected)
        np.testing.assert_array_equal(values[2].toarray(), bridges)


@pytest.mark.parametrize("n,patches", [(5, 1), (300, 4), (4001, 37)])
@xp.on_host
def test_compiled_and_portable_weights_of_the_push_are_the_same(n, patches, monkeypatch):
    """Epoch by epoch, each from the weights of the last one."""
    from meridian import _host
    from meridian._bodies import hang_together, links_between
    from meridian._repulsion_cuda import PatchBalance

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng, run, called = np.random.default_rng(1), _host.run, []
    put = lambda a, kind: xp.from_numpy(np.ascontiguousarray(a, kind))
    order, share = rng.integers(patches, size=(n, 3)), rng.dirichlet(np.ones(3), n)
    order[:patches, 0] = np.arange(patches)
    links = links_between(put(rng.random((patches, patches)) ** 4 + np.eye(patches), "d"), n)
    together = hang_together(links, put(np.bincount(order.ravel(), share.ravel(), patches), "f"))
    place = rng.normal(size=(patches, 4))
    apart = put(np.linalg.norm(place[:, None] - place, axis=2), "f")
    parts = put(order, np.int64), put(share, "f"), links, put(rng.random(n) + .3, "f"), together, apart
    epochs = [(put(rng.random(n) ** 3 * n, "f"), put(rng.random(n) * 9 + .1, "f")) for _ in range(6)]

    def ends(host):
        monkeypatch.setattr(_host, "run", host)
        balance = PatchBalance(*parts)
        for load, count in epochs:
            balance.update(load, count, load.double().sum())
        return balance.weight.numpy()

    def counted(name, *args):
        called.append(name)
        return run(name, *args)
    np.testing.assert_allclose(ends(counted), ends(lambda *args: False), rtol=2e-5)
    assert called.count("weigh") == len(epochs)


def test_competing_translations_reuse_patch_rows_and_edges_in_order():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(872)
    n, m, k, trials = 515, 33, 15, 5                                                          # the last panel has three rows, and the last one of them moves
    xy = rng.normal(size=(n, 2)).astype('f')
    delta = rng.normal(size=(trials, 7, 2)).astype('f')
    active = rng.random((trials, 7)) < .5
    rows = rng.permutation(np.arange(0, n, 2)).astype('i')
    piece = rng.integers(7, size=n, dtype='i')
    order = piece[rows].astype('i8')
    piece[1::2] = -1
    request = np.full(n, -1, 'i')
    request[rows] = np.arange(len(rows))
    code = rng.integers(256, size=n * m, dtype='u1')
    def data(*shape):
        return rng.random(shape, dtype='f')
    table = data(m, 4), code, data(2), data(1 + m, 4 * 64)
    src = xy[rows]
    expected = np.zeros((trials, len(rows)), 'f')
    edge_cost = np.empty_like(expected)
    graph = (rng.integers(n, size=(n, k), dtype='i'), rng.integers(65536, size=(n, k), dtype='u2'),
             np.arange(n + 1, dtype='i8') * 3, rng.integers(n, size=3*n, dtype='i'),
             rng.integers(65536, size=3*n, dtype='u2'))
    far = (rng.integers(n, size=(n, 6), dtype='i'), np.arange(n + 1, dtype='i8') * 6,
           rng.integers(n, size=6*n, dtype='i'), rng.integers(2, size=6*n, dtype='u1'),
           data(2), data(2), 1 + data(2))
    params = len(rows), k, 6, 3
    for i, shift in enumerate(delta):
        moved = src + shift[order]
        args = src, moved, rows, *table, expected[i]
        assert _host.invoke('patch_change', args, (len(rows), n, m, 1.21), 1)
        args = xy, moved, rows, piece, *graph, *far, edge_cost[i]
        assert _host.invoke('link_change', args, params, 1)
    edge_cost[~active[:, order]] = 0
    for threads in (1, 4, 8):
        actual = np.zeros_like(expected)
        args = src, delta, order, request, *table, actual
        assert _host.invoke('changes', args, (n, len(rows), 7, m, 1.21), threads)
        np.testing.assert_array_equal(actual, expected)
        actual.fill(np.nan)
        args = xy, delta, rows, piece, *graph, *far, active, actual
        assert _host.invoke('link_change', args, params, threads)
        np.testing.assert_array_equal(actual, edge_cost)


def test_blocked_householder_ql_keeps_all_columns_and_repeated_roots():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(123)
    n = 193
    a = rng.standard_normal((n, 17))
    gram = a @ a.T
    roots, vec = np.empty(n), np.empty_like(gram)
    assert _host.invoke('eigh', (gram, roots, vec))
    assert np.all(np.diff(roots) >= 0)
    tol = 32 * n * np.finfo(gram.dtype).eps
    assert np.linalg.norm(gram @ vec - roots * vec) <= tol * np.linalg.norm(gram)
    assert np.linalg.norm(vec.T @ vec - np.eye(n)) <= tol * np.sqrt(n)


@pytest.mark.parametrize('width', [3, 16, 31, 257])
def test_probe_screen_preserves_one_ulp_incumbents(width):
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(211)
    q = rng.standard_normal((19, width), 'f')
    x = rng.standard_normal((115, width), 'f')
    x[1:4] = q[4]
    x[2] = np.nextafter(x[2], np.float32(0))
    x[9] = 0
    q[1] = 0
    order = rng.permutation(len(q)).astype('i')
    for exponent in (-82, -60, 0, 58):
        a, b = np.ldexp(q, exponent), np.ldexp(x, exponent)
        # Infinite cutoffs force the full float32 scan. A finite cutoff
        # on either side of the answer must give the same strict order.
        exact = np.full((len(q), 1), np.inf, 'f')
        ids = np.full(exact.shape, -1, 'i')
        args = a, order, b
        assert _host.invoke('merge_rows', (*args, exact, ids), (len(q),), 1)
        assert np.isfinite(exact).all()
        for bound in (exact, np.nextafter(exact, np.float32(np.inf)),
                      np.nextafter(exact, np.float32(-np.inf))):
            found, labels = bound.copy(), np.full_like(ids, -1)
            for workers in (8, 4):
                assert _host.invoke('merge_rows', (*args, found, labels), (len(q),), workers)
                np.testing.assert_array_equal(found, np.minimum(exact, bound))
                np.testing.assert_array_equal(labels, np.where(exact < bound, ids, -1))


def test_direct_maps_match_with_different_worker_counts(tmp_path):
    """Exercise direct fitting, including the tall matrix × vector product."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[1] / 'src')
    worker = r"""
import sys
import numpy as np
from meridian import MERIDIAN

outputs = {}
for name, seed, n, d, options in (
        ('core', 29333, 411, 12, dict(core=True)),
        ('compression', 29591, 815, 15, dict(compression=.2)),
        ('wide', 29594, 1211, 26, dict(n_neighbors=65)),
        ('wider', 29595, 635, 18, dict(n_neighbors=257)),
        ('four', 29462, 1231, 16, dict(n_components=4)),
        ('eight', 29463, 701, 19, dict(n_components=8))):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype('f')
    q = rng.normal(size=(23, d)).astype('f')
    model = MERIDIAN(device='cpu', seed=39, n_epochs=33, **options).fit(x)
    layout = model.embedding_.copy()
    outputs[name] = layout
    outputs[name + '_query'] = model.transform(q)
    np.testing.assert_array_equal(model.embedding_, layout)
assert 'torch' not in sys.modules
np.savez(sys.argv[1], **outputs)
"""
    previous = None
    for workers in (1, 8, 4):
        env = dict(os.environ, PYTHONPATH=src, NUMBA_CACHE_DIR=str(tmp_path / 'cache'))
        for var in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            env[var] = str(workers)
        path = tmp_path / f'maps_{workers}.npz'
        subprocess.run([sys.executable, '-c', worker, str(path)], env=env, check=True, timeout=300)
        with np.load(path) as result:
            if previous is None:
                previous = dict(result)
            assert set(result.files) == set(previous)
            for name in result.files:
                assert np.isfinite(result[name]).all()
                np.testing.assert_array_equal(result[name], previous[name], err_msg=name)


@pytest.mark.parametrize("shape", [(8, 8), (16, 120), (72, 40), (120, 24), (640, 768)])
def test_packed_real_transform_with_unaligned_storage(shape):
    from meridian import _host
    from meridian._mesh_cpu import _pack
    from scipy import fft

    m, n = shape
    if not _host.invoke("fourier_support", (), shape):
        pytest.skip("this processor uses the portable transform")
    rng = np.random.default_rng(543)
    grid = rng.standard_normal(shape, dtype=np.float32)
    quarter = rng.standard_normal((n + 1, m + 1), dtype=np.float32)
    full = np.concatenate((quarter.T, quarter.T[-2:0:-1]))
    expected = fft.irfft2(fft.rfft2(grid.astype(float), s=(2*m, 2*n)) * full)[:m, :n]
    kernel, reference = _pack(quarter, 1), None
    buffer = np.full(2 * m * len(kernel) + 2, np.nan, dtype="f")
    inside = buffer[1:-1]
    for workers in (1, 4, 8):
        inside[:] = np.nan
        inside[:m*n] = grid.ravel()
        assert _host.invoke("convolve", (inside, kernel), shape, workers)
        actual = inside[:m*n].reshape(shape)
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 3e-6
        reference = actual.copy() if reference is None else reference
        np.testing.assert_array_equal(actual, reference)
        assert np.isnan(buffer[[0, -1]]).all()


def test_load_legacy_torch_zip_checkpoint_without_torch(tmp_path, monkeypatch):
    """MERIDIAN.load() decodes legacy PyTorch 2.x ZIP tensor pickles even when torch is absent."""
    import io
    import pickle
    import subprocess
    import sys
    import types
    import zipfile
    from meridian import MERIDIAN

    x = np.random.default_rng(19).normal(size=(160, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=20, seed=0).fit(x)
    ref_emb = m.embedding_.copy()
    ref_tr = m.transform(x[:24]).copy()

    # Build a byte-exact PyTorch 2.x ZIP-format pickle using temporary stub modules
    # (works identically whether torch is installed or absent in the test environment).
    st_map = {
        np.dtype(np.float32): "FloatStorage",
        np.dtype(np.float64): "DoubleStorage",
        np.dtype(np.int64): "LongStorage",
        np.dtype(np.int32): "IntStorage",
        np.dtype(np.int16): "ShortStorage",
        np.dtype(np.uint8): "ByteStorage",
        np.dtype(np.int8): "CharStorage",
        np.dtype(np.bool_): "BoolStorage",
    }
    fake_torch = types.ModuleType("torch")
    fake_utils = types.ModuleType("torch._utils")
    fake_storage = types.ModuleType("torch.storage")
    st_classes = {}
    for dt, st_name in st_map.items():
        cls = type(st_name, (), {"__module__": "torch"})
        setattr(fake_torch, st_name, cls)
        st_classes[dt] = cls

    def _rebuild_tensor_v2(*args):
        return args
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2

    def _load_from_bytes(blob):
        return blob
    _load_from_bytes.__module__ = "torch.storage"
    _load_from_bytes.__qualname__ = "_load_from_bytes"
    fake_storage._load_from_bytes = _load_from_bytes

    def _fake_device(*args):
        return "cpu"
    _fake_device.__module__ = "torch"
    _fake_device.__qualname__ = "device"
    fake_torch.device = _fake_device

    class _DevProxy:
        def __reduce__(self):
            return (_fake_device, ("cpu",))

    def _pack_torch_zip(arr: np.ndarray) -> bytes:
        arr = np.ascontiguousarray(arr)
        sentinel = object()
        st_cls = st_classes[arr.dtype]

        class _InnerPickler(pickle.Pickler):
            def persistent_id(self, obj):
                if obj is sentinel:
                    return ("storage", st_cls, "0", "cpu", int(arr.size))
                return None

        strides = tuple(s // arr.dtype.itemsize for s in arr.strides)

        class _TensorProxy:
            def __reduce__(self):
                return (_rebuild_tensor_v2, (sentinel, 0, arr.shape, strides, False, {}))

        inner_buf = io.BytesIO()
        _InnerPickler(inner_buf, protocol=2).dump(_TensorProxy())
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("archive/data.pkl", inner_buf.getvalue())
            zf.writestr("archive/data/0", arr.tobytes())
        return zbuf.getvalue()

    class _OuterProxy:
        def __init__(self, blob: bytes):
            self.blob = blob
        def __reduce__(self):
            return (_load_from_bytes, (self.blob,))

    from meridian._native.buffer import View
    state = dict(m.__dict__)
    converted = 0
    ckpt = tmp_path / "legacy_v0240.pkl"
    state["_dev_cache"] = {"device": _DevProxy()}
    state["_legacy_device_attr"] = _DevProxy()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", fake_torch)
        mp.setitem(sys.modules, "torch._utils", fake_utils)
        mp.setitem(sys.modules, "torch.storage", fake_storage)
        for k, v in list(state.items()):
            if isinstance(v, View):
                state[k] = _OuterProxy(_pack_torch_zip(v.numpy()))
                converted += 1
        assert converted >= 4
        with open(ckpt, "wb") as f:
            pickle.dump(state, f, protocol=4)
        ckpt_whole = tmp_path / "legacy_v0240_whole.pkl"
        whole = MERIDIAN.__new__(MERIDIAN)
        whole.__dict__.update(state)
        with open(ckpt_whole, "wb") as f:
            pickle.dump(whole, f, protocol=4)

    np.save(tmp_path / "x.npy", x[:24])
    script = f"""
import sys, numpy as np
class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return None
sys.meta_path.insert(0, _BlockTorch())
from meridian import MERIDIAN
m = MERIDIAN.load({str(ckpt)!r})
mw = MERIDIAN.load({str(ckpt_whole)!r})
assert "torch" not in sys.modules
np.testing.assert_array_equal(mw.embedding_, m.embedding_)
np.save({str(tmp_path / 'emb.npy')!r}, m.embedding_)
x = np.load({str(tmp_path / 'x.npy')!r})
np.save({str(tmp_path / 'tr.npy')!r}, m.transform(x))
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "emb.npy"), ref_emb)
    np.testing.assert_allclose(np.load(tmp_path / "tr.npy"), ref_tr, atol=1e-6, rtol=1e-6)
