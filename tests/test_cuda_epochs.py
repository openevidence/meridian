"""Independent checks on CUDA step recording and the planar force law."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pickle

import numpy as np
import pytest

from meridian import MERIDIAN, _arrays as xp


@pytest.fixture
def device():
    dev = xp._device(MERIDIAN(device="cuda"))
    if dev is None:
        pytest.skip("requires the native CUDA runtime")
    return dev


@pytest.fixture
def gpu(device):
    from meridian._native import api, runtime

    token = xp._active.set(api)
    try:
        with runtime.execute(device):
            yield api
    finally:
        xp._active.reset(token)
    assert device.depth == 0 and device.planner is None and device.recorder is None


@pytest.mark.parametrize("grid", [None, 96])
def test_the_curves_of_the_order_force_are_measured_whenever_it_is(device, monkeypatch, grid):
    from meridian._native import epochs
    from meridian._targets_cuda import PatchTargets

    # Counting Python calls misses replays. Add one device operation to
    # each measurement: every refresh produces one, and every jump that
    # is priced another.
    solve, measure = epochs.solve, PatchTargets.measure
    counts = []

    def check(y, graph, links, push, scales, order, moves, *args):
        assert order is not None
        schedule = args[-3]
        expected = sum(item[3] for item in schedule)
        calls, priced = y.new_zeros(1, dtype=xp.int32), []

        def counted(self, *a):
            calls.add_(1)
            return measure(self, *a)

        def moved(*a, **kw):
            before = int(calls)
            done = moves(*a, **kw)
            priced.append(int(calls) - before)
            return done

        with monkeypatch.context() as local:
            local.setattr(PatchTargets, "measure", counted)
            solve(y, graph, links, push, scales, order, moved, *args)
        assert expected > 1 and int(calls) == expected + sum(priced)
        counts.append(int(calls))

    monkeypatch.setattr(epochs, "solve", check)
    x = np.random.default_rng(11).standard_normal((791, 13), dtype="f")
    m = MERIDIAN(device="cuda", n_epochs=35, grid_size=grid).fit(x)
    assert counts and m._every_row and np.isfinite(m.embedding_).all()


def test_replayed_steps_of_the_last_phase_do_what_called_ones_do(gpu, monkeypatch):
    """Steps of one kind are recorded once. What changes from one to the next is read on the device."""
    from meridian._native.graph import Steps
    from meridian._order import descend
    from meridian._ranks import kept_ranks

    r = np.random.default_rng(3)
    x = r.standard_normal((3000, 12)).astype("f")
    x[:1500, 0] += 9.0
    start = (x[:, :2] + 0.5 * r.standard_normal((3000, 2))).astype("f")
    near = ((x[:, None] - x[None]) ** 2).sum(2).argsort(1)[:, 1:61][:, kept_ranks(15, 60)[0]].astype("i")
    put = lambda a: gpu.from_numpy(np.ascontiguousarray(a)).to("cuda")
    steps = lambda: descend(put(start), put(x), put(near), 15, 60, 84).cpu().numpy()          # 24 of them
    replayed, kinds = steps(), []

    def call(self, key, step):
        kinds.append(key)
        step()
    monkeypatch.setattr(Steps, "run", call)
    called = steps()
    assert [kinds.count(key) for key in ((True, False), (False, False), (False, True))] == [4, 13, 6]        # after every search, and at least every six steps, one looks beyond the rows around
    assert np.linalg.norm(replayed - start) > 0.1 * np.linalg.norm(start)
    assert np.linalg.norm(replayed - called) < 1e-2 * np.linalg.norm(called)                  # sums on the device are rounded in another order each time


class Given:
    """Weights of the rows that no epoch changes."""

    def __init__(self, weight):
        self.weight = weight

    def update(self, load, count, total):
        pass


def test_weighted_direct_force_and_moving_pieces(gpu):
    from meridian._native.direct import Direct

    def upload(x):
        return gpu.as_tensor(np.ascontiguousarray(x), device="cuda")

    def compare(x, want):
        # Each output is a warp sum of single precision pair terms.
        got = x.cpu().numpy().astype("d")
        assert np.linalg.norm(got - want) <= 1e-5 * np.linalg.norm(want)

    def open_part(delta):
        return 1.0 + np.einsum("ijk,ijk->ij", delta, delta) / 1.5

    rng = np.random.default_rng(53)
    n = 109
    x = rng.normal(size=(n, 2)).astype("f")
    x[::7] = x[0]
    x[1] *= 3000
    w = rng.lognormal(size=n).astype("f")
    y = upload(x)
    field = Direct(n, y.device, Given(upload(w)))
    v, u = x.astype("d"), w.astype("d")
    delta = v[:, None] - v[None]
    s = open_part(delta)
    q = s ** -1.5
    np.fill_diagonal(q, 0.0)
    grad, total = field(y, count=True)
    load = u * (q @ u)
    compare(field.load, load)
    compare(field.held, (q / s).sum(1))
    compare(total, load.sum())
    compare(grad, -4 / load.sum() * u[:, None] * np.einsum("ij,ijk->ik", q / s * u, delta))

    piece = rng.integers(-1, 5, n, dtype="i")
    row = np.argsort(piece, kind="stable")[np.sort(piece) >= 0].astype("i8")
    owner = piece[row].astype("i8")
    lo = np.searchsorted(owner, owner)
    hi = np.searchsorted(owner, owner, side="right")
    steps = rng.normal(size=(16, 5, 2)).astype("f")
    steps[0] = 0
    original = rng.normal(0, 0.001, (len(steps), len(row))).astype("f")
    out = upload(original)
    field.prepare(y, balanced=True)
    field.add_cost(*map(upload, (x[row], row, steps, owner, lo, hi)), 1.0, 1.0, out)
    field.release()
    expected = original.astype("d")
    others = piece[None] != owner[:, None]
    for j, step in enumerate(steps):
        shifted = (x[row] + step[owner]).astype("d")
        change = open_part(shifted[:, None] - v[None]) ** -1.5 - q[row]
        expected[j] += n / load.sum() * u[row] * (others * change * u).sum(1)
    compare(out, expected)
    np.testing.assert_array_equal(out.cpu().numpy()[0], original[0])


@pytest.mark.parametrize("escape", ["none", "read", "return"])
def test_step_scratch_and_host_dependencies(gpu, escape):
    from meridian._native.graph import Steps

    order = np.random.default_rng(17).permutation(407).astype("i8")
    row = gpu.as_tensor(order, device="cuda")
    x = gpu.arange(len(row), dtype=gpu.float32, device="cuda")
    y = gpu.zeros_like(x)
    expected = np.zeros(len(row), dtype="f")
    kept = []
    steps = Steps()

    def advance():
        tmp = x.new_zeros(len(x) + pad)
        tmp[:len(x)].copy_((x + x)[row])
        y.add_(tmp[:len(x)])
        if escape == "return":
            kept.append(tmp)
        elif escape == "read":
            kept.append(float(tmp[0]))

    try:
        for j, pad in enumerate([1, 1, 5000, 3, 5000, 3], 1):
            x.add_(1.0)
            expected += 2 * (order + j)
            steps.run(pad, advance)
            np.testing.assert_array_equal(y.cpu().numpy(), expected)
        if escape == "none":
            assert steps.entries[pad] is not None
        else:
            got = [float(v[0]) for v in kept] if escape == "return" else kept
            np.testing.assert_array_equal(got, 2 * (order[0] + np.arange(1, 7)))
    finally:
        steps.clear()


def test_deferred_rows_are_owned_and_portable(device, tmp_path):
    from meridian._native.reference import Reference

    rng = np.random.default_rng(32)
    x = rng.standard_normal((997, 21), dtype="f")
    x[::9] = x[2]
    q = rng.standard_normal((119, 21), dtype="f")
    m = MERIDIAN(device="cuda", n_epochs=43).fit(x)
    y = m.embedding_.copy()
    ref = m._X_ref
    assert isinstance(ref, Reference) and ref._pending is not None
    expected = ((x.astype("d") - m._x_mean) * (1 / m._x_scale)).astype("f")
    x.fill(8)
    z = m.transform(q)
    assert ref._pending is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = pool.submit(pickle.dumps, ref, 5)
        view = pool.submit(ref.numpy)
        back = pickle.loads(saved.result()).numpy()
        np.testing.assert_array_equal(view.result(), back)
    np.testing.assert_array_equal(back[m._row_ref.numpy()], expected)
    assert ref._pending is None
    m.save(tmp_path / "map")
    other = MERIDIAN.load(tmp_path / "map")
    np.testing.assert_array_equal(other.transform(q), z)
    np.testing.assert_array_equal(other.embedding_, y)


def test_half_width_ownership_and_checkpoint(device, tmp_path):
    from meridian._native.reference import Reference

    rng = np.random.default_rng(541)
    x = rng.normal(size=(1083, 73)).astype('f2').astype('f')
    x[::29] = x[6]
    x[9, 0] = np.nextafter(np.float16(0), np.float16(1))
    m = MERIDIAN(device="cuda", seed=7, n_epochs=41).fit(x)
    result = m.embedding_.copy()
    expected = ((x.astype('d') - m._x_mean) * (1 / m._x_scale)).astype('f')
    ref = m._X_ref
    assert isinstance(ref, Reference) and ref._packed is not None
    x.fill(1)
    path = tmp_path / 'weights'
    m.save(path)
    other = MERIDIAN.load(path)
    assert other._X_ref._packed is not None
    probe = rng.standard_normal((101, 73), dtype='f')
    placed = m.transform(probe)
    np.testing.assert_array_equal(placed, other.transform(probe))
    assert ref._packed is not None
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(lambda: ref.numpy()[m._row_ref.numpy()])
        b = pool.submit(lambda: pickle.loads(pickle.dumps(ref)).numpy()[m._row_ref.numpy()])
        for arr in (a.result(), b.result()):
            np.testing.assert_array_equal(arr.view('u4'), expected.view('u4'))
    np.testing.assert_array_equal(placed, m.transform(probe))
    np.testing.assert_array_equal(m.embedding_, result)


def test_direct_push_and_its_balance_match_the_mesh(device, gpu):
    """Both sum the same push, and the weights that balance it come to the same."""
    from meridian._bodies import hang_together, links_between
    from meridian._native.direct import Direct
    from meridian._repulsion_cuda import CauchyRepulsion2D, PatchBalance

    rng = np.random.default_rng(17)
    n, patches = 512, 12
    put = lambda a, kind: xp.as_tensor(np.ascontiguousarray(a, kind), device=device.place)
    member = np.argsort(rng.random((n, patches)), axis=1)[:, :4]
    share = rng.random((n, 4)) ** 3
    held = rng.random(n) + 0.2
    between = rng.random((patches, patches)) ** 4
    share /= share.sum(1, keepdims=True)
    place, links = rng.normal(size=(patches, 5)), links_between(put(between + between.T + 5 * np.eye(patches), "d"), n)
    mass = np.bincount(member.ravel(), share.ravel(), patches)
    parts = put(member, "i"), put(share, "f"), links, put(held / held.mean(), "f"), hang_together(links, put(mass, "f")), put(np.linalg.norm(place[:, None] - place, axis=2), "f")
    y = put(rng.normal(size=(n, 2)) * [3, 9], "f")
    direct = Direct(n, device.place, PatchBalance(*parts))
    mesh = CauchyRepulsion2D(n, device.place, 256, PatchBalance(*parts))
    for _ in range(12):
        (a, z), (b, total) = direct(y, count=True), mesh(y, count=True)
        a, b = a.cpu().numpy(), b.cpu().numpy()
        assert np.linalg.norm(a - b) < 2e-3 * np.linalg.norm(a)
        assert np.isclose(float(z.item()), float(total.item()), rtol=1e-4)
    np.testing.assert_allclose(direct.held.cpu().numpy(), mesh.held.cpu().numpy(), atol=3e-3)                 # what a mesh cannot resolve matters to rows that hold next to nothing
    np.testing.assert_allclose(direct.balance.log_a.cpu().numpy(), mesh.balance.log_a.cpu().numpy(), atol=1e-3)
    np.testing.assert_allclose(direct.balance.weight.cpu().numpy(), mesh.balance.weight.cpu().numpy(), rtol=1e-2)
    assert np.std(np.log(mesh.balance.weight.cpu().numpy())) > 0.02


def test_reference_pending_event_and_post_del_trim(device):
    """Reference records a stream event before host read, and deleting the last tensor trims VMM backing."""
    import gc
    from meridian._native import api, runtime
    from meridian._native.reference import Reference

    rng = np.random.default_rng(29)
    x_np = rng.normal(size=(4096, 64)).astype("f")
    with runtime.execute(device):
        x_dev = api.as_tensor(x_np, device=device.place)
        ref = Reference(x_dev)
        assert ref._ready is not None
        got = ref.buffer
        assert ref._ready is None
        np.testing.assert_array_equal(got, x_np)
        del x_dev, ref
    gc.collect()
    assert device.live == 0 and device.depth == 0 and device.pins == 0
    if device.region is not None:
        assert device.region.backed == 0


def test_capture_failure_ends_capture_and_falls_back(device):
    """A failure inside CUDA stream capture must cleanly end capture without poisoning the stream."""
    from meridian._native import api, graph as _graph, runtime

    def broken_record():
        raise _graph._NotStatic("simulated capture failure")

    with runtime.execute(device):
        res = _graph._capture(device, None, broken_record)
        assert res is None
        a = api.arange(16, device=device.place, dtype=api.float32)
        assert float(a.sum().item()) == 120.0
