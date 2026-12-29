"""Full-row fits beyond the in-memory graph estimate, including error paths."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from meridian import MERIDIAN


def _available():
    if not torch.cuda.is_available():
        return False
    from meridian._opt_cuda import _get_driver
    return _get_driver() is not None and torch.cuda.get_device_capability()[0] >= 8


pytestmark = pytest.mark.skipif(not _available(), reason="requires Ampere or newer and cuda-bindings")


@pytest.mark.parametrize("cause", ["estimate", "late allocation"])
def test_all_rows_beyond_resident_graph(monkeypatch, tmp_path, cause):
    import meridian.meridian as core
    import meridian._allrows as resident

    # No averaged placement for duplicate or non-landmark rows, even on
    # a retry on a non-default CUDA stream.
    X = np.random.default_rng(55).normal(size=(3457, 13)).astype(np.float32)
    X[11::13] = X[1]
    X0 = X.copy()
    fit = MERIDIAN(device="cuda", atlas_size=401, n_epochs=42, seed=9)
    solve = resident.optimize_all_rows
    history = []

    def capture(Y, graph, links, **kwargs):
        staged = hasattr(graph, "blocks")
        history.append(staged)
        if not staged:
            raise torch.cuda.OutOfMemoryError("test in-memory graph allocation")
        assert len(Y) == len(np.unique(X, axis=0))
        return solve(Y, graph, links, **kwargs)

    monkeypatch.setattr(resident, "optimize_all_rows", capture)
    if cause == "estimate":
        monkeypatch.setattr(core, "_all_rows_memory", lambda *args, **kwargs: 1 << 60)
    path = tmp_path / "model"
    with torch.cuda.stream(torch.cuda.Stream()):
        Y = fit.fit_transform(X)
        assert fit.fit_route_ == {"rows": "all", "reason": None, "streamed": True}
        assert history == ([True] if cause == "estimate" else [False, True])
        assert np.isfinite(Y).all() and Y.shape == (len(X), 2)
        assert np.all(Y[11::13] == Y[1])
        assert np.array_equal(X, X0)
        fit.save(path)
        assert np.array_equal(MERIDIAN.load(path).transform(X), Y)


def test_half_exact_curved_sheet_with_isolates():
    rng = np.random.default_rng(17)
    n = 10_000
    t = 1.5 * np.pi * (1. + 2. * rng.random(n))
    sheet = np.c_[t*np.cos(t), 21*rng.random(n), t*np.sin(t)]
    isolated = rng.uniform(-12., 12., (32, 3))
    X = np.vstack([sheet, isolated]).astype(np.float16)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=256, n_epochs=42, n_macro=128).fit(X)
    assert m.fit_route_["rows"] == "all" and m.alpha_geo_ > 0
    assert m._n_ref == len(np.unique(X, axis=0)) and np.isfinite(m.embedding_).all()


def test_screen_rejects_overwide_shell():
    from meridian._graph_cuda import MAX_SHELL
    from meridian._screen import fit_knn
    X = torch.randn((MAX_SHELL+200, 12), device="cuda")
    with pytest.raises(ValueError, match="neighbours"):
        fit_knn(X, MAX_SHELL+1, seed=0)


def test_split_allocator_holes_are_not_free_memory(monkeypatch):
    from meridian._stream import possible
    # CUDA may retain unreleasable memory in partially used slabs.
    # A low raw limit must not turn into optimising an unfit map.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (0, 1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 1 << 27)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 1 << 20)
    assert not possible(100_000, 50, torch.device("cuda:0"), None)


@pytest.mark.parametrize("step", [63, 256, 337])
def test_paged_targets_cross_partial_and_empty_blocks(step):
    from meridian._stream import Transfer
    from meridian._target_builder import pass_over

    dev = torch.device("cuda")
    n, width, bins = 971, 5, 8
    row = torch.zeros(n, device=dev, dtype=torch.int32)
    row[256:512] = -1
    patch = torch.zeros(width, device=dev, dtype=torch.int32)
    # Two interleaved 4-byte words per row, except on the empty block.
    base = torch.tensor([0, 2048, 2048, 4096], device=dev)
    slot = torch.arange(width, device=dev)
    x = torch.arange(n * width, device=dev).float().view(n, width) % 256
    lo = torch.zeros(1, device=dev)
    one = torch.ones_like(lo)
    mass = torch.ones(bins, device=dev)

    def compute(out):
        pass_over(lambda start: (x[start:start+step], 0.), step, row, patch,
                  torch.ones(width, device=dev), bins, 2., 3,
                  bounds=(lo, one), table=(mass, mass, one, one, lo),
                  layout=(lo, one/16., slot, base, out))

    with Transfer(dev) as pages:
        RAM = pages.host((6144,), torch.uint8)
        compute(RAM)
        direct = torch.zeros(len(RAM), device=dev, dtype=torch.uint8)
        compute(direct)
        expected = direct.cpu()
        assert expected.count_nonzero() and torch.equal(expected, RAM.host)
        ordered = expected.view(3, 2, 256, 4).transpose(1, 2).reshape(-1, 8)
        assert torch.equal(ordered[:715, :width], torch.cat((x[:256], x[512:])).cpu().sqrt().mul(16).round().clamp_max(255).byte())
        assert not ordered[715:].count_nonzero() and not ordered[:, width:].count_nonzero()


@pytest.mark.parametrize('failure', ['out of memory', 'CUFFT_ALLOC_FAILED', 'invalid launch'])
def test_forward_copy_is_optional(failure):
    from types import SimpleNamespace
    from meridian._stream import Transfer

    dev = torch.device('cuda', torch.cuda.current_device())
    n = 525
    Y = torch.arange(2*n, dtype=torch.float32, device=dev).view(n, 2)
    expected = Y.clone()
    calls = []

    def step(y, graph, links, *, grid_size):
        assert torch.equal(y, expected)
        calls.append([t.copy is not None for t in (graph.idx, links.to)])
        if len(calls) == 1:
            y.fill_(torch.nan)
            raise RuntimeError(failure)
        return y

    with torch.cuda.stream(torch.cuda.Stream(device=dev)), Transfer(dev) as pool:
        graph = SimpleNamespace(idx=pool.save(Y.int()))
        links = SimpleNamespace(levels=1, to=pool.save(Y.int()))
        run = pool.solve(step)
        args = dict(grid_size=None)
        if failure == 'invalid launch':
            with pytest.raises(RuntimeError, match=failure):
                run(Y, graph, links, **args)
            assert calls == [[True, True]]
        else:
            assert torch.equal(run(Y, graph, links, **args), expected)
            assert calls == [[True, True], [False, False]]
        assert graph.idx.copy is links.to.copy is None


@pytest.mark.parametrize('destination', ['mapped', 'device', 'evict'])
def test_stable_stripe_transpose(monkeypatch, destination):
    from meridian._stream import Transfer, _transpose

    dev = torch.device('cuda', torch.cuda.current_device())
    n, k, stride = 1063, 10, 2
    rng = np.random.default_rng(33)
    to = rng.integers(0, n - 10, size=(n, k), dtype=np.int32)
    to[:, 1::3] = 13  # one target wider than the DMA slot
    order = to.ravel().argsort(kind='stable')
    original = torch.empty
    evicted = []

    def allocate(*args, **kwargs):
        if destination == 'evict' and args == (to.size,) and kwargs.get('dtype') == torch.uint8:
            evicted.append(1)
            raise torch.cuda.OutOfMemoryError('test scatter scratch')
        return original(*args, **kwargs)

    with torch.cuda.stream(torch.cuda.Stream(device=dev)), Transfer(dev, capacity=4096) as pool:
        targets = pool.save(torch.from_numpy(to))
        if destination == 'mapped':
            monkeypatch.setattr(pool, 'available', lambda: 0)
        monkeypatch.setattr(torch, 'empty', allocate)
        ptr, src, level = _transpose(pool, targets, stride=stride)
        pool.join()
        assert evicted == ([1] if destination == 'evict' else [])
        assert np.array_equal(ptr.cpu().numpy(), np.r_[0, np.bincount(to.ravel(), minlength=n).cumsum()])
        assert np.array_equal(src.host.numpy(), order//k)
        assert np.array_equal(level.host.numpy(), order%k//stride)


@pytest.mark.parametrize("separation", [25., 165., 320.])
def test_only_crowded_cloud_raises_mesh_capacity(monkeypatch, separation):
    from meridian import _repulsion_cuda as rep

    # Same aggregate moments as a dense, separated pair of clouds.
    # The initial grid would require many billions of direct pairs.
    monkeypatch.setattr(rep, '_MAX_MESH', 64)
    n = 81920
    dev = torch.device('cuda')
    force = rep.CauchyRepulsion2D(n, dev, grid_size=64)
    Y = torch.zeros((n, 2), device=dev)
    Y[n // 2:] = separation
    z = n * ((n // 2 - 1) + (n // 2) / (1 + 2 * separation**2))
    assert force.meshes == (64, 64)
    for trial in (True, False, True):
        g, total = force(Y, count=True, keep=trial)
        assert force.G > 64 and force.meshes == (64, force.G)
        assert torch.isfinite(g).all() and abs(total / z - 1.0) < .002
        force.release()


@pytest.mark.parametrize('rows, limit, block', [(64, 1, 1), (711, 8, 19), (8707, 65, 1024), (2**18+17, 4096, 4095)])
def test_exact_tail_box_ranks(rows, limit, block):
    from meridian import _repulsion_cuda as rep

    # Odd, non-contiguous rows and crossing ties, including one signed
    # zero. A boundary rank is a value, never an arbitrary row index.
    rng = np.random.default_rng(23)
    raw = rng.normal(size=(rows, 5)).astype('f4')
    raw[:, 0] = np.rint(raw[:, 0])
    raw[::7, 0] = -0.0
    raw[::11, 2] += 1024.0
    Y = torch.from_numpy(raw).cuda()[:, :4:2]
    low, high = rep._box_tails(Y, limit, block)
    full = np.sort(raw[:, :4:2], axis=0)
    np.testing.assert_array_equal(low, full[:limit+1])
    np.testing.assert_array_equal(high, full[::-1][:limit+1])


@pytest.mark.parametrize('site', ['prepare', 'stream_affinities', 'close_graph'])
def test_preflight_copies_are_optional(monkeypatch, site):
    import sys
    import meridian.meridian as core
    from meridian._stream import Table, Transfer

    # The estimate itself may be sound, but an allocation after checking
    # can still fail. Keep refusing this *copy*, not the underlying table.
    original = Table.__getitem__
    registration = Transfer.__enter__
    failures, pools = [], []

    def fail_copy(t, key):
        if isinstance(key, slice) and key == slice(None) and sys._getframe(1).f_code.co_name == site:
            failures.append(t.shape)
            raise torch.cuda.OutOfMemoryError('optional copy unavailable')
        return original(t, key)

    def enter(pool):
        pools.append(pool)
        return registration(pool)

    monkeypatch.setattr(core, '_all_rows_memory', lambda *a, **k: 1 << 60)
    monkeypatch.setattr(Table, '__getitem__', fail_copy)
    monkeypatch.setattr(Transfer, '__enter__', enter)
    X = np.random.default_rng(132).normal(size=(5729, 13)).astype('f4')
    X[21:125] = X[0]
    saved = X.copy()
    m = MERIDIAN(device='cuda', atlas_size=512, n_epochs=60, seed=12)
    with torch.cuda.stream(torch.cuda.Stream()):
        Y = m.fit_transform(X)
        assert len(failures) == 1 and m.fit_route_ == {'rows': 'all', 'reason': None, 'streamed': True}
        assert m._n_ref == len(np.unique(X, axis=0))
        assert np.array_equal(m.transform(X), Y)
    assert np.isfinite(Y).all() and np.array_equal(X, saved)
    assert pools and all(not p.live and not p.reserved and not p.slots for p in pools)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_streamed_patch_targets_trials_matches_change():
    """Verify PatchTargets.trials() matches PatchTargets.change() identically."""
    from meridian._bodies import hang_together, links_between
    from meridian._stream import Rows, Transfer
    from meridian._targets_cuda import PatchTargets
    from meridian.meridian import build_soft_barycenter_weights, density_tempered_seeding

    dev = torch.device("cuda")
    rng = np.random.default_rng(7)
    X_np = rng.standard_normal((1200, 16)).astype(np.float32)
    X_gpu = torch.as_tensor(X_np, device=dev)
    mc, _, _ = density_tempered_seeding(X_gpu, n_landmarks=32, alpha=0.5, seed=0, n_lloyd=2)
    lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_gpu, mc, k_soft=4)
    together = hang_together(links_between(torch.ones((32, 32), device=dev), len(X_gpu)), lm_mass)
    Y = torch.randn((len(X_gpu), 2), device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    Z = torch.randn((32, 2), device=dev, generator=torch.Generator(device=dev).manual_seed(2))
    var = torch.rand(32, device=dev, generator=torch.Generator(device=dev).manual_seed(3)) + 0.1
    out = torch.zeros_like(Y)

    with Transfer(dev) as pool:
        X_rows = Rows(pool, X_gpu.shape)
        X_rows[:] = X_gpu
        pt = PatchTargets(X_rows, lm_idx, B_vals, 32, 0.25, together)
        pt(Y, Z, var, out)

        row = torch.arange(0, 400, 2, device=dev, dtype=torch.int32)
        own = torch.arange(len(row), device=dev, dtype=torch.long) % 5
        steps = torch.randn((4, 5, 2), device=dev, generator=torch.Generator(device=dev).manual_seed(4))
        A = Y[row.long()].contiguous()
        tr = pt.trials(A, steps, own, row, Z, var)
        for t in range(4):
            B = (A + steps[t][own]).contiguous()
            ref = pt.change(A, B, row, Z, var)
            assert torch.allclose(tr[t], ref, atol=1e-5, rtol=1e-5), f"Mismatch at t={t}: max={float((tr[t] - ref).abs().max())}"


def test_possible_rejects_insufficient_main_memory_with_main_memory_reason():
    """Verify possible() checks main memory before streaming and reports 'main memory' cleanly."""
    from unittest import mock
    from meridian._stream import host_memory_need, possible, possible_reason

    need = host_memory_need(17_772_221, 50, k_local=15)
    assert need > 25 * 2**30
    with mock.patch("meridian._screen.supported", return_value=True),          mock.patch("torch.cuda.mem_get_info", return_value=(20 * 2**30, 24 * 2**30)):
        ok, reason = possible_reason(17_772_221, 50, torch.device("cuda"), None, k_local=15, main_memory=14 * 2**30)
        assert not ok and reason is not None and "main memory" in reason


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_streamed_refused_host_allocations_fall_back_cleanly():
    """Verify mmap ENOMEM and cuMemHostRegister errors fall back cleanly to landmarks/direct without raising or leaking."""
    import errno
    from unittest import mock
    from meridian import MERIDIAN

    rng = np.random.default_rng(11)
    X = rng.standard_normal((600, 16)).astype(np.float32)

    for fail_at in (1, 3):
        calls = {"n": 0}
        real_mmap = __import__("mmap").mmap
        def _boom(*a, **kw):
            calls["n"] += 1
            if calls["n"] == fail_at:
                raise OSError(errno.ENOMEM, "Cannot allocate memory")
            return real_mmap(*a, **kw)
        with mock.patch("meridian.meridian._all_rows_memory", return_value=1 << 50),              mock.patch("meridian._stream.mmap.mmap", side_effect=_boom):
            m = MERIDIAN(device="cuda", seed=0, n_epochs=50, atlas_size=300)
            Y = m.fit_transform(X)
            assert Y.shape == (600, 2) and np.isfinite(Y).all()
            assert m.fit_route_["rows"] == "landmarks"
            assert "main memory" in str(m.fit_route_["reason"]).lower()

    with mock.patch("meridian.meridian._all_rows_memory", return_value=1 << 50), \
         mock.patch("cuda.bindings.driver.cuMemHostRegister", return_value=(304,)), \
         mock.patch("meridian._native.ffi.cuMemHostRegister", return_value=(304,)):
        m = MERIDIAN(device="cuda", seed=0, n_epochs=50, atlas_size=300)
        Y = m.fit_transform(X)
        assert Y.shape == (600, 2) and np.isfinite(Y).all()
        assert m.fit_route_["rows"] == "landmarks"
        assert "main memory" in str(m.fit_route_["reason"]).lower()


def test_free_memory_reads_nested_cgroup_subpath(tmp_path):
    """Verify free_memory() respects nested /proc/self/cgroup v1 and v2 memory limits."""
    from meridian.meridian import free_memory

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 500000000 kB\n")
    cg_v1 = tmp_path / "cg1"
    sub_v1 = cg_v1 / "ta-container123"
    sub_v1.mkdir(parents=True)
    (sub_v1 / "memory.limit_in_bytes").write_text(str(16 * 2**30))
    (sub_v1 / "memory.usage_in_bytes").write_text(str(4 * 2**30))
    (sub_v1 / "memory.stat").write_text("inactive_file 0\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("6:memory:/ta-container123\n")

    avail = free_memory(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(tmp_path / "no_v2"),
        cgroup_v1_dir=str(cg_v1),
        proc_cgroup_path=str(proc_cg),
    )
    assert abs(avail - 12 * 2**30) < 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_streamed_joint_partial_fit_keeps_all_rows():
    """Forced streamed joint partial_fit(freeze_reference=False) keeps all rows and marks fit_route_['streamed']."""
    import warnings
    from unittest import mock
    from meridian import MERIDIAN

    rng = np.random.default_rng(29)
    X0 = rng.standard_normal((500, 16)).astype(np.float32)
    X0[10] = X0[0]  # include duplicate row to exercise distinct_rows on streamed Rows
    X1 = rng.standard_normal((150, 16)).astype(np.float32)
    m = MERIDIAN(device="cuda", seed=0, n_epochs=40).fit(X0)
    assert m.fit_route_["rows"] == "all"

    with mock.patch("meridian.meridian._all_rows_memory", return_value=1 << 50), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.partial_fit(X1, freeze_reference=False, n_update_epochs=30)

    assert m.embedding_.shape == (650, 2) and np.isfinite(m.embedding_).all()
    assert m.fit_route_["rows"] == "all"
    assert m.fit_route_.get("streamed") is True
    assert any("streaming host-backed tables" in str(w.message) for w in caught)


def test_blocks_releases_closure_reference_cycle():
    """Deleting a Blocks plan releases it immediately without cyclic GC (guards plan = None)."""
    import gc
    import weakref
    from meridian._stream import Blocks

    class _FakePool:
        capacity = 1024

    class _FakeTable:
        def __init__(self, width):
            self.width = width
        def __len__(self):
            return 64

    ptr = torch.arange(0, 65, dtype=torch.int64)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        blk = Blocks(_FakePool(), (_FakeTable(4),), ptr, (_FakeTable(4),))
        ref = weakref.ref(blk)
        del blk
        assert ref() is None, "Blocks kept a self-referential closure cycle after __init__"
    finally:
        if was_enabled:
            gc.enable()


def test_free_memory_reads_nested_cgroup_v2_subpath(tmp_path):
    """Verify free_memory() respects nested /proc/self/cgroup v2 memory limits."""
    from meridian.meridian import free_memory

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 500000000 kB\n")
    cg_v2 = tmp_path / "cg2"
    sub_v2 = cg_v2 / "user.slice" / "job123"
    sub_v2.mkdir(parents=True)
    (sub_v2 / "memory.max").write_text(str(20 * 2**30))
    (sub_v2 / "memory.current").write_text(str(6 * 2**30))
    (sub_v2 / "memory.stat").write_text("inactive_file 1073741824\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/user.slice/job123\n")

    avail = free_memory(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(cg_v2),
        cgroup_v1_dir=str(tmp_path / "no_v1"),
        proc_cgroup_path=str(proc_cg),
    )
    assert abs(avail - 15 * 2**30) < 1024


def test_host_memory_need_covers_all_patch_target_levels():
    """host_memory_need accounts for all _MAX_BLEND_DEPTHS patch-target tables and rejects 36 GiB on 17.77M."""
    from unittest import mock
    from meridian._stream import host_memory_need, possible_reason

    need = host_memory_need(17_772_221, 50, k_local=15)
    assert need > 50 * 2**30
    with mock.patch("meridian._screen.supported", return_value=True), \
         mock.patch("torch.cuda.mem_get_info", return_value=(20 * 2**30, 24 * 2**30)):
        ok36, reason36 = possible_reason(17_772_221, 50, torch.device("cuda"), None, k_local=15, main_memory=36 * 2**30)
        assert not ok36 and reason36 is not None and "main memory" in reason36
        ok64, reason64 = possible_reason(17_772_221, 50, torch.device("cuda"), None, k_local=15, main_memory=60 * 2**30)
        assert ok64 and reason64 is None
