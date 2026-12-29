"""The CPU twins of the CUDA kernels behind fits over every row, on the inputs of a real fit."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from meridian import MERIDIAN


def _has_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    from meridian._opt_cuda import _get_driver
    return _get_driver() is not None


def _groups(n, d=12, k=8, seed=0):
    rng = np.random.default_rng(seed)
    return (4 * rng.standard_normal((k, d))[rng.integers(0, k, n)] + rng.standard_normal((n, d))).astype(np.float32)


# Which of its arguments a kernel writes to. The order in which rows enter a cell or a list, and equal distances, may differ.
# Kernels sharing identical CPU/CUDA signatures; redesigned CUDA operators (two-grid C5 repulsion,
# 4-byte packed targets, compressed edges, warp-reduced projections, and ticket-screened search) are
# verified directly against fp64 mathematical references in tests/test_full_row_operators.py.
WRITES = {
    b"far_on_all": (2, 3, 4), b"all_on_far": (3, 4, 5), b"balance": (5,), b"step": (0, 1, 2), b"flatten": (0,),
    b"order_curve": (2,),
    b"shared_neighbours": (2,), b"symmetrise": (2, 3),
}


@pytest.mark.skipif(not _has_cuda(), reason="needs a CUDA device and cuda-bindings")
@pytest.mark.parametrize("grid", [None, 512])
def test_every_kernel_agrees_with_its_twin(grid, monkeypatch):
    import meridian._opt_cuda as O
    from meridian import _allrows, _far_links, _graph_cuda, _moves, _repulsion_cuda, _targets_cuda
    from meridian._kernels_cpu import run
    real, seen, worst = O._launch_ex, {}, {}

    def both(source, name, tensors, scalars, *a, **k):
        n = seen[name] = seen.get(name, 0) + 1
        check = name in WRITES and (n <= 3 or n % 97 == 0)
        host = [None if t is None else t.cpu().clone() for t in tensors] if check else None
        ok = real(source, name, tensors, scalars, *a, **k)
        if check:
            assert run(name, host, scalars), name
            for w in WRITES[name]:
                if tensors[w] is None:
                    continue
                x, y = tensors[w].cpu().double(), host[w].double()
                same = torch.isfinite(x)
                assert torch.equal(same, torch.isfinite(y)), name
                error = float((x[same] - y[same]).norm() / x[same].norm().clamp_min(1e-30))
                worst[name, w] = max(worst.get((name, w), 0.0), error)
        return ok
    for module in (O, _allrows, _far_links, _graph_cuda, _moves, _repulsion_cuda, _targets_cuda):
        monkeypatch.setattr(module, "_launch_ex", both)
    X = _groups(4000)
    X[:3] *= 300.0                                                                        # far rows
    MERIDIAN(device="cuda", seed=0, grid_size=grid).fit(X)
    if b"step" not in seen:
        # Planar CUDA fits replay step via _native.epochs; still verify b"step" against its CPU twin directly.
        rng_s = torch.Generator(device="cuda").manual_seed(7)
        ns = 512
        Y_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        vel_s = torch.randn((ns, 2), device="cuda", generator=rng_s) * 0.1
        gains_s = torch.ones((ns, 2), device="cuda")
        rep_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        near_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        nm_s = torch.ones(ns, device="cuda") * 2.0
        far_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        fm_s = torch.ones(ns, device="cuda") * 1.5
        ord_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        slow_s = torch.randn((ns, 2), device="cuda", generator=rng_s)
        both(_allrows._SRC, b"step", (Y_s, vel_s, gains_s, rep_s, near_s, nm_s, far_s, fm_s, ord_s, slow_s),
             (ns, 0.8, 0.2, 0.3, 0.1, 6.0, 40.0, 0.8, 1.02, 0.01, -0.02), (ns + 255) // 256, 256, fast_math=True)
    assert {b"balance", b"step", b"patch_pull", b"order_curve", b"link_change", b"attract_far"} <= set(seen)
    assert grid is None or {b"spread", b"compact", b"gather_value", b"trials"} <= set(seen)
    print(sorted((round(v, 9), k) for k, v in worst.items())[-8:])
    assert max(worst.values()) < 1e-3, sorted((v, k) for k, v in worst.items())[-5:]


@pytest.mark.skipif(not _has_cuda(), reason="needs a CUDA device and cuda-bindings")
def test_both_devices_give_maps_of_equal_quality():
    from scipy.spatial import cKDTree
    X = _groups(5000)
    near = cKDTree(X).query(X, k=16)[1][:, 1:]
    recall = {}
    for device in ("cpu", "cuda"):
        m = MERIDIAN(device=device, seed=0).fit(X)
        assert m.fit_route_ == {"rows": "all", "reason": None}
        on_map = cKDTree(m.embedding_).query(m.embedding_, k=16)[1][:, 1:]
        recall[device] = float((near[:, :, None] == on_map[:, None]).any(2).mean())
    assert abs(recall["cpu"] - recall["cuda"]) < 0.02


def test_a_fit_on_the_cpu_repeats_exactly_and_for_any_number_of_threads():
    import numba
    X = _groups(1500)
    a = MERIDIAN(device="cpu", seed=0).fit_transform(X)
    assert np.array_equal(a, MERIDIAN(device="cpu", seed=0).fit_transform(X))
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        b = MERIDIAN(device="cpu", seed=0).fit_transform(X)
    finally:
        numba.set_num_threads(threads)
    assert np.array_equal(a, b)


def test_fits_call_every_kernel_with_the_types_that_it_declares(monkeypatch):
    """Exercise the JIT explicitly, even with the optional CPU extension installed."""
    from meridian import _host
    from meridian._kernels_cpu import _needed
    from meridian._repulsion_cuda import CauchyRepulsion2D
    monkeypatch.setattr(_host, "_accelerator", None)
    rng = np.random.default_rng(0)
    t = 1.5 * np.pi * (1 + 2 * rng.random(2000))
    far = _groups(5000)
    far[0] = 1000.0
    for X in (_groups(30, d=3), _groups(1500), far, np.c_[t * np.cos(t), 21 * rng.random(2000), t * np.sin(t)].astype(np.float32)):
        MERIDIAN(device="cpu", seed=0).fit(X)
    Y = MERIDIAN(device="cpu", seed=0, grid_size=512).fit_transform(far)
    Y[0] = 1e5                                                                               # no fit leaves a row that far out
    CauchyRepulsion2D(len(Y), torch.device("cpu"), grid_size=512)(torch.as_tensor(Y))
    used = {name: (kernel.signatures, kinds) for name, (kernel, kinds) in _needed().items() if kernel.signatures and kernel.py_func.__module__.endswith("_kernels_cpu")}
    assert {"spread", "near_pairs", "potential_at", "finish", "balance", "step", "team_mates", "attract_far", "link_change", "far_on_all"} <= set(used)
    assert all(signatures == [kinds] for signatures, kinds in used.values()), {k: v for k, v in used.items() if v[0] != [v[1]]}


AHEAD = """
import os, sys, meridian._kernels_cpu as K
every = K._needed()
few = {name: every[name] for name in ("flatten", "sort_cells", "bary_mom_fin", "symmetrise")}
K._needed = lambda: few
sys.executable = sys.argv[1]
busy = os.path.join(few["flatten"][0].stats.cache_path, "meridian.compiling")
if sys.argv[3] == "busy":
    os.makedirs(os.path.dirname(busy), exist_ok=True)
    open(busy, "w").close()
K.compile_ahead(float(sys.argv[2]))
assert os.path.exists(busy) == (sys.argv[3] == "busy")
for kernel, kinds in few.values():
    kernel.compile(kinds)
print("from disk:", sum(bool(kernel.stats.cache_hits) for kernel, _ in few.values()), "compiled here:", sum(bool(kernel.stats.cache_misses) for kernel, _ in few.values()))
"""


@pytest.mark.parametrize("python, memory, others, elsewhere", [(sys.executable, "inf", "", 3), (sys.executable, "1.9e9", "", 0), (sys.executable, "inf", "busy", 0), ("/nowhere/python", "inf", "", 0), ("/bin/sh", "inf", "", 0)])
def test_other_processes_compile_the_kernels_before_the_first_fit(python, memory, others, elsewhere, tmp_path):
    """The shortest kernel tells whether that was done before. Without the memory for two processes, while another process sees to it, or where no
    Python can be started, all kernels are compiled where they are called."""
    import meridian
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path), "NUMBA_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(Path(meridian.__file__).parents[1])}
    done = subprocess.run([sys.executable, "-c", AHEAD, python, memory, others], capture_output=True, text=True, env=env, timeout=600)
    assert done.stdout.strip() == f"from disk: {elsewhere} compiled here: {4 - elsewhere}", done.stdout + done.stderr[-2000:]
