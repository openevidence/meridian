"""The CPU twins of the CUDA kernels behind fits over every row, on the inputs of a real fit."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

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
WRITES = {
    b"attract": (6,), b"attract_far": (7, 8), b"spread": (4,), b"gather": (4, 5), b"gather_value": (4,), b"near_pairs": (4, 5, 6, 8, 9), b"potential_at": (6,), b"far_on_all": (2, 3, 4, 6, 7),
    b"all_on_far": (3, 4, 5, 7, 8), b"finish": (1, 2, 3, 6, 9), b"balance": (5,), b"step": (0, 1, 2), b"flatten": (0,), b"link_change": (16,), b"own_part": (4,), b"patch_pull": (12, 13), b"component_sums": (2,),
    b"regress": (2,), b"patch_change": (14,), b"bary_mom_smem": (3,), b"bary_mom_fin": (2, 3), b"bary_reduce_smem": (3,), b"bary_spread_nd": (3,), b"patch_stats_2d": (3,), b"patch_grad_2d": (5,),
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
    assert {b"near_pairs", b"finish", b"balance", b"step", b"patch_pull", b"regress", b"link_change", b"own_part", b"attract_far", b"potential_at"} <= set(seen)
    assert grid is None or {b"spread", b"gather", b"gather_value"} <= set(seen)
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


def test_fits_call_every_kernel_with_the_types_that_it_declares():
    """Otherwise it is compiled twice, the second time not ahead of the first fit."""
    from meridian._kernels_cpu import _needed
    rng = np.random.default_rng(0)
    t = 1.5 * np.pi * (1 + 2 * rng.random(2000))
    far = _groups(5000)
    far[0] = 1000.0
    for X in (_groups(30, d=3), _groups(1500), far, np.c_[t * np.cos(t), 21 * rng.random(2000), t * np.sin(t)].astype(np.float32)):
        MERIDIAN(device="cpu", seed=0).fit(X)
    MERIDIAN(device="cpu", seed=0, grid_size=512).fit(far)
    used = {name: (kernel.signatures, kinds) for name, (kernel, kinds) in _needed().items() if kernel.signatures and kernel.py_func.__module__.endswith("_kernels_cpu")}
    assert {"spread", "near_pairs", "potential_at", "finish", "balance", "step", "team_mates", "attract_far", "link_change", "far_on_all"} <= set(used)
    assert all(signatures == [kinds] for signatures, kinds in used.values()), {k: v for k, v in used.items() if v[0] != [v[1]]}


AHEAD = """
import os, sys, meridian._kernels_cpu as K
every = K._needed()
few = {name: every[name] for name in ("regress", "flatten", "symmetrise", "sort_cells")}
K._needed = lambda: few
sys.executable = sys.argv[1]
busy = os.path.join(few["regress"][0].stats.cache_path, "meridian.compiling")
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
