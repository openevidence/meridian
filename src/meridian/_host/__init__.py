"""Optional ahead-of-time host arithmetic. No device or statistical policy."""
from __future__ import annotations

import contextlib
import os
import sys
import threading

import numpy as np

if "GOMP_SPINCOUNT" not in os.environ and "OMP_WAIT_POLICY" not in os.environ:
    os.environ["GOMP_SPINCOUNT"] = "0"

try:
    from . import _accelerator
except ImportError:
    _accelerator = None

_THREAD_STATE = threading.local()


def available():
    return _accelerator is not None


def _available_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def _env_threads() -> int | None:
    for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "").split(",")[0].strip()
        if value.isdecimal() and int(value) > 0:
            return int(value)
    return None


def resolve_threads(n_jobs: int | None, n_rows: int | None = None) -> int:
    """Resolve effective CPU worker count for explicit ``n_jobs`` or bounded work-scaled default."""
    avail = _available_cpus()
    if n_jobs is not None:
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
            raise ValueError(f"n_jobs must be None, -1, or a positive integer, got {n_jobs!r}")
        nj = int(n_jobs)
        if nj == -1:
            return avail
        if nj < 1:
            raise ValueError(f"n_jobs must be None, -1, or >= 1, got {nj}")
        return min(nj, avail)
    env_t = _env_threads()
    if env_t is not None:
        return min(env_t, avail)
    pool = sys.modules.get("numba")
    if pool is not None and hasattr(pool, "get_num_threads"):
        avail = min(avail, int(pool.get_num_threads()))
    if n_rows is not None and int(n_rows) > 0:
        return max(1, min(avail, (int(n_rows) + 1023) // 1024))
    return avail


def sync_numba_threads() -> int | None:
    """Apply the active ``use_threads`` override to Numba if already imported.

    Returns the previous Numba thread count if changed, else ``None``.
    """
    target = getattr(_THREAD_STATE, "threads", None)
    if target is None:
        return None
    nb = sys.modules.get("numba")
    if nb is None or not (hasattr(nb, "get_num_threads") and hasattr(nb, "set_num_threads")):
        return None
    try:
        prev_nb = int(nb.get_num_threads())
        max_nb = int(getattr(getattr(nb, "config", None), "NUMBA_NUM_THREADS", prev_nb))
        capped = max(1, min(int(target), max_nb))
        if prev_nb != capped:
            nb.set_num_threads(capped)
        return prev_nb
    except Exception:
        return None


@contextlib.contextmanager
def use_threads(n_jobs: int | None, n_rows: int | None = None):
    """Temporarily scope both compiled OpenMP and Numba thread pools to ``n_jobs``."""
    prev = getattr(_THREAD_STATE, "threads", None)
    target = resolve_threads(n_jobs, n_rows=n_rows)
    _THREAD_STATE.threads = target
    nb = sys.modules.get("numba")
    if nb is None and not available():
        with contextlib.suppress(ImportError):
            import numba as nb
    prev_nb = None
    nb_was_loaded = nb is not None
    if nb is not None and hasattr(nb, "get_num_threads") and hasattr(nb, "set_num_threads"):
        try:
            prev_nb = int(nb.get_num_threads())
            max_nb = int(getattr(getattr(nb, "config", None), "NUMBA_NUM_THREADS", prev_nb))
            nb.set_num_threads(max(1, min(target, max_nb)))
        except Exception:
            prev_nb = None
    try:
        yield target
    finally:
        _THREAD_STATE.threads = prev
        nb_after = sys.modules.get("numba")
        if prev_nb is not None and nb_after is not None:
            with contextlib.suppress(Exception):
                nb_after.set_num_threads(prev_nb)
        elif not nb_was_loaded and nb_after is not None and hasattr(nb_after, "set_num_threads"):
            # Numba was lazily imported inside a compiled precomputed/3-D call: restore its default cap
            with contextlib.suppress(Exception):
                if prev is not None:
                    max_nb = int(getattr(getattr(nb_after, "config", None), "NUMBA_NUM_THREADS", prev))
                    nb_after.set_num_threads(max(1, min(int(prev), max_nb)))
                else:
                    default_nb = int(getattr(getattr(nb_after, "config", None), "NUMBA_NUM_THREADS", 1))
                    nb_after.set_num_threads(max(1, default_nb))


def workers():
    override = getattr(_THREAD_STATE, "threads", None)
    if override is not None:
        return int(override)
    pool = sys.modules.get("numba")
    if pool is not None and hasattr(pool, "get_num_threads"):
        return pool.get_num_threads()
    env_t = _env_threads()
    if env_t is not None:
        return env_t
    return _available_cpus()


def invoke(name, arrays, scalars=(), threads=None):
    if not available():
        return False
    return _accelerator.run(name, tuple(arrays), tuple(scalars), threads if threads is not None else workers())


def run(name, tensors, scalars):
    if not available():
        return False
    arrays = tuple(t.numpy() if t is not None else None for t in tensors)
    numbers = tuple(getattr(s, "value", s) for s in scalars)
    return invoke(name.decode() if isinstance(name, bytes) else name, arrays, numbers)
