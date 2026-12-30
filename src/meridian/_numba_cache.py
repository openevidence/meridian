"""Read-only HPC & concurrent-Slurm-safe Numba JIT caching helper."""
from __future__ import annotations

import functools
import os
import sys
import tempfile

from numba import njit as _raw_njit

# If Numba is lazily imported while a compiled fit/transform is inside _host.use_threads(),
# apply that thread cap immediately so precomputed/3-D Numba kernels obey n_jobs on call #1.
try:
    from . import _host as _host_mod
    _host_mod.sync_numba_threads()
except Exception:
    pass


def _nearest_existing_ancestor(path: str) -> str | None:
    cur = os.path.abspath(path)
    while True:
        if os.path.exists(cur):
            return cur
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            return None
        cur = parent


def is_writable_dir(path: str | None) -> bool:
    """Return True iff ``path`` exists (or can be created) and accepts file creation."""
    if not path:
        return False
    target = os.path.abspath(path)
    if not os.path.exists(target):
        anc = _nearest_existing_ancestor(target)
        if not anc or not os.path.isdir(anc) or not os.access(anc, os.W_OK):
            return False
        try:
            if (os.stat(anc).st_mode & 0o222) == 0:
                return False
            os.makedirs(target, exist_ok=True)
        except OSError:
            return False
    if not os.path.isdir(target) or not os.access(target, os.W_OK):
        return False
    try:
        if (os.stat(target).st_mode & 0o222) == 0:
            return False
    except OSError:
        return False
    try:
        fd, probe = tempfile.mkstemp(prefix=".meridian_probe_", dir=target)
        os.close(fd)
        try:
            os.unlink(probe)
        except OSError:
            pass
        return True
    except OSError:
        return False


@functools.lru_cache(maxsize=64)
def _can_cache_key(module_file: str | None, env_cache_dir: str) -> bool:
    if env_cache_dir:
        return is_writable_dir(env_cache_dir)
    if not module_file:
        return False
    mod_dir = os.path.dirname(os.path.abspath(module_file))
    pycache = os.path.join(mod_dir, "__pycache__")
    if os.path.isdir(pycache):
        return is_writable_dir(pycache)
    return is_writable_dir(mod_dir)


def can_cache(module_file: str | None) -> bool:
    """Return True when Numba can safely write disk cache files for ``module_file``."""
    return _can_cache_key(module_file, os.environ.get("NUMBA_CACHE_DIR", "").strip())


def njit(*args, **kwargs):
    """Drop-in replacement for ``numba.njit`` that disables disk caching on read-only installs."""
    if kwargs.get("cache", False):
        try:
            caller_file = sys._getframe(1).f_globals.get("__file__")
        except (AttributeError, ValueError):
            caller_file = None
        if not can_cache(caller_file):
            kwargs = {**kwargs, "cache": False}
    return _raw_njit(*args, **kwargs)
