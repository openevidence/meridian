"""CPU-only component labels for a sparse patch graph."""
import numpy as np

try:
    from ._numba_cache import njit as _njit

    @_njit(cache=True)
    def _uf_roots(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Path-halving union-find with min-index roots (matches SciPy CC order)."""
        p = np.arange(n, dtype=np.int64)
        for i in range(u.shape[0]):
            a = u[i]
            b = v[i]
            while p[a] != a:
                p[a] = p[p[a]]
                a = p[a]
            while p[b] != b:
                p[b] = p[p[b]]
                b = p[b]
            if a != b:
                if a < b:
                    p[b] = a
                else:
                    p[a] = b
        for i in range(n):
            r = i
            while p[r] != r:
                r = p[r]
            p[i] = r
        return p
except Exception:
    _uf_roots = None
