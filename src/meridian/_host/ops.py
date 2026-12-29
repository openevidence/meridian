"""Thread-invariant host operations shared by both CPU executors.

Loading the CPU extension does not also load the code generator used on
machines without it. Import each portable kernel only when needed.
"""
from __future__ import annotations

import math

import numpy as np

from .. import _arrays as xp, _host


def transpose(to, *, mask=None, codes=None, lookup=None, per_level=1):
    if _host.available():
        ptr = np.empty(len(to) + 1, dtype=np.int64)
        pair = to.numpy(), None if mask is None else mask.numpy()
        if _host.invoke("offsets", (*pair, ptr)):
            rev = np.empty(int(ptr[-1]), dtype=np.int32)
            tag = np.empty(len(rev), dtype=np.int16 if mask is not None else np.uint8)
            meta = (None, None) if mask is None else (codes.numpy(), lookup.numpy())
            if _host.invoke("transpose", (*pair, ptr, rev, *meta, tag), (per_level,)):
                return tuple(xp.from_numpy(a) for a in (ptr, rev, tag))
    from .._cpu import _transpose
    if mask is None:
        args = np.empty((0, 0), np.bool_), np.empty((0, 0), np.int16), np.empty(0, np.uint8)
    else:
        args = mask.numpy(), codes.numpy(), lookup.numpy()
    return tuple(xp.from_numpy(a) for a in _transpose(to.numpy(), *args, per_level))


def patch_weights(to, codes, patch, table, out):
    args = to.numpy(), codes.numpy(), np.ascontiguousarray(patch.numpy()), table.numpy(), out.numpy()
    if not _host.invoke("patch_weights", args):
        from .._cpu import _patch_weights
        _patch_weights(*args)


def row_weight(w, ptr, rev, lookup):
    result = np.empty(len(w), dtype=np.float64)
    args = w.numpy(), ptr.numpy(), rev.numpy(), lookup.numpy(), result
    if not _host.invoke("row_weight", args):
        from .._cpu import _compute, _row_weight
        _compute(_row_weight, *args)
    return xp.from_numpy(result)


def det_eigh(A: xp.Tensor) -> tuple[xp.Tensor, xp.Tensor]:
    """Thread-count-independent symmetric eigendecomposition on CPU."""
    if A.is_cuda:
        return xp.linalg.eigh(A)
    src = np.ascontiguousarray(A.double().numpy())
    w, v = np.empty(len(src)), np.empty_like(src)
    if not _host.invoke("eigh", (src, w, v)):
        from .._kernels_cpu import det_eigh_f64
        w, v = det_eigh_f64(src)
    return xp.from_numpy(w).to(A.dtype), xp.from_numpy(v).to(A.dtype)


def det_eigvalsh_batch(A: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent parallel symmetric eigenvalues on CPU for (B, n, n)."""
    if A.is_cuda:
        return xp.linalg.eigvalsh(A)
    arr = np.ascontiguousarray(A.double().numpy())
    out = np.empty((arr.shape[0], arr.shape[1]), dtype=np.float64)
    if not _host.invoke("eigvalsh", (arr, out)):
        from .._cpu import _compute
        from .._kernels_cpu import det_eigvalsh_batch_f64
        _compute(det_eigvalsh_batch_f64, arr, out)
    return xp.from_numpy(out).to(A.dtype)


def det_sum(t: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent scalar sum on CPU (avoids ATen >=32,768 OpenMP reduction drift)."""
    if t.is_cuda:
        return t.sum()
    return xp.tensor(float(np.sum(t.detach().numpy(), dtype=np.float64)), dtype=t.dtype)


def det_mean(t: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent scalar mean on CPU."""
    if t.is_cuda or t.numel() == 0:
        return t.mean()
    return xp.tensor(float(np.sum(t.detach().numpy(), dtype=np.float64)) / float(t.numel()), dtype=t.dtype)


def det_std(t: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent unbiased scalar std on CPU."""
    if t.is_cuda or t.numel() < 2:
        return t.std()
    arr = t.detach().numpy().astype(np.float64, copy=False)
    n = arr.size
    mu = float(np.sum(arr, dtype=np.float64)) / float(n)
    diff = arr - mu
    var = float(np.sum(diff * diff, dtype=np.float64)) / float(n - 1)
    return xp.tensor(math.sqrt(max(var, 0.0)), dtype=t.dtype)


def det_pinv_sym(A: xp.Tensor, rcond: float = 1e-12) -> xp.Tensor:
    """Thread-count-independent symmetric pseudoinverse on CPU via det_eigh + mm_bt."""
    if A.is_cuda:
        return xp.linalg.pinv(A, rcond=rcond, hermitian=True)
    if A.numel() == 0:
        return A.clone()
    w, v = det_eigh(A.double())
    tol = float(w.abs().max().item()) * float(rcond)
    keep = w.abs() > tol
    safe_w = xp.where(keep, w, xp.ones_like(w))
    inv_w = xp.where(keep, 1.0 / safe_w, xp.zeros_like(w))
    return mm_bt(v * inv_w.unsqueeze(0), v).to(A.dtype)


def det_solve(A: xp.Tensor, B: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent dense linear solve A @ X = B on CPU."""
    if A.is_cuda:
        return xp.linalg.solve(A, B)
    vec = (B.ndim == 1)
    B2 = B.unsqueeze(1) if vec else B
    mat = np.ascontiguousarray(A.double().numpy())
    rhs = np.ascontiguousarray(B2.double().numpy())
    flag = np.empty(1, dtype=bool)
    if _host.available() and _host.invoke("solve", (mat.copy(), X := rhs.copy(), flag)):
        singular = flag[0]
    else:
        from .._kernels_cpu import det_solve_f64
        X, singular = det_solve_f64(mat, rhs)
    if singular:
        raise xp.linalg.LinAlgError("Singular matrix")
    out = xp.from_numpy(X).to(A.dtype)
    return out.squeeze(1) if vec else out


def mm_bt(A: xp.Tensor, B: xp.Tensor) -> xp.Tensor:
    """Thread-count-independent A @ B.T on CPU (exact bit-for-bit across T=1/4/8); standard GEMM on CUDA."""
    if A.is_cuda:
        return A @ B.T
    a_c = A.contiguous()
    bt_c = B.T.contiguous()
    out = xp.empty((a_c.shape[0], bt_c.shape[1]), dtype=a_c.dtype, device=a_c.device)
    if a_c.shape[0] == 0 or bt_c.shape[1] == 0:
        return out
    if _host.invoke("multiply", (a_c.numpy(), bt_c.numpy(), out.numpy())):
        return out
    from .._cpu import _compute
    from .._kernels_cpu import det_mm_f32, det_mm_f64
    if a_c.dtype == xp.float32:
        _compute(det_mm_f32, a_c.numpy(), bt_c.numpy(), out.numpy())
    elif a_c.dtype == xp.float64:
        _compute(det_mm_f64, a_c.numpy(), bt_c.numpy(), out.numpy())
    else:
        xp.mm(a_c, bt_c, out=out)
    return out


def addmm_bt(bias: xp.Tensor, A: xp.Tensor, B: xp.Tensor, alpha: float = 1.0) -> xp.Tensor:
    """Thread-count-independent bias + alpha * (A @ B.T) on CPU; xp.addmm on CUDA."""
    if A.is_cuda:
        return xp.addmm(bias, A, B.T, alpha=alpha)
    out = mm_bt(A, B)
    if alpha != 1.0:
        out.mul_(alpha)
    out.add_(bias)
    return out


def center_distances(x, centers, offset, *, root=False):
    """Round once on output, after the same ordered product and row norm."""
    if _host.available():
        out = xp.empty((len(x), len(centers)), dtype=xp.float32)
        if _host.run("center_distances", (x, centers.T.contiguous(), offset, out), (root,)):
            return out
    d2 = addmm_bt(offset, x, centers, alpha=-2.0).add_(x.square().sum(1, keepdim=True))
    if root:
        d2.clamp_min_(0.0).sqrt_()
    if d2.dtype == xp.float64:
        # A finite squared distance can exceed the float32 range. Positive
        # infinity requests a double comparison of all references.
        largest = float(xp.finfo(xp.float32).max)
        if d2.numel() and float(d2.max()) > largest:
            d2.masked_fill_(d2 > largest, float("inf"))
    return d2.float()


def draw_centers(x, first, count, alpha, generator):
    """Exact sequential density-tempered draws, with batched distance updates.

    Propose from the last updated weights and accept with probability
    new_weight / old_weight. Accepted points thus follow the current density,
    not a stale approximation. The first proposal of every block is accepted;
    a cloud of identical points cannot stall the loop.
    """
    points = x.contiguous().numpy()
    nearest = np.full(len(x), np.inf, dtype=np.float32)
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = first
    start, stop = 0, 1
    while stop < count:
        centers = points[chosen[start:stop]]
        if not _host.invoke("update_nearest", (points, centers, nearest)):
            from .._cpu import _compute, _update_nearest
            _compute(_update_nearest, points, centers, nearest)
        if alpha == 0.5:
            weights = np.sqrt(nearest)
        else:
            # Scaling cancels in the CDF. Keep large exponents finite.
            weights = np.power(nearest.astype(np.float64) / max(float(nearest.max()), 1e-30), alpha)
        cdf = np.cumsum(weights, dtype=np.float64)
        if cdf[-1] <= 1e-12:
            chosen[stop:] = xp.randint(len(x), (count - stop,), generator=generator).numpy()
            break
        # The block size changes work, not the sampling distribution.
        n = min(count - stop, 64)
        u, v = xp.rand((2, n), generator=generator, dtype=xp.float64).numpy()
        targets = np.minimum(u * cdf[-1], np.nextafter(cdf[-1], 0.0))
        proposals = np.searchsorted(cdf, targets, side='right')
        buffer = np.empty(n + 1, np.int64)
        if _host.invoke("accept_centers", (points, nearest, proposals, v, buffer), (alpha,)):
            accepted = buffer[:buffer[-1]]
        else:
            from .._cpu import _accept_centers
            accepted = _accept_centers(points, nearest, proposals, v, alpha)
        start, stop = stop, stop + len(accepted)
        chosen[start:stop] = accepted
    return chosen


def rank_layout(near, width, first):
    """Same two neighbor tables, transposed in short blocks between searches."""
    shape = np.empty(2, np.int64)
    if not _host.invoke("rank_layout", (shape,), (len(near),)):
        return None
    packed = np.empty((shape[0], near.shape[1]), np.int32)
    if _host.invoke("rank_pack", (near.numpy(), packed), (first + len(near),)):
        return packed, np.empty((shape[0], width), np.int32), np.empty((shape[1], 2), np.float32)


def pack_map(table, around, first):
    return _host.invoke("rank_pack", (around.numpy(), table[1]), (first + len(around),))


def packed_forces(table, Y, fixed, gradient, radius, numbers):
    args = Y.numpy(), *table[:2], *(v.numpy() for v in fixed), gradient.numpy(), radius.numpy(), table[2]
    return _host.invoke("packed_forces", args, numbers)


def project_patches(x, centers, offset, count=0):
    """Nearest patch or the full ordered soft-assignment prefix on CPU."""
    if x.is_cuda or not _host.available() or x.dtype != xp.float32:
        return None
    n = len(x)
    shape = (n, count) if count else (n,)
    ids = xp.empty(shape, dtype=xp.int64)
    values = xp.empty(shape, dtype=xp.float32)
    outputs = (None, ids) if count else (ids, None)
    op = "soft_assign" if count else "nearest_patch"
    if _host.run(op, (x, centers.T.contiguous(), offset, *outputs, values), ()):
        return values, ids


def project_lists(x, centers, width=0):
    """Assign inverted lists, retaining the requested prefix but not all scores."""
    if x.is_cuda or not _host.available():
        return None
    z = centers.double()
    offset, transposed = z.square().sum(1), z.T.contiguous()
    # Cap the temporary double matrix and full-width ids at 8 MiB each.
    step = max(1, (1 << 20) // max(x.shape[1], width, 1))
    label = xp.empty(len(x), dtype=xp.int64)
    frontier = xp.empty((len(x), width), dtype=xp.int16) if width else None
    for i in range(0, len(x), step):
        panel = x[i:i + step].double()
        ids = xp.empty((len(panel), width), dtype=xp.int64) if width else None
        args = panel, transposed, offset, label[i:i + step], ids, None
        if not _host.run("center_prefix", args, ()):
            return None
        if width:
            frontier[i:i + step] = ids.short()
    return label, frontier
