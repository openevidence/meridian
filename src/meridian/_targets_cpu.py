"""Streaming CPU encoding of the standardized global-order targets.

The four passes mirror the device builder: distances and their moments,
histogram, blended moments, then bytes. Only the members of a row's own
component are read. The histogram and row totals are reduced in input order;
no floating-point atomics or worker-dependent summation partitions.
"""
from __future__ import annotations

import math

import numpy as np

from . import _arrays as xp, _host


F = np.float32


def _inv(sd):
    return np.divide(1, sd, out=np.zeros_like(sd), where=sd > 1e-9).astype(np.float32)


def encode(dist, step, row, patch, q, rows, bins, warp):
    nr, nc = len(row), len(rows)
    on = patch >= 0
    count = xp.bincount(patch[on], minlength=nc)
    offsets = xp.zeros(nc + 1, dtype=xp.int32)
    offsets[1:] = count.cumsum(0).int()
    member = on.nonzero().squeeze(1)
    member = member[patch[member].argsort(stable=True)].int()
    row, q = row.int().contiguous(), q.float().contiguous()
    first, cols, qm = offsets.numpy(), member.numpy(), q.numpy()
    group = row.numpy()
    base = np.empty(len(group), np.int64)
    extent = np.empty(1, np.int64)
    if _host.invoke("target_layout", (group, first, cols, base, extent)):
        length = int(extent[0])
    else:
        from ._host.portable import _layout
        base, length = _layout(group, first)
    n = rows.clamp_min(1.0)
    size = n.numpy()
    stats = np.empty((min(nr, step), 4), np.float64)

    def distances():
        for i in range(0, nr, step):
            a, mix = dist(i)
            yield i, group[i:i + len(a)], a.numpy(), mix

    def moments(blocks, root):
        lo, hi = np.full(nc, np.inf, np.float32), np.full(nc, -np.inf, np.float32)
        s1, s2 = np.zeros(nc), np.zeros(nc)
        for i, c, a, _ in blocks:
            name = "target_root" if root else "target_stats"
            if not _host.invoke(name, (c, first, cols, a, qm, stats, lo, hi, s1, s2)):
                from ._cpu import _compute
                from ._host.portable import _rows, _collect
                _compute(_rows, a, c, first, cols, qm, root, stats)
                _collect(stats, c, lo, hi, s1, s2)
        mean = s1 / size
        return lo, hi, mean, _inv(np.sqrt(np.maximum(0, s2 / size - mean * mean)))

    lo, hi, mean, i_root = moments(distances(), True)
    scale = F(warp) / np.maximum(hi - lo, F(1e-12))
    slope = F((bins - 1) / math.log1p(warp))

    def warp_values(a, c):
        u = np.empty_like(a)
        if not _host.invoke("warp_input", (a, c, lo, scale, u)):
            ids = np.maximum(c, 0)
            np.subtract(a, lo[ids, None], out=u)
            np.maximum(u, 0, out=u)
            u *= scale[ids, None]
        np.log1p(u, out=u)
        u *= slope
        return u

    h = np.zeros((nc, bins))
    for _, c, a, mix in distances():
        u = warp_values(a, c)
        if not _host.invoke("target_histogram", (c, first, cols, u, qm, h)):
            from ._host.portable import _histogram
            _histogram(u, c, first, cols, qm, h)
        del u
    del a, mix
    h /= size[:, None]
    below = h.cumsum(1) - h
    # Integrate the uniform interpolant within every occupied bin.
    sd = np.sqrt(np.maximum(0, (h * ((below - .5) * (below - .5 + h) + h * h / 3)).sum(1)))
    table = below.astype('f'), h.astype('f'), _inv(sd), i_root, mean.astype('f')
    del below, h

    def targets():
        for i, c, a, mix in distances():
            m = mix.numpy() if xp.is_tensor(mix) else mix
            high, low = np.asarray(m, dtype='f'), np.asarray(1.0 - m, dtype='f')
            u = warp_values(a, c)
            pair = (high, low) if high.ndim else (None, None)
            scalars = (0., 0.) if high.ndim else (float(high), float(low))
            if not _host.invoke("target_blend", (c, first, cols, a, u, *pair, *table), scalars):
                from ._cpu import _compute
                from ._host.portable import _blend
                _compute(_blend, a, u, np.broadcast_to(high, a.shape), np.broadcast_to(low, a.shape),
                         c, first, cols, *table)
            del u
            yield i, c, a, None

    low, high, avg, inv = moments(targets(), False)
    width = np.maximum(high - low, F(1e-12)) / F(255)
    code = np.empty(length, np.uint8)
    for i, c, a, _ in targets():
        if not _host.invoke("target_pack", (c, first, cols, a, base[i:], low, width, code)):
            from ._cpu import _compute
            from ._host.portable import _pack
            _compute(_pack, a, c, first, cols, base[i:], low, width, code)
    decode = np.concatenate([(low - avg) * inv, width * inv]).astype('f')
    return xp.from_numpy(code), xp.from_numpy(decode), member, q
