"""Lossless staging for normalized Euclidean rows in an every-row CUDA fit.

A half stores a raw input coordinate only if the input round-trips through it.
Normalized coordinates are *not* rounded to half. As in dense preprocessing,
subtract and scale in double, then round once to float. The finished map may retain
these exact inputs and decode them to float32 on demand.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math

import numpy as np
from . import _arrays as xp

from ._opt_cuda import _launch_ex


_READ = r"""
__device__ __forceinline__ float from_half(unsigned short a) {
    float b;
    asm volatile("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"(a));
    return b;
}

extern "C" __global__ void read_rows(
        const unsigned short* raw, const long long* index, const double* shift,
        const double* factor, float* result, int d, int n, int off, int stride) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * d) return;
    int i = t / d, j = t % d;
    long long row = index ? index[i] : i + off;
    double delta = (double)from_half(raw[row*stride+j]) - shift[j];
    result[t] = (float)(delta * factor[0]);
}

// Lossless half storage only. Sum the original double values, never
// the narrowed values. Preserve signed zeros and reject every NaN/Inf.
extern "C" __global__ void pack_exact(const void* x, unsigned short* raw, int* bad, int n, int wide) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool reject = false;
    if (i < n) {
        double value = wide ? ((const double*)x)[i] : ((const float*)x)[i];
        unsigned short h;
        asm("cvt.rn.f16.f64 %0, %1;" : "=h"(h) : "d"(value));
        raw[i] = h;
        reject = !isfinite(value) || value != (double)from_half(h);
    }
    if (__syncthreads_or(reject) && threadIdx.x == 0) atomicExch(bad, 1);
}

extern "C" __global__ void squared(const unsigned short* raw, const double* shift,
                                   double* out, int d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = (double)from_half(raw[i]) - shift[i%d];
    out[i] = z*z;
}
"""


def _step(d: int) -> int:
    # Same summation tree as the dense fit.
    return max(512, (1 << 24) // max(d, 1))


def _upload(src, dev):
    """Stream CPU rows on the caller's CUDA stream; reuse a tile only after its transfer."""
    n, d = src.shape
    step = _step(d)
    if n <= step or xp.device(dev).type != "cuda":
        for i in range(0,n,step):
            block = src[i:i+step]
            t = block if isinstance(block, xp.Tensor) else xp.as_tensor(np.ascontiguousarray(block), device="cpu")
            yield i, t.to(dev)
        return
    from ._stream import HostMemoryShortage
    stream = xp.cuda.current_stream(dev)
    slots = [None, None]
    stage = True
    events = [xp.cuda.Event(), xp.cuda.Event()]
    for t, i in enumerate(range(0,n,step)):
        block = src[i:i+step]
        host = block if isinstance(block, xp.Tensor) else xp.as_tensor(np.ascontiguousarray(block), device="cpu")
        j = t % len(slots)
        if stage and slots[j] is None:
            try:
                slots[j] = xp.empty((step,d), dtype=host.dtype, device="cpu", pin_memory=True)
            except HostMemoryShortage:
                # The input is still available. Direct synchronous copies
                # need neither an extra host tile nor a registration.
                stage = False
        elif stage:
            events[j].synchronize()
        if not stage:
            yield i, host.to(dev)
            continue
        tile = slots[j][:len(host)]
        tile.copy_(host)
        data = tile.to(dev, non_blocking=True)
        events[j].record(stream)
        yield i, data


class AffineRows:
    """Private read-only row source. Gather indices are produced by the fitter."""

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def __init__(self, raw, shift, scale, index=None):
        self.raw, self.shift, self.scale, self.index = raw, shift, scale, index
        self.factor = shift.new_tensor(1.0 / scale)
        self.device, self.dtype = raw.device, xp.float32
        self.shape = (len(index) if index is not None else len(raw), len(shift))

    def __len__(self):
        return self.shape[0]

    def select(self, index):
        if self.index is not None:
            index = self.index[index]
        return AffineRows(self.raw, self.shift, self.scale, index)

    def reorder(self, order):
        """Apply deduplication and list sorting in one gather."""
        if self.index is not None:
            order = self.index[order]
        n, d = self.shape
        dst = xp.empty((n, d), dtype=self.raw.dtype, device=self.device)
        for a in range(0, n, _step(d)):
            idx = order[a:a + _step(d)]
            xp.index_select(self.raw, 0, idx, out=dst[a:a + len(idx)])
        self.raw, self.index = dst, None

    def __getitem__(self, index):
        if self.index is not None:
            index = self.index[index]
        if isinstance(index, slice):
            off, stop, step = index.indices(len(self.raw))
            if step != 1:
                raise ValueError("Expected a contiguous range of rows")
            n = max(0, stop - off)
            shape, index = (n,), None
        else:
            off, shape = 0, index.shape
            index = index.reshape(-1).long().contiguous()
            n = len(index)
        d = self.shape[1]
        out = xp.empty((n, d), dtype=self.dtype, device=self.device)
        if n and not _launch_ex(_READ, b"read_rows", (self.raw, index, self.shift, self.factor, out),
                                (d, n, off, self.raw.shape[1]), (n*d + 255) // 256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        return out.view(*shape, d)

    def index_select(self, dim, index):
        if dim != 0:
            raise ValueError("Expected a gather of whole rows")
        return self[index]

    def detach(self):
        return self

    def cpu(self):
        """Materialize normalized float32 rows on CPU in bounded chunks."""
        if not self.raw.is_cuda:
            rows = np.arange(len(self.raw)) if self.index is None else self.index.numpy()
            return _materialize(self.raw.numpy(), rows, self.shift, self.scale)
        n, d = self.shape
        out = xp.empty((n, d), dtype=xp.float32, device="cpu")
        step = _step(d)
        for a in range(0, n, step):
            out[a:a + step].copy_(self[a:a + step])
        return out

    def float(self):
        return self.cpu() if self.device.type == "cpu" else self[:self.shape[0]]

    def to(self, device):
        if self.index is not None:
            raise ValueError("Expected physically ordered rows")
        if self.raw.device.type == "cpu" and xp.device(device).type == "cuda":
            raw = xp.empty_like(self.raw, device=device)
            for i, tile in _upload(self.raw, device):
                raw[i:i+len(tile)].copy_(tile)
        else:
            raw = self.raw.to(device)
        return AffineRows(raw, self.shift.to(device), self.scale)


def _materialize(source, rows, shift, scale):
    """Expose a single float32 reference in the caller's array backend."""
    return xp.from_numpy(_expand(source, rows, shift.numpy(), scale))


def _expand(source, rows, shift, scale, reference=None):
    """Write normalized reference rows in their physical list order.

    Both the original float32 upload and losslessly packed rows use
    the same double shift and reciprocal as the device. Round only at
    the destination. No device or array context escapes to this worker.
    """
    n, d = (len(source) if rows is None else len(rows)), len(shift)
    if reference is None:
        reference = np.empty((n, d), dtype=np.float32)
    step = max(1, (1 << 20) // max(8 * d, 1))  # a MiB of double workspace
    factor = 1.0 / scale
    for a in range(0, n, step):
        i = slice(a, a + step) if rows is None else rows[a:a + step]
        delta = np.subtract(source[i], shift, dtype=np.float64)
        np.multiply(delta, factor, out=reference[a:a + len(delta)])
    return reference


def upload_packed(source, rows, shift, scale, dev):
    """Upload sequentially; gather original rows on demand in each chart."""
    raw = xp.empty(source.shape, dtype=xp.float16, device=dev)
    for a, block in _upload(source, dev):
        raw[a:a + len(block)].copy_(block)
    return AffineRows(raw, xp.as_tensor(shift, device=dev), scale,
                      xp.as_tensor(rows, device=dev, dtype=xp.int64))


@contextmanager
def materialize(saved):
    """Expand the ordered inputs while the map no longer needs their features.

    No GPU object is captured. Exit joins the worker even if the solver
    fails and the caller has to free space before retrying.
    """
    if not isinstance(saved, tuple):
        yield None
        return
    # Allocate on the calling thread: the same heap can reuse these
    # pages after deletion, including when reading a saved reference.
    source, rows, shift, scale = saved
    reference = np.empty((len(rows), len(shift)), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=1) as worker:
        yield worker.submit(_expand, source, rows, shift, scale, reference)


def on_device(rows, dev):
    """The ordered rows of a fit on the device, however they were kept aside."""
    if not xp.native():
        return rows.to(dev)
    from ._native.reference import Reference, resident, unpack_into

    here = resident(rows, dev)
    if here is not None:
        return here
    if not isinstance(rows, Reference):
        return rows.to(dev)
    out = xp.empty(rows.shape, device=dev)
    if unpack_into(rows, out):
        return out
    del out
    return rows.to(dev)


def stage_rows(X, dev):
    """Keep a non-packable float32 upload for the full-precision fit."""
    result = _stage(X, dev, retain=xp.native())
    if isinstance(result, AffineRows):
        return result, result.shift, result.scale
    return result


def pack_rows(X, dev):
    """Use compact rows only when the half representation and normalization are exact."""
    return _stage(X, dev, retain=False)


def _stage(X, dev, *, retain):
    n, d = X.shape
    step = _step(d)
    total = xp.zeros(d, device=dev, dtype=xp.float64)
    bad = xp.zeros((), device=dev, dtype=xp.int32)
    raw = None
    blocks = _upload(X, dev)
    for a, block in blocks:
        x = (block if block.dtype == xp.float32 else block.double()).contiguous()
        h = xp.empty_like(x, dtype=xp.float16) if raw is None else raw[a:a+len(x)]
        if not _launch_ex(_READ, b"pack_exact", (x, h, bad), (x.numel(), int(x.dtype == xp.float64)), (x.numel()+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        if raw is None:
            if bool(bad):
                if retain and block.dtype == xp.float32:
                    from ._native.queries import resident
                    del h
                    return resident(x, blocks, n)
                return None
            raw = xp.empty((n, d), device=dev, dtype=xp.float16)
            raw[:len(x)].copy_(h)
        total.add_(x.double().sum(0))
    if bool(bad):
        return None
    del block, x, h
    shift = total / float(n)
    ss = xp.zeros((), device=dev, dtype=xp.float64)
    for a in range(0, n, step):
        tile = raw[a:a+step]
        z = xp.empty_like(tile, dtype=xp.float64)
        if not _launch_ex(_READ, b"squared", (tile, shift, z), (d, z.numel()), (z.numel()+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        ss.add_(z.sum())
    scale = math.sqrt(max(float(ss) / float(n), 0.0)) or 1.0
    # The native array division by a host scalar is multiplication by
    # exactly this Python reciprocal. Require agreement on other backends.
    if not xp.native():
        valid = bad == 0
        for a in range(0, n, step):
            delta = raw[a:a + step].double() - shift
            valid.logical_and_(((delta / scale).float() == (delta * (1.0 / scale)).float()).all())
        if not bool(valid):
            return None
    return AffineRows(raw, shift, scale)
