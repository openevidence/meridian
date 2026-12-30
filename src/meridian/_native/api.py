"""Scoped arrays for the native embedding engine. No global device or default allocator."""

from __future__ import annotations
import builtins
import contextlib
import math
import mmap
import weakref
from types import SimpleNamespace

import numpy as np
from .driver import DeviceFull, Stream, Event, cu
from .buffer import View, Place, state, shape_of, axis_at, location
from .sampling import DeviceGenerator, HostGenerator
from .order import rank
from .element import elements
from .ops import promote, where, unary, binary, value_type
from .linear import Matrix, matmul, linalg

# Operations consumed by the solver through the array namespace.
from .index import nonzero as nonzero
from .ops import equal as equal, clamp as clamp, divide
from .reduce import aminmax as aminmax
from .select import (
    repeat_interleave as repeat_interleave,
    bincount as bincount,
    searchsorted as searchsorted,
    cumsum as cumsum,
    unique as unique,
    runlength,
)
from .linear import addmm as addmm, cdist as cdist, fft as fft

div = divide
unique_consecutive = runlength
Tensor = Matrix
dtype = np.dtype
float16, float32, float64 = np.float16, np.float32, np.float64
int8, int16, int32, int64 = np.int8, np.int16, np.int32, np.int64
uint8, bool, complex64 = np.uint8, np.bool_, np.complex64
long = int64
pi, inf = math.pi, math.inf
finfo, iinfo = np.finfo, np.iinfo
device = Place
version = SimpleNamespace(cuda=True)
backends = SimpleNamespace(
    cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False, fp32_precision="ieee"))
)
contiguous_format = "C"


def get_num_threads():
    from .. import _host
    if _host.available() or getattr(_host._THREAD_STATE, "threads", None) is not None:
        return _host.workers()
    from numba import get_num_threads as count
    return count()


def get_float32_matmul_precision():
    return "highest"


def is_autocast_enabled():
    return False


def is_tensor(x):
    return isinstance(x, View)


@contextlib.contextmanager
def no_grad():
    yield


class cuda:
    OutOfMemoryError = DeviceFull

    @staticmethod
    def is_available():
        try:
            return state() is not None
        except RuntimeError:
            return False

    @staticmethod
    def device(d):
        state(Place(d))
        return contextlib.nullcontext()

    @staticmethod
    def current_device():
        return state().index

    @staticmethod
    def current_stream(device=None):
        return state(Place(device)).stream

    @staticmethod
    def Stream(device=None):
        return Stream(state(Place(device)))

    @staticmethod
    def stream(s):
        return state().use(s)

    @staticmethod
    def Event():
        return Event(state())

    @staticmethod
    def synchronize(device=None):
        state(Place(device)).stream.synchronize()

    @staticmethod
    def mem_get_info(device=None):
        return state(Place(device)).capacity()

    @staticmethod
    def memory_allocated(device=None):
        return state(Place(device)).live

    @staticmethod
    def memory_reserved(device=None):
        return state(Place(device)).reserved()

    @staticmethod
    def empty_cache():
        state().trim()

    @staticmethod
    def get_device_capability(device=None):
        return state(Place(device)).cc

    @staticmethod
    def get_device_properties(device=None):
        q = state(Place(device))
        return SimpleNamespace(multi_processor_count=q.sm, total_memory=q.capacity()[1])


class _Pin:
    def __init__(self, array, region):
        q = state()
        p = array.ctypes.data
        from .._stream import _mapping

        _mapping(cu.cuMemHostRegister(p, array.nbytes, 0), "registration")
        q.pins += 1

        def unpin():
            if not q.closed:
                try:
                    q.dispose(cu.cuStreamSynchronize, q.stream.handle)
                finally:
                    q.dispose(cu.cuMemHostUnregister, p)
                    q.pins -= 1
            _ = region

        self.end = weakref.finalize(self, unpin)


def empty(*size, dtype=None, device=None, pin_memory=False, **kw):
    if not pin_memory:
        return Matrix.create(*size, dtype=dtype, device=device)
    if Place(device).type != "cpu":
        raise ValueError("Only a host array can be page-locked")
    dims = shape_of(*size)
    n = math.prod(dims)
    ty = np.dtype(dtype or np.float32)
    if not n:
        return Matrix.create(dims, dtype=ty)
    from .._stream import HostMemoryShortage, require_host

    require_host(n * ty.itemsize)
    try:
        region = mmap.mmap(-1, n * ty.itemsize, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    except (OSError, MemoryError) as exc:
        raise HostMemoryShortage("host memory refused for the upload buffer") from exc
    a = np.ndarray(dims, ty, buffer=region)
    try:
        pin = _Pin(a, region)
    except BaseException:
        del a
        region.close()
        raise
    return Matrix.host(a, pin)


def empty_strided(size, stride, *, dtype=None, device=None):
    return Matrix.create(size, dtype=dtype, device=device, stride=stride)


def empty_like(x, *, dtype=None, device=None, **kw):
    return empty(
        x.shape,
        dtype=x.dtype if dtype is None else dtype,
        device=x.device if device is None else device,
        **kw,
    )


def zeros(*size, **kw):
    return empty(*size, **kw).zero_()


def ones(*size, **kw):
    return empty(*size, **kw).fill_(1)


def zeros_like(x, **kw):
    return empty_like(x, **kw).zero_()


def ones_like(x, **kw):
    return empty_like(x, **kw).fill_(1)


def full(size, fill_value, *, dtype=None, **kw):
    return empty(size, dtype=value_type(fill_value) if dtype is None else dtype, **kw).fill_(fill_value)


def full_like(x, fill_value, **kw):
    return empty_like(x, **kw).fill_(fill_value)


def from_numpy(a):
    return Matrix.host(a)


def frombuffer(buf, *, dtype, count=-1, offset=0):
    return Matrix.host(np.frombuffer(buf, dtype, count, offset))


def as_tensor(data, dtype=None, device=None):
    return Matrix.asarray(data, dtype=dtype, device=device)


def tensor(data, *, dtype=None, device=None):
    return Matrix.asarray(data, dtype=dtype, device=device, copy=True)


def arange(start, end=None, step=1, *, device=None, dtype=None):
    if end is None:
        start, end = 0, start
    if dtype is None:
        dtype = (
            float32 if any(isinstance(z, (float, np.floating)) for z in (start, end, step)) else int64
        )
    if step == 0:
        raise ValueError("Zero step")
    if Place(device).type == "cpu":
        return from_numpy(np.arange(start, end, step, dtype=dtype))
    n = (
        len(range(start, end, step))
        if all(isinstance(z, (int, np.integer)) for z in (start, end, step))
        else max(0, math.ceil((float(end) - float(start)) / float(step)))
    )
    y = empty(n, dtype=dtype, device=device)
    elements(y.gpu, y, "range", start, step)
    return y


def linspace(start, end, steps, *, device=None, dtype=None):
    if steps <= 1:
        return full((steps,), start, dtype=dtype or np.float32, device=device)
    out = arange(steps, dtype=dtype or np.float32, device=device)
    mid = steps // 2
    step = (end - start) / (steps - 1)
    out[:mid].mul_(step).add_(start)
    out[mid:].sub_(steps - 1).mul_(step).add_(end)
    return out


def eye(n, m=None, **kw):
    return zeros(n, n if m is None else m, **kw).fill_diagonal_(1)


def diag(x, diagonal=0):
    if x.ndim == 2:
        return x.diagonal(diagonal).clone()
    if x.ndim != 1:
        raise ValueError("Expected a matrix or vector")
    n = len(x) + builtins.abs(diagonal)
    y = x.new_zeros(n, n)
    y.diagonal(diagonal).copy_(x)
    return y


def diag_embed(x):
    y = x.new_zeros(*x.shape, x.shape[-1])
    y.diagonal(dim1=-2, dim2=-1).copy_(x)
    return y


def triu_indices(row, col, offset=0, *, dtype=int64, device=None):
    return as_tensor(np.stack(np.triu_indices(row, offset, col)), device=device, dtype=dtype)


def cat(tensors, dim=0, *, out=None):
    tensors = tuple(tensors)
    x = tensors[0]
    a = axis_at(dim, x.ndim)
    if any(
        t.gpu is not x.gpu or t.shape[:a] + t.shape[a + 1 :] != x.shape[:a] + x.shape[a + 1 :]
        for t in tensors
    ):
        raise ValueError("Cannot concatenate different shapes or devices")
    shape = list(x.shape)
    shape[a] = sum(t.shape[a] for t in tensors)
    if out is None:
        out = x.new_empty(shape, dtype=promote(*tensors))
    if out.shape != tuple(shape):
        raise ValueError("Incorrect concatenate output")
    j = 0
    for t in tensors:
        p = j + t.shape[a]
        out[(slice(None),) * a + (slice(j, p),)].copy_(t)
        j = p
    return out


def stack(tensors, dim=0, *, out=None):
    return cat([t.unsqueeze(dim) for t in tensors], dim, out=out)


def pad(x, pad, mode="constant", value=0):
    if mode != "constant" or len(pad) % 2 or len(pad) > 2 * x.ndim or min(pad, default=0) < 0:
        raise ValueError("Expected nonnegative constant padding")
    shape = list(x.shape)
    sl = [slice(None)] * x.ndim
    for i, (a, b) in enumerate(zip(pad[::2], pad[1::2])):
        j = -1 - i
        sl[j] = slice(a, a + shape[j])
        shape[j] += a + b
    z = x.new_zeros(shape)
    if value:
        z.fill_(value)
    z[tuple(sl)].copy_(x)
    return z


nn = SimpleNamespace(functional=SimpleNamespace(pad=pad))


def softmax(x, dim, *, dtype=None):
    if dtype is not None:
        x = x.to(dtype)
    y = (x - x.amax(dim, True)).exp_()
    return y.div_(y.sum(dim, True))


def logsumexp(x, dim, keepdim=False):
    a = x.amax(dim, True)
    z = where(a.isfinite(), a, 0.0)
    y = (x - z).exp_().sum(dim, True).log() + z
    return y if keepdim else y.squeeze(dim)


def index_select(x, dim, index, *, out=None):
    y = x.index_select(dim, index)
    return y if out is None else out.copy_(y)


def cholesky_solve(b, L):
    return linalg.solve(L.T, linalg.solve(L, b))


def einsum(eq, *args):
    a, b, *c = args
    if eq == "bk,bki,bkj->bij":
        return (a.unsqueeze(2) * b).transpose(1, 2) @ c[0]
    if eq == "bik,bk,bkj->bij":
        return (a * b.unsqueeze(1)) @ c[0]
    if eq == "bi,bij->bj":
        return (a.unsqueeze(1) @ b).squeeze(1)
    if eq == "bki,bij->bkj":
        return a @ b
    raise ValueError("Unknown contraction")


class Generator:
    def __init__(self, device=None):
        self.device = location(device)
        self.source = None

    def manual_seed(self, seed):
        self.source = (
            DeviceGenerator(state(self.device), seed)
            if self.device.type == "cuda"
            else HostGenerator(seed)
        )
        return self


def _generator(g, device):
    if g is None or g.source is None or g.device != location(device):
        raise ValueError("Expected an explicitly seeded generator for this device")
    return g.source


def rand(*size, generator=None, device=None, dtype=float32):
    g = _generator(generator, device)
    shape = shape_of(*size)
    n = math.prod(shape)
    wide = dtype == float64
    if isinstance(g, DeviceGenerator):
        return Matrix.wrap(g.sample(n, double=wide), shape, float64 if wide else float32).to(dtype)
    return Matrix.host(g.uniform(n, wide).reshape(shape)).to(dtype)


def randn(*size, generator=None, device=None, dtype=float32):
    g = _generator(generator, device)
    shape = shape_of(*size)
    if isinstance(g, DeviceGenerator):
        raise ValueError("The solver generates Gaussian coordinates on the host")
    return Matrix.host(g.normal(math.prod(shape), dtype == float64).reshape(shape)).to(dtype)


def randint(low, high, size=None, *, generator=None, device=None, dtype=int64):
    if size is None:
        low, high, size = 0, low, high
    g = _generator(generator, device)
    shape = shape_of(size)
    n = math.prod(shape)
    if isinstance(g, DeviceGenerator):
        return Matrix.wrap(g.sample(n, low=low, high=high), shape, int64).to(dtype)
    return Matrix.host(g.integers(n, low, high).reshape(shape)).to(dtype)


def randperm(n, *, generator=None, device=None, dtype=int64, prefix=None):
    g = _generator(generator, device)
    if n == 0:
        return empty(0, dtype=dtype, device=device)
    if isinstance(g, DeviceGenerator):

        def order(data, b):
            return rank(g.device, data, np.uint64, 1, n, bits=b, keys=True)

        v = Matrix.wrap(g.permute(n, order), (n,), int64)
        return v[:prefix].to(dtype)
    return Matrix.host(g.permutation(n, prefix)).to(dtype)


def categorical_table(x, n):
    mass = x.sum()
    if not builtins.bool((x >= 0.0).all()) or float(mass) <= 0.0 or not math.isfinite(float(mass)):
        raise ValueError("Invalid weights")
    # A single sample races the original weights, not their prefixes.
    return x.contiguous() if n == 1 else (x / mass).cumsum(0)


def multinomial(x, num_samples, replacement=False, *, generator=None):
    g = _generator(generator, x.device)
    if x.ndim != 1 or not replacement or x.dtype != float32 or num_samples <= 0:
        raise ValueError("Expected a with-replacement categorical vector")
    if not x.is_cuda:
        w = x.buffer
        s = w.cumsum(dtype=np.float64)
        if not len(s) or not np.isfinite(s[-1]) or s[-1] <= 0 or (w < 0).any():
            raise ValueError("Invalid weights")
        sample = g.uniform(num_samples, True)
        return Matrix.host(np.searchsorted(s / s[-1], sample, side="right"))
    table = categorical_table(x, num_samples)
    return Matrix.wrap(g.choose(num_samples, table, len(x)), (num_samples,), int64)


sort = Matrix.sort
argsort = Matrix.argsort
kthvalue = Matrix.kthvalue
topk = Matrix.topk
median = Matrix.median
nanmedian = Matrix.nanmedian
norm = Matrix.norm
argmax = Matrix.argmax
diagonal = Matrix.diagonal
mm = bmm = matmul
maximum = binary("maximum")
minimum = binary("minimum")
nextafter = binary("next")
pow = binary("pow")
abs = unary("abs")
erfc = unary("erfc")
exp = unary("exp")
log = unary("log")
log2 = unary("log2")
log1p = unary("log1p")
floor = unary("floor")
cos = unary("cos")
expm1 = unary("expm1")
round = unary("round")
rsqrt = unary("rsqrt")
sinc = unary("sinc")
sqrt = unary("sqrt")
isfinite = unary("finite")


def nan_to_num(x, nan=0.0, posinf=None, neginf=None):
    info = np.finfo(x.dtype)
    hi = info.max if posinf is None else posinf
    lo = info.min if neginf is None else neginf
    # A choice between two bare Python scalars would round to float32
    # even when the replacement is the most negative finite double.
    limits = where(x < 0.0, x.new_full((), lo), hi)
    return where(x.isfinite(), x, where(x != x, nan, limits))
