"""Out-of-core storage for the all-row solver, on CUDA devices with mapped memory.

Large immutable tables live in ordinary host memory registered for the
lifetime of one fit. Each epoch streams *whole rows*, forward and reverse,
onto the card. One CUDA stream fills a slot while the original stream uses
the other. Sparse random access (piece trials) and a single row wider than
a transfer slot can read the same pages directly. Map positions, normalizers,
row offsets, force accumulators and the full mesh stay on the device.
"""
from __future__ import annotations

import math
import mmap

from . import _arrays as xp

from ._cuda import _checked
from ._population import _MAX_BLEND_DEPTHS


class HostMemoryShortage(RuntimeError):
    """Raised when host memory mapping or CUDA host registration cannot be satisfied."""


def _mapping(result, operation):
    # CUDA reports earlier asynchronous *execution* failures on the next
    # API call, too. Do not mistake a bad launch or an invalid context
    # for denied page locking. These are CUDA_ERROR_OUT_OF_MEMORY,
    # MAP_FAILED, OPERATING_SYSTEM, NOT_PERMITTED and NOT_SUPPORTED.
    if int(result[0]) in (2, 205, 304, 800, 801):
        raise HostMemoryShortage(f"host memory {operation} refused: CUDA {result[0]}")
    return _checked(result)


def require_host(size):
    from .meridian import free_memory
    free = free_memory()
    if size > free:
        raise HostMemoryShortage(
            f"host memory for streamed rows needs at least {size:,} more bytes; {int(free):,} are free"
        )


class Pointer:
    """An address for the kernel launcher, never passed to a tensor operation."""

    def __init__(self, device, addr):
        self.device, self.addr = device, addr

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def data_ptr(self):
        return self.addr


class Table(Pointer):
    def __init__(self, dev, host, addr):
        super().__init__(dev, addr)
        self.host = host
        self.copy = None
        self.shape = host.shape
        self.width = math.prod(host.shape[1:]) * host.element_size()

    def data_ptr(self):
        return self.addr if self.copy is None else self.copy.data_ptr()

    def __len__(self):
        return len(self.host)

    def numel(self):
        return self.host.numel()

    def __getitem__(self, index):
        return self.host[index].to(self.device, non_blocking=True)

    def head(self, k, step=1 << 16):
        return _head(self, k, step)


class Transfer:
    """Own the registrations, staging buffers and both sides of each fence."""

    def __init__(self, device, capacity=1 << 27):
        if xp.native():
            from ._native import ffi as driver
        else:
            from cuda.bindings import driver
        self.driver, self.device = driver, device
        self.stream = xp.cuda.current_stream(device)
        self.dma = xp.cuda.Stream(device=device)
        self.capacity = int(capacity)
        self.slots = [None, None]
        self.before = [xp.cuda.Event() for _ in self.slots]
        self.after = [xp.cuda.Event() for _ in self.slots]
        self.index = 0
        self.live = {}
        self.peak = self.reserved = self.sent = 0
        self.cache_enabled = True
        self.speculative = False

    @classmethod
    def build(cls, device, fit):
        """Discard optional graph copies before calling the map too large.

        Free bytes are an estimate, not a successful reservation. An OOM
        can happen either in the copy or later in the same workspace.
        Exit the exception and release the first graph before rebuilding
        it with every optional copy disabled. Solver copies have their
        own eviction, which does not need to rebuild the graph.
        """
        pool = cls(device)
        try:
            with pool:
                return fit(pool)
        except RuntimeError as exc:
            if not pool.speculative or not allocation_failure(exc):
                raise
        xp.cuda.empty_cache()
        with cls(device) as plain:
            plain.cache_enabled = False
            return fit(plain)

    def borrow(self, size):
        if size > self.available():
            return False
        self.speculative = True
        return True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        # The caller can exit between fill and consume, including on an
        # exception. In neither case may the allocator reuse pages early.
        try:
            self.join()
        finally:
            err = None
            with xp.cuda.device(self.device):
                for t in list(self.live.values()):
                    try:
                        self._drop(t)
                    except BaseException as exc:
                        if err is None:
                            err = exc
            self.slots.clear()
            if err is not None and not exc_info[0]:
                raise err

    def finish(self, keep):
        """All optimizer readers have finished. Retain only the reference."""
        self.drop(*(t for t in self.live.values() if t is not keep))
        self.slots.clear()

    def join(self):
        self.dma.synchronize()
        self.stream.synchronize()

    def available(self):
        if not self.cache_enabled:
            return 0
        mem = xp.cuda
        return mem.mem_get_info(self.device)[0] + mem.memory_reserved(self.device) - mem.memory_allocated(self.device)

    def host(self, shape, dtype):
        """One page-aligned mapping per table. Tensor views retain their storage."""
        size = math.prod(shape)
        n = size * xp.empty((), dtype=dtype, device='cpu').element_size()
        if not n:
            return Table(self.device, xp.empty(shape, dtype=dtype, device='cpu'), 0)
        require_host(n)
        try:
            if hasattr(mmap, "MAP_PRIVATE") and hasattr(mmap, "MAP_ANONYMOUS"):
                mem = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            else:
                mem = mmap.mmap(-1, n)
        except (MemoryError, OSError) as exc:
            raise HostMemoryShortage(f"main memory mapping failed ({exc})") from exc
        h = xp.frombuffer(mem, dtype=dtype, count=size).view(shape)
        p = h.data_ptr()
        with xp.cuda.device(self.device):
            try:
                _mapping(self.driver.cuMemHostRegister(p, n, 2), "registration")  # CU_MEMHOSTREGISTER_DEVICEMAP
            except BaseException:
                del h
                mem.close()
                raise
            try:
                addr = int(_mapping(self.driver.cuMemHostGetDevicePointer(p, 0), "address lookup"))
            except BaseException:
                try:
                    _checked(self.driver.cuMemHostUnregister(p))
                finally:
                    del h
                    mem.close()
                raise
        if xp.native():
            h._pin = mem
        self.live[p] = t = Table(self.device, h, addr)
        self.reserved += n
        self.peak = max(self.peak, self.reserved)
        return t

    def check_pending(self, graph, links, targets):
        """Before allocating any targets, include every pending graph table.

        Indices, probabilities and the feature table are already resident.
        In the worst case every near edge is one-way: two weight bytes,
        a one-way flag, four source bytes and two reverse weight bytes.
        A far edge has a four-byte source and one byte for the level,
        plus a four-byte destination if we have not yet mapped it.
        """
        extra = 9 * graph.N * graph.k
        if links.levels:
            width = 5 if isinstance(links.to, Table) else 9
            extra += width * math.prod(links.to.shape)
        require_host(targets + extra)

    def save(self, x):
        t = self.host(x.shape, x.dtype)
        t.host.copy_(x, non_blocking=x.is_cuda)
        return t

    def _drop(self, t):
        p = t.host.data_ptr()
        if p and self.live.get(p) is t:
            _checked(self.driver.cuMemHostUnregister(p))
            del self.live[p]
            if xp.native():
                t.host._pin = None
            self.reserved -= len(t) * t.width
            t.addr = 0

    def drop(self, *tables):
        self.join()
        with xp.cuda.device(self.device):
            for t in tables:
                self._drop(t)

    def consume(self, pages, visit):
        """Copy and consume pages in row order. Only `visit` uses the map."""
        if xp.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError('Transfer and consumer must use the same CUDA stream')
        for key, src, total in pages:
            if total > self.capacity:
                visit(*key, [Pointer(t.device, t.data_ptr() + a) for t, a, b in src])
                continue
            slot = self.index % len(self.slots)
            buf = self.slots[slot]
            if buf is None:
                self.slots[slot] = buf = xp.empty(self.capacity, device=self.device, dtype=xp.uint8)
                self.after[slot].record(self.stream)
            self.dma.wait_event(self.after[slot])
            tip, args = 0, []
            with xp.cuda.stream(self.dma):
                for t, a, b in src:
                    if t.copy is not None:
                        args.append(Pointer(t.device, t.data_ptr() + a))
                        continue
                    dst = buf[tip:tip+b-a]
                    if len(dst):
                        dst.copy_(t.host.view(-1).view(xp.uint8)[a:b], non_blocking=True)
                    # The far-link decoder uses a nonzero level address as
                    # the format tag even on pages with no incoming links.
                    args.append(dst if len(dst) else buf)
                    tip += align(b-a)
                self.before[slot].record(self.dma)
            self.stream.wait_event(self.before[slot])
            visit(*key, args)
            self.after[slot].record(self.stream)
            self.index += 1
            self.sent += tip


    def solve(self, run):
        """Prefer to keep the high-traffic forward ids for random proposals.

        This is not an admission check. The guess only governs *copies*;
        the unmodified host originals remain valid throughout. Under memory
        pressure release them and start the same solver from its exact inputs.
        """
        self.speculative = False

        def attempt(Y, graph, links, **kw):
            tables = [graph.idx] + ([links.to] if links.levels else [])
            space = self.id_space(len(Y), kw['grid_size'])
            plan = []
            for table in tables:
                size = len(table)*table.width
                if size <= space:
                    plan.append(table)
                    space -= size
            if plan:
                try:
                    for table in plan:
                        table.copy = table[:]
                    # Y is mutable. Every run creates its own seeded moves,
                    # repulsion, velocity and gains.
                    return run(Y.clone(), graph, links, **kw)
                except RuntimeError as exc:
                    if not allocation_failure(exc):
                        raise
                    self.join()
                finally:
                    for table in plan:
                        table.copy = None
                xp.cuda.empty_cache()
            return run(Y, graph, links, **kw)
        return attempt

    def id_space(self, n, grid_size):
        from ._moves import _TRIES
        from ._repulsion_cuda import _MAX_MESH
        # Reserve room for the nominal mesh's eight real planes, the
        # working map vectors and proposal buffers (displacements,
        # per-row and per-piece changes, winners and selector scratch).
        side = 2*max(_MAX_MESH, int(grid_size or 0))
        planes = 8*4*side**2
        vectors = n*(24*8 + _TRIES*4*4)
        return self.available() - planes - vectors


def allocation_failure(exc):
    return xp.allocation_error(exc) or any(
        s in str(exc).lower() for s in ('cufft_alloc_failed', 'out of memory', 'cuda_error_out_of_memory')
    )


def align(n):
    return ((n + 127) // 128) * 128


class Blocks:
    """Immutable transfer plan. A split is always between two distinct rows."""

    def __init__(self, pool, forward, ptr, reverse):
        self.pool = pool
        self.pages = []
        n = len(ptr) - 1
        fixed = sum(t.width for t in forward)
        extra = sum(t.width for t in reverse)
        limit = max(1, pool.capacity // (fixed + extra * len(reverse[0]) // n))
        ends = ptr[::limit].contiguous().tolist()
        if n % limit:
            ends.append(int(ptr[-1]))

        def plan(a, b, i, j):
            chunks = ([(x, a*x.width, b*x.width) for x in forward] +
                      [(x, i*x.width, j*x.width) for x in reverse])
            total = sum(align(r-l) for _, l, r in chunks)
            if total > pool.capacity and b-a > 1:
                mid = (a+b) // 2
                pos = int(ptr[mid])
                plan(a, mid, i, pos)
                plan(mid, b, pos, j)
            else:
                self.pages.append(((a, b-a), chunks, total))

        for begin, i, j in zip(range(0, n, limit), ends, ends[1:]):
            plan(begin, min(n, begin+limit), i, j)
        plan = None

    def each(self, visit):
        self.pool.consume(self.pages, visit)


# Stable transpose in source order. A full transpose sort would keep all
# N*k keys, permutations and temporaries on the device. Sort one source
# stripe at a time, and append each target run to its previous runs. The
# global positions are int64; local offsets in a stripe fit a signed int.
_BACK = r"""
extern "C" __global__ void counts(const int* to, const unsigned char* solo,
        unsigned long long* counts, int n, int k) {
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (p<(long long)n*k && (!solo || solo[p])) atomicAdd(&counts[to[p]],1ULL);
}
extern "C" __global__ void runs(const int* dest, long long* cursor, int n, int after) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=n) return;
    int i=dest[p];
    if (after) {
        if (p==n-1 || dest[p+1]!=i) cursor[i]+=p+1;
    } else if (!p || dest[p-1]!=i) cursor[i]-=p;
}
extern "C" __global__ void scatter(const int* dest, const long long* cursor,
        const long long* local, const unsigned short* code, int* reverse, void* tag,
        int n, int first, int k, int s) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=n) return;
    long long idx=cursor[dest[p]]+p;
    int id=local[p];
    reverse[idx]=first+id/k;
    if (code) ((unsigned short*)tag)[idx]=code[p];
    else ((unsigned char*)tag)[idx]=(id%k)/s;
}
"""


def _transpose(pool, to, *, flags=None, prob=None, stride=1):
    from ._graph_cuda import _encode, _decode
    from ._opt_cuda import _launch_ex

    def launch(name, tensors, shape, total):
        if total and not _launch_ex(_BACK, name, tensors, shape, (total+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")

    n, k = to.shape
    dev = to.device
    ptr = xp.zeros(n+1, device=dev, dtype=xp.int64)
    cursor = xp.zeros(n, device=dev, dtype=xp.int64)
    launch(b"counts", (to, flags, cursor), (n, k), n*k)
    xp.cumsum(cursor, 0, out=ptr[1:])
    length = int(ptr[-1])
    # A source stripe contributes a sorted run per target. Appending these
    # runs visits each edge once, both in memory and from mapped storage.
    def storage(kind):
        if pool is None:
            return xp.empty(length, dtype=kind, device=dev)
        return pool.host((length,), kind)

    rev = storage(xp.int32)
    tag = storage(xp.int16 if flags is not None else xp.uint8)
    def scatter(a_rev, a_tag):
        cursor.copy_(ptr[:-1])
        # bound sorting scratch, local indices and synchronisation overhead
        limit = 1 << 24
        step = max(1, (limit if pool is None else min(limit, pool.capacity // 8)) // k)
        for a in range(0, n, step):
            def stripe(x):
                if pool is None:
                    return x[a:a+step].view(-1)
                return x.host[a:a+step].view(-1).to(dev, non_blocking=True)
            targets = stripe(to)
            codes = None
            if flags is not None:
                mask = stripe(flags)
                sel = mask.nonzero().flatten()
                targets, order = targets[sel].sort(stable=True)
                src = sel[order]
                p = stripe(prob)
                codes = _encode(0.5 * _decode(p[src]))
            else:
                targets, src = targets.sort(stable=True)
            m = len(targets)
            # Translate the start of each run to its global destination. Then
            # return to absolute offsets, ready for the next source stripe.
            launch(b"runs", (targets, cursor), (m, 0), m)
            launch(b"scatter", (targets, cursor, src, codes, a_rev, a_tag), (m, a, k, stride), m)
            launch(b"runs", (targets, cursor), (m, 1), m)
        if not xp.equal(cursor, ptr[1:]):
            raise RuntimeError("Incorrect reverse-edge counts")

    if pool is None:
        scatter(rev, tag)
        return ptr, rev, tag

    # Stripe sorts append to many destination rows. When there is room,
    # scatter onto the device and issue two contiguous host writes instead
    # of one remote transaction for nearly every appended id and tag.
    scratch = min(to.numel(), pool.capacity // 8)
    if length*(rev.width+tag.width) + scratch*64 <= pool.available():
        r = t = None
        try:
            r = xp.empty(length, device=dev, dtype=rev.host.dtype)
            t = xp.empty(length, device=dev, dtype=tag.host.dtype)
            scatter(r, t)
        except RuntimeError as exc:
            if not allocation_failure(exc):
                raise
        else:
            rev.host.copy_(r, non_blocking=True)
            tag.host.copy_(t, non_blocking=True)
            return ptr, rev, tag
        del r, t
        xp.cuda.empty_cache()
    scatter(rev, tag)
    return ptr, rev, tag


def table(pool, x):
    return x if isinstance(x, Table) else pool.save(x)


def close_graph(graph, pool):
    """Symmetrise in the same arithmetic as the in-core graph, then transpose."""
    n, k = graph.N, graph.k
    dev = pool.device
    idx, prob = table(pool, graph.idx), table(pool, graph.p)
    graph.w = pool.host((n, k), xp.int16)
    solo = pool.host((n, k), xp.bool)
    # Pair comparisons revisit both rows; read directly from mapped host
    # storage only when a second copy of the table cannot fit.
    first = graph.idx if xp.is_tensor(graph.idx) and graph.idx.is_cuda else idx
    second = graph.p if xp.is_tensor(graph.p) and graph.p.is_cuda else prob
    pool.join()
    if first is idx and pool.borrow(6*n*k + pool.capacity):
        first, second = idx[:], prob[:]
    graph._run(b"symmetrise", (first, second, graph.w, solo, xp.tensor([n*k], device=dev)),
               (k,), (n*k+255)//256, 256)
    graph.idx, graph.p = idx, None
    del first, second
    graph.ptr, graph.rev, graph.rev_w = _transpose(pool, idx, flags=solo, prob=prob)
    pool.drop(prob, solo)
    graph.held()
    graph.blocks = Blocks(pool, (graph.idx, graph.w), graph.ptr, (graph.rev, graph.rev_w))


def close_links(links, pool):
    if links.levels:
        links.to = table(pool, links.to)
        links.ptr, links.rev, links.rev_level = _transpose(pool, links.to, stride=links.s)
        links.blocks = Blocks(pool, (links.to,), links.ptr, (links.rev, links.rev_level))


_READ = r"""
extern "C" __global__ void gather(const float* src, const long long* which,
                                  float* dst, int n, int d) {
    long long i=(long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i<(long long)n*d) dst[i]=src[which[i/d]*d + i%d];
}
"""


class Rows:
    """Read-only normalized features after ingestion. A mapped gather obeys
    the same row order as `index_select`; the result, not the table, is a
    device tensor. Dense repeated access can cache the very same bytes.
    """

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def __init__(self, pool, shape):
        self.pool, self.device = pool, pool.device
        self.dtype = xp.float32
        self.shape = shape
        self.source = pool.host(shape, self.dtype)
        self.index = self.cache = None

    def __len__(self):
        return self.shape[0]

    def data_ptr(self):
        if self.index is not None:
            raise ValueError("Expected physically ordered rows")
        return (self.source if self.cache is None else self.cache).data_ptr()

    def __setitem__(self, sl, data):
        self.source.host[sl].copy_(data, non_blocking=True)

    def select(self, rows):
        self.index = rows if self.index is None else self.index[rows]
        self.shape = len(rows), self.shape[1]
        return self

    def __getitem__(self, index):
        from ._opt_cuda import _launch_ex
        if self.index is not None:
            index = self.index[index]
        if self.cache is not None:
            return self.cache[index]
        if isinstance(index, slice):
            return self.source[index]
        shape = index.shape
        which = index.reshape(-1).long().contiguous()
        n, d = len(which), self.shape[1]
        out = xp.empty((n, d), device=self.device, dtype=self.dtype)
        if n and not _launch_ex(_READ, b"gather", (self.source, which, out), (n, d), (n*d+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        return out.view(*shape, d)

    def index_select(self, dim, index):
        if dim != 0:
            raise ValueError("Expected a gather of whole rows")
        return self[index]

    def reorder(self, order):
        sorted_rows = self.pool.host(self.shape, self.dtype)
        step = max(1, self.pool.capacity // sorted_rows.width)
        for a in range(0, len(order), step):
            sorted_rows.host[a:a+step].copy_(self[order[a:a+step]], non_blocking=True)
        self.pool.drop(self.source)
        self.source, self.index = sorted_rows, None

    def prepare(self, links):
        """Reserve the code, ticket and queue workspaces before caching X."""
        n, d = self.shape
        pitch = ((d+63)//64)*64
        # List labels and permutations, ticket and inverse, sort scratch,
        # neighbor tickets, coded vectors with bounds, and the hit buffers.
        work = n*(pitch+16+8*12+4*links) + 16*self.pool.capacity
        if self.pool.borrow(n*self.source.width + work):
            self.cache = self.source[:]


def _head(x, k, step):
    n = len(x)
    result = xp.empty((n, k), device=x.device, dtype=x.host.dtype)
    for a in range(0, n, step):
        result[a:a+step].copy_(x[a:a+step][:, :k])
    return result


def host_memory_need(n, d, k_local=15, n_macro=None, *, depths=_MAX_BLEND_DEPTHS):
    """Estimated host main memory in bytes needed to stream an (n, d) fit.

    Accounts for normalized float32 features, peak symmetrization/transpose near-graph
    tables (idx, p, w, solo, rev, rev_w), far-link tables (to, rev, rev_level), and
    multi-level quantized global patch-target codes. A standalone estimate
    must plan for every possible level. A two-phase allocation first plans
    the common pooled level, then checks the actual hierarchy in full.
    """
    from ._far_links import level_sizes
    k_eff = min(int(k_local), max(1, int(n) - 1))
    k_shell = min(4 * k_eff, max(1, int(n) - 1))
    depth, count = level_sizes(int(n), k_eff)
    if n_macro is None:
        n_macro = min(512, max(16, int(round(math.sqrt(max(int(n), 1))))))
    x_bytes = int(n) * int(d) * 4
    graph_peak = int(n) * k_shell * 15       # idx(4)+p(2)+w(2)+solo(1)+rev(4)+rev_w(2)
    link_bytes = int(n) * depth * count * 9  # to(4)+rev(4)+rev_level(1)
    target_bytes = depths * ((int(n) + 255) // 256 * 256) * ((int(n_macro) + 3) // 4 * 4)
    return max(2 * x_bytes, x_bytes + graph_peak + link_bytes + target_bytes)


def possible_reason(n, d, device, grid_size, k_local=15, n_macro=None, main_memory=None, *, depths=_MAX_BLEND_DEPTHS):
    """Check whether GPU non-pageable map state and host main memory can hold streamed tables.

    Returns (ok, reason) where reason is None if ok, else names GPU memory or main memory.
    """
    from ._screen import supported
    if not supported(n, d, device):
        return False, None
    side = 1024 if grid_size is None else max(8, int(grid_size))
    # The caller already released the allocator's available cache.
    # A split slab still pinned by another tensor is not free memory.
    gpu_free = xp.cuda.mem_get_info(device)[0]
    gpu_need = 3 * n * 2 * 4 + (2 * side) ** 2 * 4
    if gpu_need > gpu_free:
        return False, f"all {n:,} rows need at least {gpu_need / 2**30:.1f} GB of GPU memory even when streamed, {gpu_free / 2**30:.1f} GB are free"
    host_need = host_memory_need(n, d, k_local=k_local, n_macro=n_macro, depths=depths)
    if main_memory is None:
        from .meridian import free_memory
        main_memory = free_memory()
    if host_need > main_memory:
        return False, f"all {n:,} rows need about {host_need / 2**30:.1f} GB of main memory for streaming, {main_memory / 2**30:.1f} GB are free"
    return True, None


def possible(n, d, device, grid_size, k_local=15, n_macro=None, main_memory=None):
    """Boolean admission check for streamed full-row GPU fits."""
    ok, _ = possible_reason(n, d, device, grid_size, k_local=k_local, n_macro=n_macro, main_memory=main_memory)
    return ok
