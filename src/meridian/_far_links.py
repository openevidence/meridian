"""Links of a row to rows far beyond its nearest neighbours: samples of its neighbourhoods at wider scales (2-D maps)."""
from __future__ import annotations

import math

from . import _arrays as xp

from ._edge_storage import _VIEWS
from ._graph_cuda import _FIRST_LISTS, _squared_distances
from ._kernel import flat
from ._opt_cuda import _launch_ex

_STEP = 4.0
_W_SCALE = 1.0 / 6.0
_ENOUGH = 4.0
_TEAM = 4

_SRC = flat(_VIEWS + r"""
extern "C" __global__ void team_mates(const float* __restrict__ X, const int* __restrict__ list, const int* __restrict__ start, const int* __restrict__ near,
    const int* __restrict__ member, const int* __restrict__ member_ticket, const int* __restrict__ ticket, const int* __restrict__ patch, const float* __restrict__ stretch2, int* __restrict__ to,
    const int N, const int D, const int n_near, const int first, const float enough, const int n_team, const int s, const int offset, const int m, const int n_patch) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const long long i = member[r];
    float best[64];
    int id[64];
    for (int a = 0; a < s; ++a) { best[a] = __int_as_float(0x7f800000); id[a] = (int)i; }
    const long long team = (long long)ticket[i] * n_team / N;
    const int lo = (int)((team * N + n_team - 1) / n_team), hi = (int)(((team + 1) * N + n_team - 1) / n_team);
    const float* x = X + i * D;
    float seen = 0.f;
    for (int a = 0; a < n_near && (a < first || seen < enough); ++a) {
        const int l = near[(long long)list[i] * n_near + a], end = start[l + 1];
        seen += (float)(end - start[l]);
        int p = start[l], q = end;
        while (p < q) { const int mid = p + (q - p) / 2; if (member_ticket[mid] < lo) p = mid + 1; else q = mid; }
        for (; p < end && member_ticket[p] < hi; ++p) {
            const int c = member[p];
            if (c == i) continue;
            const float* z = X + (long long)c * D;
            float d = 0.f;
            for (int b = 0; b < D; ++b) { const float e = x[b] - z[b]; d += e * e; }
            if (stretch2) d *= stretch2[(long long)patch[i] * n_patch + patch[c]];
            if (d >= best[s - 1]) continue;
            int b = s - 1;
            for (; b > 0 && best[b - 1] > d; --b) { best[b] = best[b - 1]; id[b] = id[b - 1]; }
            best[b] = d; id[b] = c;
        }
    }
    for (int a = 0; a < s; ++a) to[i * m + offset + a] = id[a];
}
extern "C" __global__ void attract_far(const float2* __restrict__ Y, const void* __restrict__ to,
        const unsigned char* __restrict__ high, const long long* __restrict__ ptr, const int* __restrict__ rev,
        const unsigned char* __restrict__ level, const float* __restrict__ weight, const float* __restrict__ width2,
        float2* __restrict__ out, float* __restrict__ mass, const int* span,
        int n, int m, int s, float scale, int first, int last, int begin) {
    constexpr int W = LINK_LANES;
    int lane = threadIdx.x % W;
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / W;
    unsigned mask = __ballot_sync(0xffffffffu, i < n);
    if (i >= n) return;
    if (span) {
        first = span[0] * s;
        last = span[1] * s;
    }
    if (last == first) {
        if (!lane) {
            out[i + begin] = make_float2(0.f, 0.f);
            if (mass) mass[i + begin] = 0.f;
        }
        return;
    }
    Distant d = {to, high, rev, level};
    long long row = i + begin;
    float2 y = Y[row];
    float fx = 0.f, fy = 0.f, sum = 0.f;
    #pragma unroll 2
    for (int r = first + lane; r < last; r += W) {
        int l = r / s;
        float a = (0.5f / s) * weight[l];
        if (a == 0.f) continue;
        float2 q = Y[d.forward(i * m + r)];
        float dx = y.x - q.x, dy = y.y - q.y, c = a / (width2[l] + (dx * dx + dy * dy) * FLAT);
        fx += c * dx; fy += c * dy; sum += a;
    }
    long long base = ptr[begin], end = ptr[row + 1] - base;
    #pragma unroll 2
    for (long long r = ptr[row] - base + lane; r < end; r += W) {
        int l = d.scale(r);
        float a = (0.5f / s) * weight[l];
        if (a == 0.f) continue;
        float2 q = Y[d.source(r)];
        float dx = y.x - q.x, dy = y.y - q.y, c = a / (width2[l] + (dx * dx + dy * dy) * FLAT);
        fx += c * dx; fy += c * dy; sum += a;
    }
    #pragma unroll
    for (int step = W / 2; step; step /= 2) {
        fx += __shfl_xor_sync(mask, fx, step, W);
        fy += __shfl_xor_sync(mask, fy, step, W);
        sum += __shfl_xor_sync(mask, sum, step, W);
    }
    if (!lane) {
        out[row] = make_float2(fx * scale, fy * scale);
        if (mass) mass[row] = sum;
    }
}
""".replace("LINK_LANES", str(_TEAM)))


def level_sizes(N: int, k: int) -> tuple[int, int]:
    levels = max(0, math.floor(math.log(N / (4.0 * k), _STEP) + 1e-9))
    return levels, math.ceil(k / max(levels, 1))


class FarLinks:
    """X: rows in the order of their inverted lists; lists: the list of every row."""

    @xp.no_grad()
    def __init__(self, X, lists: xp.Tensor, k: int, *, seed: int, patch: xp.Tensor | None = None,
                 stretch: xp.Tensor | None = None, defer_reverse: bool = False):
        (N, D), dev = X.shape, X.device
        self.N, self.k = N, k
        self.high = None
        self.levels, self.s = level_sizes(N, k)
        if self.levels == 0:
            return
        if self.s > 64:
            raise ValueError(f"FarLinks supports at most s=64 links per level (got s={self.s} for N={N}, k={k})")
        s = self.s
        self.to = xp.empty((N, self.levels * s), device=dev, dtype=xp.int32)
        size = xp.bincount(lists)
        start = xp.zeros(len(size) + 1, device=dev, dtype=xp.int32)
        start[1:] = size.cumsum(0)
        center = xp.zeros((len(size), D), device=dev, dtype=xp.float64)
        step = max(1, (1 << (25 if dev.type == "cuda" else 20)) // D)
        for a in range(0, N, step):
            block = X[a:a + step]
            center.index_add_(0, lists[a:a + step], block if xp.native() else block.double())
            del block
        center /= size.clamp_min(1)[:, None]
        n_near = min(len(size), _FIRST_LISTS + 4 * math.ceil(_ENOUGH * self.reach * len(size) / N))
        n_patch, stretch2 = 0, None
        if stretch is not None:
            n_patch, stretch2, patch = len(stretch), stretch.float().square().contiguous(), patch.to(xp.int32)
            of_list = xp.bincount(lists * n_patch + patch, minlength=len(size) * n_patch).view(-1, n_patch).argmax(1)
        near = []
        for a, d2 in _squared_distances(center, center):
            if stretch is not None:
                d2 *= stretch2[of_list[a:a + len(d2)]][:, of_list]
            near.append(d2.masked_fill_(size == 0, float("inf")).topk(n_near, largest=False).indices.to(xp.int32))
        near = xp.cat(near)
        ticket = xp.randperm(N, generator=xp.Generator(device=dev).manual_seed(int(seed) + 41), device=dev)
        member = (lists * N + ticket).argsort()
        if dev.type == "cuda" and stretch is None:
            from ._tickets import mates
            table_t = (lists.to(xp.int32), start, near.contiguous(), member.to(xp.int32), ticket[member].to(xp.int32))
            del member, ticket
            lvl_specs = []
            for l in range(1, self.levels + 1):
                rows = 4.0 * k * _STEP ** l
                lvl_specs.append((N, D, n_near, _FIRST_LISTS, _ENOUGH * rows, max(1, round(rows / s)), s, (l - 1) * s, self.levels * s))
            mates(X, table_t, self.to, lvl_specs)
            del table_t
        else:
            from ._affine import AffineRows
            X_dense = X[:N] if isinstance(X, AffineRows) else X
            table = (lists.to(xp.int32), start, near.contiguous(), member.to(xp.int32), ticket[member].to(xp.int32),
                     ticket.to(xp.int32), None if stretch is None else patch, stretch2)
            del member, ticket
            for l in range(1, self.levels + 1):
                rows = 4.0 * k * _STEP ** l
                if not _launch_ex(_SRC, b"team_mates", (X_dense, *table, self.to),
                                  (N, D, n_near, _FIRST_LISTS, _ENOUGH * rows, max(1, round(rows / s)), s, (l - 1) * s, self.levels * s, n_patch),
                                  (N + 255) // 256, 256):
                    raise RuntimeError("CUDA kernel launch failed")
            del table
        # Both the initial lists and a rebuild in the geodesic metric
        # must end up in the same address space as the rest of the graph.
        if defer_reverse:
            from ._stream import Rows
            if isinstance(X, Rows):
                self.to = X.pool.save(self.to)
        else:
            self._reverse()

    def _reverse(self, step: int = 1 << 24) -> None:
        if self.to.device.type == "cpu":
            from ._host.ops import transpose
            self.ptr, self.rev, self.rev_level = transpose(self.to, per_level=self.s)
            return
        if xp.native():
            from ._stream import _transpose
            self.ptr, self.rev, self.rev_level = _transpose(None, self.to, stride=self.s)
            return
        N, m, to = self.N, self.to.shape[1], self.to.view(-1)
        count = xp.zeros(N, device=to.device, dtype=xp.int64)
        for a in range(0, len(to), step):
            count += xp.bincount(to[a:a + step], minlength=N)
        self.ptr = xp.zeros(N + 1, device=to.device, dtype=xp.int64)
        self.ptr[1:] = count.cumsum(0)
        self.rev = xp.empty(len(to), device=to.device, dtype=xp.int32)
        self.rev_level = xp.empty(len(to), device=to.device, dtype=xp.uint8)
        j0 = 0
        while j0 < N:
            j1 = min(N, max(int(xp.searchsorted(self.ptr, self.ptr[j0] + step, right=True)) - 1, j0 + 1))
            e = xp.cat([((to[a:a + step] >= j0) & (to[a:a + step] < j1)).nonzero().squeeze(1) + a for a in range(0, len(to), step)])
            e = e[to[e].argsort(stable=True)]
            a = int(self.ptr[j0])
            self.rev[a:a + len(e)] = xp.div(e, m, rounding_mode="floor").to(xp.int32)
            self.rev_level[a:a + len(e)] = xp.div(e % m, self.s, rounding_mode="floor").to(xp.uint8)
            j0 = j1

    def compact(self) -> None:
        if not self.levels or self.N > 1 << 24 or self.to.dtype != xp.int32:
            return
        if self.to.device.type == "cpu":
            # A reverse address and a four-bit scale fit in 24 bits. Only
            # pack after the transpose, once the solver owns both tables.
            from . import _host
            if _host.available() and self.N <= 1 << 20 and self.levels <= 16:
                low = xp.empty_like(self.to, dtype=xp.int16)
                back = xp.empty_like(self.rev, dtype=xp.int16)
                tag = xp.empty(self.to.numel() + len(self.rev), device=self.to.device, dtype=xp.uint8)
                args = self.to, self.rev, self.rev_level, low, back, tag
                if _host.run("fold_far", args, (self.levels,)):
                    self.to, self.rev, self.rev_level = low, back, tag
            return
        step = 1 << 24
        for a in range(0, len(self.rev), step):
            self.rev[a:a + step].bitwise_or_(self.rev_level[a:a + step].int() << 24)
        self.rev_level = None
        if self.N > 1 << 16:
            self.high = xp.empty_like(self.to, dtype=xp.uint8)
            for a in range(0, len(self.to), step // self.to.shape[1]):
                end = a + step // self.to.shape[1]
                self.high[a:end] = self.to[a:end] >> 16
        self.to = self.to.short()

    def arrays(self):
        return (self.to, self.high, self.ptr, self.rev, self.rev_level)

    def select(self, row, column):
        if hasattr(self, "blocks"):
            from ._edge_storage import _run
            ids = xp.empty_like(row, dtype=xp.int32)
            _run(b"select_rows", (self.to, self.rev_level, None, None, row.int().contiguous(),
                                 column.long().contiguous(), ids), (len(row), self.to.shape[1]), len(row))
            return ids
        ids = self.to[row, column]
        if self.to.device.type == "cpu" and self.to.dtype == xp.int16:
            high = self.rev_level[row * self.to.shape[1] + column].int()
            return (ids.int() & 65535) | (high << 16)
        if self.rev_level is None:
            ids = ids.int() & 65535
            if self.high is not None:
                ids |= self.high[row, column].int() << 16
        return ids

    @property
    def reach(self) -> float:
        return 4.0 * self.k * _STEP ** self.levels

    def matching(self, count: float) -> list[float]:
        level = min(max(math.log(max(count, 1.0) / (4.0 * self.k), _STEP), 0.0), float(self.levels))
        return [max(0.0, 1.0 - abs(l - level)) for l in range(1, self.levels + 1)]

    def passed(self, count: float) -> list[tuple[float, float]]:
        reach = [4.0 * self.k * _STEP ** l for l in range(1, self.levels + 1)]
        full = _W_SCALE * math.log(_STEP, 4.0)
        return [(full * min(max(math.log(r / count, _STEP), 0.0), 1.0), math.sqrt(r / count)) for r in reach]

    def attract(self, Y: xp.Tensor, weights: list[float], out: xp.Tensor, mass: xp.Tensor | None = None, widths: list[float] | None = None) -> None:
        w = xp.tensor(weights, device=Y.device, dtype=xp.float32)
        w2 = xp.ones_like(w) if widths is None else xp.tensor(widths, device=Y.device, dtype=xp.float32).square_()
        if Y.device.type == "cuda":
            active = [i for i, w_i in enumerate(weights) if w_i != 0.0]
            first = active[0] if active else 0
            last = active[-1] + 1 if active else 0
            self.device_pull(Y, w, w2, out, mass, first, last)
        else:
            if not _launch_ex(_SRC, b"attract_far", (Y, self.to, self.ptr, self.rev, self.rev_level, w, w2, out, mass),
                              (self.N, self.to.shape[1], self.s, 4.0 / self.N), (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")

    def device_pull(self, Y, w, w2, out, mass, first, last, span=None):
        """Apply weights already on the stream to a contiguous span of levels."""
        first, last = first * self.s, last * self.s

        def pull(begin, count, arrays):
            if not _launch_ex(_SRC, b"attract_far", (Y, *arrays, w, w2, out, mass, span),
                              (count, self.to.shape[1], self.s, 4.0 / self.N, first, last, begin),
                              (count * _TEAM + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        if hasattr(self, "blocks"):
            def apply(begin, count, buffers):
                to, rev, level = buffers
                pull(begin, count, (to, None, self.ptr, rev, level))
            self.blocks.each(apply)
        else:
            pull(0, self.N, self.arrays())
