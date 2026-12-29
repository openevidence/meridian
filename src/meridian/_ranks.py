"""The end of an update: every new row moves among the rows of a finished map, which stay where they are, so that its nearest rows in the data are its nearest rows on the map, for neighbourhoods of several
sizes at once.

The recall of row i at size s is the share of its s nearest rows that are among the s nearest on the map. Row j is among them if the disc around i that holds s rows
reaches it. With u = |y_i - y_j|^2 / R^2, R the present radius of that disc, the chance of it is I(s, s) at 1 / (1 + u), the regularised incomplete beta function: the
areas of two discs with s rows each are Gamma(s) variables where the density is even. For s = 1 it is 1 / (1 + u). An update ends with an
ascent of the mean of these recalls, all sizes weighted alike.

The gradient has two parts. Neighbours near the edge of a disc are pulled inwards. The rows that stand at the edge, which determine R, are pushed outwards by the same
amount, so that neighbours take the places of strangers. Neighbours well inside a disc and those far out of reach feel nothing.

Ranks do not keep two rows apart that have the same neighbours: the best place of one is that of the other. What is raised is therefore the mean recall plus a thousandth of
the entropy of the map, which for a scatter of points is the mean of log r^2, r the distance of a row from the nearest one. In the gradient this is a push of constant
strength at the size 1. It grows as 1 / r, so that no two rows meet.

A row moves by a share |f| / (1 + |f|) of the longest step, f being its force in units of its own disc. On real data and on sheets the median force is about 0.4 at first
and 0.2 later. In noise, where hardly a neighbour is within reach, it is 5 to 15 times weaker.
"""
from __future__ import annotations

import math

from . import _arrays as xp

from ._cuda import WARP, capacity
from ._map_tree import MapTree
from ._opt_cuda import _launch_ex

_STEPS = 2.0 / 7.0      # of the ascent, for every epoch of the optimisation before
_RATE = 0.3            # longest first step in radii of the disc that holds k rows; the steps shrink to 0
_LISTS = 8             # searches for the rows that are nearest on the map, evenly spaced
_PER = 4               # rows that stand for the edge of a disc with more than k rows
_ENTROPY = 1e-3        # weight of the entropy of the map beside the mean recall: small, but no two rows may end on one place

_SRC = r"""
// Powers of the recall kernel, accumulated from the least significant bit up.
__device__ __forceinline__ float slope(float u, float p, int size) {
    float t = 4.f / (u + 2.f + 1.f / u);
    for (int e = size; e; e >>= 1, t *= t) if (e & 1) p *= t;
    return p;
}

// Use every lane both as an edge and as a contributor to the disc
// total. Only the order of additions depends on the parallel layout.
constexpr unsigned full = 0xffffffffu;
__device__ __forceinline__ float total(float value) {
    #pragma unroll
    for(int k=16; k; k>>=1) value+=__shfl_xor_sync(full,value,k);
    return value;
}
extern "C" __global__ void rank_warp(const float* __restrict__ Y, const int* __restrict__ T, const int* __restrict__ W, const int* __restrict__ ladder, const float* __restrict__ share,
    const int* __restrict__ rank, const float* __restrict__ weight, float* __restrict__ g, float* __restrict__ radius, const int N, const int first, const int m, const int w, const int near, const int sizes, const int middle, const float entropy) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= N) return;
    const float x = Y[2LL * (first + i)], y = Y[2LL * (first + i) + 1];
    int j = lane < w ? W[(long long)i * w + lane] : 0;
    float dx = x - Y[2LL * j], dy = y - Y[2LL * j + 1], d = fmaxf(dx * dx + dy * dy, 1e-30f);
    // All-pairs order is a stable permutation in one warp. Equal
    // scores prefer the smaller original column number.
    int position=0;
    for (int h=0; h<near; ++h) {
        float peer=__shfl_sync(full,d,h);
        position+=peer<d || (peer==d && h<lane);
    }
    __shared__ int perm[4][32];
    perm[threadIdx.x>>5][lane<near ? position : lane]=lane;
    __syncwarp();
    int col=perm[threadIdx.x>>5][lane];
    j = __shfl_sync(full, j, col); d = __shfl_sync(full, d, col);
    dx = __shfl_sync(full, dx, col); dy = __shfl_sync(full, dy, col);
    const int t = lane < m ? T[(long long)i * m + lane] : 0;
    const float ux = x - Y[2LL * t], uy = y - Y[2LL * t + 1], len = fmaxf(ux * ux + uy * uy, 1e-30f);
    const int size = lane < sizes ? ladder[3 * lane] : 0;
    const int from = lane < sizes ? ladder[3 * lane + 1] : 0, to = lane < sizes ? ladder[3 * lane + 2] : 1;
    const float factor = lane < sizes ? share[lane] : 0.f, logd = logf(d);
    float mean = 0.f;
    for (int q = from; __any_sync(full, q < to); ++q) {
        float v = __shfl_sync(full, logd, q & 31);
        if (q < to) mean += v;
    }
    mean /= to - from;
    const float inverse = expf(-mean);
    if (lane == middle) radius[i] = expf(0.5f * mean);
    const float weight_q = lane < m ? weight[lane] : 0.f;
    const int rank_q = lane < m ? rank[lane] : 0x7fffffff;
    float pull = 0.f, back = 0.f;
    for (int z=sizes-1; z>=0; --z) {
        int k=__shfl_sync(full,size,z);
        int a=__shfl_sync(full,from,z), b=__shfl_sync(full,to,z);
        float u=len*__shfl_sync(full,inverse,z);
        float coef=__shfl_sync(full,factor,z)*weight_q;
        float p = k >= rank_q ? slope(u, coef, k) : 0.f;
        pull+=p;
        float held=total(p);
        if (z==0 && k==1) held+=entropy;
        if (lane>=a && lane<b) back+=held/(b-a);
    }
    pull/=len;
    float push=back/d;
    float fx=lane<m ? __fmul_rn(pull,ux) : 0.f;
    float fy=lane<m ? __fmul_rn(pull,uy) : 0.f;
    float bx=lane<w ? __fmul_rn(-push,dx) : 0.f;
    float by=lane<w ? __fmul_rn(-push,dy) : 0.f;
    if (lane<m && t>=first) {atomicAdd(g+2LL*(t-first),-fx);atomicAdd(g+2LL*(t-first)+1,-fy);}
    if (lane<w && j>=first) {atomicAdd(g+2LL*(j-first),-bx);atomicAdd(g+2LL*(j-first)+1,-by);}
    float ax=total(fx+bx), ay=total(fy+by);
    if (!lane) {atomicAdd(g+2LL*i,ax);atomicAdd(g+2LL*i+1,ay);}
}

extern "C" __global__ void rank_forces(const float* __restrict__ Y, const int* __restrict__ T, const int* __restrict__ W, const int* __restrict__ ladder, const float* __restrict__ share,
    const int* __restrict__ rank, const float* __restrict__ weight, float* __restrict__ g, float* __restrict__ radius, const int N, const int first, const int m, const int w, const int near, const int sizes, const int middle, const float entropy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x = Y[2 * (first + i)], y = Y[2 * (first + i) + 1];  // the rows before `first` stay where they are: no force on them is kept
    float s[COLUMNS], back[COLUMNS], inverse[SIZES], held[SIZES], fx = 0.f, fy = 0.f;
    int id[COLUMNS];
    for (int q = 0; q < w; ++q) {                                   // the first `near` in the order of their present distances
        const int j = W[(long long)i * w + q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], d = fmaxf(dx * dx + dy * dy, 1e-30f);
        int p = q;
        if (q < near) for (; p > 0 && s[p - 1] > d; --p) { s[p] = s[p - 1]; id[p] = id[p - 1]; }
        s[p] = d; id[p] = j;
        back[q] = 0.f;
    }
    for (int z = 0; z < sizes; ++z) {                               // R^2 of every size: the geometric mean of the squared distances of the rows at the edge
        const int from = ladder[3 * z + 1], to = ladder[3 * z + 2];
        float mean = 0.f;
        for (int q = from; q < to; ++q) mean += logf(s[q]);
        mean /= to - from;
        inverse[z] = expf(-mean); held[z] = 0.f;
        if (z == middle) radius[i] = expf(0.5f * mean);
    }
    for (int q = 0; q < m; ++q) {
        const int j = T[(long long)i * m + q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], d = fmaxf(dx * dx + dy * dy, 1e-30f);
        float pull = 0.f;
        for (int z = sizes - 1; z >= 0 && ladder[3 * z] >= rank[q]; --z) {
            const float u = d * inverse[z];
            float p = slope(u, share[z] * weight[q], ladder[3 * z]);
            pull += p; held[z] += p;
        }
        pull /= d;
        fx += pull * dx; fy += pull * dy;
        if (j >= first) { atomicAdd(g + 2 * (j - first), -pull * dx); atomicAdd(g + 2 * (j - first) + 1, -pull * dy); }
    }
    if (ladder[0] == 1) held[0] += entropy;
    for (int z = 0; z < sizes; ++z) { const int from = ladder[3 * z + 1], to = ladder[3 * z + 2]; for (int q = from; q < to; ++q) back[q] += held[z] / (to - from); }
    for (int q = 0; q < w; ++q) {
        const int j = id[q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], push = back[q] / s[q];
        fx -= push * dx; fy -= push * dy;
        if (j >= first) { atomicAdd(g + 2 * (j - first), push * dx); atomicAdd(g + 2 * (j - first) + 1, push * dy); }
    }
    atomicAdd(g + 2 * i, fx); atomicAdd(g + 2 * i + 1, fy);
}
extern "C" __global__ void rank_step(float* __restrict__ Y, float* __restrict__ g, const float* __restrict__ radius, const int N, const float typical, const float rate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float unit = fminf(radius[i], typical), x = g[2 * i] * unit, y = g[2 * i + 1] * unit;             // the row's own disc, but not one that is wider than usual
    const float step = rate * unit / (1.f + sqrtf(x * x + y * y));
    Y[2 * i] -= step * x; Y[2 * i + 1] -= step * y;
    g[2 * i] = g[2 * i + 1] = 0.f;
}
"""


def edge(size: int) -> tuple[int, int]:
    """The ranks, counted from 0, of the rows around the edge of a disc that holds `size` rows: from 2 / 3 to 4 / 3 of it."""
    return max(1, math.ceil(2 * size / 3)) - 1, max(1, 4 * size // 3)


def kept_ranks(k: int, known: int) -> tuple[list[int], list[float]]:
    """Which of the `known` nearest rows of every row the ascent uses, counted from 0, and what each counts: the first k, and every third of the others."""
    far = list(range(k + 1, known, 3)) if known - k > k else list(range(k, known))
    return list(range(min(k, known))) + far, [1.0] * min(k, known) + [(known - k) / max(len(far), 1)] * len(far)


def ladder(N: int, k: int, known: int, sizes: tuple[int, ...] | None = None) -> tuple[list[tuple[int, int, int]], list[int], int]:
    """The sizes (1, 2, 4, ... 4 k if not given), each with the columns of the rows at its edge; the ranks on the map that the columns stand for; and how many of them, the first, are ranked anew in every step."""
    sizes = sorted(set(sizes or (max(1, round(4 * k / 2**z)) for z in range(2 + math.ceil(math.log2(4 * k))))))
    ranked = min(edge(k)[1], N - 1)
    columns, steps = list(range(ranked)), []
    for s in sizes:
        if s >= N - 1 or s > known:
            continue
        a, b = edge(s)
        b = min(b, N - 1)
        if b > ranked:                                                                   # some rows stand for the edge
            some = list(range(a, b)) if b - a <= _PER else [a + int((q + 0.5) * (b - a) / _PER) for q in range(_PER)]
            a, b = len(columns), len(columns) + len(some)
            columns += some
        steps.append((s, a, b))
    return steps, columns, ranked


def source(steps: list, columns: list) -> str:
    # The full ladder counts down by halves from 4k; at least k columns
    # are ranked. Keep enough space for that whole tile and any custom list.
    width = capacity(len(columns))
    depth = max(len(steps), 2 + (4 * width - 1).bit_length())
    return f"#define COLUMNS {width}\n#define SIZES {depth}\n" + _SRC


class _Recall:
    """The recall of the last rows of a map, those from `first` on, at the sizes given or at all. near: their nearest rows in the data, those of kept_ranks(k, known)."""

    def __init__(self, near: xp.Tensor, first: int, k: int, known: int, sizes: tuple[int, ...] | None = None):
        self.rows, self.first, self.around, dev = len(near), first, None, near.device
        self.near = near.to(xp.int32).contiguous()
        self.sizes, self.columns, self.ranked = ladder(first + self.rows, k, known, sizes)
        if self.sizes:
            ints, floats = (lambda v: xp.tensor(v, device=dev, dtype=xp.int32)), (lambda v: xp.tensor(v, device=dev, dtype=xp.float32))
            ranks, weight = kept_ranks(k, known)
            share = [math.exp(math.lgamma(2 * s) - 2 * math.lgamma(s) - s * math.log(4.0)) / s for s, _, _ in self.sizes]
            self.fixed = ints(self.sizes), floats(share), ints(ranks) + 1, floats(weight)
            self.middle = max(z for z, (s, _, _) in enumerate(self.sizes) if s <= k)              # the size that gives a row its unit of length
            self.code, self.radius = source(self.sizes, self.columns), xp.empty(self.rows, device=dev)

    def search(self, Y: xp.Tensor) -> None:
        """The rows around every one of them on the map. A row is not its own neighbour."""
        if not self.first:
            self.around = MapTree(Y).nearest(None, max(self.columns) + 1, self.columns, self.around)
            return
        around = MapTree(Y).nearest(Y[self.first:].contiguous(), max(self.columns) + 2)
        own = around == xp.arange(self.first, self.first + self.rows, device=Y.device)[:, None]
        own[:, -1] |= ~own.any(1)
        self.around = around[~own].view(self.rows, -1)[:, self.columns].to(xp.int32).contiguous()

    def forces(self, Y: xp.Tensor, g: xp.Tensor, table=None) -> None:
        """Adds the downhill direction to g. table: the neighbours in the layout of the compiled CPU kernel, if there is one."""
        m, w, sizes = self.near.shape[1], len(self.columns), len(self.sizes)
        lanes = WARP if Y.is_cuda and max(m, w, sizes) <= WARP else 1
        numbers = self.rows, self.first, m, w, self.ranked, sizes, self.middle, _ENTROPY
        if table is not None:
            from ._host.ops import packed_forces
            if packed_forces(table, Y, self.fixed, g, self.radius, numbers):
                return
        _run(self.code, b"rank_warp" if lanes == WARP else b"rank_forces",
             (Y, self.near, self.around, *self.fixed, g, self.radius), numbers, self.rows * lanes)


@xp.no_grad()
def join(Y: xp.Tensor, new: xp.Tensor, near: xp.Tensor, among: xp.Tensor, k: int, epochs: int, copied: xp.Tensor | None = None) -> xp.Tensor:
    """The places of the rows `new` that join the finished map Y, whose rows all stay where they are. epochs: those of a fit, by which the steps are counted.

    near: the 4 k nearest rows of every new one in the data, those of Y counted first; among: its k nearest among the new ones alone. Raised is the recall among all rows at the
    sizes 1, sqrt(k), k and 4 k, and at the size k within the batch, so that new rows find each other as well as the rows that were there before. More sizes would cost recall to
    the rows of Y, which do not make room. copied: how far every new row is a copy of its nearest row (see `_place`): so much smaller is the disc in
    which it moves, and a copy stays with its original.
    """
    n, Y, steps = len(Y), xp.cat([Y, new]).contiguous(), round(_STEPS * epochs)
    y = Y[n:]
    terms = [(_Recall(rows[:, kept_ranks(k, rows.shape[1])[0]], first, k, rows.shape[1], sizes), Y if first else y) for rows, first, sizes in ((near, n, (1, round(math.sqrt(k)), k, 4 * k)), (among, 0, (k,)))]
    terms = [(term, at) for term, at in terms if term.sizes]
    if terms:
        g, typical, search, tables = xp.zeros_like(y), 0.0, {steps * z // _LISTS for z in range(_LISTS)}, [None] * len(terms)
        if not y.is_cuda:
            from ._host.ops import pack_map, rank_layout
            tables = [rank_layout(term.near, len(term.columns), term.first) for term, _ in terms]
        for step in range(steps):
            for q, (term, at) in enumerate(terms):
                if step in search:
                    term.search(at)
                    if tables[q] is not None and not pack_map(tables[q], term.around, term.first):
                        tables[q] = None
                term.forces(at, g, tables[q])
            radius = terms[0][0].radius
            if step == 0:
                typical = float(radius.median())
            _run(terms[0][0].code, b"rank_step", (y, g, radius if copied is None else radius * (1.0 - copied)), (len(y), typical, _RATE * (1.0 - step / steps)), len(y))
    return y.clone()


def _run(code, name, tensors, scalars, N):
    if not _launch_ex(code, name, tensors, scalars, (N + 127) // 128, 128):
        raise RuntimeError("MERIDIAN needs the CUDA driver runtime to optimise every row on a GPU")
