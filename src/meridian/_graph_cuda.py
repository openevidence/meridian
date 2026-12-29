"""Neighbour graph and attraction for fits in which every row is optimised (2-D maps).

Rows are first re-ordered by inverted list, so that the neighbours of a row lie near it in memory.
The graph then costs about 0.8 kB per row at k = 60: neighbour ids as int32, affinities as 16-bit
codes of their square root, and a compressed list of the edges only the other end knows about.
"""
from __future__ import annotations

import math

from . import _arrays as xp

from ._apart import nearest_first
from ._opt_cuda import _launch_ex
from ._list_search import _SCAN, _strict_fp32_matmul, exhaustive_ids, scan_lists
from .primitives import far_norm_threshold

MAX_SHELL = 256          # largest neighbour count the fixed-size shared buffers below can hold
_MIN_LIST = 1024         # mean rows per inverted list at least: with shorter ones launches take longer than distances
_FIRST_LISTS = 17        # lists searched at first: a row's own and the 16 nearest others
_TILE = 1 << 14          # candidates per launch: one inverted list with most of the rows then still takes large batches of queries

_SRC = r"""
__device__ __forceinline__ float decode(const unsigned short u) { const float x = (float)u * (1.f / 65535.f); return x * x; }

// Merge the distances to one block of candidates into every query's sorted list of its k nearest rows.
// Ranks are counted by (distance, id), so the result does not depend on the order of the atomics.
extern "C" __global__ void merge_nearest(const float* __restrict__ dots, const int* __restrict__ query, const float* __restrict__ query2, const float* __restrict__ cand2,
    float* __restrict__ best_d, int* __restrict__ best_i, const int n_query, const int n_cand, const int k, const int first) {
    __shared__ float cd[256], hd[256], nd[256];
    __shared__ int ci[256], hi[256], ni[256], found;
    const int t = threadIdx.x, r = blockIdx.x;
    if (r >= n_query) return;
    const int i = query[r];
    const float qn = query2[r];
    const float* row = dots + (long long)r * n_cand;
    float* D = best_d + (long long)i * k;
    int* I = best_i + (long long)i * k;
    if (t < k) { hd[t] = D[t]; hi[t] = I[t]; }
    if (t == 0) found = 0;
    __syncthreads();
    bool changed = false;
    for (int seg = 0; seg < n_cand; seg += 256) {
        const float worst = hd[k - 1];
        const int c = seg + t;
        if (c < n_cand) {
            const float d = fmaxf(qn + cand2[c] - 2.f * row[c], 0.f);
            if (d < worst && first + c != i) { const int p = atomicAdd(&found, 1); cd[p] = d; ci[p] = first + c; }
        }
        __syncthreads();
        const int n = found;
        __syncthreads();                                   // all have read the count before anyone raises it for the next block
        if (n > 0) {
            changed = true;
            if (t < n) for (int a = 0; a < k; ++a) if (hi[a] == ci[t]) { cd[t] = __int_as_float(0x7f800000); break; }     // listed already: its inverted list was probed twice (tied centres)
            __syncthreads();
            if (t < k) {
                int rank = t;
                for (int a = 0; a < n; ++a) rank += (cd[a] < hd[t]) || (cd[a] == hd[t] && ci[a] < hi[t]);
                if (rank < k) { nd[rank] = hd[t]; ni[rank] = hi[t]; }
            }
            if (t < n) {
                int rank = 0;
                for (int a = 0; a < k; ++a) rank += (hd[a] < cd[t]) || (hd[a] == cd[t] && hi[a] <= ci[t]);
                if (rank < k) {
                    for (int a = 0; a < n; ++a) rank += (cd[a] < cd[t]) || (cd[a] == cd[t] && ci[a] < ci[t]);
                    if (rank < k) { nd[rank] = cd[t]; ni[rank] = ci[t]; }
                }
            }
            __syncthreads();
            if (t < k) { hd[t] = nd[t]; hi[t] = ni[t]; }
            if (t == 0) found = 0;
            __syncthreads();
        }
    }
    if (changed && t < k) { D[t] = hd[t]; I[t] = hi[t]; }
}

// Cosine overlap of the (unit-norm) neighbour profiles of i and each of its neighbours.
extern "C" __global__ void shared_neighbours(const int* __restrict__ nb, const unsigned short* __restrict__ prof, float* __restrict__ out,
    const int row0, const int n, const int k) {
    __shared__ int id[256];
    __shared__ float w[256];
    const int t = threadIdx.x, r = blockIdx.x;
    if (r >= n) return;
    const long long i = row0 + r;
    if (t < k) { id[t] = nb[i * k + t]; w[t] = decode(prof[i * k + t]); }
    __syncthreads();
    if (t >= k) return;
    const long long j = id[t];
    float s = 0.f;
    for (int b = 0; b < k; ++b) {
        const int v = nb[j * k + b];
        for (int a = 0; a < k; ++a) if (id[a] == v) { s += w[a] * decode(prof[j * k + b]); break; }
    }
    out[(long long)r * k + t] = s;
}

// w_ij = (p_ij + p_ji) / 2 on every own edge; one_way marks edges that j does not list.
extern "C" __global__ void symmetrise(const int* __restrict__ nb, const unsigned short* __restrict__ p, unsigned short* __restrict__ w,
    unsigned char* __restrict__ one_way, const long long* __restrict__ n_edges, const int k) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges[0]) return;
    const int i = (int)(e / k);
    const long long j = nb[e];
    float s = decode(p[e]);
    unsigned char solo = 1;
    for (int b = 0; b < k; ++b) if (nb[j * k + b] == i) { s += decode(p[j * k + b]); solo = 0; break; }
    w[e] = (unsigned short)(sqrtf(0.5f * s) * 65535.f + 0.5f);
    one_way[e] = solo;
}

// sum_j w_ij (y_i - y_j) q, q = 1 / (1 + |y_i - y_j|^2), over own and reverse-only edges.
extern "C" __global__ void attract(const float2* __restrict__ Y, const int* __restrict__ nb, const unsigned short* __restrict__ w,
    const long long* __restrict__ ptr, const int* __restrict__ rev, const unsigned short* __restrict__ rev_w,
    float* __restrict__ out, const int N, const int k, const float scale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float2 y = Y[i];
    float fx = 0.f, fy = 0.f;
    for (int s = 0; s < k; ++s) {
        const float2 z = Y[nb[i * k + s]];
        const float dx = y.x - z.x, dy = y.y - z.y, c = decode(w[i * k + s]) / (1.f + dx * dx + dy * dy);
        fx += c * dx; fy += c * dy;
    }
    const long long end = ptr[i + 1];
    for (long long p = ptr[i]; p < end; ++p) {
        const float2 z = Y[rev[p]];
        const float dx = y.x - z.x, dy = y.y - z.y, c = decode(rev_w[p]) / (1.f + dx * dx + dy * dy);
        fx += c * dx; fy += c * dy;
    }
    out[2 * i] = fx * scale; out[2 * i + 1] = fy * scale;
}
"""

# Fit already compiles this unit for its exact arithmetic. Do not ask for the
# query kernels a second time when compiling attraction with fast math.
_SEARCH = _SRC + _SCAN + r"""
// Same signed low and high words and sum modulo 2^64 as the dense
// expression. This is only a fingerprint; equal keys are always
// checked against the original rows before any duplicate is merged.
extern "C" __global__ void fingerprint(const float* X, const long long* a,
        const long long* b, unsigned long long* key, int n, int d) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    unsigned long long h = 0;
    for (long long j=lane; j<d; j+=32) {
        float x = X[(long long)row*d+j];
        int bits = __float_as_int(x == 0.f ? 0.f : x);
        unsigned long long t = (unsigned long long)bits * (unsigned long long)a[j];
        h += (t ^ (unsigned long long)((long long)t >> 32)) * (unsigned long long)b[j];
    }
    for (int s=16; s; s>>=1) h += __shfl_down_sync(0xffffffffu,h,s);
    if (!lane) key[row] = h;
}

// Root indices only decrease. A successful compare-and-swap links two
// components; otherwise retry from the now smaller root. A shorter path
// found concurrently is always in the same component.
__device__ __forceinline__ int find_root(int* parent, int i) {
    int j=atomicAdd(parent+i,0);
    while (j!=i) {
        int up=atomicAdd(parent+j,0);
        if (j!=up) atomicCAS(parent+i,j,up);
        i=j; j=up;
    }
    return i;
}
extern "C" __global__ void mutual(const int* nb, const long long* patch,
     int* parent, int2* ends, int* used, int n, int first, int count, int k, int stride) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int i=first+t/k, j=-1;
    bool link=false;
    if (t<count) {
        j=nb[(long long)i*stride+t%k];
        if (j>i && j<n) {
            int b=0;
            while (b<k && nb[(long long)j*stride+b]!=i) ++b;
            if (b<k) {
                link=patch[i]!=patch[j];
                if (!link) {
                    int a=i, c=j;
                    for (;;) {
                        a=find_root(parent,a); c=find_root(parent,c);
                        int lo=min(a,c), hi=max(a,c);
                        if (hi==lo || atomicCAS(parent+hi,hi,lo)==hi) break;
                    }
                }
            }
        }
    }
    // Cross-patch pairs are counted, never used as an ordered sequence.
    unsigned mask=__ballot_sync(~0u,link);
    if (mask) {
        int lane=t&31;
        int offset=lane==0 ? atomicAdd(used,__popc(mask)) : 0;
        offset=__shfl_sync(~0u,offset,0);
        if (link) ends[offset+__popc(mask&((1u<<lane)-1))]=make_int2(i,j);
    }
}
// All-pairs geodesics on a symmetric nonnegative graph. One block
// owns a source. The old layer remains immutable until every vertex
// has visited every incoming edge. After n-1 layers every simple path
// has been visited; a fixed point terminates sooner, even on isolates.
extern "C" __global__ void paths(const int* ptr, const int* col,
        const double* lengths, double* out, int n) {
    extern __shared__ double layers[];
    double* current = layers;
    double* next = current + n;
    int source = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        current[i] = i == source ? 0. : __longlong_as_double(0x7ff0000000000000LL);
    __syncthreads();
    for (int step = 1; step < n; ++step) {
        int changed = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            double best = current[i];
            for (int e = ptr[i]; e < ptr[i + 1]; ++e)
                best = fmin(best, current[col[e]] + lengths[e]);
            next[i] = best;
            changed |= best < current[i];
        }
        if (!__syncthreads_or(changed)) break;
        double* temp = current; current = next; next = temp;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[source * n + i] = current[i];
}

extern "C" __global__ void roots(int* parent, int* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=find_root(parent,i);
}
"""


def _encode(x: xp.Tensor) -> xp.Tensor:
    """[0, 1] -> 16-bit code of the square root (relative error below 1e-4 for weights above 1e-3)."""
    return (x.clamp(0.0, 1.0).sqrt() * 65535.0).round_().to(xp.int32).to(xp.int16)


def _decode(u: xp.Tensor) -> xp.Tensor:
    return ((u.to(xp.int32) & 0xFFFF).float() / 65535.0).square_()


def _squared_distances(X: xp.Tensor, C: xp.Tensor):
    """Blocks (first row, |x - c|^2), subtracted in double precision: groups far from the origin would drown the differences between their centres."""
    C64 = C.double()
    c2 = C64.square().sum(1)
    # Keep each double distance tile and the resulting scores in cache
    # on CPU. This does not split any dot product.
    step = max(1, (1 << (25 if X.device.type == "cuda" else 20)) // len(C))
    _distance = None
    if X.device.type == "cpu":
        from ._host.ops import center_distances as _distance
    for a in range(0, len(X), step):
        x = X[a:a + step]
        if xp.native() and x.is_cuda and x.dtype in (xp.float32, xp.float64):
            from ._native.products import center_distances
            from ._native.reduce import square_sum

            yield a, center_distances(x, C64, square_sum(x, xp.float64), c2)
            continue
        x = x.double()
        if _distance is None:
            yield a, xp.addmm(c2, x, C64.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).float()
        else:
            yield a, _distance(x, C64, c2)


def _nearest_center(X: xp.Tensor, C: xp.Tensor) -> xp.Tensor:
    if X.device.type == "cpu":
        from ._host.ops import project_lists
        result = project_lists(X, C)
        if result is not None:
            return result[0]
    return xp.cat([d2.argmin(1) for _, d2 in _squared_distances(X, C)])


@xp.no_grad()
def distinct_rows(X: xp.Tensor) -> tuple[xp.Tensor, xp.Tensor] | tuple[None, None]:
    """(first, copy_of): row i equals row first[copy_of[i]], and the rows first are all different, in their old order. (None, None) if no row occurs twice.

    At least four rows are kept: if fewer are different, some copies count as different.
    """
    N, dev = len(X), X.device
    gen = xp.Generator(device="cpu").manual_seed(0)
    a, b = (xp.randint(-(1 << 62), 1 << 62, (X.shape[1],), generator=gen).mul_(2).add_(1).to(dev) for _ in range(2))
    step = max(1, (1 << 25) // X.shape[1])
    key = xp.empty(N, device=dev, dtype=xp.int64)
    for i in range(0, N, step):
        tile = X[i:i + step]
        if xp.native() and tile.is_cuda and tile.dtype == xp.float32:
            args = tile.contiguous(), a, b, key[i:], len(tile), X.shape[1]
            tile.gpu.launch(_SEARCH, "fingerprint", args, (len(tile)+7)//8)
        else:
            v = (tile + 0.0).view(xp.int32).long() * a                                  # the bits of every value; -0 + 0 = 0
            key[i:i + step] = ((v ^ (v >> 32)) * b).sum(1)
    copy_of = xp.unique(key, return_inverse=True)[1]
    del key
    row = xp.arange(N, device=dev)
    first = xp.full((int(copy_of.max()) + 1,), N, device=dev).scatter_reduce_(0, copy_of, row, "amin")
    if len(first) == N:
        return None, None
    source = first[copy_of]
    for i in range(0, N, step):                                                         # two different rows with the same key stay apart
        same = (X[i:i + step] == X[source[i:i + step]]).all(1)
        source[i:i + step] = xp.where(same, source[i:i + step], row[i:i + step])
    copies = (source != row).nonzero().squeeze(1)
    spare = copies[:max(4 - (N - len(copies)), 0)]
    source[spare] = spare
    keep = source == row
    return keep.nonzero().squeeze(1), (keep.cumsum(0) - 1)[source]


def merge_rows(x: xp.Tensor, query: xp.Tensor, cand: xp.Tensor, first: int, D: xp.Tensor, I: xp.Tensor) -> None:
    """Merge the rows cand, whose ids start at first, into the lists of squared distances D and ids I of the rows query, whose coordinates are x."""
    k = D.shape[1]
    if not x.is_cuda:
        from . import _host
        if _host.run("merge_rows", (x, query, cand, D, I), (first,)):
            return
        from ._search_cpu import merge
        for b in range(0, len(cand), _TILE):
            merge(x, query, cand[b:b + _TILE], first + b, D, I)
        return
    x2 = x.square().sum(1)
    for b in range(0, len(cand), _TILE):
        part = cand[b:b + _TILE]
        c2 = part.square().sum(1)
        step = max(1, (1 << 25) // len(part))
        for a in range(0, len(x), step):
            q = query[a:a + step]
            if not _launch_ex(_SEARCH, b"merge_nearest", (x[a:a + step] @ part.T, q, x2[a:a + step], c2, D, I), (len(q), len(part), k, first + b), len(q), 256):
                raise RuntimeError("CUDA kernel launch failed")


def _query_lists(Q: xp.Tensor, C: xp.Tensor, probes: int) -> tuple[xp.Tensor, xp.Tensor]:
    """Same probed set and far decision as double distances (order inside a set does not matter)."""
    tab = xp.empty((len(Q), probes), dtype=xp.int16, device=Q.device)
    near = xp.empty(len(Q), dtype=xp.bool, device=Q.device)
    cut = far_norm_threshold(Q.dtype) ** 2
    fi = xp.finfo(xp.float32)
    g = (Q.shape[1] + 6) * fi.eps
    if (not Q.is_cuda or Q.dtype != xp.float32 or C.dtype != Q.dtype or g >= 1
            or not _strict_fp32_matmul(Q.is_cuda)):
        for a, d2 in _squared_distances(Q, C):
            v, j = d2.topk(probes, 1, largest=False)
            tab[a:a + len(d2)], near[a:a + len(d2)] = j.short(), v[:, 0] <= cut
        return tab, near

    # A float product is enough if neither the probe boundary nor the far
    # threshold can change. Sum of absolute terms in |q|² + |c|² - 2q·c
    # is at most (|q| + |c|)². Include cast, additions and final rounding.
    c2 = C.double().square().sum(1)
    norm, bias = c2.max().sqrt(), c2.float()
    step = max(1, (1 << 25) // len(C))
    for a in range(0, len(Q), step):
        sl = slice(a, a + step)
        x = Q[sl]
        x2 = x.double().square().sum(1)
        d2 = xp.addmm(bias, x, C.T, alpha=-2.0).add_(x2.float()[:, None])
        v, j = d2.topk(min(probes + 1, len(C)), 1, largest=False)
        del d2
        tab[sl], near[sl] = j[:, :probes].short(), v[:, 0] <= cut
        total = (norm + x2.sqrt()).square()
        error = g / (1 - g) * total + (Q.shape[1] + 6) * fi.tiny
        ok = ((v[:, 0].double() - cut).abs() > error) & (total + error <= fi.max)
        if probes < len(C):
            ok &= v[:, probes].double() - v[:, probes - 1].double() > 2 * error
        redo = (~ok).nonzero().flatten()
        if len(redo):
            _, exact = next(_squared_distances(x[redo], C))  # subset of a single tile
            v, j = exact.topk(probes, 1, largest=False)
            tab[a + redo], near[a + redo] = j.short(), v[:, 0] <= cut
    return tab, near


class ListSearch:
    """The k rows of X nearest to a query, by exact distances to the rows of the inverted lists nearest to it.

    X: the rows in the order of their lists; lists: the list of every row, ascending; centers: the centre of every list;
    probes: number of lists searched for a query.
    """

    def __init__(self, X: xp.Tensor, lists: xp.Tensor, centers: xp.Tensor, probes: int):
        self.X, self.centers, self.probes = X, centers, min(int(probes), len(centers))
        self.labels = lists
        self.count = xp.bincount(lists, minlength=len(centers))
        self.ends = xp.cat([self.count.new_zeros(1), self.count.cumsum(0)]).to(xp.int32)
        self.start, self.size = self.ends[:-1].tolist(), self.count.tolist()
        self._x2_cache = [None]

    def merge(self, Q: xp.Tensor, tab: xp.Tensor, D: xp.Tensor, I: xp.Tensor, first_id: int = 0) -> None:
        """Merge the rows of the lists in tab, (len(Q), w), into the squared distances D and ids I of the queries. Row r of X has the id first_id + r."""
        w = tab.shape[1]
        if not tab.is_cuda:
            from . import _host
            if _host.available() and _host.run(
                "merge_table", (self.X, Q, self.centers, tab.contiguous(), self.ends, D, I), (first_id,)
            ):
                return
            from ._search_cpu import by_list
            rows, n_query = by_list(tab, len(self.size))
        else:
            tab = tab.reshape(-1)
            by_list = tab.argsort(stable=True)
            n_query = xp.bincount(tab.long(), minlength=len(self.size)).tolist()
            rows = xp.div(by_list, w, rounding_mode="floor").to(xp.int32)
        p = 0
        for j, n in enumerate(n_query):
            if n and self.size[j]:
                a0, c = self.start[j], self.centers[j]
                cand = self.X[a0:a0 + self.size[j]] - c                                 # relative to the centre: no cancellation far from the origin
                for a in range(p, p + n, 1 << 18):
                    q = rows[a:min(a + (1 << 18), p + n)]
                    merge_rows(Q[q.long()] - c, q, cand, first_id + a0, D, I)
            p += n

    @xp.no_grad()
    def __call__(self, Q: xp.Tensor, k: int) -> tuple[xp.Tensor, xp.Tensor]:
        """(ids, distances) of the k nearest rows of every query, nearest first."""
        M, dev = len(Q), Q.device
        if Q.is_cuda and xp.native() and self.probes == len(self.centers) and M >= 16:
            from ._screen import complete
            ids = complete(self, Q, k)
            if ids is not None:
                return nearest_first(Q, self.X, ids.sort(dim=1).values, k)
        tab, ordinary = _query_lists(Q, self.centers, self.probes)
        far = (~ordinary).nonzero().flatten()
        if len(far):
            ids = xp.empty((M, k), dtype=xp.long, device=dev)
            dist = xp.empty((M, k), dtype=Q.dtype, device=dev)
            ids[far], dist[far] = self._among_all(Q[far], k)
            rest = ordinary.nonzero().flatten()
            if len(rest):
                ids[rest], dist[rest] = self._within_lists(Q[rest], tab[rest], k)
            return ids, dist
        return self._within_lists(Q, tab, k)

    def _within_lists(self, Q: xp.Tensor, tab: xp.Tensor, k: int) -> tuple[xp.Tensor, xp.Tensor]:
        ids = None
        if Q.is_cuda and xp.native():
            from ._screen import query_knn
            ids = query_knn(self, Q, tab, k)
        if ids is None:
            ids = (scan_lists(self.X, Q, tab, self.ends, k, _SEARCH, x2_cache=self._x2_cache)
                   if Q.is_cuda else self._scan_on_cpu(Q, tab, k))
        short = (ids < 0).any(1).nonzero().flatten()
        if len(short):  # selected lists hold fewer than k rows; compare with all rows
            ends = self.ends.new_tensor([0, len(self.X)])
            ids[short] = scan_lists(self.X, Q[short], tab.new_zeros((len(short), 1)), ends, k, _SEARCH, x2_cache=self._x2_cache) if Q.is_cuda else self._among_all(Q[short], k)[0]
        return nearest_first(Q, self.X, ids.sort(dim=1).values, k)                       # equally near ones by their ids

    def _scan_on_cpu(self, Q: xp.Tensor, tab: xp.Tensor, k: int) -> xp.Tensor:
        """What scan_lists returns on a GPU: the k nearest rows in the lists of tab by double distances, equal ones by id; -1 where there are fewer.

        Single precision offers 2 k rows. Where its rounding can have hidden a nearer one, the lists are read again in double precision. With b the distance
        of a query from the farthest centre of its lists, the error of a squared distance s is at most 4 g s if the row is farther than 3 b from its centre,
        and 16 g b^2 if not.
        """
        M, D, wide = len(Q), Q.shape[1], 2 * k
        g = min((D + 6) * xp.finfo(xp.float32).eps, 0.5)
        low, offer = xp.full((M, wide), float("inf")), xp.full((M, wide), -1, dtype=xp.int32)
        self.merge(Q, tab, low, offer, first_id=M)                                       # above the numbers of the queries: the kernel skips a row with the query's own
        ids, unsure = xp.empty((M, k), dtype=xp.int64), xp.empty(M, dtype=xp.bool)
        from ._host.locate import verify_offers
        if not verify_offers(self.X, Q, self.centers, tab, low, offer, ids, unsure, 4.0 * g / (1.0 - g)):
            step = max(1, (1 << 22) // (max(wide, tab.shape[1]) * D))
            for a in range(0, M, step):
                some = slice(a, a + step)
                q, i = Q[some, None].double(), (offer[some].long() - M).sort(dim=1).values
                d, at = (self.X[i.clamp_min(0)] - q).square_().sum(2).masked_fill_(i < 0, float("inf")).sort(dim=1, stable=True)
                ids[some] = xp.where(d[:, :k] < float("inf"), i.gather(1, at[:, :k]), -1)
                b2 = (self.centers[tab[some].long()] - q).square_().sum(2).amax(1)
                last = low[some, -1].double()                                                # every row that is not offered is at least as far, in single precision
                unsure[some] = (last < float("inf")) & ~(last - 4.0 * g / (1.0 - g) * xp.maximum(last, 4.0 * b2) > d[:, k - 1])
        again = unsure.nonzero().flatten()
        if len(again):
            from . import _host
            args = self.X.contiguous(), Q.contiguous(), again, tab.contiguous(), self.ends, ids
            dims = len(again), tab.shape[1], k
            if not _host.run("nearest_in_lists", args, dims):
                from ._kernels_cpu import run
                run(b"nearest_in_lists", args, dims)
        return ids

    def _among_all(self, Q: xp.Tensor, k: int) -> tuple[xp.Tensor, xp.Tensor]:
        """Search over all rows in double precision."""
        q = Q.double()
        length = q.norm(dim=1).clamp_min(1.0)
        ids = exhaustive_ids(self.X, q, length, k)
        d = (q[:, None] - self.X[ids].double()).norm(dim=2)
        d, at = d.sort(dim=1)
        return ids.gather(1, at), d.clamp_max(xp.finfo(Q.dtype).max).to(Q.dtype)


def _mutual_components(nb, patch, budget):
    """Keep only bridges between patches; connect the interior as we scan."""
    n, k = nb.shape
    dev = nb.device
    step = max(1, min(budget, (1 << 31) - 256) // k)
    parent = xp.arange(n, device=dev, dtype=xp.int32)
    scratch = xp.empty((min(n, step)*k, 2), device=dev, dtype=xp.int32)
    used = xp.empty(1, device=dev, dtype=xp.int32)
    ends = []
    for i in range(0, n, step):
        count = min(n-i, step)*k
        args = (n, i, count, k, nb.stride(0))
        if not _launch_ex(_SEARCH, b"mutual", (nb, patch, parent, scratch, used.zero_()), args,
                          (count+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        ends.append(scratch[:int(used)].clone())
    root = xp.empty_like(parent)
    if not _launch_ex(_SEARCH, b"roots", (parent, root), (n,), (n+255)//256, 256):
        raise RuntimeError("CUDA kernel launch failed")
    edge = xp.cat(ends)
    return root.long(), edge[:, 0], edge[:, 1]


@xp.no_grad()
def _fit_centers(X, seed: int) -> xp.Tensor:
    """Same Lloyd fit for the dense and range-screened joins."""
    N, dev = len(X), X.device
    L = min(max(4, round(min(math.sqrt(N), N / _MIN_LIST))), 32000)
    gen = xp.Generator(device=dev).manual_seed(int(seed) + 17)
    C = X[xp.randperm(N, generator=gen, device=dev)[:L]].clone()
    sample = X[xp.randint(0, N, (min(N, 128 * L),), generator=gen, device=dev)]
    for _ in range(6):
        lab = _nearest_center(sample, C)
        n = xp.bincount(lab, minlength=L).to(X.dtype)
        S = xp.zeros_like(C).index_add_(0, lab, sample)
        C = xp.where((n > 0)[:, None], S / n.clamp_min(1.0)[:, None], X[xp.randint(0, N, (L,), generator=gen, device=dev)])
    del sample
    return C


@xp.no_grad()
def probe_knn(X: xp.Tensor, k: int, *, seed: int) -> tuple[xp.Tensor, xp.Tensor, xp.Tensor, xp.Tensor, ListSearch]:
    """The k nearest neighbours of every row; re-orders X in place by inverted list.

    Every row probes the lists nearest to itself, and distances are exact, so the only approximation
    is which lists were probed. The number of other lists doubles until a doubling shortens the mean
    distance to the k neighbours by less than one part in k; with all lists probed the search is exact.

    Returns (order, idx, dist, lists, search): order[r] is the original row now at r, idx (N, k) int32 and
    dist (N, k) float32 are ascending and refer to the new order, lists[r] is the inverted list of r, and
    search finds the neighbours of new rows in as many lists.
    """
    N, dev = len(X), X.device
    C = _fit_centers(X, seed)
    L = len(C)
    at_once, wide = max(1, (1 << 27) // N), max(1, (1 << 29) // N)
    frontier = None
    if X.device.type == "cpu":
        # The first mean is compared with +inf, so it cannot stop the
        # search. Cache the centre order needed for the first doubling
        # during assignment, within the existing probe table budget.
        keep = min(L, 2 * _FIRST_LISTS - 1, at_once)
        from ._host.ops import project_lists
        result = project_lists(X, C, keep)
        if result is not None:
            lab, frontier = result
            del result
        else:
            lab = xp.empty(N, device=dev, dtype=xp.int64)
            frontier = xp.empty((N, keep), device=dev, dtype=xp.int16)
            for a, d2 in _squared_distances(X, C):
                b = a + len(d2)
                lab[a:b] = d2.argmin(1)
                d2.scatter_(1, lab[a:b, None], -1.0)
                frontier[a:b] = d2.topk(keep, dim=1, largest=False, sorted=True).indices.short()
            del d2
    else:
        lab = _nearest_center(X, C)
    order = lab.argsort(stable=True)
    X.copy_(X[order])
    lab = lab[order]
    if frontier is not None:
        frontier = frontier[order]
    found = ListSearch(X, lab, C, L)
    D = xp.full((N, k), float("inf"), device=dev)
    I = xp.full((N, k), -1, device=dev, dtype=xp.int32)

    def nearest_lists(lo: int, hi: int) -> xp.Tensor:
        """The lo-th to (hi-1)-th nearest lists of every row; the 0-th is its own."""
        if lo == 0 and hi == 1:
            return lab.to(xp.int16).unsqueeze(1)
        if frontier is not None and hi <= frontier.shape[1]:
            return frontier[:, lo:hi]
        tab = xp.empty((N, hi - lo), device=dev, dtype=xp.int16)
        for a, d2 in _squared_distances(X, C):
            b = a + len(d2)
            tab[a:b] = d2.scatter_(1, lab[a:b, None], -1.0).topk(hi, dim=1, largest=False, sorted=True).indices[:, lo:hi].to(xp.int16)
        return tab

    def mean_distance() -> float:
        return sum(float(D[a:a + (1 << 18)].sqrt().sum(dtype=xp.float64)) for a in range(0, N, 1 << 18)) / (float(N) * k)

    done, goal, before = 0, _FIRST_LISTS, float("inf")
    while done < L:
        goal = min(goal, L)
        while done < goal:
            tab = nearest_lists(done, min(done + (wide if done else 1), goal))          # a row's own list first: the others then change little
            for a in range(0, tab.shape[1], at_once):
                found.merge(X, tab[:, a:a + at_once], D, I)
            done += tab.shape[1]
            del tab
            if frontier is not None and done >= frontier.shape[1]:
                frontier = None
        now = mean_distance()
        if math.isfinite(now) and before - now <= now / k:
            break
        before, goal = now, 2 * goal - 1
    short = (I[:, -1] < 0).nonzero().squeeze(1)                                         # a list is lost where two centres tie exactly: search all rows
    if len(short):
        D[short], I[short] = float("inf"), -1
        mean = X.mean(0)
        merge_rows(X[short] - mean, short.to(xp.int32), X - mean, 0, D, I)
    found.probes = done
    return order, I, D.clamp_min_(0.0).sqrt_(), lab, found


class SharedNeighborGraph:
    """The affinities of `calibrate_hybrid_affinities` (shared-neighbour rescaling, entropy calibration,
    symmetrisation, total mass 1) for a complete (N, k) neighbour table, in compact form.

    The constructor calibrates the one-sided affinities. After it the distances are no longer needed and can be
    released; `symmetrise` then completes the graph.
    """

    @xp.no_grad()
    def __init__(self, idx: xp.Tensor, dist: xp.Tensor, k_local: int, step: int = 1 << 16, *, reuse_distances: bool = False):
        N, k = idx.shape
        dev = idx.device
        if k > MAX_SHELL:
            raise ValueError(f"At most {MAX_SHELL} neighbours per row are supported, got {k}")
        self.N, self.k, self.idx = N, k, idx
        self._out = self._in = (None, None)
        self._held = None
        self.near = kl = min(int(k_local), k)
        if dev.type == "cuda":
            from ._calibrate_cuda import affinities
            self.p, self.sigma = affinities(idx, dist, kl, step, reuse_distances)
            return
        from ._calibrate_cpu import affinities
        # The all-rows fit discards both the distance matrix and its
        # per-row scale; that scale does not enter the affinity codes.
        self.p, self.sigma = affinities(idx, dist, kl, step, keep_scale=not reuse_distances)

    @classmethod
    @xp.no_grad()
    def from_pages(cls, idx, dist, k_local, pool):
        from ._calibrate_cuda import stream_affinities
        graph = cls.__new__(cls)
        graph.N, graph.k = idx.shape
        if not 1 <= k_local <= graph.k <= MAX_SHELL:
            raise ValueError("Invalid CUDA neighbour count")
        graph.idx, graph.near = idx, int(k_local)
        graph._out = graph._in = (None, None)
        graph._held = None
        graph.p = stream_affinities(idx, dist, k_local, pool)
        return graph

    @xp.no_grad()
    def symmetrise(self) -> "SharedNeighborGraph":
        N, k, dev = self.N, self.k, self.idx.device
        self.w = xp.empty((N, k), device=dev, dtype=xp.int16)
        one_way = xp.empty((N, k), device=dev, dtype=xp.bool)
        self._run(b"symmetrise", (self.idx, self.p, self.w, one_way, xp.tensor([N * k], device=dev)), (k,), (N * k + 255) // 256, 256)
        if dev.type == "cuda":
            from ._stream import _transpose
            self.ptr, self.rev, self.rev_w = _transpose(None, self.idx, flags=one_way, prob=self.p)
        else:
            from ._host.ops import transpose
            values = xp.arange(1 << 16, dtype=xp.int32).to(xp.int16)
            half = _encode(0.5 * _decode(values))
            self.ptr, self.rev, self.rev_w = transpose(self.idx, mask=one_way, codes=self.p, lookup=half)
        return self

    def compact_host(self):
        """Use the spare bits of each private endpoint for its weight.

        When 20 bits hold every id, the 12 low bits of its code fit in
        the index and two high nibbles share a byte in a flat side table.
        With up to 24 address bits one byte stays in each table. Bigger
        graphs keep ordinary arrays. Each direction keeps all 16 bits.
        """
        from . import _host
        if not _host.available() or self.N > 1 << 24 or self.w.dtype == xp.uint8:
            return
        paired = self.N <= 1 << 20
        outer = (1, (self.N * self.k + 1) // 2) if paired else self.w.shape
        inner = ((len(self.rev) + 1) // 2,) if paired else self.rev_w.shape
        upper = xp.empty(outer, device=self.w.device, dtype=xp.uint8)
        incoming = xp.empty(inner, device=self.rev_w.device, dtype=xp.uint8)
        args = self.idx, self.w, upper, self.rev, self.rev_w, incoming
        if _host.run("fold_edges", args, (self.N,)):
            self.w, self.rev_w = upper, incoming

    @property
    def host_mask(self):
        if self.w.dtype != xp.uint8:
            return None
        return 0xFFFFF if self.N <= 1 << 20 else 0xFFFFFF

    def host_ids(self, rows, columns):
        ids = self.idx[rows, columns]
        return ids if self.host_mask is None else ids & self.host_mask

    def _run(self, name, tensors, scalars, blocks, threads):
        fast = name == b"attract"
        if not _launch_ex(_SRC if fast else _SEARCH, name, tensors, scalars, blocks, threads, fast_math=fast):
            raise RuntimeError("CUDA kernel launch failed")

    @xp.no_grad()
    def patch_weights(self, patch: xp.Tensor, n_patch: int, step: int = 1 << 17, *, keep: bool = False) -> xp.Tensor:
        """Symmetric (n_patch, n_patch) sums of the affinities between patches."""
        W = xp.zeros(n_patch * n_patch, device=patch.device, dtype=xp.float64)
        if patch.is_cuda:
            for a in range(0, self.N, step):
                u = patch[a:a + step, None].expand(-1, self.k)
                W.index_add_(0, (u * n_patch + patch[self.idx[a:a + step].long()]).reshape(-1), _decode(self.p[a:a + step]).reshape(-1).double())
        else:
            from ._host.ops import patch_weights
            table = _decode(xp.arange(1 << 16, dtype=xp.int32))
            patch_weights(self.idx, self.p, patch, table, W.view(n_patch, n_patch))
        if not keep:
            self.p = None
        W = W.view(n_patch, n_patch)
        return (W + W.T) / (2.0 * self.N)

    @xp.no_grad()
    def _sum(self, power: int, step: int = 1 << 17) -> xp.Tensor:
        """For every row i, sum_j (N p_ij)^power."""
        if self.idx.device.type == "cpu":
            from ._host.ops import row_weight
            table = _decode(xp.arange(1 << 16, dtype=xp.int32)).pow_(power)
            if self.w.dtype == xp.uint8:
                from . import _host
                result = xp.empty(self.N, dtype=xp.float64)
                args = self.idx, self.w, self.ptr, self.rev, self.rev_w, table, result
                if not _host.run("folded_sums", args, ()):
                    raise RuntimeError("Invalid packed graph")
                return result
            return row_weight(self.w, self.ptr, self.rev_w, table)
        out = []
        for a in range(0, self.N, step):
            ptr = self.ptr[a:a + step + 1]
            cum = xp.zeros(int(ptr[-1] - ptr[0]) + 1, device=ptr.device, dtype=xp.float64)
            lo, hi = int(ptr[0]), int(ptr[-1])
            cum[1:] = _decode(self.rev_w[lo:hi]).pow_(power).cumsum(0, dtype=xp.float64)
            out.append(_decode(self.w[a:a + step]).pow_(power).sum(1, dtype=xp.float64) + cum[ptr[1:] - ptr[0]] - cum[ptr[:-1] - ptr[0]])
        return xp.cat(out)

    def row_mass(self) -> xp.Tensor:
        """p_i = sum_j p_ij; sums to 1."""
        if self.idx.device.type == "cuda":
            from ._edge_storage import row_mass
            return row_mass(self)
        return (self._sum(1) / self.N).float()

    def held(self, step: int = 1 << 17) -> float:
        """Rows that the affinities hold: sum_j (p_ij / max_j p_ij)^2 at the median row. A kernel of the map with their shape holds as many."""
        if self._held is not None:
            return self._held
        def codes(start):
            s = slice(start, start + step)
            if self.idx.device.type == "cpu" and self.w.dtype == xp.uint8:
                if self.N <= 1 << 20:
                    last = min(start + step, self.N)
                    at = xp.arange(start * self.k, last * self.k, device=self.w.device)
                    tag = self.w[0, at // 2].int()
                    high = ((tag >> ((at & 1) * 4)) & 15).view(-1, self.k)
                    return (high << 12) | ((self.idx[s] >> 20) & 4095)
                return (self.w[s].int() << 8) | ((self.idx[s] >> 24) & 255)
            return self.w[s]
        top = xp.cat([_decode(codes(a)).amax(1) for a in range(0, self.N, step)])
        self._held = max(float((self._sum(2) / top.double().square().clamp_min(1e-30)).median()), 1.0)
        return self._held

    def among(self, force: xp.Tensor, own, out: xp.Tensor) -> xp.Tensor:
        """The mean of a force over every row and the rows nearest to it, as many as it has neighbours, into out. Of its own force a row keeps the part own, a number or a tensor of one, and more the less it is one of them (see `GlobalOrder`)."""
        if force.device.type == "cuda":
            from ._edge_storage import among
            return among(self, force, own if isinstance(own, xp.Tensor) else xp.full((1,), own, device=force.device, dtype=xp.float32), out)
        self._run(b"among", (force, self.idx, out), (self.N, self.k, self.near, float(own)), (self.N + 255) // 256, 256)
        return out

    def attract(self, Y: xp.Tensor, out: xp.Tensor) -> xp.Tensor:
        """Gradient 4 sum_j p_ij (y_i - y_j) q_ij into out."""
        if Y.device.type == "cuda":
            from ._edge_storage import attract
            return attract(self, Y, out)
        self._run(b"attract", (Y, self.idx, self.w, self.ptr, self.rev, self.rev_w, out), (self.N, self.k, 4.0 / self.N), (self.N + 255) // 256, 256)
        return out
