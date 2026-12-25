"""Neighbour graph and attraction for fits in which every row is optimised (2-D maps).

Rows are first re-ordered by inverted list, so that the neighbours of a row lie near it in memory.
The graph then costs about 0.8 kB per row at k = 60: neighbour ids as int32, affinities as 16-bit
codes of their square root, and a compressed list of the edges only the other end knows about.
"""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex
from ._list_search import _SCAN, _strict_fp32_matmul, exhaustive_ids, scan_lists
from .primitives import _bisect_gaussian_shell, calibrate_local_affinities, far_norm_threshold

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
_SEARCH = _SRC + _SCAN


def _encode(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] -> 16-bit code of the square root (relative error below 1e-4 for weights above 1e-3)."""
    return (x.clamp(0.0, 1.0).sqrt() * 65535.0).round_().to(torch.int32).to(torch.int16)


def _decode(u: torch.Tensor) -> torch.Tensor:
    return ((u.to(torch.int32) & 0xFFFF).float() / 65535.0).square_()


def _squared_distances(X: torch.Tensor, C: torch.Tensor):
    """Blocks (first row, |x - c|^2), subtracted in double precision: groups far from the origin would drown the differences between their centres."""
    C64 = C.double()
    c2 = C64.square().sum(1)
    step = max(1, (1 << 25) // len(C))
    for a in range(0, len(X), step):
        x = X[a:a + step].double()
        yield a, torch.addmm(c2, x, C64.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).float()


def _nearest_center(X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return torch.cat([d2.argmin(1) for _, d2 in _squared_distances(X, C)])


@torch.no_grad()
def distinct_rows(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """(first, copy_of): row i equals row first[copy_of[i]], and the rows first are all different, in their old order. (None, None) if no row occurs twice.

    At least four rows are kept: if fewer are different, some copies count as different.
    """
    N, dev = len(X), X.device
    gen = torch.Generator(device="cpu").manual_seed(0)
    a, b = (torch.randint(-(1 << 62), 1 << 62, (X.shape[1],), generator=gen).mul_(2).add_(1).to(dev) for _ in range(2))
    step = max(1, (1 << 25) // X.shape[1])
    key = torch.empty(N, device=dev, dtype=torch.int64)
    for i in range(0, N, step):
        v = (X[i:i + step] + 0.0).view(torch.int32).long() * a                          # the bits of every value; -0 + 0 = 0
        key[i:i + step] = ((v ^ (v >> 32)) * b).sum(1)
    copy_of = torch.unique(key, return_inverse=True)[1]
    del key
    row = torch.arange(N, device=dev)
    first = torch.full((int(copy_of.max()) + 1,), N, device=dev).scatter_reduce_(0, copy_of, row, "amin")
    if len(first) == N:
        return None, None
    source = first[copy_of]
    for i in range(0, N, step):                                                         # two different rows with the same key stay apart
        same = (X[i:i + step] == X[source[i:i + step]]).all(1)
        source[i:i + step] = torch.where(same, source[i:i + step], row[i:i + step])
    copies = (source != row).nonzero().squeeze(1)
    spare = copies[:max(4 - (N - len(copies)), 0)]
    source[spare] = spare
    keep = source == row
    return keep.nonzero().squeeze(1), (keep.cumsum(0) - 1)[source]


def merge_rows(x: torch.Tensor, query: torch.Tensor, cand: torch.Tensor, first: int, D: torch.Tensor, I: torch.Tensor) -> None:
    """Merge the rows cand, whose ids start at first, into the lists of squared distances D and ids I of the rows query, whose coordinates are x."""
    k = D.shape[1]
    x2 = x.square().sum(1)
    for b in range(0, len(cand), _TILE):
        part = cand[b:b + _TILE]
        c2 = part.square().sum(1)
        step = max(1, (1 << (25 if x.is_cuda else 21)) // len(part))                    # on the CPU the products stay in the cache
        for a in range(0, len(x), step):
            q = query[a:a + step]
            if not _launch_ex(_SEARCH, b"merge_nearest", (x[a:a + step] @ part.T, q, x2[a:a + step], c2, D, I), (len(q), len(part), k, first + b), len(q), 256):
                raise RuntimeError("CUDA kernel launch failed")


def _query_lists(Q: torch.Tensor, C: torch.Tensor, probes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Same probed set and far decision as double distances (order inside a set does not matter)."""
    tab = torch.empty((len(Q), probes), dtype=torch.int16, device=Q.device)
    near = torch.empty(len(Q), dtype=torch.bool, device=Q.device)
    cut = far_norm_threshold(Q.dtype) ** 2
    fi = torch.finfo(torch.float32)
    g = (Q.shape[1] + 6) * fi.eps
    if (not Q.is_cuda or Q.dtype != torch.float32 or C.dtype != Q.dtype or g >= 1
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
        d2 = torch.addmm(bias, x, C.T, alpha=-2.0).add_(x2.float()[:, None])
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

    def __init__(self, X: torch.Tensor, lists: torch.Tensor, centers: torch.Tensor, probes: int):
        self.X, self.centers, self.probes = X, centers, min(int(probes), len(centers))
        self.count = torch.bincount(lists, minlength=len(centers))
        self.ends = torch.cat([self.count.new_zeros(1), self.count.cumsum(0)]).to(torch.int32)
        self.start, self.size = self.ends[:-1].tolist(), self.count.tolist()
        self._x2_cache = [None]

    def merge(self, Q: torch.Tensor, tab: torch.Tensor, D: torch.Tensor, I: torch.Tensor, first_id: int = 0) -> None:
        """Merge the rows of the lists in tab, (len(Q), w), into the squared distances D and ids I of the queries. Row r of X has the id first_id + r."""
        w = tab.shape[1]
        tab = tab.reshape(-1)
        by_list = tab.argsort(stable=True)
        n_query = torch.bincount(tab.long(), minlength=len(self.size)).tolist()
        rows = torch.div(by_list, w, rounding_mode="floor").to(torch.int32)
        p = 0
        for j, n in enumerate(n_query):
            if n and self.size[j]:
                a0, c = self.start[j], self.centers[j]
                cand = self.X[a0:a0 + self.size[j]] - c                                 # relative to the centre: no cancellation far from the origin
                for a in range(p, p + n, 1 << 18):
                    q = rows[a:min(a + (1 << 18), p + n)]
                    merge_rows(Q[q.long()] - c, q, cand, first_id + a0, D, I)
            p += n

    @torch.no_grad()
    def __call__(self, Q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(ids, distances) of the k nearest rows of every query, nearest first."""
        M, dev = len(Q), Q.device
        tab, ordinary = _query_lists(Q, self.centers, self.probes)
        far = (~ordinary).nonzero().flatten()
        if len(far):
            ids = torch.empty((M, k), dtype=torch.long, device=dev)
            dist = torch.empty((M, k), dtype=Q.dtype, device=dev)
            ids[far], dist[far] = self._among_all(Q[far], k)
            rest = ordinary.nonzero().flatten()
            if len(rest):
                ids[rest], dist[rest] = self._within_lists(Q[rest], tab[rest], k)
            return ids, dist
        return self._within_lists(Q, tab, k)

    def _within_lists(self, Q: torch.Tensor, tab: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = scan_lists(self.X, Q, tab, self.ends, k, _SEARCH, x2_cache=self._x2_cache) if Q.is_cuda else self._scan_on_cpu(Q, tab, k)
        short = (ids < 0).any(1).nonzero().flatten()
        if len(short):  # selected lists hold fewer than k rows; compare with all rows
            ends = self.ends.new_tensor([0, len(self.X)])
            ids[short] = scan_lists(self.X, Q[short], tab.new_zeros((len(short), 1)), ends, k, _SEARCH, x2_cache=self._x2_cache) if Q.is_cuda else self._among_all(Q[short], k)[0]
        # Public distances use the same final norm and reference-id tie rule as before.
        ids = ids.sort(dim=1).values
        d = Q.new_empty((len(Q), k))
        step = max(1, (1 << 27) // (k * Q.shape[1]))
        for a in range(0, len(Q), step):
            d[a:a + step] = (Q[a:a + step, None] - self.X[ids[a:a + step]]).norm(dim=2)
        d, at = d.sort(dim=1, stable=True)
        return ids.gather(1, at), d

    def _scan_on_cpu(self, Q: torch.Tensor, tab: torch.Tensor, k: int) -> torch.Tensor:
        """What scan_lists returns on a GPU: the k nearest rows in the lists of tab by double distances, equal ones by id; -1 where there are fewer.

        Single precision offers 2 k rows. Where its rounding can have hidden a nearer one, the lists are read again in double precision. With b the distance
        of a query from the farthest centre of its lists, the error of a squared distance s is at most 4 g s if the row is farther than 3 b from its centre,
        and 16 g b^2 if not.
        """
        from ._kernels_cpu import run

        M, D, wide = len(Q), Q.shape[1], 2 * k
        g = min((D + 6) * torch.finfo(torch.float32).eps, 0.5)
        low, offer = torch.full((M, wide), float("inf")), torch.full((M, wide), -1, dtype=torch.int32)
        self.merge(Q, tab, low, offer, first_id=M)                                       # above the numbers of the queries: the kernel skips a row with the query's own
        ids, unsure = torch.empty((M, k), dtype=torch.int64), torch.empty(M, dtype=torch.bool)
        step = max(1, (1 << 22) // (max(wide, tab.shape[1]) * D))
        for a in range(0, M, step):
            some = slice(a, a + step)
            q, i = Q[some, None].double(), (offer[some].long() - M).sort(dim=1).values
            d, at = (self.X[i.clamp_min(0)] - q).square_().sum(2).masked_fill_(i < 0, float("inf")).sort(dim=1, stable=True)
            ids[some] = torch.where(d[:, :k] < float("inf"), i.gather(1, at[:, :k]), -1)
            b2 = (self.centers[tab[some].long()] - q).square_().sum(2).amax(1)
            last = low[some, -1].double()                                                # every row that is not offered is at least as far, in single precision
            unsure[some] = (last < float("inf")) & ~(last - 4.0 * g / (1.0 - g) * torch.maximum(last, 4.0 * b2) > d[:, k - 1])
        again = unsure.nonzero().flatten()
        if len(again):
            run(b"nearest_in_lists", (self.X.contiguous(), Q.contiguous(), again, tab, self.ends, ids), (len(again), tab.shape[1], k))
        return ids

    def _among_all(self, Q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Search over all rows in double precision."""
        q = Q.double()
        length = q.norm(dim=1).clamp_min(1.0)
        ids = exhaustive_ids(self.X, q, length, k)
        d = (q[:, None] - self.X[ids].double()).norm(dim=2)
        d, at = d.sort(dim=1)
        return ids.gather(1, at), d.clamp_max(torch.finfo(Q.dtype).max).to(Q.dtype)


@torch.no_grad()
def probe_knn(X: torch.Tensor, k: int, *, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ListSearch]:
    """The k nearest neighbours of every row; re-orders X in place by inverted list.

    Every row probes the lists nearest to itself, and distances are exact, so the only approximation
    is which lists were probed. The number of other lists doubles until a doubling shortens the mean
    distance to the k neighbours by less than one part in k; with all lists probed the search is exact.

    Returns (order, idx, dist, lists, search): order[r] is the original row now at r, idx (N, k) int32 and
    dist (N, k) float32 are ascending and refer to the new order, lists[r] is the inverted list of r, and
    search finds the neighbours of new rows in as many lists.
    """
    N = len(X)
    dev = X.device
    L = min(max(4, round(min(math.sqrt(N), N / _MIN_LIST))), 32000)
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 17)
    C = X[torch.randperm(N, generator=gen, device=dev)[:L]].clone()
    sample = X[torch.randint(0, N, (min(N, 128 * L),), generator=gen, device=dev)]
    for _ in range(6):                                                                  # Lloyd steps; an empty list restarts at a random row
        lab = _nearest_center(sample, C)
        n = torch.bincount(lab, minlength=L).to(X.dtype)
        S = torch.zeros_like(C).index_add_(0, lab, sample)
        C = torch.where((n > 0)[:, None], S / n.clamp_min(1.0)[:, None], X[torch.randint(0, N, (L,), generator=gen, device=dev)])
    del sample
    lab = _nearest_center(X, C)
    order = lab.argsort(stable=True)
    X.copy_(X[order])
    lab = lab[order]
    found = ListSearch(X, lab, C, L)
    D = torch.full((N, k), float("inf"), device=dev)
    I = torch.full((N, k), -1, device=dev, dtype=torch.int32)

    def nearest_lists(lo: int, hi: int) -> torch.Tensor:
        """The lo-th to (hi-1)-th nearest lists of every row; the 0-th is its own."""
        tab = torch.empty((N, hi - lo), device=dev, dtype=torch.int16)
        for a, d2 in _squared_distances(X, C):
            b = a + len(d2)
            tab[a:b] = d2.scatter_(1, lab[a:b, None], -1.0).topk(hi, dim=1, largest=False, sorted=True).indices[:, lo:hi].to(torch.int16)
        return tab

    def mean_distance() -> float:
        return sum(float(D[a:a + (1 << 18)].sqrt().sum(dtype=torch.float64)) for a in range(0, N, 1 << 18)) / (float(N) * k)

    at_once, wide = max(1, (1 << 27) // N), max(1, (1 << 29) // N)                      # lists per row in one search and in one table: both take about 1 GB
    done, goal, before = 0, _FIRST_LISTS, float("inf")
    while done < L:
        goal = min(goal, L)
        while done < goal:
            tab = nearest_lists(done, min(done + (wide if done else 1), goal))          # a row's own list first: the others then change little
            for a in range(0, tab.shape[1], at_once):
                found.merge(X, tab[:, a:a + at_once], D, I)
            done += tab.shape[1]
        now = mean_distance()
        if math.isfinite(now) and before - now <= now / k:
            break
        before, goal = now, 2 * goal - 1
    short = (I[:, -1] < 0).nonzero().squeeze(1)                                         # a list is lost where two centres tie exactly: search all rows
    if len(short):
        D[short], I[short] = float("inf"), -1
        mean = X.mean(0)
        merge_rows(X[short] - mean, short.to(torch.int32), X - mean, 0, D, I)
    found.probes = done
    return order, I, D.clamp_min_(0.0).sqrt_(), lab, found


class SharedNeighborGraph:
    """The affinities of `calibrate_hybrid_affinities` (shared-neighbour rescaling, entropy calibration,
    symmetrisation, total mass 1) for a complete (N, k) neighbour table, in compact form.

    The constructor calibrates the one-sided affinities. After it the distances are no longer needed and can be
    released; `symmetrise` then completes the graph.
    """

    @torch.no_grad()
    def __init__(self, idx: torch.Tensor, dist: torch.Tensor, k_local: int, step: int = 1 << 16):
        N, k = idx.shape
        dev = idx.device
        if k > MAX_SHELL:
            raise ValueError(f"At most {MAX_SHELL} neighbours per row are supported, got {k}")
        self.N, self.k, self.idx = N, k, idx
        kl = min(int(k_local), k)
        threads = max(64, 64 * math.ceil(k / 64))
        prof = torch.empty((N, k), device=dev, dtype=torch.int16)
        for a in range(0, N, step):
            p = _bisect_gaussian_shell(dist[a:a + step], float(2 * kl))
            prof[a:a + step] = _encode(p / p.norm(dim=1, keepdim=True).clamp_min(1e-12))
        P = torch.empty((N, k), device=dev, dtype=torch.int16)
        S = torch.empty((min(N, step), k), device=dev)
        self.sigma = torch.empty(N, device=dev)
        for a in range(0, N, step):
            d = dist[a:a + step]
            n = len(d)
            self._run(b"shared_neighbours", (idx, prof, S), (a, n, k), n, threads)
            self.sigma[a:a + n] = calibrate_local_affinities(d[:, :kl])[1]
            top = d.amax(1, keepdim=True)
            d = torch.where(top > 0, d / torch.where(top > 0, top, torch.ones_like(top)), torch.zeros_like(d)) / S[:n].clamp_min(1e-6).pow(0.25)
            sharp = calibrate_local_affinities(d[:, :kl])[2]
            p = _bisect_gaussian_shell(d, float(3 * kl)).mul_(2.0 / 3.0)
            p[:, :kl].add_(sharp / sharp.sum(1, keepdim=True).clamp_min(1e-12), alpha=1.0 / 3.0)
            P[a:a + n] = _encode(p)
        self.p = P

    @torch.no_grad()
    def symmetrise(self) -> "SharedNeighborGraph":
        N, k, dev = self.N, self.k, self.idx.device
        self.w = torch.empty((N, k), device=dev, dtype=torch.int16)
        one_way = torch.empty((N, k), device=dev, dtype=torch.bool)
        self._run(b"symmetrise", (self.idx, self.p, self.w, one_way, torch.tensor([N * k], device=dev)), (k,), (N * k + 255) // 256, 256)
        self.ptr, self.rev, self.rev_w = self._reverse_edges(self.idx.view(-1), self.p.view(-1), one_way.view(-1))
        return self

    def _run(self, name, tensors, scalars, blocks, threads):
        fast = name == b"attract"
        if not _launch_ex(_SRC if fast else _SEARCH, name, tensors, scalars, blocks, threads, fast_math=fast):
            raise RuntimeError("CUDA kernel launch failed")

    def _reverse_edges(self, to, p, one_way, step: int = 1 << 25, block: int = 1 << 23):
        """Edges i -> j that j does not list, grouped by j (sources ascending), built in bounded blocks of targets."""
        N, k, dev = self.N, self.k, to.device
        count = torch.zeros(N, device=dev, dtype=torch.int64)
        for a in range(0, N * k, step):
            count += torch.bincount(to[a:a + step][one_way[a:a + step]], minlength=N)
        ptr = torch.zeros(N + 1, device=dev, dtype=torch.int64)
        ptr[1:] = count.cumsum(0)
        rev = torch.empty(int(ptr[-1]), device=dev, dtype=torch.int32)
        rev_w = torch.empty(int(ptr[-1]), device=dev, dtype=torch.int16)
        j0 = 0
        while j0 < N:
            j1 = min(N, max(int(torch.searchsorted(ptr, ptr[j0] + block, right=True)) - 1, j0 + 1))
            sel = torch.cat([(one_way[a:a + step] & (to[a:a + step] >= j0) & (to[a:a + step] < j1)).nonzero().squeeze(1) + a for a in range(0, N * k, step)])
            sel = sel[to[sel].argsort(stable=True)]
            a = int(ptr[j0])
            rev[a:a + len(sel)] = torch.div(sel, k, rounding_mode="floor").to(torch.int32)
            rev_w[a:a + len(sel)] = _encode(0.5 * _decode(p[sel]))
            j0 = j1
        return ptr, rev, rev_w

    @torch.no_grad()
    def patch_weights(self, patch: torch.Tensor, n_patch: int, step: int = 1 << 17) -> torch.Tensor:
        """Symmetric (n_patch, n_patch) sums of the affinities between patches. Releases the one-sided affinities."""
        W = torch.zeros(n_patch * n_patch, device=patch.device, dtype=torch.float64)
        for a in range(0, self.N, step):
            u = patch[a:a + step, None].expand(-1, self.k)
            W.index_add_(0, (u * n_patch + patch[self.idx[a:a + step].long()]).reshape(-1), _decode(self.p[a:a + step]).reshape(-1).double())
        self.p = None
        W = W.view(n_patch, n_patch)
        return (W + W.T) / (2.0 * self.N)

    @torch.no_grad()
    def _sum(self, power: int, step: int = 1 << 17) -> torch.Tensor:
        """For every row i, sum_j (N p_ij)^power."""
        out = []
        for a in range(0, self.N, step):
            ptr = self.ptr[a:a + step + 1]
            cum = torch.zeros(int(ptr[-1] - ptr[0]) + 1, device=ptr.device, dtype=torch.float64)
            cum[1:] = _decode(self.rev_w[ptr[0]:ptr[-1]]).pow_(power).cumsum(0, dtype=torch.float64)
            out.append(_decode(self.w[a:a + step]).pow_(power).sum(1, dtype=torch.float64) + cum[ptr[1:] - ptr[0]] - cum[ptr[:-1] - ptr[0]])
        return torch.cat(out)

    def row_mass(self) -> torch.Tensor:
        """p_i = sum_j p_ij; sums to 1."""
        return (self._sum(1) / self.N).float()

    def held(self, step: int = 1 << 17) -> float:
        """Rows that the affinities hold: sum_j (p_ij / max_j p_ij)^2 at the median row. A kernel of the map with their shape holds as many."""
        top = torch.cat([_decode(self.w[a:a + step]).amax(1) for a in range(0, self.N, step)])
        return max(float((self._sum(2) / top.double().square().clamp_min(1e-30)).median()), 1.0)

    def attract(self, Y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Gradient 4 sum_j p_ij (y_i - y_j) q_ij into out."""
        self._run(b"attract", (Y, self.idx, self.w, self.ptr, self.rev, self.rev_w, out), (self.N, self.k, 4.0 / self.N), (self.N + 255) // 256, 256)
        return out
