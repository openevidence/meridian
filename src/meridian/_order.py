"""The end of a fit: the rows around every row of the map come into the order that they have in the data, for neighbourhoods of all sizes alike.

For a row i let r be the rank of row j in the data, 1 for the nearest, and s its rank on the map. If every size of a neighbourhood counts alike, with a uniform weight over the logarithm of the size,
a neighbour weighs p = 1 / r in the data and q = 1 / s on the map. What is lowered is the symmetric divergence of these two, summed over all rows j:

    (p - q) ln(p / q)  =  (1 / r - 1 / s) (ln s - ln r).

One half says by how many e-folds of rank the neighbours in the data are displaced on the map, the other by how many those shown on the map are false. Both ranks are permutations. So nothing has to be
calibrated or normalised, the scale and the density of data and map do not matter, and the sum is 0 where the order is right.

The force between ranks. If the rows a and b, at the ranks s_a < s_b around i, change places, the divergence changes by

    w = (p_a - p_b) ln(s_b / s_a) + ln(p_a / p_b) (1 / s_a - 1 / s_b),

which is positive if they are in the right order. Each of the s_b - s_a rows that one passes on the way changes its rank by one. So the pair feels w / (s_b - s_a), drawn together or apart along ln d^2, times
the chance that the two change places: that of two discs with about s = sqrt(s_a s_b) rows each, Poisson counts, which is the density of ln(d_b^2 / d_a^2) at its present value. A pair in the right order is
driven further apart as long as it could still change places. This widens the gap between a row's own group and the next.

From wide to narrow. S rows are added to every rank: p = 1 / (r + S), q = 1 / (s + S), which does not tell neighbourhoods of fewer than S rows apart. S falls from k, the size at which the optimisation
before ended, to 1, the row itself: a disc that reaches the r-th nearest row holds r + 1. In the last quarter of the steps they shrink to nothing, and with them the width of the chance above; there only the
ranks among the rows around count, so that the smallest sizes are settled last.

What rows cannot show stays as it was found. In noise a row finds hardly a neighbour around it, whatever its place. Let h be the share of the weight of its neighbourhood that the map before holds, less
that of a map drawn by lot. As far as c = (1 - h_i) (1 - h_j) neither of two rows can be shown its neighbours. Then the target is

    p = 1 / (r + S) + c (1 / (min(r, s0) + k) - 1 / (r + k)),

s0 the rank on the map found: in neighbourhoods of more than k rows, more than were asked for, a row counts as near as it was found, unless the data say that it is nearer. Without this the rows around,
strangers most of them, push each other into clumps of some tens of rows. Nor do ranks see the density of a map. So far, therefore, the rows around fill their ground as evenly as if the map found had no
clumps and holes. Let A be the ground that a row takes there: for each of the k rows around, the area of the disc of k rows around it, over k; the mean of the logarithm. (Around a row of a group of fewer rows it
reaches over the gap to the next group, and ranks do not mind if a group swells as a whole. So the ground is built up from smaller discs, and one that is suddenly much wider counts for little: see `found_ground`.)
The disc that reaches the s-th nearest row has t times the area s A that s rows take: two Poisson counts of s rows, in two areas. If the density is the same, their likelihood falls by s (t - 1) / (t + 1) for every unit of ln t. A disc that is wider
than its rows need, t > 1, is ground by the share 1 / t only, and the rest may be a gap between two groups, which says nothing: no row lies in it. So the row at the edge is drawn in, or put off, by

    c / (s + k)  s (t - 1) / (t + 1)  min(1, 1 / t),

with the weight of the hold: it is about the same sizes, and leaves the k nearest rows to their ranks. Holes close, groups far from all others stay as dense as they were, and none is drawn to the next.

All sizes at the cost of one. The rows come with those around them only. What is wider is a matter of blocks of about 8, 64, 512, ... rows, with as many blocks around each, until one list holds all blocks. A
pair belongs to the level where s lies between 3/32 and 3/4 of a list. Blocks follow the same law of ranks, but nobody asked for their neighbours: as far as neither of two blocks can be shown its neighbours the
order found holds for neighbourhoods of every size, p = (1 - c) / (r + S) + c / (s0 + S). How dense a place is is the rows' business alone. What a block feels its rows feel. A row is carried by its own block,
which counts 1 / 8, and by those of the rows around it, each row for 1 / (8 + r): what belongs together in the data is carried alike, whatever blocks it is in, and of two groups side by side on the map each
goes its own way. A known neighbour beyond the list is drawn in as a single row, or block, and the rows or blocks at its distance make room.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import _arrays as xp
from ._map_tree import MapTree
from ._opt_cuda import _launch_ex
from ._ranks import edge, kept_ranks

_STEPS = 2.0 / 7.0     # of the descent, for every epoch of the optimisation before
_LAST = 0.25           # share of the steps, the last ones, that shrink to nothing and are about the smallest sizes only
_RATE = 0.3            # longest step in radii of the disc that holds k rows
_SOFT = 0.3            # force, in units of that disc, that makes half of the longest step
_KEEP = 0.8            # of the direction of the step before
_LISTS = 3             # searches for the rows that are nearest on the map, evenly spaced
_FOLD = 8              # rows, or blocks, that make a block of the next level
_HELD = 6              # steps for which what lies beyond the rows around is held, at most: known neighbours and blocks
_SAMPLE = 256          # rows that tell every row how its distances grow with the rank, beyond its known neighbours
_PIECE = 1 << 18       # rows at a time, if their data lie in main memory
_FEW = 1 << 13         # blocks up to which a GPU compares all of them

_SRC = r"""
// Sums of rows of x over the members of every group, weighted: those of group b are index[p] for p from ends[b] to ends[b + 1].
extern "C" __global__ void group_sums(const float* __restrict__ x, const int* __restrict__ index, const float* __restrict__ weight, const int* __restrict__ ends, float* __restrict__ out, const int n, const int dim) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * dim) return;
    const int b = (int)(t / dim), c = (int)(t % dim);
    float s = 0.f;
    for (int p = ends[b]; p < ends[b + 1]; ++p) s += weight[p] * x[(long long)index[p] * dim + c];
    out[t] = s;
}
// A rank from 1 to 2^31 in 16 bits, to a part in 6000: 2048 log2 of it. Two of them share a word: that in the data above, that on the map found below.
__device__ __forceinline__ unsigned pack(const float r, const float s) { return (unsigned)fmaxf(2048.f * log2f(r) + 0.5f, 0.f) << 16 | (unsigned)fmaxf(2048.f * log2f(s) + 0.5f, 0.f); }
__device__ __forceinline__ float data_rank(const unsigned q) { return exp2f((q >> 16) * (1.f / 2048.f)); }
__device__ __forceinline__ float found_rank(const unsigned q) { return exp2f((q & 0xffff) * (1.f / 2048.f)); }
// The value at v of the line through the n points (x, y), flat beyond its ends. Of points with the same x the first counts.
__device__ __forceinline__ float on_line(const float* __restrict__ x, const float* __restrict__ y, const int n, const float v) {
    int lo = 1, hi = n - 1;
    while (lo < hi) { const int mid = (lo + hi) / 2; if (x[mid] < v) lo = mid + 1; else hi = mid; }
    int a = lo - 1;
    while (a > 0 && x[a - 1] == x[a]) --a;
    return y[a] + fminf(fmaxf((v - x[a]) / fmaxf(x[lo] - x[a], 1e-6f), 0.f), 1.f) * (y[lo] - y[a]);
}
// The squared distance, 1e30 if it is larger.
__device__ __forceinline__ float apart2(const float* __restrict__ a, const float* __restrict__ b, const int dim) {
    float s = 0.f;
    for (int c = 0; c < dim; ++c) { const float e = a[c] - b[c]; s += e * e; }
    return fminf(s, 1e30f);
}
// ln of the squared distances at which every row has its known neighbours, and beyond them those of the ranks `at` in a sample of all rows, whose places are P. A block of threads takes one row.
// The first row is number `first` of all; X holds the places of the rows, one after the other, and those of the others that they ask for, at V.
extern "C" __global__ void rank_profile(const float* __restrict__ X, const float* __restrict__ P, const int* __restrict__ V, const int* __restrict__ sample, const int* __restrict__ at, float* __restrict__ out, const int N, const int first, const int dim, const int m, const int M, const int n) {
    __shared__ float d[SAMPLE];
    const int i = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    if (i >= N) return;
    const float* x = X + (long long)i * dim;
    for (int q = t; q < SAMPLE; q += threads) d[q] = q < M && sample[q] != first + i ? apart2(x, P + q * dim, dim) : 1e30f;
    for (int k = 2; k <= SAMPLE; k *= 2) for (int j = k / 2; j; j /= 2) {        // bitonic sort
        __syncthreads();
        for (int q = t; q < SAMPLE / 2; q += threads) {
            const int a = q / j * 2 * j + q % j, b = a + j;
            const float u = d[a], v = d[b];
            if ((u > v) == !(a & k)) { d[a] = v; d[b] = u; }
        }
    }
    __syncthreads();
    for (int q = t; q < m + n; q += threads) {
        const float v = apart2(x, X + (long long)V[(long long)i * m + min(q, m - 1)] * dim, dim);
        out[(long long)i * (m + n) + q] = logf(fminf(fmaxf(q < m ? v : fmaxf(v, d[at[q - m] - 1]), 1e-30f), 1e30f));
    }
}
// The rank that a row at the squared distance e had on the map found: that of the rows around at the time, and beyond them as the area grows.
__device__ __forceinline__ float rank_found(const float* __restrict__ line, const float* __restrict__ logs, const int n, const float edge, const float e, const int w, const float most) {
    return e > edge ? fminf(w * (e / edge), most) : expf(fminf(on_line(line, logs, n, logf(fmaxf(e, 1e-30f))), logf(most)));
}
// The ranks of the rows around, in the data and on the map found. From here on a block of threads takes one row, a thread one of the rows around it.
extern "C" __global__ void ranks_around(const float* __restrict__ X, const int* __restrict__ V, const float* __restrict__ found, const int* __restrict__ W, const float* __restrict__ line, const float* __restrict__ logs, const float* __restrict__ line0, const float* __restrict__ logs0,
    const float* __restrict__ edge0, unsigned* __restrict__ R, const int N, const int first, const int all, const int dim, const int w, const int n, const int n0, const float least) {
    const int i = blockIdx.x, a = threadIdx.x;
    if (i >= N || a >= w) return;
    const long long at = (long long)i * w + a;
    const float most = all - 1.f, r = fmaxf(expf(fminf(on_line(line + (long long)i * n, logs, n, logf(fmaxf(apart2(X + (long long)i * dim, X + (long long)V[at] * dim, dim), 1e-30f))), logf(most))), least);
    R[at] = pack(r, n0 ? rank_found(line0 + (long long)i * n0, logs0, n0, edge0[i], apart2(found + 2 * (first + i), found + 2 * W[at], 2), w, most) : 1.f);
}
// Of the map found: how the squared distances grow with the rank, and the share of its neighbourhood that every row has around it.
extern "C" __global__ void found_order(const float* __restrict__ Y, const int* __restrict__ W, const unsigned* __restrict__ R, const float* __restrict__ counts, const int* __restrict__ at, float* __restrict__ line0, float* __restrict__ edge0, float* __restrict__ share,
    const int N, const int w, const int n0, const float wide, const float full, const float chance) {
    __shared__ float h[COLUMNS];
    const int i = blockIdx.x, a = threadIdx.x;
    if (i >= N) return;
    h[a] = a < w ? counts[a] / (fmaxf(data_rank(R[(long long)i * w + a]), a + 1.f) + wide) : 0.f;
    if (a < n0) line0[(long long)i * n0 + a] = logf(fmaxf(apart2(Y + 2 * i, Y + 2 * W[(long long)i * w + at[a] - 1], 2), 1e-30f));
    if (a == 0) edge0[i] = fmaxf(apart2(Y + 2 * i, Y + 2 * W[(long long)i * w + w - 1], 2), 1e-30f);
    __syncthreads();
    if (a == 0) {
        float all = 0.f;
        for (int q = 0; q < w; ++q) all += h[q];
        share[i] = fminf(fmaxf((all / full - chance) / (1.f - chance), 0.f), 1.f);
    }
}
// The ground that a row takes at every place of the map found, over pi. For each of the size rows around: the disc that holds its 2^b-th nearest row, against what so many rows usually take (the mean of ln of its
// area for one row a unit); the mean of its logarithm. The widest one, of size rows, is told last and counts most: what it holds has no clumps or holes. But around a row of a smaller group it reaches over the gap to
// the next. So the ground grows from disc to disc, and of one that is e^step times as wide as those before say only the share e^-step is taken for ground. Clumps and holes are small steps, and count almost in full. A
// gap is one large step, and adds next to nothing. The first disc is the middle one, as far from the smallest as from the widest: rows that are nearly copies of each other leave the smallest without any area.
extern "C" __global__ void found_ground(const float* __restrict__ line0, const int* __restrict__ W, const float* __restrict__ usual, float* __restrict__ ground, const int N, const int w, const int n0, const int first, const int last, const int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float area = 0.f;
    for (int b = first; b <= last; ++b) {
        float s = 0.f;
        for (int q = 0; q < size; ++q) s += line0[(long long)W[(long long)i * w + q] * n0 + b];
        const float step = s / size - usual[b] - area;
        area += b > first && step > 0.f ? step * expf(-step) : step;
    }
    ground[i] = expf(area);
}
// Adds the uphill direction of the divergence to g. The rows of all levels are numbered one after the other, those of this one from `own` on; parent: the block that each is in, -1 for those of the last level.
// ring: what the rows of a level around every block of it have to give way to, from the second level on. up: where the pulls of known neighbours beyond the rows around are added, if not to g. ground: the
// area that a row takes at every place of the map found; none for blocks.
extern "C" __global__ void rank_order(const float* __restrict__ Y, const int* __restrict__ T, const int* __restrict__ W, const unsigned* __restrict__ R, const float* __restrict__ share, const float* __restrict__ rank, const float* __restrict__ counts,
    const int* __restrict__ apart, const float* __restrict__ pairs, const float* __restrict__ added, const float* __restrict__ mass, const int* __restrict__ parent, float* __restrict__ ring, const float* __restrict__ ground,
    float* __restrict__ g, float* __restrict__ up, float* __restrict__ radius, const int N, const int m, const int w, const int parts, const int own, const int rows, const int from, const int to, const float wide, const float least) {
    __shared__ int4 now[COLUMNS / 4];
    __shared__ float d[COLUMNS], p[COLUMNS], l[COLUMNS], pair[2][COLUMNS], f[COLUMNS], unshown[COLUMNS];
    constexpr int LOW = (1 << DISCS) - 1;
    const int i = blockIdx.x, a = threadIdx.x;
    if (i >= N) return;
    const float S = *added;                                          // the rows that are added to every rank at this step
    const float x = Y[2 * i], y = Y[2 * i + 1];
    const bool in = a < w;
    float dx = 0.f, dy = 0.f, e2 = 3e37f, weight = 1e-30f, unseen = 0.f, fx = 0.f, fy = 0.f;
    int j = -1, t = a;
    if (in) {
        j = W[(long long)i * w + a];
        dx = x - Y[2 * j]; dy = y - Y[2 * j + 1]; e2 = fminf(fmaxf(dx * dx + dy * dy, 1e-30f), 1e30f);
        const unsigned q = R[(long long)i * w + a];
        const float r = data_rank(q), s0 = found_rank(q);
        unseen = (1.f - share[i]) * (1.f - share[j]);
        weight = 1.f / (r + S) + unseen * (own ? 1.f / (s0 + S) - 1.f / (r + S) : 1.f / (fminf(s0, r) + wide) - 1.f / (r + wide));
    }
    const int key = in ? (__float_as_int(e2) & ~LOW) | a : 0x7fffffff;                     // the leading bits of the distance; the place in the list decides between equals
    ((int*)now)[a] = key;
    __syncthreads();
    if (in) {                                                       // its place in the order of the present distances
        t = 0;
        #pragma unroll
        for (int b = 0; b < COLUMNS / 4; ++b) { const int4 o = now[b]; t += (o.x < key) + (o.y < key) + (o.z < key) + (o.w < key); }
    }
    d[t] = e2; p[t] = weight; l[t] = logf(weight); unshown[t] = unseen;
    __syncthreads();
    float mine = 0.f;
    for (int z = 0; z < parts; ++z) {                               // here a thread stands for a place in that order
        const int e = apart[z], b = a + e;
        float c = 0.f;
        if (b < w) {
            const float *q = pairs + z * w + a, v = (d[b] - d[a]) / (d[b] + d[a]), u = v * v;                                    // (1 - v^2)^s, by six terms of its series: of rows that are far apart about 12^-s is left
            c = expf(-q[0] * u * (1.f + u * (0.5f + u * (0.33333333f + u * (0.25f + u * (0.2f + u * 0.16666667f)))))) * ((p[a] - p[b]) * q[parts * w] + (l[a] - l[b]) * q[2 * parts * w]);
        }
        pair[z & 1][a] = c;
        __syncthreads();
        mine += a >= e ? c - pair[z & 1][a - e] : c;
    }
    if (ground && in) {                                             // a disc wider than the ground of its rows draws the row at its edge in, a narrower one puts it off
        const float s = a + 1.f, full = s * ground[i];
        mine += unshown[a] * s / (s + wide) * (d[a] - full) / (d[a] + full) * fminf(full / d[a], 1.f);
    }
    float* const sum = up ? up : g;
    for (int b = a; parent && b < m; b += COLUMNS) if (rank[b] > least) {               // a known neighbour beyond the rows around
        const int far = T[(long long)i * m + b];
        const float ex = x - Y[2 * far], ey = y - Y[2 * far + 1], e = fminf(ex * ex + ey * ey, 1e30f);
        if (e > d[w - 1]) {
            const float s = fminf(w * (e / d[w - 1]), N - 1.f), u = 1.f / (s + S), there = 1.f / (rank[b] + S), v = own ? there + (1.f - share[i]) * (1.f - share[far]) * (u - there) : there, pull = counts[b] * s * u * (v + (logf(v / u) - 1.f) * u), c = pull / e;
            const float back = own ? mass[own + i] / mass[own + far] : 1.f;           // a block looks around for all its rows, and what it does to another is shared by those of that one
            atomicAdd(sum + 2 * i, c * ex); atomicAdd(sum + 2 * i + 1, c * ey); atomicAdd(sum + 2 * far, -back * c * ex); atomicAdd(sum + 2 * far + 1, -back * c * ey);
            int block = parent[own + i];
            float q = s / FOLD;
            while (q > COLUMNS && block >= 0 && parent[block] >= 0) { q /= FOLD; block = parent[block]; }
            if (block >= 0) atomicAdd(ring + (long long)(block - rows) * COLUMNS + (q < 1.f ? 0 : q > COLUMNS ? COLUMNS - 1 : (int)q - 1), pull * mass[own + i]);      // none if so many places coincide that there are no blocks
        }
    }
    if (own && in) {
        const float* r = ring + (long long)(own - rows + i) * COLUMNS;
        for (int q = a > 2 ? a - 2 : 0; q <= a + 2 && q < w; ++q) {
            float give = r[q];
            if (q == w - 1) for (int z = w; z < COLUMNS; ++z) give += r[z];                // what is farther than the list is long, around a block of the last level, counts for its last place
            mine -= give / (mass[own + i] * ((q + 2 < w ? q + 2 : w - 1) - (q > 2 ? q - 2 : 0) + 1));
        }
    }
    f[a] = mine;
    __syncthreads();
    if (in) {                                                       // and again for the row that it began with
        const float c = f[t] / e2, cx = c * dx, cy = c * dy;
        if (c != 0.f) { const float back = own ? mass[own + i] / mass[own + j] : 1.f; atomicAdd(g + 2 * j, -back * cx); atomicAdd(g + 2 * j + 1, -back * cy); }
        fx += cx; fy += cy;
    }
    float mean = a >= from && a < to ? logf(d[a]) : 0.f;
    for (int q = 16; q; q /= 2) { fx += __shfl_down_sync(0xffffffffu, fx, q); fy += __shfl_down_sync(0xffffffffu, fy, q); mean += __shfl_down_sync(0xffffffffu, mean, q); }
    if (a % 32 == 0) { atomicAdd(g + 2 * i, fx); atomicAdd(g + 2 * i + 1, fy); }
    __syncthreads();                                                // all have read what stands in f
    if (a % 32 == 0) f[a / 32] = mean;
    __syncthreads();
    if (a == 0) {
        for (int q = 1; q < COLUMNS / 32; ++q) mean += f[q];
        radius[i] = 0.5f * mean / (to - from);
    }
}
// The blocks that carry a row, or block, and by which part each does: its own by 1 / FOLD, and those of the rows around it by 1 / (FOLD + r), the nearest FOLD of them on the map. What belongs together in the data
// is carried alike, and of two groups side by side on the map each goes its own way.
extern "C" __global__ void carried_by(const int* __restrict__ W, const unsigned* __restrict__ R, const int* __restrict__ cell, int* __restrict__ over, float* __restrict__ part, const int N, const int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int block[FOLD] = {cell[i]}, have = 1;
    float p[FOLD] = {1.f / FOLD}, sum = 1.f / FOLD;
    for (int q = 0; q < w; ++q) {
        const int b = cell[W[(long long)w * i + q]];
        int z = 0;
        while (z < have && block[z] != b) ++z;
        if (z == FOLD) continue;
        if (z == have) { block[z] = b; p[z] = 0.f; ++have; }
        const float c = 1.f / (FOLD + data_rank(R[(long long)w * i + q]));
        p[z] += c; sum += c;
    }
    for (int z = 0; z < FOLD; ++z) { over[FOLD * i + z] = block[z < have ? z : 0]; part[FOLD * i + z] = z < have ? p[z] / sum : 0.f; }
}
// It feels by these parts what the blocks above feel.
extern "C" __global__ void pass_on(float* __restrict__ g, const float* __restrict__ above, const int* __restrict__ over, const float* __restrict__ part, const int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = g[2 * i], y = g[2 * i + 1];
    for (int q = FOLD * i; q < FOLD * i + FOLD; ++q) { x += part[q] * above[2 * over[q]]; y += part[q] * above[2 * over[q] + 1]; }
    g[2 * i] = x; g[2 * i + 1] = y;
}
// A step downhill in units of the disc around every row, but not of one that is wider than usual, and with a part of the step before. beyond: what is felt from beyond the rows around.
extern "C" __global__ void order_step(float* __restrict__ Y, float* __restrict__ g, const float* __restrict__ beyond, float* __restrict__ v, const float* __restrict__ radius, const float* __restrict__ pace,
    const int N, const float typical, const float keep, const float soft) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float weight = pace[0], rate = pace[1];
    const float unit = expf(fminf(radius[i], typical)), a = -2.f * weight * unit, x = a * (g[2 * i] + (beyond ? beyond[2 * i] : 0.f)), y = a * (g[2 * i + 1] + (beyond ? beyond[2 * i + 1] : 0.f)), c = (1.f - keep) / (soft + sqrtf(x * x + y * y));
    v[2 * i] = keep * v[2 * i] + c * x; v[2 * i + 1] = keep * v[2 * i + 1] + c * y;
    Y[2 * i] += rate * unit * v[2 * i]; Y[2 * i + 1] += rate * unit * v[2 * i + 1];
    g[2 * i] = g[2 * i + 1] = 0.f;
}
"""


@functools.lru_cache(maxsize=None)
def source(columns: int) -> str:
    return f"#define COLUMNS {columns}\n#define SAMPLE {_SAMPLE}\n#define FOLD {_FOLD}\n#define DISCS {columns.bit_length()}\n" + _SRC


def _run(columns: int, name: bytes, tensors, scalars, blocks: int, threads: int) -> None:
    if not _launch_ex(source(columns), name, tensors, scalars, blocks, threads, fast_math=True):
        raise RuntimeError("MERIDIAN needs cuda-bindings to optimise every row on a GPU")


def width(k: int) -> int:
    """How many rows around every row are looked at: four times as many as it has neighbours, in blocks of 64 threads."""
    return 64 * math.ceil(4 * k / 64)


def memory(D: int, k: int) -> float:
    """Bytes on the device for every row of a descent, its D numbers of data included."""
    m, w = len(kept_ranks(k, 4 * k)[0]), width(k)
    table = 4 * D + 4 * m + 8 * w + 4 * (m + 10) + 50                                    # the data, the known neighbours, the rows around and their ranks, how the distances grow, the map found
    return table + (table + 4 * w) / (_FOLD - 1) + 2 * D + 230                           # the same of the blocks, the copies in which their neighbours are found, and what a step takes


def reach(columns: int) -> tuple[float, float]:
    """The ranks on the map that a level of blocks is about, as the geometric mean of those of two blocks: what is nearer is told better by the level below, what is farther by the one above."""
    return 3 * columns / (4 * _FOLD), 3 * columns / 4


def separations(w: int) -> tuple[list[int], list[float]]:
    """How many ranks apart the pairs of rows are whose forces are computed, and for how many such distances each stands, over the ranks between the two. Farther apart than a quarter of the list
    hardly two change places."""
    e = [1, 2, 3, 4]
    while e[-1] < w / 4:
        e.append(2 * e[-1])
    e = [a for a in e if a < w - 1] or [1]
    ends = [0] + e + [2 * e[-1] - (e[-2] if len(e) > 1 else 0)]
    return e, [(ends[a + 2] - ends[a]) / 2.0 / e[a] for a in range(len(e))]


def _from(table, a: int):
    """The rows of a table from number a on, for a kernel."""
    if table is None or not a:
        return table
    if xp.is_tensor(table):
        return table[a:]
    from ._stream import Pointer

    return Pointer(table.device, table.data_ptr() + a * table.width)


class _Level:
    """The rows of a map, or blocks of about `unit` rows, with those around each of them on the map. X: their places in the data; near: their nearest ones there, those of kept_ranks(k, known)."""

    def __init__(self, X, near, k: int, known: int, unit: int, columns: int, seed: int, room):
        n, self.dim = X.shape
        dev = self.device = near.device
        ints, floats = (lambda v: xp.tensor(v, device=dev, dtype=xp.int32)), (lambda v: xp.tensor(v, device=dev, dtype=xp.float32))
        self.n, self.X, self.near, self.unit, self.wide, self.columns = n, X, near, unit, k / unit, columns
        self.w, first, last = min(columns, n - 1), unit == 1, n - 1 <= columns
        ranks, counts = kept_ranks(k, known)
        self.rank, self.counts = floats(ranks) + 1.0, floats(counts)
        self.low, self.high = reach(columns)                                              # single rows are about the nearest too, and the highest level about all the rest
        self.low, self.high = 0.0 if first else self.low, float(n) if last else self.high
        self.least = 0.0 if first else known / _FOLD
        apart, each = separations(self.w)
        a, self.apart = np.arange(1.0, self.w + 1.0)[None], ints(apart)
        b = a + np.array(apart)[:, None]
        self.places = a, b, np.array(each)[:, None] * ((b <= self.w) & (a * b > self.low**2) & (a * b <= self.high**2))     # the pairs of rows around that this level is about, and how many each stands for
        self.disc = edge(k) if self.w >= edge(k)[1] else (0, self.w)
        self.around, self.R = room((n, self.w), xp.int32), room((n, self.w), xp.int32)
        M = min(_SAMPLE, n)
        sample = xp.randperm_prefix(n, M, xp.Generator().manual_seed(seed)).to(dev, xp.int32)           # the same on every device
        at = [2**e for e in range(_SAMPLE.bit_length()) if 2**e < M] + [M - 1]
        expected = {q: q if M == n else q * n / (M + 1) for q in at}                                             # the rank of the q-th nearest of the sample among all
        at = [q for q in sorted(expected) if expected[q] > known] or [M - 1]
        self.logs, self.line = floats(np.log([*(r + 1.0 for r in ranks), *(max(expected[q], known) for q in at)])), room((n, len(ranks) + len(at)))
        places = X[sample.long()].contiguous()
        for a, m, data, V, _ in self.pieces(near):
            _run(self.columns, b"rank_profile", (data, places, V, sample, ints(at), _from(self.line, a)), (m, a, self.dim, len(ranks), M, len(at)), m, 128)
        self.found = self.shown = self.ground = None                                     # the map found: the places, how the squared distances grow with the rank and the last of them; the share of its neighbourhood that every row has there; the ground that a row takes there

    def pieces(self, table):
        """The rows with a table of others that they ask for: the first row and their number, data on the device that begin with theirs, where the others stand in these, and the table. All rows at once, or piece by
        piece if their data lie in main memory: neighbours have most neighbours in common, so that each is fetched once and not by every row that asks for it."""
        if xp.is_tensor(self.X):
            yield 0, self.n, self.X, table, table
            return
        for a in range(0, self.n, _PIECE):
            part = table[a:a + _PIECE].contiguous()
            used, at = xp.unique(part.reshape(-1).long(), return_inverse=True)
            yield a, len(part), xp.cat([self.X[a:a + len(part)], self.X[used]]), (at.view(part.shape) + len(part)).to(xp.int32).contiguous(), part

    def share(self, S: float) -> float:
        """The weight of the ranks that this level is about, S rows being added to each."""
        return math.log((self.high + S / self.unit) / (max(self.low, 1.0) + S / self.unit))

    def pairs(self, S: np.ndarray, sharp: np.ndarray):
        """For every step, and for the pairs of rows around, each by the place of the nearer one: the exponent of the chance that the two change places, and what a difference of p and of ln p between them is worth."""
        (a, b, each), S, sharp = self.places, S[:, None, None] / self.unit, sharp[:, None, None]
        s, near, far = sharp * np.sqrt(a * b), a + S, b + S
        height = each * np.sqrt(s / (4.0 * math.pi)) * np.exp(-0.125 / s)
        return np.stack([s, height * np.log(far / near), height * (1.0 / near - 1.0 / far)], 1).astype(np.float32)

    def search(self, Y: xp.Tensor) -> None:
        """The rows around every row on the map, and their ranks in the data. The first time, the map is the one found."""
        self.around = MapTree(Y).nearest(None, self.w, None, self.around)
        self.ranks()
        if self.shown is None:
            self.keep(Y)

    def ranks(self) -> None:
        found, line0, logs0, edge0 = self.found or (None,) * 4
        for a, m, data, V, around in self.pieces(self.around):
            _run(self.columns, b"ranks_around", (data, V, found, around, _from(self.line, a), self.logs, _from(line0, a), logs0, _from(edge0, a), _from(self.R, a)),
                 (m, a, self.n, self.dim, self.w, len(self.logs), 0 if logs0 is None else len(logs0), self.least), m, self.columns)

    def keep(self, Y: xp.Tensor) -> None:
        """What every row, or block, has around it of its neighbourhood in the data, and the order and the ground of the map found."""
        n, dev = self.n, Y.device
        s = np.arange(1, self.w + 1, dtype=float)
        counts = ((s > self.low) & (s <= self.high)).astype(float)
        full = float((counts / (s + self.wide)).sum())
        chance = min(float((counts * (s / (s + self.wide) + np.log((n + self.wide) / (s + self.wide)))).sum()) / n / full, 0.99)
        sizes = sorted({min(2**e, self.w) for e in range((self.w - 1).bit_length() + 1)})
        floats = lambda v: xp.tensor(v, device=dev, dtype=xp.float32)
        at, logs0 = xp.tensor(sizes, device=dev, dtype=xp.int32), floats(np.log(sizes))
        line0, edge0, self.shown = xp.empty((n, len(sizes)), device=dev), xp.empty(n, device=dev), xp.empty(n, device=dev)
        _run(self.columns, b"found_order", (Y, self.around, self.R, floats(counts), at, line0, edge0, self.shown), (n, self.w, len(sizes), self.wide, full, chance), n, self.columns)
        if self.unit == 1:
            last = int(np.argmin(np.abs(np.log(np.array(sizes) / self.wide))))              # the disc of about k rows: smaller ones were not settled by the optimisation before
            usual = floats([(1.0 / np.arange(1, q)).sum() - np.euler_gamma for q in sizes])
            self.ground = xp.empty(n, device=dev)
            _run(self.columns, b"found_ground", (line0, self.around, usual, self.ground), (n, self.w, len(sizes), last // 2, last, sizes[last]), (n + 127) // 128, 128)
        self.found = Y.clone(), line0, logs0, edge0
        self.ranks()


class _Groups:
    """Weighted means of rows over the members of n groups. group: that of every row; weight: how much each counts; mass: how much every group does."""

    def __init__(self, group: xp.Tensor, weight: xp.Tensor, n: int, columns: int):
        order = group.int().argsort(stable=True)
        self.n, self.columns, self.index, self.weight = n, columns, order.int().contiguous(), weight[order].contiguous()
        self.ends = xp.cat([group.new_zeros(1), xp.bincount(group, minlength=n).cumsum(0)]).int()
        self.mass = self(xp.ones((len(group), 1), device=group.device), 1)[:, 0].contiguous()
        self.weight = (self.weight / self.mass[group[order]]).contiguous()

    def __call__(self, x, dim: int, out: xp.Tensor | None = None) -> xp.Tensor:
        out = xp.empty((self.n, dim), device=self.index.device) if out is None else out
        _run(self.columns, b"group_sums", (x, self.index, self.weight, self.ends, out), (self.n, dim), (self.n * dim + 127) // 128, 128)
        return out


def _known_among(X: xp.Tensor, k: int) -> xp.Tensor:
    """The k nearest rows of every row of X, nearest first. The lists of the search only pay for many rows."""
    from ._graph_cuda import _squared_distances, probe_knn

    if X.is_cuda and len(X) <= _FEW:
        out = xp.empty((len(X), k), device=X.device, dtype=xp.int32)
        for a, d2 in _squared_distances(X, X):
            own = xp.arange(a, a + len(d2), device=X.device)[:, None]
            out[a:a + len(d2)] = d2.scatter_(1, own, -1.0).topk(k + 1, dim=1, largest=False, sorted=True).indices[:, 1:].to(xp.int32)
        return out
    order, idx, *_ = probe_knn(X.clone(), k, seed=0)
    order, out = order.long(), xp.empty_like(idx)
    for a in range(0, len(X), 1 << 18):
        out[order[a:a + (1 << 18)]] = order[idx[a:a + (1 << 18)].long()].int()
    return out


def _columns(table, ranks: list[int], room, step: int = 1 << 18):
    """These columns of a table in main memory, on the device if there is room for them."""
    N = len(table)
    out = room((N, len(ranks)), xp.int32)
    xp.cuda.synchronize(table.device)                                                    # which may still be writing the table
    into = out if xp.is_tensor(out) else out.host
    for a in range(0, N, step):
        into[a:a + step] = table.host[a:a + step][:, ranks]
    return out


class _Order:
    """The descent: the rows of the map Y and the blocks above them. plan: for every step, the rows S that are added to every rank, how much of the full length it has, and whether it is about the smallest sizes only,
    as the last ones are."""

    def __init__(self, Y: xp.Tensor, X, near, k: int, known: int, plan: list[tuple[float, float, bool]], pages=None):
        self.N, self.plan, dev = len(Y), plan, Y.device
        columns = width(k)

        def room(shape, dtype=xp.float32):                                            # on the device as long as it has room for the rest, else in main memory
            size = 4 * math.prod(shape)
            return xp.empty(shape, device=dev, dtype=dtype) if pages is None or size + 512 * self.N <= pages.available() else pages.host(shape, dtype)

        if pages is None:
            near = near.to(xp.int32).contiguous()
        else:                                                                            # every row is read by all rows around it: the data come first
            X = X[:] if 4 * self.N * X.shape[1] + 512 * self.N <= pages.available() else X
            near = _columns(near, kept_ranks(k, known)[0], room)
        gen = xp.Generator().manual_seed(5)
        self.levels, self.groups, self.cells = [_Level(X, near, k, known, 1, columns, 5, room)], [], []
        y, mass, masses = Y, xp.ones(self.N, device=dev), []
        while True:
            masses.append(mass)
            n = len(y)
            if n - 1 <= columns:
                break
            team = xp.randperm_prefix(n, round(n / _FOLD), gen).sort().values.to(dev)
            places = MapTree(y[team].contiguous())
            cell = places.nearest(y.contiguous(), 1)[:, 0].long()
            used = xp.zeros(len(team), device=dev, dtype=xp.int64).index_copy_(0, cell, xp.ones_like(cell))     # of rows on one place only the first has members
            cell, blocks = (used.cumsum(0) - 1)[cell], int(used.sum())
            if blocks - 1 <= reach(columns)[0]:                                          # places can coincide
                break
            group = _Groups(cell, mass, blocks, columns)
            y, x, mass, count = group(y, 2), group(self.levels[-1].X, self.levels[0].dim), group.mass, min(known, blocks - 1)
            near = _known_among(x, count)[:, kept_ranks(k, count)[0]].contiguous()
            self.levels.append(_Level(x, near, k, count, _FOLD ** len(self.levels), columns, 5, room))
            self.groups.append(group)
            self.cells.append(cell.int().contiguous())
        sizes = [level.n for level in self.levels]
        self.first = np.cumsum([0] + sizes).tolist()                                     # the number of the first row of every level
        self.mass = xp.cat(masses)
        self.parent = xp.cat([cell + self.first[a + 1] for a, cell in enumerate(self.cells)] + [xp.full((sizes[-1],), -1, device=dev)]).int()
        self.ring = xp.empty((max(self.first[-1] - self.N, 1), columns), device=dev)
        self.g, self.places = xp.zeros((self.first[-1], 2), device=dev), [xp.empty((n, 2), device=dev) for n in sizes[1:]]
        self.part, self.above = [self.g[a:] for a in self.first[:-1]], self.g[self.N:]     # from every level on, and of all blocks
        self.radius = [xp.empty(n, device=dev) for n in sizes]
        self.over = [(xp.empty((n, _FOLD), device=dev, dtype=xp.int32), xp.empty((n, _FOLD), device=dev)) for n in sizes[:-1]]        # the blocks by which every row, or block, is carried, and how much by each
        self.v, self.beyond, self.typical, self.recorded = xp.zeros((self.N, 2), device=dev), xp.empty((self.N, 2), device=dev), None, None
        if xp.native() and Y.is_cuda and pages is None:
            from ._native.graph import Steps
            self.recorded = Steps()
        # what changes from step to step, a line for each: the worth of the pairs of every level and the rows added to its ranks, and the pace. The line of the present step has a place of its own, `now`
        S, left, last = np.array(plan, dtype=float).T
        wide = int((last == 0.0).sum())                                                  # the blocks have no part in the last steps
        pairs = [level.pairs(S[:n], left[:n] ** -2.0) for level, n in zip(self.levels, [len(plan)] + [wide] * len(self.cells))]
        lines = [np.concatenate([p, np.zeros((len(plan) - len(p), *p.shape[1:]), p.dtype)]).reshape(len(plan), -1) for p in pairs]
        lines += [np.stack([S / level.unit for level in self.levels] + [[1.0 / self.levels[0].share(s) for s in S], _RATE * left], 1).astype(np.float32)]
        self.lines = xp.from_numpy(np.concatenate(lines, 1)).to(dev)
        self.now = xp.empty(self.lines.shape[1], device=dev)
        at = np.cumsum([0] + [line.shape[1] for line in lines]).tolist()
        self.pairs, self.pace = [self.now[a:b].view(*p.shape[1:]) for a, b, p in zip(at, at[1:], pairs)], self.now[at[-1] - 2:]
        self.added = [self.now[at[-2] + a:at[-2] + a + 1] for a in range(len(self.levels))]

    def search(self, Y: xp.Tensor) -> None:
        """The rows, and the blocks, around each other on the present map. What lies beyond them has to be looked at anew."""
        self.stale = True
        for level, group in zip(self.levels, [None, *self.groups]):
            Y = Y if group is None else group(Y, 2)
            level.search(Y)
        for level, cell, over in zip(self.levels, self.cells, self.over):
            _run(level.columns, b"carried_by", (level.around, level.R, cell, *over), (level.n, level.w), (level.n + 127) // 128, 128)

    def divergence(self, Y: xp.Tensor, far: bool) -> None:
        """Adds the uphill direction of the divergence at the present step to g, 2 of it per unit of ln d^2, by the rows around every row; `radius` is ln of the radius of the disc of k of them. far: what lies beyond these
        is looked at anew, the known neighbours there, whose pulls go to `beyond`, what has to give way to them, and the blocks."""
        if far:
            self.beyond.zero_()
            self.ring.zero_()
        for a, level in enumerate(self.levels if far else self.levels[:1]):
            Y = self.groups[a - 1](Y, 2, self.places[a - 1]) if a else Y
            _run(level.columns, b"rank_order",
                 (Y, level.near, level.around, level.R, level.shown, level.rank, level.counts, level.apart, self.pairs[a], self.added[a], self.mass, self.parent if far else None, self.ring, level.ground,
                  self.part[a], None if a else self.beyond, self.radius[a]),
                 (level.n, len(level.rank), level.w, len(level.apart), self.first[a], self.N, *level.disc, level.wide, level.least), level.n, level.columns)

    def hand_down(self) -> None:
        """What blocks feel those below them feel, from the largest ones down to the rows: these feel it from beyond the rows around them."""
        for a in reversed(range(len(self.over))):
            _run(self.levels[a].columns, b"pass_on", (self.part[a] if a else self.beyond, self.part[a + 1], *self.over[a]), (self.levels[a].n,), (self.levels[a].n + 127) // 128, 128)
        self.above.zero_()

    def step(self, Y: xp.Tensor, t: int) -> None:
        """Step t of all rows. What they feel from beyond the rows around them changes slowly beside the rest and is held for some steps; the last ones are not about it."""
        last = self.plan[t][2]
        far = (self.stale or t % _HELD == 0) and not last
        self.stale = self.stale and last
        self.now.copy_(self.lines[t])
        if self.typical is None:
            self.divergence(Y, far)
            self.typical = float(self.radius[0].median())
            self.move(Y, far, last)
        elif self.recorded is None:
            self.divergence(Y, far)
            self.move(Y, far, last)
        else:                                                                            # steps of one kind differ only in `now`
            self.recorded.run((far, last), lambda: (self.divergence(Y, far), self.move(Y, far, last)))

    def move(self, Y: xp.Tensor, far: bool, last: bool) -> None:
        """By these forces. One is measured against the weight of the sizes that a level is about: how fast a place is mended does not depend on how many rows there are elsewhere."""
        if far:
            self.hand_down()
        _run(self.levels[0].columns, b"order_step", (Y, self.g, None if last else self.beyond, self.v, self.radius[0], self.pace), (self.N, self.typical, _KEEP, _SOFT), (self.N + 127) // 128, 128)


@xp.no_grad()
def descend(Y: xp.Tensor, X, near, k: int, known: int, epochs: int, pages=None) -> xp.Tensor:
    """The map Y after the descent. X: the places of its rows in the data; near: the nearest rows of every row there, those of kept_ranks(k, known); epochs: those of the optimisation before.
    pages: the main memory of a fit that does not fit on the device (see `_stream`); X is then a table in it, and near that of all known neighbours."""
    steps = round(_STEPS * epochs)
    if steps < 1 or len(Y) < 3:
        return Y
    Y, X, place = Y.clone(memory_format=xp.contiguous_format), X.to(xp.float32).contiguous() if xp.is_tensor(X) else X, None
    if pages is None:                                                                    # rows that are near each other on the map stand near each other in memory too
        place = MapTree(Y).order
        at = xp.empty_like(place).index_copy_(0, place, xp.arange(len(Y), device=Y.device))
        Y, X, near = Y[place].contiguous(), X[place].contiguous(), at[near[place].reshape(-1).long()].view(near.shape).to(xp.int32).contiguous()
    begin, search = round(steps * (1.0 - _LAST)), {steps * z // _LISTS for z in range(_LISTS)}
    order = _Order(Y, X, near, k, known, [(k ** (1.0 - t / begin), 1.0, False) if t < begin else (1.0, 1.0 - (t - begin) / (steps - begin), True) for t in range(steps)], pages)
    try:
        for t in range(steps):
            if t in search:
                order.search(Y)
            order.step(Y, t)
    finally:
        if order.recorded is not None:
            order.recorded.clear()
    mu = Y.mean(0, keepdim=True, dtype=xp.float64).to(Y.dtype) if Y.is_cuda else xp.from_numpy(np.mean(Y.numpy(), axis=0, dtype=np.float64, keepdims=True)).to(Y.dtype)
    return Y - mu if place is None else xp.empty_like(Y).index_copy_(0, place, Y - mu)
