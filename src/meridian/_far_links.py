"""Links of a row to rows far beyond its nearest neighbours: samples of its neighbourhoods at wider scales (2-D maps).

A wide kernel pushes groups of rows apart, and links to the nearest rows, all short, cannot answer that push: while
the map unfolds, links as long as the kernel do. Once the kernel is narrower than a level reaches, the level goes on
as a scale of its own, under a kernel as wide as it reaches (see `CoarseScales`).

Level l = 1, 2, ... splits all rows at random into teams, so many that the s nearest team mates of a row lie
among its 4 k 4^l nearest rows. A row has s links per level, all of the same weight, and every row is a
target as often as any other. The levels are the steps of a sum over all scales: finer or coarser steps, with a
weight in proportion to their logarithm, give the same map.
"""
from __future__ import annotations

import math

import torch

from ._graph_cuda import _FIRST_LISTS, _squared_distances
from ._opt_cuda import _launch_ex

_STEP = 4.0            # factor between the reaches of neighbouring levels
_W_SCALE = 1.0 / 6.0   # weight of the scales beyond the nearest neighbours, for every factor 4 of reach
_ENOUGH = 4.0          # rows searched for the mates of a level, over the rows within its reach

_SRC = r"""
// The s nearest team mates of row i in the inverted lists nearest to its own, until these hold `enough` rows. Tickets are a random numbering of all rows, a team is a range of
// tickets, and member holds the rows of every list by ascending ticket. A place without a mate gets i itself: such a link exerts no force. stretch2: how much longer the way between
// two patches is along the data than straight, squared; null if there is no difference.
extern "C" __global__ void team_mates(const float* __restrict__ X, const int* __restrict__ list, const int* __restrict__ start, const int* __restrict__ near,
    const int* __restrict__ member, const int* __restrict__ member_ticket, const int* __restrict__ ticket, const int* __restrict__ patch, const float* __restrict__ stretch2, int* __restrict__ to,
    const int N, const int D, const int n_near, const int first, const float enough, const int n_team, const int s, const int offset, const int m, const int n_patch) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const long long i = member[r];                       // neighbouring threads: rows of one list and mostly of one team, which read the same candidates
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
// sum over the links of i, both ways, of weight[l] / (2 s) * (y_i - y_j) / (width2[l] + |y_i - y_j|^2); mass_i = sum of the weights (mass may be null).
extern "C" __global__ void attract_far(const float2* __restrict__ Y, const int* __restrict__ to, const long long* __restrict__ ptr, const int* __restrict__ rev,
    const unsigned char* __restrict__ rev_level, const float* __restrict__ weight, const float* __restrict__ width2, float* __restrict__ out, float* __restrict__ mass,
    const int N, const int m, const int s, const float scale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float2 y = Y[i];
    const float half = 0.5f / s;
    float fx = 0.f, fy = 0.f, sum = 0.f;
    const long long n_rev = ptr[i + 1] - ptr[i];
    for (long long e = 0; e < m + n_rev; ++e) {
        const long long p = ptr[i] + e - m;
        const int l = e < m ? (int)e / s : rev_level[p];
        const float a = half * weight[l];
        if (a == 0.f) continue;
        const float2 z = Y[e < m ? to[i * m + e] : rev[p]];
        const float dx = y.x - z.x, dy = y.y - z.y, c = a / (width2[l] + dx * dx + dy * dy);
        fx += c * dx; fy += c * dy; sum += a;
    }
    out[2 * i] = fx * scale; out[2 * i + 1] = fy * scale;
    if (mass) mass[i] = sum;
}
"""


def level_sizes(N: int, k: int) -> tuple[int, int]:
    """Number of levels, and links per row in each: the longest links reach at most all rows, and all levels together have about k links."""
    levels = max(0, math.floor(math.log(N / (4.0 * k), _STEP) + 1e-9))
    return levels, math.ceil(k / max(levels, 1))


class FarLinks:
    """X: rows in the order of their inverted lists; lists: the list of every row.

    On a rolled-up sheet the nearest rows of a wide neighbourhood lie on other turns of the roll. stretch[P, Q] tells how much longer the way
    from patch P to patch Q is along the data than straight, and distances between rows are stretched like those of their patches.
    """

    @torch.no_grad()
    def __init__(self, X: torch.Tensor, lists: torch.Tensor, k: int, *, seed: int, patch: torch.Tensor | None = None, stretch: torch.Tensor | None = None):
        (N, D), dev = X.shape, X.device
        self.N, self.k = N, k
        self.levels, self.s = level_sizes(N, k)
        if self.levels == 0:
            return
        if self.s > 64:
            raise ValueError(f"FarLinks supports at most s=64 links per level (got s={self.s} for N={N}, k={k})")
        s = self.s
        self.to = torch.empty((N, self.levels * s), device=dev, dtype=torch.int32)
        size = torch.bincount(lists)
        start = torch.zeros(len(size) + 1, device=dev, dtype=torch.int32)
        start[1:] = size.cumsum(0)
        center = torch.zeros((len(size), D), device=dev, dtype=torch.float64)
        step = max(1, (1 << 25) // D)
        for a in range(0, N, step):
            center.index_add_(0, lists[a:a + step], X[a:a + step].double())
        center /= size.clamp_min(1)[:, None]
        n_near = min(len(size), _FIRST_LISTS + 4 * math.ceil(_ENOUGH * self.reach * len(size) / N))                  # short lists: up to four times as many as of mean length
        n_patch, stretch2 = 0, None
        if stretch is not None:
            n_patch, stretch2, patch = len(stretch), stretch.float().square().contiguous(), patch.to(torch.int32)
            of_list = torch.bincount(lists * n_patch + patch, minlength=len(size) * n_patch).view(-1, n_patch).argmax(1)                # the patch of most of its rows
        near = []
        for a, d2 in _squared_distances(center, center):
            if stretch is not None:
                d2 *= stretch2[of_list[a:a + len(d2)]][:, of_list]
            near.append(d2.masked_fill_(size == 0, float("inf")).topk(n_near, largest=False).indices.to(torch.int32))
        near = torch.cat(near)
        ticket = torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(int(seed) + 41), device=dev)
        member = (lists * N + ticket).argsort()
        table = (lists.to(torch.int32), start, near.contiguous(), member.to(torch.int32), ticket[member].to(torch.int32), ticket.to(torch.int32), None if stretch is None else patch, stretch2)
        del member, ticket
        for l in range(1, self.levels + 1):
            rows = 4.0 * k * _STEP ** l
            if not _launch_ex(_SRC, b"team_mates", (X, *table, self.to), (N, D, n_near, _FIRST_LISTS, _ENOUGH * rows, max(1, round(rows / s)), s, (l - 1) * s, self.levels * s, n_patch),
                              (N + 255) // 256, 256):
                raise RuntimeError("CUDA kernel launch failed")
        del table
        self._reverse()

    def _reverse(self, step: int = 1 << 24) -> None:
        """The links that end at each row, and their levels."""
        N, m, to = self.N, self.to.shape[1], self.to.view(-1)
        count = torch.zeros(N, device=to.device, dtype=torch.int64)
        for a in range(0, len(to), step):
            count += torch.bincount(to[a:a + step], minlength=N)
        self.ptr = torch.zeros(N + 1, device=to.device, dtype=torch.int64)
        self.ptr[1:] = count.cumsum(0)
        self.rev = torch.empty(len(to), device=to.device, dtype=torch.int32)
        self.rev_level = torch.empty(len(to), device=to.device, dtype=torch.uint8)
        j0 = 0
        while j0 < N:                                                                           # in blocks of targets, so that sorting takes little memory
            j1 = min(N, max(int(torch.searchsorted(self.ptr, self.ptr[j0] + step, right=True)) - 1, j0 + 1))
            e = torch.cat([((to[a:a + step] >= j0) & (to[a:a + step] < j1)).nonzero().squeeze(1) + a for a in range(0, len(to), step)])
            e = e[to[e].argsort(stable=True)]
            a = int(self.ptr[j0])
            self.rev[a:a + len(e)] = torch.div(e, m, rounding_mode="floor").to(torch.int32)
            self.rev_level[a:a + len(e)] = torch.div(e % m, self.s, rounding_mode="floor").to(torch.uint8)
            j0 = j1

    @property
    def reach(self) -> float:
        """Rank up to which the longest links reach (an affinity shell if there are none)."""
        return 4.0 * self.k * _STEP ** self.levels

    def matching(self, count: float) -> list[float]:
        """Weights of the levels that reach as far as a kernel holding `count` rows: linear in log(count) between two levels."""
        level = min(max(math.log(max(count, 1.0) / (4.0 * self.k), _STEP), 0.0), float(self.levels))
        return [max(0.0, 1.0 - abs(l - level)) for l in range(1, self.levels + 1)]

    def passed(self, count: float) -> list[tuple[float, float]]:
        """For every level, its weight as a scale of its own when the kernel holds `count` rows, and the width, in units of the kernel, of one
        that holds as many rows as the level reaches. A level counts once the kernel is narrower than it reaches, in full from one step on."""
        reach = [4.0 * self.k * _STEP**l for l in range(1, self.levels + 1)]
        full = _W_SCALE * math.log(_STEP, 4.0)
        return [(full * min(max(math.log(r / count, _STEP), 0.0), 1.0), math.sqrt(r / count)) for r in reach]

    def attract(self, Y: torch.Tensor, weights: list[float], out: torch.Tensor, mass: torch.Tensor | None = None, widths: list[float] | None = None) -> None:
        """Gradient 4 / N sum_j w_ij (y_i - y_j) / (s^2 + |y_i - y_j|^2) into out, sum_j w_ij into mass; the weights of a level sum to 1 per row on
        average, and s is its width (1 if none are given)."""
        w = torch.tensor(weights, device=Y.device, dtype=torch.float32)
        w2 = torch.ones_like(w) if widths is None else torch.tensor(widths, device=Y.device, dtype=torch.float32).square_()
        if not _launch_ex(_SRC, b"attract_far", (Y, self.to, self.ptr, self.rev, self.rev_level, w, w2, out, mass),
                          (self.N, self.to.shape[1], self.s, 4.0 / self.N), (self.N + 255) // 256, 256, fast_math=True):
            raise RuntimeError("CUDA kernel launch failed")
