"""Moves of whole pieces of a map along their links, kept when the objective falls (2-D maps)."""
from __future__ import annotations

from . import _arrays as xp

from ._edge_storage import _VIEWS, edges, outgoing, select
from ._kernel import flat
from ._opt_cuda import _launch_ex

_LARGEST = 8192
_TRIES = 4
_AT_ONCE = 1 << 20
_JOIN = 16

_SRC = flat(_VIEWS + r"""
__device__ __forceinline__ int root_of(int* parent, int i) {
    int p = parent[i];
    while (p != i) { const int g = parent[p]; if (g != p) parent[i] = g; i = p; p = g; }
    return i;
}
extern "C" __global__ void join(const float2* __restrict__ Y, const int* slots, const unsigned short* weights,
        const uint2* page, const unsigned char* upper, int* parent, const int N, const int k, const float reach2) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / JOIN_TEAM;
    if (i >= N) return;
    for (int s = threadIdx.x % JOIN_TEAM; s < k; s += JOIN_TEAM) {
        const Edges links = {slots, weights, page, upper};
        const int j = links.id(i * k + s, (int)i);
        const float dx = Y[i].x - Y[j].x, dy = Y[i].y - Y[j].y;
        if (dx * dx + dy * dy >= reach2) continue;
        int a = root_of(parent, (int)i), b = root_of(parent, j);
        while (a != b) {
            if (a < b) { const int t = a; a = b; b = t; }
            const int seen = atomicCAS(&parent[a], a, b);
            if (seen == a) break;
            a = root_of(parent, seen); b = root_of(parent, b);
        }
    }
}
extern "C" __global__ void flatten(int* parent, const int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int p = parent[i];
    while (parent[p] != p) p = parent[p];
    parent[i] = p;
}
constexpr int TRIALS = PROPOSAL_COUNT;
__device__ __forceinline__ void difference(float* e, const float2* next, float2 a, float2 b, float w, float width) {
    float dx = a.x - b.x, dy = a.y - b.y, before = TAIL * width + dx * dx + dy * dy;
    #pragma unroll
    for (int j = 0; j < TRIALS; ++j) {
        float x = next[j].x - b.x, y = next[j].y - b.y;
        e[j] += TAIL * w * logf((TAIL * width + x * x + y * y) / before);
    }
}
extern "C" __global__ void link_change(const float2* Y, const float2* step, const int* row, const int* piece,
        const int* slots, const unsigned short* weights, const uint2* page, const unsigned char* upper,
        const long long* ptr, const int* rev, const unsigned short* rev_w, const uint2* rev_page, const unsigned char* rev_upper,
        const void* to, const unsigned char* high, const long long* far_ptr, const int* far_rev, const unsigned char* far_level,
        const float* weight, const float* kept, const float* width2,
        float* out, int n, int k, int m, int s, int pieces, float rho) {
    long long r = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= n) return;
    int lane = threadIdx.x % 32;
    Edges f = {slots, weights, page, upper}, b = {rev, rev_w, rev_page, rev_upper};
    Distant d = {to, high, far_rev, far_level};
    long long i = row[r];
    int own = piece[i];
    float2 y = Y[i], next[TRIALS];
    float energy[TRIALS] = {};
    #pragma unroll
    for (int a = 0; a < TRIALS; ++a) {
        float2 u = step[(long long)a * pieces + own];
        next[a] = make_float2(y.x + u.x, y.y + u.y);
    }
    for (long long p = lane; p < k + ptr[i + 1] - ptr[i]; p += 32) {
        bool forward = p < k;
        long long u = forward ? i * k + p : ptr[i] + p - k;
        int j = forward ? f.id(u, i) : b.id(u, i);
        if (piece[j] != own) difference(energy, next, y, Y[j], forward ? f.weight(u) : b.weight(u), 1.f);
    }
    if (m) {
        for (long long p = lane; p < m + far_ptr[i + 1] - far_ptr[i]; p += 32) {
            long long u = far_ptr[i] + p - m;
            int j = p < m ? d.forward(i * m + p) : d.source(u);
            if (piece[j] == own) continue;
            int l = p < m ? (int)p / s : d.scale(u);
            if (weight[l] != 0.f) difference(energy, next, y, Y[j], 0.5f / s * weight[l], 1.f);
            if (kept[l] != 0.f) difference(energy, next, y, Y[j], 0.5f / s * kept[l], width2[l]);
        }
    }
    #pragma unroll
    for (int a = 0; a < TRIALS; ++a) {
        float val = energy[a];
        #pragma unroll
        for (int t = 16; t; t /= 2) val += __shfl_xor_sync(0xffffffffu, val, t);
        if (lane == a % 32) out[(long long)a * n + r] = rho * val;
    }
}
""".replace("PROPOSAL_COUNT", str(_TRIES)).replace("JOIN_TEAM", str(_JOIN)))


def _run(name, tensors, scalars, n):
    if not _launch_ex(_SRC, name, tensors, scalars, (n + 255) // 256, 256):
        raise RuntimeError("CUDA kernel launch failed")


class Moves:
    """graph: SharedNeighborGraph; links: FarLinks; order: GlobalOrder or None."""

    def __init__(self, graph, links, order, *, seed: int):
        self.graph, self.links, self.order = graph, links, order
        self.gen = xp.Generator(device=graph.idx.device).manual_seed(int(seed) + 59)

    @xp.no_grad()
    def _components(self, Y: xp.Tensor, reach2: float) -> xp.Tensor:
        N, dev = len(Y), Y.device
        parent = xp.arange(N, device=dev, dtype=xp.int32)
        if dev.type == "cuda":
            _run(b"join", (Y, *outgoing(self.graph), parent), (N, self.graph.k, float(reach2)), N * _JOIN)
        else:
            _run(b"join", (Y, self.graph.idx, parent), (N, self.graph.k, float(reach2)), N)
        _run(b"flatten", (parent,), (N,), N)
        return parent

    @xp.no_grad()
    def pieces(self, Y: xp.Tensor, reach2: float) -> tuple[xp.Tensor, xp.Tensor]:
        N, dev = len(Y), Y.device
        parent = self._components(Y, reach2)
        root = parent == xp.arange(N, device=dev, dtype=xp.int32)
        piece = (root.cumsum(0) - 1)[parent.long()].to(xp.int32)
        return piece, xp.bincount(piece)

    def _plan(self, Y, count):
        graph, gen, N, dev = self.graph, self.gen, len(Y), Y.device
        if Y.is_cuda and xp.native():
            from ._native.motion import plan
            piece = self._components(Y, graph.k / count)
            own = None if self.order is None else self.order.own(count)
            partition = plan(Y, piece, float(min(count, _LARGEST)), gen, count, graph.k, own)
            return (piece, *partition) if partition is not None else None

        piece, size = self.pieces(Y, graph.k / count)
        P = len(size)
        from . import _host
        if not Y.is_cuda:
            center, spread = Y.new_empty((P, 2)), Y.new_empty((P,))
        if Y.is_cuda or not _host.run("component_moments", (Y, piece, size, center, spread), ()):
            center = xp.zeros((P, 2), device=dev).index_add_(0, piece, Y) / size[:, None]
            spread = xp.zeros(P, device=dev).index_add_(0, piece, (Y - center.index_select(0, piece)).square().sum(1)) / size
        radius = (2.0 * spread + 1.0 / count).sqrt_()
        free = (size <= min(count, _LARGEST)) & (size < N)
        bold = xp.rand(P, device=dev, generator=gen) < 0.5                                    # two pieces must not swap places: the other half goes only to pieces that stay
        row = free.index_select(0, piece).nonzero().squeeze(1)
        n = len(row)
        if n == 0:
            return None
        total_pieces = P
        active = free.nonzero().squeeze(1)
        P = len(active)
        renumber = xp.full_like(size, -1, dtype=xp.int32)
        renumber[active] = xp.arange(P, dtype=xp.int32, device=dev)
        piece = renumber.index_select(0, piece)
        center, radius, size, bold = center[active], radius[active], size[active], bold[active]
        del renumber, spread, free

        row = row[piece[row].argsort(stable=True)]
        of, row32 = piece[row].long(), row.to(xp.int32)
        ends = xp.zeros(P + 1, device=dev, dtype=xp.int32)
        ends[1:] = xp.bincount(of, minlength=P).cumsum(0)
        A = Y[row].contiguous()
        share = None
        if self.order is not None:
            own = self.order.own(count)
            share = own + (1.0 - own) * size / (size + graph.k)
        del size
        first, last = (ends[of], ends[of + 1]) if Y.is_cuda else (None, None)
        return piece, row, row32, of, A, first, last, ends, center, radius, share, active, bold, total_pieces

    @xp.no_grad()
    def __call__(self, Y, vel, push, scales, count: float, rho: float, far: list[float], w_order: float) -> int:
        graph, links, gen, N, dev = self.graph, self.links, self.gen, len(Y), Y.device
        from . import _host
        plan = self._plan(Y, count)
        if plan is None:
            return 0
        piece, row, row32, of, A, first, last, ends, center, radius, share, active, bold, total_pieces = plan
        del plan
        n, P = len(row), len(active)
        now = [(0.0, 1.0)] * links.levels if scales is None else scales.now
        far = far or [0.0] * links.levels
        far_mass = sum(far)
        weight, kept, width2 = (xp.tensor(v, device=dev, dtype=xp.float32) if links.levels else None for v in (far, [w / rho for w, _ in now], [s * s for _, s in now]))
        shape = (links.to.shape[1], links.s) if links.levels else (0, 1)

        if dev.type == "cuda":
            table = links.arrays() if links.levels else (None,) * 5
            steps, has = xp.zeros((_TRIES, P, 2), device=dev), xp.zeros((_TRIES, P), device=dev, dtype=xp.bool)
            if xp.native():
                distribution = xp.categorical_table(weight, n) if far_mass > 0.0 else None
                gen.source.displacements(graph, links, row32, piece, bold, active, total_pieces,
                                  Y, center, radius, distribution, far_mass, steps, has)
                del distribution
            else:
                for t in range(_TRIES):
                    target = select(graph, row32, xp.randint(0, graph.k, (n,), device=dev, generator=gen))
                    if far_mass > 0.0:
                        level = xp.multinomial(weight, n, replacement=True, generator=gen)
                        other = links.select(row, level * links.s + xp.randint(0, links.s, (n,), device=dev, generator=gen))
                        target = xp.where(xp.rand(n, device=dev, generator=gen) < far_mass / (1.0 + far_mass), other, target)
                        del level, other
                    ticket = (xp.randint(0, 1 << 31, (n,), device=dev, generator=gen) << 32) + xp.arange(n, device=dev)
                    to = piece[target]                                                               # -1: a piece that stays
                    ticket = xp.where((to != of) & (bold[of] | (to < 0)), ticket, -1)
                    drawn = xp.full((P,), -1, device=dev, dtype=xp.int64).scatter_reduce_(0, of, ticket, "amax")
                    has[t] = drawn >= 0
                    target = target[(drawn & 0xFFFFFFFF).clamp_max_(n - 1)]
                    del ticket, drawn, to
                    angle = 2.0 * xp.pi * xp.rand(total_pieces, device=dev, generator=gen)[active]
                    steps[t] = (Y.index_select(0, target) + radius[:, None] * xp.stack([angle.cos(), angle.sin()], 1) - center) * has[t][:, None]
                del angle, target
            del center, radius, bold, active
            change = xp.empty((_TRIES, n), device=dev)
            _run(b"link_change", (Y, steps, row32, piece, *edges(graph), *table, weight, kept, width2, change),
                 (n, graph.k, *shape, P, float(rho)), 32 * n)
            push.prepare(Y, balanced=True)
            push.add_cost(A, row, steps, of, first, last, 1.0, 1.0, change)
            push.release()
            if scales is not None:
                push.add_scales(Y, now, A, row, steps, of, first, last, change)
            values = None
            if self.order is not None:
                self.order.prepare(Y)
                values = self.order.targets.trials(A, steps, of, row32, self.order.z, self.order.v)
            if xp.native():
                from ._native.motion import apply
                weight = self.order.w_row if self.order is not None else 0.0
                return apply(Y, vel, row32, of, ends, steps, has, change, values, share, weight, 0.5 * w_order)
            if values is not None:
                change.addcmul_(share[of], values.mul_(self.order.w_row), value=0.5 * w_order)
                del values
        else:
            table = (links.to, links.ptr, links.rev, links.rev_level) if links.levels else (None,) * 4
            m = _TRIES
            while m > 1 and m * n > _AT_ONCE:
                m //= 2
            parts = range(0, _TRIES, m)
            steps, has = xp.zeros((_TRIES, P, 2), device=dev), xp.zeros((_TRIES, P), device=dev, dtype=xp.bool)
            rand = lambda *sh: xp.rand(sh, device=dev, generator=gen)
            some = lambda high: xp.randint(0, high, (m, n), device=dev, generator=gen)
            from . import _host
            for t in parts:
                # Draw once, in exactly the same order for both executors.
                near = some(graph.k)
                level = coin = pick = None
                chance = far_mass / (1.0 + far_mass)
                if far_mass > 0.0:
                    level = xp.multinomial(weight, m * n, replacement=True, generator=gen).view(m, n)
                    coin = rand(m, n)
                    pick = some(links.s)
                ticket = some(1 << 31)
                target = xp.empty((m, P), device=dev, dtype=xp.int32)
                far_to, tags = (links.to, links.rev_level) if level is not None else (None, None)
                if not _host.run("choose", (graph.idx, piece, row32, ends, bold, near, ticket, level,
                                            coin, pick, far_to, tags, target, has[t:t + m]), (shape[1], chance)):
                    target = graph.host_ids(row, near)
                    if level is not None:
                        target = xp.where(coin < chance, links.select(row, level * links.s + pick), target)
                    ticket = (ticket << 32) + xp.arange(n, device=dev)
                    to = piece[target]
                    ticket = xp.where((to != of) & (bold[of] | (to < 0)), ticket, -1)
                    drawn = xp.full((m, P), -1, device=dev, dtype=xp.int64).scatter_reduce_(1, of.expand(m, n), ticket, "amax")
                    has[t:t + m] = drawn >= 0
                    target = target.gather(1, (drawn & 0xFFFFFFFF).clamp_max_(n - 1))
                    del drawn, to
                del near, ticket, level, coin, pick
                angle = 2.0 * xp.pi * rand(m, total_pieces)[:, active]
                steps[t:t + m] = (Y[target] + radius[:, None] * xp.stack([angle.cos(), angle.sin()], 2) - center) * has[t:t + m, :, None]
            del center, radius, angle, target, active
            change, part = xp.empty((_TRIES, n), device=dev), xp.empty(m * n, device=dev)
            rows, From = row.repeat(m), A.repeat(m, 1)
            rows32, block = rows.to(xp.int32), n * xp.arange(m, device=dev, dtype=xp.int32)[:, None]
            first, last = (ends[of] + block).view(-1), (ends[of + 1] + block).view(-1)
            sites = xp.empty((m * n, 2), device=dev)

            def places():
                for t in parts:
                    if not _host.run("spaces", (A, steps[t:t + m], of, sites), ()):
                        sites.copy_((A + steps[t:t + m, of]).view(-1, 2))
                    yield slice(t, t + m), sites
            graph_arrays = graph.idx, graph.w, graph.ptr, graph.rev, graph.rev_w
            edges_for_trial = (*graph_arrays, *table, weight, kept, width2)
            if _host.run("link_change", (Y, steps, row32, piece, *edges_for_trial, has, change),
                         (n, graph.k, *shape)):
                change.mul_(rho)
            else:
                for t, B in places():
                    _run(b"link_change", (Y, B, rows32, piece, *edges_for_trial, part),
                         (m * n, graph.k, *shape), m * n)
                    change[t] = rho * part.view(m, n)
            fields = [(push, 1.0, 1.0)] + ([] if scales is None else [(p, w, width) for p, (w, width) in zip(scales.pushes, now) if w > 0.0])
            for i, (p, w, width) in enumerate(fields):
                p.prepare(Y / width, balanced=i == 0)
                own_weight = None if p.weight is None else p.weight[rows]
                for t, B in places():
                    _run(b"own_part", (From, B, first, last, own_weight, part), (m * n, width * width), m * n)
                    change[t].add_(p.cost(B / width, rows, part).view(m, n), alpha=w)
                p.release()
            if self.order is not None:
                self.order.prepare(Y)
                if _host.available():
                    values = self.order.targets.trials(A, steps, of, row32, self.order.z, self.order.v)
                    change.addcmul_(share[of], values.mul_(self.order.w_row), value=0.5 * w_order)
                    del values
                else:
                    for t, B in places():
                        change[t].addcmul_(share[of], self.order.change(From, B, rows32).view(m, n), value=0.5 * w_order)
        total = xp.empty((_TRIES, P), device=dev)
        if dev.type == "cuda" or not _host.run("totals", (change, has, ends, total), ()):
            total.zero_().index_add_(1, of, change).masked_fill_(~has, 0.0)
        del change, has
        best, which = total.min(0)
        moved = (best < 0.0)[of]
        Y[row] = xp.where(moved[:, None], A + steps[which, xp.arange(P, device=dev)][of], A)
        vel[row] *= ~moved[:, None]
        return int(moved.sum())
