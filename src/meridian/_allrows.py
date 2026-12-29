"""Optimisation of a 2-D map: every row, at every size, under one law, on the CPU and with CUDA.

Objective: the KL divergence between the neighbour affinities and the similarities of the map (see `_kernel`), with weights by which
every patch is pushed as much as it is held, as far as a cloud in the plane needs it (see `PatchBalance`); the weighted sum of the KL
divergences of the coarser scales (see `CoarseScales`); and the global-order term, which correlates the distances between rows and
patches, over the whole map and inside of every body (see `PatchTargets`).

Schedule: the kernel at row i holds sum_j K_ij / (1 + d_ij^2 / a) rows, those in a disc of radius 1 where the density is even.
The patches are laid out first (see `ranked_distances` and `stress_layout`). The map starts small, under a kernel wide enough to put right what this layout got wrong (see `linked_reach`), and grows
until the kernel holds half a neighbourhood, so that every scale is arranged once, while the kernel is as wide as that scale.
The count follows a geometric path at the median row, so that a group which no growth can thin out does not drive it. All the while
- the neighbours pull with their full weight. What they leave of the push is shared equally by the global-order force
  and by links as long as the kernel (see `FarLinks`), because neighbours are all short and cannot answer a wide kernel;
- the global-order force compares every row with all patches, and places it with its neighbours as far as it is one of them (see
  `GlobalOrder`);
- pieces of the map jump along their links to places where the objective is lower (see `Moves`).
At the end the kernel stays as it is until the map has settled. The neighbours themselves are put in order afterwards (see `_order`).

The kernels are written in CUDA; on the CPU their twins in `_kernels_cpu` run instead.
"""
from __future__ import annotations

import math

import numpy as np

from . import _arrays as xp

from ._kernel import A
from ._moves import Moves
from ._opt_cuda import _launch_ex, bary_moments_cuda
from ._repulsion_cuda import CauchyRepulsion2D, PatchBalance, _SIZES, _transforms
from ._scales import CoarseScales

_LINK = 16.0 * (A - 1.0) / (A + 1.0)                                # mean square of the pull of a link, 4 sqrt(t) / (1 + t / a), over squared distances t with the density of the kernel, (a - 1) / a (1 + t / a)^-a
_RANK = math.sqrt(A) / (4.0 * (math.sqrt(A) + 1.0) ** 2)             # and of the pull of a pair whose rank is off by its spread, sqrt(t) / (2 (t + 1)^(3 / 4)), for a = 3 / 2
_W_GLOBAL = math.sqrt(_LINK / _RANK)                                 # weight of the row-to-patch term: such a pair pulls as much as a link
_STAGES = 14           # n_epochs is the length of that many stages; in one of them the count falls by a factor 4
_UPDATES = 5           # updates per stage, at least, of what changes slowly: the forces of the coarse scales; twice as many of the global-order force
_MOMENTUM = 0.8        # of a step, what goes on in the next one

_SRC = r"""
// Sums over the rows: y . push, y . near, y . far, push . order, push . push, and y. far, order: may be null.
extern "C" __global__ void balance(const float2* __restrict__ Y, const float2* __restrict__ push, const float2* __restrict__ near, const float2* __restrict__ far, const float2* __restrict__ order, double* __restrict__ sums, const int N) {
    __shared__ double part[7][256];
    const int t = threadIdx.x;
    const long long i = (long long)blockIdx.x * 256 + t;
    const bool on = i < N;
    const float2 zero = make_float2(0.f, 0.f), y = on ? Y[i] : zero, r = on ? push[i] : zero, a = on ? near[i] : zero, f = on && far ? far[i] : zero, o = on && order ? order[i] : zero;
    part[0][t] = (double)y.x * r.x + (double)y.y * r.y; part[1][t] = (double)y.x * a.x + (double)y.y * a.y; part[2][t] = (double)y.x * f.x + (double)y.y * f.y;
    part[3][t] = (double)r.x * o.x + (double)r.y * o.y; part[4][t] = (double)r.x * r.x + (double)r.y * r.y; part[5][t] = y.x; part[6][t] = y.y;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) { if (t < w) for (int s = 0; s < 7; ++s) part[s][t] += part[s][t + w]; __syncthreads(); }
    if (t < 7) atomicAdd(&sums[t], part[t][0]);
}
// A step along the sum of the forces, for every coordinate with its own gain (Jacobs), then growth of the map about its centre (x0, y0). A row whose links pull so
// hard that the step would be unstable takes a shorter one: limit / (what its links weigh). far, order, slow: may be null.
__device__ __forceinline__ void apply_step(float* __restrict__ Y, float* __restrict__ vel, float* __restrict__ gains, const float* __restrict__ push, const float* __restrict__ near, const float* __restrict__ near_mass, const float* __restrict__ far, const float* __restrict__ far_mass,
    const float* __restrict__ order, const float* __restrict__ slow, const int N, const float w_near, const float w_far, const float w_order, const float w_slow, const float limit, const float lr, const float mom, const float grown, const float x0, const float y0) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float calm = fminf(limit / (w_near * near_mass[i] + (far ? w_far * far_mass[i] : 0.f)), 1.f);
    for (int d = 0; d < 2; ++d) {
        const long long e = 2 * i + d;
        const float g = calm * (push[e] + w_near * near[e] + (far ? w_far * far[e] : 0.f) + (order ? w_order * order[e] : 0.f) + (slow ? w_slow * slow[e] : 0.f)), v = vel[e];
        const float gain = g * v < 0.f ? gains[e] + 0.2f : fmaxf(gains[e] * 0.8f, 0.01f), u = mom * v - lr * gain * g;
        gains[e] = gain; vel[e] = grown * u; Y[e] = grown * (Y[e] + u - (d ? y0 : x0));
    }
}
extern "C" __global__ void step(float* __restrict__ Y, float* __restrict__ vel, float* __restrict__ gains, const float* __restrict__ push, const float* __restrict__ near, const float* __restrict__ near_mass, const float* __restrict__ far, const float* __restrict__ far_mass,
    const float* __restrict__ order, const float* __restrict__ slow, const int N, const float w_near, const float w_far, const float w_order, const float w_slow, const float limit, const float lr, const float mom, const float grown, const float x0, const float y0) {
    apply_step(Y, vel, gains, push, near, near_mass, far, far_mass, order, slow,
               N, w_near, w_far, w_order, w_slow, limit, lr, mom, grown, x0, y0);
}
extern "C" __global__ void scheduled_step(float* __restrict__ Y, float* __restrict__ vel, float* __restrict__ gains, const float* __restrict__ push, const float* __restrict__ near, const float* __restrict__ near_mass, const float* __restrict__ far, const float* __restrict__ far_mass,
    const float* __restrict__ order, const float* __restrict__ slow, const float* slots, const int N, const float limit, const float lr, const float mom) {
    apply_step(Y, vel, gains, push, near, near_mass, far, far_mass, order, slow,
               N, slots[0], slots[1], slots[2], slots[3], limit, lr, mom, slots[4], slots[5], slots[6]);
}
"""


def kernel_sources(N: int, k: int) -> list[tuple[str, bool]]:
    """Source and fast_math of the CUDA kernels behind a fit over N rows with k neighbours, and behind the places of new rows on its map."""
    from . import _far_links, _graph_cuda, _map_tree, _moves, _opt_cuda, _order, _place, _repulsion_cuda, _targets_cuda
    from ._cuda import _SELECT

    fast = [_repulsion_cuda._SRC, _graph_cuda._SRC, _far_links._SRC, _targets_cuda._SRC, _SRC,
            _opt_cuda._BARY_MOM_SRC, _order.source(_order.width(min(k, N - 1)))]
    exact = [_repulsion_cuda._BOUNDARY, _repulsion_cuda._WEIGHTS, _graph_cuda._SEARCH, _far_links._SRC, _moves._SRC, _SELECT, _map_tree.source(2)]
    return [(s, True) for s in fast] + [(s, False) for s in exact + _place.kernel_sources(N, min(k, N - 1))]


def _stress_update(z, WD, inverse, dest=None, *, cpu=False):
    r = xp.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist") if cpu else xp.cdist(z, z)
    B = -WD / r.clamp_min(1e-12)
    B.fill_diagonal_(0.0)
    B.diagonal().sub_(B.sum(1))
    if cpu:
        from ._host.ops import mm_bt
        bz = mm_bt(B, z.T.contiguous())
        new = mm_bt(inverse, bz.T.contiguous())
    else:
        new = inverse @ (B @ z)
    if dest is None:
        return new
    dest.copy_(new)


def ranked_distances(D, mass, part):
    """The distances between patches that the order force asks for (see `PatchTargets`): the ranks among all pairs, as far as part goes. Two rows of an even disc are as far apart as their rank says.

    A start layout with the distances of the data puts a group that is a thousand times as far out as all others there, and no rank would call it back: beyond the rim every place is as good. part: a number, or one for
    every pair: none for flat data and for sheets, whose distances themselves can be kept. The two are mixed in the logarithm. In a sum the hundredth part of such a distance would still be the largest number.
    """
    d, m, part = (np.asarray(x.double().cpu().numpy() if isinstance(x, xp.Tensor) else x, np.float64) for x in (D, mass, part))
    if len(d) < 3:
        return D
    i, j = np.triu_indices(len(d), 1)
    value, of = np.unique(d[i, j], return_inverse=True)                                       # equal distances have the same rank
    each = np.bincount(of, np.maximum(m[i], 1e-9) * np.maximum(m[j], 1e-9))
    rank = (np.cumsum(each) - 0.5 * each) / each.sum()
    s = np.linspace(0.0, 2.0, 4097)                                                           # so many pairs of an even disc of radius 1 are closer than s
    closer = 1.0 + (2.0 * (s * s - 1.0) * np.arccos(s / 2.0) - s * (1.0 + s * s / 2.0) * np.sqrt(1.0 - s * s / 4.0)) / np.pi
    closer = np.maximum.accumulate(closer.clip(0.0, 1.0))
    unit = np.interp(0.5, rank, value) / np.interp(0.5, closer, s)
    asked = np.zeros_like(d)
    asked[i, j] = asked[j, i] = unit * np.interp(rank, closer, s)[of]
    return xp.from_numpy(d ** (1.0 - part) * asked ** part).to(D.device, D.dtype)


@xp.no_grad()
def stress_layout(D, mass, Z, charts=(), n_iter: int = 200):
    """Start layout of the patches: minimise sum_ij m_i m_j (1 - |z_i - z_j| / D_ij)^2 by majorisation, from Z.

    Every distance counts by its relative error, so separate groups are laid out correctly inside and not
    only placed correctly; the two main axes of all distances would shrink their insides to points.

    charts: (patches, places) of sheets that lie flat already. The main axes of a map with several sheets show each
    of them from the edge, and a line unfolds to either side, here to this and there to that: the sheet would be twisted,
    which nothing in the plane can undo. So every sheet enters as a whole, turned to where its patches lie.
    """
    like, (D, mass, Z) = Z, (t.double().to("cpu" if len(Z) <= 128 else Z.device) for t in (D, mass, Z))                  # small matrices take less time on the CPU
    is_cpu = (like.device.type == "cpu")
    if is_cpu:
        from ._host.ops import det_pinv_sym, det_sum
    D = D.clamp_min(1e-6 * float(D.median()) + 1e-30)
    m = (mass / mass.sum()).clamp_min(1e-6)
    W = m[:, None] * m[None] / D.square()
    W.fill_diagonal_(0.0)
    L_mat = xp.diag(W.sum(1)) - W
    inverse = det_pinv_sym(L_mat, rcond=max(1e-12, len(L_mat) * 2.220446049250313e-16)) if is_cpu else xp.linalg.pinv(L_mat, hermitian=True)
    WD, z = W * D, Z
    noise = xp.randn(z.shape, generator=xp.Generator(device="cpu").manual_seed(0), dtype=xp.float64).to(z.device)
    z = z + 1e-3 * z.square().sum(1).mean().sqrt() * noise                                       # separates patches that coincide in Z
    r = xp.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist") if is_cpu else xp.cdist(z, z)
    z = z * ((det_sum(WD * r) / det_sum(W * r.square()).clamp_min(1e-300)) if is_cpu else ((WD * r).sum() / (W * r.square()).sum().clamp_min(1e-300)))
    for of, chart in charts:
        of, chart = xp.as_tensor(of, device=z.device).long(), xp.as_tensor(chart, device=z.device).double()
        w = m[of, None] / (det_sum(m[of]) if is_cpu else m[of].sum())
        here, chart = (w * z[of]).sum(0), chart - (w * chart).sum(0)
        U, _, V = xp.linalg.svd((w * chart).T @ (z[of] - here))
        z[of] = here + chart @ (U @ V)
    reusable = xp.native() and like.is_cuda and z.shape[1] == 2
    if reusable:
        from ._native.graph import Steps
        from ._native.epochs import stress
        z, WD, inverse = (x.to(like.device).contiguous() for x in (z, WD, inverse))
        other = xp.empty_like(z)
        updates = Steps()

        def update():
            stress(z, WD, inverse, other)

    try:
        for i in range(n_iter):
            if reusable:
                updates.run(i % 2, update)
                new, other = other, z
            else:
                new = _stress_update(z, WD, inverse, cpu=is_cpu)
            done = i % 10 == 9 and (float(det_sum((new - z).square()).sqrt() / det_sum(new.square()).sqrt().clamp_min(1e-300)) if is_cpu else float((new - z).norm() / new.norm().clamp_min(1e-300))) < 1e-3
            z = new
            if done:
                break
    finally:
        if reusable:
            updates.clear()
    return z.to(like)


def linked_reach(between, patch, Z) -> float:
    """Rows that lie as near to a patch, on the start layout Z of the patches, as one that it is linked with: geometric mean over the links.

    This is how far a kernel must reach to bring together what belongs together. Where the data fit into the plane, linked patches lie side by side and
    hardly any other is as near; where they do not, the start layout is wrong over long distances, and only a wide kernel can put it right.
    """
    Z = Z.double()
    distance = xp.cdist(Z, Z)
    order = distance.argsort(1)
    within = xp.empty_like(distance).scatter_(1, order, xp.bincount(patch, minlength=len(Z)).double()[order].cumsum(1))
    links = between.double().clone().fill_diagonal_(0.0)
    total = float(links.sum())
    return math.exp(float((links * within.clamp_min(1.0).log()).sum()) / total) if total > 0.0 else float(len(patch))


class GlobalOrder:
    """Correlation between the distances of the input and those of the map, from rows to patches (see `PatchTargets`).

    What a row says in this about its own place, beside its neighbours, is mostly the noise of its measurement, and would tie every row to a place of its own. So a neighbourhood is placed as one: the force on a row is
    the mean of those on itself and on its k nearest rows, which leaves the places among these to their links. Neighbourhoods overlap, so that nothing parts between them, as patches moved as wholes would at their
    borders. A row feels its own force as well, own of it, all under a wide kernel (see `own`).

    But a row is placed with its neighbours only as far as it is one of them. The nearest rows of an outlying one lie in the middle, and are not placed as it is. And what moves a row that has strayed on the map must
    depend on where it is: the force of its neighbours alone would push it on for good. Let d be the difference between its force and the mean of theirs, and V their variance. If it is one of them, d^2 is V (1 + 1 / k)
    in the mean. So it keeps the share 1 - V (1 + 1 / k) / d^2 of its own force, if that is positive: what a single measurement is worth beside the mean of others like it.
    """

    def __init__(self, targets, graph, lm_idx, B_vals, lm_mass, gamma: float, projection=None):
        self.projection, self.graph = projection, graph
        M, dev = len(lm_mass), lm_mass.device
        self.targets, self.idx, self.B = targets, lm_idx, B_vals
        self.w_row = _W_GLOBAL * float(gamma)
        self.rows_per_patch = len(lm_idx) / M
        self.inv_mass = (1.0 / lm_mass.clamp_min(1e-8)).contiguous()
        self.z, self.v = xp.empty((M, 2), device=dev), xp.empty(M, device=dev)
        self.moments = xp.empty((M, 4), device=dev, dtype=xp.float64)
        self.single = xp.empty((len(lm_idx), 2), device=dev)                                      # the force on every row by itself

    def own(self, count: float) -> float:
        """The part of its say in the order that a row keeps for itself: all of it under a wide kernel; under one that resolves the patches, what it is worth beside the others of its patch. The same for one that jumps (see
        `Moves`)."""
        return count / (count + self.rows_per_patch)

    def locate_patches(self, Y, step: int = 1 << 20) -> None:
        """Centre and variance of every patch on the map."""
        if self.projection is not None:
            self.projection.locate(Y, self.inv_mass, self.z, self.v)
            return
        if bary_moments_cuda(Y, self.idx, self.B, self.inv_mass, self.moments, self.z, self.v, t_var=1.0, b2=0.0):
            return
        self.moments.zero_()                                                                      # that kernel takes at most 512 patches
        for a in range(0, len(Y), step):
            y = Y[a:a + step].double()
            row = xp.cat([y, y.square().sum(1, keepdim=True), xp.ones_like(y[:, :1])], 1)
            for j in range(self.idx.shape[1]):
                self.moments.index_add_(0, self.idx[a:a + step, j], row * self.B[a:a + step, j:j + 1])
        c = self.moments[:, :3] / self.moments[:, 3:].clamp_min(1e-12)
        self.z.copy_(c[:, :2])
        self.v.copy_((c[:, 2] - c[:, :2].square().sum(1)).clamp_min(0.0))

    def prepare(self, Y) -> None:
        """What the price of a jump needs to know of the map: where the patches are, and how far apart pairs of any rank usually are."""
        self.locate_patches(Y)
        self.targets.measure(Y, self.z, self.v)

    def __call__(self, Y, out, own):
        """Writes the force on every row into out. own: see `own`; a number or a tensor of one."""
        self.locate_patches(Y)
        self.targets(Y, self.z, self.v, self.single)
        self.graph.among(self.single, own, out)
        from . import _host
        if out.is_cuda or not _host.run("scale_centered", (out,), (self.w_row,)):
            out.sub_(out.mean(0, keepdim=True)).mul_(self.w_row)
        return out

    def change(self, A, B, row):
        """Per moved row: change of the row-to-patch term, times N, from its place in A to that in B."""
        return self.targets.change(A, B, row, self.z, self.v).mul_(self.w_row)


def _typical(held):
    """Number of rows held by the kernel at the median row, from at most 131,071 rows."""
    return held[::max(1, len(held) >> 16)].median()


def _run(name, tensors, scalars, n):
    if not _launch_ex(_SRC, name, tensors, scalars, (n + 255) // 256, 256, fast_math=True):
        raise RuntimeError("CUDA kernel launch failed")


def _balance(y, rep, near, far, ordered, z, held, totals=None):
    sums = xp.zeros(7, device=y.device, dtype=xp.float64)
    _run(b"balance", (y, rep, near, far, ordered, sums), (len(y),), len(y))
    return xp.cat([z, _typical(held)[None].double(), sums], out=totals)


def _schedule(links, end, begin, n_unfold, n_settle, often, pause):
    for epoch in range(n_unfold + n_settle):
        path = end + (begin - end) * max(1.0 - (epoch + 1) / n_unfold, 0.0)
        target = math.exp(path)
        renew = epoch % pause == min(1, pause - 1) or epoch == 0
        refresh = epoch % often == 0
        move = epoch % (2 * pause) == pause and epoch < n_unfold + n_settle - 2 * pause
        yield path, target, renew, refresh, move, links.matching(target)


@xp.no_grad()
def optimize_all_rows(Y, graph, links, *, widest, between, together, apart, lm_idx, B_vals, lm_mass, targets, gamma, n_epochs, seed, grid_size=None, length=None):
    """Return the optimised (N, 2) map. Y: start map; graph: SharedNeighborGraph; links: FarLinks; widest: rows that the first kernel holds; between:
    the links between the patches; together: how much these hang together (both: see `_bodies`); apart: their distances in the data; targets: PatchTargets
    or None; length: number of epochs of the whole run, instead of n_epochs for _STAGES stages."""
    N, dev = len(Y), Y.device
    projection = None
    if dev.type == "cuda":
        from ._patch_reduce import Projection
        projection = Projection(lm_idx, B_vals, len(lm_mass))
    held = graph.row_mass() * N
    balance = PatchBalance(lm_idx, B_vals, between, held, together, apart, projection)
    direct = grid_size is None and dev.type == "cuda" and xp.native() and N * N <= _transforms(_SIZES["cuda"][0], "cuda")
    if direct:
        # Compare a complete N by N pass with the least possible work
        # in five transforms. Never replace an explicitly requested grid.
        from ._native.direct import Direct
        push = Direct(N, dev, balance)
    else:
        push = CauchyRepulsion2D(N, dev, grid_size, balance)
    scales = CoarseScales(links, push, grid_size) if links.levels > 0 else None
    order = GlobalOrder(targets, graph, lm_idx, B_vals, lm_mass, gamma, projection) if targets is not None and gamma > 0.0 else None
    moves = Moves(graph, links, order, seed=seed)
    Y = Y - Y.mean(0, keepdim=True)
    near, vel, gains, near_mass = xp.empty_like(Y), xp.zeros_like(Y), xp.ones_like(Y), held.clamp_min(1.0)
    far, far_mass = (xp.empty_like(Y), xp.empty_like(near_mass)) if links.levels > 0 else (None, None)
    slow, slowed = (xp.empty_like(Y), 1.0) if scales is not None else (None, 0.0)                # a force that is not renewed in every epoch, and by how much the map has shrunk it since
    ordered, aged = (xp.empty_like(Y), 1.0) if order is not None else (None, 0.0)
    lr = max(N / 12.0, 1.0)
    stable = N / (2.0 * lr)                                                              # largest stable step over lr, at attraction 1

    for _ in range(12):
        push(Y, count=True)
        count = max(float(_typical(push.held)), 1e-12)
        shrink = 0.5 * math.log(count / widest)                                          # rows held fall with the square of the scale
        if abs(shrink) < 0.02:
            break
        Y = Y * math.exp(min(max(shrink, -1.0), 1.0))
    end = math.log(max(0.5 * links.k, 1.0))
    begin = max(math.log(count), end)
    stages = (begin - end) / math.log(4.0)
    stage = n_epochs / _STAGES if length is None else length / (stages + 1.0)
    n_unfold, n_settle = max(1, round(stage * stages)), max(1, round(0.5 * stage))
    # A force that stays the same while the momentum forgets where it came from carries the map past its target: sheets tear. However long a stage
    # is, the global-order force is therefore renewed within the memory of the momentum, and the weaker ones within twice that.
    memory = 1.0 / (1.0 - _MOMENTUM)
    pause, often = max(1, round(min(stage / _UPDATES, 2.0 * memory))), max(1, round(min(stage / (2 * _UPDATES), memory)))

    schedule = _schedule(links, end, begin, n_unfold, n_settle, often, pause)
    if xp.native() and dev.type == "cuda" and not hasattr(graph, "blocks") and not hasattr(links, "blocks"):
        from ._native.epochs import solve
        solve(Y, graph, links, push, scales, order, moves, vel, gains, near, near_mass,
              far, far_mass, ordered, slow, list(schedule), stable, lr)
        return Y - Y.mean(0, keepdim=True)

    for path, target, renew, refresh, move, match in schedule:
        if scales is not None and renew:
            scales(Y, target, slow)
            slowed = 1.0
        rep, Z = push(Y, count=True)
        graph.attract(Y, near)
        if order is not None and refresh:
            order(Y, ordered, order.own(target))
            aged = 1.0
        linked = sum(match) > 0.0
        if linked:
            links.attract(Y, match, far, far_mass)
        args = Y, rep, near, far if linked else None, ordered, Z, push.held
        if xp.native():
            from ._native.commands import emit
            totals = Z.new_empty(9)
            emit(_balance, (*args, totals))
        else:
            totals = _balance(*args)
        Z, count, outward, pull, stretch, against, whole, x0, y0 = totals.tolist()
        del args, totals
        if not math.isfinite(Z + outward + pull):
            raise FloatingPointError("The map contains non-finite coordinates")
        count, outward = max(count, 1e-12), max(-outward, 1e-30)
        # What a force takes up is measured in shares of the push
        kept = max(pull, 0.0) / outward
        taken = max(-aged * against / max(whole, 1e-300), 0.0)                           # Z changes by force . push
        free = 1.0 / max(kept + taken, 1e-30)
        rho, w_order = min(free, 1.0), min(free, 0.5 * (1.0 + free))                     # with too little push for both, both are weakened; else the order force takes half of the room
        mu = max(1.0 - rho * kept - w_order * taken, 0.0) * outward / stretch if linked and stretch > 0.0 else 0.0                       # links as long as the kernel take the other half
        lag = (math.log(count) - path) / min(max(2.0 * outward, 1e-6), 2.0)              # log growth that brings the count to its path
        grown = math.exp(min(max(lag, -0.5), 0.5))
        _run(b"step", (Y, vel, gains, rep, near, near_mass, far if linked else None, far_mass if linked else None, ordered, slow),
             (N, rho, mu, w_order * aged, slowed, stable, lr, _MOMENTUM, grown, x0 / N, y0 / N), N)
        slowed, aged = slowed / grown, aged / grown
        if move:                         # the last rows to move need some epochs to settle
            moves(Y, vel, push, scales, count, rho, [mu / rho * w for w in match], w_order)
    return Y - Y.mean(0, keepdim=True)
