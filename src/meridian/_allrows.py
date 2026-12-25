"""Optimisation of a 2-D map: every row, at every size, under one law, on the CPU and with CUDA.

Objective: the KL divergence between the neighbour affinities and the Cauchy similarities of the map, normalised patch by
patch, so that groups need not all take the same room (see `PatchNormaliser`); the weighted sum of the KL divergences of the
coarser scales (see `CoarseScales`); and the global-order terms, which correlate the distances between rows and patches.

Schedule: the kernel at row i holds sum_j q_ij^2 rows, q = 1 / (1 + r^2); unlike sum_j q_ij this has no far-field part.
The map starts small, under a kernel that holds as many rows as the first few patches, and grows until the kernel holds as
many as the affinities do, so that every scale is arranged once, while the kernel is as wide as that scale. The count follows
a geometric path at the median row, so that a group which no growth can thin out does not drive it. All the while
- the neighbours pull with their full weight. What they leave of the push is shared equally by the global-order force
  and by links as long as the kernel (see `FarLinks`), because neighbours are all short and cannot answer a wide kernel;
- the global-order force places single rows as far as the kernel does not resolve the patches, and whole patches once it
  does (see `GlobalOrder`);
- pieces of the map jump along their links to places where the objective is lower (see `Moves`).
At the end the kernel stays as wide as the affinities until the map has settled.

The kernels are written in CUDA; on the CPU their twins in `_kernels_cpu` run instead.
"""
from __future__ import annotations

import math

import torch

from ._moves import Moves
from ._opt_cuda import _launch_ex, bary_moments_cuda, bary_reduce_cuda, bary_spread_cuda, patch_grad_2d_cuda
from ._repulsion_cuda import CauchyRepulsion2D, PatchNormaliser
from ._scales import CoarseScales

_W_GLOBAL = 4.8        # weight of the row-to-patch term
_W_PATCH = 1.5         # weight of the patch-to-patch term
_FIRST = 8.0           # patches under the kernel at the start
_STAGES = 14           # n_epochs is the length of that many stages; in one of them the count falls by a factor 4
_UPDATES = 5           # updates per stage, at least, of what changes slowly: the forces of the coarse scales and the normalisers of the push; twice as many of the global-order force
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
extern "C" __global__ void step(float* __restrict__ Y, float* __restrict__ vel, float* __restrict__ gains, const float* __restrict__ push, const float* __restrict__ near, const float* __restrict__ near_mass, const float* __restrict__ far, const float* __restrict__ far_mass,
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
"""


def kernel_sources() -> list[tuple[str, bool]]:
    """Source and fast_math of the CUDA kernels behind a fit over every row."""
    from . import _charts_cuda, _far_links, _graph_cuda, _moves, _opt_cuda, _repulsion_cuda, _targets_cuda
    from ._cuda import _SELECT

    fast = [_repulsion_cuda._SRC, _charts_cuda._SOURCE, _graph_cuda._SRC, _far_links._SRC, _targets_cuda._SRC, _SRC,
            _opt_cuda._BARY_MOM_SRC, _opt_cuda._BARY_REDUCE_SRC, _opt_cuda._BARY_SPREAD_SRC, _opt_cuda._PATCH_GRAD_2D_SRC]
    return [(s, True) for s in fast] + [(s, False) for s in (_graph_cuda._SEARCH, _far_links._SRC, _moves._SRC, _SELECT)]


@torch.no_grad()
def stress_layout(D, mass, Z, n_iter: int = 200):
    """Start layout of the patches: minimise sum_ij m_i m_j (1 - |z_i - z_j| / D_ij)^2 by majorisation, from Z.

    Every distance counts by its relative error, so separate groups are laid out correctly inside and not
    only placed correctly; the two main axes of all distances would shrink their insides to points.
    """
    like, (D, mass, Z) = Z, (t.double().to("cpu" if len(Z) <= 128 else Z.device) for t in (D, mass, Z))                  # small matrices take less time on the CPU
    D = D.clamp_min(1e-6 * float(D.median()) + 1e-30)
    m = (mass / mass.sum()).clamp_min(1e-6)
    W = m[:, None] * m[None] / D.square()
    W.fill_diagonal_(0.0)
    inverse = torch.linalg.pinv(torch.diag(W.sum(1)) - W, hermitian=True)
    WD, z = W * D, Z
    noise = torch.randn(z.shape, generator=torch.Generator(device="cpu").manual_seed(0), dtype=torch.float64).to(z.device)
    z = z + 1e-3 * z.square().sum(1).mean().sqrt() * noise                                       # separates patches that coincide in Z
    r = torch.cdist(z, z)
    z = z * ((WD * r).sum() / (W * r.square()).sum().clamp_min(1e-300))
    for i in range(n_iter):
        B = -WD / torch.cdist(z, z).clamp_min(1e-12)
        B.fill_diagonal_(0.0)
        B.diagonal().sub_(B.sum(1))
        new = inverse @ (B @ z)
        done = i % 10 == 9 and float((new - z).norm() / new.norm().clamp_min(1e-300)) < 1e-3
        z = new
        if done:
            break
    return z.to(like)


def typical_group(levels, patch, n_patch: int) -> float:
    """Number of rows in the group of the median row.

    Groups come from the partition behind the global-order term, which cuts the patch graph at its weak links with
    weights between 0 (no cut) and 1 (no link). What it leaves over belongs to the whole map.
    """
    N, dev = len(patch), patch.device
    rows = torch.bincount(patch, minlength=n_patch).double()
    rest, size = torch.ones(n_patch, device=dev, dtype=torch.float64), torch.zeros(n_patch, device=dev, dtype=torch.float64)
    for lv in levels[1:]:
        group = lv["cl"].long()
        on, group = group >= 0, group.clamp_min(0)
        total = torch.zeros(int(lv["n_comp"]), device=dev, dtype=torch.float64)
        weight = lv["comp_w"].double() / (total.index_add(0, group[on], rows[on]) / N).clamp_min(1e-30).pow(0.25)      # without the size factor of the global-order term
        w = torch.where(on, weight[group], torch.zeros_like(rest))
        size += w * total.index_add(0, group, rows * (w > 0.0))[group]
        rest -= w
    return float((size + rest.clamp_min(0.0) * N).float()[patch].median())


class GlobalOrder:
    """Correlation between the distances of the input and those of the map, row to patch and patch to patch.

    The force on a row is own * (its own force) + (1 - own) * (mean force of its patch). With a kernel that holds `count` rows
    and M rows per patch, own = count / (count + M): under a wide kernel rows are placed one by one, and a
    patch the kernel resolves is moved as a whole, its inside being left to the neighbours.
    """

    def __init__(self, targets, lm_idx, B_vals, lm_mass, patch_terms, gamma: float):
        M, dev = len(lm_mass), lm_mass.device
        self.targets, self.idx, self.B, self.terms = targets, lm_idx, B_vals, patch_terms
        self.w_row, self.w_patch = _W_GLOBAL * float(gamma), _W_PATCH * float(gamma)
        self.rows_per_patch = len(lm_idx) / M
        self.inv_mass = (1.0 / lm_mass.clamp_min(1e-8)).contiguous()
        self.z, self.g_patch, self.v = torch.empty((M, 2), device=dev), torch.empty((M, 2), device=dev), torch.empty(M, device=dev)
        self.moments, self.sums = torch.empty((M, 4), device=dev, dtype=torch.float64), torch.empty(3, device=dev, dtype=torch.float64)

    def own(self, count: float) -> float:
        return count / (count + self.rows_per_patch)

    def locate_patches(self, Y, step: int = 1 << 20) -> None:
        """Centre and variance of every patch on the map."""
        if bary_moments_cuda(Y, self.idx, self.B, self.inv_mass, self.moments, self.z, self.v, t_var=1.0, b2=0.0):
            return
        self.moments.zero_()                                                                      # that kernel takes at most 512 patches
        for a in range(0, len(Y), step):
            y = Y[a:a + step].double()
            row = torch.cat([y, y.square().sum(1, keepdim=True), torch.ones_like(y[:, :1])], 1)
            for j in range(self.idx.shape[1]):
                self.moments.index_add_(0, self.idx[a:a + step, j], row * self.B[a:a + step, j:j + 1])
        c = self.moments[:, :3] / self.moments[:, 3:].clamp_min(1e-12)
        self.z.copy_(c[:, :2])
        self.v.copy_((c[:, 2] - c[:, :2].square().sum(1)).clamp_min(0.0))

    def __call__(self, Y, out, count: float):
        """Writes the force on every row into out."""
        own = self.own(count)
        self.locate_patches(Y)
        self.targets(Y, self.z, self.v, out)
        ok = bary_reduce_cuda(out, self.idx, self.B, self.inv_mass, self.g_patch) is not None
        ok = ok and bary_spread_cuda(self.g_patch, self.idx, self.B, out, alpha_self=own, alpha_spread=1.0 - own)
        out.sub_(out.mean(0, keepdim=True)).mul_(self.w_row)
        if self.terms is not None:
            ok = ok and patch_grad_2d_cuda(self.z, *self.terms, self.sums, self.g_patch)
            ok = ok and bary_spread_cuda(self.g_patch, self.idx, self.B, out, alpha_self=1.0, alpha_spread=self.w_patch)
        if not ok:
            raise RuntimeError("CUDA kernel launch failed")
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


@torch.no_grad()
def optimize_all_rows(Y, graph, links, *, typical, between, lm_idx, B_vals, lm_mass, targets, patch_terms, gamma, n_epochs, seed, grid_size=None,
                      warm=False, length=None):
    """Return the optimised (N, 2) map. Y: start map; graph: SharedNeighborGraph; links: FarLinks; typical: see typical_group; between: sums of the
    affinities between patches; targets: PatchTargets or None; warm: Y is a finished map, whose patches keep their arrangement; length: number of
    epochs of the whole run, instead of n_epochs for _STAGES stages."""
    N, dev = len(Y), Y.device
    push = CauchyRepulsion2D(N, dev, grid_size, PatchNormaliser(lm_idx, B_vals, between))
    scales = CoarseScales(links, push, grid_size) if links.levels > 0 else None
    order = GlobalOrder(targets, lm_idx, B_vals, lm_mass, patch_terms, gamma) if targets is not None and gamma > 0.0 else None
    moves = Moves(graph, links, order, seed=seed)
    Y = Y - Y.mean(0, keepdim=True)
    near, vel, gains, near_mass = torch.empty_like(Y), torch.zeros_like(Y), torch.ones_like(Y), (graph.row_mass() * N).clamp_min(1.0)
    far, far_mass = (torch.empty_like(Y), torch.empty_like(near_mass)) if links.levels > 0 else (None, None)
    slow, slowed = (torch.empty_like(Y), 1.0) if scales is not None else (None, 0.0)                # a force that is not renewed in every epoch, and by how much the map has shrunk it since
    ordered, aged = (torch.empty_like(Y), 1.0) if order is not None else (None, 0.0)
    lr = max(N / 12.0, 1.0)
    stable = N / (2.0 * lr)                                                              # largest stable step over lr, at attraction 1

    # The start layout places patches, and the kernel starts wide enough to rearrange the next ones. But a group is torn under a kernel wider than
    # itself, so the kernel stays a factor 4, one level of links, below the typical group.
    widest = min((1.0 if warm else _FIRST) * N / len(lm_mass), 0.25 * typical)
    for _ in range(12):
        push(Y, count=True)
        count = max(float(_typical(push.held)), 1e-12)
        shrink = 0.5 * math.log(count / widest)                                          # rows held fall with the square of the scale
        if abs(shrink) < 0.02:
            break
        Y = Y * math.exp(min(max(shrink, -1.0), 1.0))
    end = math.log(graph.held())
    begin = max(math.log(count), end)
    stages = (begin - end) / math.log(4.0)
    stage = n_epochs / _STAGES if length is None else length / (stages + 1.0)
    n_unfold, n_settle = max(1, round(stage * stages)), max(1, round(stage))
    # A force that stays the same while the momentum forgets where it came from carries the map past its target: sheets tear. However long a stage
    # is, the global-order force is therefore renewed within the memory of the momentum, and the weaker ones within twice that.
    memory = 1.0 / (1.0 - _MOMENTUM)
    pause, often = max(1, round(min(stage / _UPDATES, 2.0 * memory))), max(1, round(min(stage / (2 * _UPDATES), memory)))

    for epoch in range(n_unfold + n_settle):
        path = end + (begin - end) * max(1.0 - (epoch + 1) / n_unfold, 0.0)              # log of the rows that the kernel is to hold
        target = math.exp(path)
        renew = epoch % pause == min(1, pause - 1) or epoch == 0                         # right after the moves
        if scales is not None and renew:
            scales(Y, target, slow)
            slowed = 1.0
        rep, Z = push(Y, count=True, renew=renew)
        graph.attract(Y, near)
        if order is not None and epoch % often == 0:
            order(Y, ordered, target)
            aged = 1.0
        match = links.matching(target)
        linked = sum(match) > 0.0
        if linked:
            links.attract(Y, match, far, far_mass)
        sums = torch.zeros(7, device=dev, dtype=torch.float64)
        _run(b"balance", (Y, rep, near, far if linked else None, ordered, sums), (N,), N)
        Z, count, outward, pull, stretch, against, whole, x0, y0 = torch.cat([Z, _typical(push.held)[None].double(), sums]).tolist()        # the epoch waits for the device only here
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
        if order is not None:
            targets.rescaled(grown)
        if epoch % (2 * pause) == pause and epoch < n_unfold + n_settle - 2 * pause:                         # the last rows to move need some epochs to settle
            moves(Y, vel, push, scales, count, rho, [mu / rho * w for w in match], w_order)
    return Y - Y.mean(0, keepdim=True)
