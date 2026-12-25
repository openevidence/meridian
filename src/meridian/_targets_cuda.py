"""Global-order force of the macro patches on every row, with one byte per (patch, row) pair of a component (2-D maps).

Same targets and same gradient as `_population.build_population_state` and `pop_grad_cuda`: for each
level (the whole map, then the weakly linked components of the patch graph) the map distance
a = sqrt(r_il) is regressed on a standardised target T_il that blends the rank and the square root of
the input distance. The targets are rounded to 256 levels, which costs about 0.004 of their spread.
"""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex
from ._population import _normalize_b_rows, compute_patch_moments_x

_BINS = 1 << 14        # bins of the distance histogram behind the ranks (linear interpolation inside a bin)
_WARP = 64.0           # the histogram is logarithmic beyond 1 / _WARP of the distance range

_SRC = r"""
// The bytes of 256 consecutive rows lie together: base[row / 256] + 256 * (rank of the patch in its component) + row % 256. member[first[c] ...]: the patches of component c.
// sums (per row): w a, w a^2, w T, w T a with a = sqrt(r) - sqrt(r0) free of cancellation
extern "C" __global__ void patch_pull(const float2* __restrict__ Y, const float2* __restrict__ Z, const float* __restrict__ var, const float* __restrict__ q,
    const unsigned char* __restrict__ code, const long long* __restrict__ base, const int* __restrict__ comp_row, const int* __restrict__ first, const int* __restrict__ member,
    const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight, float* __restrict__ out, float* __restrict__ sums, const int N, const float b2, const float root) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const int c = comp_row[i];
    float* s = sums + 4 * i;
    s[0] = s[1] = s[2] = s[3] = 0.f;
    if (c < 0) return;
    const unsigned char* at = code + base[blockIdx.x] + threadIdx.x;
    const float r0 = sqrtf(b2), a0 = sqrtf(r0);
    const float lo = decode[2 * c], step = decode[2 * c + 1], mean_T = fit[3 * c], slope = fit[3 * c + 1] / root, mean_a = (fit[3 * c + 2] + a0) * root - a0;
    const float2 y = Y[i];
    const int begin = first[c], n = first[c + 1] - begin;
    float gx = 0.f, gy = 0.f, s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int m = 0; m < n; ++m) {
        const int l = member[begin + m];
        const float dx = y.x - Z[l].x, dy = y.y - Z[l].y, e = fmaxf(dx * dx + dy * dy + var[l], 0.f);
        const float r = sqrtf(e + b2), sr = sqrtf(r), a = e / ((r + r0) * (sr + a0)), w = q[l];
        const float T = lo + step * (float)at[256 * m];
        const float g = -0.5f * w * (T - mean_T - slope * (a - mean_a)) / (sr * r);
        gx += g * dx; gy += g * dy;
        s0 += w * a; s1 += w * a * a; s2 += w * T; s3 += w * T * a;
    }
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
    const float m = weight[i] / (float)N;
    out[2 * i] += m * gx; out[2 * i + 1] += m * gy;
}
// The rows' sums, over every component. At most 512 components.
extern "C" __global__ void component_sums(const float* __restrict__ sums, const int* __restrict__ comp_row, double* __restrict__ total, const int N, const int nc) {
    __shared__ double s[4 * 512];
    const int t = threadIdx.x;
    for (int j = t; j < 4 * nc; j += 256) s[j] = 0.0;
    __syncthreads();
    const long long i = (long long)blockIdx.x * 256 + t;
    if (i < N && comp_row[i] >= 0) for (int j = 0; j < 4; ++j) atomicAdd(&s[4 * comp_row[i] + j], (double)sums[4 * i + j]);
    __syncthreads();
    for (int j = t; j < 4 * nc; j += 256) if (s[j] != 0.0) atomicAdd(&total[j], s[j]);
}
// fit: per component the mean of T, the slope of T on a, and the mean of a. A component in one place has no slope.
extern "C" __global__ void regress(const double* __restrict__ total, const double* __restrict__ n_row, float* __restrict__ fit, const int nc) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= nc) return;
    const double n = n_row[c], a = total[4 * c] / n, aa = total[4 * c + 1] / n, T = total[4 * c + 2] / n, Ta = total[4 * c + 3] / n, spread = aa - a * a;
    fit[3 * c] = (float)T;
    fit[3 * c + 1] = spread <= 1e-10 * fmax(aa, 1e-24) ? 0.f : (float)((Ta - a * T) / fmax(spread, 1e-30));
    fit[3 * c + 2] = (float)a;
}
// Change of the potential of this force, times N, when row[r] moves from A[r] to B[r] while the regression stays as it is.
extern "C" __global__ void patch_change(const float2* __restrict__ A, const float2* __restrict__ B, const int* __restrict__ row, const float2* __restrict__ Z, const float* __restrict__ var,
    const float* __restrict__ q, const unsigned char* __restrict__ code, const long long* __restrict__ base, const int* __restrict__ comp_row, const int* __restrict__ first,
    const int* __restrict__ member, const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight, float* __restrict__ out, const int n_row, const float b2, const float root) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_row) return;
    const int i = row[r], c = comp_row[i];
    if (c < 0) return;
    const unsigned char* at = code + base[i / 256] + i % 256;
    const float lo = decode[2 * c], step = decode[2 * c + 1], mean_T = fit[3 * c], slope = fit[3 * c + 1] / root, mean = (fit[3 * c + 2] + sqrtf(sqrtf(b2))) * root;
    const int begin = first[c], n = first[c + 1] - begin;
    float s = 0.f;
    for (int m = 0; m < n; ++m) {
        const int l = member[begin + m];
        const float ax = A[r].x - Z[l].x, ay = A[r].y - Z[l].y, bx = B[r].x - Z[l].x, by = B[r].y - Z[l].y;
        const float a = sqrtf(sqrtf(fmaxf(ax * ax + ay * ay + var[l], 0.f) + b2)), b = sqrtf(sqrtf(fmaxf(bx * bx + by * by + var[l], 0.f) + b2));
        const float T = lo + step * (float)at[256 * m] - mean_T;
        s -= q[l] * (b - a) * (T - 0.5f * slope * (a + b - 2.f * mean));
    }
    out[r] += weight[i] * s;
}
"""


class PatchTargets:
    """levels: output of `spectral_component_partition`. self(Y, Z, var, out) writes the summed gradient of all levels."""

    @torch.no_grad()
    def __init__(self, X, lm_idx, B_vals, L, w_iso, levels, D_init=None, alpha_pt=None, b2=1.0, block=1 << 22):
        self.N, self.L, self.b2, self.root = len(X), int(L), float(b2), 1.0
        step = max(1, block // self.L)
        self.sums = torch.empty((self.N, 4), device=X.device)
        dist, q = self._input_distances(X, lm_idx, B_vals, float(w_iso), D_init, alpha_pt, step)
        self.levels = [self._encode(dist, q, lv, step) for lv in levels if lv["n_comp"] > 0]

    def rescaled(self, factor: float) -> None:
        """The map was enlarged by this factor: the regression of the previous call goes with it. Roots of distances, a + b2^(1/4), grow with the root of the factor."""
        self.root *= factor ** 0.5

    def _input_distances(self, X, lm_idx, B_vals, w_iso, D_init, alpha_pt, step):
        """dist(a) -> root mean square distance from the rows a: a + step to every patch, and the weight of its rank."""
        N, L, dev = self.N, self.L, X.device
        z, v, q = compute_patch_moments_x(X, lm_idx, B_vals, L)
        mu = z.float().mean(0, keepdim=True)
        zc = (z.float() - mu).contiguous()
        z2 = zc.square().sum(1) + v.float()
        if D_init is None or alpha_pt is None:
            def dist(a):
                x = X[a:a + step] - mu
                return torch.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_(), 1.0 - w_iso
            return dist, q
        idx, B = lm_idx.long(), _normalize_b_rows(B_vals)
        qs = torch.where(q > 0.0, q, torch.ones_like(q))
        P = torch.zeros(L * L, device=dev, dtype=torch.float64)
        for a in range(0, N, step):
            i, b = idx[a:a + step], B[a:a + step]
            P.index_add_(0, (i[:, :, None] * L + i[:, None]).reshape(-1), (b[:, :, None] * b[:, None] / N).reshape(-1))
        d2 = (D_init.double().square() @ (P.view(L, L) / qs[:, None]).T).contiguous()                       # geodesic: patch to patch, averaged over the patch
        a_patch = torch.zeros(L, device=dev, dtype=torch.float64).index_add_(0, idx.reshape(-1), (B / N * alpha_pt.double()[:, None]).reshape(-1)) / qs

        def dist(a):
            x = X[a:a + step] - mu
            A = torch.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_()
            G = torch.zeros_like(A)
            for s in range(idx.shape[1]):
                G.add_((d2[idx[a:a + step, s]] * B[a:a + step, s:s + 1]).float())
            mix = (0.5 * (alpha_pt[a:a + step].double()[:, None] + a_patch[None])).float()
            return A + mix * (G.clamp_min_(0.0).sqrt_() - A), (1.0 - w_iso) * (1.0 - mix)
        return dist, q

    def _encode(self, dist, q, lv, step):
        """Standardised blend of rank and sqrt(distance) within every component of one level, as bytes."""
        N, L, nc, dev, f64 = self.N, self.L, int(lv["n_comp"]), q.device, torch.float64
        row = torch.zeros(N, device=dev, dtype=torch.int32) if lv["cp"] is None else lv["cp"]
        patch = torch.zeros(L, device=dev, dtype=torch.int32) if lv["cl"] is None else lv["cl"]
        patch = torch.where((q > 0.0) & (patch >= 0), patch, torch.full_like(patch, -2)).contiguous()
        on = patch >= 0
        qc = torch.zeros(nc, device=dev, dtype=f64).index_add_(0, patch[on].long(), q[on])
        qn = torch.zeros(L, device=dev, dtype=f64)
        qn[on] = q[on] / qc[patch[on].long()]
        n_row = torch.bincount(row[row >= 0].long(), minlength=nc).double()
        used = (n_row > 0) & (qc > 0)

        def blocks():
            for a in range(0, N, step):
                c = row[a:a + step].long()
                ok = (patch[None] == c[:, None]) & (c >= 0)[:, None]
                yield a, c.clamp_min(0), ok

        def total(c, x):                                                                                # sum over patches, then over the rows of each component
            return torch.zeros(nc, device=dev, dtype=f64).index_add_(0, c, x.double().sum(1))
        qf = qn.float()[None]
        lo = torch.full((nc,), float("inf"), device=dev)
        hi = torch.zeros(nc, device=dev)
        for a, c, ok in blocks():
            A, _ = dist(a)
            lo.scatter_reduce_(0, c, torch.where(ok, A, torch.full_like(A, float("inf"))).amin(1), "amin")
            hi.scatter_reduce_(0, c, torch.where(ok, A, torch.zeros_like(A)).amax(1), "amax")
        lo = torch.where(used, lo, torch.zeros_like(lo))
        scale = _WARP / (hi - lo).clamp_min(1e-12)

        def warp(A, c):
            return torch.log1p((A - lo[c][:, None]).clamp_min_(0.0) * scale[c][:, None]).mul_((_BINS - 1) / math.log1p(_WARP))
        H = torch.zeros(nc * _BINS, device=dev, dtype=f64)
        m1, m2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
        for a, c, ok in blocks():
            A, _ = dist(a)
            w = qf * ok
            m1 += total(c, w * A.sqrt())
            m2 += total(c, w * A)
            H.index_add_(0, (c[:, None] * _BINS + warp(A, c).long().clamp_(0, _BINS - 1)).reshape(-1), w.reshape(-1).double())
        n1 = n_row.clamp_min(1.0)
        m1 /= n1
        sd_root = (m2 / n1 - m1 * m1).clamp_min(0.0).sqrt()
        H = H.view(nc, _BINS) / n1[:, None]
        below = H.cumsum(1) - H
        sd_rank = (H * (below + 0.5 * H - 0.5).square()).sum(1).sqrt()

        def inv(sd):
            return torch.where(sd > 1e-9, 1.0 / sd.clamp_min(1e-9), torch.zeros_like(sd)).float()
        i_root, i_rank, m1f, belowf, Hf = inv(sd_root), inv(sd_rank), m1.float(), below.float().view(-1), H.float().view(-1)

        def target(a, c):
            A, h = dist(a)
            u = warp(A, c)
            b = u.long().clamp_(0, _BINS - 1)
            f = c[:, None] * _BINS + b
            rank = (belowf[f] + Hf[f] * (u - b).clamp_(0.0, 1.0) - 0.5) * i_rank[c][:, None]
            return (1.0 - h) * (A.sqrt() - m1f[c][:, None]) * i_root[c][:, None] + h * rank
        t1, t2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
        t_lo, t_hi = torch.full((nc,), float("inf"), device=dev), torch.full((nc,), -float("inf"), device=dev)
        for a, c, ok in blocks():
            T = target(a, c)
            t_lo.scatter_reduce_(0, c, torch.where(ok, T, t_lo.new_tensor(float("inf"))).amin(1), "amin")
            t_hi.scatter_reduce_(0, c, torch.where(ok, T, t_hi.new_tensor(-float("inf"))).amax(1), "amax")
            T = torch.where(ok, T, T.new_zeros(()))
            t1 += total(c, qf * T)
            t2 += total(c, qf * T * T)
        t_lo, t_hi = torch.where(used, t_lo, torch.zeros_like(t_lo)), torch.where(used, t_hi, torch.zeros_like(t_hi))
        width = (t_hi - t_lo).clamp_min(1e-12) / 255.0                                                 # every component has its own 256 levels
        size = torch.bincount(patch[on], minlength=nc)                                                 # patches per component
        first = torch.zeros(nc + 1, device=dev, dtype=torch.int64)
        first[1:] = size.cumsum(0)
        member = torch.where(on, patch, nc).argsort(stable=True)[:int(first[-1])]
        slot = torch.zeros(L, device=dev, dtype=torch.int64)
        slot[member] = torch.arange(len(member), device=dev) - first[patch[member].long()]
        per_row = torch.zeros((N + 255) // 256 * 256, device=dev, dtype=torch.int32)
        per_row[:N] = torch.where(row >= 0, size[row.clamp_min(0).long()], 0)
        per_block = per_row.view(-1, 256).amax(1).long() * 256
        base = per_block.cumsum(0) - per_block
        code = torch.zeros(int(per_block.sum()), device=dev, dtype=torch.uint8)
        for a, c, ok in blocks():
            u = ((target(a, c) - t_lo[c][:, None]) / width[c][:, None]).round_().clamp_(0, 255).to(torch.uint8)
            i, l = ok.nonzero(as_tuple=True)
            r = i + a
            code[base[r // 256] + 256 * slot[l] + r % 256] = u[i, l]
        t1 /= n1
        i_T = inv((t2 / n1 - t1 * t1).clamp_min(0.0).sqrt()).double()
        decode = torch.stack([(t_lo - t1) * i_T, width * i_T], 1).float().contiguous()
        weight = torch.ones(N, device=dev) if lv["pt_w"] is None else lv["pt_w"].reshape(-1).contiguous()
        return {"code": code, "base": base, "row": row.contiguous(), "first": first.to(torch.int32), "member": member.to(torch.int32), "q": qn.float().contiguous(), "decode": decode, "weight": weight, "n_row": n1, "nc": nc,
                "fit": torch.zeros((nc, 3), device=dev), "fresh": False}

    @torch.no_grad()
    def __call__(self, Y: torch.Tensor, Z: torch.Tensor, var: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """The regression of a on T uses the sums of the previous call; the first time the pass is run twice."""
        for lv in self.levels:
            if not lv["fresh"]:
                self._pass(lv, Y, Z, var, torch.empty_like(out))
        out.zero_()
        for lv in self.levels:
            self._pass(lv, Y, Z, var, out, self.root)
        self.root = 1.0
        return out

    @staticmethod
    def _table(lv):
        return tuple(lv[key] for key in ("q", "code", "base", "row", "first", "member", "decode", "fit", "weight"))

    @torch.no_grad()
    def change(self, A: torch.Tensor, B: torch.Tensor, row: torch.Tensor, Z: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """Per moved row: change of the potential whose gradient is self(...), times N, between its places in A and B."""
        out = torch.zeros(len(row), device=A.device)
        for lv in self.levels:
            if not _launch_ex(_SRC, b"patch_change", (A, B, row, Z, var, *self._table(lv), out),
                              (len(row), self.b2, self.root), (len(row) + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        return out

    def _pass(self, lv, Y, Z, var, out, root: float = 1.0) -> None:
        if not _launch_ex(_SRC, b"patch_pull", (Y, Z, var, *self._table(lv), out, self.sums), (self.N, self.b2, root),
                          (self.N + 255) // 256, 256, fast_math=True):
            raise RuntimeError("CUDA kernel launch failed")
        nc, total = lv["nc"], torch.zeros((lv["nc"], 4), device=Y.device, dtype=torch.float64)
        ok = nc > 512 or _launch_ex(_SRC, b"component_sums", (self.sums, lv["row"], total), (self.N, nc), (self.N + 255) // 256, 256, fast_math=True)
        if nc > 512:
            for a in range(0, self.N, 1 << 22):
                total.index_add_(0, lv["row"][a:a + (1 << 22)].clamp_min(0), self.sums[a:a + (1 << 22)].double())
        if not (ok and _launch_ex(_SRC, b"regress", (total, lv["n_row"], lv["fit"]), (nc,), (nc + 255) // 256, 256, fast_math=True)):
            raise RuntimeError("CUDA kernel launch failed")
        lv["fresh"] = True
