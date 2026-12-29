"""Row-to-patch distance correlation on the device: the global-order force of `optimize_all_rows`."""
from __future__ import annotations

import numpy as np

from . import _arrays as xp

from ._opt_cuda import _launch_ex
from ._population import _normalize_b_rows, compute_patch_moments_x

_BINS = 1 << 14                           # of the distances in the data, for their ranks
_WARP = 64.0                              # these bins are even in ln(1 + 64 x), x from 0 to 1 the distance between the least and the largest

_PLACES, _FINE, _FINER = 64, 22, 20       # places of a curve: two to every factor 2 of a squared distance, from 1 on; eight inside of a body, where all distances are within a few times each other. A place is told by the bits of the float32: all but the last 22 or 20
_ROWS = 1 << 12                           # rows that tell the curves, as many from every patch

_COMMON = r"""
// A curve in four rows of PLACES numbers, a column for every bin of the squared distance: offset and slope of E (two rows, pairwise), the integral of E up to where the bin begins, and the root of the distance there.
// A bin is the exponent of the squared distance and the first bits of its mantissa. Curve 0 is that of all pairs, 1 + j that of the body around patch j.
template<int fine> __device__ __forceinline__ int bin_of(float e) { return min(max((__float_as_int(e) - 0x3f800000) >> fine, 0), PLACES - 1); }
// What it is worth to a pair of rank T to be as far apart as a, the root of the distance: the integral of T - E.
__device__ __forceinline__ float worth(const float* curve, float e, float a, float T) {
    const int k = bin_of<FINE>(e);
    const float from = curve[3 * PLACES + k], t = a - from;
    return T * a - (curve[2 * PLACES + k] + t * (curve[2 * k] + curve[2 * k + 1] * (from + 0.5f * t)));
}
// The ranks of row i, a byte a patch: words of four patches, 256 rows side by side.
__device__ __forceinline__ const unsigned char* ranks_of(const unsigned char* code, const long long i, const int n) { return code + i / 256 * 256 * ((n + 3) & -4) + 4 * (i % 256); }
""".replace("PLACES", str(_PLACES)).replace("FINE", str(_FINE))


def _begins() -> str:
    """The roots of the distances at which the places begin, and the last one ends: for all pairs, and inside of a body."""
    def roots(fine):
        e = (0x3F800000 + (np.arange(_PLACES + 1) << fine)).astype(np.int32).view(np.float32).astype(np.float64)
        return ", ".join(repr(float(a)) for a in np.sqrt(np.sqrt(e)))
    return "{%s}, {%s}" % (roots(_FINE), roots(_FINER))


_SRC = _COMMON + r"""
// What the codes of the ranks among all pairs ask for inside of a body: the rank in the column of a patch, if every row counts by its share in the body around that patch, in units of its spread, 12^(-1/2). A block takes
// four columns, a thread its rows.
extern "C" __global__ void body_ranks(const unsigned char* __restrict__ code, const int* __restrict__ main, const float* __restrict__ share, float* __restrict__ goal, const int N, const int n) {
    __shared__ double sum[4][256];
    const int four = 4 * blockIdx.x, t = threadIdx.x;
    if (four >= n) return;
    for (int q = 0; q < 4; ++q) sum[q][t] = 0.;
    __syncthreads();
    for (long long i = t; i < N; i += 256) {
        const unsigned cs = *(const unsigned*)(ranks_of(code, i, n) + 256LL * four);
        const float* const w = share + (long long)main[i] * n + four;
        for (int q = 0; q < 4 && four + q < n; ++q) atomicAdd(&sum[q][(cs >> (8 * q)) & 255u], (double)w[q]);
    }
    __syncthreads();
    for (int q = 0; q < 4 && four + q < n; ++q) {
        double below = 0., all = 0.;
        for (int k = 0; k < 256; ++k) { if (k < t) below += sum[q][k]; all += sum[q][k]; }
        goal[256LL * (four + q) + t] = (float)(sqrt(12.) * ((below + 0.5 * sum[q][t]) / fmax(all, 1e-300) - 0.5));
    }
}
// For every bin the weight of the pairs in it, and the weighted sums of the root a of their distance and of the rank T that is asked for: over all pairs, and in every body, whose distances are told in units of
// their mean square there. each: for how many rows one of the sample stands. A block takes a patch, a thread rows of the sample.
extern "C" __global__ void order_bins(const float2* __restrict__ Y, const float4* __restrict__ patch, const unsigned char* __restrict__ code, const float* __restrict__ decode, const int* __restrict__ main,
    const float* __restrict__ share, const float* __restrict__ goal, const int* __restrict__ sample, const float* __restrict__ each, float* __restrict__ unit, double* __restrict__ bins, const int rows, const int n, const float b2) {
    __shared__ double all[2], part[6][PLACES];
    const int j = blockIdx.x, t = threadIdx.x;
    if (j >= n) return;
    if (t < 2) all[t] = 0.;
    if (t < PLACES) for (int q = 0; q < 6; ++q) part[q][t] = 0.;
    __syncthreads();
    const float4 z = patch[j];
    double w = 0., d = 0.;
    for (int s = t; s < rows; s += blockDim.x) {
        const int i = sample[s];
        const float u = each[s] * share[(long long)main[i] * n + j], dx = Y[i].x - z.x, dy = Y[i].y - z.y;
        w += u; d += (double)u * (dx * dx + dy * dy + z.z);
    }
    atomicAdd(&all[0], w); atomicAdd(&all[1], d);
    __syncthreads();
    const float wide = all[0] > 0. ? fmaxf((float)(all[1] / all[0]), 1e-20f) : 1e12f;      // a body that no row of the sample tells adds nothing
    for (int s = t; s < rows; s += blockDim.x) {
        const int i = sample[s], c = ranks_of(code, i, n)[256LL * (j & -4) + (j & 3)];
        const float h = each[s], u = h * share[(long long)main[i] * n + j], dx = Y[i].x - z.x, dy = Y[i].y - z.y, far = dx * dx + dy * dy + z.z, e = far + b2, f = 1.f + far / wide;
        const int k = bin_of<FINE>(e), q = bin_of<FINER>(f);
        atomicAdd(&part[0][k], (double)h); atomicAdd(&part[1][k], (double)(h * sqrtf(sqrtf(e)))); atomicAdd(&part[2][k], (double)(h * (decode[0] + decode[1] * (float)c)));
        atomicAdd(&part[3][q], (double)u); atomicAdd(&part[4][q], (double)(u * sqrtf(sqrtf(f)))); atomicAdd(&part[5][q], (double)(u * goal[256LL * j + c]));
    }
    __syncthreads();
    if (t == 0) unit[j] = wide;
    if (t < PLACES) for (int q = 0; q < 3; ++q) {
        if (part[0][t] > 0.) atomicAdd(bins + 3 * t + q, z.w * part[q][t]);
        bins[3LL * (PLACES * (1LL + j) + t) + q] = part[3 + q][t];
    }
}
// The curve through the means of these bins, straight between the places where one bin ends and the next begins. The first and the last bin go on as steeply as the curve comes to their means, for no longer than it took.
// A bin of n rows' worth of pairs counts as n against one of the straight line through all pairs: a pair that is as far apart as no others would else be told by itself alone, and that it is right where it is.
// size: how many rows of the sample tell every curve, if all counted alike. A block takes a curve, a thread a bin.
__constant__ double root_at[2][PLACES + 1] = {BEGINS};
extern "C" __global__ void order_curve(const double* __restrict__ bins, const double* __restrict__ size, float* __restrict__ curve, const int nc) {
    __shared__ double m[PLACES], a[PLACES], T[PLACES], v[PLACES + 1], gain[PLACES];
    const int c = blockIdx.x, k = threadIdx.x;
    if (c >= nc) return;
    const double* const mine = bins + 3LL * PLACES * c + 3 * k;
    float* const out = curve + 4LL * PLACES * c;
    const double here = root_at[c > 0][k], end = root_at[c > 0][k + 1];
    m[k] = mine[0] > 0. ? mine[0] : 0.;
    a[k] = mine[1] / fmax(mine[0], 1e-300); T[k] = mine[2] / fmax(mine[0], 1e-300);
    __syncthreads();
    int next = k, last = k - 1;                                     // the bins with pairs that come next and before
    while (next < PLACES && !(m[next] > 0.)) ++next;
    while (last >= 0 && !(m[last] > 0.)) --last;
    v[k] = next == PLACES ? 0. : last < 0 ? T[next] : T[last] + (T[next] - T[last]) * fmin(fmax((here - a[last]) / fmax(a[next] - a[last], 1e-300), 0.), 1.);
    if (k == PLACES - 1) v[PLACES] = 0.;
    __syncthreads();
    const bool some = m[k] > 0.;
    int after = k + 1;
    while (after < PLACES && !(m[after] > 0.)) ++after;
    const double before_mean = fmax(a[k] - here, 1e-300), past_mean = fmax(end - a[k], 1e-300);
    double low = v[k], high = v[k + 1];
    if (some && last < 0) low = after < PLACES ? T[k] - (high - T[k]) * fmin((a[k] - here) / past_mean, 1.) : T[k];
    if (some && after == PLACES) high = last >= 0 ? T[k] + (T[k] - low) * fmin((end - a[k]) / before_mean, 1.) : T[k];
    __syncthreads();
    if (k == 0) {
        double all = 0., am = 0., Tm = 0., aa = 0., aT = 0.;
        for (int q = 0; q < PLACES; ++q) all += m[q];
        for (int q = 0; q < PLACES; ++q) if (m[q] > 0.) { am += m[q] / all * a[q]; Tm += m[q] / all * T[q]; }
        for (int q = 0; q < PLACES; ++q) if (m[q] > 0.) { aa += m[q] / all * (a[q] - am) * (a[q] - am); aT += m[q] / all * (a[q] - am) * (T[q] - Tm); }
        v[0] = all; v[1] = aa > 1e-12 ? fmax(aT / aa, 0.) : 0.; v[2] = Tm - v[1] * am;
    }
    __syncthreads();
    const double n = v[0] > 0. ? m[k] / v[0] * size[c] : 0., one = 1. / (n + 1.);
    low += one * (v[2] + v[1] * here - low); high += one * (v[2] + v[1] * end - high);
    const double slope = (high - low) / (end - here);
    gain[k] = 0.5 * (low + high) * (end - here);
    out[2 * k] = (float)(low - slope * here); out[2 * k + 1] = (float)slope; out[3 * PLACES + k] = (float)here;
    __syncthreads();
    if (k == 0) {
        double sum = 0.;
        for (int q = 0; q < PLACES; ++q) { out[2 * PLACES + q] = (float)sum; sum += gain[q]; }
    }
}
// The force on every row: from all patches, and once more from those of its body, by the curve around each of them.
extern "C" __global__ void patch_pull(const float2* __restrict__ Y, const float4* __restrict__ patch, const unsigned char* __restrict__ code, const float* __restrict__ decode, const float* __restrict__ curve,
    const int* __restrict__ main, const float* __restrict__ share, const float* __restrict__ goal, const float* __restrict__ unit, float* __restrict__ out, const int N, const int n, const float b2) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const unsigned char* const at = ranks_of(code, i, n);
    const float lo = decode[0], step = decode[1];
    const float* const own = share + (long long)main[i] * n;
    const float2 y = Y[i];
    float gx = 0.f, gy = 0.f;
    #pragma unroll 2
    for (int block = 0; block < n; block += 4) {
        const unsigned cs = *(const unsigned*)(at + 256LL * block);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = block + jj;
            if (j >= n) continue;
            const float4 z = patch[j];
            const float dx = y.x - z.x, dy = y.y - z.y, far = dx * dx + dy * dy + z.z, e = far + b2, r = sqrtf(e), a = sqrtf(r);
            const int k = bin_of<FINE>(e), c = (cs >> (8 * jj)) & 255u;
            float g = z.w * (lo + step * (float)c - curve[2 * k] - curve[2 * k + 1] * a) / (a * r);
            const float u = unit[j], f = (u + far) / u, s = sqrtf(u + far);
            const float* const line = curve + 4LL * PLACES * (1 + j);
            const int q = bin_of<FINER>(f);
            g += own[j] * (goal[256LL * j + c] - line[2 * q] - line[2 * q + 1] * sqrtf(sqrtf(f))) / (s * sqrtf(s));
            gx += g * dx; gy += g * dy;
        }
    }
    const float m = -0.5f / (float)N;
    out[2 * i] = m * gx; out[2 * i + 1] = m * gy;
}
// What moves of single rows from A to B cost among all pairs: what their pairs were worth before, less what they are worth after.
extern "C" __global__ void patch_change(const float2* __restrict__ A, const float2* __restrict__ B, const int* __restrict__ row, const float4* __restrict__ patch, const unsigned char* __restrict__ code, const float* __restrict__ decode,
    const float* __restrict__ curve, float* __restrict__ out, const int n_row, const int N, const int n, const float b2) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_row) return;
    const unsigned char* const at = ranks_of(code, row[r], n);
    float s = 0.f;
    for (int m = 0; m < n; ++m) {
        const float4 z = patch[m];
        const float ax = A[r].x - z.x, ay = A[r].y - z.y, bx = B[r].x - z.x, by = B[r].y - z.y;
        const float ea = ax * ax + ay * ay + z.z + b2, eb = bx * bx + by * by + z.z + b2;
        const float T = decode[0] + decode[1] * (float)at[256LL * (m & -4) + (m & 3)];
        s -= z.w * (worth(curve, eb, sqrtf(sqrtf(eb)), T) - worth(curve, ea, sqrtf(sqrtf(ea)), T));
    }
    out[r] = s;
}
""".replace("PLACES", str(_PLACES)).replace("FINER", str(_FINER)).replace("FINE", str(_FINE)).replace("BEGINS", _begins())


_CHANGES = _COMMON + r"""
constexpr int OFFERS=COUNT_OFFERS;
extern "C" __global__ void changes(const float2* __restrict__ A, const float2* __restrict__ steps,
    const long long* __restrict__ own, const int* __restrict__ rank, const float4* __restrict__ patch,
    const unsigned char* __restrict__ code, const float* __restrict__ decode, const float* __restrict__ curve, float* __restrict__ out,
    const int N, const int n_row, const int pieces, const int n, const float b2) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=N) return;
    const int r=rank[i];
    if (r<0) return;
    const unsigned char* const at=ranks_of(code,i,n);
    float2 B[OFFERS];
    float sum[OFFERS]={};
    #pragma unroll
    for(int t=0;t<OFFERS;t++) {
        const float2 d=steps[(long long)t*pieces+own[r]];
        B[t]=make_float2(__fadd_rn(A[r].x,d.x),__fadd_rn(A[r].y,d.y));
    }
    for (int m=0;m<n;m+=4) {
        const unsigned cs=*(const unsigned*)(at+256LL*m);
        #pragma unroll 1
        for (int j=0;j<4 && m+j<n;j++) {
            const float4 z=patch[m+j];
            const float ax=A[r].x-z.x, ay=A[r].y-z.y;
            const float ea=ax*ax+ay*ay+z.z+b2;
            const float T=decode[0]+decode[1]*(float)((cs>>(8*j))&255u), before=worth(curve,ea,sqrtf(sqrtf(ea)),T);
            #pragma unroll
            for(int t=0;t<OFFERS;t++) {
                const float bx=B[t].x-z.x, by=B[t].y-z.y;
                const float eb=bx*bx+by*by+z.z+b2;
                sum[t]-=z.w*(worth(curve,eb,sqrtf(sqrtf(eb)),T)-before);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<OFFERS;t++) out[(long long)t*n_row+r]=sum[t];
}
""".replace("PLACES", str(_PLACES))


def code_bytes(n, patches):
    """Room for the ranks of n rows; patches without rows can only make it less."""
    return (n + 255) // 256 * 256 * ((patches + 3) // 4 * 4)


def _stand_ins(main, L: int, step: int = 1 << 22):
    """Rows that stand for all, about _ROWS of them: every patch gives as many as any other, or all that it has. main: the patch of every row. Returns them, for how many rows each stands, and of every patch the rows
    and how many of them are in the sample."""
    N, dev, f64 = len(main), main.device, xp.float64
    rows = xp.bincount(main.long(), minlength=L)
    n = np.sort(rows.cpu().numpy()[rows.cpu().numpy() > 0]).astype(float)
    most = (_ROWS - (n.cumsum() - n)) / np.arange(len(n), 0, -1)                          # from a patch, if all smaller ones give all rows
    most = most[most <= n][0] if (most <= n).any() else np.inf
    # of the multiples of 2^32 / golden ratio, modulo 2^32, those below a limit are spread evenly, whether the rows of a patch follow each other or not
    limit = (most / rows.double().clamp_min(1.0)).clamp_max(1.0).mul(2.0**32).long()
    sample = []
    for a in range(0, N, step):
        i = xp.arange(a, min(a + step, N), device=dev, dtype=xp.int64)
        sample.append(i[(i * 2654435769 & 0xFFFFFFFF) < limit[main[a:a + step].long()]])
    sample = xp.cat(sample)
    of = main[sample].long()
    told = xp.bincount(of, minlength=L)
    return sample.int().contiguous(), (rows[of].double() / told[of].double()).float().contiguous(), rows.to(f64), told.to(f64)


class PatchTargets:
    """The ranks of the distances between rows and patches in the data, encoded once, and the force that brings those of the map into this order.

    Let T be the rank of a pair in the data and a the root of its distance on the map. Of all motions that leave the distribution of the distances on the map as it is, the one that raises the covariance of T and a
    fastest has no net flow at any distance. So the pull is a' (T - E[T | a]), E the mean rank of the pairs that are as far apart on the map. The data tell which pairs are near and which are far, not how
    distances are spread: a straight line in the place of E pushes a near group off and holds the far end of a long one back, so that it folds and tears.

    Among all pairs those inside of a body differ little, and what they say is lost next to the gaps between the bodies. So every row is compared once more, with the patches of its own body. The share of a patch in it is
    what it weighs there more than among all, w_b - q_b (see `hang_together`): so every pair counts once, and a body that is all of the data adds nothing. Here every patch has ranks and a curve of its own: the rows of
    a body are put in order around each of its patches, with no net flow at any distance from it, so that they neither crowd nor scatter there. a = (unit + d^2)^(1/4), unit the mean square of the distances around that
    patch: what is near has no pull of its own. A body of the share s of all rows is smaller than the map by s^(1/2), and a' larger by s^(-1/4): this is taken back, so that both comparisons pull alike.

    E is a curve through the means of bins of the distance, those of a sample of the rows, as many from every patch, so that a body of a few rows among a million is told as well. Where there are few pairs the straight line through all of them helps out, as one row would: rows far from all others are the only
    pairs at their distance, and by these alone they were right where they are.
    """

    @xp.no_grad()
    def __init__(self, X, lm_idx, B_vals, L, w_iso, together, added=None, alpha_pt=None, b2=1.0, block=1 << 22):
        from ._stream import Rows
        self.pool = X.pool if isinstance(X, Rows) else None
        self.N, self.L, self.b2 = len(X), int(L), float(b2)
        self.is_cuda = X.device.type == "cuda"
        # The host loops over the patches in cache-sized
        # tiles. The device uses its own launch-sized blocks.
        step = max(1, (block if self.is_cuda else min(block, 1 << 20)) // self.L)
        dist, q = self._input_distances(X, lm_idx, B_vals, float(w_iso), added, alpha_pt, step)
        self.code, self.decode, self.member, self.q = self._encode(dist, q, step)
        n, dev, f64 = len(self.member), X.device, xp.float64
        self.main = lm_idx[:, 0].int().contiguous()
        self.sample, self.each, rows, told = _stand_ins(self.main, self.L)
        own = self.member.long()
        q = self.q[own].double()
        share = (together[:, own] - q[None]).clamp_min(0.0) * (q / together.diagonal()[own]).clamp_max(1.0).sqrt().sqrt()[None]
        rows, noise = rows[:, None], (rows.square() / told.clamp_min(1.0))[:, None]
        inside = (rows * share).sum(0).square() / (noise * share.square()).sum(0).clamp_min(1e-300)                           # so many rows, all alike, would tell a body as well as those of the sample
        self.size = xp.cat([(rows.sum().square() / noise.sum()).reshape(1), inside])
        self.share = (share if self.is_cuda else share.T).float().contiguous()                                              # a row for every patch that a row can have; on the CPU a column
        self.goal, self.unit = xp.zeros((n, 256), device=dev), xp.ones(n, device=dev)
        self.bins, self.curve = xp.zeros((1 + n) * _PLACES * 3, device=dev, dtype=f64), xp.zeros((1 + n, 4 * _PLACES), device=dev)
        _run(_SRC, b"body_ranks", (self.code, self.main, self.share, self.goal), (self.N, n), (n + 3) // 4)

    def _input_distances(self, X, lm_idx, B_vals, w_iso, added, alpha_pt, step):
        """Distances in the data from rows to the rows of a patch (root mean square), and how much of the rank there is in what is asked for. added: what sheets add to the squared distances between patches,
        measured along them. A row has as much of it as its patches."""
        N, L, dev = self.N, self.L, X.device
        if self.is_cuda:
            from ._target_builder import input_moments
            z, v, q = input_moments(X, lm_idx, B_vals, L)
        else:
            z, v, q = compute_patch_moments_x(X, lm_idx, B_vals, L)
        mu = z.float().mean(0, keepdim=True)
        zc = (z.float() - mu).contiguous()
        z2 = zc.square().sum(1) + v.float()
        _distance = _mm = None
        if not self.is_cuda:
            from ._host.ops import center_distances as _distance, mm_bt as _mm

        def radius(x):
            if xp.native() and x.is_cuda and x.dtype == xp.float32:
                from ._native.products import center_distances
                from ._native.reduce import square_sum
                return center_distances(x, zc, square_sum(x, x.dtype), z2, kind="target")
            if _distance is not None:
                return _distance(x, zc, z2, root=True)
            return xp.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_()

        if added is None or alpha_pt is None:
            def dist(a):
                x = X[a:a + step] - mu
                return radius(x), 1.0 - w_iso
            return dist, q
        idx, B = lm_idx.long(), _normalize_b_rows(B_vals)
        qs = xp.where(q > 0.0, q, xp.ones_like(q))
        P = xp.zeros(L * L, device=dev, dtype=xp.float64)
        for a in range(0, N, step):
            i, b = idx[a:a + step], B[a:a + step]
            P.index_add_(0, (i[:, :, None] * L + i[:, None]).reshape(-1), (b[:, :, None] * b[:, None] / N).reshape(-1))
        share, added = (P.view(L, L) / qs[:, None]).contiguous(), added.double().contiguous()                     # of the patches in the rows of a patch
        more = (added @ share.T).contiguous() if _mm is None else _mm(added, share).contiguous()
        a_patch = xp.zeros(L, device=dev, dtype=xp.float64).index_add_(0, idx.reshape(-1), (B / N * alpha_pt.double()[:, None]).reshape(-1)) / qs

        def dist(a):
            x = X[a:a + step] - mu
            d2 = radius(x).square_()
            for s in range(idx.shape[1]):
                d2.add_((more[idx[a:a + step, s]] * B[a:a + step, s:s + 1]).float())
            mix = (0.5 * (alpha_pt[a:a + step].double()[:, None] + a_patch[None])).float()
            return d2.clamp_min_(0.0).sqrt_(), (1.0 - w_iso) * (1.0 - mix)
        return dist, q

    def _encode(self, dist, q, step):
        """The ranks in units of their spread, a byte for every pair: the bytes, the first of 256 even steps and their width, the patches that have rows, and their shares of all rows."""
        N, L, dev, f64 = self.N, self.L, q.device, xp.float64
        row, patch = xp.zeros(N, device=dev, dtype=xp.int32), xp.where(q > 0.0, 0, -2).int().contiguous()
        q = xp.where(q > 0.0, q, xp.zeros_like(q)) / q[q > 0.0].sum()
        if not self.is_cuda:
            from ._targets_cpu import encode
            return encode(dist, step, row, patch, q, xp.full((1,), float(N), dtype=f64), _BINS, _WARP)

        from ._target_builder import pass_over
        shared = dist, step, row, patch, q.float().contiguous(), _BINS, _WARP
        lo, hi = xp.full((1,), float("inf"), device=dev), xp.zeros(1, device=dev)
        pass_over(*shared, 0, lo=lo, hi=hi)
        bounds = lo, _WARP / (hi - lo).clamp_min(1e-12)
        H = xp.zeros(_BINS, device=dev, dtype=f64)
        m1, m2 = xp.zeros(1, device=dev, dtype=f64), xp.zeros(1, device=dev, dtype=f64)
        pass_over(*shared, 1, bounds=bounds, hist=H, totals=(m1, m2))
        m1 /= N
        sd_root = (m2 / N - m1 * m1).clamp_min(0.0).sqrt()
        H = H / N
        below = H.cumsum(0) - H
        sd_rank = (H * ((below - 0.5) * (below - 0.5 + H) + H * H / 3.0)).sum(0, keepdim=True).clamp_min(0.0).sqrt()

        def inv(sd):
            return xp.where(sd > 1e-9, 1.0 / sd.clamp_min(1e-9), xp.zeros_like(sd)).float()
        table = below.float(), H.float(), inv(sd_rank), inv(sd_root), m1.float()
        t1, t2 = xp.zeros(1, device=dev, dtype=f64), xp.zeros(1, device=dev, dtype=f64)
        t_lo, t_hi = xp.full((1,), float("inf"), device=dev), xp.full((1,), -float("inf"), device=dev)
        pass_over(*shared, 2, bounds=bounds, table=table, totals=(t1, t2), lo=t_lo, hi=t_hi)
        width = (t_hi - t_lo).clamp_min(1e-12) / 255.0
        member = (patch == 0).nonzero().squeeze(1)
        slot = xp.zeros(L, device=dev, dtype=xp.int64)
        slot[member] = xp.arange(len(member), device=dev)
        count = code_bytes(N, len(member))
        base = xp.arange(0, count, 256 * ((len(member) + 3) // 4 * 4), device=dev, dtype=xp.int64)
        code = xp.zeros(count, device=dev, dtype=xp.uint8) if self.pool is None else self.pool.host((count,), xp.uint8)
        pass_over(*shared, 3, bounds=bounds, table=table, layout=(t_lo, width, slot, base, code))
        t1 /= N
        i_T = inv((t2 / N - t1 * t1).clamp_min(0.0).sqrt()).double()
        return code, xp.cat([(t_lo - t1) * i_T, width * i_T]).float().contiguous(), member, q

    def _patches(self, Z, var):
        """The patches that have rows, four numbers each: their centres and variances on the map, and their shares of all rows."""
        return xp.cat((Z, var[:, None], self.q[:, None].float()), 1)[self.member].float().contiguous()

    @xp.no_grad()
    def measure(self, Y: xp.Tensor, Z: xp.Tensor, var: xp.Tensor, patch=None) -> None:
        """Finds the curves of the present map: Y the rows, Z and var the centres and the variances of the patches."""
        n, patch = len(self.member), self._patches(Z, var) if patch is None else patch
        self.bins.zero_()
        _run(_SRC, b"order_bins", (Y, patch, self.code, self.decode, self.main, self.share, self.goal, self.sample, self.each, self.unit, self.bins), (len(self.sample), n, self.b2), n)
        _run(_SRC, b"order_curve", (self.bins, self.size, self.curve), (1 + n,), 1 + n, _PLACES)

    def __call__(self, Y: xp.Tensor, Z: xp.Tensor, var: xp.Tensor, out: xp.Tensor) -> xp.Tensor:
        """Writes the pull on every row into out."""
        patch = self._patches(Z, var)
        self.measure(Y, Z, var, patch)
        return self.pull(Y, Z, var, out, patch)

    @xp.no_grad()
    def pull(self, Y: xp.Tensor, Z: xp.Tensor, var: xp.Tensor, out: xp.Tensor, patch=None) -> xp.Tensor:
        """The same by the curves measured last."""
        patch = self._patches(Z, var) if patch is None else patch
        _run(_SRC, b"patch_pull", (Y, patch, self.code, self.decode, self.curve, self.main, self.share, self.goal, self.unit, out), (self.N, len(self.member), self.b2), (self.N + 255) // 256)
        return out

    @xp.no_grad()
    def change(self, A: xp.Tensor, B: xp.Tensor, row: xp.Tensor, Z: xp.Tensor, var: xp.Tensor) -> xp.Tensor:
        """What the move of single rows from A to B costs among all pairs, by the curve measured last."""
        out = xp.zeros(len(row), device=A.device)
        _run(_SRC, b"patch_change", (A, B, row, self._patches(Z, var), self.code, self.decode, self.curve, out), (len(row), self.N, len(self.member), self.b2), (len(row) + 255) // 256)
        return out

    @xp.no_grad()
    def trials(self, A: xp.Tensor, steps: xp.Tensor, own: xp.Tensor, row: xp.Tensor, Z: xp.Tensor, var: xp.Tensor) -> xp.Tensor:
        """The same for every (proposal, moving row), in proposal order."""
        offers, pieces = steps.shape[:2]
        out = xp.zeros((offers, len(row)), device=A.device)
        rank = xp.full((self.N,), -1, device=A.device, dtype=xp.int32)
        rank[row.long()] = xp.arange(len(row), dtype=xp.int32, device=A.device)
        args = A, steps, own, rank, self._patches(Z, var), self.code, self.decode, self.curve, out
        if not _launch_ex(_CHANGES.replace("COUNT_OFFERS", str(offers)), b"changes", args,
                          (self.N, len(row), pieces, len(self.member), self.b2), (self.N + 255) // 256, 256, fast_math=True):
            if self.is_cuda:
                raise RuntimeError("CUDA kernel launch failed")
            # A strided argument cannot enter the compiled batch. Form
            # each translated position and evaluate the same energies.
            for t in range(offers):
                out[t] = self.change(A, A + steps[t, own], row, Z, var)
        return out


def _run(source, name, tensors, scalars, blocks, threads=256):
    if not _launch_ex(source, name, tensors, scalars, blocks, threads, fast_math=True):
        raise RuntimeError("CUDA kernel launch failed")
