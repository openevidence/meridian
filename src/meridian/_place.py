"""The place of a new row on a finished map.

First it goes where most of its k neighbours have it within reach: to the maximum of S(y) = sum_j w_j K(|y - y_j|^2 / r_j^2). Here r_j is the radius of the disc
around neighbour j that holds k rows, and K(u) = erfc(sqrt(k) ln(u) / 2) / 2 the chance that a disc of k rows around y reaches y_j: where the density is locally even,
the areas of the two discs are Gamma(k) variables, whose log ratio has the variance 2 / k. So S is the number of neighbours that y can expect to keep. A neighbour
at the distance d_j weighs (k / (k + N_j))^0.85 / d_j^2: the first factor keeps rows that are among the nearest of very many others (N_j of them) from collecting the
new rows.

From there a chart of the map takes over: the linear regression of places on features over the 2 k fitted rows nearest on the map, with the mean variance as its ridge.
A row counts 1 - r^2 / R^2, with R the radius of the disc that holds 2 k rows: the smallest of what the last of them, the k-th and the k / 2-th say. Where the density
is even this adds up to k; places change smoothly, and rows beyond a gap do not count. The chart moves a row only as far as its features tell: to its value there, where
the regression explains the places of the rows, and not at all where it explains nothing. So every row gets a place of its own, and rows on a sheet the right one. The
step fades for rows far away from all fitted ones. A row much nearer to its nearest row j than s_j, the mean distance of j to its neighbours, is taken for the same
observation: the share of its original in its place, exp(-k d_j^2 / s_j^2), grows from 0 to 1 at a copy.
"""
from __future__ import annotations

import math

from . import _arrays as xp

from ._apart import _DISTANCES, products, products_source
from ._cuda import capacity, compile_ahead
from ._map_tree import MapTree, source
from ._opt_cuda import _get_driver, _launch_ex

_ROWS = 32             # of a chart, at most
_WORK_BYTES = 1 << 28  # the existing product panel is at most a quarter GiB


_GAP = r"""
__device__ __forceinline__ float gap2(const float* a, const float* b, const int dim) { float s = 0.f; for (int c = 0; c < dim; ++c) { const float e = a[c] - b[c]; s += e * e; } return s; }
"""

_CLIMB = _GAP + r"""
// d: the distances to the k neighbours idx, inf where there is none; a copy must be at the distance 0. Rows from N on are new ones.
extern "C" __global__ void climb(const float* __restrict__ Y, const float* __restrict__ radius2, const float* __restrict__ spacing,
    const float* __restrict__ listed, const long long* __restrict__ idx, const float* __restrict__ d, float* __restrict__ out, float* __restrict__ origin, float* __restrict__ copy, float* __restrict__ near,
    unsigned char* __restrict__ workspace,
    const int M, const int N, const int k, const int dim, const int steps, const int plain, const float width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const double half = 0.5 * sqrt((double)width);
    // Per neighbour: one pointer, one double, and three floats. Round
    // each record of k neighbours up to the next double for alignment.
    const long long words = (7LL * k + 1) / 2 + 2LL * dim;
    const float** P = reinterpret_cast<const float**>(workspace + i * words * 8);
    double* value = reinterpret_cast<double*>(P + k);
    double* y = value + k;
    double* z = y + dim;
    float* w = reinterpret_cast<float*>(z + dim);
    float* r2 = w + k;
    float* apart = r2 + k;
    int n = 0, first = 0;                                           // neighbours at a finite distance; if there is none, all count alike
    for (int a = 0; a < k; ++a) n += isfinite(d[(long long)i * k + a]);
    const bool blind = n == 0;
    bool fitted = false;
    float usual = 0.f;
    n = 0;
    for (int a = 0; a < k; ++a) {
        const long long j = idx[(long long)i * k + a];
        const float e = d[(long long)i * k + a];
        if (!blind && !isfinite(e)) continue;
        P[n] = Y + j * dim;
        r2[n] = radius2[j];
        apart[n] = powf(k / (k + listed[j]), 0.85f);
        w[n] = e;
        const bool old = j < N;
        if (n == 0 || e < w[first] || (e == w[first] && (old != fitted ? old : P[n][0] < P[first][0]))) { first = n; fitted = old; usual = spacing[j]; }       // the nearest; of several a fitted one, and of these the leftmost
        ++n;
    }
    const float least = w[first], t = least / usual;
    near[i] = least;
    copy[i] = blind ? 0.f : least > 0.f ? expf(-k * t * t) : 1.f;
    for (int c = 0; c < dim; ++c) origin[(long long)i * dim + c] = P[first][c];
    for (int a = 0; a < n; ++a) { const float q = blind ? 1.f : least > 0.f ? least / w[a] : w[a] == 0.f; w[a] = apart[a] * q * q; }
    for (int a = 0; a < n && n > 1; ++a) {                          // no wider than half of the other neighbours are away
        int m = 0;
        for (int b = 0; b < n; ++b) if (b != a) {
            const float s = gap2(P[a], P[b], dim);
            int q = m++;
            for (; q > 0 && apart[q - 1] > s; --q) apart[q] = apart[q - 1];
            apart[q] = s;
        }
        const float median = apart[(n - 2) / 2];
        if (median > 1.17549435e-38f) r2[a] = fminf(r2[a], median);
    }
    const auto apart2 = [&](const double* p, const int a) { double s = 0.; for (int c = 0; c < dim; ++c) { const double e = p[c] - P[a][c]; s += e * e; } return fmax(s / r2[a], 1e-30); };
    const auto kept = [&](const double* p) { double s = 0.; for (int a = 0; a < n; ++a) s += w[a] * erfc(half * log(apart2(p, a))); return s; };
    double best = -1., part = 1.;
    for (int a = 0; a < n; ++a) { for (int c = 0; c < dim; ++c) y[c] = P[a][c]; value[a] = kept(y); best = fmax(best, value[a]); }
    int at = -1;                                                    // of equal ones the leftmost: the order of the neighbours does not matter
    for (int a = 0; a < n; ++a) if (value[a] >= (1. - 1e-5) * best && (at < 0 || P[a][0] < P[at][0])) at = a;
    for (int c = 0; c < dim; ++c) y[c] = P[at][c];
    double now = value[at];
    for (int turn = 0; turn < steps; ++turn) {                      // in double precision: whether a step gains must not depend on rounding
        double sum = 0., edge = 0.;
        for (int c = 0; c < dim; ++c) z[c] = 0.;
        for (int a = 0; a < n; ++a) {
            const double u = apart2(y, a), l = half * log(u), e = w[a] * exp(-l * l), g = e / (u * r2[a]);
            edge += e; sum += g;
            for (int c = 0; c < dim; ++c) z[c] += g * (P[a][c] - y[c]);
        }
        if (!(edge > 1e-7 * now)) break;                            // no neighbour is near the edge of its reach: S is flat here
        for (int c = 0; c < dim; ++c) z[c] = y[c] + part * z[c] / sum;
        const double then = kept(z);
        if (then > now) { now = then; for (int c = 0; c < dim; ++c) y[c] = z[c]; }
        else part *= 0.5;
    }
    for (int turn = 0; turn < plain; ++turn) {                      // the kernel of k = 1, 1 / (1 + u), is flat nowhere
        double sum = 0.;
        for (int c = 0; c < dim; ++c) z[c] = 0.;
        for (int a = 0; a < n; ++a) {
            const double q = 1. / (1. + apart2(y, a)), g = w[a] * q * q / r2[a];
            sum += g;
            for (int c = 0; c < dim; ++c) z[c] += g * (P[a][c] - y[c]);
        }
        if (sum > 0. && isfinite(sum)) for (int c = 0; c < dim; ++c) y[c] += z[c] / sum;
    }
    for (int c = 0; c < dim; ++c) out[(long long)i * dim + c] = (float)(plain ? y[c] + copy[i] * (origin[(long long)i * dim + c] - y[c]) : y[c]);
}
"""

_CHART = r"""
// A chart has at most one row per lane. Only one factor is needed at
// once, so reuse one shared matrix per warp for both regressions. The
// padded stride makes row and column accesses free of bank conflicts.
// In particular no thread owns a pair of triangular arrays: even one
// such launch could reserve that local memory for the entire device.
using Square = float (*)[K+1];
constexpr unsigned full = 0xffffffffu;
__device__ __forceinline__ float pick(float x, int a) {
    return __shfl_sync(full, x, a);
}
__device__ __forceinline__ void factor(Square L, float ridge, int k, int a) {
    for (int e=0; e<k; ++e) {
        float t=0.f;
        if (e<=a && a<k) {
            t=L[a][e] + (a==e ? ridge : 0.f);
            for (int j=0; j<e; ++j) t-=L[a][j]*L[e][j];
            if (a==e) t=sqrtf(fmaxf(t,ridge));
        }
        float pivot=pick(t,e);
        if (a>=e && a<k) L[a][e]=a==e ? t : t/pivot;
        __syncwarp();
    }
}
// Emit s[e] as soon as its previous entries have been subtracted.
// Each lane updates its own residual in the original serial order.
__device__ __forceinline__ float solve(Square L, float s, int k, int a) {
    for (int e=0; e<k; ++e) {
        if (a==e) s/=L[a][a];
        float pivot=pick(s,e);
        if (a>e && a<k) s-=L[a][e]*pivot;
    }
    // The transpose solve depends on the last solution first but its
    // dot products run in *ascending* index order. A reverse elimination
    // would reverse the sum. Use the padding column for this recurrence.
    L[a][K]=s;
    __syncwarp();
    if (!a) for (int e=k-1; e>=0; --e) {
        float z=L[e][K];
        for (int j=e+1; j<k; ++j) z-=L[j][e]*L[j][K];
        L[e][K]=z/L[e][e];
    }
    __syncwarp();
    return L[a][K];
}
// Mean and the a-th deviation along axis c. Do not regroup even this
// short sum: the regression on the map can be close to singular.
__device__ __forceinline__ float along(const float* Y, const long long* id,
        float h, float& v, int k, int dim, int a, int c) {
    float mean = 0.f;
    for (int j=0; j<k; ++j) {
        float p=pick(h,j);
        mean+=p*p*Y[id[j]*dim+c];
    }
    v=a<k ? h*(Y[id[a]*dim+c]-mean) : 0.f;
    return mean;
}
// The last column of S holds the products with the new query itself.
extern "C" __global__ void chart(const float* __restrict__ products, const float* __restrict__ weight,
        const float* __restrict__ reach, const float* __restrict__ scale_x, const float* __restrict__ near, const float* __restrict__ Y,
        const long long* __restrict__ ids, const float* __restrict__ origin, const float* __restrict__ copy,
        float* __restrict__ out, float* __restrict__ gram, int M, int k, int dim) {
    __shared__ float work[4][K][K+1];
    int warp=threadIdx.x/32, i=blockIdx.x*4+warp, a=threadIdx.x%32;
    if (i>=M) return;
    Square L=work[warp];
    auto id=ids+(long long)i*k;
    auto S=products+(long long)i*k*(k+1);
    auto y=out+(long long)i*dim;
    origin+=(long long)i*dim;
    float t=a<k ? weight[(long long)i*k+a] : 0.f;
    float h=sqrtf(t), trace=0.f, squares=0.f;
    for (int j=0; j<k; ++j) {
        float p=pick(t,j);
        squares+=p*p;
        trace+=S[j*(k+1)+j];
    }
    float ridge=trace*squares, own=1.f-copy[i], away=near[i]/reach[i];
    if (!(ridge>1.17549435e-38f) || !isfinite(ridge)) {
        if (!a) for (int c=0; c<dim; ++c) {
            y[c]=copy[i]*origin[c]+own*y[c];
            for (int e=0; e<dim && gram; ++e) gram[((long long)i*dim+c)*dim+e]=0.f;
        }
        return;
    }
    float ratio=scale_x[i]/reach[i];
    float share_step=1.f/hypotf(ratio,away*sqrtf(squares/trace));
    float share=ratio*share_step;
    for (int j=0; j<=a; ++j) L[a][j]=0.f;
    float w=0.f;
    for (int c=0; c<dim; ++c) {
        float v;
        float off=y[c]-along(Y,id,h,v,k,dim,a,c);
        w+=off*v;
        for (int j=0; j<k; ++j) {
            float u=pick(v,j);
            if (j<=a) L[a][j]+=v*u;
        }
    }
    __syncwarp();
    float spread=0.f;
    for (int j=0; j<k; ++j) spread+=L[j][j];
    __syncwarp();
    if (1.e-4f*spread>1.17549435e-38f) {
        factor(L,1.e-4f*spread,k,a);
        w=solve(L,w,k,a);
    } else w=0.f;
    __syncwarp();
    if (a<k) for (int j=0; j<=a; ++j) L[a][j]=S[a*(k+1)+j];
    __syncwarp();
    factor(L,ridge,k,a);
    float rhs_q=a<k ? S[a*(k+1)+k] : 0.f;
    float rhs_r=a<k ? ridge*w : 0.f;
    for (int c=0; c<dim; ++c) {
        float v;
        float mean=along(Y,id,h,v,k,dim,a,c);
        float s=solve(L,v,k,a), step_q=0.f, step_r=0.f;
        for (int j=0; j<k; ++j) { float sj=pick(s,j); step_q+=sj*pick(rhs_q,j); step_r+=sj*pick(rhs_r,j); }
        for (int e=0; e<dim && gram; ++e) {
            float v2;
            along(Y,id,h,v2,k,dim,a,e);
            float s2=solve(L,v2,k,a), delta=v2-ridge*s2;
            float g=0.f;
            for (int j=0; j<k; ++j) g+=pick(s,j)*pick(delta,j);
            float f=own*share_step/reach[i];
            if (!a) gram[((long long)i*dim+c)*dim+e]=f*f*g;
        }
        if (!a) y[c]=copy[i]*origin[c]+own*(y[c]+share_step*step_q+share*(mean-y[c]+step_r));
    }
}
"""


def _source(name: bytes, k: int, dim: int) -> str:
    if name == b"chart":
        return f"#define K {capacity(k)}\n" + _CHART  # dim is a kernel argument
    return _CLIMB


def kernel_sources(N: int, k: int, dim: int = 2) -> list[str]:
    """Source of the CUDA kernels that place rows on a finished map of N rows."""
    rows = max(1, min(2 * k, _ROWS, N))
    tree = [source(dim)] if dim in (2, 3) else []
    return [_source(b"chart", rows, dim), _source(b"climb", k, dim), *tree, _DISTANCES, products_source(rows)]


def _run(name: bytes, k: int, dim: int, tensors: tuple, scalars: tuple) -> None:
    code = _source(name, k, dim)
    if name == b"climb" and tensors[0].is_cuda and _get_driver() is not None:
        stride = 8 * ((7 * k + 1) // 2 + 2 * dim)
        step = max(1, _WORK_BYTES // stride)
        work = xp.empty((min(scalars[0], step), stride), device=tensors[0].device, dtype=xp.uint8)
        for a in range(0, scalars[0], step):
            m = min(step, scalars[0] - a)
            rows = tuple(t[a:a + m] for t in tensors[4:])
            if not _launch_ex(code, name, (*tensors[:4], *rows, work), (m, *scalars[1:]), (m + 127) // 128, 128):
                break
        else:
            return
    elif _launch_ex(code, name, tensors, scalars, (scalars[0] + 3) // 4, 128):
        return
    from ._kernels_cpu import run                                                        # a GPU without its bindings
    host = [None if t is None else t.cpu().contiguous() for t in tensors]
    run(name, host, scalars)
    for t, h in zip(tensors, host):
        if t is not None:
            t.copy_(h)


class FinishedMap:
    """The places Y of the fitted rows on the map, their features X, and what a new row must know of its neighbours among them.

    spacing: the mean distance of every fitted row to its k neighbours in the data; listed: how many fitted rows have it among their k nearest. Rows of Y beyond those
    of X are the new rows themselves: a batch that joins the map (`batch=True` in `place`). copied: the share of its original in the place of every row that was placed last.
    """

    def __init__(self, X: xp.Tensor | None, Y: xp.Tensor, spacing: xp.Tensor, listed: xp.Tensor, k: int):
        self.X, self.Y, self.spacing, self.listed = X, Y.contiguous(), spacing.to(Y.dtype), listed.to(Y.dtype)
        if self.Y.is_cuda and _get_driver() is not None:
            compile_ahead(self.Y.get_device(), [(s, False) for s in kernel_sources(len(Y), k, Y.shape[1])])
        self.tree = MapTree(self.Y)
        self.radius2 = self.tree.radius2(k)
        if X is not None and getattr(X, "is_sparse_ref", False):
            self.largest = float(X.max_abs_entry())
        else:
            self.largest = max(abs(float(v)) for v in X.aminmax()) if X is not None and X.numel() else 0.0

    @xp.no_grad()
    def place(self, x: xp.Tensor | None, idx: xp.Tensor, d: xp.Tensor, steps: int, *, gram: bool = False,
              batch: bool = False) -> tuple[xp.Tensor, xp.Tensor | None]:
        """Places of new rows with the features x, and, if asked for, dy/dx (dy/dx)^T there: the slope of the chart.

        idx, d: their k nearest fitted rows in the data and the distances, inf where there is none; a copy is at the distance 0. Without features there is no chart, and the kernel of the map itself,
        that of k = 1, settles the place.
        """
        (M, k), Y, dim = idx.shape, self.Y, self.Y.shape[1]
        out, origin, copy = Y.new_empty((M, dim)), Y.new_empty((M, dim)), Y.new_empty(M)
        if not M:
            return out, None
        near, X = Y.new_empty(M), self.X
        is_sp_chart = bool(x is not None and X is not None and getattr(X, "is_sparse_ref", False) and getattr(x, "is_sparse_ref", False))
        chart = x is not None and X is not None and x.shape[1] > 0
        idx = idx.long().contiguous()
        if chart:
            if is_sp_chart:
                batch_max = xp.as_tensor(x.row_max_abs(), device=Y.device, dtype=Y.dtype)
            else:
                x, batch_max = x.contiguous(), x.abs().amax(1)
            reach = None if batch else (batch_max + self.largest).clamp_(1e-30)
        _run(b"climb", k, dim, (Y, self.radius2, self.spacing, self.listed, idx, d.contiguous(), out, origin, copy, near),
             (M, len(X) if chart else 0, k, dim, steps, 0 if chart else steps, float(k)))
        self.copied = copy
        if not chart:
            return out, None
        rows = min(2 * k, _ROWS, len(Y) - batch)
        ids = self.tree.nearest(out, rows + batch).long()
        if batch:                                                                        # a row is no witness for its own place
            other = ids != xp.arange(len(self.X), len(Y), device=Y.device)[:, None]
            other[:, -1] &= ~other.all(1)
            ids = ids[other].view(M, rows)
        slope = Y.new_empty((M, dim, dim)) if gram else None
        step = max(1, _WORK_BYTES // (4 * rows * (rows + 1)))                       # one complete set of products per query
        for a in range(0, M, step):
            s = slice(a, a + step)
            ids_s = ids[s].contiguous()
            if batch:
                neigh_max = xp.where(ids_s < len(X), self.largest, batch_max[(ids_s - len(X)).clamp_min(0)]).amax(1)
                scale_x_s = neigh_max.clamp_(1e-30)
                reach_s = (batch_max[s] + neigh_max).clamp_(1e-30)
            else:
                reach_s = reach[s]
                scale_x_s = xp.full((len(ids_s),), max(self.largest, 1e-30), device=Y.device, dtype=Y.dtype)
            weight = self._weights(out[s], ids_s)
            args = weight, reach_s, scale_x_s, near[s], Y, ids_s, origin[s], copy[s], out[s], None if slope is None else slope[s]
            shape = len(weight), rows, dim
            if is_sp_chart:
                prods_np = X.chart_products(
                    x,
                    ids_s.cpu().numpy(),
                    weight.cpu().numpy(),
                    reach_s.cpu().numpy(),
                    a,
                    scale_x_s.cpu().numpy(),
                )
                prods_t = xp.as_tensor(prods_np, device=Y.device, dtype=Y.dtype)
                _run(b"chart", rows, dim, (prods_t, *args), shape)
                continue
            if not Y.is_cuda:
                from . import _host
                if _host.run("place_chart", (x, *args, X), (*shape, a)):
                    continue
            _run(b"chart", rows, dim, (products(x, X, ids_s, weight, reach_s, a, scale_x=scale_x_s), *args), shape)
        return out, slope

    def _weights(self, place: xp.Tensor, ids: xp.Tensor) -> xp.Tensor:
        """How much every one of these rows, nearest first, counts in the chart at `place`, 1 in all; all alike if they are at the same distance."""
        if not place.is_cuda:
            from ._host.locate import chart_weights
            result = chart_weights(self.Y, place, ids)
            if result is not None:
                return result
        rows = ids.shape[1]
        if (place.is_cuda and xp.native() and place.shape[1] == 2
                and rows <= 32 and place.dtype == self.Y.dtype == xp.float32):
            from ._native.queries import weights
            return weights(self.Y, place, ids.long())
        gap = (place[:, None] - self.Y[ids]).square().sum(2)
        far = gap[:, -1]
        for at in ((rows - 1) >> 1, (rows - 1) >> 2):
            r = rows / (at + 1) * gap[:, at]
            far = xp.where(r > 0.0, xp.minimum(far, r), far)
        weight = (1.0 - gap / far[:, None]).clamp_min(0.0)
        total = weight.sum(1, keepdim=True)
        return xp.where(total > 1e-6, weight / total, 1.0 / rows)
