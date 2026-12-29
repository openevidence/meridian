"""Direct operator of the push for a full planar solve.

When exact pairs are cheaper than the smallest Fourier plane, traverse
all sources. Store only what every row takes part in, counts and the two force columns.
A trial is an exact difference against the complement of its moving
piece: a common translation does not change any pair within the piece.
"""
from __future__ import annotations

from .. import _arrays as xp
from .._kernel import flat


_TILE = 2  # destination registers per warp
_SRC = flat(r"""
__device__ __forceinline__ float2 cauchy(float s) {      // K and the share of it that is held, as in _repulsion_cuda
    const float r = rsqrtf(s), q = r * r;
    return make_float2(r * q, q);
}
// A warp owns R destinations. All lanes read the same contiguous strip
// of sources and visit each exactly once; no atomic endpoint updates.
extern "C" __global__ void pairs(const float2* y, const float* weight,
        float* load, float* held, float2* grad, int n, const float* width2, int level) {
    constexpr int R = PAIR_TILE;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * R, lane = threadIdx.x % 32;
    if (row >= n) return;
    float2 a[R];
    float x[R] = {}, b[R] = {}, p[R] = {}, h[R] = {};
    const float w = width2 ? width2[level] : 1.f, unit = FLAT / w;
    #pragma unroll
    for (int r = 0; r < R; r++) a[r] = y[min(row + r, n - 1)];
    #pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        float2 v = y[j];
        float u = weight ? weight[j] : 1.f;
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float dx = a[r].x - v.x, dy = a[r].y - v.y;
            float2 k = cauchy(1.f + (dx * dx + dy * dy) * unit);
            float q = j == row + r ? 0.f : k.x, q2 = q * k.y, force = u * q2;
            p[r] += u * q;
            h[r] += q2;
            x[r] += dx * force;
            b[r] += dy * force;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            x[r] += __shfl_down_sync(0xffffffffu, x[r], d);
            b[r] += __shfl_down_sync(0xffffffffu, b[r], d);
            p[r] += __shfl_down_sync(0xffffffffu, p[r], d);
            if (held) h[r] += __shfl_down_sync(0xffffffffu, h[r], d);
        }
        int i = row + r;
        if (!lane && i < n) {
            const float u = weight ? weight[i] : 1.f, f = -2.f / w * u;
            load[i] = u * p[r];
            if (held) held[i] = h[r];
            grad[i] = make_float2(f * x[r], f * b[r]);
        }
    }
}
// dest = kept * dest + 2 share / Z * gradient
extern "C" __global__ void add_scale(float2* dest, const float2* g, const double* z,
        const float* shares, int n, int level, int kept) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = (float)(2.0 * (shares ? shares[level] : 1.f) / *z);
        const float2 old = kept ? dest[i] : make_float2(0.f, 0.f);
        dest[i] = make_float2(old.x + c * g[i].x, old.y + c * g[i].y);
    }
}
extern "C" __global__ void trials(const float2* y, const float* weight,
        const long long* row, const int* piece, const float2* steps, const double* z,
        float* change, int n, int moving, int offers, int pieces, float width2, float share) {
    int item = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (item >= moving * offers) return;
    int i = row[item % moving], group = piece[i];
    float2 a = y[i], shift = steps[(item / moving) * pieces + group];
    float2 b = make_float2(a.x + shift.x, a.y + shift.y);
    if (a.x == b.x && a.y == b.y) return;
    const float unit = FLAT / width2;
    float diff = 0.f;
    #pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        float2 v = y[j];
        float ux = a.x - v.x, uy = a.y - v.y, vx = b.x - v.x, vy = b.y - v.y;
        float before = cauchy(1.f + (ux * ux + uy * uy) * unit).x;
        float after = cauchy(1.f + (vx * vx + vy * vy) * unit).x;
        if (piece[j] != group) diff += (weight ? weight[j] : 1.f) * (after - before);
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) diff += __shfl_down_sync(0xffffffffu, diff, d);
    if (!lane) change[item] += share * (weight ? weight[i] : 1.f) * (float)(n / *z) * diff;
}
""".replace("PAIR_TILE", str(_TILE)))


class Direct:
    """The push of a small map, as `CauchyRepulsion2D` gives it, from all pairs."""

    def __init__(self, n, dev, balance):
        self.N, self.dev, self.balance = n, dev, balance
        self.load = xp.empty(n, device=dev)
        self.grad = xp.empty((n, 2), device=dev)
        self.held = xp.empty_like(self.load)
        self.points = self.weight = self.total = None

    def _run(self, key, args, blocks=None):
        self.load.gpu.launch(_SRC, key, args, (self.N + 255) // 256 if blocks is None else blocks, fast=True)

    def _pairs(self, y, weight=None, held=None, widths=None, level=0):
        args = y, weight, self.load, held, self.grad, self.N, widths, level
        block = 8 * _TILE
        self._run("pairs", args, (self.N + block - 1) // block)
        return self.load.sum(dtype=xp.float64).clamp_min_(1e-30).reshape(1)

    def __call__(self, y, count=False):
        total = self._pairs(y, self.balance.weight, self.held)
        self._run("add_scale", (self.grad, self.grad, total, None, self.N, 0, 0))
        self.balance.update(self.load, self.held, total)
        return self.grad, total

    def broad(self, y, dest, shares, widths, first):
        for level in range(first, len(shares)):
            total = self._pairs(y, widths=widths, level=level)
            self._run("add_scale", (dest, self.grad, total, shares, self.N, level, 1))

    def combine(self, y, scales, dest):
        shares = y.new_tensor([w for w, _ in scales])
        widths = y.new_tensor([s * s for _, s in scales])
        first = sum(w == 0.0 for w, _ in scales)
        self.broad(y, dest, shares, widths, first)

    def prepare(self, y, *, balanced):
        self.points, self.weight = y, self.balance.weight if balanced else None
        self.total = self._pairs(y, self.weight)

    def release(self):
        self.points = self.weight = self.total = None

    def _change(self, y, row, steps, member, scale2, share, dest, weight, total):
        piece = xp.full((self.N,), -1, device=y.device, dtype=xp.int32)
        piece[row] = member.int()
        offers, count = steps.shape[:2]
        args = y, weight, row, piece, steps, total, dest
        self._run("trials", (*args, self.N, len(row), offers, count, scale2, share),
                  (offers * len(row) + 7) // 8)

    def add_cost(self, points, row, steps, member, first, last, width, share, change):
        self._change(self.points, row, steps, member, width * width, share, change, self.weight, self.total)

    def add_scales(self, y, scales, points, row, steps, member, first, last, change):
        widths = y.new_tensor([s * s for _, s in scales])
        for l, (w, s) in enumerate(scales):
            if w > 0.0:
                self._change(y, row, steps, member, s * s, w, change, None, self._pairs(y, widths=widths, level=l))
