"""CPU kernels for MERIDIAN. CUDA never imports or compiles this module.

A row owns its output. There are no competing writes to neighbors, including
for a symmetric graph: both directed edges are already in the input. Numba
caches machine code on the first call, as in umap-learn.
"""
from __future__ import annotations
import threading

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.sparse import csr_matrix
import torch

from .primitives import far_norm_threshold

_NUMBA_LOCK = threading.Lock()
_F32_MAX = np.float64(np.finfo(np.float32).max)


def _compute(kernel, *args):
    with _NUMBA_LOCK:
        # Respect a caller's PyTorch thread limit. Numba masks its worker pool
        # per calling thread, so restore the mask even when compilation fails.
        previous = get_num_threads()
        limit = torch.get_num_threads()
        if previous <= limit:
            return kernel(*args)
        set_num_threads(limit)
        try:
            return kernel(*args)
        finally:
            set_num_threads(previous)


# Pairwise reduction and multiply-add contraction allow SIMD over features.
# Numba inlines this function: the flags must be on each compiled caller.
# Do not enable full fastmath: empty heaps use +inf as a sentinel.
_DISTANCE_FLAGS = {'reassoc', 'contract'}


@njit(inline='always')
def _squared_distance(a, b):
    value = np.float32(0.0)
    for d in range(len(a)):
        delta = a[d] - b[d]
        value += delta * delta
    return value


@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _update_nearest(x, centers, nearest):
    """Update all nearest distances once for a block of accepted centers."""
    for i in prange(len(x)):
        best = nearest[i]
        for j in range(len(centers)):
            best = min(best, _squared_distance(x[i], centers[j]))
        nearest[i] = best


@njit(cache=True, fastmath=_DISTANCE_FLAGS)
def _accept_centers(x, nearest, proposals, uniforms, alpha):
    accepted = np.empty_like(proposals)
    count = 0
    for t, i in enumerate(proposals):
        # A stale distance is an upper bound: only the centers accepted
        # since the last update can lower this proposal's probability.
        best = nearest[i]
        for j in range(count):
            best = min(best, _squared_distance(x[i], x[accepted[j]]))
        if best == nearest[i] or uniforms[t] < (best / nearest[i]) ** alpha:
            accepted[count] = i
            count += 1
    return accepted[:count]


def draw_centers(x, first, count, alpha, generator):
    """Exact sequential density-tempered draws, with batched distance updates.

    Propose from the last updated weights and accept with probability
    new_weight / old_weight. Accepted points thus follow the current density,
    not a stale approximation. The first proposal of every block is accepted;
    a cloud of identical points cannot stall the loop.
    """
    points = x.contiguous().numpy()
    nearest = np.full(len(x), np.inf, dtype=np.float32)
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = first
    start, stop = 0, 1
    while stop < count:
        _compute(_update_nearest, points, points[chosen[start:stop]], nearest)
        if alpha == 0.5:
            weights = np.sqrt(nearest)
        else:
            # Scaling cancels in the CDF. Keep large exponents finite.
            weights = np.power(nearest.astype(np.float64) / max(float(nearest.max()), 1e-30), alpha)
        cdf = np.cumsum(weights, dtype=np.float64)
        if cdf[-1] <= 1e-12:
            chosen[stop:] = torch.randint(len(x), (count - stop,), generator=generator).numpy()
            break
        # The block size changes work, not the sampling distribution.
        n = min(count - stop, 64)
        u, v = torch.rand((2, n), generator=generator, dtype=torch.float64).numpy()
        targets = np.minimum(u * cdf[-1], np.nextafter(cdf[-1], 0.0))
        proposals = np.searchsorted(cdf, targets, side='right')
        accepted = _accept_centers(points, nearest, proposals, v, alpha)
        start, stop = stop, stop + len(accepted)
        chosen[start:stop] = accepted
    return chosen


@njit(inline='always')
def _sift_down(ids, d2, length):
    """Repair the max heap after replacing the farthest neighbor."""
    i = 0
    while 2 * i + 1 < length:
        j = 2 * i + 1
        if j + 1 < length and d2[j + 1] > d2[j]:
            j += 1
        if d2[i] >= d2[j]:
            break
        ids[i], ids[j] = ids[j], ids[i]
        d2[i], d2[j] = d2[j], d2[i]
        i = j


@njit(inline='always')
def _sort_heap(ids, d2):
    for j in range(len(ids) - 1, 0, -1):
        ids[0], ids[j] = ids[j], ids[0]
        d2[0], d2[j] = d2[j], d2[0]
        _sift_down(ids, d2, j)
    for j in range(len(ids)):
        d2[j] = np.sqrt(d2[j])


@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _scan_lists(x, order, offsets, q, probes, k, exclude_self, far_thresh):
    """Search exact Euclidean distances inside the query's own IVF probes."""
    idx = np.zeros((len(q), k), dtype=np.int64)
    dist = np.full((len(q), k), np.inf, dtype=np.float32)
    f32_max = _F32_MAX
    dim = q.shape[1]
    for i in prange(len(q)):
        ids, d2 = idx[i], dist[i]
        available = 0
        for c in probes[i]:
            available += offsets[c + 1] - offsets[c]
        # Sparse or empty cells (e.g., duplicates) must still return k neighbors.
        full = available < k + int(exclude_self)
        is_far = False
        q_norm64 = 0.0
        if not exclude_self:
            for d in range(dim):
                qd = np.float64(q[i, d])
                q_norm64 += qd * qd
            q_norm64 = np.sqrt(q_norm64)
            is_far = q_norm64 > far_thresh
        if not is_far:
            for p in range(1 if full else probes.shape[1]):
                c = probes[i, p]
                start = 0 if full else offsets[c]
                stop = len(x) if full else offsets[c + 1]
                for j in range(start, stop):
                    if exclude_self and order[j] == i:
                        continue
                    val = _squared_distance(q[i], x[j])
                    if val < d2[0]:
                        d2[0] = val
                        ids[0] = order[j]
                        _sift_down(ids, d2, k)
            _sort_heap(ids, d2)
        else:
            pos_ids = np.zeros(k, dtype=np.int64)
            s64 = np.full(k, np.inf, dtype=np.float64)
            for p in range(1 if full else probes.shape[1]):
                c = probes[i, p]
                start = 0 if full else offsets[c]
                stop = len(x) if full else offsets[c + 1]
                for j in range(start, stop):
                    xn = 0.0
                    dot = 0.0
                    for d in range(dim):
                        xd = np.float64(x[j, d])
                        xn += xd * xd
                        dot += np.float64(q[i, d]) * xd
                    score = (xn - 2.0 * dot) / q_norm64
                    if score < s64[0]:
                        s64[0] = score
                        pos_ids[0] = j
                        _sift_down(pos_ids, s64, k)
            for t in range(k - 1, 0, -1):
                pos_ids[0], pos_ids[t] = pos_ids[t], pos_ids[0]
                s64[0], s64[t] = s64[t], s64[0]
                _sift_down(pos_ids, s64, t)
            for t in range(k):
                pos = pos_ids[t]
                ids[t] = order[pos]
                d2_64 = 0.0
                for d in range(dim):
                    dd = np.float64(q[i, d]) - np.float64(x[pos, d])
                    d2_64 += dd * dd
                d_64 = np.sqrt(d2_64)
                d2[t] = np.float32(f32_max) if d_64 > f32_max else np.float32(d_64)
    return idx, dist


def ivf_knn(x, centers, assignment, q, k, n_probe, exclude_self):
    """Contiguous inverted lists, searched per query rather than per center."""
    if k <= 0 or n_probe <= 0:
        raise ValueError('k and n_probe must be positive')
    # At k^2 >= N a dense scan is cheaper than neighbor-of-neighbor search.
    n_probe = len(centers) if exclude_self and k*k >= len(x) else min(n_probe, len(centers))
    lists, rows = assignment.numpy(), x.numpy()
    counts = np.bincount(lists, minlength=len(centers))
    if (lists[1:] >= lists[:-1]).all():                                          # the rows lie list by list already
        order, by_list = np.arange(len(lists)), np.ascontiguousarray(rows)
    else:
        order = np.argsort(lists, kind='stable')
        by_list = np.ascontiguousarray(rows[order])
    offsets = np.r_[0, np.cumsum(counts)]
    probes = torch.empty((len(q), n_probe), dtype=torch.long)
    norms = centers.square().sum(1)
    far_thresh = 0.0 if exclude_self else far_norm_threshold(q.dtype)
    for start in range(0, len(q), 4096):
        sl = slice(start, start + 4096)
        qb = q[sl]
        if not exclude_self:
            far_mask = ~(torch.linalg.vector_norm(qb, dim=1) <= far_thresh)
            if bool(far_mask.any().item()):
                near_ids = torch.nonzero(~far_mask, as_tuple=False).squeeze(1)
                if near_ids.numel() > 0:
                    d2_n = torch.addmm(norms, qb[near_ids], centers.T, alpha=-2)
                    probes[start + near_ids] = d2_n.topk(n_probe, largest=False, sorted=False).indices
                far_ids = torch.nonzero(far_mask, as_tuple=False).squeeze(1)
                qf = qb[far_ids]
                # Scale-normalized ranking omits ||q||^2 and stays finite for any finite float32 query.
                q_len = torch.linalg.vector_norm(qf.double(), dim=1).clamp_min(1.0)
                inv_s = (1.0 / q_len).to(qf.dtype)
                qf_s = (qf.double() / q_len[:, None]).to(qf.dtype)
                sf = torch.mm(qf_s, centers.T)
                sf.mul_(-2.0)
                sf.addcmul_(inv_s[:, None], norms.unsqueeze(0))
                probes[start + far_ids] = sf.topk(n_probe, largest=False, sorted=False).indices
                continue
        # The query norm is common to every center and cancels in the ranking.
        d2 = torch.addmm(norms, qb, centers.T, alpha=-2)
        probes[sl] = d2.topk(n_probe, largest=False, sorted=False).indices
    idx, dist = _compute(_scan_lists, by_list, order,
                         offsets, np.ascontiguousarray(q.numpy()), probes.numpy(), k, exclude_self, far_thresh)
    if exclude_self and n_probe < len(centers):
        idx, dist = _compute(_refine, np.ascontiguousarray(x.numpy()), idx)
    return torch.from_numpy(idx), torch.from_numpy(dist)


@njit(cache=True, parallel=True)
def _attraction(y, offsets, indices, weights, c_tail):
    """Same Cauchy and pseudo-Huber force as the tensor implementation."""
    out = np.empty_like(y)
    one = np.float32(1.0)
    tail = np.float32(c_tail)
    for i in prange(len(y)):
        x0, y0 = y[i]
        fx, fy = np.float32(0), np.float32(0)
        for j in range(offsets[i], offsets[i + 1]):
            other = indices[j]
            dx = x0 - y[other, 0]
            dy = y0 - y[other, 1]
            inv = one / (one + dx * dx + dy * dy)
            c = weights[j] * (inv + tail * np.sqrt(inv))
            fx += c * dx
            fy += c * dy
        out[i, 0], out[i, 1] = fx, fy
    return out


@njit(cache=True, parallel=True)
def _attraction_3d(y, offsets, indices, weights, c_tail):
    """3D Cauchy and pseudo-Huber attraction matching the tensor implementation."""
    out = np.empty_like(y)
    one = np.float32(1.0)
    tail = np.float32(c_tail)
    for i in prange(len(y)):
        x0, y0, z0 = y[i, 0], y[i, 1], y[i, 2]
        fx = fy = fz = np.float32(0)
        for j in range(offsets[i], offsets[i + 1]):
            other = indices[j]
            dx = x0 - y[other, 0]
            dy = y0 - y[other, 1]
            dz = z0 - y[other, 2]
            inv = one / (one + dx * dx + dy * dy + dz * dz)
            c = weights[j] * (inv + tail * np.sqrt(inv))
            fx += c * dx
            fy += c * dy
            fz += c * dz
        out[i, 0], out[i, 1], out[i, 2] = fx, fy, fz
    return out


@njit(cache=True, parallel=True)
def _attraction_and_cauchy_p3m_3d(y, offsets, indices, weights, att_scale, c_tail, rep_scale, h2):
    """Fused 3D attraction + exact sub-voxel Cauchy P3M correction in one CSR pass."""
    att = np.empty_like(y)
    p3m = np.empty_like(y)
    one = np.float32(1.0)
    tail = np.float32(c_tail)
    for i in prange(len(y)):
        x0, y0, z0 = y[i, 0], y[i, 1], y[i, 2]
        ax = ay = az = np.float32(0)
        rx = ry = rz = np.float32(0)
        for j in range(offsets[i], offsets[i + 1]):
            other = indices[j]
            dx = x0 - y[other, 0]
            dy = y0 - y[other, 1]
            dz = z0 - y[other, 2]
            r2 = dx * dx + dy * dy + dz * dz
            inv = one / (one + r2)
            ca = weights[j] * (inv + tail * np.sqrt(inv))
            ax += ca * dx
            ay += ca * dy
            az += ca * dz
            invh = one / (one + h2 + r2)
            ksub = inv * inv - invh * invh
            rx += ksub * dx
            ry += ksub * dy
            rz += ksub * dz
        att[i, 0], att[i, 1], att[i, 2] = ax * att_scale, ay * att_scale, az * att_scale
        p3m[i, 0], p3m[i, 1], p3m[i, 2] = rx * rep_scale, ry * rep_scale, rz * rep_scale
    return att, p3m


class Attraction:
    """Convert a fixed graph only once; coordinates change each epoch."""
    def __init__(self, n, src, dst, weight):
        graph = csr_matrix((weight.numpy(), (src.numpy(), dst.numpy())), shape=(n, n))
        self.arrays = graph.indptr, graph.indices, graph.data

    def __call__(self, y, scale, c_tail: float = 0.01):
        fn = _attraction if y.shape[1] == 2 else _attraction_3d
        return torch.from_numpy(_compute(fn, y.numpy(), *self.arrays, np.float32(c_tail))).mul_(scale)

    def with_cauchy_p3m_3d(self, y, att_scale, c_tail, rep_scale, h):
        att, p3m = _compute(
            _attraction_and_cauchy_p3m_3d,
            y.numpy(),
            *self.arrays,
            np.float32(att_scale),
            np.float32(c_tail),
            np.float32(rep_scale),
            np.float32(h * h),
        )
        return torch.from_numpy(att), torch.from_numpy(p3m)

@njit(cache=True, parallel=True, fastmath=_DISTANCE_FLAGS)
def _refine(x, graph):
    """One deterministic graph-descent pass. Input and output never alias."""
    n, k = graph.shape
    idx = np.empty_like(graph)
    dist = np.empty((n, k), dtype=np.float32)
    for i in prange(n):
        ids, d2 = idx[i], dist[i]
        # Reverse an already sorted row to form a max heap in linear time.
        for j in range(k):
            ids[j] = graph[i, k - 1 - j]
            d2[j] = _squared_distance(x[i], x[ids[j]])
        for j in graph[i]:
            for p in graph[j]:
                if p == i:
                    continue
                value = _squared_distance(x[i], x[p])
                if value < d2[0]:
                    present = False
                    for u in ids:
                        if u == p:
                            present = True
                            break
                    if not present:
                        ids[0], d2[0] = p, value
                        _sift_down(ids, d2, k)
        _sort_heap(ids, d2)
    return idx, dist


@njit(cache=True)
def _reduce_landmarks(y, indices, weights, mass):
    # Landmark rows fit in cache. Keep the same accumulation order for each
    # landmark as scatter_add, without expanding the positions or weights.
    z = np.zeros((len(mass), 2), dtype=np.float32)
    for i in range(len(y)):
        for t in range(indices.shape[1]):
            j = indices[i, t]
            z[j, 0] += y[i, 0] * weights[i, t]
            z[j, 1] += y[i, 1] * weights[i, t]
    for j in range(len(mass)):
        denom = max(mass[j], np.float32(1e-8))
        z[j, 0] /= denom
        z[j, 1] /= denom
    return z


@njit(cache=True, parallel=True)
def _spread_landmarks(g, indices, weights):
    out = np.empty((len(indices), 2), dtype=np.float32)
    for i in prange(len(indices)):
        u = v = np.float32(0)
        for t in range(indices.shape[1]):
            j = indices[i, t]
            u += g[j, 0] * weights[i, t]
            v += g[j, 1] * weights[i, t]
        out[i, 0], out[i, 1] = u, v
    return out


@njit(cache=True)
def _reduce_landmarks_3d(y, indices, weights, mass):
    z = np.zeros((len(mass), 3), dtype=np.float32)
    for i in range(len(y)):
        for t in range(indices.shape[1]):
            j = indices[i, t]
            w = weights[i, t]
            z[j, 0] += y[i, 0] * w
            z[j, 1] += y[i, 1] * w
            z[j, 2] += y[i, 2] * w
    for j in range(len(mass)):
        denom = max(mass[j], np.float32(1e-8))
        z[j, 0] /= denom
        z[j, 1] /= denom
        z[j, 2] /= denom
    return z


@njit(cache=True, parallel=True)
def _spread_landmarks_3d(g, indices, weights):
    out = np.empty((len(indices), 3), dtype=np.float32)
    for i in prange(len(indices)):
        u = v = w0 = np.float32(0)
        for t in range(indices.shape[1]):
            j = indices[i, t]
            wt = weights[i, t]
            u += g[j, 0] * wt
            v += g[j, 1] * wt
            w0 += g[j, 2] * wt
        out[i, 0], out[i, 1], out[i, 2] = u, v, w0
    return out


class Landmarks:
    """The fixed sparse map between landmarks and particles, in both directions."""
    def __init__(self, indices, weights, mass):
        self.args = indices.numpy(), weights.numpy()
        self.mass = mass.numpy()

    def reduce(self, y):
        fn = _reduce_landmarks if y.shape[1] == 2 else _reduce_landmarks_3d
        return torch.from_numpy(fn(y.numpy(), *self.args, self.mass))

    def spread(self, g):
        fn = _spread_landmarks if g.shape[1] == 2 else _spread_landmarks_3d
        return torch.from_numpy(_compute(fn, g.numpy(), *self.args))


@njit(cache=True, parallel=True)
def _mesh_limits(y, q):
    """Linear q and 1-q percentiles, using four tiny tail heaps."""
    rank = (len(y) - 1) * q
    k = int(rank) + 2
    frac = rank - int(rank)
    limits = np.empty((2, 2), dtype=np.float32)
    for t in prange(4):
        axis = t % 2
        sign = np.float32(1 if t < 2 else -1)
        heap = np.full(k, np.inf, dtype=np.float32)
        for i in range(len(y)):
            val = sign * y[i, axis]
            if val < heap[0]:
                p = 0
                while 2 * p + 1 < k:
                    child = 2 * p + 1
                    if child + 1 < k and heap[child + 1] > heap[child]:
                        child += 1
                    if val >= heap[child]:
                        break
                    heap[p] = heap[child]
                    p = child
                heap[p] = val
        lower = max(heap[1], heap[2]) if k > 2 else heap[1]
        limits[t // 2, axis] = sign * ((1 - frac) * lower + frac * heap[0])
    return limits


def mesh_limits(y, q: float = 0.0005):
    return torch.from_numpy(_compute(_mesh_limits, y.numpy(), float(q)))


@njit(inline='always')
def _weights(point, origin, inv_h, size):
    one, zero = np.float32(1), np.float32(0)
    top = np.float32(size - 1.0001)
    x, y = (point[0]-origin[0])*inv_h, (point[1]-origin[1])*inv_h
    in_box = (x >= zero) and (x <= top) and (y >= zero) and (y <= top)
    u, v = max(zero, min(x, top)), max(zero, min(y, top))
    i, j = int(u), int(v)
    fx, fy = u - np.float32(i), v - np.float32(j)
    inv_d = one / (one + ((x-u)*(x-u) + (y-v)*(y-v)) / (inv_h*inv_h))
    decay = inv_d * np.sqrt(inv_d)
    return i, j, (one-fx)*(one-fy), fx*(one-fy), (one-fx)*fy, fx*fy, decay, in_box


@njit(cache=True)
def _mass_grid(y, origin, inv_h, mass, grid, drop_outside):
    m2_in = np.float64(0.0)
    g = grid.shape[0] // 2
    for p in range(len(y)):
        i, j, a, b, c, d, _, in_box = _weights(y[p], origin, inv_h, g)
        if drop_outside and not in_box:
            continue
        m = mass[p]
        m2_in += float(m) * float(m)
        grid[i, j] += a*m
        grid[i+1, j] += b*m
        grid[i, j+1] += c*m
        grid[i+1, j+1] += d*m
    return m2_in


@njit(cache=True, parallel=True)
def _field_at_points(y, origin, inv_h, mass, fx, fy, far_cauchy):
    out = np.empty_like(y)
    for p in prange(len(y)):
        i, j, a, b, c, d, decay, _ = _weights(y[p], origin, inv_h, fx.shape[0])
        if not far_cauchy:
            decay = np.float32(float(decay) ** (2.0 / 3.0))
        scale = decay * mass[p]
        out[p, 0] = scale*(a*fx[i,j] + b*fx[i+1,j] + c*fx[i,j+1] + d*fx[i+1,j+1])
        out[p, 1] = scale*(a*fy[i,j] + b*fy[i+1,j] + c*fy[i,j+1] + d*fy[i+1,j+1])
    return out


@njit(cache=True, parallel=True)
def _kernel_quadrant(g, h, core):
    """Samples needed by one even/even and one odd/even transform."""
    potential = np.empty((g+1, g+1), dtype=np.float32)
    force = np.empty((g-1, g+1), dtype=np.float32)
    one = np.float32(1)
    for i in prange(g+1):
        x = np.float32(i) * h
        for j in range(g+1):
            y = np.float32(j) * h
            r2 = x*x + y*y
            value = one / (one + r2)
            potential[i, j] = value
            if 0 < i < g:
                force[i-1, j] = x * (value / (h*h + r2) if core else value*value)
    return potential, force


@njit(cache=True, parallel=True)
def _multiply_fields(density, potential, force):
    """Expand the two symmetries while multiplying by the density spectrum."""
    n, width = density.shape
    g = width - 1
    spectra = np.empty((2, n, width), dtype=np.complex64)
    energy = np.empty(n, dtype=np.float64)
    for i in prange(n):
        row = np.int64(i)
        r = min(row, n-row)
        sign = np.float32(1 if row <= g else -1)
        total = 0.0
        for j in range(width):
            v = density[i, j]
            power = potential[r, j] * (v.real*v.real + v.imag*v.imag)
            total += power if j == 0 or j == g else 2.0 * power
            # The odd x kernel has spectrum -i times its sine transform.
            # Its transpose supplies the y field. DC and Nyquist vanish.
            z = np.complex64(complex(v.imag, -v.real))
            spectra[0, i, j] = z * (sign * force[r-1, j]) if 0 < r < g else 0
            spectra[1, i, j] = z * force[j-1, r] if 0 < j < g else 0
        energy[i] = total
    return spectra, energy


class Mesh:
    """Stream bilinear scatter and interpolation without n-by-4 temporaries."""
    def __init__(self, y, origin, inv_h, size, mass, drop_outside: bool = False):
        if mass is None:
            mass = y.new_ones(len(y))
        self.points = y.numpy(), origin.numpy(), np.float32(inv_h), mass.numpy()
        self.drop_outside = bool(drop_outside)
        self.grid = y.new_zeros((2*size, 2*size))
        _mass_grid(*self.points, self.grid.numpy(), self.drop_outside)

    def repulsion(self, h, core, beta, box_cache=None):
        """Return the linear convolution on the unpadded square only.

        Differences of two occupied cells never reach ±g. The force can
        therefore be extended as an odd function with zero at g; DCT-I
        and DST-I give the same spectra as an explicit 2g periodic grid.
        Parseval gives the partition sum without a third inverse FFT.
        """
        from scipy import fft

        g = len(self.grid) // 2
        workers = min(torch.get_num_threads(), get_num_threads())
        ckey = (g, float(h), bool(core))
        cached = None if box_cache is None else box_cache.get("_cpu_ker")
        if cached is not None and cached[0] == ckey:
            potential, force = cached[1], cached[2]
        else:
            potential, force = _compute(_kernel_quadrant, g, np.float32(h), core)
            potential = fft.dctn(potential, type=1, workers=workers, overwrite_x=True)
            force = fft.dct(force, type=1, axis=1, workers=workers, overwrite_x=True)
            force = fft.dst(force, type=1, axis=0, workers=workers, overwrite_x=True)
            if box_cache is not None:
                box_cache["_cpu_ker"] = (ckey, potential, force)
        density = torch.fft.rfft2(self.grid).numpy()
        spectra, energy = _compute(_multiply_fields, density, potential, force)
        y_np, orig_np, inv_h_f, m_np = self.points
        top = float(g) - 1.0001
        ux = (y_np[:, 0] - orig_np[0]) * float(inv_h_f)
        uy = (y_np[:, 1] - orig_np[1]) * float(inv_h_f)
        if self.drop_outside:
            ok = (ux >= 0.0) & (ux <= top) & (uy >= 0.0) & (uy <= top)
            fx64 = ux[ok].astype(np.float64) - np.floor(ux[ok].astype(np.float64))
            fy64 = uy[ok].astype(np.float64) - np.floor(uy[ok].astype(np.float64))
            m2_64 = m_np[ok].astype(np.float64) ** 2
        else:
            uc = np.clip(ux, 0.0, top).astype(np.float64)
            vc = np.clip(uy, 0.0, top).astype(np.float64)
            fx64 = uc - np.floor(uc)
            fy64 = vc - np.floor(vc)
            m2_64 = m_np.astype(np.float64) ** 2
        h2_f = float(h) * float(h)
        px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64)
        q_ii = (1.0 - px) * (1.0 - py) + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h2_f) + (px * py) / (1.0 + 2.0 * h2_f)
        z_self = float(np.sum(m2_64 * q_ii))
        total = max(float(energy.sum() / self.grid.numel()) - z_self, 1e-12)
        fields = fft.ifft(spectra, axis=1, workers=workers, overwrite_x=True)[:, :g]
        fx, fy = fft.irfft(fields, axis=2, workers=workers, overwrite_x=True)[:, :, :g]
        force = _compute(_field_at_points, *self.points, fx, fy, self.drop_outside)
        return torch.from_numpy(force).mul_(-4 * beta / total), total

@njit(cache=True, parallel=True)
def _mesh_limits_3d(y, q):
    """Linear q and 1-q percentiles on all 3 axes using six tail heaps."""
    rank = (len(y) - 1) * q
    k = int(rank) + 2
    frac = rank - int(rank)
    limits = np.empty((2, 3), dtype=np.float32)
    for t in prange(6):
        axis = t % 3
        sign = np.float32(1 if t < 3 else -1)
        heap = np.full(k, np.inf, dtype=np.float32)
        for i in range(len(y)):
            val = sign * y[i, axis]
            if val < heap[0]:
                p = 0
                while 2 * p + 1 < k:
                    child = 2 * p + 1
                    if child + 1 < k and heap[child + 1] > heap[child]:
                        child += 1
                    if val >= heap[child]:
                        break
                    heap[p] = heap[child]
                    p = child
                heap[p] = val
        lower = max(heap[1], heap[2]) if k > 2 else heap[1]
        limits[t // 3, axis] = sign * ((1 - frac) * lower + frac * heap[0])
    return limits


def mesh_limits_3d(y, q: float = 0.0005):
    return torch.from_numpy(_compute(_mesh_limits_3d, y.numpy(), float(q)))


@njit(inline='always')
def _weights_3d(point, origin, inv_h, size):
    one, zero = np.float32(1), np.float32(0)
    top = np.float32(size - 1.0001)
    x = (point[0] - origin[0]) * inv_h
    y = (point[1] - origin[1]) * inv_h
    z = (point[2] - origin[2]) * inv_h
    in_box = (x >= zero) and (x <= top) and (y >= zero) and (y <= top) and (z >= zero) and (z <= top)
    u = max(zero, min(x, top))
    v = max(zero, min(y, top))
    w = max(zero, min(z, top))
    ix, iy, iz = int(u), int(v), int(w)
    fx, fy, fz = u - np.float32(ix), v - np.float32(iy), w - np.float32(iz)
    ox, oy, oz = one - fx, one - fy, one - fz
    inv_d = one / (one + ((x - u)*(x - u) + (y - v)*(y - v) + (z - w)*(z - w)) / (inv_h * inv_h))
    decay = inv_d * np.sqrt(inv_d)
    return ix, iy, iz, ox, fx, oy, fy, oz, fz, decay, in_box


@njit(cache=True)
def _mass_grid_3d(y, origin, inv_h, mass, grid, drop_outside):
    m2_in = np.float64(0.0)
    g = grid.shape[0]
    for p in range(len(y)):
        ix, iy, iz, ox, fx, oy, fy, oz, fz, _, in_box = _weights_3d(y[p], origin, inv_h, g)
        if drop_outside and not in_box:
            continue
        m = mass[p]
        m2_in += float(m) * float(m)
        m_ox = m * ox
        m_fx = m * fx
        w00 = m_ox * oy
        w01 = m_ox * fy
        w10 = m_fx * oy
        w11 = m_fx * fy
        grid[ix,   iy,   iz]   += w00 * oz
        grid[ix,   iy,   iz+1] += w00 * fz
        grid[ix,   iy+1, iz]   += w01 * oz
        grid[ix,   iy+1, iz+1] += w01 * fz
        grid[ix+1, iy,   iz]   += w10 * oz
        grid[ix+1, iy,   iz+1] += w10 * fz
        grid[ix+1, iy+1, iz]   += w11 * oz
        grid[ix+1, iy+1, iz+1] += w11 * fz
    return m2_in


@njit(cache=True, parallel=True)
def _field_at_points_3d(y, origin, inv_h, mass, fx_g, fy_g, fz_g):
    out = np.empty_like(y)
    g = fx_g.shape[0]
    for p in prange(len(y)):
        ix, iy, iz, ox, fx, oy, fy, oz, fz, decay, _ = _weights_3d(y[p], origin, inv_h, g)
        w000 = ox * oy * oz
        w001 = ox * oy * fz
        w010 = ox * fy * oz
        w011 = ox * fy * fz
        w100 = fx * oy * oz
        w101 = fx * oy * fz
        w110 = fx * fy * oz
        w111 = fx * fy * fz
        scale = decay * mass[p]
        out[p, 0] = scale * (
            w000*fx_g[ix, iy, iz]   + w001*fx_g[ix, iy, iz+1] +
            w010*fx_g[ix, iy+1, iz] + w011*fx_g[ix, iy+1, iz+1] +
            w100*fx_g[ix+1, iy, iz] + w101*fx_g[ix+1, iy, iz+1] +
            w110*fx_g[ix+1, iy+1, iz] + w111*fx_g[ix+1, iy+1, iz+1]
        )
        out[p, 1] = scale * (
            w000*fy_g[ix, iy, iz]   + w001*fy_g[ix, iy, iz+1] +
            w010*fy_g[ix, iy+1, iz] + w011*fy_g[ix, iy+1, iz+1] +
            w100*fy_g[ix+1, iy, iz] + w101*fy_g[ix+1, iy, iz+1] +
            w110*fy_g[ix+1, iy+1, iz] + w111*fy_g[ix+1, iy+1, iz+1]
        )
        out[p, 2] = scale * (
            w000*fz_g[ix, iy, iz]   + w001*fz_g[ix, iy, iz+1] +
            w010*fz_g[ix, iy+1, iz] + w011*fz_g[ix, iy+1, iz+1] +
            w100*fz_g[ix+1, iy, iz] + w101*fz_g[ix+1, iy, iz+1] +
            w110*fz_g[ix+1, iy+1, iz] + w111*fz_g[ix+1, iy+1, iz+1]
        )
    return out


@njit(cache=True, parallel=True)
def _kernel_octant_3d(g, h, core):
    """Samples on one octant needed for 3D even/even/even and odd/even/even transforms."""
    potential = np.empty((g + 1, g + 1, g + 1), dtype=np.float32)
    force = np.empty((g - 1, g + 1, g + 1), dtype=np.float32)
    one = np.float32(1)
    h2 = h * h
    for i in prange(g + 1):
        x = np.float32(i) * h
        x2 = x * x
        for j in range(g + 1):
            y = np.float32(j) * h
            xy2 = x2 + y * y
            for k in range(g + 1):
                z = np.float32(k) * h
                r2 = xy2 + z * z
                val = one / (one + r2)
                potential[i, j, k] = val
                if 0 < i < g:
                    if core:
                        inv_h = one / (h2 + r2)
                        dk = np.sqrt(val) * inv_h * np.sqrt(inv_h)
                    else:
                        dk = val * val
                    force[i - 1, j, k] = x * dk
    return potential, force


@njit(cache=True, parallel=True)
def _multiply_axis_and_energy_3d(density, potential, force, axis, spec_out):
    """Multiply 3D density spectrum by one force component; on axis==0 also sum Parseval energy."""
    n = density.shape[0]
    width = density.shape[2]
    g = width - 1
    energy = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        row = np.int64(i)
        r0 = min(row, n - row)
        s0 = np.float32(1 if row <= g else -1)
        tot = 0.0
        for j in range(n):
            col = np.int64(j)
            r1 = min(col, n - col)
            s1 = np.float32(1 if col <= g else -1)
            for k in range(width):
                v = density[i, j, k]
                if axis == 0:
                    pw = potential[r0, r1, k] * (v.real * v.real + v.imag * v.imag)
                    tot += pw if (k == 0 or k == g) else 2.0 * pw
                # -i * v = (v.imag, -v.real)
                if axis == 0:
                    if 0 < r0 < g:
                        c = s0 * force[r0 - 1, r1, k]
                        spec_out[i, j, k] = np.complex64(complex(v.imag * c, -v.real * c))
                    else:
                        spec_out[i, j, k] = np.complex64(0)
                elif axis == 1:
                    if 0 < r1 < g:
                        c = s1 * force[r1 - 1, r0, k]
                        spec_out[i, j, k] = np.complex64(complex(v.imag * c, -v.real * c))
                    else:
                        spec_out[i, j, k] = np.complex64(0)
                else:
                    if 0 < k < g:
                        c = force[k - 1, r0, r1]
                        spec_out[i, j, k] = np.complex64(complex(v.imag * c, -v.real * c))
                    else:
                        spec_out[i, j, k] = np.complex64(0)
        if axis == 0:
            energy[i] = tot
    return energy


_MESH3D_TLS = threading.local()


def _mesh3d_buffers(g: int):
    """Thread-local reusable 3D FFT buffers to avoid repeated OS mmap/page-fault overhead."""
    cache = getattr(_MESH3D_TLS, "buf", None)
    if cache is not None and cache[0] == g:
        return cache[1]
    g2 = 2 * g
    buf = (
        torch.empty((g2, g2, g2), dtype=torch.float32),        # pad
        torch.empty((g2, g2, g + 1), dtype=torch.complex64),   # density
        np.empty((g2, g2, g + 1), dtype=np.complex64),         # spec
        np.empty((3, g, g, g), dtype=np.float32),              # fx, fy, fz
    )
    _MESH3D_TLS.buf = (g, buf)
    return buf


class Mesh3D:
    """Compiled 3D particle-mesh repulsion using octant DCT-I/DST-I, Parseval, MKL forward & pruned inverse 3D FFTs."""
    def __init__(self, y, origin, inv_h, size, mass, drop_outside: bool = False):
        if mass is None:
            mass = y.new_ones(len(y))
        self.points = y.numpy(), origin.numpy(), np.float32(inv_h), mass.numpy()
        self.size = int(size)
        self.grid = np.zeros((size, size, size), dtype=np.float32)
        _mass_grid_3d(*self.points, self.grid, bool(drop_outside))

    def repulsion(self, h, core, beta, box_cache=None):
        from scipy import fft

        g = self.size
        g2 = 2 * g
        workers = min(torch.get_num_threads(), get_num_threads())

        # Octant kernel transforms (1/8 volume of full padded 3D grid), cached across non-refresh epochs
        ckey3 = (g, float(h), bool(core))
        cached3 = None if box_cache is None else box_cache.get("_cpu_ker3")
        if cached3 is not None and cached3[0] == ckey3:
            potential, force = cached3[1], cached3[2]
        else:
            potential, force = _compute(_kernel_octant_3d, g, np.float32(h), core)
            potential = fft.dctn(potential, type=1, workers=workers, overwrite_x=True)
            force = fft.dct(force, type=1, axis=2, workers=workers, overwrite_x=True)
            force = fft.dct(force, type=1, axis=1, workers=workers, overwrite_x=True)
            force = fft.dst(force, type=1, axis=0, workers=workers, overwrite_x=True)
            if box_cache is not None:
                box_cache["_cpu_ker3"] = (ckey3, potential, force)

        pad_t, dens_t, spec_np, f_xyz = _mesh3d_buffers(g)
        pad_t.zero_()
        pad_t[:g, :g, :g].copy_(torch.from_numpy(self.grid))
        torch.fft.rfftn(pad_t, out=dens_t)
        dens_np = dens_t.numpy()

        y_np, orig_np, inv_h_f, m_np = self.points
        top = float(g) - 1.0001
        ux = (y_np[:, 0] - orig_np[0]) * float(inv_h_f)
        uy = (y_np[:, 1] - orig_np[1]) * float(inv_h_f)
        uz = (y_np[:, 2] - orig_np[2]) * float(inv_h_f)
        ok = (ux >= 0.0) & (ux <= top) & (uy >= 0.0) & (uy <= top) & (uz >= 0.0) & (uz <= top)
        fx64 = ux[ok].astype(np.float64) - np.floor(ux[ok].astype(np.float64))
        fy64 = uy[ok].astype(np.float64) - np.floor(uy[ok].astype(np.float64))
        fz64 = uz[ok].astype(np.float64) - np.floor(uz[ok].astype(np.float64))
        px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64); pz = 2.0 * fz64 * (1.0 - fz64)
        e0 = (1.0 - px) * (1.0 - py) * (1.0 - pz)
        e1 = px * (1.0 - py) * (1.0 - pz) + (1.0 - px) * py * (1.0 - pz) + (1.0 - px) * (1.0 - py) * pz
        e2 = px * py * (1.0 - pz) + px * (1.0 - py) * pz + (1.0 - px) * py * pz
        e3 = px * py * pz
        h2_f = float(h) * float(h)
        q_ii = e0 + e1 / (1.0 + h2_f) + e2 / (1.0 + 2.0 * h2_f) + e3 / (1.0 + 3.0 * h2_f)
        z_self3 = float(np.sum((m_np[ok].astype(np.float64) ** 2) * q_ii))

        total = 1e-12
        for ax in (0, 1, 2):
            energy = _compute(_multiply_axis_and_energy_3d, dens_np, potential, force, ax, spec_np)
            if ax == 0:
                total = max(float(energy.sum() / float(g2 * g2 * g2)) - z_self3, 1e-12)
            a = fft.ifft(spec_np, axis=0, workers=workers, overwrite_x=True)[:g]
            b = fft.ifft(a, axis=1, workers=workers, overwrite_x=True)[:, :g]
            f_xyz[ax] = fft.irfft(b, n=g2, axis=2, workers=workers, overwrite_x=True)[:, :, :g]

        f_pts = _compute(_field_at_points_3d, *self.points, f_xyz[0], f_xyz[1], f_xyz[2])
        return torch.from_numpy(f_pts).mul_(-4.0 * beta / total), total


@njit(inline='always')
def _r_pow_m1_cpu(r, nu):
    one = np.float32(1.0)
    if nu <= np.float32(1.0001):
        return one
    if nu >= np.float32(1.9999):
        return r
    eps = np.float32(1e-12)
    rc = r if r > eps else eps
    return np.exp((nu - one) * np.log(rc))


from ._charts import _CHART_CONST as _CC
_CT_FLOOR = np.float32(_CC["t_floor_c"])
_CT_LR0 = np.float32(_CC["lr_base_0"])
_CT_LRW = np.float32(_CC["lr_base_w"])
_CT_ATTW = np.float32(_CC["att_mult_w"])
_CT_BWIT = int(_CC["bw_iters"])
_CT_BWTOL = np.float32(_CC["bw_tol"])
_CT_BWDMIN = np.float32(_CC["bw_deriv_min"])
_CT_BWCAP = np.float32(_CC["bw_step_cap"])
_CT_EDW = np.float32(_CC["ed_w"])
_CT_MOMB = np.float32(_CC["mom_b"])
_CT_MOM1 = np.float32(1.0 - _CC["mom_b"])
_CT_RMSB = np.float32(_CC["rms_b"])
_CT_RMS1 = np.float32(1.0 - _CC["rms_b"])

@njit(inline='always')
def _powers(r, bits, mantissa, mantissa_bits, w, out):
    """r[j]**w for 0 <= w <= 1, to about 1e-5 of its value; bits and mantissa_bits are r and mantissa seen as integers."""
    exponent = np.empty(len(r), np.int32)
    for j in range(len(r)):
        mantissa_bits[j] = (bits[j] & 0x7FFFFF) | 0x3F800000
        exponent[j] = (bits[j] >> 23) - 127
    scale = w * np.float32(1.0 / 256.0)
    for j in range(len(r)):
        # ln(1 + x) = 2 atanh(x / (2 + x)), with the mantissa halved above sqrt(2)
        big = mantissa[j] > np.float32(1.41421356)
        m = mantissa[j] * np.float32(0.5) if big else mantissa[j]
        e = np.float32(exponent[j]) + (np.float32(1.0) if big else np.float32(0.0))
        s = (m - np.float32(1.0)) / (m + np.float32(1.0))
        s2 = s * s
        ln = np.float32(0.69314718) * e + s * (np.float32(2.0) + s2 * (np.float32(0.66666667) + s2 * (np.float32(0.4) + s2 * np.float32(0.28571429))))
        t = scale * ln
        p = np.float32(1.0) + t * (np.float32(1.0) + t * (np.float32(0.5) + t * (np.float32(1.0 / 6.0) + t * np.float32(1.0 / 24.0))))
        p *= p
        p *= p
        p *= p
        p *= p
        p *= p
        p *= p
        p *= p
        out[j] = p * p


@njit(cache=True, parallel=True, fastmath=True, error_model='numpy')
def _chart_cpu_2d(y, idx, wts, steps_arr, w_iso_arr):
    """Compiled 2D local chart optimizer with per-chart local intrinsic dim nu_g = 1 + w_iso_arr[g]."""
    G, N, k = idx.shape
    frac = np.float32(k) / np.float32(N)
    log_k = np.float32(np.log(float(k)))
    one, zero, tiny = np.float32(1.0), np.float32(0.0), np.float32(1e-12)
    for g in prange(G):
        steps = steps_arr[g]
        if steps <= 0:
            continue
        w_iso = w_iso_arr[g]
        nu = one + w_iso
        t_floor = _CT_FLOOR * (one - w_iso)
        lr_base = _CT_LR0 + _CT_LRW * w_iso
        att_mult = one - _CT_ATTW * w_iso
        cx = cy = zero
        for i in range(N):
            cx += y[g, i, 0]
            cy += y[g, i, 1]
        cx /= np.float32(N)
        cy /= np.float32(N)
        z0x, z0y = np.empty(N, np.float32), np.empty(N, np.float32)
        r, mantissa, rp = np.empty(N, np.float32), np.empty(N, np.float32), np.empty(N, np.float32)
        bits, mantissa_bits = r.view(np.int32), mantissa.view(np.int32)
        r2m = zero
        for i in range(N):
            ax, ay = y[g, i, 0] - cx, y[g, i, 1] - cy
            z0x[i], z0y[i] = ax, ay
            r2m += ax * ax + ay * ay
        log_h2 = np.float32(np.log(max(float(r2m / np.float32(N) * frac), 1e-12)))
        count = one
        for t in range(_CT_BWIT):
            inv_h2 = np.exp(-log_h2)
            msum = dsum = zero
            for i in range(N):
                xi, yi = z0x[i], z0y[i]
                for j in range(N):
                    dx, dy = xi - z0x[j], yi - z0y[j]
                    r[j] = max((dx * dx + dy * dy) * inv_h2, tiny)
                _powers(r, bits, mantissa, mantissa_bits, w_iso, rp)
                m_i = d_i = zero
                for j in range(N):
                    q = one / (one + r[j] * rp[j])
                    m_i += q
                    d_i += q * (one - q)
                q = one / (one + r[i] * rp[i])                              # without the row itself
                msum += m_i - q
                dsum += d_i - q * (one - q)
            count = max(msum / np.float32(N), np.float32(1e-6))
            err = log_k - np.log(count)
            if abs(err) < _CT_BWTOL:
                break
            if t < _CT_BWIT - 1:
                deriv = max(nu * (dsum / np.float32(N)) / count, _CT_BWDMIN)
                log_h2 += min(max(err / deriv, -_CT_BWCAP), _CT_BWCAP)
        h2 = max(np.exp(log_h2), tiny)
        h = np.sqrt(h2)
        inv_h = one / h
        tether = np.empty(N, np.float32)
        for i in range(N):
            xi, yi, ms = z0x[i], z0y[i], zero
            for j in range(k):
                t_id = idx[g, i, j]
                dx, dy = xi - z0x[t_id], yi - z0y[t_id]
                rr = (dx * dx + dy * dy) / h2
                ms += one / (one + rr * _r_pow_m1_cpu(rr, nu))
            exc = max((ms / np.float32(k)) * np.float32(N - 1) / count - one, zero)
            tether[i] = t_floor + (one - t_floor) * frac / (exc * exc + frac)
        for i in range(N):
            z0x[i] *= inv_h
            z0y[i] *= inv_h
        inv_cnt = one / count
        zx, zy = z0x.copy(), z0y.copy()
        ax_b, ay_b, bx_b, by_b = np.empty(N, np.float32), np.empty(N, np.float32), np.empty(N, np.float32), np.empty(N, np.float32)
        ex_b, ey_b = np.empty(N, np.float32), np.empty(N, np.float32)
        mx, my, vv = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
        for t in range(steps):
            for i in range(N):
                ax_b[i] = ay_b[i] = zero
            for i in range(N):
                xi, yi = zx[i], zy[i]
                for j in range(k):
                    tg = idx[g, i, j]
                    dx, dy = xi - zx[tg], yi - zy[tg]
                    rr = dx * dx + dy * dy
                    pw = _r_pow_m1_cpu(rr, nu)
                    w = att_mult * wts[g, i, j] * pw / (one + rr * pw)
                    gx, gy = w * dx, w * dy
                    ax_b[i] += gx
                    ay_b[i] += gy
                    ax_b[tg] -= gx
                    ay_b[tg] -= gy
            qtot = zero
            for i in range(N):
                xi, yi = zx[i], zy[i]
                for j in range(N):
                    dx, dy = xi - zx[j], yi - zy[j]
                    r[j] = max(dx * dx + dy * dy, tiny)
                _powers(r, bits, mantissa, mantissa_bits, w_iso, rp)
                q_i = rx = ry = ex = ey = zero
                for j in range(N):
                    dx, dy = xi - zx[j], yi - zy[j]
                    q = one / (one + r[j] * rp[j])
                    q_i += q
                    wr = rp[j] * q * q
                    rx += wr * dx
                    ry += wr * dy
                    sx, sy = xi - z0x[j], yi - z0y[j]                         # the energy distance to the places at the start
                    we, ue = _CT_EDW / (one + r[j]), _CT_EDW / (one + sx * sx + sy * sy)
                    ex += we * dx - ue * sx
                    ey += we * dy - ue * sy
                qtot += q_i - one / (one + r[i] * rp[i])
                bx_b[i], by_b[i] = rx, ry
                ex_b[i], ey_b[i] = ex, ey
            z_mean = max(qtot / np.float32(N), np.float32(1e-6))
            rep_scale = (np.float32(2.0) - w_iso) / ((one - w_iso) * z_mean + w_iso * count)
            u_s = np.float32(t) / np.float32(steps)
            lr_s = lr_base * (one - u_s * u_s)
            for i in range(N):
                gx = ax_b[i] - rep_scale * bx_b[i] - ex_b[i] * inv_cnt + tether[i] * (zx[i] - z0x[i])
                gy = ay_b[i] - rep_scale * by_b[i] - ey_b[i] * inv_cnt + tether[i] * (zy[i] - z0y[i])
                mx[i] = _CT_MOMB * mx[i] + _CT_MOM1 * gx
                my[i] = _CT_MOMB * my[i] + _CT_MOM1 * gy
                vv[i] = _CT_RMSB * vv[i] + _CT_RMS1 * (gx * gx + gy * gy)
                st = lr_s / (np.sqrt(vv[i]) + np.float32(1e-6))
                zx[i] -= st * mx[i]
                zy[i] -= st * my[i]
        for i in range(N):
            y[g, i, 0] = zx[i] * h + cx
            y[g, i, 1] = zy[i] * h + cy


@njit(cache=True, parallel=True, fastmath=True)
def _chart_cpu_3d(y, idx, wts, steps_arr, w_iso_arr):
    """Compiled 3D local chart optimizer with per-chart local intrinsic dim nu_g = 1 + w_iso_arr[g]."""
    G, N, k = idx.shape
    frac = np.float32(k) / np.float32(N)
    log_k = np.float32(np.log(float(k)))
    one = np.float32(1.0)
    for g in prange(G):
        steps = steps_arr[g]
        if steps <= 0:
            continue
        w_iso = w_iso_arr[g]
        nu = one + w_iso
        t_floor = _CT_FLOOR * (one - w_iso)
        lr_base = _CT_LR0 + _CT_LRW * w_iso
        att_mult = one - _CT_ATTW * w_iso
        cx = cy = cz = np.float32(0.0)
        for i in range(N):
            cx += y[g, i, 0]; cy += y[g, i, 1]; cz += y[g, i, 2]
        cx /= np.float32(N); cy /= np.float32(N); cz /= np.float32(N)
        z0x = np.empty(N, dtype=np.float32); z0y = np.empty(N, dtype=np.float32); z0z = np.empty(N, dtype=np.float32)
        r2m = np.float32(0.0)
        for i in range(N):
            ax = y[g, i, 0] - cx; ay = y[g, i, 1] - cy; az = y[g, i, 2] - cz
            z0x[i] = ax; z0y[i] = ay; z0z[i] = az; r2m += ax * ax + ay * ay + az * az
        log_h2 = np.float32(np.log(max(float(r2m / np.float32(N) * (float(frac) ** (2.0 / 3.0))), 1e-12)))
        count = one
        for t in range(_CT_BWIT):
            inv_h2 = np.exp(-log_h2)
            msum = dsum = np.float32(0.0)
            for i in range(N):
                xi = z0x[i]; yi = z0y[i]; zi = z0z[i]
                for j in range(N):
                    if j != i:
                        dx = xi - z0x[j]; dy = yi - z0y[j]; dz = zi - z0z[j]
                        r = (dx * dx + dy * dy + dz * dz) * inv_h2
                        rp = _r_pow_m1_cpu(r, nu)
                        q = one / (one + r * rp)
                        msum += q; dsum += q * (one - q)
            count = max(msum / np.float32(N), np.float32(1e-6))
            err = log_k - np.log(count)
            if abs(err) < _CT_BWTOL:
                break
            if t < _CT_BWIT - 1:
                deriv = max(nu * (dsum / np.float32(N)) / count, _CT_BWDMIN)
                log_h2 += min(max(err / deriv, -_CT_BWCAP), _CT_BWCAP)
        h2 = max(np.exp(log_h2), np.float32(1e-12))
        h = np.sqrt(h2)
        inv_h = one / h
        tether = np.empty(N, dtype=np.float32)
        for i in range(N):
            xi = z0x[i]; yi = z0y[i]; zi = z0z[i]
            ms = np.float32(0.0)
            for j in range(k):
                t_id = idx[g, i, j]
                dx = xi - z0x[t_id]; dy = yi - z0y[t_id]; dz = zi - z0z[t_id]
                r = (dx * dx + dy * dy + dz * dz) / h2
                ms += one / (one + r * _r_pow_m1_cpu(r, nu))
            exc = max((ms / np.float32(k)) * np.float32(N - 1) / count - one, np.float32(0.0))
            tr = frac / (exc * exc + frac)
            tether[i] = t_floor + (one - t_floor) * tr
        for i in range(N):
            z0x[i] *= inv_h; z0y[i] *= inv_h; z0z[i] *= inv_h
        zx = z0x.copy(); zy = z0y.copy(); zz = z0z.copy()
        nx = np.empty(N, dtype=np.float32); ny = np.empty(N, dtype=np.float32); nz = np.empty(N, dtype=np.float32)
        mx = np.zeros(N, dtype=np.float32); my = np.zeros(N, dtype=np.float32); mz = np.zeros(N, dtype=np.float32)
        vv = np.zeros(N, dtype=np.float32)
        ax_b = np.empty(N, dtype=np.float32); ay_b = np.empty(N, dtype=np.float32); az_b = np.empty(N, dtype=np.float32)
        rpx_b = np.empty(N, dtype=np.float32); rpy_b = np.empty(N, dtype=np.float32); rpz_b = np.empty(N, dtype=np.float32)
        edx_b = np.empty(N, dtype=np.float32); edy_b = np.empty(N, dtype=np.float32); edz_b = np.empty(N, dtype=np.float32)
        inv_cnt = one / count
        for t in range(steps):
            for i in range(N):
                ax_b[i] = ay_b[i] = az_b[i] = np.float32(0.0)
            for i in range(N):
                xi = zx[i]; yi = zy[i]; zi = zz[i]
                for j in range(k):
                    tg = idx[g, i, j]
                    dx = xi - zx[tg]; dy = yi - zy[tg]; dz = zi - zz[tg]
                    r = dx * dx + dy * dy + dz * dz
                    rp = _r_pow_m1_cpu(r, nu)
                    w = att_mult * wts[g, i, j] * rp / (one + r * rp)
                    gx = w * dx; gy = w * dy; gz = w * dz
                    ax_b[i] += gx; ay_b[i] += gy; az_b[i] += gz
                    ax_b[tg] -= gx; ay_b[tg] -= gy; az_b[tg] -= gz
            qtot = np.float32(0.0)
            for i in range(N):
                xi = zx[i]; yi = zy[i]; zi = zz[i]
                rpx = rpy = rpz = edx = edy = edz = np.float32(0.0)
                for j in range(N):
                    dx = xi - zx[j]; dy = yi - zy[j]; dz = zi - zz[j]
                    r = dx * dx + dy * dy + dz * dz
                    if j != i:
                        rp = _r_pow_m1_cpu(r, nu)
                        q = one / (one + r * rp)
                        qtot += q
                        wr = rp * q * q
                        rpx += wr * dx; rpy += wr * dy; rpz += wr * dz
                    we = _CT_EDW / (one + r)
                    sbx = xi - z0x[j]; sby = yi - z0y[j]; sbz = zi - z0z[j]
                    ue = _CT_EDW / (one + sbx * sbx + sby * sby + sbz * sbz)
                    edx += we * dx - ue * sbx
                    edy += we * dy - ue * sby
                    edz += we * dz - ue * sbz
                rpx_b[i] = rpx; rpy_b[i] = rpy; rpz_b[i] = rpz
                edx_b[i] = edx; edy_b[i] = edy; edz_b[i] = edz
            z_mean = max(qtot / np.float32(N), np.float32(1e-6))
            rep_scale = (np.float32(2.0) - w_iso) / ((one - w_iso) * z_mean + w_iso * count)
            u_s = np.float32(t) / np.float32(steps)
            lr_s = lr_base * (one - u_s * u_s)
            for i in range(N):
                gx = ax_b[i] - rep_scale * rpx_b[i] - edx_b[i] * inv_cnt + tether[i] * (zx[i] - z0x[i])
                gy = ay_b[i] - rep_scale * rpy_b[i] - edy_b[i] * inv_cnt + tether[i] * (zy[i] - z0y[i])
                gz = az_b[i] - rep_scale * rpz_b[i] - edz_b[i] * inv_cnt + tether[i] * (zz[i] - z0z[i])
                mx[i] = _CT_MOMB * mx[i] + _CT_MOM1 * gx
                my[i] = _CT_MOMB * my[i] + _CT_MOM1 * gy
                mz[i] = _CT_MOMB * mz[i] + _CT_MOM1 * gz
                vv[i] = _CT_RMSB * vv[i] + _CT_RMS1 * (gx * gx + gy * gy + gz * gz)
                st = lr_s / (np.sqrt(vv[i]) + np.float32(1e-6))
                nx[i] = zx[i] - st * mx[i]
                ny[i] = zy[i] - st * my[i]
                nz[i] = zz[i] - st * mz[i]
            for i in range(N):
                zx[i] = nx[i]; zy[i] = ny[i]; zz[i] = nz[i]
        for i in range(N):
            y[g, i, 0] = zx[i] * h + cx
            y[g, i, 1] = zy[i] * h + cy
            y[g, i, 2] = zz[i] * h + cz


@njit(cache=True, parallel=True, fastmath=True)
def _chart_cpu_nd(y, idx, wts, steps_arr, w_iso_arr):
    """Compiled general d-D (d >= 4) local chart optimizer on CPU."""
    G, N, D = y.shape
    k = idx.shape[2]
    frac = np.float32(k) / np.float32(N)
    log_k = np.float32(np.log(float(k)))
    one = np.float32(1.0)
    for g in prange(G):
        steps = steps_arr[g]
        if steps <= 0:
            continue
        w_iso = w_iso_arr[g]
        nu = one + w_iso
        t_floor = _CT_FLOOR * (one - w_iso)
        lr_base = _CT_LR0 + _CT_LRW * w_iso
        att_mult = one - _CT_ATTW * w_iso
        ctr = np.zeros(D, dtype=np.float32)
        for i in range(N):
            for d in range(D):
                ctr[d] += y[g, i, d]
        for d in range(D):
            ctr[d] /= np.float32(N)
        z0 = np.empty((N, D), dtype=np.float32)
        r2m = np.float32(0.0)
        for i in range(N):
            for d in range(D):
                a = y[g, i, d] - ctr[d]
                z0[i, d] = a
                r2m += a * a
        log_h2 = np.float32(np.log(max(float(r2m / np.float32(N) * (float(frac) ** (2.0 / float(D)))), 1e-12)))
        count = one
        for t in range(_CT_BWIT):
            inv_h2 = np.exp(-log_h2)
            msum = dsum = np.float32(0.0)
            for i in range(N):
                for j in range(N):
                    if j != i:
                        r2 = np.float32(0.0)
                        for d in range(D):
                            diff = z0[i, d] - z0[j, d]
                            r2 += diff * diff
                        r = r2 * inv_h2
                        rp = _r_pow_m1_cpu(r, nu)
                        q = one / (one + r * rp)
                        msum += q; dsum += q * (one - q)
            count = max(msum / np.float32(N), np.float32(1e-6))
            err = log_k - np.log(count)
            if abs(err) < _CT_BWTOL:
                break
            if t < _CT_BWIT - 1:
                deriv = max(nu * (dsum / np.float32(N)) / count, _CT_BWDMIN)
                log_h2 += min(max(err / deriv, -_CT_BWCAP), _CT_BWCAP)
        h2 = max(np.exp(log_h2), np.float32(1e-12))
        h = np.sqrt(h2)
        inv_h = one / h
        tether = np.empty(N, dtype=np.float32)
        for i in range(N):
            ms = np.float32(0.0)
            for j in range(k):
                t_id = idx[g, i, j]
                r2 = np.float32(0.0)
                for d in range(D):
                    diff = z0[i, d] - z0[t_id, d]
                    r2 += diff * diff
                r = r2 / h2
                ms += one / (one + r * _r_pow_m1_cpu(r, nu))
            exc = max((ms / np.float32(k)) * np.float32(N - 1) / count - one, np.float32(0.0))
            tr = frac / (exc * exc + frac)
            tether[i] = t_floor + (one - t_floor) * tr
        for i in range(N):
            for d in range(D):
                z0[i, d] *= inv_h
        z = z0.copy()
        zn = np.empty((N, D), dtype=np.float32)
        mom_m = np.zeros((N, D), dtype=np.float32)
        vv = np.zeros(N, dtype=np.float32)
        att_b = np.empty((N, D), dtype=np.float32)
        rep_b = np.empty((N, D), dtype=np.float32)
        ed_b = np.empty((N, D), dtype=np.float32)
        inv_cnt = one / count
        for t in range(steps):
            for i in range(N):
                for d in range(D):
                    att_b[i, d] = np.float32(0.0)
            for i in range(N):
                for j in range(k):
                    tg = idx[g, i, j]
                    r = np.float32(0.0)
                    for d in range(D):
                        diff = z[i, d] - z[tg, d]
                        r += diff * diff
                    rp = _r_pow_m1_cpu(r, nu)
                    w = att_mult * wts[g, i, j] * rp / (one + r * rp)
                    for d in range(D):
                        gv = w * (z[i, d] - z[tg, d])
                        att_b[i, d] += gv
                        att_b[tg, d] -= gv
            qtot = np.float32(0.0)
            for i in range(N):
                for d in range(D):
                    rep_b[i, d] = np.float32(0.0)
                    ed_b[i, d] = np.float32(0.0)
                for j in range(N):
                    r = np.float32(0.0)
                    s = np.float32(0.0)
                    for d in range(D):
                        df = z[i, d] - z[j, d]
                        r += df * df
                        ds = z[i, d] - z0[j, d]
                        s += ds * ds
                    if j != i:
                        rp = _r_pow_m1_cpu(r, nu)
                        q = one / (one + r * rp)
                        qtot += q
                        wr = rp * q * q
                        for d in range(D):
                            rep_b[i, d] += wr * (z[i, d] - z[j, d])
                    we = _CT_EDW / (one + r)
                    ue = _CT_EDW / (one + s)
                    for d in range(D):
                        ed_b[i, d] += we * (z[i, d] - z[j, d]) - ue * (z[i, d] - z0[j, d])
            z_mean = max(qtot / np.float32(N), np.float32(1e-6))
            rep_scale = (np.float32(2.0) - w_iso) / ((one - w_iso) * z_mean + w_iso * count)
            u_s = np.float32(t) / np.float32(steps)
            lr_s = lr_base * (one - u_s * u_s)
            for i in range(N):
                gn2 = np.float32(0.0)
                for d in range(D):
                    gv = att_b[i, d] - rep_scale * rep_b[i, d] - ed_b[i, d] * inv_cnt + tether[i] * (z[i, d] - z0[i, d])
                    mom_m[i, d] = _CT_MOMB * mom_m[i, d] + _CT_MOM1 * gv
                    gn2 += gv * gv
                vv[i] = _CT_RMSB * vv[i] + _CT_RMS1 * gn2
                st = lr_s / (np.sqrt(vv[i]) + np.float32(1e-6))
                for d in range(D):
                    zn[i, d] = z[i, d] - st * mom_m[i, d]
            for i in range(N):
                for d in range(D):
                    z[i, d] = zn[i, d]
        for i in range(N):
            for d in range(D):
                y[g, i, d] = z[i, d] * h + ctr[d]


def optimize_cpu_charts(y, idx, weights, steps, w_iso=0.0):
    """Compiled Numba local chart refinement for 2D, 3D, and general d-D on CPU."""
    arr = y.contiguous().numpy()
    G = arr.shape[0]
    if isinstance(w_iso, torch.Tensor):
        w_arr = w_iso.detach().cpu().to(torch.float32).clamp(0.0, 1.0).contiguous().numpy()
    elif isinstance(w_iso, np.ndarray):
        w_arr = np.clip(w_iso.astype(np.float32, copy=False), 0.0, 1.0)
    else:
        w_arr = np.full(G, max(0.0, min(1.0, float(w_iso))), dtype=np.float32)
    if isinstance(steps, torch.Tensor):
        s_arr = steps.detach().cpu().to(torch.int32).contiguous().numpy()
    elif isinstance(steps, np.ndarray):
        s_arr = steps.astype(np.int32, copy=False)
    else:
        s_arr = np.full(G, int(steps), dtype=np.int32)
    dim = arr.shape[2]
    fn = _chart_cpu_2d if dim == 2 else (_chart_cpu_3d if dim == 3 else _chart_cpu_nd)
    _compute(fn, arr, idx.numpy(), weights.numpy(), s_arr, w_arr)
    return torch.from_numpy(arr)


@njit(cache=True, parallel=True)
def _jacobs_step_cpu(y, vel, gains, grad, lr, mom):
    n = y.size
    yf = y.reshape(n)
    vf = vel.reshape(n)
    gf = gains.reshape(n)
    gr = grad.reshape(n)
    z0 = np.float32(0.0)
    add_g = np.float32(0.2)
    mul_g = np.float32(0.8)
    min_g = np.float32(0.01)
    lr32 = np.float32(lr)
    m32 = np.float32(mom)
    for i in prange(n):
        g = gr[i]
        v = vf[i]
        gn = gf[i]
        gn = (gn + add_g) if (g * v < z0) else max(gn * mul_g, min_g)
        vn = m32 * v - lr32 * gn * g
        gf[i] = gn
        vf[i] = vn
        yf[i] += vn


def jacobs_step_cpu(y, vel, gains, grad, lr: float, mom: float):
    _compute(_jacobs_step_cpu, y.numpy(), vel.numpy(), gains.numpy(), grad.numpy(), float(lr), float(mom))


@njit(cache=True, parallel=True, fastmath=True)
def _lmc_grad_bal_cpu(y, y_lm, b_tgt, w_row, has_w):
    n, d = y.shape
    L = y_lm.shape[0]
    inv_nl = 1.0 / float(n * L)
    sa = np.zeros(n, dtype=np.float64)
    sa2 = np.zeros(n, dtype=np.float64)
    sab = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        wi = float(w_row[i]) if has_w else 1.0
        a_s = 0.0; a2_s = 0.0; ab_s = 0.0
        for m in range(L):
            r2 = 1e-6
            for c in range(d):
                diff = float(y[i, c] - y_lm[m, c])
                r2 += diff * diff
            r = np.sqrt(r2)
            a = np.sqrt(r + 1e-2)
            a_s += a; a2_s += a * a; ab_s += a * float(b_tgt[i, m])
        sa[i] = a_s * wi; sa2[i] = a2_s * wi; sab[i] = ab_s * wi
    mu_a = float(sa.sum()) * inv_nl
    var_a = max(float(sa2.sum()) * inv_nl - mu_a * mu_a, 1e-12)
    sig_a = np.sqrt(var_a)
    inv_sig = 1.0 / sig_a
    r_corr = (float(sab.sum()) * inv_nl) * inv_sig
    r_inv_sig = np.float32(r_corr * inv_sig)
    mu32 = np.float32(mu_a)
    inv_nl32 = np.float32(inv_nl)
    out = np.empty_like(y)
    for i in prange(n):
        for c in range(d):
            out[i, c] = np.float32(0.0)
        for m in range(L):
            r2 = np.float32(1e-6)
            for c in range(d):
                diff = y[i, c] - y_lm[m, c]
                r2 += diff * diff
            r = np.float32(np.sqrt(float(r2)))
            a = np.float32(np.sqrt(float(r) + 1e-2))
            gA = -(b_tgt[i, m] - r_inv_sig * (a - mu32)) * inv_nl32
            wp = gA / (np.float32(2.0) * a * (r + np.float32(1e-2)))
            for c in range(d):
                out[i, c] += wp * (y[i, c] - y_lm[m, c])
    return out


def lmc_grad_bal_cpu(y, y_lm, b_tgt, w_row=None):
    """Balanced landmark-correlation gradient; callers passing w_row must ensure sum(w_row) == N and weight-centered b_tgt."""
    has_w = 1 if w_row is not None else 0
    w_arr = w_row.contiguous().numpy() if w_row is not None else np.empty(1, dtype=np.float32)
    return torch.from_numpy(_compute(_lmc_grad_bal_cpu, y.numpy(), y_lm.numpy(), b_tgt.numpy(), w_arr, has_w))


@njit(cache=True, parallel=True, fastmath=True)
def _lmc_pop_grad_2d_cpu(y, z, tv_ex, q_lm, b_tgt, p_row, cp, c_off, c_cols, n_comp, has_comp, b2):
    n = y.shape[0]
    L = z.shape[0]
    sw = np.zeros(n, dtype=np.float64)
    sd = np.zeros(n, dtype=np.float64)
    sd2 = np.zeros(n, dtype=np.float64)
    sb = np.zeros(n, dtype=np.float64)
    sdb = np.zeros(n, dtype=np.float64)
    zx = np.ascontiguousarray(z[:, 0])
    zy = np.ascontiguousarray(z[:, 1])
    z0 = np.float32(0.0)
    b2_f = np.float32(max(b2, 0.0))
    r0_f = np.float32(np.sqrt(max(b2, 0.0)))
    a0_f = np.float32(np.sqrt(np.sqrt(max(b2, 0.0))))
    has_b = b2_f > z0
    eps = np.float32(1e-12)
    for i in prange(n):
        ci = int(cp[i]) if has_comp else 0
        if ci < 0:
            continue
        y0 = y[i, 0]; y1 = y[i, 1]
        tw = z0; td = z0; td2 = z0; tb = z0; tdb = z0
        j0 = int(c_off[ci]) if has_comp else 0
        j1 = int(c_off[ci + 1]) if has_comp else L
        if has_comp:
            for j in range(j0, j1):
                l = int(c_cols[j])
                dx = y0 - zx[l]; dy = y1 - zy[l]
                e = dx * dx + dy * dy + tv_ex[l]
                if e < z0:
                    e = z0
                r = np.sqrt(e + b2_f); a = np.sqrt(r)
                da = e / ((r + r0_f) * (a + a0_f)) if has_b else a
                ql = q_lm[l]; qd = ql * da; bv = b_tgt[i, l]
                tw += ql; td += qd; td2 += qd * da; tb += ql * bv; tdb += qd * bv
        else:
            for l in range(L):
                dx = y0 - zx[l]; dy = y1 - zy[l]
                e = dx * dx + dy * dy + tv_ex[l]
                if e < z0:
                    e = z0
                r = np.sqrt(e + b2_f); a = np.sqrt(r)
                da = e / ((r + r0_f) * (a + a0_f)) if has_b else a
                ql = q_lm[l]; qd = ql * da; bv = b_tgt[i, l]
                tw += ql; td += qd; td2 += qd * da; tb += ql * bv; tdb += qd * bv
        pi = float(p_row[i])
        sw[i] = float(tw) * pi; sd[i] = float(td) * pi; sd2[i] = float(td2) * pi
        sb[i] = float(tb) * pi; sdb[i] = float(tdb) * pi
    mu = np.zeros(n_comp, dtype=np.float64); slope = np.zeros(n_comp, dtype=np.float64)
    if not has_comp:
        w0 = sw.sum()
        if w0 > 0.0:
            m1 = sd.sum() / w0; m2 = sd2.sum() / w0; mb = sb.sum() / w0; mab = sdb.sum() / w0
            var = max(m2 - m1 * m1, 0.0)
            mu[0] = m1
            if var > 1e-10 * max(m2, 1e-24):
                slope[0] = (mab - m1 * mb) / var
    else:
        cw = np.zeros(n_comp, dtype=np.float64); cd = np.zeros(n_comp, dtype=np.float64)
        cd2 = np.zeros(n_comp, dtype=np.float64); cb = np.zeros(n_comp, dtype=np.float64)
        cdb = np.zeros(n_comp, dtype=np.float64)
        for i in range(n):
            ci = int(cp[i])
            if ci >= 0:
                cw[ci] += sw[i]; cd[ci] += sd[i]; cd2[ci] += sd2[i]; cb[ci] += sb[i]; cdb[ci] += sdb[i]
        for ci in range(n_comp):
            if cw[ci] > 0.0:
                m1 = cd[ci] / cw[ci]; m2 = cd2[ci] / cw[ci]; mb = cb[ci] / cw[ci]; mab = cdb[ci] / cw[ci]
                var = max(m2 - m1 * m1, 0.0)
                mu[ci] = m1
                if var > 1e-10 * max(m2, 1e-24):
                    slope[ci] = (mab - m1 * mb) / var
    neg_half_inv_n = np.float32(-0.5 / float(max(n, 1)))
    one = np.float32(1.0)
    out = np.zeros_like(y)
    for i in prange(n):
        ci = int(cp[i]) if has_comp else 0
        if ci < 0:
            continue
        mu_c = np.float32(mu[ci]); sl_c = np.float32(slope[ci])
        y0 = y[i, 0]; y1 = y[i, 1]
        gx = z0; gy = z0
        j0 = int(c_off[ci]) if has_comp else 0
        j1 = int(c_off[ci + 1]) if has_comp else L
        if has_comp:
            for j in range(j0, j1):
                l = int(c_cols[j])
                dx = y0 - zx[l]; dy = y1 - zy[l]
                e = dx * dx + dy * dy + tv_ex[l]
                if e < z0:
                    e = z0
                d2 = e + b2_f
                if d2 < eps:
                    d2 = eps
                r = np.sqrt(d2); a = np.sqrt(r)
                da = e / ((r + r0_f) * (a + a0_f)) if has_b else a
                denom = a * r
                if denom < eps:
                    denom = eps
                wp = neg_half_inv_n * q_lm[l] * (b_tgt[i, l] - sl_c * (da - mu_c)) * (one / denom)
                gx += wp * dx; gy += wp * dy
        else:
            for l in range(L):
                dx = y0 - zx[l]; dy = y1 - zy[l]
                e = dx * dx + dy * dy + tv_ex[l]
                if e < z0:
                    e = z0
                d2 = e + b2_f
                if d2 < eps:
                    d2 = eps
                r = np.sqrt(d2); a = np.sqrt(r)
                da = e / ((r + r0_f) * (a + a0_f)) if has_b else a
                denom = a * r
                if denom < eps:
                    denom = eps
                wp = neg_half_inv_n * q_lm[l] * (b_tgt[i, l] - sl_c * (da - mu_c)) * (one / denom)
                gx += wp * dx; gy += wp * dy
        out[i, 0] = gx; out[i, 1] = gy
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _lmc_pop_grad_cpu(y, z, tv_ex, q_lm, b_tgt, p_row, cp, c_off, c_cols, n_comp, has_comp, b2):
    n, d = y.shape
    L = z.shape[0]
    sw = np.zeros(n, dtype=np.float64); sd = np.zeros(n, dtype=np.float64); sd2 = np.zeros(n, dtype=np.float64)
    sb = np.zeros(n, dtype=np.float64); sdb = np.zeros(n, dtype=np.float64)
    b2_d = max(float(b2), 0.0); r0 = np.sqrt(b2_d); a0 = np.sqrt(r0); has_b = b2_d > 0.0
    for i in prange(n):
        ci = int(cp[i]) if has_comp else 0
        if ci < 0:
            continue
        pi = float(p_row[i])
        tw = 0.0; td = 0.0; td2 = 0.0; tb = 0.0; tdb = 0.0
        j0 = int(c_off[ci]) if has_comp else 0
        j1 = int(c_off[ci + 1]) if has_comp else L
        for j in range(j0, j1):
            l = int(c_cols[j]) if has_comp else j
            ql = float(q_lm[l])
            if ql <= 0.0:
                continue
            e = float(tv_ex[l])
            for c in range(d):
                df = float(y[i, c] - z[l, c]); e += df * df
            if e < 0.0:
                e = 0.0
            r = np.sqrt(e + b2_d); a = np.sqrt(r)
            da = e / ((r + r0) * (a + a0)) if has_b else a
            qd = ql * da; bv = float(b_tgt[i, l])
            tw += ql; td += qd; td2 += qd * da; tb += ql * bv; tdb += qd * bv
        sw[i] = tw * pi; sd[i] = td * pi; sd2[i] = td2 * pi; sb[i] = tb * pi; sdb[i] = tdb * pi
    mu = np.zeros(n_comp, dtype=np.float64); slope = np.zeros(n_comp, dtype=np.float64)
    cw = np.zeros(n_comp, dtype=np.float64); cd = np.zeros(n_comp, dtype=np.float64)
    cd2 = np.zeros(n_comp, dtype=np.float64); cb = np.zeros(n_comp, dtype=np.float64); cdb = np.zeros(n_comp, dtype=np.float64)
    for i in range(n):
        ci = int(cp[i]) if has_comp else 0
        if ci >= 0:
            cw[ci] += sw[i]; cd[ci] += sd[i]; cd2[ci] += sd2[i]; cb[ci] += sb[i]; cdb[ci] += sdb[i]
    for ci in range(n_comp):
        if cw[ci] > 0.0:
            m1 = cd[ci] / cw[ci]; m2 = cd2[ci] / cw[ci]; mb = cb[ci] / cw[ci]; mab = cdb[ci] / cw[ci]
            var = max(m2 - m1 * m1, 0.0)
            mu[ci] = m1
            if var > 1e-10 * max(m2, 1e-24):
                slope[ci] = (mab - m1 * mb) / var
    neg_half_inv_n = np.float32(-0.5 / float(max(n, 1)))
    out = np.zeros_like(y)
    for i in prange(n):
        ci = int(cp[i]) if has_comp else 0
        if ci < 0:
            continue
        mu_c = np.float32(mu[ci]); sl_c = np.float32(slope[ci])
        j0 = int(c_off[ci]) if has_comp else 0
        j1 = int(c_off[ci + 1]) if has_comp else L
        for j in range(j0, j1):
            l = int(c_cols[j]) if has_comp else j
            ql = float(q_lm[l])
            if ql <= 0.0:
                continue
            e = float(tv_ex[l])
            for c in range(d):
                df = float(y[i, c] - z[l, c]); e += df * df
            if e < 0.0:
                e = 0.0
            d2 = max(e + b2_d, 1e-12)
            r = np.sqrt(d2); a = np.sqrt(r)
            da = e / ((r + r0) * (a + a0)) if has_b else a
            denom = max(a * r, 1e-12)
            wp = np.float32((-0.5 / float(max(n, 1))) * ql * (float(b_tgt[i, l]) - float(sl_c) * (da - float(mu_c))) / denom)
            for c in range(d):
                out[i, c] += wp * (y[i, c] - z[l, c])
    return out


def lmc_pop_grad_cpu(y, z, tv_ex, q_lm, b_tgt, p_row, comp_pt=None, comp_lm=None, n_comp: int = 1, comp_off=None, comp_cols=None, b2: float = 1.0):
    """Frozen one-ended whole-patch correlation gradient on CPU (row-major (N, L) b_tgt)."""
    has_comp = 1 if (comp_pt is not None and comp_lm is not None) else 0
    if has_comp and int(n_comp) <= 0:
        return torch.zeros_like(y)
    if has_comp and (comp_off is None or comp_cols is None):
        cl_np = comp_lm.contiguous().numpy(); nc_i = int(n_comp)
        bks = [np.flatnonzero(cl_np == ci).astype(np.int32) for ci in range(nc_i)]
        offs = np.zeros((nc_i + 1,), dtype=np.int32)
        for ci, bk in enumerate(bks): offs[ci + 1] = offs[ci] + len(bk)
        co_a = offs; cc_a = np.concatenate(bks) if offs[-1] > 0 else np.zeros((0,), dtype=np.int32)
    else:
        co_a = comp_off.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
        cc_a = comp_cols.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
    cp_a = comp_pt.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
    fn = _lmc_pop_grad_2d_cpu if int(y.shape[1]) == 2 else _lmc_pop_grad_cpu
    return torch.from_numpy(_compute(fn, y.contiguous().numpy(), z.contiguous().numpy(), tv_ex.contiguous().numpy(), q_lm.contiguous().numpy(), b_tgt.contiguous().numpy(), p_row.contiguous().numpy(), cp_a, co_a, cc_a, int(max(n_comp, 1)), has_comp, float(b2)))


@njit(parallel=True, fastmath=False, cache=True)
def _snn_cosine_cpu_kernel(nb_s, pw_s, knn_idx, valid_i8, n_nodes):
    """Exact two-pointer cosine overlap S_ij on sorted neighbor rows (CPU parallel)."""
    n, k = knn_idx.shape
    out = np.zeros((n, k), dtype=np.float32)
    for i in prange(n):
        for c in range(k):
            if valid_i8[i, c] == 0:
                continue
            j = knn_idx[i, c]
            if j < 0 or j >= n_nodes:
                continue
            a = 0
            b = 0
            acc = 0.0
            while a < k and b < k:
                ia = nb_s[i, a]
                if ia >= n_nodes:
                    break
                jb = nb_s[j, b]
                if jb >= n_nodes:
                    break
                if ia == jb:
                    acc += float(pw_s[i, a]) * float(pw_s[j, b])
                    a += 1
                    b += 1
                elif ia < jb:
                    a += 1
                else:
                    b += 1
            out[i, c] = np.float32(acc)
    return out


def snn_cosine_cpu(knn_idx_t, p_mat_t, valid_t=None):
    """CPU fast path for exact SNN cosine overlap S_ij (matches GPU searchsorted < 1e-6)."""
    import torch
    n, k = int(knn_idx_t.shape[0]), int(knn_idx_t.shape[1])
    p_np = p_mat_t.detach().to(torch.float32).contiguous().numpy()
    if valid_t is not None:
        v_np = valid_t.detach().to(torch.bool).contiguous().numpy()
        p_np = np.where(v_np, p_np, np.float32(0.0))
        idx_raw = knn_idx_t.detach().to(torch.int64).contiguous().numpy()
        idx_safe = np.where(v_np & (idx_raw >= 0) & (idx_raw < n), idx_raw, n)
        valid_i8 = v_np.astype(np.int8)
    else:
        idx_raw = knn_idx_t.detach().to(torch.int64).contiguous().numpy()
        idx_safe = np.where((idx_raw >= 0) & (idx_raw < n), idx_raw, n)
        valid_i8 = np.ones((n, k), dtype=np.int8)
    norms = np.sqrt(np.maximum((p_np.astype(np.float64) ** 2).sum(axis=1, keepdims=True), 1e-24)).astype(np.float32)
    p_un = (p_np / norms).astype(np.float32)
    ord_s = np.argsort(idx_safe, axis=1)
    rows = np.arange(n)[:, None]
    nb_s = np.ascontiguousarray(idx_safe[rows, ord_s], dtype=np.int64)
    pw_s = np.ascontiguousarray(p_un[rows, ord_s], dtype=np.float32)
    S_np = _snn_cosine_cpu_kernel(nb_s, pw_s, np.ascontiguousarray(idx_raw, dtype=np.int64), valid_i8, n)
    return torch.from_numpy(S_np).to(dtype=p_mat_t.dtype)


@njit(cache=True, parallel=True, fastmath=True)
def _exact_cauchy_repulsion_2d_nb(y, h2, use_core):
    """Zero-allocation parallel exact 2-D pairwise Cauchy repulsion force and partition sum."""
    n = y.shape[0]
    out = np.empty((n, 2), dtype=np.float32)
    z_rows = np.empty(n, dtype=np.float64)
    for i in prange(n):
        yi0 = np.float64(y[i, 0])
        yi1 = np.float64(y[i, 1])
        fx = 0.0
        fy = 0.0
        zi = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = yi0 - np.float64(y[j, 0])
            dy = yi1 - np.float64(y[j, 1])
            r2 = dx * dx + dy * dy
            k_ij = 1.0 / (1.0 + r2)
            zi += k_ij
            dk = (k_ij / (h2 + r2)) if use_core else (k_ij * k_ij)
            fx += dk * dx
            fy += dk * dy
        out[i, 0] = np.float32(fx)
        out[i, 1] = np.float32(fy)
        z_rows[i] = zi
    return out, float(z_rows.sum())


def exact_cauchy_repulsion_2d_cpu(y_t: torch.Tensor, h2: float, core: bool) -> tuple[torch.Tensor, float]:
    """Exact 2-D pairwise Cauchy force F_nn and Z_nn on CPU with O(M) memory (GitHub #20)."""
    y_np = np.ascontiguousarray(y_t.detach().cpu().numpy(), dtype=np.float32)
    f_np, z_val = _exact_cauchy_repulsion_2d_nb(y_np, float(h2), bool(core))
    return torch.from_numpy(f_np), float(z_val)
