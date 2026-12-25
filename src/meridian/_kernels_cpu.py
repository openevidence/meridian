"""CPU twins of the CUDA kernels behind fits over every row.

Such a fit runs the same code on both devices: `_opt_cuda._launch_ex` takes the CUDA kernel for tensors on a GPU, and for tensors on
the CPU the function of the same name in this file. The arguments are the same and, up to rounding, so are the results. They do not
depend on the number of threads: a sum that several threads add to is split into a fixed number of parts.
"""
import contextlib
import functools
import os
import queue
import subprocess
import sys
import threading

import numpy as np
from numba import config, get_num_threads, njit, prange, types
import torch

from . import _cpu

F = np.float32
_FAST = {"nnan", "nsz", "arcp", "contract", "afn", "reassoc"}          # infinity keeps its meaning
_ON = dict(cache=True, parallel=True, fastmath=_FAST, error_model="numpy")
_PARTS = 64            # parts of a sum over rows
_MIX = 7919            # a prime: block (j * _MIX) % n is the j-th to be done, so that every thread gets a mixture of light and heavy blocks

# The types that the kernels declare for their arguments: x is a float, n an integer, the others are arrays with one or two dimensions. An
# argument that is missing comes as an empty array, so that every kernel is compiled once.
x, n = types.float32, types.int64
f1, f2, d1, d2, n1, n2 = x[::1], x[:, ::1], types.float64[::1], types.float64[:, ::1], n[::1], n[:, ::1]
i1, i2, h1, h2, u1, b1, b2 = (types.int32[::1], types.int32[:, ::1], types.int16[::1], types.int16[:, ::1], types.uint8[::1],
                              types.boolean[::1], types.boolean[:, ::1])


@functools.lru_cache(None)
def _nothing(array: types.Array) -> np.ndarray:
    return np.empty((0,) * array.ndim, str(array.dtype))


def _declared(kernel) -> tuple:
    return tuple(kernel.py_func.__annotations__.values())


def run(name: bytes, tensors, scalars) -> bool:
    """The kernel of this name on the CPU. False if it has no twin."""
    kernel = globals().get(name.decode())
    if kernel is None:
        return False
    arrays = (_nothing(kind) if t is None else t.numpy() for t, kind in zip(tensors, _declared(kernel)))
    plain = (getattr(s, "value", s) for s in scalars)
    _cpu._compute(kernel, *arrays, *(F(s) if isinstance(s, float) else int(s) for s in plain))
    return True


# ---------------------------------------------------------------------------
# Compiling before the first fit
# ---------------------------------------------------------------------------

_WORKERS = 8           # processes that compile, at most: the longest kernel takes a seventh of the time of all
_ROOM = 1 << 30        # free memory for each of them; it takes up to 0.7 GB
_PATIENCE = 300.0      # seconds after which one that hangs is stopped
_START = "import sys; sys.path[:] = sys.argv[1:]; from meridian._kernels_cpu import _compile_on_request as f; f()"
_ahead = threading.Lock()
_tried = False


def _needed() -> dict:
    """The kernels of a fit, those of `_cpu` that it calls included, and the types of their arguments."""
    f3, n3, d = x[:, :, ::1], n[:, :, ::1], types.float64
    others = {"_chart_cpu_2d": (f3, n3, f3, i1, f1), "_mesh_limits": (f2, d), "_update_nearest": (f2, f2, f1), "_accept_centers": (f2, f1, n1, d1, d)}
    found = {name: (kernel, _declared(kernel)) for name, kernel in globals().items() if name[0] != "_" and hasattr(kernel, "py_func")}
    return found | {name: (getattr(_cpu, name), kinds) for name, kinds in others.items()}


def _compile_on_request() -> None:
    """In a process of its own: compiles the kernels whose names arrive, and answers when each is on disk."""
    kernels = _needed()
    for line in sys.stdin:
        kernel, kinds = kernels[line.strip()]
        kernel.compile(kinds)
        print("done", flush=True)


def _compile_elsewhere(names: list[str], workers: int) -> None:
    """Compiles these kernels in other processes, which leave them in Numba's cache on disk."""
    waiting = queue.SimpleQueue()
    for name in names:
        waiting.put(name)
    home = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    command = [sys.executable, "-c", _START, *sys.path, home]                            # the same modules as here
    alone = {**os.environ, "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}

    def serve():
        stop = None
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=alone,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as worker:
                stop = threading.Timer(_PATIENCE, worker.kill)
                stop.daemon = True
                stop.start()
                while True:
                    print(waiting.get_nowait(), file=worker.stdin, flush=True)
                    if not worker.stdout.readline():
                        break
        except (OSError, queue.Empty):
            pass
        finally:
            if stop is not None:
                stop.cancel()
    threads = [threading.Thread(target=serve, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def compile_ahead(memory: float) -> None:
    """Numba compiles one kernel after the other, which takes about a minute. Before the first fit after an installation some processes share
    the work, as many as threads and free memory (in bytes) allow. This process then finds the kernels on disk; any that is missing it compiles
    when it calls it."""
    global _tried
    with _ahead:
        if _tried or config.DISABLE_JIT or getattr(sys, "frozen", False) or "python" not in os.path.basename(sys.executable or "").lower():
            return
        _tried = True
        kernels = _needed()
        names = sorted(kernels, key=lambda name: len(kernels[name][0].py_func.__code__.co_code))                    # long code takes long to compile
        kernel, kinds = kernels[names[0]]
        kernel.compile(kinds)
        workers = int(min(get_num_threads(), torch.get_num_threads(), _WORKERS, memory / _ROOM))
        if kernel.stats.cache_hits or workers < 2 or not kernel.stats.cache_path:                                       # it was on disk, and so, most likely, are the others
            return
        busy = os.path.join(kernel.stats.cache_path, "meridian.compiling")
        try:
            os.close(os.open(busy, os.O_CREAT | os.O_EXCL))
        except OSError:                                                                  # another process shares the work out at this moment
            return
        try:
            _compile_elsewhere(names[:0:-1], workers)
        finally:
            with contextlib.suppress(OSError):
                os.remove(busy)


@njit(inline="always")
def _decode(u):
    x = F(np.uint16(u)) * F(1.0 / 65535.0)
    return x * x


# ---------------------------------------------------------------------------
# Neighbour graph
# ---------------------------------------------------------------------------

@njit(**_ON)
def merge_nearest(dots: f2, query: i1, query2: f1, cand2: f1, best_d: f2, best_i: i2, n_query: n, n_cand: n, k: n, first: n):
    for r in prange(n_query):
        i, own = query[r], query2[r]
        D, I = best_d[i], best_i[i]
        for a in range(0, n_cand, 64):
            dot, c2, low = dots[r, a:a + 64], cand2[a:a + 64], F(np.inf)
            for c in range(len(c2)):
                low = min(low, own + c2[c] - F(2.0) * dot[c])
            if not low < D[k - 1]:
                continue
            for c in range(len(c2)):
                d, j = max(own + c2[c] - F(2.0) * dot[c], F(0.0)), first + a + c
                if j == i or not d < D[k - 1]:
                    continue
                listed = False                                          # its inverted list was probed twice (tied centres)
                for t in range(k):
                    listed |= I[t] == j
                if listed:
                    continue
                t = k - 1
                while t > 0 and (D[t - 1] > d or (D[t - 1] == d and I[t - 1] > j)):
                    D[t], I[t] = D[t - 1], I[t - 1]
                    t -= 1
                D[t], I[t] = d, j


@njit(**_ON)
def nearest_in_lists(X: f2, Q: f2, row: n1, tab: h2, end: i1, ids: n2, m: n, w: n, k: n):
    """No twin in CUDA. For the queries row: the k nearest rows in their lists by distances in double precision, equal ones by id; -1 where there are fewer."""
    for r in prange(m):
        q, near, best = Q[row[r]], ids[row[r]], np.full(k, np.inf)
        near[:] = -1
        for t in range(w):
            c = tab[row[r], t]
            for i in range(end[c], end[c + 1]):
                p, d = X[i], 0.0
                for b in range(len(q)):
                    u = np.float64(q[b]) - np.float64(p[b])
                    d += u * u
                s = k - 1
                if d < best[s] or (d == best[s] and i < near[s]):
                    while s > 0 and (d < best[s - 1] or (d == best[s - 1] and i < near[s - 1])):
                        best[s], near[s] = best[s - 1], near[s - 1]
                        s -= 1
                    best[s], near[s] = d, i


@njit(**_ON)
def shared_neighbours(nb: i2, prof: h2, out: f2, row0: n, n: n, k: n):
    size = 8
    while size < 4 * k:
        size *= 2
    for block in prange((n + 31) // 32):
        key, val = np.empty(size, np.int32), np.empty(size, np.float32)           # hash table of the neighbours of one row
        for r in range(32 * block, min(32 * block + 32, n)):
            i = row0 + r
            key[:] = -1
            for a in range(k):
                v = nb[i, a]
                h = ((v * 2654435761) >> 12) & (size - 1)
                while key[h] >= 0:
                    h = (h + 1) & (size - 1)
                key[h], val[h] = v, _decode(prof[i, a])
            for t in range(k):
                j, s = nb[i, t], F(0.0)
                for a in range(k):
                    v = nb[j, a]
                    h = ((v * 2654435761) >> 12) & (size - 1)
                    while key[h] >= 0:
                        if key[h] == v:
                            s += val[h] * _decode(prof[j, a])
                            break
                        h = (h + 1) & (size - 1)
                out[r, t] = s


@njit(**_ON)
def symmetrise(nb: i2, p: h2, w: h2, one_way: b2, n_edges: n1, k: n):
    for i in prange(len(nb)):
        for s in range(k):
            j, x, solo = nb[i, s], _decode(p[i, s]), True
            for b in range(k):
                if nb[j, b] == i:
                    x += _decode(p[j, b])
                    solo = False
                    break
            w[i, s] = np.int16(np.uint16(np.sqrt(F(0.5) * x) * F(65535.0) + F(0.5)))
            one_way[i, s] = solo


@njit(**_ON)
def attract(Y: f2, nb: i2, w: h2, ptr: n1, rev: i1, rev_w: h1, out: f2, N: n, k: n, scale: x):
    for i in prange(N):
        x, y, fx, fy = Y[i, 0], Y[i, 1], F(0.0), F(0.0)
        for s in range(k):
            j = nb[i, s]
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = _decode(w[i, s]) / (F(1.0) + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
        for p in range(ptr[i], ptr[i + 1]):
            j = rev[p]
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = _decode(rev_w[p]) / (F(1.0) + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
        out[i, 0], out[i, 1] = fx * scale, fy * scale


# ---------------------------------------------------------------------------
# Far links
# ---------------------------------------------------------------------------

@njit(**_ON)
def team_mates(X: f2, lists: i1, start: i1, near: i2, member: i1, member_ticket: i1, ticket: i1, patch: i1, stretch2: f2, to: i2, N: n, D: n, n_near: n, first: n, enough: x, n_team: n, s: n, offset: n, m: n, n_patch: n):
    for block in prange((N + 255) // 256):
        best, ids = np.empty(s, np.float32), np.empty(s, np.int32)
        for r in range(256 * block, min(256 * block + 256, N)):
            i = member[r]
            best[:] = np.inf
            ids[:] = i
            team = ticket[i] * n_team // N
            lo, hi = (team * N + n_team - 1) // n_team, ((team + 1) * N + n_team - 1) // n_team
            seen, a = F(0.0), 0
            while a < n_near and (a < first or seen < enough):
                l = near[lists[i], a]
                a += 1
                end = start[l + 1]
                seen += F(end - start[l])
                p, q = start[l], end
                while p < q:
                    mid = p + (q - p) // 2
                    if member_ticket[mid] < lo:
                        p = mid + 1
                    else:
                        q = mid
                while p < end and member_ticket[p] < hi:
                    c = member[p]
                    p += 1
                    if c == i:
                        continue
                    d = F(0.0)
                    for t in range(D):
                        e = X[i, t] - X[c, t]
                        d += e * e
                    if len(stretch2) > 0:
                        d *= stretch2[patch[i], patch[c]]
                    if d >= best[s - 1]:
                        continue
                    t = s - 1
                    while t > 0 and best[t - 1] > d:
                        best[t], ids[t] = best[t - 1], ids[t - 1]
                        t -= 1
                    best[t], ids[t] = d, c
            for t in range(s):
                to[i, offset + t] = ids[t]


@njit(**_ON)
def attract_far(Y: f2, to: i2, ptr: n1, rev: i1, rev_level: u1, weight: f1, width2: f1, out: f2, mass: f1, N: n, m: n, s: n, scale: x):
    half = F(0.5) / F(s)
    for i in prange(N):
        x, y, fx, fy, total = Y[i, 0], Y[i, 1], F(0.0), F(0.0), F(0.0)
        for l in range(m // s):
            a = half * weight[l]
            if a == F(0.0):
                continue
            for e in range(l * s, l * s + s):
                j = to[i, e]
                dx, dy = x - Y[j, 0], y - Y[j, 1]
                c = a / (width2[l] + dx * dx + dy * dy)
                fx += c * dx
                fy += c * dy
                total += a
        for p in range(ptr[i], ptr[i + 1]):
            l = rev_level[p]
            a = half * weight[l]
            if a == F(0.0):
                continue
            j = rev[p]
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = a / (width2[l] + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
            total += a
        out[i, 0], out[i, 1] = fx * scale, fy * scale
        if len(mass) > 0:
            mass[i] = total


# ---------------------------------------------------------------------------
# Push
# ---------------------------------------------------------------------------

@njit(inline="always")
def _spline(f):
    f2 = f * f
    f3 = f2 * f
    c = F(1.0 / 6.0)
    return (F(1.0) - F(3.0) * f + F(3.0) * f2 - f3) * c, (F(4.0) - F(6.0) * f2 + F(3.0) * f3) * c, (F(1.0) + F(3.0) * f + F(3.0) * f2 - F(3.0) * f3) * c, f3 * c


@njit(inline="always")
def _dspline(f):
    f2 = f * f
    return F(-0.5) * (F(1.0) - F(2.0) * f + f2), F(-2.0) * f + F(1.5) * f2, F(0.5) * (F(1.0) + F(2.0) * f - F(3.0) * f2), F(0.5) * f2


@njit(**_ON)
def _strips(Y, is_far, x0, ih, G, N):
    """The rows inside the mesh by strips of at least four mesh lines with about equally many rows. A row reaches no further than
    the next strip, so that every other strip can be filled at the same time."""
    line, count = np.empty(N, np.int16), np.zeros((_PARTS, G), np.int64)
    for p in prange(_PARTS):
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            c = -1 if is_far[i] else int((Y[i, 0] - x0) * ih)
            line[i] = c
            if c >= 0:
                count[p, c] += 1
    total = count.sum()
    strip, n, wide, have = np.empty(G, np.int64), 0, 0, 0
    for c in range(G):
        strip[c] = n
        wide += 1
        for p in range(_PARTS):
            have += count[p, c]
        if wide >= 4 and have * _PARTS >= total and c < G - 1:
            n, wide, have = n + 1, 0, 0
    n += 1
    at, begin, done = np.zeros((_PARTS, n), np.int64), np.zeros(n + 1, np.int64), 0
    for p in range(_PARTS):
        for c in range(G):
            at[p, strip[c]] += count[p, c]
    for t in range(n):
        begin[t] = done
        for p in range(_PARTS):
            here = at[p, t]
            at[p, t] = done
            done += here
    begin[n] = done
    order = np.empty(done, np.int64)
    for p in prange(_PARTS):
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            c = line[i]
            if c >= 0:
                t = strip[c]
                order[at[p, t]] = i
                at[p, t] += 1
    return order, begin


@njit(**_ON)
def spread(Y: f2, is_far: b1, box: f1, charge: f1, rho: f2, N: n, stride: n):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    order, begin = _strips(Y, is_far, x0, ih, stride // 2, N)
    n = len(begin) - 1
    for parity in range(2):
        for half in prange((n + 1 - parity) // 2):
            t = 2 * half + parity
            for e in range(begin[t], begin[t + 1]):
                i = order[e]
                u, v = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih
                ix, iy = int(u), int(v)
                wx = _spline(u - F(ix))
                wy = _spline(v - F(iy))
                c = F(1.0) if len(charge) == 0 else charge[i]
                for a in range(4):
                    cw = c * wx[a]
                    for b in range(4):
                        rho[ix - 1 + a, iy - 1 + b] += cw * wy[b]


@njit(**_ON)
def gather(Y: f2, is_far: b1, box: f1, phi: f2, grad: f2, pot: f1, N: n, stride: n):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    for i in prange(N):
        p, gx, gy = F(0.0), F(0.0), F(0.0)
        if not is_far[i]:
            u, v = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih
            ix, iy = int(u), int(v)
            wx = _spline(u - F(ix))
            wy = _spline(v - F(iy))
            dx = _dspline(u - F(ix))
            dy = _dspline(v - F(iy))
            for a in range(4):
                s, t = F(0.0), F(0.0)
                for b in range(4):
                    z = phi[ix - 1 + a, iy - 1 + b]
                    s += wy[b] * z
                    t += dy[b] * z
                p += wx[a] * s
                gx += dx[a] * s
                gy += wx[a] * t
        pot[i], grad[i, 0], grad[i, 1] = p, gx * ih, gy * ih


@njit(**_ON)
def gather_value(Y: f2, is_far: b1, box: f1, phi: f2, out: f1, N: n, stride: n, own: x):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    for i in prange(N):
        if is_far[i]:
            out[i] = F(0.0)
            continue
        u, v, p = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih, F(0.0)
        ix, iy = int(u), int(v)
        wx = _spline(u - F(ix))
        wy = _spline(v - F(iy))
        for a in range(4):
            for b in range(4):
                p += wx[a] * wy[b] * phi[ix - 1 + a, iy - 1 + b]
        out[i] = p - own


@njit(inline="always")
def _cell_of(y, origin, inv, nc):
    return min(max(int((y - origin) * inv), 0), nc - 1)


@njit(cache=True, fastmath=_FAST, error_model="numpy")
def count_cells(Y: f2, is_far: b1, box: f1, count: i1, slot: i1, cell: i1, N: n, nc: n, cut: x):
    inv = F(1.0) / (cut * box[2])
    for i in range(N):
        c = nc * nc if is_far[i] else _cell_of(Y[i, 0], box[0], inv, nc) * nc + _cell_of(Y[i, 1], box[1], inv, nc)
        cell[i], slot[i] = c, count[c]
        count[c] += 1


@njit(**_ON)
def sort_cells(Y: f2, cell: i1, slot: i1, end: i1, count: i1, S: f2, row: i1, N: n):
    for i in prange(N):
        c = cell[i]
        p = end[c] - count[c] + slot[i]
        S[p, 0], S[p, 1], row[p] = Y[i, 0], Y[i, 1], i


@njit(inline="always")
def _exp16(t):
    """exp(16 t) for t in [-0.33, 0], to about 1e-6 of its value; anything finite below."""
    e = F(1.0) + t * (F(1.0) + t * (F(1.0 / 2.0) + t * (F(1.0 / 6.0) + t * (F(1.0 / 24.0) + t * (F(1.0 / 120.0) + t * F(1.0 / 720.0))))))
    e *= e
    e *= e
    e *= e
    return e * e


@njit(inline="always")
def _columns(c, y0, y1, nc, end):
    """Where the sorted rows of the cells y0 to y1 of column c begin and end."""
    first = c * nc + y0
    return (int(end[first - 1]) if first else 0), int(end[c * nc + y1])


@njit(**_ON)
def near_pairs(S: f2, end: i1, row: i1, box: f1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, nc: n, cut: x, half_inv_s2: x, alone: n):
    n = int(end[nc * nc - 1])
    h = box[2]
    alpha, rc = half_inv_s2 / (h * h), cut * h
    rc2, inv, at_0, down = rc * rc, F(1.0) / rc, np.exp(-alpha), -alpha * F(1.0 / 16.0)
    X, Z = np.empty(n, np.float32), np.empty(n, np.float32)
    for p in prange(n):
        X[p], Z[p] = S[p, 0], S[p, 1]
    blocks = (n + 255) // 256
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for p in range(256 * block, min(256 * block + 256, n)):
            x, z = X[p], Z[p]
            cx, cy = _cell_of(x, box[0], inv, nc), _cell_of(z, box[1], inv, nc)
            fx, fy, ph, q2, gx, gy, pc = F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0)
            for c in range(max(cx - 1, 0), min(cx + 1, nc - 1) + 1):
                lo, hi = _columns(c, max(cy - 1, 0), min(cy + 1, nc - 1), nc, end)
                Xq, Zq = X[lo:hi], Z[lo:hi]                                               # indices that start at 0 let the loops run on vectors
                if len(charge) == 0:
                    for q in range(len(Xq)):
                        dx, dy = x - Xq[q], z - Zq[q]
                        r2 = dx * dx + dy * dy
                        iv = F(1.0) / (F(1.0) + r2)
                        e = _exp16(down * r2) * iv if r2 < rc2 else F(0.0)
                        g = e * (alpha + iv)
                        ph += e
                        q2 += g
                        fx += g * dx
                        fy += g * dy
                else:
                    Cq = charge[lo:hi]
                    for q in range(len(Xq)):
                        dx, dy = x - Xq[q], z - Zq[q]
                        r2 = dx * dx + dy * dy
                        iv = F(1.0) / (F(1.0) + r2)
                        e = _exp16(down * r2) * iv if r2 < rc2 else F(0.0)
                        g = e * (alpha + iv)
                        w = Cq[q]
                        ph += e
                        q2 += g
                        fx += g * dx
                        fy += g * dy
                        pc += w * e
                        gx += w * g * dx
                        gy += w * g * dy
            i = row[p]
            if alone:
                pot[i], grad[i, 0], grad[i, 1] = F(0.0), F(0.0), F(0.0)
                if len(held) > 0:
                    held[i] = F(0.0)
                if len(charge) > 0:
                    pot_c[i], grad_c[i, 0], grad_c[i, 1] = F(0.0), F(0.0), F(0.0)
            pot[i] += at_0 * (ph - F(1.0))                                                # less the row itself
            grad[i, 0] -= F(2.0) * at_0 * fx
            grad[i, 1] -= F(2.0) * at_0 * fy
            if len(held) > 0:
                held[i] += at_0 * (q2 - alpha - F(1.0))
            if len(charge) > 0:
                pot_c[i] += at_0 * (pc - charge[p])
                grad_c[i, 0] -= F(2.0) * at_0 * gx
                grad_c[i, 1] -= F(2.0) * at_0 * gy


@njit(**_ON)
def potential_at(Q: f2, S: f2, charge: f1, end: i1, box: f1, phi: f2, out: f1, n: n, G: n, stride: n, nc: n, cut: x, half_inv_s2: x, near: n):
    h = box[2]
    ih, alpha, rc = F(1.0) / h, half_inv_s2 / (h * h), cut * h
    rc2, inv, at_0, down = rc * rc, F(1.0) / rc, np.exp(-alpha), -alpha * F(1.0 / 16.0)
    blocks = (n + 255) // 256
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for i in range(256 * block, min(256 * block + 256, n)):
            u, v, p = (Q[i, 0] - box[0]) * ih, (Q[i, 1] - box[1]) * ih, F(0.0)
            if len(phi) > 0:
                if not (u >= F(1.0) and v >= F(1.0) and u < F(G - 2) and v < F(G - 2)):
                    out[i] = np.inf
                    continue
                ix, iy = int(u), int(v)
                wx = _spline(u - F(ix))
                wy = _spline(v - F(iy))
                for a in range(4):
                    for b in range(4):
                        p += wx[a] * wy[b] * phi[ix - 1 + a, iy - 1 + b]
            if near and len(end) > 0:
                x, z = Q[i, 0], Q[i, 1]
                cx, cy, s = _cell_of(x, box[0], inv, nc), _cell_of(z, box[1], inv, nc), F(0.0)
                for c in range(max(cx - 1, 0), min(cx + 1, nc - 1) + 1):
                    lo, hi = _columns(c, max(cy - 1, 0), min(cy + 1, nc - 1), nc, end)
                    Sq = S[lo:hi]
                    if len(charge) == 0:
                        for q in range(len(Sq)):
                            dx, dy = x - Sq[q, 0], z - Sq[q, 1]
                            r2 = dx * dx + dy * dy
                            s += _exp16(down * r2) / (F(1.0) + r2) if r2 < rc2 else F(0.0)
                    else:
                        Cq = charge[lo:hi]
                        for q in range(len(Sq)):
                            dx, dy = x - Sq[q, 0], z - Sq[q, 1]
                            r2 = dx * dx + dy * dy
                            s += Cq[q] * _exp16(down * r2) / (F(1.0) + r2) if r2 < rc2 else F(0.0)
                p += at_0 * s
            out[i] = p


@njit(**_ON)
def far_on_all(Y: f2, far: i1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, n_far: n):
    for i in prange(N):
        fx, fy, ph, q2, gx, gy, pc = F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0)
        for a in range(n_far):
            j = far[a]
            if j == i:
                continue
            dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
            q = F(1.0) / (F(1.0) + dx * dx + dy * dy)
            ph += q
            q2 += q * q
            fx += q * q * dx
            fy += q * q * dy
            if len(charge) > 0:
                w = charge[j]
                pc += w * q
                gx += w * q * q * dx
                gy += w * q * q * dy
        pot[i] += ph
        grad[i, 0] -= F(2.0) * fx
        grad[i, 1] -= F(2.0) * fy
        if len(held) > 0:
            held[i] += q2
        if len(charge) > 0:
            pot_c[i] += pc
            grad_c[i, 0] -= F(2.0) * gx
            grad_c[i, 1] -= F(2.0) * gy


@njit(**_ON)
def all_on_far(Y: f2, far: i1, is_far: b1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, n_far: n):
    for a in prange(n_far):
        i = far[a]
        fx, fy, ph, q2, gx, gy, pc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for j in range(N):
            dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
            q = F(0.0) if is_far[j] else F(1.0) / (F(1.0) + dx * dx + dy * dy)
            ph += q
            q2 += q * q
            fx += q * q * dx
            fy += q * q * dy
            if len(charge) > 0:
                w = charge[j]
                pc += w * q
                gx += w * q * q * dx
                gy += w * q * q * dy
        pot[i] += F(ph)
        grad[i, 0] -= F(2.0 * fx)
        grad[i, 1] -= F(2.0 * fy)
        if len(held) > 0:
            held[i] += F(q2)
        if len(charge) > 0:
            pot_c[i] += F(pc)
            grad_c[i, 0] -= F(2.0 * gx)
            grad_c[i, 1] -= F(2.0 * gy)


@njit(**_ON)
def finish(is_far: b1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, renewed: d1, before: d1, total: d1, N: n, pot_0: x):
    part = np.zeros(_PARTS)
    scale = F(0.0) if len(charge) == 0 else F(renewed[0] / max(before[0], 1e-300) / N)
    for p in prange(_PARTS):
        s = 0.0
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            own = F(0.0) if is_far[i] else pot_0
            pot[i] -= own
            s += float(pot[i])
            if len(held) > 0:
                held[i] = max(held[i], F(0.0))                                            # the mesh part is a difference of large numbers
            if len(charge) > 0:
                pot_c[i] -= charge[i] * own
                for d in range(2):
                    grad[i, d] = scale * (charge[i] * grad[i, d] + grad_c[i, d])
        part[p] = s
    total[0] += part.sum()


# ---------------------------------------------------------------------------
# One step of the map
# ---------------------------------------------------------------------------

@njit(**_ON)
def balance(Y: f2, push: f2, near: f2, far: f2, order: f2, sums: d1, N: n):
    part = np.zeros((_PARTS, 7))
    for p in prange(_PARTS):
        a, b, c, d, e, x, y = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            u, v, rx, ry = float(Y[i, 0]), float(Y[i, 1]), float(push[i, 0]), float(push[i, 1])
            a += u * rx + v * ry
            b += u * float(near[i, 0]) + v * float(near[i, 1])
            if len(far) > 0:
                c += u * float(far[i, 0]) + v * float(far[i, 1])
            if len(order) > 0:
                d += rx * float(order[i, 0]) + ry * float(order[i, 1])
            e += rx * rx + ry * ry
            x += u
            y += v
        part[p, 0], part[p, 1], part[p, 2], part[p, 3], part[p, 4], part[p, 5], part[p, 6] = a, b, c, d, e, x, y
    for p in range(_PARTS):
        for t in range(7):
            sums[t] += part[p, t]


@njit(**_ON)
def step(Y: f2, vel: f2, gains: f2, push: f2, near: f2, near_mass: f1, far: f2, far_mass: f1, order: f2, slow: f2, N: n, w_near: x, w_far: x, w_order: x, w_slow: x, limit: x, lr: x, mom: x, grown: x, x0: x, y0: x):
    for i in prange(N):
        mass = w_near * near_mass[i]
        if len(far) > 0:
            mass += w_far * far_mass[i]
        calm = min(limit / mass, F(1.0))
        for d in range(2):
            g = push[i, d] + w_near * near[i, d]
            if len(far) > 0:
                g += w_far * far[i, d]
            if len(order) > 0:
                g += w_order * order[i, d]
            if len(slow) > 0:
                g += w_slow * slow[i, d]
            g *= calm
            v, gain = vel[i, d], gains[i, d]
            gain = gain + F(0.2) if g * v < F(0.0) else max(gain * F(0.8), F(0.01))
            v = mom * v - lr * gain * g
            gains[i, d], vel[i, d] = gain, grown * v
            Y[i, d] = grown * (Y[i, d] + v - (y0 if d else x0))


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

@njit(inline="always")
def _root_of(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(inline="always")
def _unite(parent, i, j):
    a, b = _root_of(parent, i), _root_of(parent, j)
    if a < b:
        parent[b] = a
    elif b < a:
        parent[a] = b


@njit(**_ON)
def join(Y: f2, nb: i2, parent: i1, N: n, k: n, reach2: x):
    """First the links inside each part of the rows, all parts at once; then the links between two parts, one after the other."""
    between = np.zeros(_PARTS, np.int64)
    across = np.empty((N, k), np.bool_)
    for p in prange(_PARTS):
        lo, hi = N * p // _PARTS, N * (p + 1) // _PARTS
        n = 0
        for i in range(lo, hi):
            for s in range(k):
                j = nb[i, s]
                dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
                short = dx * dx + dy * dy < reach2
                inside = lo <= j < hi
                across[i, s] = short and not inside
                n += short and not inside
                if short and inside:
                    _unite(parent, i, j)
        between[p] = n
    for p in range(_PARTS):
        if between[p]:
            for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
                for s in range(k):
                    if across[i, s]:
                        _unite(parent, i, nb[i, s])


@njit(**_ON)
def flatten(parent: i1, N: n):
    for i in prange(N):
        p = parent[i]
        while parent[p] != p:
            p = parent[p]
        parent[i] = p


@njit(inline="always")
def _longer(yx, yy, qx, qy, zx, zy, s2):
    ax, ay, bx, by = yx - zx, yy - zy, qx - zx, qy - zy
    return np.log((s2 + bx * bx + by * by) / (s2 + ax * ax + ay * ay))


@njit(**_ON)
def link_change(Y: f2, Q: f2, row: i1, piece: i1, nb: i2, w: h2, ptr: n1, rev: i1, rev_w: h1, to: i2, far_ptr: n1, far_rev: i1, far_level: u1, weight: f1, kept: f1, width2: f1, out: f1, n: n, k: n, m: n, s: n):
    for r in prange(n):
        i = row[r]
        own, yx, yy, qx, qy, e = piece[i], Y[i, 0], Y[i, 1], Q[r, 0], Q[r, 1], F(0.0)
        for t in range(k):
            j = nb[i, t]
            if piece[j] != own:
                e += _decode(w[i, t]) * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
        for p in range(ptr[i], ptr[i + 1]):
            j = rev[p]
            if piece[j] != own:
                e += _decode(rev_w[p]) * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
        if len(to) > 0:
            half = F(0.5) / F(s)
            for t in range(m + far_ptr[i + 1] - far_ptr[i]):
                p = far_ptr[i] + t - m
                l, j = (t // s, to[i, t]) if t < m else (far_level[p], far_rev[p])
                if piece[j] == own:
                    continue
                if weight[l] != F(0.0):
                    e += half * weight[l] * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
                if kept[l] != F(0.0):
                    e += half * kept[l] * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], width2[l])
        out[r] = e


@njit(**_ON)
def own_part(A: f2, B: f2, first: i1, last: i1, out: f1, n: n, s2: x):
    blocks = (n + 63) // 64
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for r in range(64 * block, min(64 * block + 64, n)):
            ax, ay, bx, by, s = A[r, 0], A[r, 1], B[r, 0], B[r, 1], F(0.0)
            Aq = A[first[r]:last[r]]
            for q in range(len(Aq)):
                ux, uy, vx, vy = ax - Aq[q, 0], ay - Aq[q, 1], bx - Aq[q, 0], by - Aq[q, 1]
                s += s2 / (s2 + ux * ux + uy * uy) - s2 / (s2 + vx * vx + vy * vy)
            out[r] = s - F(1.0)                                                           # without the row's part at its own old place


# ---------------------------------------------------------------------------
# Global order
# ---------------------------------------------------------------------------

@njit(inline="always")
def _members(member, Z, var, q):
    """Centre, variance and weight of the patches in the order of `member`."""
    n = len(member)
    x, y, v, w = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    for m in range(n):
        l = member[m]
        x[m], y[m], v[m], w[m] = Z[l, 0], Z[l, 1], var[l], q[l]
    return x, y, v, w


@njit(**_ON)
def patch_pull(Y: f2, Z: f2, var: f1, q: f1, code: u1, base: n1, comp_row: i1, first: i1, member: i1, decode: f2, fit: f2, weight: f1, out: f2, sums: f2, N: n, b2: x, root: x):
    r0 = np.sqrt(b2)
    a0 = np.sqrt(r0)
    zx, zy, zv, zq = _members(member, Z, var, q)
    for block in prange((N + 255) // 256):
        i0 = 256 * block
        n = min(256, N - i0)
        W = np.empty((8, 256), np.float32)                                                # one array, so that the compiler sees that its rows do not overlap
        t0 = 0
        while t0 < n:                                                                     # runs of rows of the same component
            c, t1 = comp_row[i0 + t0], t0 + 1
            while t1 < n and comp_row[i0 + t1] == c:
                t1 += 1
            run_ = t1 - t0
            for t in range(run_):
                W[0, t], W[1, t] = Y[i0 + t0 + t, 0], Y[i0 + t0 + t, 1]
            for g in range(2, 8):
                for t in range(run_):
                    W[g, t] = F(0.0)
            if c >= 0:
                lo, step, mean_T, slope, mean_a = decode[c, 0], decode[c, 1], fit[c, 0], fit[c, 1] / root, (fit[c, 2] + a0) * root - a0
                for m in range(first[c + 1] - first[c]):
                    f = first[c] + m
                    ux, uy, v, w = zx[f], zy[f], zv[f], zq[f]
                    at = base[block] + 256 * m + t0
                    byte = code[at:at + run_]
                    for t in range(run_):
                        dx, dy = W[0, t] - ux, W[1, t] - uy
                        e = max(dx * dx + dy * dy + v, F(0.0))
                        r = np.sqrt(e + b2)
                        sr = np.sqrt(r)
                        a = e / ((r + r0) * (sr + a0))
                        T = lo + step * F(byte[t])
                        g = F(-0.5) * w * (T - mean_T - slope * (a - mean_a)) / (sr * r)
                        W[2, t] += g * dx
                        W[3, t] += g * dy
                        W[4, t] += w * a
                        W[5, t] += w * a * a
                        W[6, t] += w * T
                        W[7, t] += w * T * a
            for t in range(run_):
                i = i0 + t0 + t
                for g in range(4):
                    sums[i, g] = W[4 + g, t]
                if c >= 0:
                    m_i = weight[i] / F(N)
                    out[i, 0] += m_i * W[2, t]
                    out[i, 1] += m_i * W[3, t]
            t0 = t1


@njit(**_ON)
def component_sums(sums: f2, comp_row: i1, total: d2, N: n, nc: n):
    part = np.zeros((_PARTS, nc, 4))
    for p in prange(_PARTS):
        s = part[p]
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            c = comp_row[i]
            if c >= 0:
                for t in range(4):
                    s[c, t] += float(sums[i, t])
    for p in range(_PARTS):
        total += part[p]


@njit(cache=True, error_model="numpy")
def regress(total: d2, n_row: d1, fit: f2, nc: n):
    for c in range(nc):
        a, aa, T, Ta = total[c, 0] / n_row[c], total[c, 1] / n_row[c], total[c, 2] / n_row[c], total[c, 3] / n_row[c]
        spread_ = aa - a * a
        slope = 0.0 if spread_ <= 1e-10 * max(aa, 1e-24) else (Ta - a * T) / max(spread_, 1e-30)
        fit[c, 0], fit[c, 1], fit[c, 2] = T, slope, a


@njit(**_ON)
def patch_change(A: f2, B: f2, row: i1, Z: f2, var: f1, q: f1, code: u1, base: n1, comp_row: i1, first: i1, member: i1, decode: f2, fit: f2, weight: f1, out: f1, n_row: n, b2: x, root: x):
    zx, zy, zv, zq = _members(member, Z, var, q)
    shift = np.sqrt(np.sqrt(b2))
    for r in prange(n_row):
        i = row[r]
        c = comp_row[i]
        if c < 0:
            continue
        at, lo, hi = base[i // 256] + i % 256, first[c], first[c + 1]
        x, y, v, w = zx[lo:hi], zy[lo:hi], zv[lo:hi], zq[lo:hi]
        low, step, slope, mean = decode[c, 0] - fit[c, 0], decode[c, 1], fit[c, 1] / root, (fit[c, 2] + shift) * root
        Ax, Ay, Bx, By, s = A[r, 0], A[r, 1], B[r, 0], B[r, 1], F(0.0)
        for m in range(len(x)):
            ax, ay, bx, by = Ax - x[m], Ay - y[m], Bx - x[m], By - y[m]
            a = np.sqrt(np.sqrt(max(ax * ax + ay * ay + v[m], F(0.0)) + b2))
            b = np.sqrt(np.sqrt(max(bx * bx + by * by + v[m], F(0.0)) + b2))
            T = low + step * F(code[at + 256 * m])
            s -= w[m] * (b - a) * (T - F(0.5) * slope * (a + b - F(2.0) * mean))
        out[r] += weight[i] * s


@njit(**_ON)
def _patch_sums(Y, idx, B, N, M, K, D):
    """Per patch: sums of w y, of w |y|^2 and of w over its rows."""
    part = np.zeros((_PARTS, M, D + 2))
    for p in prange(_PARTS):
        s = part[p]
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            y2 = 0.0
            for d in range(D):
                y2 += float(Y[i, d]) * float(Y[i, d])
            for t in range(K):
                w, l = float(B[i, t]), idx[i, t]
                for d in range(D):
                    s[l, d] += w * float(Y[i, d])
                s[l, D] += w * y2
                s[l, D + 1] += w
    total = np.zeros((M, D + 2))
    for p in range(_PARTS):
        total += part[p]
    return total


@njit(cache=True)
def bary_mom_smem(Y: f2, idx: n2, B: f2, mom: d2, N: n, M: n, K: n, D: n):
    mom += _patch_sums(Y, idx, B, N, M, K, D)


@njit(cache=True, fastmath=_FAST, error_model="numpy")
def bary_mom_fin(mom: d2, inv_mass: f1, Z: f2, v: f1, M: n, D: n, t_var: x, b2: x):
    for m in range(M):
        sw, z2 = mom[m, D + 1], 0.0
        im = 1.0 / sw if sw > 1e-12 else float(inv_mass[m])
        for d in range(D):
            z = mom[m, d] * im
            Z[m, d] = z
            z2 += z * z
        v[m] = max(mom[m, D] * im - z2, 0.0) * t_var + b2


@njit(cache=True)
def bary_reduce_smem(Y: f2, idx: n2, B: f2, Z: f2, N: n, M: n, K: n, D: n):
    total = _patch_sums(Y, idx, B, N, M, K, D)
    for m in range(M):
        for d in range(D):
            Z[m, d] += total[m, d]


@njit(cache=True)
def bary_reduce_nd(Y: f2, idx: n2, B: f2, Z: f2, N: n, K: n, D: n):
    total = _patch_sums(Y, idx, B, N, len(Z), K, D)
    for m in range(len(Z)):
        for d in range(D):
            Z[m, d] += total[m, d]


@njit(**_ON)
def bary_spread_nd(Z: f2, idx: n2, B: f2, out: f2, N: n, K: n, D: n, own: x, spread_: x):
    for i in prange(N):
        for d in range(D):
            s = F(0.0)
            for t in range(K):
                s += B[i, t] * Z[idx[i, t], d]
            out[i, d] = own * out[i, d] + spread_ * s


@njit(**_ON)
def patch_stats_2d(Z: f2, W: f2, B: f2, sums: d1, M: n):
    part = np.zeros((M, 3))
    for i in prange(M):
        s0, s1, s2 = 0.0, 0.0, 0.0
        for j in range(M):
            dx, dy = Z[i, 0] - Z[j, 0], Z[i, 1] - Z[j, 1]
            a = np.sqrt(np.sqrt(dx * dx + dy * dy + F(1e-6)) + F(1e-2))
            s0 += W[i, j] * a
            s1 += W[i, j] * a * a
            s2 += W[i, j] * a * B[i, j]
        part[i, 0], part[i, 1], part[i, 2] = s0, s1, s2
    for i in range(M):
        for t in range(3):
            sums[t] += part[i, t]


@njit(**_ON)
def patch_grad_2d(Z: f2, W: f2, B: f2, inv_m: f2, sums: d1, out: f2, M: n):
    mu = sums[0]
    sd = np.sqrt(max(sums[1] - mu * mu, 1e-12))
    slope, mean = F(sums[2] / sd / sd), F(mu)
    for i in prange(M):
        gx, gy = F(0.0), F(0.0)
        for j in range(M):
            dx, dy = Z[i, 0] - Z[j, 0], Z[i, 1] - Z[j, 1]
            r = np.sqrt(dx * dx + dy * dy + F(1e-6))
            a = np.sqrt(r + F(1e-2))
            w = -W[i, j] * (B[i, j] - slope * (a - mean)) / (a * (r + F(1e-2)))
            gx += w * dx
            gy += w * dy
        out[i, 0], out[i, 1] = gx * inv_m[i, 0], gy * inv_m[i, 0]
