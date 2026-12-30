"""Scan inverted lists without materializing a query-by-database matrix.

The inner tile is generic vector IR, not a platform ISA. LLVM selects
registers and instructions for the running CPU as it does for the other
Numba kernels. The lanes are candidates, never features of one dot
product, so reductions run in the same order at every thread count.
"""
from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import prange, types
from ._numba_cache import njit
from numba.core import cgutils
from numba.extending import intrinsic

from . import _arrays as xp
from ._cpu import _compute


F = np.float32
# A row covers two 512-bit packets. A 32-bit word records all offers.
_R, _C = 8, 32


@njit(cache=True, nogil=True)
def _by_list(table, n):
    """Stable counting transpose. Every query is listed once per probe."""
    count = np.zeros(n, np.int64)
    for i in range(len(table)):
        for j in range(table.shape[1]):
            count[table[i, j]] += 1
    at = count.cumsum() - count
    row = np.empty(table.size, np.int32)
    for i in range(len(table)):
        for j in range(table.shape[1]):
            c = table[i, j]
            row[at[c]] = i
            at[c] += 1
    return row, count


def by_list(table, n):
    rows, count = _by_list(table.numpy(), n)
    return xp.from_numpy(rows), count.tolist()


@intrinsic
def _tile(typing_context, x, norms, bank, first_row, tile_index, limit, score, flags):
    """Advance eight by thirty-two dot products in registers, then test them.

    The arrays are packed and padded by ``merge``. Each bank tile holds
    D rows of 32 feature values, then one row of squared norms. A lane
    outside the last tile has infinite norm and never wins. Score and
    flag storage is private to a worker.
    """
    for a in (x, norms, bank, limit, score):
        if a.dtype != types.float32 or a.layout != "C":
            raise TypeError("The product tile needs dense float32 arrays")
    if flags.dtype != types.uint32 or flags.layout != "C":
        raise TypeError("The offer mask needs dense uint32 storage")
    sig = types.void(x, norms, bank, first_row, tile_index, limit, score, flags)

    def emit(context, builder, signature, args):
        def array(k):
            return context.make_array(signature.args[k])(context, builder, args[k])

        a, a2, b, cutoff, dist, active = (array(k) for k in (0, 1, 2, 5, 6, 7))
        i, p = args[3:5]
        width = cgutils.unpack_tuple(builder, a.shape, 2)[1]
        word = ir.IntType(32)
        lanes = ir.VectorType(ir.FloatType(), 16)

        def integer(n):
            return ir.Constant(width.type, n)

        def ptr(buf, index):
            return builder.gep(buf.data, [index])

        def packed(buf, index):
            return builder.bitcast(ptr(buf, index), lanes.as_pointer())

        def splat(value):
            zero = ir.Constant(lanes, None)
            mask = ir.Constant(ir.VectorType(word, 16), None)
            return builder.shuffle_vector(builder.insert_element(zero, value, ir.Constant(word, 0)), zero, mask)

        def packet(offset, half):
            return builder.load(packed(b, builder.add(offset, integer(16 * half))), align=4)

        rows = [builder.add(i, integer(r)) for r in range(_R)]
        xoff = [builder.mul(row, width) for row in rows]
        norms = [splat(builder.load(ptr(a2, row))) for row in rows]
        boff = builder.mul(p, builder.mul(builder.add(width, integer(1)), integer(_C)))
        # Permit a fused multiply-add, but no reassociation of features.
        fma = ("contract",)
        start = builder.block
        inner = builder.append_basic_block("product")
        done = builder.append_basic_block("scores")
        builder.branch(inner)
        builder.position_at_end(inner)
        k = builder.phi(width.type)
        k.add_incoming(integer(0), start)
        acc = [[builder.phi(lanes) for _ in range(2)] for _ in rows]
        for row in acc:
            for v in row:
                v.add_incoming(ir.Constant(lanes, None), start)
        base = builder.add(boff, builder.mul(k, integer(_C)))
        v = [packet(base, j) for j in range(2)]
        sums = []
        for r in range(_R):
            u = splat(builder.load(ptr(a, builder.add(xoff[r], k))))
            row = []
            for j in range(2):
                z = builder.fadd(acc[r][j], builder.fmul(u, v[j], flags=fma), flags=fma)
                acc[r][j].add_incoming(z, inner)
                row.append(z)
            sums.append(row)
        next_k = builder.add(k, integer(1))
        k.add_incoming(next_k, inner)
        builder.cbranch(builder.icmp_signed("<", next_k, width), inner, done)
        builder.position_at_end(done)
        base = builder.add(boff, builder.mul(width, integer(_C)))
        c2 = [packet(base, j) for j in range(2)]
        two = ir.Constant(lanes, [2.0] * 16)
        for r in range(_R):
            bound = splat(builder.load(ptr(cutoff, integer(r))))
            mask = ir.Constant(word, 0)
            for j in range(2):
                value = builder.fsub(builder.fadd(norms[r], c2[j]), builder.fmul(two, sums[r][j], flags=fma), flags=fma)
                comp = builder.fcmp_ordered("<", value, bound)
                bits = builder.zext(builder.bitcast(comp, ir.IntType(16)), word)
                mask = builder.or_(mask, builder.shl(bits, ir.Constant(word, 16 * j)))
                builder.store(value, packed(dist, integer(r * _C + 16 * j)), align=4)
            builder.store(mask, ptr(active, integer(r)))
        return context.get_dummy_value()

    return sig, emit


@intrinsic
def _lowbit(typing_context, word):
    """Index of the first offered lane; the caller has a nonempty mask."""
    def emit(context, builder, signature, args):
        bit = builder.cttz(args[0], ir.Constant(ir.IntType(1), 1))
        return context.cast(builder, bit, word, types.intp)

    return types.intp(word), emit


@njit(inline="always")
def _accept(scores, mask, q, first, D, I):
    k = len(D)
    edge = D[-1]
    while mask:
        j = _lowbit(mask)
        mask &= mask - 1
        p, val = first + j, max(scores[j], F(0.0))
        if q == p or val >= edge:
            continue
        # A repeated list offers the same point at the same score.
        t = k - 1
        while t > 0 and (val < D[t - 1] or (val == D[t - 1] and p < I[t - 1])):
            t -= 1
        if t and I[t - 1] == p:
            continue
        for r in range(k - 1, t, -1):
            D[r], I[r] = D[r - 1], I[r - 1]
        D[t], I[t] = val, p
        edge = D[-1]


@njit(nogil=True, cache=True, parallel=True, fastmath={"contract"})
def _scan(x, x2, ids, bank, first, D, I, n):
    for block in prange((n + _R - 1) // _R):
        i = _R * np.int64(block)
        active = min(_R, n - i)
        scores, edge = np.empty((_R, _C), F), np.empty(_R, F)
        mask = np.empty(_R, np.uint32)
        for r in range(_R):
            edge[r] = D[ids[i + min(r, active - 1)], -1]
        for p in range(len(bank)):
            _tile(x, x2, bank, i, p, edge, scores, mask)
            for r in range(active):
                if mask[r]:
                    q = ids[i + r]
                    _accept(scores[r], np.int64(mask[r]), q, first + p * _C, D[q], I[q])
                    edge[r] = D[q, -1]


def merge(x, query, candidates, first, distances, indices):
    n, dim = candidates.shape
    m, padded = len(x), (len(x) + _R - 1) // _R * _R
    if not n or not m:
        return
    if dim < 1 or x.shape[1] != dim or len(query) != m:
        raise ValueError("Expected a nonempty feature axis and one id per query")
    a, x2 = x.contiguous().numpy(), x.square().sum(1).numpy()
    if m != padded:
        a = np.pad(a, ((0, padded - m), (0, 0)))
        x2 = np.pad(x2, (0, padded - m))
    bank = np.zeros(((n + _C - 1) // _C, dim + 1, _C), F)
    dest = bank.transpose(0, 2, 1)
    dest[:n // _C, :, :dim] = candidates[:n - n % _C].numpy().reshape(n // _C, _C, dim)
    if n % _C:
        dest[-1, :n % _C, :dim] = candidates[-(n % _C):].numpy()
    b2 = np.full(len(bank) * _C, np.inf, F)
    b2[:n] = candidates.square().sum(1).numpy()
    bank[:, dim] = b2.reshape(-1, _C)
    _compute(_scan, a, x2, query.numpy(), bank, int(first), distances.numpy(), indices.numpy(), m)
