"""Lossless storage for closed CUDA links, shared by forces and piece moves.

Before the solver, row ids are regular 32-bit tensors. Where a row id fits
in three bytes, store the low 16 bits with the 16-bit affinity, and the
high byte only for ids outside the signed 16-bit neighbourhood. A mask and
prefix sum per 32 slots locate these exceptions without a search. The far
links are unweighted and not local, so always keep all their address bits.
"""
from __future__ import annotations

import ctypes

from . import _arrays as xp

from ._kernel import flat
from ._opt_cuda import _launch_ex


_VIEWS = r"""
struct Edges {
    const int* slots;
    const unsigned short* weights;
    const uint2* page;
    const unsigned char* upper;
    __device__ __forceinline__ int id(long long p, int source) const {
        if (weights) return slots[p];
        int low = slots[p] & 65535;
        if (!page) return low;
        uint2 part = page[p/32];
        unsigned bit = 1u << (p%32);
        if (part.x & bit) return low | ((int)upper[part.y+__popc(part.x & (bit-1))] << 16);
        return source + (short)(low-source);
    }
    __device__ __forceinline__ float weight(long long p) const {
        float x = (weights ? (unsigned)weights[p] : ((unsigned)slots[p] >> 16)) * (1.f/65535.f);
        return x*x;
    }
};

struct Distant {
    const void* to;
    const unsigned char* high;
    const int* rev;
    const unsigned char* level;
    __device__ __forceinline__ int forward(long long p) const {
        if (level) return ((const int*)to)[p];
        return (int)((const unsigned short*)to)[p] | (high ? ((int)high[p] << 16) : 0);
    }
    __device__ __forceinline__ int source(long long p) const {
        return level ? rev[p] : rev[p] & 0xffffff;
    }
    __device__ __forceinline__ int scale(long long p) const {
        return level ? level[p] : (unsigned)rev[p] >> 24;
    }
};
"""

_TEAM = 16

_PACK = flat(_VIEWS + r"""
extern "C" __global__ void exceptions(const int* ids, const long long* ptr, uint2* page, int n, int k, long long count) {
    long long p = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    int row = (int)(p/k);
    if (ptr && p<count) {
        int a=0, b=n;
        while (a<b) {
            int mid = a+(b-a)/2;
            if (ptr[mid+1] <= p) a=mid+1; else b=mid;
        }
        row=a;
    }
    int delta = p<count ? ids[p]-row : 0;
    unsigned mask = __ballot_sync(0xffffffffu, (int)(short)delta != delta);
    if (p<count && !(p%32)) page[p/32] = make_uint2(mask, __popc(mask));
}

extern "C" __global__ void encode(int* ids, const unsigned short* weights, const uint2* page,
                                  unsigned char* upper, long long count) {
    long long p = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=count) return;
    unsigned j = (unsigned)ids[p];
    if (page) {
        uint2 part = page[p/32];
        unsigned bit = 1u << (p%32);
        if (part.x & bit) upper[part.y+__popc(part.x & (bit-1))] = j >> 16;
    }
    ids[p] = (int)(((unsigned)weights[p] << 16) | (j & 65535u));
}

extern "C" __global__ void select_rows(const int* slots, const unsigned short* weights,
        const uint2* page, const unsigned char* upper, const int* row,
        const long long* slot, int* target, int n, int k) {
    long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    Edges edge = {slots,weights,page,upper};
    target[i] = edge.id((long long)row[i]*k + slot[i], row[i]);
}

extern "C" __global__ void extract_columns(const int* slots, const unsigned short* weights,
        const uint2* page, const unsigned char* upper, const int* columns,
        int* selected, int n, int k, int m) {
    long long at = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (at >= (long long)n*m) return;
    int i = (int)(at/m);
    Edges edge = {slots,weights,page,upper};
    selected[at] = edge.id((long long)i*k+columns[at%m], i);
}

// The mean of a force over a row and the rows nearest to it, the first of
// its edges. Of its own force the row keeps the part own[0], and more the
// less it is one of them. x, y, s: sums of the differences and of their
// squares; d2: how far its force is from the mean of theirs; usual: how far
// that of one of them would be, from their variance.
extern "C" __global__ void among(const float2* force, const int* slots, const unsigned short* weights,
        const uint2* page, const unsigned char* upper, const float* own, float2* out,
        int n, int k, int near, int begin) {
    long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    int row = (int)i+begin;
    Edges edge = {slots,weights,page,upper};
    float2 f = force[row];
    float x = 0.f, y = 0.f, s = 0.f;
    for (int j=0; j<near; ++j) {
        float2 g = force[edge.id(i*k+j, row)];
        float u = g.x-f.x, v = g.y-f.y;
        x += u; y += v; s += u*u+v*v;
    }
    float d2 = (x/near)*(x/near)+(y/near)*(y/near);
    float usual = near > 1 ? fmaxf(s/near-d2, 0.f)*(near+1)/(near-1) : 0.f;
    float part = (1.f-own[0])*(d2 > usual ? usual/d2 : 1.f)/(near+1);
    out[row] = make_float2(f.x+part*x, f.y+part*y);
}

// Sum each positive row independently; differencing two prefixes can lose
// small weights and changes with the parallel prefix reduction order.
extern "C" __global__ void row_mass(const int* slots, const unsigned short* weights,
        const uint2* page, const unsigned char* upper, const long long* ptr, const int* rev,
        const unsigned short* rev_w, const uint2* rev_page, const unsigned char* rev_upper,
        float* mass, int n, int k) {
    long long i = (long long)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (i >= n) return;
    int lane = threadIdx.x%32;
    Edges f = {slots,weights,page,upper}, r = {rev,rev_w,rev_page,rev_upper};
    double sum = 0.;
    for (int t=lane; t<k; t+=32) sum += f.weight(i*k+t);
    for (long long p=ptr[i]+lane; p<ptr[i+1]; p+=32) sum += r.weight(p);
    #pragma unroll
    for (int d=16; d; d/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,d);
    if (!lane) mass[i]=(float)(sum/n);
}

// Half a warp per row: one lane for each strip of outgoing or
// incoming edges. Read the low id and the weight together, then
// fetch the high bits only on the pages where they are present.
constexpr int TEAM = ATTR_LANES;
template<bool Packed, bool Wide> __device__ __forceinline__ void pull(
        const float2* __restrict__ Y, const unsigned* __restrict__ slots,
        const unsigned short* __restrict__ weights, const uint2* __restrict__ page,
        const unsigned char* __restrict__ upper, long long start, long long stop,
        int i, float2 y, float& fx, float& fy) {
    #pragma unroll 2
    for (long long p=start+threadIdx.x%TEAM; p<stop; p+=TEAM) {
        unsigned z=slots[p];
        int j=(int)z;
        if (Packed) {
            j=z & 65535;
            if (Wide) {
                uint2 part=page[p/32];
                unsigned bit=1u << (p%32);
                j=part.x & bit ? j | ((int)upper[part.y+__popc(part.x & (bit-1))] << 16) : i+(short)(j-i);
            }
        }
        float2 other=Y[j];
        float u=(Packed ? z>>16 : (unsigned)weights[p])*(1.f/65535.f);
        float dx=y.x-other.x, dy=y.y-other.y, a=u*u/(1.f+(dx*dx+dy*dy)*FLAT);
        fx+=a*dx; fy+=a*dy;
    }
}
extern "C" __global__ void attract(const float2* Y,
        const unsigned* slots, const unsigned short* weights, const uint2* page, const unsigned char* upper,
        const long long* ptr, const unsigned* rev, const unsigned short* rev_w, const uint2* rev_page, const unsigned char* rev_upper,
        float2* out, int n, int k, float scale, int begin) {
    int lane=threadIdx.x%TEAM;
    long long i=((long long)blockIdx.x*blockDim.x+threadIdx.x)/TEAM;
    unsigned mask=__ballot_sync(0xffffffffu, i<n);
    if (i>=n) return;
    long long row=i+begin;
    float2 y=Y[row];
    float fx=0.f, fy=0.f;
    long long base=ptr[begin], a=ptr[row]-base, b=ptr[row+1]-base;
    #define BOTH(P,W) pull<P,W>(Y,slots,weights,page,upper,i*k,(i+1)*k,(int)row,y,fx,fy); \
                      pull<P,W>(Y,rev,rev_w,rev_page,rev_upper,a,b,(int)row,y,fx,fy)
    if (weights) { BOTH(false,false); }
    else if (page) { BOTH(true,true); }
    else { BOTH(true,false); }
    #undef BOTH
    #pragma unroll
    for (int d=TEAM/2; d; d/=2) {
        fx+=__shfl_xor_sync(mask,fx,d,TEAM);
        fy+=__shfl_xor_sync(mask,fy,d,TEAM);
    }
    if (!lane) out[row]=make_float2(fx*scale,fy*scale);
}
""".replace("ATTR_LANES", str(_TEAM)))


def _run(name, arrays, shape, n):
    if n and not _launch_ex(_PACK, name, arrays, shape, (n+255)//256, 256, fast_math=True):
        raise RuntimeError("CUDA kernel launch failed")


def _encode(ids, weights, ptr, n, k):
    count = int(ids.numel())
    page = upper = None
    if n > 1 << 16 and count:
        page = xp.empty(((count + 31) // 32, 2), device=ids.device, dtype=xp.int32)
        _run(b"exceptions", (ids, ptr, page), (n, k, ctypes.c_int64(count)), count)
        end = page[:, 1].cumsum(0)
        total_upper = int(end[-1])
        if total_upper >= 1 << 32:
            return None
        upper = xp.empty(total_upper, dtype=xp.uint8, device=ids.device)
        page[:, 1] = (end - page[:, 1]).to(xp.int32)
    _run(b"encode", (ids, weights, page, upper), (ctypes.c_int64(count),), count)
    return page, upper


def compress(graph):
    if getattr(graph, '_held', None) is None and getattr(graph, 'w', None) is not None and hasattr(graph, 'held'):
        graph._held = graph.held()
    """Consume the graph's index buffers in place after their last ordinary use."""
    if hasattr(graph, "blocks") or graph.N > 1 << 24 or graph.N * graph.k >= 1 << 32:
        return
    out_enc = _encode(graph.idx, graph.w, None, graph.N, graph.k)
    if out_enc is not None:
        graph._out = out_enc
        graph.w = None
    in_enc = _encode(graph.rev, graph.rev_w, graph.ptr, graph.N, graph.k)
    if in_enc is not None:
        graph._in = in_enc
        graph.rev_w = None


def outgoing(graph):
    return (graph.idx, graph.w, *graph._out)


def edges(graph):
    return (*outgoing(graph), graph.ptr, graph.rev, graph.rev_w, *graph._in)


def select(graph, row, slot):
    target = xp.empty_like(row)
    _run(b"select_rows", (*outgoing(graph), row, slot, target), (len(row), graph.k), len(row))
    return target


def rank_columns(graph, columns):
    """Read the required original ranks only after the optimization.

    The graph has already been compacted. Decode straight from its
    outgoing slots without retaining another table during the solve.
    """
    result = graph.idx.new_empty(graph.N, len(columns))
    which = graph.idx.new_tensor(columns)
    _run(b"extract_columns", (*outgoing(graph), which, result),
         (graph.N, graph.k, len(columns)), result.numel())
    return result


def attract(graph, Y, out):
    def pull(begin, count, arrays):
        _run(b"attract", (Y, *arrays, out), (count, graph.k, 4.0/graph.N, begin), count*_TEAM)
    if hasattr(graph, "blocks"):
        def apply(begin, count, buffers):
            i, w, r, v = buffers
            pull(begin, count, (i, w, None, None, graph.ptr, r, v, None, None))
        graph.blocks.each(apply)
    else:
        pull(0, graph.N, edges(graph))
    return out


def among(graph, force, own, out):
    def mean(begin, count, arrays):
        _run(b"among", (force, *arrays, own, out), (count, graph.k, graph.near, begin), count)
    if hasattr(graph, "blocks"):
        graph.blocks.each(lambda begin, count, buffers: mean(begin, count, (buffers[0], buffers[1], None, None)))
    else:
        mean(0, graph.N, outgoing(graph))
    return out


def row_mass(graph):
    out = xp.empty((graph.N,), device=graph.idx.device, dtype=xp.float32)
    _run(b"row_mass", (*edges(graph), out), (graph.N, graph.k), graph.N*32)
    return out
