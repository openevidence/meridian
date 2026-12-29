"""The push between all pairs of a 2-D map, resolved at every map size: K = (1 + d^2 / a)^-a, a = 3 / 2 (see `_kernel`).

Rows i and j push each other with u_i u_j K_ij. The weights u balance the map: the rows of every patch are pushed as much as their neighbours hold them (see `PatchBalance`).

A Fourier mesh carries the open part of K, direct pairs the rest: within the range of the direct pairs the open part is the Taylor polynomial of K at its edge, so that five derivatives agree there. On
CUDA two grids are used, with 8th-order Padé centred differentiation, warp-segmented spline deposit and a single Parseval pass for all wide scales; on the CPU one grid with cubic splines, or all pairs.
Rows outside the mesh are summed pair by pair.
"""
from __future__ import annotations

import math
import struct

from . import _arrays as xp

from ._kernel import A, flat, smooth
from ._opt_cuda import _launch_ex

_CUT_CPU = 4.0       # range of CPU direct pairs, in mesh spacings
_CUT = 6.0           # range of CUDA direct pairs, in mesh spacings
_RESOLVED = math.sqrt(A) / _CUT      # widest spacing at which the CUDA mesh needs no direct pairs
_H_RESOLVED = 0.3
_MARGIN = 0.14
_MAX_MESH = 4096
_MIN_MESH = 8
_MAX_PAIRS = 8192
_PARTS = int(_CUT)
_LANES = 4
_SIZES = {
    "cuda": (1024, 2048, _MAX_MESH),
    "cpu": tuple(sorted(f * 2**a for a in range(4, 13) for f in (1, 3, 5) if 64 <= f * 2**a <= _MAX_MESH)),
}
_POINT = {"cuda": 2.0, "cpu": 0.5}
_START = {"cuda": 3e7, "cpu": 5e5}

# Exact comparisons and rounded arithmetic. Keep these out of the fast
# math unit: a denormal coordinate or a rounded boundary must stay put.
_BOUNDARY = r"""
__device__ __forceinline__ unsigned rank_of(float x) {
    unsigned b=__float_as_uint(x);
    return (int)b<0 ? ~b : (b^0x80000000u);
}
extern "C" __global__ void extent(const float2* y, const double* bounds,
        unsigned char* outside, unsigned* totals, int n) {
    unsigned x0=0,y0=0,x1=0,y1=0,far=0,bad=0;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        float2 p=y[i];
        bad|=!isfinite(p.x)||!isfinite(p.y);
        unsigned x=rank_of(p.x), z=rank_of(p.y);
        x0=max(x0,~x);y0=max(y0,~z);x1=max(x1,x);y1=max(y1,z);
        if(bounds) {
            bool f=p.x<bounds[0]||p.y<bounds[1]||p.x>bounds[2]||p.y>bounds[3];
            outside[i]=f;
            far+=f;
        }
    }
    #pragma unroll
    for(int d=16;d>0;d/=2){
        x0=max(x0,__shfl_down_sync(0xffffffffu,x0,d));
        y0=max(y0,__shfl_down_sync(0xffffffffu,y0,d));
        x1=max(x1,__shfl_down_sync(0xffffffffu,x1,d));
        y1=max(y1,__shfl_down_sync(0xffffffffu,y1,d));
        bad|=__shfl_down_sync(0xffffffffu,bad,d);
        far+=__shfl_down_sync(0xffffffffu,far,d);
    }
    if(!(threadIdx.x%32)){
        atomicMax(totals,x0);atomicMax(totals+1,y0);
        atomicMax(totals+2,x1);atomicMax(totals+3,y1);
        if(far)atomicAdd(totals+4,far);
        if(bad)atomicExch(totals+5,1u);
    }
}

// The weight of all rows on the mesh.
extern "C" __global__ void weigh(const unsigned char* out, const float* weight, double* sum, int n) {
    __shared__ double part[256];
    const int t = threadIdx.x;
    const long long i = (long long)blockIdx.x * 256 + t;
    part[t] = i < n && !out[i] ? (weight ? (double)weight[i] : 1.) : 0.;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) { if (t < w) part[t] += part[t + w]; __syncthreads(); }
    if (!t) atomicAdd(sum, part[0]);
}
// The field is complete but for the row itself. The potential of a lone row can be less than what a Fourier plane rounds: it is never less than what all rows on the
// mesh give from the far corner of its window. load: the push that a row takes part in, its weight times its potential.
extern "C" __global__ void local_fields(const unsigned char* out, float* pot, float* held, const float* weight, float* load,
        const double* sum, const float* box, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (held) held[i] = fmaxf(held[i] - (out[i] ? 0.f : box[9]), 0.f);
    const float w = weight ? weight[i] : 1.f;
    if (!out[i]) pot[i] = fmaxf(pot[i] - w * box[8], (float)((*sum - w) * box[10]));
    load[i] = w * pot[i];
}
extern "C" __global__ void share_force(float2* grad, const float* weight, const double* total, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = (weight ? weight[i] : 1.f) * (float)(2. / *total);
    grad[i].x *= f; grad[i].y *= f;
}
"""


def _extent(y, limits):
    """The extrema and which rows have left the box, in a single traversal."""
    n = len(y)
    if y.shape != (n, 2) or y.dtype != xp.float32 or not y.is_contiguous():
        raise ValueError("Expected a contiguous float32 map with two columns")
    mask = None if limits is None else xp.empty(n, device=y.device, dtype=xp.bool)
    data = xp.zeros(6, device=y.device, dtype=xp.int32)
    # Balance the sequential work in a lane with the final atomic reduction.
    blocks = min((n + 255) // 256, math.isqrt(n) + 1)
    if not _launch_ex(_BOUNDARY, b"extent", (y, limits, mask, data), (n,), blocks, 256):
        raise RuntimeError("CUDA kernel launch failed")
    a, b, c, d, far, bad = data.tolist()
    if bad:
        raise FloatingPointError("The map contains non-finite coordinates")

    def bits(k):
        return k & 0x7fffffff if k < 0 else k ^ 0xffffffff

    ext = struct.unpack("4f", struct.pack("4I", bits(~a), bits(~b), bits(c), bits(d)))
    return ext, mask, far


_SRC = flat(r"""
// Subtract a common float32 origin first. This keeps a narrow cloud at
// a large offset from losing all of its low-order cell coordinates.
__device__ __forceinline__ float local(float x, const float* box, int axis) {
    return (x - box[axis + 3]) - box[axis];
}
// K = s^-3/2 (x) and the share 1 / s of it that is held (y), s = 1 + d^2 / a.
__device__ __forceinline__ float2 cauchy(float s) {
    const float r = rsqrtf(s), q = r*r;
    return make_float2(r*q, q);
}
// The Taylor polynomials of s^-3/2 and s^-5/2 at T, over their values there, w = 1 - s / T. The second is the derivative of the first, not a difference of two numbers
// of order one at the centre of a very wide map.
__device__ __forceinline__ float taylor1(float w) { return 1.f+w*(1.5f+w*(1.875f+w*(2.1875f+w*(2.4609375f+w*2.70703125f)))); }
__device__ __forceinline__ float taylor2(float w) { return 1.f+w*(2.5f+w*(4.375f+w*(6.5625f+w*9.0234375f))); }
// The open part at one resolution, inv = 1 / T: of K (1), and of the rows held (2).
template<int Order> __device__ __forceinline__ float smooth(float s, float inv) {
    const float w = 1.f - s*inv;
    const bool beyond = w <= 0.f;
    const float2 k = cauchy(beyond ? s : 1.f/inv);
    if (Order==1) return beyond ? k.x : k.x*taylor1(w);
    return k.x*k.y*(beyond ? 1.f : taylor2(w));
}
template<int K> __device__ __forceinline__ float band(float s, float inv, float coarse) {
    return smooth<K>(s,inv) - (coarse ? smooth<K>(s,coarse) : 0.f);
}
extern "C" __global__ void radial(float* dst, const float* box, int n, int k) {
    float h2=box[5], inv=box[6], coarse=box[7];
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=(long long)n*n) return;
    int x=p/n,y=p%n;
    float a=min(x,n-x), b=min(y,n-y);
    float s=1.f+h2*(a*a+b*b);
    dst[p] = k==1 ? band<1>(s,inv,coarse) : band<2>(s,inv,coarse);
}
extern "C" __global__ void spectrum(const float2* freq,const float* weight, float* out,int n) {
    int w=n;
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p<(long long)n*(n/2+1))out[p]=freq[p].x*weight[p/w]*weight[p%w];
}
extern "C" __global__ void condition(float2* freq, const float* kernel, const float* q, int n) {
    int w=n;
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p<(long long)n*(n/2+1)) {
        float v=kernel[p];
        if(q)v*=q[p/w]*q[p%w];
        float2 z=freq[p];freq[p]=make_float2(z.x*v,z.y*v);
    }
}
__device__ __forceinline__ void spline(const float f, float* w) {
    const float f2 = f * f, f3 = f2 * f;
    w[0] = (1.f - 3.f * f + 3.f * f2 - f3) * (1.f / 6.f);
    w[1] = (4.f - 6.f * f2 + 3.f * f3) * (1.f / 6.f);
    w[2] = (1.f + 3.f * f + 3.f * f2 - 3.f * f3) * (1.f / 6.f);
    w[3] = f3 * (1.f / 6.f);
}
// is_far marks the rows left out of the mesh; the box is chosen so that all others lie at least two spacings inside it.
// weight may be null: then every row counts 1.
extern "C" __global__ void spread(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ weight, float* __restrict__ rho, const int N, const int stride) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || is_far[i]) return;
    const float ih = 1.f / box[2], u = local(Y[i].x,box,0) * ih, v = local(Y[i].y,box,1) * ih, c = weight ? weight[i] : 1.f;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4];
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        float* row = rho + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) atomicAdd(&row[b], c * wx[a] * wy[b]);
    }
}
// The same sorted cell strips serve short-range forces and the
// mesh. Fold consecutive particles at the same lattice origin into
// one atomic update per spline site. A run need not fit in one warp.
extern "C" __global__ void deposit(const float2* S, const float* box, const float* weight,
        const int* stop, float* rho, int stride) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned all = 0xffffffffu;
    int lane=threadIdx.x%32;
    bool ok=i<stop[0];
    float ih=1.f/box[2];
    float2 y=ok ? S[i] : make_float2(box[3],box[4]);
    float u=local(y.x,box,0)*ih, v=local(y.y,box,1)*ih;
    int x=(int)u, b=(int)v;
    float wx[4], wy[4];
    spline(u-x,wx); spline(v-b,wy);
    float c=weight && ok ? weight[i] : 1.f;
    long long at=ok ? (long long)(x-1)*stride+(b-1) : -1;
    long long next=__shfl_down_sync(all,at,1);
    unsigned tails=__ballot_sync(all,at!=next || lane==31);
    int last=__ffs(tails&(all<<lane))-1;
    bool head=lane==0 || (tails&(1u<<((lane+31)%32)));
    #pragma unroll
    for(int a=0; a<4; ++a) {
        #pragma unroll
        for(int j=0; j<4; ++j) {
            float z=c*wx[a]*wy[j];
            #pragma unroll
            for(int s=1; s<32; s*=2) {
                float other=__shfl_down_sync(all,z,s);
                if (last>=lane+s) z+=other;
            }
            if(ok && head) atomicAdd(rho+at+(long long)a*stride+j,z);
        }
    }
}

__device__ __forceinline__ void comp(float f, float* w, float* d) {
    // Eighth-order centered difference. The denominator Q is inverted
    // once in frequency space. Even taps recover the scalar at the same
    // sites, odd taps its first derivative, so a particle never pushes itself.
    const float cov[5]={18.f/35.f,8.f/35.f,1.f/70.f,8.f/21.f,5.f/84.f};
    float base[4]; spline(f,base);
    #pragma unroll
    for (int j=0;j<8;++j) { w[j]=0.f;d[j]=0.f; }
    #pragma unroll
    for(int a=0;a<4;++a) {
        int x=a+2;
        w[x]+=base[a]*cov[0];
        #pragma unroll
        for(int t=1;t<=2;++t) {
            float p=base[a]*cov[t],q=base[a]*cov[2+t];
            w[x-t]+=p;w[x+t]+=p;d[x-t]-=q;d[x+t]+=q;
        }
    }
}
extern "C" __global__ void compact(const float2* Y,const unsigned char* out,const float* box,const float* phi,
        float2* grad,float* pot,int n,int stride,int add){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(out[i]){pot[i]=0.f;grad[i]=make_float2(0.,0.);return;}
    float ih=1.f/box[2],u=local(Y[i].x,box,0)*ih,v=local(Y[i].y,box,1)*ih;
    float wx[8],wy[8],dx[8],dy[8],p=0.f,g=0.f,h=0.f;
    int x=(int)u,y=(int)v;
    comp(u-x,wx,dx);comp(v-y,wy,dy);
    #pragma unroll
    for(int a=0;a<8;++a){
        int row=x+a-3;if(row<0)row+=stride;if(row>=stride)row-=stride;
        const float* l=phi+(long long)row*stride;
        float ps=0.f,ds=0.f;
        #pragma unroll
        for(int b=0;b<8;++b){
            int col=y+b-3;if(col<0)col+=stride;if(col>=stride)col-=stride;
            float z=l[col];ps+=z*wy[b];ds+=z*dy[b];
        }
        p+=wx[a]*ps;g+=dx[a]*ps;h+=wx[a]*ds;
    }
    float2 a=add?grad[i]:make_float2(0.f,0.f);
    grad[i]=make_float2(a.x+g*ih,a.y+h*ih);pot[i]=(add?pot[i]:0.f)+p;
}
extern "C" __global__ void gather_value(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ phi, float* __restrict__ out, const int N, const int stride, int add) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (is_far[i]) { out[i] = 0.f; return; }
    const float ih = 1.f / box[2], u = local(Y[i].x,box,0) * ih, v = local(Y[i].y,box,1) * ih;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4], p = 0.f;
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        const float* row = phi + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) p += wx[a] * wy[b] * row[b];
    }
    out[i] = (add ? out[i] : 0.f) + p;
}
__device__ __forceinline__ int cell_of(const float y, const float inv, const int nc) { return min(max((int)(y * inv), 0), nc - 1); }
extern "C" __global__ void count_cells(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, int* __restrict__ count, int* __restrict__ slot, int* __restrict__ cell, const int N, const int nc, const float cut) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float inv = 1.f / (cut * box[2]);
    const int c = is_far[i] ? nc * nc : cell_of(local(Y[i].x,box,0), inv, nc) * nc + cell_of(local(Y[i].y,box,1), inv, nc);      // the last cell collects the far rows
    cell[i] = c; slot[i] = atomicAdd(&count[c], 1);
}
extern "C" __global__ void sort_cells(const float2* __restrict__ Y, const int* __restrict__ cell,
        const int* __restrict__ slot, const int* __restrict__ end, const float* __restrict__ weight,
        float2* __restrict__ S, int* __restrict__ row, float* __restrict__ sorted_weight, int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int c = cell[i], p = (c ? end[c - 1] : 0) + slot[i];
    S[p] = Y[i]; row[p] = (int)i;
    if (weight) sorted_weight[p] = weight[i];
}

// Match each bin to one lattice square so that spread contributions
// at identical addresses can be combined before updating memory.
// Keep only subcells intersecting the disk, subject to the same 3x3
// stencil; the actual distance test below is still strict and unchanged.
constexpr int PARTS = SUBDIVISIONS;
struct Disk {
    float u, v, guard, radius;
    int size, begin, limit, left, right;
    __device__ __forceinline__ Disk(float2 p, const float* box, float inv, int nc) {
        size = nc*PARTS;
        u = local(p.x,box,0)*inv*PARTS;
        v = local(p.y,box,1)*inv*PARTS;
        int cx = min(max((int)(u/PARTS),0),nc-1), cy = min(max((int)(v/PARTS),0),nc-1);
        // Inflate the bounding box, not the interaction. 16 eps times
        // the grid diameter covers both points' rounded shifts and
        // division, the fast reciprocal, the cutoff and residual squares.
        guard = 16.f*0x1p-23f*(size + 1);
        // s=1+r^2/a rather than r^2/a: the direct support is no larger
        // than the cell width. The guard affects work only.
        radius = PARTS*__fsqrt_rn(fmaxf(0.f,(1.f+8.f*0x1p-23f)-TAIL*inv*inv))+guard;
        begin = max((int)(u-radius),max(0,(cx-1)*PARTS));
        limit = min((int)(u+radius)+1,min(size,(cx+2)*PARTS));
        left = max(0,(cy-1)*PARTS);
        right = min(size,(cy+2)*PARTS);
    }
    __device__ __forceinline__ int2 strip(int x, const int* end) const {
        float dx = fmaxf(0.f, fabsf((float)x+.5f-u)-.5f-guard);
        float reach = __fsqrt_rn(fmaxf(0.f,radius*radius-dx*dx))+guard;
        int a = x*size + max(left,(int)(v-reach));
        int b = x*size + min(right,(int)(v+reach)+1);
        return make_int2(a ? end[a-1] : 0, end[b-1]);
    }
};

template<int W> __device__ __forceinline__ void accumulate(
        const float2* __restrict__ S, const int* __restrict__ end, const int* __restrict__ row, const float* __restrict__ box,
        float2* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held, const float* __restrict__ weight, int nc, float cut) {
    const int lane = threadIdx.x%W;
    const long long p = ((long long)blockIdx.x*blockDim.x+threadIdx.x)/W;
    const int bound = end[nc*PARTS*nc*PARTS-1];
    const unsigned mask = __ballot_sync(0xffffffffu,p<bound);
    if (p>=bound) return;
    const float2 a = S[p];
    const float rc=cut*box[2], T=rc*rc*FLAT, invT=1.f/T;
    const float2 edge=cauchy(T);
    Disk disk(a,box,1.f/rc,nc);
    float fx=0.f, fy=0.f, ph=0.f, q2=0.f;
    auto pair = [&](int q) {
        const float dx=a.x-S[q].x, dy=a.y-S[q].y, s=1.f+(dx*dx+dy*dy)*FLAT;
        const float2 k=cauchy(s);
        const float w=1.f-s*invT, u=weight ? weight[q] : 1.f;
        const bool in=w>0.f && p!=q;
        const float e=in ? k.x-edge.x*taylor1(w) : 0.f, g=in ? k.x*k.y-edge.x*invT*taylor2(w) : 0.f, f=u*g;
        ph+=u*e; q2+=g; fx+=f*dx; fy+=f*dy;
    };
    for(int x=disk.begin; x<disk.limit; ++x) {
        int2 span=disk.strip(x,end);
        int j=span.x+lane;
        // Stream whole packets and finish each strip with a bounded tail.
        #pragma unroll 1
        for(; j+7*W<span.y; j+=8*W) {
            #pragma unroll
            for(int b=0;b<8;++b) pair(j+b*W);
        }
        #pragma unroll 2
        for(int q=j;q<span.y;q+=W) pair(q);
    }
    #pragma unroll
    for(int t=W/2;t;t/=2) {
        fx+=__shfl_xor_sync(mask,fx,t,W); fy+=__shfl_xor_sync(mask,fy,t,W);
        ph+=__shfl_xor_sync(mask,ph,t,W); q2+=__shfl_xor_sync(mask,q2,t,W);
    }
    if (!lane) {
        int i=row[p];
        pot[i]+=ph;
        if(held) held[i]+=q2;
        grad[i].x-=2.f*fx; grad[i].y-=2.f*fy;
    }
}
extern "C" __global__ void near_pairs(const float2* S, const int* end, const int* row, const float* box,
        float2* grad, float* pot, float* held, const float* weight, int nc, float cut) {
    accumulate<LANES>(S,end,row,box,grad,pot,held,weight,nc,cut);
}
// The change of the push if a piece of the map stood elsewhere. With no
// short-range pairs each lane owns a spline row; otherwise a warp also
// divides the direct sum.
template<int W> __device__ __forceinline__ float rollup(float x, unsigned mask) {
    #pragma unroll
    for (int j=W/2; j>0; j/=2) x+=__shfl_xor_sync(mask,x,j,W);
    return x;
}

template<int W> __device__ __forceinline__ void sample(float2 q, const float* box, int stride,
        const float* phi, int lane, float& value) {
    float ih=1.f/box[2],u=local(q.x,box,0)*ih,v=local(q.y,box,1)*ih;
    int ix=(int)u,iy=(int)v;
    float wx[4], wy[4];
    spline(u-ix,wx);spline(v-iy,wy);
    #pragma unroll
    for (int b=lane;b<16;b+=W){
        long long j=(long long)(ix-1+b/4)*stride + iy-1+b%4;
        value+=wx[b/4]*wy[b%4]*phi[j];
    }
}

template<int W> __device__ __forceinline__ void evaluate(
        const float2* __restrict__ at, const long long* __restrict__ row, const float2* __restrict__ displacement, const long long* __restrict__ member,
        const int* __restrict__ first, const int* __restrict__ last,
        const float2* __restrict__ S, const int* __restrict__ end, const float* __restrict__ box, const float* __restrict__ sorted_weight,
        const float* __restrict__ phi, const float* __restrict__ here, const float* __restrict__ weight,
        const float* window, const float* outer, const float* far_phi,
        const float2* __restrict__ fringe, const float* __restrict__ fringe_weight, int n_far,
        float* __restrict__ out, int n, int n_trials, int pieces, float iw, float w2, float factor, int G, int nc, float cut, int G2) {
    long long slot = ((long long)blockIdx.x*blockDim.x + threadIdx.x)/W;
    int lane = threadIdx.x%W;
    if (slot >= (long long)n*n_trials) return;
    int r = (int)(slot%n), trial = (int)(slot/n);
    unsigned mask = (~0u >> (32-W)) << (threadIdx.x%32/W*W);
    const float2 p = at[r], d = displacement[(long long)trial*pieces+member[r]], y = make_float2(p.x+d.x,p.y+d.y);
    if (y.x==p.x && y.y==p.y) return;
    float2 q = make_float2(y.x*iw,y.y*iw);
    float ih=1.f/window[2],u=local(q.x,window,0)*ih,v=local(q.y,window,1)*ih;
    if (!(u>=1.f && v>=1.f && u<G-2.f && v<G-2.f)) {
        if (!lane) out[slot]=__int_as_float(0x7f800000);
        return;
    }
    float value=0.f;
    sample<W>(q,box,2*G,phi,lane,value);
    if (outer) sample<W>(q,outer,2*G2,far_phi,lane,value);
    if (S) {
        const float rc=cut*box[2],T=rc*rc*FLAT,invT=1.f/T,edge=cauchy(T).x;
        Disk disk(q,box,1.f/rc,nc);
        for(int gx=disk.begin;gx<disk.limit;++gx) {
            int2 range=disk.strip(gx,end);
            int lo=range.x, hi=range.y;
            #pragma unroll 4
            for (int j=lo+lane; j<hi; j+=W) {
                const float x=q.x-S[j].x, z=q.y-S[j].y, s=1.f+(x*x+z*z)*FLAT, w=1.f-s*invT;
                if (w>0.f) value+=(sorted_weight ? sorted_weight[j] : 1.f)*(cauchy(s).x-edge*taylor1(w));
            }
        }
    }
    // The old position includes interactions with every row outside
    // the mesh. Neither a mesh sample nor a near pair includes these
    // rows at the new position; add them once, whole.
    for (int j=lane; j<n_far; j+=W) {
        const float dx=q.x-fringe[j].x, dy=q.y-fringe[j].y;
        value+=(fringe_weight ? fringe_weight[j] : 1.f)*cauchy(1.f+(dx*dx+dy*dy)*FLAT).x;
    }
    // Interaction with the moving piece: at its old position, excluding
    // the row itself, less at the trial position, including that row.
    float own = 0.f;
    const float unit = FLAT/w2;
    #pragma unroll 4
    for (int j=first[r]+lane; j<last[r]; j+=W) {
        const float ax=p.x-at[j].x, ay=p.y-at[j].y, bx=y.x-at[j].x, by=y.y-at[j].y;
        const float before=j==r ? 0.f : cauchy(1.f+(ax*ax+ay*ay)*unit).x;
        own+=(weight ? weight[row[j]] : 1.f)*(before-cauchy(1.f+(bx*bx+by*by)*unit).x);
    }
    own = rollup<W>(own,mask);
    value = rollup<W>(value,mask);
    if (!lane) {
        const long long i=row[r];
        out[slot]+=factor*(weight ? weight[i] : 1.f)*(value+own-here[i]);
    }
}

extern "C" __global__ void trials(
        const float2* at, const long long* row, const float2* displacement, const long long* member, const int* first, const int* last,
        const float2* S, const int* end, const float* box, const float* sorted_weight, const float* phi, const float* here, const float* weight,
        const float* window, const float* outer, const float* far_phi, const float2* fringe, const float* fringe_weight, float* out,
        int n_far, int n, int n_trials, int pieces, float iw, float w2, float factor, int G, int nc, float cut, int G2) {
    #define ARGS at,row,displacement,member,first,last,S,end,box,sorted_weight,phi,here,weight,window,outer,far_phi,fringe,fringe_weight,n_far,out,n,n_trials,pieces,iw,w2,factor,G,nc,cut,G2
    if (S) evaluate<32>(ARGS); else evaluate<4>(ARGS);
    #undef ARGS
}

// Open continuous family on a common physical box. Deflate by the
// minimum of K across the lattice before the Fourier transform: constant
// offsets disappear from both the gradient and the trial difference.
// K(r) - K(D) with A = w / (w + r), w = a s^2, B at D: A^3 - B^3 over the sum of roots.
extern "C" __global__ void resolved(float* plane, int n, float sh2) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=(long long)n*n) return;
    int a=i/n,b=i%n;
    float x=min(a,n-a), y=min(b,n-b);
    float r=x*x+y*y,D=.5f*n*n;
    const float w=TAIL*sh2,A=w/(w+r),B=w/(w+D);
    plane[i]=(D-r)/(w+D)*A*(A*A+A*B+B*B)/(A*sqrtf(A)+B*sqrtf(B));
}

__device__ __forceinline__ double block_sum(double x){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    __shared__ double tmp[32];
    #pragma unroll
    for(int s=16;s;s/=2)x+=__shfl_down_sync(0xffffffffu,x,s);
    if(!lane)tmp[warp]=x;
    __syncthreads();
    double total=0.;
    if(!warp){
        total=lane<blockDim.x/32 ? tmp[lane] : 0.;
        #pragma unroll
        for(int s=16;s;s/=2)total+=__shfl_down_sync(0xffffffffu,total,s);
    }
    return total;
}
extern "C" __global__ void inner(const float2* freq,const float2* rho,const float* weight,
                                float* kernel,double* partial,int n) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    double v=0.;
    if(i<(long long)n*(n/2+1)){
        int a=i%n,b=i/n;
        float h=freq[i].x*weight[a]*weight[b];
        kernel[i]=h;
        float2 z=rho[i];
        v=((double)z.x*z.x+(double)z.y*z.y)*(double)h;
        if(b && b<n/2)v+=v;
    }
    double amount=block_sum(v);
    if(!threadIdx.x)partial[blockIdx.x]=amount;
}
extern "C" __global__ void scale_amplitude(const double* partial,double* Z,float2* gain,
                                int length, int j,int G2,int count,float width2,float b,float sh2) {
    double s=0.;
    for(int i=threadIdx.x;i<length;i+=blockDim.x)s+=partial[i];
    s=block_sum(s);
    if(!threadIdx.x){
        double D=.5*G2*G2,w=TAIL*(double)sh2,c=pow(w/(D+w),(double)TAIL),n=count;
        double z=s/((double)G2*G2)+n*(n-1.)*c-n*(1.-c);
        Z[j]=z;
        gain[j]=make_float2(width2,(float)(b*n/fmax(z,1e-30)));
    }
}
extern "C" __global__ void aggregate(const float* part,const float2* gain,float* mix,int n,int j){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(long long)n*(n/2+1))mix[i]=(j ? mix[i] : 0.f)+gain[j].y*part[i];
}

// Only the difference is needed. For a translated piece its moving
// sources, including the row itself, are removed at BOTH positions.
// For each level the difference of K at a and b is formed as in resolved().
extern "C" __global__ void broad_cost(const float2* at, const float2* displacement, const long long* member,
        const int* first,const int* last,const float* box, const float* phi,const float2* gain,
        float* out,int n,int trials,int pieces,int G,int L) {
    constexpr int W=4;
    long long slot=((long long)blockIdx.x*blockDim.x+threadIdx.x)/W;
    if(slot>=(long long)n*trials)return;
    int i=slot%n,t=slot/n,lane=threadIdx.x%W;
    float2 x=at[i],d=displacement[(long long)t*pieces+member[i]];
    float2 y=make_float2(x.x+d.x,x.y+d.y);
    if (y.x==x.x && y.y==x.y) return;
    float u=local(y.x,box,0)/box[2],v=local(y.y,box,1)/box[2];
    if(!(u>=1.f && v>=1.f && u<G-2.f && v<G-2.f)){
        if(!lane)out[slot]=__int_as_float(0x7f800000);
        return;
    }
    float before=0.f,after=0.f;
    sample<W>(x,box,2*G,phi,lane,before);
    sample<W>(y,box,2*G,phi,lane,after);
    float own=0.f;
    #pragma unroll 2
    for(int j=first[i]+lane;j<last[i];j+=W){
        float2 p=at[j];
        float a=(x.x-p.x)*(x.x-p.x)+(x.y-p.y)*(x.y-p.y);
        float b=(y.x-p.x)*(y.x-p.x)+(y.y-p.y)*(y.y-p.y);
        for(int l=0;l<L;++l){
            float2 f=gain[l];
            const float w=TAIL*f.x,A=w/(w+a),B=w/(w+b);
            own+=f.y*(b-a)/(w+b)*A*(A*A+A*B+B*B)/(A*sqrtf(A)+B*sqrtf(B));
        }
    }
    unsigned mask=(~0u >> (32-W)) << (threadIdx.x%32/W*W);
    float delta=rollup<W>((after-before)+own,mask);
    if(!lane)out[slot]+=delta;
}

// Rows outside the mesh (their ids in far, one block each) against every row, both ways.
__device__ __forceinline__ float4 whole(float2 a, float2 b, float u) {
    const float dx = a.x - b.x, dy = a.y - b.y;
    const float2 k = cauchy(1.f + (dx * dx + dy * dy) * FLAT);
    const float g = k.x * k.y;
    return make_float4(u * k.x, u * g * dx, u * g * dy, g);
}
extern "C" __global__ void far_on_all(const float2* __restrict__ Y, const int* __restrict__ far, float2* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held,
    const float* __restrict__ weight, const int N, const int n_far) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int a = 0; a < n_far; ++a) {
        const int j = far[a];
        if (j == i) continue;
        const float4 t = whole(Y[i], Y[j], weight ? weight[j] : 1.f);
        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
    }
    pot[i] += s.x; grad[i].x -= 2.f * s.y; grad[i].y -= 2.f * s.z;
    if (held) held[i] += s.w;
}
extern "C" __global__ void all_on_far(const float2* __restrict__ Y, const int* __restrict__ far, const unsigned char* __restrict__ is_far, float2* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held,
    const float* __restrict__ weight, const int N, const int n_far) {
    __shared__ float4 part[256];
    const int t = threadIdx.x;
    if ((int)blockIdx.x >= n_far) return;
    const long long i = far[blockIdx.x];
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = t; j < N; j += 256) {
        if (is_far[j]) continue;
        const float4 v = whole(Y[i], Y[j], weight ? weight[j] : 1.f);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    part[t] = s;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (t < w) { part[t].x += part[t + w].x; part[t].y += part[t + w].y; part[t].z += part[t + w].z; part[t].w += part[t + w].w; }
        __syncthreads();
    }
    if (t) return;
    pot[i] += part[0].x; grad[i].x -= 2.f * part[0].y; grad[i].y -= 2.f * part[0].z;
    if (held) held[i] += part[0].w;
}
""".replace("SUBDIVISIONS", str(_PARTS)).replace("LANES", str(_LANES)))



def _transforms(G: int, device: str) -> float:
    return 5.0 * (_START[device] + _POINT[device] * (2 * G) ** 2 * math.log2(2 * G))


def finest_mesh(N: int, device: str = "cuda") -> int:
    """The finest mesh that a map of N rows can take (0 on CPU when exact pairs are faster)."""
    if device == "cuda":
        G = 1024
        while 2 * G <= _MAX_MESH and G * G < 2 * N:
            G *= 2
        return G
    return max((G for G in _SIZES[device] if _transforms(G, device) < float(N) ** 2), default=0)


class MeshCrowdingFallback(RuntimeError):
    """Raised when even the best choice of a mesh leaves too many direct pairs; the fit then falls back to landmarks."""


_WEIGHTS = r"""
// Half of what every patch lacks, added to the logarithm of its weight.
extern "C" __global__ void patch_lack(const double* __restrict__ log_a, const double* __restrict__ held, const double* __restrict__ pushed, const double* __restrict__ total, double* __restrict__ out,
    const int M, const int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const double p = pushed[i] * (N / total[0]);
    out[i] = log_a[i] + (held[i] - p) / (held[i] + p);
}
// Its product with a matrix, and what is known beforehand; a warp to a row.
extern "C" __global__ void patch_mix(const double* __restrict__ mix, const double* __restrict__ x, const double* __restrict__ known, double* __restrict__ log_a, float* __restrict__ a, const int M) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= M) return;
    double sum = 0.;
    for (int j = lane; j < M; j += 32) sum += mix[(long long)i * M + j] * x[j];
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) { sum += known[i]; log_a[i] = sum; a[i] = (float)sum; }
}
"""


class PatchBalance:
    """The weights u of the push, q_ij ~ u_i u_j K_ij: what the rows of every patch need to be pushed as much as they are held, held to what a cloud in the plane needs.

    Of all weights those that push every patch as much as its neighbours hold it make the divergence between the affinities and the similarities of the map smallest. But a body with such weights is a gas: whatever draws
    it out it follows, ever thinner, and its edge turns to mist. With one weight for all it is a liquid: even, with an edge, and it falls into drops where it is drawn out. What a cloud needs is known beforehand: rows
    that take the area A each are pushed by u^2 / A, so that ln u = (ln A + ln held) / 2, up to one number for the whole map. A is told by the data (see `planar_area`). Call this h, the mean over the rows of a patch.

    These weights are sought by patch. An epoch gives to every patch half of what it lacks, as its partners, whose weights rise as well, make up the other half. How much it lacks two counts tell, held and pushed: if both
    were the same, their likelihood would rise by (held - pushed) / (held + pushed) for every unit of ln u^2. Near the balance that is half the logarithm of their ratio, but never more than 1: a row far from all others is
    not pushed at all, and its weight must not grow without bound. From y, the sum of this and of ln u so far, the new ln u is the one that makes

        sum_b M_b (ln u_b - y_b)^2 + sum_b D_b (ln u_b)^2 + sum_bc L_bc ((ln u - h)_b - (ln u - h)_c)^2 / 2

    smallest. M: the rows of the patch; L: its links with others, in rows: patches that are linked differ as h does. D = M (c - 1), c: how much more often than by chance a walk along the links comes back to the patch; if a
    body takes the share s of all rows, c = 1 / s. What a whole body lacks says the less the rarer it is: one smaller than a neighbourhood cannot be pushed as much as it is held, and would swell for ever.

    What such a weight does depends on the ground around a row. In a body that is smaller or thinner than the kernel reaches there is less to push against, and it would shrink. Where all the reach is filled evenly, K
    adds up to a / (a - 1) times what K / (1 + d^2 / a) does, which reaches less far (see `_kernel`). So every row gets the weight with which it is pushed as if all of it were filled by rows like itself:

        u_i sum_j u_j K_ij = a / (a - 1) sum_j K_ij / (1 + d_ij^2 / a) exp(2 l_i),    l_i the mean of ln u_b over the patches of row i.

    An epoch goes half of the way there. A row far from all others holds next to nothing: it gets a small weight, and comes home.

    held: N sum_j p_ij of every row; links: see `links_between`; together: see `hang_together`; apart: distances between the patches in the data.
    """

    def __init__(self, idx: xp.Tensor, B: xp.Tensor, links: xp.Tensor, held: xp.Tensor, together: xp.Tensor, apart: xp.Tensor, projection=None):
        from ._bodies import planar_area
        from ._host.ops import det_solve, det_sum, mm_bt
        n, dev = len(links), B.device
        self.idx, self.B, self.projection = idx, B, projection
        self.mass = self._per_patch(xp.ones(len(B), device=dev), n).clamp_min(1e-6)
        self.held = self._per_patch(held.contiguous(), n).clamp_min(1e-12)
        self.log_a, self.lack, self.a, self.weight = xp.zeros(n, device=dev, dtype=xp.float64), xp.empty(n, device=dev, dtype=xp.float64), xp.empty(n, device=dev), xp.ones(len(B), device=dev)
        M, share = xp.diag(self.mass), self.mass / det_sum(self.mass)
        pull = xp.diag(links.sum(1)) - links
        rare = self.mass * (together.diagonal() / share - 1.0).clamp_min(0.0)
        h = 0.5 * (self._per_patch(held.clamp_min(1e-12).log().contiguous(), n) / self.mass + planar_area(apart, together))
        h = h - det_sum(share * h)                                                        # all weights together change nothing: their mean, over the rows, is 0
        found = det_solve(M + xp.diag(rare) + pull, xp.cat([M, mm_bt(pull, h[None].contiguous())], 1))
        found = found - mm_bt(share[None].contiguous(), found.T.contiguous())
        self.mix, self.known = found[:, :n].contiguous(), found[:, n].contiguous()

    def _per_patch(self, x, n, step: int = 1 << 20):
        if self.projection is not None:
            return self.projection.total(x)
        total = xp.zeros(n, device=x.device, dtype=xp.float64)
        if not x.is_cuda:
            from . import _host
            if _host.run("collect_potential", (self.idx, self.B, x, total), ()):
                return total
        for a in range(0, len(x), step):
            total.index_add_(0, self.idx[a:a + step].reshape(-1).long(), (self.B[a:a + step] * x[a:a + step, None]).reshape(-1).double())
        return total

    def update(self, load: xp.Tensor, count: xp.Tensor, total: xp.Tensor, step: int = 1 << 20) -> None:
        """One epoch's step. load: u_i sum_j u_j K_ij of every row; count: sum_j K_ij / (1 + d_ij^2 / a), the row itself left out; total: the sum of the loads."""
        M, pushed, a, out, even = len(self.mass), self._per_patch(load, len(self.mass)), self.a, self.weight, A / (A - 1.0)
        if load.is_cuda:
            for name, tensors, scalars, blocks in ((b"patch_lack", (self.log_a, self.held, pushed.contiguous(), total, self.lack), (M, len(load)), (M + 255) // 256),
                                                   (b"patch_mix", (self.mix, self.lack, self.known, self.log_a, a), (M,), (M + 7) // 8)):
                if not _launch_ex(_WEIGHTS, name, tensors, scalars, blocks, 256):
                    raise RuntimeError("CUDA kernel launch failed")
        else:
            from ._host.ops import mm_bt
            pushed = pushed * (len(load) / total)
            new = self.log_a + (self.held - pushed) / (self.held + pushed)
            self.log_a.copy_(mm_bt(self.mix, new.unsqueeze(0)).squeeze(1) + self.known)
            a.copy_(self.log_a)
        if self.projection is not None:
            self.projection.weigh(a, load, count, out, even)
            return
        from . import _host
        if load.is_cuda or not _host.run("weigh", (self.idx, self.B, a, load, count, out), (even,)):
            for i in range(0, len(out), step):
                idx, now = self.idx[i:i + step].long(), out[i:i + step]
                filled = load[i:i + step].clamp_min(1e-30) / (even * count[i:i + step].clamp_min(1e-30))
                now.mul_((a.index_select(0, idx.reshape(-1)).view_as(idx) * self.B[i:i + step]).sum(1).exp() / filled.sqrt())


def _box(mid, sites, h, dev, *fields):
    anchor = struct.unpack("ff", struct.pack("ff", *mid))
    half = 0.5 * (sites - 1) * h
    local = [(m - a) - half for m, a in zip(mid, anchor)]
    return xp.tensor([*local, h, *anchor, *fields], device=dev, dtype=xp.float32)


class _Grid:
    """A real plane, its scalar Green function and optionally its held-count channel (CUDA)."""

    def __init__(self, n, dev, basis):
        # All smaller grids can be views of the same contiguous storage.
        # Returning from a trial or a broad scale need not replace the
        # addresses in a captured step. The two simultaneous grids never
        # share any mutable storage.
        self.token = object()
        self.capacity = n
        self.plane = xp.empty(n*n, device=dev)
        self.filters = [None, None]
        self.slots = None
        self.resize(n, basis)

    def resize(self, n, basis):
        self.n = n
        self.rho = self.plane[:n*n].view(n, n)
        self.kernel = self.kernel2 = None
        if n not in basis:
            basis[n] = self._coefficients(n, self.rho.device)
        self.weight, self.condition = basis[n]

    @staticmethod
    def _coefficients(n, dev):
        x = xp.fft.fftfreq(n, dtype=xp.float64, device=dev)
        t = 2.0 * math.pi * x
        mass = (2416.0 + 2.0 * (1191.0 * t.cos() + 120.0 * (2 * t).cos() + (3 * t).cos())) / 5040.0
        weight = (xp.sinc(x).pow(4) / mass).square().float()
        condition = (35.0 / (18.0 + 16.0 * t.cos() + (2 * t).cos())).float()
        return weight, condition

    def position(self, mid, sites, h, outer=0.0, least=0.0):
        # Each box change renews the two Green functions. Their storage,
        # like the box address, remains valid for the life of this grid.
        inverse = A / (_CUT * h) ** 2
        data = _box(mid, sites, h, self.rho.device, h ** 2 / A, inverse, outer, float(smooth(1.0, inverse)), float(smooth(1.0, inverse, 2)), least)
        if self.slots is None:
            self.slots = data
            self.box = data[:5]
        else:
            self.slots.copy_(data)
        self.stale = self.stale2 = True

    def _forward(self):
        return _spectrum(self.rho)

    def _storage(self, channel):
        size = self.capacity
        if self.filters[channel] is None:
            self.filters[channel] = xp.empty(size * (size // 2 + 1), device=self.rho.device)
        n, h = self.n, self.n // 2 + 1
        return self.filters[channel][:n*h].view(h, n).T

    def updates(self, count):
        """Claim the filters to be evaluated in the next field call."""
        if self.kernel is None:
            self.kernel = self._storage(0)
        if count and self.kernel2 is None:
            self.kernel2 = self._storage(1)
        pending = self.stale, count and self.stale2
        self.stale = False
        if count:
            self.stale2 = False
        return pending

    def refresh(self, pending):
        for k, dirty in enumerate(pending, start=1):
            if dirty:
                args = self.rho, self.weight, self.kernel if k == 1 else self.kernel2, self.slots
                if xp.native():
                    from ._native.commands import emit
                    emit(_radial, args, static=(k,))
                else:
                    _radial(*args, k)

    def apply(self, Y, out, weight, grad, pot, held, S, stop, add, value_only, keep):
        self.refresh(self.updates(held is not None))
        args = (Y, out, weight, grad, pot, held, S, stop, self.slots, self.rho, self.kernel,
                self.kernel2 if held is not None else None, self.condition)
        # A retained field must outlive the call that allocates it. Record
        # only the ordinary force updates that need no returned storage.
        if xp.native() and not value_only and not keep:
            from ._native.commands import emit
            emit(_plane, args, static=(add, value_only, keep))
            return None
        return _plane(*args, add, value_only, keep)


def _spectrum(plane):
    spec = xp.fft.rfft2(plane)
    return spec if spec.stride() == (1, len(plane)) else spec.T.contiguous().T


def _mesh_run(name, tensors, scalars, count):
    if not _launch_ex(_SRC, name, tensors, scalars, (count + 255) // 256, 256, fast_math=True):
        raise RuntimeError("CUDA kernel launch failed")


def _radial(plane, weight, out, box, k):
    n = len(plane)
    _mesh_run(b"radial", (plane, box), (n, k), n * n)
    spec = _spectrum(plane)
    _mesh_run(b"spectrum", (spec, weight, out), (n,), out.numel())


def _plane(Y, out, weight, grad, pot, held, S, stop, box, plane, kernel, kernel2, condition,
           add, value_only, keep):
    """weight: of the rows, in the order of S if there is one. The rows held are counted without their weights."""
    N, n = len(Y), len(plane)

    def density(w):
        plane.zero_()
        if S is None:
            _mesh_run(b"spread", (Y, out, box, w, plane), (N, n), N)
        else:
            _mesh_run(b"deposit", (S, box, w, stop, plane), (n,), N)
        return _spectrum(plane)

    if held is not None:
        spectrum = density(None)
        _mesh_run(b"condition", (spectrum, kernel2, None), (n,), spectrum.numel())
        phi = xp.fft.irfft2(spectrum).contiguous()
        _mesh_run(b"gather_value", (Y, out, box, phi, held), (N, n, add), N)
        del phi, spectrum
    spectrum = density(weight)
    data = xp.fft.irfft2(spectrum * kernel).contiguous() if keep and not value_only else None
    _mesh_run(b"condition", (spectrum, kernel, None if value_only else condition), (n,), spectrum.numel())
    phi = xp.fft.irfft2(spectrum).contiguous()
    if value_only:
        _mesh_run(b"gather_value", (Y, out, box, phi, pot), (N, n, add), N)
        return phi
    _mesh_run(b"compact", (Y, out, box, phi, grad, pot), (N, n, add), N)
    return data


def _box_tails(Y, limit, block=1 << 22):
    """Both coordinate tails used by the cost comparison, in exact rank order."""
    k = limit + 1
    if xp.native() and Y.dtype == xp.float32:
        from ._native.order import tails_float

        return tails_float(Y, k)
    tails = [None, None]
    for a in range(0, len(Y), block):
        x = Y[a:a + block].T.contiguous()
        for j, high in enumerate((False, True)):
            edge = x.topk(min(x.shape[1], k), dim=1, largest=high).values
            if tails[j] is not None:
                both = xp.cat((tails[j], edge), dim=1)
                edge = both.topk(min(both.shape[1], k), dim=1, largest=high).values
            tails[j] = edge
    return tuple(t.T.tolist() for t in tails)


class CauchyRepulsion2D:
    """rep, Z = self(Y): gradient of the push's part of the objective, and Z, the sum of all u_i u_j K_ij (1-element device float64 tensor).

    balance: the weights u (see `PatchBalance`), which take one step with every call; without it, or with balanced=False, all are 1.
    """

    def __init__(self, N: int, dev: xp.device, grid_size: int | None = None, balance: PatchBalance | None = None, share: "CauchyRepulsion2D | None" = None):
        self.N, self.dev, self.balance, self.share = int(N), dev, balance, share
        self.is_cuda = dev.type == "cuda"
        self.exact_only = False
        self.weight, self.Z = None, 1.0
        self.nobody = xp.zeros(N, device=dev, dtype=xp.bool) if share is None else share.nobody
        self.grad = xp.empty((N, 2), device=dev) if share is None else share.grad
        self.pot = xp.empty(N, device=dev) if share is None else share.pot
        self.held = xp.empty(N, device=dev) if share is None else share.held
        self.load = xp.empty(N, device=dev) if share is None else share.load
        self.cells = None if share is None else share.cells
        self.box = self.count = self.fringe = self.fringe_weight = self._coarse = None
        if self.is_cuda:
            self.basis = {} if share is None else share.basis
            self.pinned = grid_size is not None
            self.meshes = (1024, finest_mesh(N, "cuda")) if grid_size is None else (max(int(grid_size), _MIN_MESH),) * 2
            self.mesh = self.coarser = self.cell_token = None
            self.for_trial = False
            self._set_mesh(self.meshes[0])
        else:
            from ._mesh_cpu import Mesh
            self.workspace = Mesh() if share is None else share.workspace
            self.retained = []
            self.sizes, self.exact = (_SIZES["cpu"], True) if grid_size is None else ((max(int(grid_size), _MIN_MESH),), False)
            self.G = 0

    def _run(self, name, tensors, scalars, blocks=None):
        if not _launch_ex(_SRC, name, tensors, scalars, blocks or (self.N + 255) // 256, 256, fast_math=True):
            raise RuntimeError("CUDA kernel launch failed")

    # ---- CUDA two-grid C^5 path ----
    def _set_mesh(self, G: int) -> None:
        if self.is_cuda:
            self.G = G
            self.outer = self.box = None
            if self.mesh is None or self.mesh.capacity < 2 * G or self.mesh.capacity >= 4 * G:
                self.mesh = self.coarser = self.count = self.cell_token = None
                self.mesh = _Grid(2 * G, self.dev, self.basis)
            elif self.mesh.n != 2 * G:
                self.mesh.resize(2 * G, self.basis)
        else:
            self.G, self.rho, self.kernel, self.kernel2, self.count, self.box = G, None, None, None, None, None
            self.nc, self.reach = int(math.ceil(G / _CUT_CPU)) + 1, _CUT_CPU
            self.offset2 = xp.arange(G + 1, device=self.dev, dtype=xp.float32).square_()
            self.grid = G, G
            self.origin = 0, 0

    def _set_box(self, lo, hi, max_far: int) -> None:
        self.max_far = max_far
        if not self.is_cuda:
            w = self.width = max(hi[0] - lo[0], hi[1] - lo[1])
            w += 2.0 * (_MARGIN * w + 1e-3)
            h = self.h = w / (self.G - 6)
            mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
            self.limits = xp.tensor([[m - 0.5 * w for m in mid], [m + 0.5 * w for m in mid]], device=self.dev)
            self.bounds = [m - 0.4999 * w for m in mid] + [m + 0.4999 * w for m in mid]
            self.box = xp.tensor([m - 0.5 * h * (self.G - 1) for m in mid] + [h], device=self.dev, dtype=xp.float32)
            self.near = h > _H_RESOLVED
            self.kernel = self.kernel2 = None
            return
        G = self.G
        width = self.width = max(hi[0] - lo[0], hi[1] - lo[1])
        mid = [float(a + (b - a) * 0.5) for a, b in zip(lo, hi)]
        w = width + 2.0 * (_MARGIN * width + 1.0e-3)
        t = w / (G - 6)
        self.window = _box(mid, G, t, self.dev)
        if self.for_trial:
            extent = w + 3.0 * t
        else:
            if width <= 0.94 * (G - 6) * _RESOLVED:
                w = max(width + 2.0e-3, min(w, (G - 6) * _RESOLVED))
            extent = w
        self.limits = xp.tensor([[m - 0.5 * w for m in mid], [m + 0.5 * w for m in mid]], device=self.dev, dtype=xp.float64)
        n = 2 * G
        guard = int(_CUT) + 2
        a = 2 * guard

        def cells(x):
            return (n * n + 4 * x * x) / (1.0 - guard / x) ** 2

        while 2 * a <= G and cells(2 * a) < cells(a):
            a *= 2
        if extent > (G - 6) * _RESOLVED and 2 * a <= G:
            H = extent / (a - guard)
            if self.coarser is None or self.coarser.capacity < 2 * a or self.coarser.capacity >= 4 * a:
                self.outer = self.coarser = None
                self.coarser = _Grid(2 * a, self.dev, self.basis)
            elif self.coarser.n != 2 * a:
                self.coarser.resize(2 * a, self.basis)
            self.outer = self.coarser
            self.outer.position(mid, a, H)
            h, sites, inverse = H * a / n, n, A / (_CUT * H) ** 2
        else:
            self.outer = None
            h, sites, inverse = extent / (G - 6), G, 0.0
        self.h = h
        self.mesh.position(mid, sites, h, inverse, (1.0 + 2.0 * w * w / A) ** -A)
        self.box = self.mesh.box
        self.nc = int(math.ceil(sites / _CUT)) + 1
        self.near = h > _RESOLVED

    def _outside(self, Y: xp.Tensor) -> xp.Tensor:
        if not self.is_cuda:
            from . import _host
            if _host.available():
                out = xp.empty(len(Y), dtype=xp.bool)
                if _host.run("exterior", (Y, self.limits, out), ()):
                    return out
        return ((Y < self.limits[0]) | (Y > self.limits[1])).any(1)

    def _cell_storage(self, parts):
        i32 = dict(dtype=xp.int32, device=self.dev)
        if self.cells is None and self.share is not None:
            self.cells = self.share.cells
        if self.cells is None:
            self.cells = (xp.empty(self.N, **i32), xp.empty(self.N, **i32), xp.empty(self.N, **i32), xp.empty((self.N, 2), device=self.dev))
            if self.share is not None:
                self.share.cells = self.cells
        if not self.is_cuda:
            if self.count is None:
                self.count = xp.empty(self.nc * self.nc + 1, **i32)
            return self.nc
        size = parts * self.nc
        if size * size >= 1 << 31:
            raise MeshCrowdingFallback("cell table exceeds 32-bit indexing")
        if self.count is None or len(self.count) < size * size + 1:
            self.count = xp.empty(size * size + 1, **i32)
            self.cell_token = object()
        return size

    def _count_cells(self, Y: xp.Tensor, out: xp.Tensor, parts: int = 1):
        size = self._cell_storage(parts)
        if not self.is_cuda:
            self.count.zero_()
            self._run(b"count_cells", (Y, out, self.box, self.count, *self.cells[:2]), (self.N, self.nc, self.reach))
            return self.count
        counts = self.count[:size * size + 1].zero_()
        self._run(b"count_cells", (Y, out, self.box, counts, *self.cells[:2]), (self.N, size, _CUT / parts))
        return counts

    def _direct_pairs(self, Y: xp.Tensor, out: xp.Tensor) -> float:
        if not self.near:
            return 0.0
        counts = self._count_cells(Y, out)
        return 9.0 * float(counts[:-1].double().square().sum())

    def _direct_pairs_at(self, Y: xp.Tensor, out: xp.Tensor, G: int, lo, hi) -> float:
        """Estimate direct near-pair count at mesh size G without reallocating self.mesh or cuFFT plans."""
        width = max(hi[0] - lo[0], hi[1] - lo[1])
        mid = [float(a + (b - a) * 0.5) for a, b in zip(lo, hi)]
        w = width + 2.0 * (_MARGIN * width + 1.0e-3)
        t = w / (G - 6)
        if self.for_trial:
            extent = w + 3.0 * t
        else:
            if width <= 0.94 * (G - 6) * _RESOLVED:
                w = max(width + 2.0e-3, min(w, (G - 6) * _RESOLVED))
            extent = w
        n = 2 * G
        guard = int(_CUT) + 2
        a = 2 * guard
        while 2 * a <= G and (n * n + 4 * (2 * a) ** 2) / (1.0 - guard / (2 * a)) ** 2 < (n * n + 4 * a * a) / (1.0 - guard / a) ** 2:
            a *= 2
        if extent > (G - 6) * _RESOLVED and 2 * a <= G:
            H = extent / (a - guard)
            h, sites = H * a / n, n
        else:
            h, sites = extent / (G - 6), G
        if not (h > _RESOLVED):
            return 0.0
        nc = int(math.ceil(sites / _CUT)) + 1
        if nc * nc >= 1 << 31:
            return math.inf
        old_box, old_nc = self.box, getattr(self, "nc", 0)
        self.box, self.nc = _box(mid, sites, h, self.dev), nc
        try:
            counts = self._count_cells(Y, out)
            return 9.0 * float(counts[:-1].double().square().sum())
        finally:
            self.box, self.nc = old_box, old_nc

    def _set_exact_cpu(self) -> None:
        self.G, self.nc, self.near, self.reach, self.max_far, self.width = 0, 1, True, 1e18, 0, math.inf
        self.rho = self.kernel = self.kernel2 = self.count = None
        self.box = xp.tensor([0.0, 0.0, 1.0], device=self.dev)
        self.order = xp.arange(self.N, device=self.dev, dtype=xp.int32), xp.tensor([self.N], device=self.dev, dtype=xp.int32)

    def _fit(self, Y: xp.Tensor, lo: list[float], hi: list[float]) -> xp.Tensor:
        if not self.is_cuda:
            N, start, exact = self.N, _START["cpu"], float(self.N) ** 2
            best, n, pairs = (exact if self.exact else math.inf, 0, None, None, 0, None), 0, exact
            tails = None
            while 2.0 * n * N < best[0] and n <= N // 64:
                if n and tails is None:
                    from ._mesh_cpu import tail_bounds
                    tails = tail_bounds(Y, n, best[0])
                a, b = (lo, hi) if n == 0 else tails[n]
                out, worth = None, n == 0 or 2.0 * max(b[0] - a[0], b[1] - a[1]) < max(hi[0] - lo[0], hi[1] - lo[1])
                for G in self.sizes if worth else ():
                    t_est = _transforms(G, "cpu") + 4.0 * start
                    if t_est >= best[0]:
                        break
                    self._set_mesh(G)
                    self._set_box(a, b, 4 * n)
                    if out is None:
                        out = self._outside(Y)
                        far = 2.0 * float(out.sum()) * N
                    direct = self._direct_pairs(Y, out)
                    if t_est + far + direct < best[0]:
                        best, pairs = (t_est + far + direct, G, a, b, max(4 * n, int(far / N)), out), direct
                    if direct == 0.0:
                        break
                n = max(2 * n, 64)
            _, G, a, b, far, out = best
            if pairs > 32768.0 * N and pairs > 2e10:
                raise MeshCrowdingFallback(f"extreme geometric crowding ({pairs / N:.0f} direct pairs per row)")
            if G == 0:
                self._set_exact_cpu()
                return self.nobody
            self._set_mesh(G)
            self._set_box(a, b, far)
            return out if far else self.nobody

        G_lo, finest = self.meshes
        cand_sizes = []
        g_cur = G_lo
        g_hi = max(_MAX_MESH, finest) if G_lo < finest or finest >= _MAX_MESH else finest
        if self.pinned:
            cand_sizes = [G_lo]
        else:
            while g_cur <= max(_MAX_MESH, finest):
                cand_sizes.append(g_cur)
                g_cur *= 2
        N, start = self.N, _START["cuda"]
        span0 = max(hi[0] - lo[0], hi[1] - lo[1])
        n_lim = min(N // 64, _MAX_PAIRS // 2)
        lows = highs = None
        best = (math.inf, cand_sizes[0], lo, hi, 0, self.nobody)
        best_pairs = float(N) ** 2
        min_mesh_cost = _transforms(cand_sizes[0], "cuda") + 4.0 * start
        n = 0
        while (n == 0 or min_mesh_cost + 2.0 * float(n) * N < best[0]) and n <= n_lim:
            if n == 0:
                a, b = lo, hi
                worth = True
            else:
                if lows is None:
                    lows, highs = _box_tails(Y, n_lim)
                # Convert just the ranks used by the planner, retaining
                # double arithmetic for the extrema and admission test.
                a, b = list(map(float, lows[n])), list(map(float, highs[n]))
                worth = 2.0 * max(b[0] - a[0], b[1] - a[1]) < span0
            if worth:
                # n=0 uses the exact extrema. The window expands both
                # sides, so no comparison against it can reject a point.
                out_c, n_far = self.nobody, 0
                if n:
                    mid = [float(u + (v - u) * 0.5) for u, v in zip(a, b)]
                    w_c = max(b[0] - a[0], b[1] - a[1])
                    w_c += 2.0 * (_MARGIN * w_c + 1.0e-3)
                    lim = xp.tensor([[m - 0.5 * w_c for m in mid], [m + 0.5 * w_c for m in mid]], device=self.dev, dtype=xp.float64)
                    out_c = ((Y < lim[0]) | (Y > lim[1])).any(1)
                    n_far = int(out_c.sum().item())
                far_cost = 2.0 * float(n_far) * N
                for G in cand_sizes:
                    t_est = _transforms(G, "cuda") + 4.0 * start
                    if t_est + far_cost >= best[0]:
                        break
                    direct = self._direct_pairs_at(Y, out_c, G, a, b)
                    if t_est + far_cost + direct < best[0]:
                        best = (t_est + far_cost + direct, G, a, b, max(4 * n, n_far + 64) if n_far else 0, out_c)
                        best_pairs = direct
                    if direct == 0.0:
                        break
            if n == n_lim:
                break
            n = min(max(2 * n, 256), n_lim)

        _, G, lo, hi, far, out = best
        if G != self.G:
            self._set_mesh(G)
        self._set_box(lo, hi, far)
        out = self._outside(Y) if far else self.nobody
        pairs = best_pairs
        while self.near and pairs > 32768.0 * self.N and pairs > 2.0e10:
            next_side = 4 * self.G
            table_side = _PARTS * (math.ceil(next_side / _CUT) + 1)
            if table_side ** 2 >= 1 << 31:
                raise MeshCrowdingFallback(
                    f"extreme geometric crowding persisted at G={self.G} ({pairs / max(self.N, 1):.0f} direct pairs/row)"
                )
            self._set_mesh(2 * self.G)
            self.meshes = self.meshes[0], self.G
            self._set_box(lo, hi, far)
            out = self._outside(Y)
            pairs = self._direct_pairs(Y, out)
        return out

    def add_cost(self, points, row, displacement, member, first, last, width, share, out):
        """Adds to out what the push changes, times N, for every row of a piece that is moved, by share. A map of 1 / width of the size was prepared."""
        trials, pieces = displacement.shape[:2]
        block = 32 if self.near else 4
        if len(row):
            self._run(b"trials", (points, row, displacement, member, first, last, self.cells[3] if self.near else None,
                                  self.end, self.box, self.sorted_weight, self.phi[0], self.pot, self.weight,
                                  self.window, self.outer.box if self.outer else None, self.phi[1],
                                  self.fringe, self.fringe_weight, out),
                      (0 if self.fringe is None else len(self.fringe), len(row), trials, pieces, 1.0 / width, width * width, share * self.N / self.Z,
                       self.G, self.nc, _CUT, self.outer.n // 2 if self.outer else 0), (len(row) * trials * block + 255) // 256)

    def cost(self, Q: xp.Tensor, row: xp.Tensor, own: xp.Tensor) -> xp.Tensor:
        """The same for places Q of single rows, on the CPU. own: u_j K_ij with the moving piece at the old place, less at the new one."""
        out = xp.empty(len(Q), device=self.dev)
        self._run(b"potential_at", (Q, self.sorted if self.near else None, self.sorted_weight, self.end, self.box, self.phi, out),
                  (len(Q), self.G, 2 * self.G, self.nc, self.reach, int(self.near)), (len(Q) + 255) // 256)
        if self.fringe is not None and len(self.fringe) > 0:
            self._run(b"add_fringe", (Q, self.fringe, self.fringe_weight, out), (len(Q), len(self.fringe)))
        change = (out + own - self.pot[row]) * (self.N / self.Z)
        return change if self.weight is None else change * self.weight[row]

    def release(self) -> None:
        if not self.is_cuda and self.retained:
            self.workspace.recycle(self.retained)
            # Trial fields for coarse scales do not outlive the proposal.
            # Release their full-grid filters before the finer mesh grows.
            if self.share is not None:
                self.kernel = self.kernel2 = None
        self.phi = self.end = self.sorted = self.sorted_weight = self.weight = None
        self.fringe = self.fringe_weight = None

    # ---- CPU path: one grid with cubic splines, or all pairs ----
    def _transform_cpu(self, order: int):
        """The spectrum of what the mesh carries of K, or of the rows held, and what a row has of it from itself."""
        from ._mesh_cpu import DEGREE
        inverse = A / (_CUT_CPU * self.h) ** 2 if self.near else math.inf

        def sharpen(size):
            omega = math.pi * xp.arange(size + 1, device=self.dev, dtype=xp.float32) / size
            return ((6.0 / (4.0 + 2.0 * xp.cos(omega))) ** 2).numpy()

        kernel = self.workspace.prepare(self.grid, self.offset2.numpy(), self.h ** 2 / A, order, inverse, sharpen, xp.get_num_threads())
        return kernel, float(smooth(1.0, inverse, order, DEGREE))

    def _field_cpu(self, Y, out, weight, held):
        """The potential and its gradient on every row, and the rows held. Returns the potential on the mesh."""
        from . import _host
        mesh, size, threads = self.workspace, (self.N, 2 * self.G, *self.origin), xp.get_num_threads()
        # Only code for wide registers spreads two densities, and reads two
        # fields, in one pass over the rows. The rows held have no weights.
        both = held is not None and weight is not None and _host.invoke("two_at_once", (), self.grid)
        mesh.begin(*self.grid, 1 + both)
        rho, square = mesh.density(*self.grid), None
        if both:
            other = mesh.density(*self.grid, slot=1)
            both = _host.run("spread_pair", (Y, out, self.box, weight, xp.from_numpy(other), xp.from_numpy(rho)), size)
        if both:
            square = xp.from_numpy(mesh.convolve(other, self.kernel2, threads, slot=1))
        elif held is not None:
            self._run(b"spread", (Y, out, self.box, None, xp.from_numpy(rho)), size)
            values = xp.from_numpy(mesh.convolve(rho, self.kernel2, threads))
            self._run(b"gather_value", (Y, out, self.box, values, held), (*size[:2], self.held_0, *self.origin))
            rho = mesh.density(*self.grid)
        if not both:
            self._run(b"spread", (Y, out, self.box, weight, xp.from_numpy(rho)), size)
        phi = xp.from_numpy(mesh.convolve(rho, self.kernel, threads))
        args = Y, out, self.box, phi, self.grad, self.pot
        if not _host.run("sample_field", (*args, square, held if both else None), (*size, self.held_0 if both else 0.0)):
            self._run(b"gather", args, size)
        return phi

    def _on_cpu(self, Y, count, keep, weight):
        out = self.nobody
        if self.G or self.box is None:
            from ._mesh_cpu import extent
            x0, y0, x1, y1 = extent(Y)
            if not math.isfinite(x0 + y0 + x1 + y1):
                raise FloatingPointError("The map contains non-finite coordinates")
            fits = self.box is not None and 1.5 * max(x1 - x0, y1 - y0) >= self.width
            if fits and not (x0 > self.bounds[0] and y0 > self.bounds[1] and x1 < self.bounds[2] and y1 < self.bounds[3]):
                out = self._outside(Y)
                fits = int(out.sum()) <= self.max_far
            if not fits:
                out = self._fit(Y, [x0, y0], [x1, y1])
        N, held = self.N, self.held if count else None
        self.release()
        if self.G:
            from ._mesh_cpu import window
            if keep:
                grid, self.origin = (self.G, self.G), (0, 0)
            else:
                grid, self.origin = window(Y, None if out is self.nobody else out, self.box,
                                           (x0, y0, x1, y1), self.G, _SIZES["cpu"])
            if grid != self.grid:
                self.grid, self.kernel, self.kernel2 = grid, None, None
            if self.kernel is None:
                self.kernel, self.pot_0 = self._transform_cpu(1)
            if count and self.kernel2 is None:
                self.kernel2, self.held_0 = self._transform_cpu(2)
            phi = self._field_cpu(Y, out, weight, held)
            if keep:
                self.workspace.retain(self.retained)
                self.phi = phi
        # Without a subsequent trial the original, unpermuted sites suffice.
        from . import _host
        finished = (self.near and self.G and not keep and weight is not None
                    and _host.run("weighted_pairs", (Y, out, self.box, weight, self.grad, self.pot, held), (N, self.nc, self.reach)))
        if self.near and not finished:
            if self.G:
                self._count_cells(Y, out)
                slot, cell, row, S = self.cells
                end = xp.cumsum(self.count, 0, dtype=xp.int32)
                self._run(b"sort_cells", (Y, cell, slot, end, self.count, S, row), (N,))
                sorted_weight = None if weight is None else weight[row.long()]
            else:
                (row, end), S, sorted_weight = self.order, Y.contiguous(), weight
            self._run(b"near_pairs", (S, end, row, self.box, self.grad, self.pot, held, sorted_weight), (N, self.nc, self.reach, int(not self.G)))
            if keep:
                self.end, self.sorted, self.sorted_weight = end, S, sorted_weight
        if out is not self.nobody:
            far = out.nonzero().squeeze(1).to(xp.int32)
            if len(far):
                if keep:
                    self.fringe = Y[far.long()].contiguous()
                    self.fringe_weight = None if weight is None else weight[far.long()].contiguous()
                self._run(b"far_on_all", (Y, far, self.grad, self.pot, held, weight), (N, len(far)))
                self._run(b"all_on_far", (Y, far, out, self.grad, self.pot, held, weight), (N, len(far)), blocks=len(far))
        total = xp.zeros(1, device=self.dev, dtype=xp.float64)
        own, least = (self.pot_0, (1.0 + 2.0 * self.width ** 2 / A) ** -A) if self.G else (0.0, 0.0)
        self._run(b"finish", (out, self.grad, self.pot, held, weight, self.load, total), (N, float(own), float(least)))
        return total

    def _wide(self, Y, scales, trial):
        active = [(float(w), float(s)) for w, s in scales if w > 0.0]
        if not active:
            return [], None
        x0, y0, x1, y1 = xp.cat([Y.amin(0), Y.amax(0)]).tolist()
        width = max(x1 - x0, y1 - y0)
        mid = [x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5]
        G = self.meshes[0]
        n = 2 * G

        def spacing(s):
            return ((1.0 + 2.0 * _MARGIN) * width + 2.0e-3 * s) / (G - 6)

        rest = [(w, s) for w, s in active if spacing(s) > _RESOLVED * s]
        wide = [(w, s) for w, s in active if spacing(s) <= _RESOLVED * s]
        if not wide:
            return rest, None
        h = spacing(min(s for _, s in wide))
        box = _box(mid, G, h, self.dev)
        out = xp.zeros(len(Y), dtype=xp.bool, device=Y.device)
        grid = self.mesh if self.mesh.n == n else _Grid(n, self.dev, self.basis)
        grid.rho.zero_()
        if G * G <= len(Y):
            save = self.box, getattr(self, "nc", None)
            try:
                self.box, self.nc = box, (G + int(_CUT) - 1) // int(_CUT) + 1
                offset = self._count_cells(Y, out, _PARTS)
            finally:
                self.box, self.nc = save
            slot, cell, row, S = self.cells
            xp.cumsum(offset, 0, dtype=xp.int32, out=offset)
            self._run(b"sort_cells", (Y, cell, slot, offset, None, S, row, None), (len(Y),))
            self._run(b"deposit", (S, box, None, offset[-2:], grid.rho), (n,))
        else:
            self._run(b"spread", (Y, out, box, None, grid.rho), (len(Y), n))
        spec = grid._forward()
        num = (spec.numel() + 255) // 256
        kernel = xp.empty_strided(spec.shape, spec.stride(), dtype=spec.real.dtype, device=self.dev)
        mix = xp.empty_like(kernel)
        partial = xp.empty(num, dtype=xp.float64, device=self.dev)
        Z = xp.empty(len(wide), device=self.dev, dtype=xp.float64)
        gain = Y.new_empty(len(wide), 2)
        for j, (w, s) in enumerate(wide):
            sh2 = (s / h) ** 2
            self._run(b"resolved", (grid.rho,), (n, sh2), (n * n + 255) // 256)
            green = grid._forward()
            self._run(b"inner", (green, spec, grid.weight, kernel, partial), (n,), num)
            del green
            self._run(b"scale_amplitude", (partial, Z, gain), (num, j, n, len(Y), s * s, w, sh2), 1)
            self._run(b"aggregate", (kernel, gain, mix), (n, j), num)
        del partial, kernel
        self._run(b"condition", (spec, mix, None if trial else grid.condition), (n,), num)
        phi = xp.fft.irfft2(spec).contiguous()
        if trial:
            return rest, (box, phi, gain, Z)
        self._run(b"compact", (Y, out, box, phi, self.grad, self.pot), (len(Y), n, 0))
        return rest, (self.grad, Z)

    def combine(self, Y, scales, dest):
        rest, data = self._wide(Y, scales, False)
        if data is not None:
            dest.add_(data[0], alpha=2.0 / len(Y))
        if rest:
            if self._coarse is None:
                self._coarse = CauchyRepulsion2D(self.N, self.dev, grid_size=self.meshes[0], share=self)
            for w, s in rest:
                dest.add_(self._coarse(Y / s, balanced=False)[0], alpha=w / s)

    def add_scales(self, Y, scales, A, row, steps, member, first, last, change):
        rest, data = self._wide(Y, scales, True)
        if data is not None:
            box, phi, gain, Z = data
            del data
            self._run(b"broad_cost", (A, steps, member, first, last, box, phi, gain, change),
                      (len(A), len(steps), steps.shape[1], self.meshes[0], len(gain)), (len(A) * len(steps) + 63) // 64)
            del phi
        for w, s in rest:
            self.prepare(Y / s, balanced=False)
            self.add_cost(A, row, steps, member, first, last, s, w, change)
            self.release()

    def prepare(self, Y, *, balanced):
        """What `add_cost` and `cost` need of the map Y, before pieces of it are moved."""
        self(Y, keep=True, balanced=balanced, _value_only=True)

    @xp.no_grad()
    def __call__(self, Y: xp.Tensor, count: bool = False, keep: bool = False, balanced: bool = True, _value_only: bool = False):
        balance = self.balance if balanced else None
        weight = None if balance is None else balance.weight
        count = count or balance is not None and not _value_only
        if self.is_cuda:
            out = self.geometry(Y, keep)
            total = self.field(Y, out, count, weight, keep, _value_only)
        else:
            total = self._on_cpu(Y, count, keep, weight)
        self.Z = float(total.item())
        if keep:
            self.weight = weight
        if _value_only:
            return None, total
        if balance is not None:
            balance.update(self.load, self.held, total)
        return self.grad, total

    def geometry(self, Y, keep=False):
        """Choose a valid mesh for this map, checking real extrema on every step."""
        current = self.box is not None and self.for_trial == keep
        (x0, y0, x1, y1), out, n_far = _extent(Y, self.limits if current else None)
        if not current or 1.5 * max(x1 - x0, y1 - y0) < self.width or n_far > self.max_far:
            self.for_trial = keep
            out = self._fit(Y, [x0, y0], [x1, y1])
        return out if self.max_far else self.nobody

    def plan(self):
        """Reserve every persistent output before the first step on a new mesh.

        These tokens change whenever an allocation captured by the field
        can change. Positions and Fourier scales live in the grids; a new
        position alone need not invalidate a graph of the same shape.
        """
        sorted_ = self.near or (_PARTS * self.nc) ** 2 <= self.N
        if sorted_:
            self._cell_storage(_PARTS)
        grids = (self.mesh,) if self.outer is None else (self.mesh, self.outer)
        key = self.mesh.token, None if self.coarser is None else self.coarser.token, self.cell_token
        return key, tuple(g.updates(True) for g in grids)

    def field(self, Y, out, count, weight, keep=False, _value_only=False, updates=()):
        """Compute the complete CUDA field at the current position."""
        if updates:
            self.mesh.refresh(updates[0])
            if self.outer is not None:
                self.outer.refresh(updates[1])
        N, held = self.N, self.held if count else None
        S = stop = end = self.end = self.sorted_weight = None
        ordered = weight
        if self.near or (_PARTS * self.nc) ** 2 <= N:
            end = self._count_cells(Y, out, _PARTS)
            slot, cell, row, S = self.cells
            xp.cumsum(end, 0, dtype=xp.int32, out=end)
            ordered = xp.empty_like(weight) if weight is not None else None
            self._run(b"sort_cells", (Y, cell, slot, end, weight, S, row, ordered), (N,))
            stop = end[-2:]
        args = Y, out, ordered, self.grad, self.pot, held, S, stop
        phi = self.mesh.apply(*args, 0, _value_only, keep), None if self.outer is None else self.outer.apply(*args, 1, _value_only, keep)
        self.phi, phi = phi if keep else None, None
        if self.near:
            self._run(b"near_pairs", (S, end, row, self.box, self.grad, self.pot, held, ordered), (self.nc, _CUT), (N * _LANES + 255) // 256)
            if keep:
                self.end, self.sorted_weight = end, ordered
        self.fringe = self.fringe_weight = None
        if self.max_far:
            far = out.nonzero().squeeze(1).to(xp.int32)
            n_far = len(far)
            if n_far:
                if keep:
                    self.fringe = Y[far]
                    self.fringe_weight = None if weight is None else weight[far]
                self._run(b"far_on_all", (Y, far, self.grad, self.pot, held, weight), (N, n_far))
                self._run(b"all_on_far", (Y, far, out, self.grad, self.pot, held, weight), (N, n_far), blocks=n_far)
        inside = xp.zeros(1, device=self.dev, dtype=xp.float64)
        self._exact(b"weigh", (out, weight, inside))
        self._exact(b"local_fields", (out, self.pot, held, weight, self.load, inside, self.mesh.slots))
        total = self.load.sum(dtype=xp.float64).clamp_min_(1e-30).reshape(1)
        if not _value_only:
            self._exact(b"share_force", (self.grad, weight, total))
        return total

    def _exact(self, name, tensors):
        if not _launch_ex(_BOUNDARY, name, tensors, (self.N,), (self.N + 255) // 256, 256):
            raise RuntimeError("CUDA kernel launch failed")
