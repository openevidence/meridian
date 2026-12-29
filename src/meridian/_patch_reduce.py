"""Apply a fixed matrix of soft patch memberships in both directions.

The row lists and their transpose point into the same weights. A patch
collects moments and potential sums from the same sorted batches throughout
the optimization. Each batch reduces in double, with one cross-warp addition
per column rather than one for every membership.
"""
from __future__ import annotations

from . import _arrays as xp

from ._opt_cuda import _launch_ex


_BATCH = 2048  # members per block: 8 per thread
_SRC = r"""
constexpr int THREADS=256;
constexpr int PIECE=BLOCK_SIZE;
using Slot = SLOT_TYPE;
// The weight of a row, in place of the last one: half of the way to where it is pushed as its patches say if all the
// reach of the kernel were filled (see PatchBalance). load: the push on it now; count: the rows that it holds.
extern "C" __global__ void weigh(const float* __restrict__ patch,const int* __restrict__ ix,const float* __restrict__ B,
        const float* __restrict__ load,const float* __restrict__ count,float* __restrict__ weight,int n,int k,float even){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float x=0.f;
    for(int b=0;b<k;++b)x+=B[i*k+b]*patch[ix[i*k+b]];
    weight[i]=expf(x)*weight[i]*sqrtf(even*fmaxf(count[i],1e-30f)/fmaxf(load[i],1e-30f));
}

template<bool MOMENTS> __device__ __forceinline__ void to_patches(const float* __restrict__ x,const float* __restrict__ B,
        const Slot* __restrict__ slots,const long long* __restrict__ ends,const int2* __restrict__ batches,
        double* __restrict__ out,int k){
    constexpr int N=MOMENTS?4:1;
    const int2 job=batches[blockIdx.x];
    const int lane=threadIdx.x%32;
    const long long begin=ends[job.x]+(long long)job.y*PIECE;
    const long long limit=min(ends[job.x+1],begin+PIECE);
    double v[N]={};
    #pragma unroll
    for(int i=0;i<PIECE/THREADS;++i){
        long long t=begin+threadIdx.x+(long long)i*THREADS;
        if(t<limit){
            Slot addr=slots[t]; long long row=addr/k;
            float w=B[addr];
            if(MOMENTS){
                float2 z=((const float2*)x)[row];
                v[0]+=(double)w*z.x;v[1]+=(double)w*z.y;v[2]+=(double)w*((double)z.x*z.x+(double)z.y*z.y);v[3]+=w;
            }else v[0]+=(double)__fmul_rn(x[row],w);
        }
    }
    #pragma unroll
    for(int b=0;b<N;++b){
        double sum=v[b];
        #pragma unroll
        for(int s=16;s;s/=2)sum+=__shfl_down_sync(0xffffffffu,sum,s);
        if(lane==0)atomicAdd(out+job.x*N+b,sum);
    }
}
extern "C" __global__ void project(const float* x,const float* B,const Slot* slots,const long long* ends,
                                const int2* batches,double* out,int k,int moments) {
    if(moments)to_patches<true>(x,B,slots,ends,batches,out,k);
    else to_patches<false>(x,B,slots,ends,batches,out,k);
}
"""


class Projection:
    def __init__(self, idx, B, patches):
        self.patch_count, self.k, self.B = patches, idx.shape[1], B.contiguous()
        self.idx = idx.int().contiguous()
        self.slots = self.idx.flatten().argsort(stable=True)
        if self.slots.numel() <= xp.iinfo(xp.int32).max:
            self.slots = self.slots.int()
        kind = "int" if self.slots.dtype == xp.int32 else "long long"
        self.source = _SRC.replace("BLOCK_SIZE", str(_BATCH)).replace("SLOT_TYPE", kind)
        counts = xp.bincount(self.idx.flatten(), minlength=patches)
        self.ends = xp.zeros(patches + 1, dtype=xp.long, device=idx.device)
        self.ends[1:] = counts.cumsum(0)
        spans = (counts + _BATCH - 1) // _BATCH
        patch = xp.repeat_interleave(spans)
        offset = xp.arange(len(patch), device=idx.device) - (spans.cumsum(0)-spans)[patch]
        self.jobs = xp.stack((patch, offset), 1).int().contiguous()

    def _reduce(self, values, moments):
        out = xp.zeros((self.patch_count, 4 if moments else 1), device=values.device, dtype=xp.float64)
        tensors = values.contiguous(), self.B, self.slots, self.ends, self.jobs, out
        if not _launch_ex(self.source, b"project", tensors, (self.k, int(moments)), len(self.jobs), 256):
            raise RuntimeError("CUDA kernel launch failed")
        return out

    def locate(self, Y, inv_mass, z, var):
        moments = self._reduce(Y, True)
        args = moments, inv_mass, z, var
        if xp.native():
            from ._native.commands import emit
            emit(_center, args)
        else:
            _center(*args)

    def total(self, x):
        return self._reduce(x, False)[:, 0]

    def weigh(self, patch, load, count, weight, even):
        """The weight of every row (see `PatchBalance`)."""
        tensors = patch, self.idx, self.B, load, count, weight
        if not _launch_ex(self.source, b"weigh", tensors, (len(weight), self.k, even), (len(weight) + 255) // 256, 256):
            raise RuntimeError("CUDA kernel launch failed")


def _center(moments, inv_mass, z, var):
    mass = moments[:, 3]
    inv = xp.where(mass > 1e-12, mass.reciprocal(), inv_mass.double())
    center = moments[:, :2] * inv[:, None]
    z.copy_(center)
    var.copy_((moments[:, 2] * inv - center.square().sum(1)).clamp_min_(0.0))
