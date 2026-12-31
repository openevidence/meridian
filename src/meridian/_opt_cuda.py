"""Fused CUDA kernels for MERIDIAN GPU optimization loop (attraction, CIC mesh, LMC, Jacobs, Adam)."""
from __future__ import annotations

import ctypes
import struct
import threading

from . import _arrays as xp

from ._cuda import _checked, _compiled


_CUDA_DRIVER = None
_CUDA_UNAVAILABLE = False
_KERNEL_CACHE: dict[tuple[int, str, bytes, bool], object] = {}


def _get_driver():
    global _CUDA_DRIVER, _CUDA_UNAVAILABLE
    if xp.native():
        from ._native import ffi
        return ffi
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER
    if _CUDA_UNAVAILABLE:
        return None
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
        _CUDA_DRIVER = driver
        return driver
    except ImportError:
        _CUDA_UNAVAILABLE = True
        return None


class _Slots(threading.local):
    """The arguments of a launch, 8 bytes each, and the table of their addresses, which the driver reads."""

    def __init__(self):
        self.room = (ctypes.c_uint64 * 64)()
        first = ctypes.addressof(self.room)
        self.table = (ctypes.c_void_p * 64)(*range(first, first + 8 * 64, 8))
        self.address = ctypes.addressof(self.table)


_SLOTS = _Slots()


def _launch_ex(source, name, tensors, scalars, blocks, threads, *, fast_math=False):
    """Launch CUDA kernel accepting int, float, or ctypes scalar arguments; for tensors on the CPU, its twin in `_kernels_cpu`."""
    dev = next(t.device for t in tensors if t is not None)
    if dev.type == "cpu":
        from . import _host
        if _host.run(name, tensors, scalars):
            return True
        from ._kernels_cpu import run
        return run(name, tensors, scalars)
    if xp.native():
        xp.state().launch(source, name, (*tensors, *scalars), blocks, threads, fast=fast_math)
        return True
    driver = _get_driver()
    if driver is None:
        return False
    current = xp.cuda.current_device()
    index = current if dev.index is None else dev.index
    if index != current:
        with xp.cuda.device(index):
            return _launch_ex(source, name, tensors, scalars, blocks, threads, fast_math=fast_math)
    key = (index, source, name, fast_math)
    kernel = _KERNEL_CACHE.get(key)
    if kernel is None:
        kernel = _KERNEL_CACHE[key] = _compiled(index, source, name, fast_math)[1]
    plain = [getattr(s, "value", s) for s in scalars]
    layout = "<" + "Q" * len(tensors) + "".join(["f4x" if isinstance(p, float) else "q" if p is not s else "i4x" for p, s in zip(plain, scalars)])
    struct.pack_into(layout, _SLOTS.room, 0, *[0 if t is None else t.data_ptr() for t in tensors], *plain)
    _checked(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, xp.cuda.current_stream(index).cuda_stream, _SLOTS.address, 0))
    return True


_CSR_ATT_2D_SRC = r"""
extern "C" __global__ void csr_att_2d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[2 * i];
    const float y0 = Y[2 * i + 1];
    float fx = 0.f, fy = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[2 * j];
        const float dy = y0 - Y[2 * j + 1];
        const float inv = 1.f / (1.f + dx * dx + dy * dy);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
    }
    out[2 * i] = fx * scale;
    out[2 * i + 1] = fy * scale;
}
"""

_CSR_ATT_3D_SRC = r"""
extern "C" __global__ void csr_att_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float fx = 0.f, fy = 0.f, fz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float inv = 1.f / (1.f + dx * dx + dy * dy + dz * dz);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
        fz += c * dz;
    }
    out[3 * i] = fx * scale;
    out[3 * i + 1] = fy * scale;
    out[3 * i + 2] = fz * scale;
}
"""

_CSR_ATT_CAUCHY_P3M_3D_SRC = r"""
extern "C" __global__ void csr_att_cauchy_p3m_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    const float* h_ptr, const float* rep_scale_ptr,
    float* att_out, float* rep_inout, const int N, const float att_scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float h = h_ptr[0];
    const float h2 = h * h;
    const float rscale = rep_scale_ptr[0];
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float ax = 0.f, ay = 0.f, az = 0.f;
    float rx = 0.f, ry = 0.f, rz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float inv = 1.f / (1.f + r2);
        const float ca = weights[p] * (inv + c_tail * sqrtf(inv));
        ax += ca * dx; ay += ca * dy; az += ca * dz;
        const float invh = 1.f / (1.f + h2 + r2);
        const float ksub = inv * inv - invh * invh;
        rx += ksub * dx; ry += ksub * dy; rz += ksub * dz;
    }
    att_out[3 * i] = ax * att_scale;
    att_out[3 * i + 1] = ay * att_scale;
    att_out[3 * i + 2] = az * att_scale;
    rep_inout[3 * i] += rx * rscale;
    rep_inout[3 * i + 1] += ry * rscale;
    rep_inout[3 * i + 2] += rz * rscale;
}
"""

_CIC_SCATTER_2D_SRC = r"""
extern "C" __global__ void cic_scatter_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, double* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top)) return;
    const int ix = int(ux);
    const int iy = int(uy);
    const float fx = ux - float(ix);
    const float fy = uy - float(iy);
    const float m = has_mass ? mass[p] : 1.f;
    const float ox = (1.f - fx) * m;
    const float mx = fx * m;
    const int row0 = ix * G2 + iy;
    const int row1 = (ix + 1) * G2 + iy;
    atomicAdd(&rho_pad[row0],     ox * (1.f - fy));
    atomicAdd(&rho_pad[row0 + 1], ox * fy);
    atomicAdd(&rho_pad[row1],     mx * (1.f - fy));
    atomicAdd(&rho_pad[row1 + 1], mx * fy);
    if (has_m2) {
        const double h2 = 1.0 / ((double)inv_h * (double)inv_h);
        const double px = 2.0 * (double)fx * (1.0 - (double)fx);
        const double py = 2.0 * (double)fy * (1.0 - (double)fy);
        const double q_ii = (1.0 - px) * (1.0 - py)
                          + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h2)
                          + (px * py) / (1.0 + 2.0 * h2);
        atomicAdd(m2_out, (double)m * (double)m * q_ii);
    }
}
"""

_CIC_GATHER_2D_SRC = r"""
extern "C" __global__ void cic_gather_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* scale_ptr,
    float* out, const int N, const int G, const int stride_f, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float dux = ux - u;
    const float duy = uy - v;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u);
    const int iy = int(v);
    const float fx = u - float(ix);
    const float fy = v - float(iy);
    const float w00 = (1.f - fx) * (1.f - fy);
    const float w01 = (1.f - fx) * fy;
    const float w10 = fx * (1.f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * stride_f + iy;
    const int r1 = (ix + 1) * stride_f + iy;
    const float gx = w00 * Fx[r0] + w01 * Fx[r0 + 1] + w10 * Fx[r1] + w11 * Fx[r1 + 1];
    const float gy = w00 * Fy[r0] + w01 * Fy[r0 + 1] + w10 * Fy[r1] + w11 * Fy[r1 + 1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[2 * p] = gx * sc;
    out[2 * p + 1] = gy * sc;
}
"""

_CIC_SCATTER_3D_SRC = r"""
extern "C" __global__ void cic_scatter_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, double* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top && uz >= 0.f && uz <= top)) return;
    const int ix = int(ux), iy = int(uy), iz = int(uz);
    const float fx = ux - float(ix), fy = uy - float(iy), fz = uz - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float m = has_mass ? mass[p] : 1.f;
    const int s0 = G2 * G2;
    const int b00 = ix * s0 + iy * G2 + iz;
    const int b01 = b00 + G2;
    const int b10 = b00 + s0;
    const int b11 = b01 + s0;
    const float w00 = m * ox * oy, w01 = m * ox * fy, w10 = m * fx * oy, w11 = m * fx * fy;
    atomicAdd(&rho_pad[b00],     w00 * oz);
    atomicAdd(&rho_pad[b00 + 1], w00 * fz);
    atomicAdd(&rho_pad[b01],     w01 * oz);
    atomicAdd(&rho_pad[b01 + 1], w01 * fz);
    atomicAdd(&rho_pad[b10],     w10 * oz);
    atomicAdd(&rho_pad[b10 + 1], w10 * fz);
    atomicAdd(&rho_pad[b11],     w11 * oz);
    atomicAdd(&rho_pad[b11 + 1], w11 * fz);
    if (has_m2) {
        const double h2 = 1.0 / ((double)inv_h * (double)inv_h);
        const double px = 2.0 * (double)fx * (1.0 - (double)fx);
        const double py = 2.0 * (double)fy * (1.0 - (double)fy);
        const double pz = 2.0 * (double)fz * (1.0 - (double)fz);
        const double e0 = (1.0 - px) * (1.0 - py) * (1.0 - pz);
        const double e1 = px * (1.0 - py) * (1.0 - pz) + (1.0 - px) * py * (1.0 - pz) + (1.0 - px) * (1.0 - py) * pz;
        const double e2 = px * py * (1.0 - pz) + px * (1.0 - py) * pz + (1.0 - px) * py * pz;
        const double e3 = px * py * pz;
        const double q_ii = e0 + e1 / (1.0 + h2) + e2 / (1.0 + 2.0 * h2) + e3 / (1.0 + 3.0 * h2);
        atomicAdd(m2_out, (double)m * (double)m * q_ii);
    }
}
"""

_CIC_GATHER_3D_SRC = r"""
extern "C" __global__ void cic_gather_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* Fz, const float* scale_ptr,
    float* out, const int N, const int G, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float w = fmaxf(0.f, fminf(uz, top));
    const float dux = ux - u, duy = uy - v, duz = uz - w;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy + duz * duz) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u), iy = int(v), iz = int(w);
    const float fx = u - float(ix), fy = v - float(iy), fz = w - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float w000 = ox*oy*oz, w001 = ox*oy*fz, w010 = ox*fy*oz, w011 = ox*fy*fz;
    const float w100 = fx*oy*oz, w101 = fx*oy*fz, w110 = fx*fy*oz, w111 = fx*fy*fz;
    const int G2 = G * G;
    const int b00 = ix * G2 + iy * G + iz;
    const int b01 = b00 + G;
    const int b10 = b00 + G2;
    const int b11 = b01 + G2;
    const float gx = w000*Fx[b00] + w001*Fx[b00+1] + w010*Fx[b01] + w011*Fx[b01+1]
                   + w100*Fx[b10] + w101*Fx[b10+1] + w110*Fx[b11] + w111*Fx[b11+1];
    const float gy = w000*Fy[b00] + w001*Fy[b00+1] + w010*Fy[b01] + w011*Fy[b01+1]
                   + w100*Fy[b10] + w101*Fy[b10+1] + w110*Fy[b11] + w111*Fy[b11+1];
    const float gz = w000*Fz[b00] + w001*Fz[b00+1] + w010*Fz[b01] + w011*Fz[b01+1]
                   + w100*Fz[b10] + w101*Fz[b10+1] + w110*Fz[b11] + w111*Fz[b11+1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[3 * p] = gx * sc;
    out[3 * p + 1] = gy * sc;
    out[3 * p + 2] = gz * sc;
}
"""

_LMC_STATS_2D_SRC = r"""
extern "C" __global__ void lmc_stats_2d(
    const float* Y, const float* Y_lm, const float* B_tgt, const float* w_row,
    double* sums3, const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const double wi = has_w ? (double)w_row[i] : 1.0;
        const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[2 * m];
            const float dy = y1 - Y_lm[2 * m + 1];
            const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_2D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_2d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[2 * m];
        const float dy = y1 - Y_lm[2 * m + 1];
        const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy;
    }
    out_pt[2 * i] = gx;
    out_pt[2 * i + 1] = gy;
}
"""

_LMC_STATS_3D_SRC = r"""
extern "C" __global__ void lmc_stats_3d(
    const float* Y, const float* Y_lm, const float* B_tgt, const float* w_row,
    double* sums3, const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const double wi = has_w ? (double)w_row[i] : 1.0;
        const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[3 * m];
            const float dy = y1 - Y_lm[3 * m + 1];
            const float dz = y2 - Y_lm[3 * m + 2];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_3D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_3d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[3 * m];
        const float dy = y1 - Y_lm[3 * m + 1];
        const float dz = y2 - Y_lm[3 * m + 2];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy; gz += wp * dz;
    }
    out_pt[3 * i] = gx;
    out_pt[3 * i + 1] = gy;
    out_pt[3 * i + 2] = gz;
}
"""

_JACOBS_STEP_SRC = r"""
extern "C" __global__ void jacobs_step(
    float* Y, float* vel, float* gains, const float* grad,
    const long long ND, const float lr, const float mom
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ND) return;
    const float g = grad[i];
    const float v = vel[i];
    float gn = gains[i];
    gn = ((g * v) < 0.f) ? (gn + 0.2f) : fmaxf(gn * 0.8f, 0.01f);
    const float vn = mom * v - lr * gn * g;
    gains[i] = gn;
    vel[i] = vn;
    Y[i] += vn;
}
"""

class CudaAttraction:
    """Zero-atomic CSR attraction on CUDA (2D & 3D + fused 3D Cauchy P3M)."""
    def __init__(self, N: int, src: xp.Tensor, dst: xp.Tensor, w: xp.Tensor):
        dev = src.device
        order = xp.argsort(src)
        src_s = src[order]
        self.indices = dst[order].to(xp.int32).contiguous()
        self.weights = w[order].to(xp.float32).contiguous()
        counts = xp.bincount(src_s, minlength=N)
        indptr = xp.zeros(N + 1, device=dev, dtype=xp.int64)
        indptr[1:] = xp.cumsum(counts, dim=0).to(xp.int64)
        self.indptr = indptr.contiguous()
        self.N = int(N)

    def __call__(self, Y: xp.Tensor, scale: float, out: xp.Tensor, c_tail: float = 0.01) -> bool:
        d = Y.shape[1]
        if d == 2:
            return _launch_ex(_CSR_ATT_2D_SRC, b"csr_att_2d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        if d == 3:
            return _launch_ex(_CSR_ATT_3D_SRC, b"csr_att_3d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        return False

    def with_cauchy_p3m_3d(self, Y, att_scale, c_tail, rep_scale_t, h_t, att_out, rep_inout) -> bool:
        return _launch_ex(
            _CSR_ATT_CAUCHY_P3M_3D_SRC, b"csr_att_cauchy_p3m_3d",
            (Y, self.indptr, self.indices, self.weights, h_t, rep_scale_t, att_out, rep_inout),
            (self.N, float(att_scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True,
        )


def cic_scatter_2d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    if rho_pad.ndim != 2 or not rho_pad.is_contiguous() or rho_pad.shape[0] < int(G) or rho_pad.shape[1] < int(G):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_2D_SRC, b"cic_scatter_2d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(rho_pad.shape[1]), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_2d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, scale_t, out, G):
    G = int(G)
    if (
        Fx.ndim != 2 or Fy.ndim != 2
        or not Fx.is_contiguous() or not Fy.is_contiguous()
        or Fx.shape[0] < G or Fx.shape[1] < G
        or Fy.shape != Fx.shape
    ):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_2D_SRC, b"cic_gather_2d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, scale_t, out),
                      (N, G, int(Fx.shape[1]), has_m), (N + 255) // 256, 256, fast_math=True)


def cic_scatter_3d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_3D_SRC, b"cic_scatter_3d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(2 * G), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_3d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, Fz, scale_t, out, G):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_3D_SRC, b"cic_gather_3d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, Fz, scale_t, out),
                      (N, int(G), has_m), (N + 255) // 256, 256, fast_math=True)


_SUMS3_F64_CACHE: dict[int, xp.Tensor] = {}


def lmc_grad_bal_cuda(Y, Y_lm, B_tgt, sums3, out_pt, w_row=None, b_col: bool = False):
    """Balanced landmark-correlation point gradient; callers providing w_row must ensure sum(w_row) == N."""
    N, D = Y.shape
    L = Y_lm.shape[0]
    if D not in (2, 3) or N == 0 or L == 0:
        return False
    if b_col:
        if D != 2 or (not B_tgt.is_contiguous()) or B_tgt.shape != (L, N) or Y.dtype != xp.float32 or Y_lm.dtype != xp.float32 or B_tgt.dtype != xp.float32:
            return False
    elif B_tgt.shape != (N, L):
        return False
    if sums3.dtype != xp.float64:
        di = Y.device.index if Y.device.index is not None else xp.cuda.current_device()
        buf = xp.cached(_SUMS3_F64_CACHE).get(di)
        if buf is None:
            buf = xp.empty(3, device=Y.device, dtype=xp.float64)
            xp.cached(_SUMS3_F64_CACHE)[di] = buf
        sums3 = buf
    sums3.zero_()
    has_w = 1 if w_row is not None else 0
    w_t = w_row.contiguous() if w_row is not None else Y
    blocks = (N + 255) // 256
    if D == 2:
        if b_col:
            ok1 = _launch_ex(_LMC_STATS_2D_COL_SRC, b"lmc_stats_2d_col",
                             (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
            if not ok1:
                return False
            return _launch_ex(_LMC_GRAD_BAL_2D_COL_SRC, b"lmc_grad_bal_2d_col",
                              (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)
        ok1 = _launch_ex(_LMC_STATS_2D_SRC, b"lmc_stats_2d",
                         (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
        if not ok1:
            return False
        return _launch_ex(_LMC_GRAD_BAL_2D_SRC, b"lmc_grad_bal_2d",
                          (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)
    ok1 = _launch_ex(_LMC_STATS_3D_SRC, b"lmc_stats_3d",
                     (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
    if not ok1:
        return False
    return _launch_ex(_LMC_GRAD_BAL_3D_SRC, b"lmc_grad_bal_3d",
                      (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)


def jacobs_step_cuda(Y, vel, gains, grad, lr: float, mom: float) -> bool:
    nd = int(Y.numel())
    return _launch_ex(_JACOBS_STEP_SRC, b"jacobs_step",
                      (Y, vel, gains, grad), (ctypes.c_longlong(nd), float(lr), float(mom)),
                      (nd + 255) // 256, 256, fast_math=True)


_BARY_SPREAD_SRC = r"""
extern "C" __global__ void bary_spread_nd(
    const float* Z, const long long* lm_idx, const float* B_vals,
    float* out, const int N, const int K, const int D,
    const float alpha_self, const float alpha_spread
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    float* oi = out + i * D;
    for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            acc += bw_row[k] * Z[id_row[k] * D + d];
        }
        oi[d] = alpha_self * oi[d] + alpha_spread * acc;
    }
}
"""


def bary_spread_cuda(
    Z: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor, out: xp.Tensor,
    alpha_self: float = 0.0, alpha_spread: float = 1.0,
) -> bool:
    """Fused in-place out = alpha_self * out + alpha_spread * sum_k B[i, k] Z[lm_idx[i, k]]."""
    N, D = out.shape
    K = lm_idx.shape[1]
    return _launch_ex(
        _BARY_SPREAD_SRC, b"bary_spread_nd",
        (Z.contiguous(), lm_idx.contiguous(), B_vals.contiguous(), out),
        (int(N), int(K), int(D), float(alpha_self), float(alpha_spread)),
        (N + 255) // 256, 256, fast_math=True,
    )


_BARY_REDUCE_SRC = r"""
extern "C" __global__ void bary_reduce_smem(
    const float* __restrict__ Y, const long long* __restrict__ lm_idx, const float* __restrict__ B_vals,
    float* __restrict__ Z_out, const int N, const int M, const int K, const int D
) {
    __shared__ float sz[512 * 4];
    const int tid = threadIdx.x;
    const int tot = M * D;
    for (int t = tid; t < tot; t += blockDim.x) sz[t] = 0.f;
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    if (i < N) {
        const long long* id_row = lm_idx + i * K;
        const float* bw_row = B_vals + i * K;
        const float* yi = Y + i * D;
        for (int k = 0; k < K; ++k) {
            const float w = bw_row[k];
            const int base = (int)id_row[k] * D;
            for (int d = 0; d < D; ++d) {
                atomicAdd(&sz[base + d], w * yi[d]);
            }
        }
    }
    __syncthreads();
    for (int t = tid; t < tot; t += blockDim.x) {
        const float v = sz[t];
        if (v != 0.f) atomicAdd(&Z_out[t], v);
    }
}

extern "C" __global__ void bary_reduce_nd(
    const float* Y, const long long* lm_idx, const float* B_vals,
    float* Z_out, const int N, const int K, const int D
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    const float* yi = Y + i * D;
    for (int k = 0; k < K; ++k) {
        const float w = bw_row[k];
        float* zk = Z_out + id_row[k] * D;
        for (int d = 0; d < D; ++d) {
            atomicAdd(&zk[d], w * yi[d]);
        }
    }
}
"""


def bary_reduce_cuda(
    Y: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor, inv_mass: xp.Tensor,
    Z_out: xp.Tensor | None = None,
) -> xp.Tensor | None:
    """Fused Z = (B^T Y) / mass on CUDA (shared-memory accumulation for M <= 512, D <= 4)."""
    N, D = Y.shape
    M = inv_mass.shape[0]
    K = lm_idx.shape[1]
    if Z_out is None:
        Z_out = xp.zeros((M, D), device=Y.device, dtype=Y.dtype)
    else:
        Z_out.zero_()
    Yc = Y if Y.is_contiguous() else Y.contiguous()
    lic = lm_idx if lm_idx.is_contiguous() else lm_idx.contiguous()
    bc = B_vals if B_vals.is_contiguous() else B_vals.contiguous()
    blk = (int(N) + 255) // 256
    if M <= 512 and D <= 4 and Yc.dtype == xp.float32 and bc.dtype == xp.float32 and lic.dtype == xp.int64 and Z_out.dtype == xp.float32 and Z_out.is_contiguous():
        ok = _launch_ex(_BARY_REDUCE_SRC, b"bary_reduce_smem", (Yc, lic, bc, Z_out), (int(N), int(M), int(K), int(D)), blk, 256, fast_math=True)
    else:
        ok = _launch_ex(_BARY_REDUCE_SRC, b"bary_reduce_nd", (Yc, lic, bc, Z_out), (int(N), int(K), int(D)), blk, 256, fast_math=True)
    if not ok:
        return None
    Z_out.mul_(inv_mass.unsqueeze(1))
    return Z_out

_RFFT_SPEC_2D_SRC = r"""
extern "C" __global__ void rfft_spec_2d(
    const float* rho_fft, const float* ker_fft, float* spec_out, double* z_raw_out,
    const int G2, const int W, const int sr0, const int sr1
) {
    __shared__ double sz[256];
    const int tid = threadIdx.x;
    const long long idx = (long long)blockIdx.x * blockDim.x + tid;
    const long long plane = (long long)G2 * W;
    double acc = 0.0;
    if (idx < plane) {
        const long long row = idx / W;
        const long long col = idx - row * W;
        const long long r_off = 2LL * (row * sr0 + col * sr1);
        const float rr = rho_fft[r_off];
        const float ri = rho_fft[r_off + 1];
        const float k0r = ker_fft[2 * idx];
        const float w_col = (col == 0 || col == W - 1) ? 1.0f : 2.0f;
        acc = (double)(w_col * (rr * rr + ri * ri) * k0r);

        const long long o1 = 2LL * (plane + idx);
        const float k1r = ker_fft[o1], k1i = ker_fft[o1 + 1];
        spec_out[2 * idx] = rr * k1r - ri * k1i;
        spec_out[2 * idx + 1] = rr * k1i + ri * k1r;

        const long long o2 = 2LL * (2LL * plane + idx);
        const float k2r = ker_fft[o2], k2i = ker_fft[o2 + 1];
        spec_out[o1] = rr * k2r - ri * k2i;
        spec_out[o1 + 1] = rr * k2i + ri * k2r;
    }
    sz[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sz[tid] += sz[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(z_raw_out, sz[0]);
}
"""


_CIC_GATHER_2D_Z_SRC = r"""
extern "C" __global__ void cic_gather_2d_z(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const double* z_raw_ptr, const double* z_self_ptr,
    const float* s_cic_ptr, float* z_t_out, float* out,
    const int N, const int G, const int stride_f, const int has_mass,
    const float inv_g2sq, const float neg4_beta
) {
    const double z_raw64 = z_raw_ptr[0] * (double)inv_g2sq;
    const float z_t = fmaxf((float)(z_raw64 - (double)s_cic_ptr[0] * z_self_ptr[0]), 1e-12f);
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0) z_t_out[0] = z_t;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float dux = ux - u;
    const float duy = uy - v;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u);
    const int iy = int(v);
    const float fx = u - float(ix);
    const float fy = v - float(iy);
    const float w00 = (1.f - fx) * (1.f - fy);
    const float w01 = (1.f - fx) * fy;
    const float w10 = fx * (1.f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * stride_f + iy;
    const int r1 = (ix + 1) * stride_f + iy;
    const float gx = w00 * Fx[r0] + w01 * Fx[r0 + 1] + w10 * Fx[r1] + w11 * Fx[r1 + 1];
    const float gy = w00 * Fy[r0] + w01 * Fy[r0 + 1] + w10 * Fy[r1] + w11 * Fy[r1 + 1];
    const float sc = (neg4_beta / z_t) * decay * (has_mass ? mass[p] : 1.f);
    out[2 * p] = gx * sc;
    out[2 * p + 1] = gy * sc;
}
"""


def cic_gather_2d_z_cuda(Y, origin, inv_h_t, mass, Fx, Fy, z_raw_buf, m2_buf, s_cic_t, z_t_out, out, G, inv_g2sq, neg4_beta):
    """Fused cic_gather_2d computing z_t and (-4*beta)/z_t directly on GPU (eliminates scalar PyTorch ops)."""
    G = int(G)
    if (
        Fx.ndim != 2 or Fy.ndim != 2
        or not Fx.is_contiguous() or not Fy.is_contiguous()
        or Fx.shape[0] < G or Fx.shape[1] < G
        or Fy.shape != Fx.shape
    ):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return bool(_launch_ex(
        _CIC_GATHER_2D_Z_SRC, b"cic_gather_2d_z",
        (Y, origin, inv_h_t, m_t, Fx, Fy, z_raw_buf, m2_buf, s_cic_t, z_t_out, out),
        (N, G, int(Fx.shape[1]), has_m, float(inv_g2sq), float(neg4_beta)),
        max(1, (N + 255) // 256), 256, fast_math=True,
    ))

def rfft_spec_2d_cuda(rho_fft, ker_fft, spec_out, z_raw_out, *, clear_z=True):
    """Fused rho_fft * ker_fft[1:] spectral multiply + Parseval z_raw reduction (handles non-contiguous cuFFT rho_fft)."""
    if _get_driver() is None:
        return False
    if (
        rho_fft.ndim != 2 or rho_fft.dtype != xp.complex64
        or not ker_fft.is_contiguous() or ker_fft.dtype != xp.complex64
        or not spec_out.is_contiguous() or spec_out.dtype != xp.complex64
    ):
        return False
    G2, W = int(rho_fft.shape[0]), int(rho_fft.shape[1])
    if ker_fft.shape != (3, G2, W) or spec_out.shape != (2, G2, W):
        return False
    sr0, sr1 = int(rho_fft.stride(0)), int(rho_fft.stride(1))
    if clear_z:
        z_raw_out.zero_()
    return bool(_launch_ex(
        _RFFT_SPEC_2D_SRC, b"rfft_spec_2d",
        (rho_fft, ker_fft, spec_out, z_raw_out),
        (G2, W, sr0, sr1), (G2 * W + 255) // 256, 256, fast_math=True,
    ))


_LMC_STATS_2D_COL_SRC = r"""
extern "C" __global__ void lmc_stats_2d_col(
    const float* __restrict__ Y,
    const float* __restrict__ Y_lm,
    const float* __restrict__ B_tgt_T,
    const float* __restrict__ w_row,
    double* __restrict__ sums3,
    const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    __shared__ float syx[256], syy[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) {
            syx[tid] = Y_lm[2 * ml];
            syy[tid] = Y_lm[2 * ml + 1];
        }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            float ta = 0.f, ta2 = 0.f, tab = 0.f;
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - syx[k];
                const float dy = y1 - syy[k];
                const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
                const float rp = r + 1e-2f;
                const float af = sqrtf(rp);
                ta += af;
                ta2 += rp;
                tab += af * bp[(long long)k * (long long)N];
            }
            a_sum += (double)ta;
            a2_sum += (double)ta2;
            ab_sum += (double)tab;
        }
        __syncthreads();
    }
    if (valid && has_w) {
        const double wi = (double)w_row[i];
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_2D_COL_SRC = r"""
extern "C" __global__ void lmc_grad_bal_2d_col(
    const float* __restrict__ Y,
    const float* __restrict__ Y_lm,
    const float* __restrict__ B_tgt_T,
    const double* __restrict__ sums3,
    float* __restrict__ out_pt,
    const int N, const int L
) {
    __shared__ float syx[256], syy[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float r_inv_sig = (float)((sums3[2] * inv_nl_d) / (double)sig_a) / sig_a;
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    float gx = 0.f, gy = 0.f;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) {
            syx[tid] = Y_lm[2 * ml];
            syy[tid] = Y_lm[2 * ml + 1];
        }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - syx[k];
                const float dy = y1 - syy[k];
                const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
                const float a = sqrtf(r + 1e-2f);
                const float b = B_tgt_T[(long long)(base + k) * (long long)N + i];
                const float gA = -(b - r_inv_sig * (a - mu_a)) * inv_nl;
                const float wp = gA / (2.f * a * (r + 1e-2f));
                gx += wp * dx;
                gy += wp * dy;
            }
        }
        __syncthreads();
    }
    if (valid) {
        out_pt[2 * i] = gx;
        out_pt[2 * i + 1] = gy;
    }
}
"""

_EXACT_CAUCHY_2D_SRC = r"""
extern "C" __global__ void exact_cauchy_rep_2d(
    const float* __restrict__ Y,
    const float* __restrict__ mass,
    float* __restrict__ F_out,
    double* __restrict__ z_out,
    const int N, const int has_m, const int bx_n
) {
    __shared__ float sx[128], sy[128], sm[128];
    __shared__ double sz[128];
    const int bx = blockIdx.x % bx_n;
    const int by = blockIdx.x / bx_n;
    const int tid = threadIdx.x;
    const int i = bx * 128 + tid;
    const int base = by * 128;
    const bool valid = (i < N);
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    const float mi = (valid && has_m) ? mass[i] : 1.f;
    const int j = base + tid;
    if (j < N) {
        sx[tid] = Y[2 * j];
        sy[tid] = Y[2 * j + 1];
        sm[tid] = has_m ? mass[j] : 1.f;
    }
    __syncthreads();
    float fx = 0.f, fy = 0.f, zi = 0.f;
    const int lim = (N - base < 128) ? (N - base) : 128;
    if (valid) {
        #pragma unroll 8
        for (int k = 0; k < lim; ++k) {
            const float dx = y0 - sx[k];
            const float dy = y1 - sy[k];
            const float inv = __frcp_rn(1.f + dx * dx + dy * dy);
            const float kw = inv * sm[k];
            zi += kw;
            const float dk = inv * kw;
            fx += dk * dx;
            fy += dk * dy;
        }
        // Subtract self-term k == i when i falls inside this tile (dx=dy=0 -> inv=1, kw=mi)
        if (i >= base && i < base + lim) zi -= mi;
        atomicAdd(&F_out[2 * i], fx * mi);
        atomicAdd(&F_out[2 * i + 1], fy * mi);
    }
    sz[tid] = valid ? ((double)zi * (double)mi) : 0.0;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sz[tid] += sz[tid + st];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(&z_out[0], sz[0]);
}

extern "C" __global__ void scale_by_inv_z(
    float* __restrict__ F_out,
    const double* __restrict__ z_out,
    float* __restrict__ z_f32_out,
    const float num_scale,
    const int N2
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const double z = z_out[0] > 1e-12 ? z_out[0] : 1e-12;
    if (idx == 0) z_f32_out[0] = (float)z;
    if (idx < N2) F_out[idx] *= (float)((double)num_scale / z);
}
"""

_PATCH_GRAD_2D_SRC = r"""
extern "C" __global__ void patch_stats_2d(
    const float* __restrict__ Z,
    const float* __restrict__ W_p,
    const float* __restrict__ Bp,
    double* __restrict__ sums3,
    const int M
) {
    __shared__ double s0[256], s1[256], s2[256];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const float z0 = Z[2 * i], z1 = Z[2 * i + 1];
    const long long row = (long long)i * (long long)M;
    double a_s = 0.0, a2_s = 0.0, ab_s = 0.0;
    for (int j = tid; j < M; j += 256) {
        const float w = W_p[row + j];
        if (w != 0.f) {
            const float dx = z0 - Z[2 * j];
            const float dy = z1 - Z[2 * j + 1];
            const float rz = sqrtf(dx * dx + dy * dy + 1e-6f);
            const double a = (double)sqrtf(rz + 1e-2f);
            const double wd = (double)w;
            a_s += wd * a;
            a2_s += wd * a * a;
            ab_s += wd * a * (double)Bp[row + j];
        }
    }
    s0[tid] = a_s; s1[tid] = a2_s; s2[tid] = ab_s;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { s0[tid] += s0[tid + st]; s1[tid] += s1[tid + st]; s2[tid] += s2[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], s0[0]);
        atomicAdd(&sums3[1], s1[0]);
        atomicAdd(&sums3[2], s2[0]);
    }
}

extern "C" __global__ void patch_grad_2d(
    const float* __restrict__ Z,
    const float* __restrict__ W_p,
    const float* __restrict__ Bp,
    const float* __restrict__ inv_m_norm,
    const double* __restrict__ sums3,
    float* __restrict__ gz_out,
    const int M
) {
    __shared__ float sx[256], sy[256];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const double mu = sums3[0];
    const double var = sums3[1] - mu * mu;
    const float mu_f = (float)mu;
    const float sz = (float)sqrt(var > 1e-12 ? var : 1e-12);
    const float inv_sz = 1.f / sz;
    const float rc = (float)(sums3[2] / (double)sz);
    const float r_inv = rc * inv_sz;
    const float z0 = Z[2 * i], z1 = Z[2 * i + 1];
    const long long row = (long long)i * (long long)M;
    float gx = 0.f, gy = 0.f;
    for (int j = tid; j < M; j += 256) {
        const float w = W_p[row + j];
        if (w != 0.f && j != i) {
            const float dx = z0 - Z[2 * j];
            const float dy = z1 - Z[2 * j + 1];
            const float rz = sqrtf(dx * dx + dy * dy + 1e-6f);
            const float az = sqrtf(rz + 1e-2f);
            const float wz = (-w * (Bp[row + j] - r_inv * (az - mu_f))) / (az * (rz + 1e-2f));
            gx += wz * dx;
            gy += wz * dy;
        }
    }
    sx[tid] = gx; sy[tid] = gy;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { sx[tid] += sx[tid + st]; sy[tid] += sy[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        const float sc = inv_m_norm[i];
        gz_out[2 * i] = sx[0] * sc;
        gz_out[2 * i + 1] = sy[0] * sc;
    }
}
"""


def exact_cauchy_repulsion_2d_cuda(Y, beta_rep: float, mass_pt, F_out, z_f64_buf, z_f32_buf) -> bool:
    """Shared-memory-tiled exact O(N^2) 2D Cauchy repulsion (excludes j == i, zero N x N matrix)."""
    if Y.dtype != xp.float32 or not Y.is_contiguous() or Y.shape[1] != 2:
        return False
    N = int(Y.shape[0])
    if N == 0 or (mass_pt is not None and mass_pt.dtype != xp.float32):
        return False
    has_m = 1 if mass_pt is not None else 0
    m_t = mass_pt.contiguous() if mass_pt is not None else Y
    F_out.zero_()
    z_f64_buf.zero_()
    bx_n = (N + 127) // 128
    ok1 = _launch_ex(
        _EXACT_CAUCHY_2D_SRC, b"exact_cauchy_rep_2d",
        (Y, m_t, F_out, z_f64_buf), (N, has_m, bx_n), bx_n * bx_n, 128, fast_math=True,
    )
    if not ok1:
        return False
    n2 = 2 * N
    return bool(_launch_ex(
        _EXACT_CAUCHY_2D_SRC, b"scale_by_inv_z",
        (F_out, z_f64_buf, z_f32_buf), (float(-4.0 * beta_rep), n2),
        (n2 + 255) // 256, 256, fast_math=True,
    ))


def patch_grad_2d_cuda(zl, W_p, Bp_mat, inv_m_norm, sums3, gz_out) -> bool:
    """Fused 2-pass 2D patch-centroid distance correlation gradient."""
    if zl.dtype != xp.float32 or not zl.is_contiguous() or zl.shape[1] != 2:
        return False
    M = int(zl.shape[0])
    if M == 0 or not W_p.is_contiguous() or not Bp_mat.is_contiguous() or not inv_m_norm.is_contiguous():
        return False
    if W_p.dtype != xp.float32 or Bp_mat.dtype != xp.float32 or inv_m_norm.dtype != xp.float32:
        return False
    sums3.zero_()
    ok1 = _launch_ex(
        _PATCH_GRAD_2D_SRC, b"patch_stats_2d",
        (zl, W_p, Bp_mat, sums3), (M,), M, 256, fast_math=True,
    )
    if not ok1:
        return False
    return bool(_launch_ex(
        _PATCH_GRAD_2D_SRC, b"patch_grad_2d",
        (zl, W_p, Bp_mat, inv_m_norm, sums3, gz_out), (M,), M, 256, fast_math=True,
    ))


_BARY_VAR_SRC = r"""
extern "C" __global__ void bary_var_smem(
    const float* __restrict__ Y,
    const float* __restrict__ Z,
    const long long* __restrict__ lm_idx,
    const float* __restrict__ B_vals,
    float* __restrict__ v_out,
    const int N, const int L, const int K, const int D
) {
    __shared__ float sv[512];
    const int tid = threadIdx.x;
    for (int j = tid; j < L; j += blockDim.x) sv[j] = 0.f;
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    if (i < N) {
        const long long yb = i * (long long)D;
        const long long base = i * (long long)K;
        for (int k = 0; k < K; ++k) {
            const float w = B_vals[base + k];
            if (w <= 0.f) continue;
            const int l = (int)lm_idx[base + k];
            const long long zb = (long long)l * (long long)D;
            float d2 = 0.f;
            for (int c = 0; c < D; ++c) {
                const float df = Y[yb + c] - Z[zb + c];
                d2 += df * df;
            }
            atomicAdd(&sv[l], w * d2);
        }
    }
    __syncthreads();
    for (int j = tid; j < L; j += blockDim.x) {
        if (sv[j] != 0.f) atomicAdd(&v_out[j], sv[j]);
    }
}

extern "C" __global__ void bary_var_global(
    const float* __restrict__ Y,
    const float* __restrict__ Z,
    const long long* __restrict__ lm_idx,
    const float* __restrict__ B_vals,
    float* __restrict__ v_out,
    const int N, const int K, const int D
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long yb = i * (long long)D;
    const long long base = i * (long long)K;
    for (int k = 0; k < K; ++k) {
        const float w = B_vals[base + k];
        if (w <= 0.f) continue;
        const long long l = lm_idx[base + k];
        const long long zb = l * (long long)D;
        float d2 = 0.f;
        for (int c = 0; c < D; ++c) {
            const float df = Y[yb + c] - Z[zb + c];
            d2 += df * df;
        }
        atomicAdd(&v_out[l], w * d2);
    }
}
"""

_POP_GRAD_COL_SRC = r"""
__device__ __forceinline__ float _shifted_da_fast(const float e, const float b2, const float r0, const float a0) {
    const float r = sqrtf(e + b2);
    const float af = sqrtf(r);
    // Exact algebraic identity when e < b2 (avoids IEEE-754 cancellation near af == a0; identical when e >= b2)
    return (b2 > 0.f && e < b2) ? (e / ((r + r0) * (af + a0))) : (af - a0);
}

__device__ __forceinline__ double _warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void pop_stats_2d_col3(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_lm, const float* __restrict__ B_tgt_T, const float* __restrict__ p_row,
    double* __restrict__ sums3, const int N, const int L, const float b2, const float r0, const float a0
) {
    __shared__ float szx[256], szy[256], stv[256], sq[256];
    __shared__ double wd[8], wd2[8], wdb[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    double d_s = 0.0, d2_s = 0.0, db_s = 0.0;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) { szx[tid] = Z[2 * ml]; szy[tid] = Z[2 * ml + 1]; stv[tid] = tv_ex[ml]; sq[tid] = q_lm[ml]; }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            float td = 0.f, td2 = 0.f, tdb = 0.f;
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - szx[k], dy = y1 - szy[k];
                const float e = fmaxf(dx * dx + dy * dy + stv[k], 0.f);
                const float da = _shifted_da_fast(e, b2, r0, a0);
                const float qd = sq[k] * da;
                const float bv = bp[(long long)k * (long long)N];
                td += qd; td2 += qd * da; tdb += qd * bv;
            }
            d_s += (double)td; d2_s += (double)td2; db_s += (double)tdb;
        }
        __syncthreads();
    }
    if (valid) { const double pi = (double)p_row[i]; d_s *= pi; d2_s *= pi; db_s *= pi; }
    d_s = _warp_sum_d(d_s); d2_s = _warp_sum_d(d2_s); db_s = _warp_sum_d(db_s);
    if (lane == 0) { wd[wid] = d_s; wd2[wid] = d2_s; wdb[wid] = db_s; }
    __syncthreads();
    if (tid == 0) {
        double sd = 0.0, sd2 = 0.0, sdb = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sd += wd[w]; sd2 += wd2[w]; sdb += wdb[w]; }
        atomicAdd(&sums3[0], sd); atomicAdd(&sums3[1], sd2); atomicAdd(&sums3[2], sdb);
    }
}

extern "C" __global__ void pop_grad_2d_col3(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_lm, const float* __restrict__ B_tgt_T,
    const double* __restrict__ sums3, const double* __restrict__ sw_sb,
    float* __restrict__ out_pt, const int N, const int L, const float b2, const float r0, const float a0
) {
    __shared__ float szx[256], szy[256], stv[256], sq[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const double sw = sw_sb[0];
    double mu_d = 0.0, slope_d = 0.0;
    if (sw > 0.0) {
        mu_d = sums3[0] / sw;
        const double m2 = sums3[1] / sw;
        const double mb = sw_sb[1] / sw;
        const double mab = sums3[2] / sw;
        const double var_d = fmax(m2 - mu_d * mu_d, 0.0);
        if (var_d > 1e-10 * fmax(m2, 1e-24)) slope_d = (mab - mu_d * mb) / var_d;
    }
    const float mu_a = (float)mu_d, slope = (float)slope_d;
    const float neg_half_inv_n = -0.5f / (float)N;
    const float y0 = valid ? Y[2 * i] : 0.f, y1 = valid ? Y[2 * i + 1] : 0.f;
    float gx = 0.f, gy = 0.f;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) { szx[tid] = Z[2 * ml]; szy[tid] = Z[2 * ml + 1]; stv[tid] = tv_ex[ml]; sq[tid] = q_lm[ml] * neg_half_inv_n; }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - szx[k], dy = y1 - szy[k];
                const float e = fmaxf(dx * dx + dy * dy + stv[k], 0.f);
                const float d2 = fmaxf(e + b2, 1e-12f);
                const float inv_r = rsqrtf(d2); const float r = d2 * inv_r;
                const float inv_a = rsqrtf(r); const float af = r * inv_a;
                const float da = (b2 > 0.f) ? (e / ((r + r0) * (af + a0))) : af;
                const float b = bp[(long long)k * (long long)N];
                const float wp = sq[k] * (b - slope * (da - mu_a)) * (inv_a * inv_r);
                gx += wp * dx; gy += wp * dy;
            }
        }
        __syncthreads();
    }
    if (valid) { out_pt[2 * i] = gx; out_pt[2 * i + 1] = gy; }
}

extern "C" __global__ void pop_stats_3d_col3(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_lm, const float* __restrict__ B_tgt_T, const float* __restrict__ p_row,
    double* __restrict__ sums3, const int N, const int L, const float b2, const float r0, const float a0
) {
    __shared__ float szx[256], szy[256], szz[256], stv[256], sq[256];
    __shared__ double wd[8], wd2[8], wdb[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const float y0 = valid ? Y[3 * i] : 0.f, y1 = valid ? Y[3 * i + 1] : 0.f, y2 = valid ? Y[3 * i + 2] : 0.f;
    double d_s = 0.0, d2_s = 0.0, db_s = 0.0;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) { szx[tid]=Z[3*ml]; szy[tid]=Z[3*ml+1]; szz[tid]=Z[3*ml+2]; stv[tid]=tv_ex[ml]; sq[tid]=q_lm[ml]; }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            float td = 0.f, td2 = 0.f, tdb = 0.f;
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - szx[k], dy = y1 - szy[k], dz = y2 - szz[k];
                const float e = fmaxf(dx*dx + dy*dy + dz*dz + stv[k], 0.f);
                const float da = _shifted_da_fast(e, b2, r0, a0);
                const float qd = sq[k] * da;
                const float bv = bp[(long long)k * (long long)N];
                td += qd; td2 += qd * da; tdb += qd * bv;
            }
            d_s += (double)td; d2_s += (double)td2; db_s += (double)tdb;
        }
        __syncthreads();
    }
    if (valid) { const double pi = (double)p_row[i]; d_s *= pi; d2_s *= pi; db_s *= pi; }
    d_s = _warp_sum_d(d_s); d2_s = _warp_sum_d(d2_s); db_s = _warp_sum_d(db_s);
    if (lane == 0) { wd[wid] = d_s; wd2[wid] = d2_s; wdb[wid] = db_s; }
    __syncthreads();
    if (tid == 0) {
        double sd = 0.0, sd2 = 0.0, sdb = 0.0;
        for (int w = 0; w < 8; ++w) { sd += wd[w]; sd2 += wd2[w]; sdb += wdb[w]; }
        atomicAdd(&sums3[0], sd); atomicAdd(&sums3[1], sd2); atomicAdd(&sums3[2], sdb);
    }
}

extern "C" __global__ void pop_grad_3d_col3(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_lm, const float* __restrict__ B_tgt_T,
    const double* __restrict__ sums3, const double* __restrict__ sw_sb,
    float* __restrict__ out_pt, const int N, const int L, const float b2, const float r0, const float a0
) {
    __shared__ float szx[256], szy[256], szz[256], stv[256], sq[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const double sw = sw_sb[0];
    double mu_d = 0.0, slope_d = 0.0;
    if (sw > 0.0) {
        mu_d = sums3[0] / sw;
        const double m2 = sums3[1] / sw; const double mb = sw_sb[1] / sw; const double mab = sums3[2] / sw;
        const double var_d = fmax(m2 - mu_d * mu_d, 0.0);
        if (var_d > 1e-10 * fmax(m2, 1e-24)) slope_d = (mab - mu_d * mb) / var_d;
    }
    const float mu_a = (float)mu_d, slope = (float)slope_d;
    const float neg_half_inv_n = -0.5f / (float)N;
    const float y0 = valid ? Y[3 * i] : 0.f, y1 = valid ? Y[3 * i + 1] : 0.f, y2 = valid ? Y[3 * i + 2] : 0.f;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) { szx[tid]=Z[3*ml]; szy[tid]=Z[3*ml+1]; szz[tid]=Z[3*ml+2]; stv[tid]=tv_ex[ml]; sq[tid]=q_lm[ml]*neg_half_inv_n; }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - szx[k], dy = y1 - szy[k], dz = y2 - szz[k];
                const float e = fmaxf(dx*dx + dy*dy + dz*dz + stv[k], 0.f);
                const float d2 = fmaxf(e + b2, 1e-12f);
                const float inv_r = rsqrtf(d2); const float r = d2 * inv_r;
                const float inv_a = rsqrtf(r); const float af = r * inv_a;
                const float da = (b2 > 0.f) ? (e / ((r + r0) * (af + a0))) : af;
                const float b = bp[(long long)k * (long long)N];
                const float wp = sq[k] * (b - slope * (da - mu_a)) * (inv_a * inv_r);
                gx += wp * dx; gy += wp * dy; gz += wp * dz;
            }
        }
        __syncthreads();
    }
    if (valid) { out_pt[3 * i] = gx; out_pt[3 * i + 1] = gy; out_pt[3 * i + 2] = gz; }
}

extern "C" __global__ void pop_stats_cc_csr2d(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_n, const float* __restrict__ B_tgt_T, const float* __restrict__ p_n,
    const int* __restrict__ cp, const int* __restrict__ c_off, const int* __restrict__ c_cols,
    double* __restrict__ sums3, const int N, const int L, const int n_comp,
    const float b2, const float r0, const float a0
) {
    __shared__ float szx[512], szy[512], stv[512], sq[512];
    __shared__ double sh_s[384];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int l = tid; l < L; l += blockDim.x) {
        szx[l] = Z[2 * l]; szy[l] = Z[2 * l + 1]; stv[l] = tv_ex[l]; sq[l] = q_n[l];
    }
    const bool use_sh = (n_comp <= 128);
    if (use_sh) {
        const int tot = n_comp * 3;
        for (int k = tid; k < tot; k += blockDim.x) sh_s[k] = 0.0;
    }
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    int ci = -1;
    double d_s = 0.0, d2_s = 0.0, db_s = 0.0;
    if (i < N) {
        ci = cp[i];
        if (ci >= 0 && ci < n_comp) {
            const int j0 = c_off[ci], j1 = c_off[ci + 1];
            const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
            float td = 0.f, td2 = 0.f, tdb = 0.f;
            for (int j = j0; j < j1; ++j) {
                const int l = c_cols[j];
                const float dx = y0 - szx[l], dy = y1 - szy[l];
                const float e = fmaxf(dx * dx + dy * dy + stv[l], 0.f);
                const float da = _shifted_da_fast(e, b2, r0, a0);
                const float qd = sq[l] * da;
                const float bv = B_tgt_T[(long long)l * (long long)N + i];
                td += qd; td2 += qd * da; tdb += qd * bv;
            }
            const double pi = (double)p_n[i];
            d_s = (double)td * pi; d2_s = (double)td2 * pi; db_s = (double)tdb * pi;
        } else {
            ci = -1;
        }
    }
    unsigned int rem = __ballot_sync(0xffffffffu, ci >= 0);
    while (rem != 0u) {
        const int leader = __ffs(rem) - 1;
        const int c_cur = __shfl_sync(0xffffffffu, ci, leader);
        const bool match = (ci == c_cur);
        const double sd = _warp_sum_d(match ? d_s : 0.0);
        const double sd2 = _warp_sum_d(match ? d2_s : 0.0);
        const double sdb = _warp_sum_d(match ? db_s : 0.0);
        if (lane == 0) {
            double* tgt = use_sh ? sh_s : sums3;
            const long long sb = (long long)c_cur * 3;
            atomicAdd(&tgt[sb + 0], sd);
            atomicAdd(&tgt[sb + 1], sd2);
            atomicAdd(&tgt[sb + 2], sdb);
        }
        rem &= ~__ballot_sync(0xffffffffu, match);
    }
    if (use_sh) {
        __syncthreads();
        const int tot = n_comp * 3;
        for (int k = tid; k < tot; k += blockDim.x) {
            if (sh_s[k] != 0.0) atomicAdd(&sums3[k], sh_s[k]);
        }
    }
}

extern "C" __global__ void pop_grad_cc_csr2d(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_n, const float* __restrict__ B_tgt_T,
    const int* __restrict__ cp, const int* __restrict__ c_off, const int* __restrict__ c_cols,
    const double* __restrict__ sums3, const double* __restrict__ sw_sb,
    const float* __restrict__ pt_w, float* __restrict__ out_pt,
    const int N, const int L, const int n_comp, const int accum,
    const float b2, const float r0, const float a0
) {
    __shared__ float szx[512], szy[512], stv[512], sq[512];
    const int tid = threadIdx.x;
    const float neg_half_inv_n = -0.5f / (float)N;
    for (int l = tid; l < L; l += blockDim.x) {
        szx[l] = Z[2 * l]; szy[l] = Z[2 * l + 1]; stv[l] = tv_ex[l]; sq[l] = q_n[l] * neg_half_inv_n;
    }
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    if (i >= N) return;
    const int ci = cp[i];
    if (ci < 0 || ci >= n_comp) {
        if (!accum) { out_pt[2 * i] = 0.f; out_pt[2 * i + 1] = 0.f; }
        return;
    }
    const float pw = (pt_w != nullptr) ? pt_w[i] : 1.f;
    if (pw == 0.f) {
        if (!accum) { out_pt[2 * i] = 0.f; out_pt[2 * i + 1] = 0.f; }
        return;
    }
    const long long sb = (long long)ci * 3;
    const double sw = sw_sb[(long long)ci * 2];
    double mu_d = 0.0, slope_d = 0.0;
    if (sw > 0.0) {
        mu_d = sums3[sb + 0] / sw;
        const double m2 = sums3[sb + 1] / sw;
        const double mb = sw_sb[(long long)ci * 2 + 1] / sw;
        const double mab = sums3[sb + 2] / sw;
        const double var_d = fmax(m2 - mu_d * mu_d, 0.0);
        if (var_d > 1e-10 * fmax(m2, 1e-24)) slope_d = (mab - mu_d * mb) / var_d;
    }
    const float mu_a = (float)mu_d, slope = (float)slope_d;
    const int j0 = c_off[ci], j1 = c_off[ci + 1];
    const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
    float gx = 0.f, gy = 0.f;
    for (int j = j0; j < j1; ++j) {
        const int l = c_cols[j];
        const float dx = y0 - szx[l], dy = y1 - szy[l];
        const float e = fmaxf(dx * dx + dy * dy + stv[l], 0.f);
        const float d2 = fmaxf(e + b2, 1e-12f);
        const float inv_r = rsqrtf(d2); const float r = d2 * inv_r;
        const float inv_a = rsqrtf(r); const float af = r * inv_a;
        const float da = (b2 > 0.f && e < b2) ? (e / ((r + r0) * (af + a0))) : (af - a0);
        const float b = B_tgt_T[(long long)l * (long long)N + i];
        const float wp = sq[l] * (b - slope * (da - mu_a)) * (inv_a * inv_r);
        gx += wp * dx; gy += wp * dy;
    }
    if (accum) { out_pt[2 * i] += pw * gx; out_pt[2 * i + 1] += pw * gy; }
    else { out_pt[2 * i] = pw * gx; out_pt[2 * i + 1] = pw * gy; }
}

extern "C" __global__ void pop_stats_cc_csr_nd(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_n, const float* __restrict__ B_tgt_T, const float* __restrict__ p_n,
    const int* __restrict__ cp, const int* __restrict__ c_off, const int* __restrict__ c_cols,
    double* __restrict__ sums3, const int N, const int D, const int n_comp,
    const float b2, const float r0, const float a0
) {
    __shared__ double sh_s[384];
    const int tid = threadIdx.x;
    const bool use_sh = (n_comp <= 128);
    if (use_sh) {
        const int tot = n_comp * 3;
        for (int k = tid; k < tot; k += blockDim.x) sh_s[k] = 0.0;
        __syncthreads();
    }
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    if (i < N) {
        const int ci = cp[i];
        if (ci >= 0 && ci < n_comp) {
            const int j0 = c_off[ci], j1 = c_off[ci + 1];
            double d_s = 0.0, d2_s = 0.0, db_s = 0.0;
            const long long yb = i * (long long)D;
            for (int j = j0; j < j1; ++j) {
                const int l = c_cols[j];
                const float ql = q_n[l];
                const long long zb = (long long)l * (long long)D;
                float e = tv_ex[l];
                for (int c = 0; c < D; ++c) { const float df = Y[yb + c] - Z[zb + c]; e += df * df; }
                e = fmaxf(e, 0.f);
                const float da = _shifted_da_fast(e, b2, r0, a0);
                const float qd = ql * da; const float bv = B_tgt_T[(long long)l * (long long)N + i];
                d_s += (double)qd; d2_s += (double)(qd * da); db_s += (double)(qd * bv);
            }
            const double pi = (double)p_n[i];
            double* tgt = use_sh ? sh_s : sums3;
            const long long sb = (long long)ci * 3;
            atomicAdd(&tgt[sb + 0], d_s * pi);
            atomicAdd(&tgt[sb + 1], d2_s * pi);
            atomicAdd(&tgt[sb + 2], db_s * pi);
        }
    }
    if (use_sh) {
        __syncthreads();
        const int tot = n_comp * 3;
        for (int k = tid; k < tot; k += blockDim.x) {
            if (sh_s[k] != 0.0) atomicAdd(&sums3[k], sh_s[k]);
        }
    }
}

extern "C" __global__ void pop_grad_cc_csr_nd(
    const float* __restrict__ Y, const float* __restrict__ Z, const float* __restrict__ tv_ex,
    const float* __restrict__ q_n, const float* __restrict__ B_tgt_T,
    const int* __restrict__ cp, const int* __restrict__ c_off, const int* __restrict__ c_cols,
    const double* __restrict__ sums3, const double* __restrict__ sw_sb,
    const float* __restrict__ pt_w, float* __restrict__ out_pt,
    const int N, const int D, const int n_comp, const int accum,
    const float b2, const float r0, const float a0
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int ci = cp[i];
    const long long yb = i * (long long)D;
    if (!accum) { for (int c = 0; c < D; ++c) out_pt[yb + c] = 0.f; }
    if (ci < 0 || ci >= n_comp) return;
    const float pw = (pt_w != nullptr) ? pt_w[i] : 1.f;
    if (pw == 0.f) return;
    const long long sb = (long long)ci * 3;
    const double sw = sw_sb[(long long)ci * 2];
    double mu_d = 0.0, slope_d = 0.0;
    if (sw > 0.0) {
        mu_d = sums3[sb + 0] / sw;
        const double m2 = sums3[sb + 1] / sw;
        const double mb = sw_sb[(long long)ci * 2 + 1] / sw;
        const double mab = sums3[sb + 2] / sw;
        const double var_d = fmax(m2 - mu_d * mu_d, 0.0);
        if (var_d > 1e-10 * fmax(m2, 1e-24)) slope_d = (mab - mu_d * mb) / var_d;
    }
    const float mu_a = (float)mu_d, slope = (float)slope_d;
    const float neg_half_inv_n = -0.5f / (float)N;
    const int j0 = c_off[ci], j1 = c_off[ci + 1];
    for (int j = j0; j < j1; ++j) {
        const int l = c_cols[j];
        const long long zb = (long long)l * (long long)D;
        float e = tv_ex[l];
        for (int c = 0; c < D; ++c) { const float df = Y[yb + c] - Z[zb + c]; e += df * df; }
        e = fmaxf(e, 0.f);
        const float d2 = fmaxf(e + b2, 1e-12f);
        const float inv_r = rsqrtf(d2); const float r = d2 * inv_r;
        const float inv_a = rsqrtf(r); const float af = r * inv_a;
        const float da = (b2 > 0.f && e < b2) ? (e / ((r + r0) * (af + a0))) : (af - a0);
        const float b = B_tgt_T[(long long)l * (long long)N + i];
        const float wp = pw * neg_half_inv_n * q_n[l] * (b - slope * (da - mu_a)) * (inv_a * inv_r);
        for (int c = 0; c < D; ++c) out_pt[yb + c] += wp * (Y[yb + c] - Z[zb + c]);
    }
}
"""

def bary_var_cuda(
    Y: xp.Tensor, Z: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor,
    inv_mass: xp.Tensor, v_out: xp.Tensor, t_var: float = 1.0, b2: float = 0.0,
) -> bool:
    """Fused v_l = t_var * sum_i (B_{il} / mass_l) ||Y_i - Z_l||^2 + b2 on CUDA."""
    if Y.dtype != xp.float32 or Z.dtype != xp.float32 or B_vals.dtype != xp.float32 or v_out.dtype != xp.float32:
        return False
    if lm_idx.dtype != xp.int64 or not (Y.is_contiguous() and Z.is_contiguous() and lm_idx.is_contiguous() and B_vals.is_contiguous() and inv_mass.is_contiguous() and v_out.is_contiguous()):
        return False
    N, D = int(Y.shape[0]), int(Y.shape[1])
    L = int(Z.shape[0])
    K = int(lm_idx.shape[1])
    if N == 0 or L == 0 or K == 0:
        return False
    v_out.zero_()
    blk = (N + 255) // 256
    if L <= 512:
        ok = _launch_ex(_BARY_VAR_SRC, b"bary_var_smem", (Y, Z, lm_idx, B_vals, v_out), (N, L, K, D), blk, 256, fast_math=True)
    else:
        ok = _launch_ex(_BARY_VAR_SRC, b"bary_var_global", (Y, Z, lm_idx, B_vals, v_out), (N, K, D), blk, 256, fast_math=True)
    if not ok:
        return False
    v_out.mul_(inv_mass).mul_(float(t_var)).clamp_min_(0.0)
    if float(b2) != 0.0:
        v_out.add_(float(b2))
    return True


def _compute_sw_sb_cuda(q_lm: xp.Tensor, B_tgt_T: xp.Tensor, p_row: xp.Tensor,
                        comp_pt: xp.Tensor | None, comp_lm: xp.Tensor | None, n_comp: int) -> xp.Tensor:
    """Compute constant (sw, sb) pair per component in float64 when caller omits precomputed sw_sb."""
    dev = q_lm.device
    nc_i = max(1, int(n_comp))
    out = xp.zeros((2 * nc_i,), device=dev, dtype=xp.float64)
    if comp_pt is None or comp_lm is None:
        out[0] = p_row.double().sum() * q_lm.double().sum()
        out[1] = ((q_lm.double().unsqueeze(1) * B_tgt_T.double()).sum(dim=0) * p_row.double()).sum()
        return out.contiguous()
    for ci in range(int(n_comp)):
        rp = comp_pt == ci; rl = comp_lm == ci
        if bool(rp.any().item()) and bool(rl.any().item()):
            pc = p_row[rp].double(); qc = q_lm[rl].double()
            out[2 * ci] = pc.sum() * qc.sum()
            out[2 * ci + 1] = ((qc.unsqueeze(1) * B_tgt_T[rl][:, rp].double()).sum(dim=0) * pc).sum()
    return out.contiguous()


def pop_grad_cuda(
    Y: xp.Tensor, Z: xp.Tensor, tv_ex: xp.Tensor, q_lm: xp.Tensor,
    B_tgt_T: xp.Tensor, p_row: xp.Tensor, sums: xp.Tensor, out_pt: xp.Tensor,
    comp_pt: xp.Tensor | None = None, comp_lm: xp.Tensor | None = None, n_comp: int = 1,
    comp_off: xp.Tensor | None = None, comp_cols: xp.Tensor | None = None,
    b2: float = 1.0, sw_sb: xp.Tensor | None = None,
    pt_w: xp.Tensor | None = None, accum: bool = False, zero_sums: bool = True,
) -> bool:
    """Frozen one-ended whole-patch correlation gradient (col-major (L, N) B_tgt_T, shifted 3-moment + precomputed sw_sb)."""
    if (comp_pt is None) != (comp_lm is None):
        return False
    if Y.dtype != xp.float32 or Z.dtype != xp.float32 or B_tgt_T.dtype != xp.float32 or out_pt.dtype != xp.float32:
        return False
    if tv_ex.dtype != xp.float32 or q_lm.dtype != xp.float32 or p_row.dtype != xp.float32 or sums.dtype != xp.float64:
        return False
    N, D = int(Y.shape[0]), int(Y.shape[1])
    L = int(Z.shape[0])
    if N == 0 or L == 0 or B_tgt_T.shape != (L, N) or out_pt.shape != (N, D):
        return False
    if tv_ex.shape != (L,) or q_lm.shape != (L,) or p_row.shape != (N,):
        return False
    if not (Y.is_contiguous() and Z.is_contiguous() and tv_ex.is_contiguous() and q_lm.is_contiguous() and B_tgt_T.is_contiguous() and p_row.is_contiguous() and out_pt.is_contiguous() and sums.is_contiguous()):
        return False
    nc_eff = max(1, int(n_comp))
    if sums.numel() < 3 * nc_eff:
        return False
    if sw_sb is None:
        sw_sb = _compute_sw_sb_cuda(q_lm, B_tgt_T, p_row, comp_pt, comp_lm, int(n_comp))
    elif sw_sb.dtype != xp.float64 or not sw_sb.is_contiguous() or sw_sb.numel() < 2 * nc_eff:
        return False
    if zero_sums:
        sums.zero_()
    b2_f = max(float(b2), 0.0)
    r0_f = float(b2_f ** 0.5)
    a0_f = float(r0_f ** 0.5)
    blk = (N + 255) // 256
    if comp_pt is not None and comp_lm is not None:
        nc_i = int(n_comp)
        if nc_i <= 0:
            out_pt.zero_(); return True
        if comp_pt.dtype != xp.int32 or comp_lm.dtype != xp.int32 or comp_pt.shape != (N,) or comp_lm.shape != (L,) or not (comp_pt.is_contiguous() and comp_lm.is_contiguous()):
            return False
        if comp_off is None or comp_cols is None:
            return False
        if comp_off.dtype != xp.int32 or comp_cols.dtype != xp.int32 or comp_off.shape != (nc_i + 1,) or not (comp_off.is_contiguous() and comp_cols.is_contiguous()):
            return False
        ptw_arg: xp.Tensor | None = None
        if pt_w is not None:
            if pt_w.dtype != xp.float32 or pt_w.numel() != N or not pt_w.is_contiguous():
                return False
            ptw_arg = pt_w
        acc_i = 1 if accum else 0
        if D == 2 and L <= 512:
            if not _launch_ex(_POP_GRAD_COL_SRC, b"pop_stats_cc_csr2d", (Y, Z, tv_ex, q_lm, B_tgt_T, p_row, comp_pt, comp_off, comp_cols, sums), (N, L, nc_i, b2_f, r0_f, a0_f), blk, 256, fast_math=True):
                return False
            return bool(_launch_ex(_POP_GRAD_COL_SRC, b"pop_grad_cc_csr2d", (Y, Z, tv_ex, q_lm, B_tgt_T, comp_pt, comp_off, comp_cols, sums, sw_sb, ptw_arg, out_pt), (N, L, nc_i, acc_i, b2_f, r0_f, a0_f), blk, 256, fast_math=True))
        if not _launch_ex(_POP_GRAD_COL_SRC, b"pop_stats_cc_csr_nd", (Y, Z, tv_ex, q_lm, B_tgt_T, p_row, comp_pt, comp_off, comp_cols, sums), (N, D, nc_i, b2_f, r0_f, a0_f), blk, 256, fast_math=True):
            return False
        return bool(_launch_ex(_POP_GRAD_COL_SRC, b"pop_grad_cc_csr_nd", (Y, Z, tv_ex, q_lm, B_tgt_T, comp_pt, comp_off, comp_cols, sums, sw_sb, ptw_arg, out_pt), (N, D, nc_i, acc_i, b2_f, r0_f, a0_f), blk, 256, fast_math=True))
    if D == 2:
        if not _launch_ex(_POP_GRAD_COL_SRC, b"pop_stats_2d_col3", (Y, Z, tv_ex, q_lm, B_tgt_T, p_row, sums), (N, L, b2_f, r0_f, a0_f), blk, 256, fast_math=True):
            return False
        return bool(_launch_ex(_POP_GRAD_COL_SRC, b"pop_grad_2d_col3", (Y, Z, tv_ex, q_lm, B_tgt_T, sums, sw_sb, out_pt), (N, L, b2_f, r0_f, a0_f), blk, 256, fast_math=True))
    if D == 3:
        if not _launch_ex(_POP_GRAD_COL_SRC, b"pop_stats_3d_col3", (Y, Z, tv_ex, q_lm, B_tgt_T, p_row, sums), (N, L, b2_f, r0_f, a0_f), blk, 256, fast_math=True):
            return False
        return bool(_launch_ex(_POP_GRAD_COL_SRC, b"pop_grad_3d_col3", (Y, Z, tv_ex, q_lm, B_tgt_T, sums, sw_sb, out_pt), (N, L, b2_f, r0_f, a0_f), blk, 256, fast_math=True))
    return False


_BARY_MOM_SRC = r"""
extern "C" __global__ void bary_mom_smem(
    const float* __restrict__ Y, const long long* __restrict__ lm_idx, const float* __restrict__ B_vals,
    double* __restrict__ mom, const int N, const int M, const int K, const int D
) {
    __shared__ double sm[512 * 5];
    const int tid = threadIdx.x;
    const int stride = D + 2;
    const int tot = M * stride;
    for (int t = tid; t < tot; t += blockDim.x) sm[t] = 0.0;
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    if (i < N) {
        const long long* id_row = lm_idx + i * K;
        const float* bw_row = B_vals + i * K;
        const float* yi = Y + i * D;
        double y2 = 0.0;
        for (int d = 0; d < D; ++d) { const double yd = (double)yi[d]; y2 += yd * yd; }
        for (int k = 0; k < K; ++k) {
            const double w = (double)bw_row[k];
            const int base = (int)id_row[k] * stride;
            for (int d = 0; d < D; ++d) atomicAdd(&sm[base + d], w * (double)yi[d]);
            atomicAdd(&sm[base + D], w * y2);
            atomicAdd(&sm[base + D + 1], w);
        }
    }
    __syncthreads();
    for (int t = tid; t < tot; t += blockDim.x) {
        const double v = sm[t];
        if (v != 0.0) atomicAdd(&mom[t], v);
    }
}

extern "C" __global__ void bary_mom_fin(
    const double* __restrict__ mom, const float* __restrict__ inv_mass,
    float* __restrict__ Z_out, float* __restrict__ v_out,
    const int M, const int D, const float t_var, const float b2
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int stride = D + 2;
    const double sw = mom[m * stride + D + 1];
    const double im = (sw > 1e-12) ? (1.0 / sw) : (double)inv_mass[m];
    double z2 = 0.0;
    for (int d = 0; d < D; ++d) {
        const double zd = mom[m * stride + d] * im;
        Z_out[m * D + d] = (float)zd;
        z2 += zd * zd;
    }
    const double v = fmax(mom[m * stride + D] * im - z2, 0.0);
    v_out[m] = (float)(v * (double)t_var + (double)b2);
}
"""


def bary_moments_cuda(
    Y: xp.Tensor, lm_idx: xp.Tensor, B_vals: xp.Tensor, inv_mass: xp.Tensor,
    mom_buf: xp.Tensor, Z_out: xp.Tensor, v_out: xp.Tensor,
    t_var: float = 1.0, b2: float = 0.0,
) -> bool:
    """Fused 1-pass float64 smem centroid + parallel-axis variance (M <= 512, D <= 3); falls back cleanly otherwise."""
    N, D = int(Y.shape[0]), int(Y.shape[1])
    M = int(inv_mass.shape[0])
    K = int(lm_idx.shape[1])
    if M > 512 or D > 3 or N == 0 or M == 0:
        return False
    if Y.dtype != xp.float32 or B_vals.dtype != xp.float32 or inv_mass.dtype != xp.float32 or Z_out.dtype != xp.float32 or v_out.dtype != xp.float32 or lm_idx.dtype != xp.int64 or mom_buf.dtype != xp.float64:
        return False
    if mom_buf.numel() < M * (D + 2) or Z_out.shape != (M, D) or v_out.shape != (M,):
        return False
    if not (Y.is_contiguous() and lm_idx.is_contiguous() and B_vals.is_contiguous() and inv_mass.is_contiguous() and mom_buf.is_contiguous() and Z_out.is_contiguous() and v_out.is_contiguous()):
        return False
    mom_buf.zero_()
    if not _launch_ex(_BARY_MOM_SRC, b"bary_mom_smem", (Y, lm_idx, B_vals, mom_buf), (N, M, K, D), (N + 255) // 256, 256, fast_math=True):
        return False
    return bool(_launch_ex(_BARY_MOM_SRC, b"bary_mom_fin", (mom_buf, inv_mass, Z_out, v_out), (M, D, float(t_var), float(b2)), (M + 255) // 256, 256, fast_math=True))
