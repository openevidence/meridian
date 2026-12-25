"""Optional CUDA kernels shared by chart and streaming atlas searches."""
from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import torch


def _checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"MERIDIAN CUDA: {status}")
    if values:
        return values[0]


def _compile(arch: str, source: str, fast_math: bool) -> np.ndarray:
    """PTX of all kernels in this source."""
    from cuda.bindings import nvrtc

    options = [f"--gpu-architecture=compute_{arch}".encode()] + ([b"--use_fast_math"] if fast_math else [])
    prog = _checked(nvrtc.nvrtcCreateProgram(source.encode(), b"meridian.cu", 0, [], []))
    try:
        _checked(nvrtc.nvrtcCompileProgram(prog, len(options), options))
        ptx = bytes(_checked(nvrtc.nvrtcGetPTXSize(prog)))
        _checked(nvrtc.nvrtcGetPTX(prog, ptx))
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(prog))
    return np.frombuffer(ptx, dtype=np.uint8)


_AHEAD: dict = {}      # compilations that other threads do or have done


def _key(device: int, source: str, fast_math: bool) -> tuple:
    major, minor = torch.cuda.get_device_capability(device)
    return f"{major}{minor}", source, fast_math


def compile_ahead(device: int, sources) -> None:
    """Starts to compile kernels, given as (source, fast_math), in other threads, while this one prepares the data for them."""
    todo = [key for key in (_key(device, *s) for s in sources) if key not in _AHEAD]
    if todo:
        pool = ThreadPoolExecutor(min(4, os.cpu_count() or 1), thread_name_prefix="meridian-compile")
        _AHEAD.update({key: pool.submit(_compile, *key) for key in todo})
        pool.shutdown(wait=False)


@lru_cache(None)
def _module(device: int, source: str, fast_math: bool):
    from cuda.bindings import driver

    key = _key(device, source, fast_math)
    return _checked(driver.cuModuleLoadData(_AHEAD[key].result() if key in _AHEAD else _compile(*key)))


@lru_cache(None)
def _compiled(device, source, name, fast_math):
    from cuda.bindings import driver

    module = _module(device, source, fast_math)
    return module, _checked(driver.cuModuleGetFunction(module, name))


def launch(source, name, tensors, integers, blocks, threads, *, fast_math=False):
    """Launch on the current PyTorch stream; return False without CUDA bindings."""
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
    except ImportError:
        return False
    dev = tensors[0].device
    assert all(t.is_contiguous() and t.device == dev for t in tensors)
    with torch.cuda.device(dev):
        _, kernel = _compiled(dev.index, source, name, fast_math)
        args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
        args.extend(ctypes.c_int(value) for value in integers)
        pointers = np.array([ctypes.addressof(a) for a in args], dtype=np.uintp)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _checked(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                       stream, pointers.ctypes.data, 0))
    return True


_SELECT = r"""
constexpr int L = 4;
constexpr unsigned MASK = 0xffffffffu;
// Integer comparison preserves the order of signed floats, including
// negative squared distances caused by cancellation before the final clamp.
struct Candidate {
    unsigned key;
    unsigned col;
    __device__ bool before(const Candidate &other) const {
        return key < other.key || (key == other.key && col < other.col);
    }
};

__device__ unsigned sortable(float value) {
    unsigned bits = __float_as_uint(value);
    return bits ^ ((bits & 0x80000000u) ? MASK : 0x80000000u);
}

__device__ float unsort(unsigned key) {
    return __uint_as_float(key ^ ((key & 0x80000000u) ? 0x80000000u : MASK));
}

// A short sorted queue per lane, refilled only when exhausted. The queue
// size affects work, not recall: all k winners may belong to one lane.
__device__ void scan(const float* dot, const float* ref, float norm,
                     int n, int self, Candidate after, Candidate* queue) {
    #pragma unroll
    for (int i=0; i<L; ++i) queue[i] = {MASK, MASK};
    for (int j = threadIdx.x & 31; j < n; j += 32) {
        if (j == self) continue;
        float x = -2.f * dot[j];
        float d = self >= 0 ? __fadd_rn(__fadd_rn(x, norm), ref[j])
                            : __fadd_rn(__fadd_rn(x, ref[j]), norm);
        Candidate c = {sortable(d), (unsigned)j};
        if (!after.before(c)) continue;
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            Candidate previous = queue[i];
            if (c.before(previous)) { queue[i] = c; c = previous; }
        }
    }
}
extern "C" __global__ void select_rows(const float* dots, const float* norms,
        const float* refs, float* values, long long* indices,
        int rows, int height, int width, int k, int chart) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    const float* dot = dots + (long long)row * width;
    const float* ref = refs + (long long)(row / height) * width;
    const float norm = norms[row];
    const int self = chart ? row % height : -1;
    Candidate queue[L];
    scan(dot, ref, norm, width, self, {0,0}, queue);
    int pop = 0; unsigned out_key = 0, out_col = 0;
    for (int t = 0; t < k; ++t) {
        // Lexicographic minimum (distance, column) across the whole warp.
        unsigned best = __reduce_min_sync(MASK,queue[0].key);
        unsigned col = __reduce_min_sync(MASK,queue[0].key == best ? queue[0].col : MASK);
        if (lane == t) { out_key = best; out_col = col; }
        if (queue[0].col == col) {
            if (++pop == L && t+1 < k) {
                scan(dot, ref, norm, width, self, queue[0], queue);
                pop = 0;
            } else {
                #pragma unroll
                for (int i = 0; i+1 < L; ++i) queue[i] = queue[i+1];
                queue[L-1] = {MASK,MASK};
            }
        }
    }
    if (lane < k) {
        const long long out_pos = (long long)row * k + lane;
        values[out_pos] = unsort(out_key);
        indices[out_pos] = out_col;
    }
}
"""


def squared_topk(dots, query_norm, ref_norm, k, *, diagonal=False):
    """Finish the squared distances and select exact neighbors in each block.

    Consumes the dot-product buffer. The CUDA path uses one warp per row
    and needs hardware warp reductions; otherwise keep the tensor path.
    """
    batches, height, width = dots.shape
    if (dots.is_cuda and torch.version.cuda and 0 < k <= 32 and dots.numel()
            and torch.cuda.get_device_capability(dots.device)[0] >= 8
            and all(t.is_contiguous() and t.device == dots.device and t.dtype == torch.float32
                    for t in (dots, query_norm, ref_norm))):
        assert query_norm.shape == (batches, height) and ref_norm.shape == (batches, width)
        assert (not diagonal or width == height) and k + int(diagonal) <= width
        n = batches * height
        values = dots.new_empty((batches, height, k))
        ids = torch.empty_like(values, dtype=torch.long)
        if launch(_SELECT, b"select_rows", (dots, query_norm, ref_norm, values, ids),
                  (n, height, width, k, int(diagonal)), (n+3)//4, 128):
            return values, ids
    dots.mul_(-2)
    if diagonal:
        dots.add_(query_norm[:, :, None]).add_(ref_norm[:, None, :])
        dots.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    else:
        dots.add_(ref_norm[:, None, :]).add_(query_norm[:, :, None])
    return dots.topk(k, largest=False)
