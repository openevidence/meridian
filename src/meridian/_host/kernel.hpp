// The similarity of two rows on a map, K = s^-a with s = 1 + d^2 / a and
// a = 3 / 2, and the share q = 1 / s of it that is held (see _kernel.py).
#pragma once
#include "array.hpp"
#include "packet.hpp"
#if defined(__GNUC__)
#define MERIDIAN_INLINE __attribute__((always_inline)) inline
#else
#define MERIDIAN_INLINE inline
#endif
namespace meridian::kernel {
constexpr float tail=1.5f,flat=1.f/tail;

// The Taylor polynomials of s^-3/2 and s^-5/2 at T, over their values
// there, w = 1 - s / T: the open part within the range of direct pairs.
// Of degree 3 and 2 (see DEGREE in _mesh_cpu.py).
// Each type of register has its own, compiled for the processors that have it.
#define MERIDIAN_TAYLOR(T) \
MERIDIAN_INLINE T taylor1(T w) { return 1.f+w*(1.5f+w*(1.875f+w*2.1875f)); } \
MERIDIAN_INLINE T taylor2(T w) { return 1.f+w*(2.5f+w*4.375f); }

struct Likeness { float k,q; };
MERIDIAN_INLINE Likeness cauchy(float s) { float q=1.f/s; return {q*std::sqrt(q),q}; }
MERIDIAN_TAYLOR(float)

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
struct Likeness16 { __m512 k,q; };
struct Likeness8 { __m256 k,q; };
// One Newton step from 14 bits of the reciprocal root: no division.
MERIDIAN_INLINE Likeness16 cauchy(__m512 s) {
    __m512 r=_mm512_rsqrt14_ps(s);
    r=r*(1.5f-.5f*s*r*r);
    __m512 q=r*r;
    return {r*q,q};
}
MERIDIAN_INLINE Likeness8 cauchy(__m256 s) {
    __m256 q=1.f/s;
    return {q*_mm256_sqrt_ps(q),q};
}
MERIDIAN_TAYLOR(__m512)
#pragma GCC pop_options
#endif
#undef MERIDIAN_TAYLOR
} // namespace meridian::kernel
