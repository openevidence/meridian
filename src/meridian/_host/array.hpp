// Small array ABI shared by all host operators. Python owns inputs and
// outputs. Numerical loops do not call Python and never retain their buffers.
#pragma once
#include <Python.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <cstring>
#include <omp.h>

namespace meridian {
using std::size_t;
using std::min;
using std::max;
using std::vector;
using Name = std::string_view;
using I = std::int64_t;
using U = std::uint32_t;
using Code = std::uint16_t;
using Byte = std::uint8_t;
struct XY { float x, y; };

// Layout mismatch means the portable kernel is required. Memory or
// arithmetic errors are propagated, not retried under another algorithm,
// and so is a call without all of its arrays or numbers: it is wrong.
struct Layout {};
inline void require(bool ok) { if (!ok) throw Layout{}; }
inline void given(bool ok) { if (!ok) throw std::invalid_argument("a CPU kernel was called without all of its arrays or numbers"); }
inline int num(I i) { require(i >= 0 && i <= INT32_MAX); return int(i); }
inline I product(I a, I b) {
    require(a >= 0 && b >= 0 && (b == 0 || a <= INT64_MAX / b));
    return a*b;
}
inline int parts(int n) { return min(64, 1+n/128); }
inline int cut(int n, int p, int total) { return int(I(n)*p/total); }
inline int ceil_div(int a, int b) { return a/b + (a%b != 0); }
inline float sq(float x) { return x*x; }
inline float weight(Code code) { return sq(float(code)*(1.f/65535.f)); }
inline constexpr double pi = std::numbers::pi;

// At most one small borrowed Py_buffer per array. A None stands for an
// absent tensor; an empty array has its own shape, not another sentinel.
struct Buffer {
    Py_buffer view{};
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (view.obj) PyBuffer_Release(&view); }
    bool present() const { return view.obj != nullptr; }
    int ndim() const { return present() ? view.ndim : -1; }
    I axis(int i) const { require(0 <= i && i < ndim()); return view.shape[i]; }
    int rows() const { return num(axis(0)); }
    int cols() const { return num(axis(1)); }
    I count() const { return present() ? view.len / view.itemsize : 0; }
    void get(PyObject* item) {
        if(item == Py_None) return;
        if(PyObject_GetBuffer(item,&view,PyBUF_STRIDES|PyBUF_FORMAT) < 0) {
            PyErr_Clear(); throw Layout{};
        }
        require(view.format && view.itemsize > 0 && PyBuffer_IsContiguous(&view,'C'));
    }
    template<class T> bool type() const {
        if(!present() || !view.format || view.itemsize != sizeof(T)) return false;
        const char* fmt = view.format;
        if(*fmt == '=' || *fmt == '@') ++fmt;
        if(!*fmt || fmt[1]) return false;
        if constexpr(std::is_same_v<T,float>) return *fmt == 'f';
        if constexpr(std::is_same_v<T,double>) return *fmt == 'd';
        if constexpr(std::is_same_v<T,I>) return *fmt == 'q' || *fmt == 'l';
        if constexpr(std::is_same_v<T,int>) return *fmt == 'i' || *fmt == 'l';
        if constexpr(std::is_same_v<T,U>) return *fmt == 'I' || *fmt == 'L';
        if constexpr(std::is_same_v<T,Code>) return *fmt == 'h' || *fmt == 'H';
        if constexpr(std::is_same_v<T,Byte>) return *fmt == 'B' || *fmt == '?';
        return false;
    }
    template<class T> T* ptr(I n, bool write) const {
        require(type<T>() && n >= 0 && count() >= n && (!write || !view.readonly));
        require(reinterpret_cast<uintptr_t>(view.buf)%alignof(T) == 0);
        return static_cast<T*>(view.buf);
    }
    template<class T> const T* read(I n) const { return ptr<T>(n,false); }
    template<class T> T* write(I n) const { return ptr<T>(n,true); }
    template<class T> const T* opt(I n) const { return present()?read<T>(n):nullptr; }
    template<class T> T* opt_out(I n) const { return present()?write<T>(n):nullptr; }
    template<class T> const T* mat(I m, I n) const {
        require(ndim() == 2 && axis(0) == m && axis(1) == n);
        return read<T>(product(m,n));
    }
    template<class T> T* dest(I m, I n) const {
        require(ndim() == 2 && axis(0) == m && axis(1) == n);
        return write<T>(product(m,n));
    }
    const XY* xy(I n) const { return reinterpret_cast<const XY*>(mat<float>(n,2)); }
    XY* out_xy(I n) const { return reinterpret_cast<XY*>(dest<float>(n,2)); }
    const XY* optional_xy(I n) const { return present() ? xy(n) : nullptr; }
    XY* optional_out_xy(I n) const { return present() ? out_xy(n) : nullptr; }
};

struct Call {
    std::unique_ptr<Buffer[]> data;
    vector<double> values;
    int size, threads;
    Call(PyObject* arrays,PyObject* scalars,int workers) : threads(workers) {
        require(PyTuple_Check(arrays) && PyTuple_Check(scalars) && workers > 0);
        size = num(PyTuple_Size(arrays));
        data.reset(new Buffer[size]);
        for (int i=0;i<size;i++) data[i].get(PyTuple_GetItem(arrays,i));
        for (int i=0;i<PyTuple_Size(scalars);i++) {
            double x=PyFloat_AsDouble(PyTuple_GetItem(scalars,i));
            if (x == -1 && PyErr_Occurred()) { PyErr_Clear(); throw Layout{}; }
            values.push_back(x);
        }
    }
    const Buffer& operator[](int i) const { given(i>=0 && i<size); return data[i]; }
    double d(unsigned i) const { given(i<values.size()); return values[i]; }
    float f(unsigned i) const { return float(d(i)); }
    int n(unsigned i) const {
        double x=d(i);
        require(x>=0 && x<=INT32_MAX && x==std::floor(x));
        return int(x);
    }
};

// Allocate potentially large scratch outside OpenMP regions. Allocation
// failure then crosses the Python boundary as MemoryError, never abort().
template<class T> std::unique_ptr<T[]> scratch(I rows,I cols) {
    return std::make_unique_for_overwrite<T[]>(product(rows,cols));
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define MERIDIAN_MULTIVERSION __attribute__((target_clones("arch=x86-64-v4","arch=x86-64-v3","default")))
#else
#define MERIDIAN_MULTIVERSION
#endif
} // namespace meridian
