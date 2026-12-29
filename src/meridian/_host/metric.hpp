// Center distances and sparse patch projections. Accumulator precision
// and traversal order match the portable host operations.
#pragma once
#include "linear.hpp"
#include "pairwise.hpp"
namespace meridian::metric {
template<class T> static void distances(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].cols();
    bool root=a.n(0);
    const auto x=a[0].mat<T>(n,d),z=a[1].mat<T>(d,m),offset=a[2].read<T>(m);
    auto result=a[3].dest<float>(n,m);
    auto panel=scratch<T>(a.threads,I(m)*4);
    #pragma omp parallel num_threads(a.threads)
    {
        auto block=panel.get()+I(omp_get_thread_num())*m*4;
        #pragma omp for schedule(static)
        for(I i=0;i<n;i+=4) {
            int count=int(min(I(n)-i,I(4)));
            stripe(x+i*d,z,block,d,m,count);
            for(int r=0;r<count;r++) {
                T norm=contiguous_sum<T>(d,[&](int j){T v=x[(i+r)*d+j];return v*v;});
                #pragma omp simd
                for(int j=0;j<m;j++) {
                    T v=(-2*block[I(r)*m+j]+offset[j])+norm;
                    if(root) v=std::sqrt(max(v,T(0)));
                    // A finite double distance need not fit into a float.
                    // Infinity is the original far-query sentinel.
                    if constexpr(std::is_same_v<T,double>) {
                        if(v>std::numeric_limits<float>::max()) v=INFINITY;
                    }
                    result[(i+r)*m+j]=float(v);
                }
            }
        }
    }
}

static void exterior(const Call& a) {
    int n=a[0].rows();auto y=a[0].xy(n),limits=a[1].xy(2);
    auto out=a[2].write<Byte>(n); XY lo=limits[0],hi=limits[1];
    #pragma omp parallel for simd num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        auto p=y[i];
        out[i]=(p.x<lo.x)|(p.x>hi.x)|(p.y<lo.y)|(p.y>hi.y);
    }
}

static void center_scale(const Call& a) {
    int n=a[0].rows();require(n>0);
    auto y=a[0].out_xy(n);float weight=a.f(0);
    XY mean{};
    // The two columns are strided: NumPy reduces in row order, then
    // divides by the exact integer row count, rounding to the input type.
    for(int i=0;i<n;i++) { mean.x+=y[i].x;mean.y+=y[i].y; }
    mean.x=float(double(mean.x)/n);mean.y=float(double(mean.y)/n);
    #pragma omp parallel for simd num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) y[i]={(y[i].x-mean.x)*weight,(y[i].y-mean.y)*weight};
}

static void collect(const Call& a) {
    int n=a[0].rows(),k=a[0].cols(),m=a[3].rows();
    auto ids=a[0].mat<I>(n,k);auto b=a[1].mat<float>(n,k), x=a[2].read<float>(n);
    auto total=a[3].write<double>(m);
    for(I i=0;i<I(n)*k;i++) require(ids[i]>=0 && ids[i]<m);
    for(int i=0;i<n;i++) for(int j=0;j<k;j++) {
        I p=I(i)*k+j;
        total[ids[p]]+=b[p]*x[i];
    }
}
// The weight of a row, in place of the last one: half of the way to where it
// is pushed as its patches say if all the reach of the kernel were filled
// (see PatchBalance).
static void weigh(const Call& a) {
    int n=a[0].rows(),k=a[0].cols(),m=a[2].rows();
    auto ids=a[0].mat<I>(n,k); auto b=a[1].mat<float>(n,k),x=a[2].read<float>(m),load=a[3].read<float>(n),count=a[4].read<float>(n);
    auto weight=a[5].write<float>(n); const float even=a.f(0);
    for(I i=0;i<I(n)*k;i++) require(ids[i]>=0 && ids[i]<m);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        const float mean=contiguous_sum<float>(k,[&](int j) {
            I p=I(i)*k+j;return b[p]*x[ids[p]];
        });
        weight[i]*=std::exp(mean)*std::sqrt(even*max(count[i],1e-30f)/max(load[i],1e-30f));
    }
}

static bool bounds(const Call& a) {
    int n=a[0].rows();require(n>0);
    auto v=a[0].xy(n);auto out=a[1].write<float>(4);
    float left=INFINITY,bottom=INFINITY,right=-INFINITY,top=-INFINITY;
    int invalid=0;
    #pragma omp parallel for simd schedule(static) num_threads(a.threads) \
            reduction(min:left,bottom) reduction(max:right,top) reduction(|:invalid)
    for(int i=0;i<n;i++) {
        float x=v[i].x,y=v[i].y;
        invalid|=!std::isfinite(x) || !std::isfinite(y);
        left=min(x,left); bottom=min(y,bottom);
        right=max(x,right); top=max(y,top);
    }
    if(invalid) return false;
    out[0]=left;out[1]=bottom;out[2]=right;out[3]=top;
    return true;
}

static bool execute(Name name,const Call& a) {
    if(name=="bounds") return bounds(a);
    if(name=="center_distances") {
        if(a[0].type<float>()) distances<float>(a);else distances<double>(a);
    } else if(name=="exterior") exterior(a);
    else if(name=="scale_centered") center_scale(a);
    else if(name=="collect_potential") collect(a);
    else if(name=="weigh") weigh(a);
    else return false;
    return true;
}
} // namespace meridian::metric
