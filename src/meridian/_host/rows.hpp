// Fused host reductions over rows. A worker retains at most four full
// projection rows and two prefix buffers, independent of input length.
// Preserve the separate formulas used by Lloyd assignment (compare before
// adding the common norm), inverted lists (double, then round to float) and
// barycentric membership (round norms first, clamp before selection).
#pragma once
#include "metric.hpp"
#include "search.hpp"
namespace meridian::rows {
using places::Key;
template<class T,bool soft=false> static bool centers(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].cols(),k=a[4].present()?a[4].cols():0;
    require(m>0 && m<=INT32_MAX/4 && d>0 && k<=m);
    const auto x=a[0].mat<T>(n,d),w=a[1].mat<T>(d,m),offset=a[2].read<T>(m);
    auto label=a[3].opt_out<I>(n);
    auto ids=k?a[4].dest<I>(n,k):nullptr;
    auto out=a[5].opt_out<float>(I(n)*max(k,1));
    require(soft ? (ids && out && !label) : (label && (!k || !out)));
    I length=I(m)+64;
    auto scratch_=scratch<T>(a.threads,4*length);
    auto pool=scratch<Key>(a.threads,2*length);
    int invalid=0;
    #pragma omp parallel num_threads(a.threads) reduction(|:invalid)
    {
        auto block=scratch_.get()+I(omp_get_thread_num())*4*length;
        auto keys=pool.get()+I(omp_get_thread_num())*2*length;
        #pragma omp for schedule(static)
        for(I i=0;i<n;i+=4) {
            int count=int(min(I(4),I(n)-i));
            stripe(x+i*d,w,block,d,m,count);
            for(int r=0;r<count;r++){
                I at=i+r;
                T norm=contiguous_sum<T>(d,[&](int j){T v=x[at*d+j];return v*v;});
                auto scores=block+I(r)*m;
                if constexpr(!soft) {
                    Key root=~Key(0);
                    #pragma omp simd reduction(min:root) reduction(|:invalid)
                    for(int j=0;j<m;j++) {
                        T v=-2*scores[j]+offset[j];
                        if constexpr(std::is_same_v<T,double>) {
                            v+=norm;
                            if(v>std::numeric_limits<float>::max())v=INFINITY;
                        }
                        invalid|=std::isnan(v);
                        float value=float(v);
                        scores[j]=value;
                        root=min(root,search::order(value,j));
                    }
                    int col=int(U(root));
                    label[at]=col;
                    if(out)out[at]=float(scores[col]);
                    if(!k)continue;
                    scores[col]=-1;
                }
                #pragma omp simd
                for(int j=0;j<m;j++){
                    float v=soft?max(float(norm+offset[j]-2*scores[j]),0.f):float(scores[j]);
                    scores[j]=v;
                    keys[j]=search::order(v,j);
                }
                #if MERIDIAN_PACKET
                if(__builtin_cpu_supports("x86-64-v4"))prefix64::top(keys,keys+length,m,k);
                else
                #endif
                std::partial_sort(keys,keys+k,keys+m);
                for(int j=0;j<k;j++){
                    int b=int(U(keys[j]));ids[at*k+j]=b;
                    if constexpr(soft) out[at*k+j]=float(scores[b]);
                }
            }
        }
    }
    return !invalid;
}
static void moments(const Call& a){
    int n=a[0].rows(),m=a[2].rows();auto x=a[0].xy(n);auto piece=a[1].read<int>(n);
    auto counts=a[2].read<I>(m);auto center=a[3].out_xy(m);auto spread=a[4].write<float>(m);
    std::fill_n(center,m,XY{});std::fill_n(spread,m,0.f);
    for(int i=0;i<n;i++){
        require(U(piece[i])<U(m));
        auto& c=center[piece[i]];c.x+=x[i].x;c.y+=x[i].y;}
    for(int j=0;j<m;j++){require(counts[j]>0);float v=counts[j];center[j].x/=v;center[j].y/=v;}
    for(int i=0;i<n;i++){
        int j=piece[i];auto c=center[j];spread[j]+=sq(x[i].x-c.x)+sq(x[i].y-c.y);
    }
    for(int j=0;j<m;j++)spread[j]/=float(counts[j]);
}
static void project(const Call& a){
    int n=a[0].rows(),m=a[0].cols();
    auto x=a[0].mat<float>(n,m); auto c=a[1].read<int>(n);int nc=a[2].rows();
    auto low=a[2].read<float>(nc),scale=a[3].read<float>(nc);auto u=a[4].dest<float>(n,m);
    for(int i=0;i<n;i++)require(max(0,c[i])<nc);
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<n;i++){
        int t=max(0,c[i]);float a=low[t],b=scale[t];
        #pragma omp simd
        for(int j=0;j<m;j++)u[I(i)*m+j]=max(x[I(i)*m+j]-a,0.f)*b;
    }
}
static bool execute(Name name,const Call& a){
    if(name=="nearest_patch")return centers<float>(a);
    if(name=="soft_assign")return centers<float,true>(a);
    if(name=="center_prefix")return centers<double>(a);
    if(name=="component_moments")moments(a);
    else if(name=="warp_input")project(a);
    else return false;
    return true;
}
}
