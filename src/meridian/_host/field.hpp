// Cubic assignment and interpolation on a finite section of the original
// lattice. The shifted origin never changes the physical coordinates.
#pragma once
#include "array.hpp"
#include "packet.hpp"

namespace meridian::field {
using Four=std::array<float,4>;
inline Four spline(float f) {
    float ff=f*f,fff=ff*f,c=1.f/6.f;
    return {(1-3*f+3*ff-fff)*c,(4-6*ff+3*fff)*c,(1+3*f+3*ff-3*fff)*c,fff*c};
}
inline Four deriv(float f) {
    float ff=f*f;
    return {-.5f*(1-2*f+ff),-2*f+1.5f*ff,.5f*(1+2*f-3*ff),.5f*ff};
}
struct Origin {
    float x,y,inv;
    int dx,dy,m,n;
    Origin(const Buffer& box,int xoff,int yoff,int rows,int cols):
        dx(xoff),dy(yoff),m(rows),n(cols) {
        auto d=box.read<float>(3);
        x=d[0];y=d[1];inv=1.f/d[2];
        require(m>=4 && n>=4 && dx<=INT32_MAX-m && dy<=INT32_MAX-n);
    }
    XY map(XY a) const { return {(a.x-x)*inv,(a.y-y)*inv}; }
    bool contains(XY r) const {
        return r.x>=dx+1 && r.y>=dy+1 && r.x<dx+m-2 && r.y<dy+n-2;
    }
    I offset(XY r) const { return I(int(r.x)-dx-1)*n+int(r.y)-dy-1; }
    inline float value(XY r,const float* field) const {
        Four wx=spline(r.x-int(r.x)),wy=spline(r.y-int(r.y));
        const float* point=field+offset(r); float pivot=point[n+1],v=0;
        for(int i=0;i<4;i++) {
            float s=0;
            for(int j=0;j<4;j++) s+=wy[j]*(point[I(i)*n+j]-pivot);
            v+=wx[i]*s;
        }
        return v+pivot;
    }
};

// Stable bucket order within each strip, including at worker boundaries.
// A point reaches at most two lines to the right, one to the left. All
// strips of one parity can therefore be assigned without atomic writes.
struct Strips {
    static constexpr int buckets=64; // reference reduction partitions
    int size=0;
    int begin[buckets+2]{};
    std::unique_ptr<int[]> order;
    Strips(const Origin& box,const XY* y,const Byte* far,int n,int grid,int threads) {
        int lanes=parts(n);
        auto line=scratch<int>(n,1);
        vector<int> count(I(lanes)*grid);
        int invalid=0,total=0;
        #pragma omp parallel for num_threads(threads) reduction(+:invalid,total) schedule(static)
        for(int p=0;p<lanes;p++) {
            auto hist=count.data()+I(p)*grid;
            int end=cut(n,p+1,lanes);
            for(int i=cut(n,p,lanes);i<end;i++) {
                if(far[i]) { line[i]=-1; continue; }
                auto r=box.map(y[i]);
                if(!box.contains(r)) { invalid++; continue; }
                int c=int(r.x);line[i]=c;hist[c]++;total++;
            }
        }
        if(invalid) throw std::runtime_error("source stencil is outside the mesh");
        vector<int> strip(grid);
        int have=0,wide=0;
        for(int c=0;c<grid;c++) {
            strip[c]=size;
            wide++;
            for(int p=0;p<lanes;p++) have+=count[I(p)*grid+c];
            if(wide>=4 && I(have)*buckets>=total && c+1<grid && total>0) {
                ++size;wide=have=0;
            }
        }
        ++size;
        vector<int> slot(lanes*size);
        for(int p=0;p<lanes;p++) for(int c=0;c<grid;c++) slot[p*size+strip[c]]+=count[I(p)*grid+c];
        int at=0;
        for(int t=0;t<size;t++) {
            begin[t]=at;
            for(int p=0;p<lanes;p++) {
                auto& v=slot[p*size+t]; int old=v;v=at;at+=old;
            }
        }
        begin[size]=at;
        order=scratch<int>(at,1);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int p=0;p<lanes;p++) {
            int end=cut(n,p+1,lanes);
            auto dest=slot.data()+p*size;
            for(int i=cut(n,p,lanes);i<end;i++) {
                int c=line[i];
                if(c>=0) order[dest[strip[c]]++]=i;
            }
        }
    }
};

static void spread(const Call& a) {
    int n=a.n(0),grid=a.n(1)/2,dx=a.n(2),dy=a.n(3);
    auto y=a[0].xy(n);auto far=a[1].read<Byte>(n);auto weight=a[3].opt<float>(n);
    auto box=Origin(a[2],dx,dy,a[4].rows(),a[4].cols());
    require(dx+box.m<=grid && dy+box.n<=grid);
    auto rho=a[4].dest<float>(box.m,box.n);
    Strips strips(box,y,far,n,grid,a.threads);
    for(int t=0;t<2;t++) {
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(int j=t;j<strips.size;j+=2) {
            for(int slot=strips.begin[j];slot<strips.begin[j+1];slot++) {
                int i=strips.order[slot];
                auto r=box.map(y[i]);
                Four wx=spline(r.x-int(r.x)),wy=spline(r.y-int(r.y));
                float q=weight?weight[i]:1.f;
                auto local=rho+box.offset(r);
                for(int k=0;k<4;k++) {
                    float w=wx[k]*q;
                    for(int l=0;l<4;l++) local[I(k)*box.n+l]+=w*wy[l];
                }
            }
        }
    }
}

template<bool values> static void gather(const Call& a) {
    int n=a.n(0),dx=a.n(2+values),dy=a.n(3+values);
    auto y=a[0].xy(n);auto far=a[1].read<Byte>(n);
    auto box=Origin(a[2],dx,dy,a[3].rows(),a[3].cols());
    auto phi=a[3].mat<float>(box.m,box.n);
    auto out=values?nullptr:a[4].out_xy(n);
    auto pot=a[values?4:5].write<float>(n);
    float own=values?a.f(2):0.f;
    int invalid=0;
    #pragma omp parallel for num_threads(a.threads) reduction(+:invalid) schedule(static)
    for(int i=0;i<n;i++) {
        if(far[i]) {
            pot[i]=0;
            if constexpr(!values) out[i]={0,0};
            continue;
        }
        auto r=box.map(y[i]);
        if(!box.contains(r)) { ++invalid; continue; }
        if constexpr(values) {
            pot[i]=box.value(r,phi)-own;
        } else {
            float u=r.x-int(r.x),v=r.y-int(r.y),value=0,x=0,z=0;
            Four wx=spline(u),wy=spline(v),sx=deriv(u),sy=deriv(v);
            auto local=phi+box.offset(r);
            // Splines reproduce constants. Remove the common term before
            // evaluating both derivatives so a flat field gives zero force.
            float pivot=local[box.n+1];
            for(int k=0;k<4;k++) {
                float f=0,g=0;
                for(int l=0;l<4;l++) {
                    float at=local[I(k)*box.n+l]-pivot;
                    f+=wy[l]*at; g+=sy[l]*at;
                }
                value+=wx[k]*f; x+=sx[k]*f;z+=wx[k]*g;
            }
            pot[i]=value+pivot;out[i]={x*box.inv,z*box.inv};
        }
    }
    if(invalid) throw std::runtime_error("target stencil is outside the mesh");
}

// All 16 points use the same cubic polynomial, summation order and
// pivot subtraction as the scalar reader. The second potential, when
// requested, reuses the coordinates, offsets and interpolation weights.
#if MERIDIAN_PACKET
namespace wide {
using namespace packet;
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
struct Vec4 { V q[4]; };
inline Id num(int n){return _mm512_set1_epi32(n);}
inline Vec4 spline(V f) {
    V ff=f*f,fff=ff*f,c=val(1.f/6.f);
    return {{(val(1)-val(3)*f+val(3)*ff-fff)*c,(val(4)-val(6)*ff+val(3)*fff)*c,
            (val(1)+val(3)*f+val(3)*ff-val(3)*fff)*c,fff*c}};
}
// Transpose each set of four weights so the inner update touches
// four adjacent cells at once. Points sharing a cell still add in the
// order in which they appear in the original strip.
inline void rows_of_four(V x,float* out){
    auto r=spline(x);
    V a=r.q[0],b=r.q[1],c=r.q[2],e=r.q[3];
    V u=_mm512_unpacklo_ps(a,b),w=_mm512_unpacklo_ps(c,e),s=_mm512_unpackhi_ps(a,b),q=_mm512_unpackhi_ps(c,e);
    _mm512_store_ps(out,_mm512_shuffle_ps(u,w,0x44));_mm512_store_ps(out+16,_mm512_shuffle_ps(u,w,0xee));
    _mm512_store_ps(out+32,_mm512_shuffle_ps(s,q,0x44));_mm512_store_ps(out+48,_mm512_shuffle_ps(s,q,0xee));
}
template<bool both> __attribute__((noinline)) static void assign(
    const XY* y,const float* weight,const Origin& box,float* rho,float* other,
    const int* order,int begin,int end) {
    const int n=box.n;
    for(I p=begin;p<end;p+=16) {
        int count=int(min(I(16),end-p));
        Mask mask=packet::prefix(count);
        Id rows=_mm512_maskz_loadu_epi32(mask,order+p);
        auto r=points(y,rows,mask);
        V a=(r.x-val(box.x))*val(box.inv),b=(r.y-val(box.y))*val(box.inv);
        Id ix=_mm512_cvttps_epi32(a),iy=_mm512_cvttps_epi32(b);

        alignas(64) int offset[16];
        Id rows_base=_mm512_mullo_epi32(_mm512_sub_epi32(ix,_mm512_set1_epi32(box.dx+1)),_mm512_set1_epi32(n));
        _mm512_store_si512(offset,_mm512_add_epi32(rows_base,_mm512_sub_epi32(iy,_mm512_set1_epi32(box.dy+1))));
        alignas(64) float ax[64],az[64];
        rows_of_four(a-_mm512_cvtepi32_ps(ix),ax);
        rows_of_four(b-_mm512_cvtepi32_ps(iy),az);
        for(int j=0;j<count;j++) {
            int base=(j%4)*16+j/4*4;
            auto wx=ax+base;
            __m128 wy=_mm_load_ps(az+base);
            float q=weight?weight[order[p+j]]:1.f;
            #pragma GCC unroll 4
            for(int k=0;k<4;k++) {
                auto h=rho+offset[j]+I(k)*n;
                _mm_storeu_ps(h,_mm_loadu_ps(h)+_mm_set1_ps(both?wx[k]:wx[k]*q)*wy);
                if constexpr(both){
                    auto z=other+offset[j]+I(k)*n;
                    _mm_storeu_ps(z,_mm_loadu_ps(z)+_mm_set1_ps(wx[k]*q)*wy);
                }
            }
        }
    }
}
inline Vec4 deriv(V f) {
    V ff=f*f;
    return {{val(-.5f)*(val(1)-val(2)*f+ff),val(-2)*f+val(1.5f)*ff,val(.5f)*(val(1)+val(2)*f-val(3)*ff),val(.5f)*ff}};
}
// A row of the 4 x 4 stencil is exactly two adjacent pairs. Unused lanes
// have offset zero, which is itself the corner of a complete stencil.
inline Vec4 read(const float* p,Id id) {
    auto a=packet::pair<sizeof(float)>(p,id,65535);
    auto b=packet::pair<sizeof(float)>(p+2,id,65535);
    return {{a.x,a.y,b.x,b.y}};
}
inline Mask inside(V x,int offset,int size) {
    return _mm512_cmp_ps_mask(x,val(offset+1),_CMP_GE_OQ)&_mm512_cmp_ps_mask(x,val(offset+size-2),_CMP_LT_OQ);
}
template<bool both> __attribute__((noinline)) static int tile(const XY* y,const Byte* far,const field::Origin& box,
                const float* phi,const float* square,XY* out,float* pot,float* held,float own,int n) {
    Mask live=prefix(n),good=live&_mm_cmpeq_epi8_mask(_mm_maskz_loadu_epi8(live,far),__m128i{});
    V uv0=load(reinterpret_cast<const float*>(y),prefix(2*n));
    V uv1=n>8?load(reinterpret_cast<const float*>(y+8),prefix(2*n-16)):V{};
    Id even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    V x=(_mm512_permutex2var_ps(uv0,even,uv1)-val(box.x))*val(box.inv);
    V z=(_mm512_permutex2var_ps(uv0,_mm512_add_epi32(even,num(1)),uv1)-val(box.y))*val(box.inv);
    if(good&~(inside(x,box.dx,box.m)&inside(z,box.dy,box.n)))return 1;
    x=_mm512_maskz_mov_ps(good,x);z=_mm512_maskz_mov_ps(good,z);
    Id ix=_mm512_cvttps_epi32(x),iz=_mm512_cvttps_epi32(z);
    V u=x-_mm512_cvtepi32_ps(ix),v=z-_mm512_cvtepi32_ps(iz);
    Id offset=_mm512_mullo_epi32(_mm512_sub_epi32(ix,num(box.dx+1)),num(box.n));
    offset=_mm512_maskz_add_epi32(good,offset,_mm512_sub_epi32(iz,num(box.dy+1)));
    Vec4 wx=spline(u),wy=spline(v),sx=deriv(u),sy=deriv(v);
    V pivot=_mm512_i32gather_ps(offset,phi+box.n+1,4),value{},fx{},fy{},h{},center{};
    if constexpr(both)center=_mm512_i32gather_ps(offset,square+box.n+1,4);
    for(int k=0;k<4;k++) {
        auto w=read(phi+I(k)*box.n,offset);
        V s{},t{};
        for(int l=0;l<4;l++) {
            V b=w.q[l]-pivot;
            s+=b*wy.q[l];t+=b*sy.q[l];
        }
        value+=wx.q[k]*s;fx+=sx.q[k]*s;fy+=wx.q[k]*t;
        if constexpr(both) {
            auto e=read(square+I(k)*box.n,offset);
            V q{};
            for(int l=0;l<4;l++)q+=(e.q[l]-center)*wy.q[l];
            h+=wx.q[k]*q;
        }
    }
    _mm512_mask_storeu_ps(pot,live,_mm512_maskz_add_ps(good,value,pivot));
    if constexpr(both)_mm512_mask_storeu_ps(held,live,_mm512_maskz_sub_ps(good,h+center,val(own)));
    fx=_mm512_maskz_mul_ps(good,fx,val(box.inv));fy=_mm512_maskz_mul_ps(good,fy,val(box.inv));
    Id low=_mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    _mm512_mask_storeu_ps(out,prefix(2*n),_mm512_permutex2var_ps(fx,low,fy));
    if(n>8)_mm512_mask_storeu_ps(out+8,prefix(2*n-16),_mm512_permutex2var_ps(fx,_mm512_add_epi32(low,num(8)),fy));
    return 0;
}
#pragma GCC pop_options

static bool spread(const Call& a,bool both) {
    int n=a.n(0),grid=a.n(1)/2,dx=a.n(2),dy=a.n(3);
    auto y=a[0].xy(n);auto far=a[1].read<Byte>(n);auto weight=a[3].opt<float>(n);
    auto box=Origin(a[2],dx,dy,a[4].rows(),a[4].cols());
    if(I(box.m)*box.n>INT32_MAX) return false;
    require(dx+box.m<=grid && dy+box.n<=grid && (!both || weight));
    auto rho=a[4].dest<float>(box.m,box.n);
    auto other=both?a[5].dest<float>(box.m,box.n):nullptr;
    auto f=both?assign<true>:assign<false>;
    Strips strips(box,y,far,n,grid,a.threads);
    for(int phase=0;phase<2;phase++) {
        #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
        for(int j=phase;j<strips.size;j+=2)
            f(y,weight,box,rho,other,strips.order.get(),strips.begin[j],strips.begin[j+1]);
    }
    return true;
}

static bool gather(const Call& a) {
    int n=a.n(0),dx=a.n(2),dy=a.n(3);
    auto y=a[0].xy(n);auto far=a[1].read<Byte>(n);
    auto box=field::Origin(a[2],dx,dy,a[3].rows(),a[3].cols());
    if(I(box.m)*box.n>INT32_MAX) return false;
    auto phi=a[3].mat<float>(box.m,box.n);
    auto out=a[4].out_xy(n);auto pot=a[5].write<float>(n);
    auto square=a[6].opt<float>(I(box.m)*box.n);auto held=a[7].opt_out<float>(n);
    float own=a.f(4);
    require(bool(square)==bool(held));
    auto f=held?tile<true>:tile<false>;
    int invalid=0;
    #pragma omp parallel for num_threads(a.threads) reduction(+:invalid) schedule(static)
    for(I p=0;p<n;p+=16)invalid+=f(y+p,far+p,box,phi,square,out+p,pot+p,held?held+p:nullptr,own,int(min(I(n)-p,I(16))));
    if(invalid) throw std::runtime_error("target stencil is outside the mesh");
    return true;
}
} // namespace wide
#endif

static bool execute(Name name,const Call& a) {
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        if(name=="two_at_once") return I(a.n(0))*a.n(1)<=INT32_MAX;
        if(name=="sample_field") return wide::gather(a);
        if((name=="spread" || name=="spread_pair") && wide::spread(a,name=="spread_pair")) return true;
    }
#endif
    if(name=="spread") spread(a);
    else if(name=="gather") gather<false>(a);
    else if(name=="gather_value") gather<true>(a);
    else return false;
    return true;
}
} // namespace meridian::field
