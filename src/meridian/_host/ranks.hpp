// The local rank gradient and descent step. The vector path uses
// range-reduced log/exp; the distance and accumulation order is unchanged. Sort by (distance, original slot).
#pragma once
#include "packet.hpp"
#include <functional>

namespace meridian::ranks {
constexpr int B=16;
struct alignas(64) Vec{ float v[B]; };
struct alignas(64) Id{ int v[B]; };
struct Size{int size,lo,hi;};
struct Pair{int i,j;};
struct args{
    const XY* Y;
    const int *T,*W;
    const Size* levels;
    const float* share;
    const int* rank;
    const float* weight;
    XY* g;
    float* radius;
    int N,first,m,w,near,sizes,middle;
    float entropy;
};

static vector<Pair> network(int n){
    int width=1;while(width<n)width+=width;
    vector<Pair> result;
    auto add=[&](int a,int b){if(b<n)result.push_back({a,b});};
    std::function<void(int,int,int)> merge=[&](int start,int total,int gap){
        if(2*gap<total){
            merge(start,total,gap*2);merge(start+gap,total,gap*2);
            for(int j=start+gap;j+gap<start+total;j+=gap*2)add(j,j+gap);
        }else add(start,start+gap);
    };
    std::function<void(int,int)> sort=[&](int i,int n){
        if(n>1){sort(i,n/2);sort(i+n/2,n/2);merge(i,n,1);}
    };
    sort(0,width);return result;
}

// One independent point per SIMD lane, including throughout sorting.
// A compare-exchange uses the old position to break an equal-distance tie.
MERIDIAN_MULTIVERSION
static void step(const args& a,XY* add,int begin,int end,const vector<Pair>& net,const vector<int>& counts, Vec* pool, Id* index){
    const XY* __restrict__ Y=a.Y;
    const int * __restrict__ W=a.W, * __restrict__ T=a.T;
    int w=a.w,m=a.m,sizes=a.sizes,first=a.first;
    Vec * __restrict__ s=pool, * __restrict__ back=s+w,* __restrict__ dx=back+w,* __restrict__ dy=dx+m,
         * __restrict__ d=dy+m,* __restrict__ pull=d+m,* __restrict__ ax=pull+m,* __restrict__ ay=ax+w,* __restrict__ p=ay+w,* __restrict__ tt=p+m;
    Id *ord=index,*id=ord+w;
    Vec x,y,fx,fy;
    for(int base=begin;base<end;base+=B){
        int count=min(B,end-base);
        for(int l=0;l<B;l++){
            int i=base+min(l,count-1); XY center=Y[first+i];x.v[l]=center.x;y.v[l]=center.y;fx.v[l]=fy.v[l]=0;
            for(int j=0;j<w;j++){
                XY pt=Y[W[size_t(i)*w+j]];
                float u=center.x-pt.x, v=center.y-pt.y;
                s[j].v[l]=max(u*u+v*v,1e-30f);ord[j].v[l]=j;back[j].v[l]=0;
            }
            for(int j=0;j<m;j++){
                XY pt=Y[T[size_t(i)*m+j]];
                float u=center.x-pt.x,v=center.y-pt.y;
                dx[j].v[l]=u;dy[j].v[l]=v;d[j].v[l]=max(u*u+v*v,1e-30f);pull[j].v[l]=0;
            }
        }
        for(Pair c:net){
            int i=c.i,j=c.j;
            #pragma omp simd
            for(int l=0;l<B;l++){
                float u=s[i].v[l],v=s[j].v[l];int p=ord[i].v[l],q=ord[j].v[l];
                bool flip=(u>v)|((u==v)&(p>q));
                s[i].v[l]=min(u,v);s[j].v[l]=max(u,v);
                ord[i].v[l]=flip?q:p;ord[j].v[l]=flip?p:q;
            }
        }
        for(int l=0;l<B;l++){
            int i=base+min(l,count-1);
            for(int j=0;j<w;j++) id[j].v[l]=W[size_t(i)*w+ord[j].v[l]];
        }
        for(int z=0;z<sizes;z++){
            Size lev=a.levels[z];int c=counts[z],size=lev.size;
            Vec mean{},inv{},total{};
            for(int j=lev.lo;j<lev.hi;j++){
                #pragma omp simd
                for(int l=0;l<B;l++)mean.v[l]+=logf(s[j].v[l]);
            }
            #pragma omp simd
            for(int l=0;l<B;l++){
                mean.v[l]/=(lev.hi-lev.lo);inv.v[l]=expf(-mean.v[l]);
            }
            if(z==a.middle){
                #pragma omp simd
                for(int l=0;l<count;l++)a.radius[base+l]=expf(.5f*mean.v[l]);
            }
            for(int j=0;j<c;j++){
                const float scale=a.share[z]*a.weight[j];
                #pragma omp simd
                for(int l=0;l<B;l++){
                    float x=d[j].v[l]*inv.v[l];
                    p[j].v[l]=scale;tt[j].v[l]=4.f/(x+2.f+1.f/x);
                }
            }
            for(int e=size;e;e>>=1){
                if(e&1){
                    for(int j=0;j<c;j++)for(int l=0;l<B;l++)p[j].v[l]*=tt[j].v[l];
                }
                if(e>1)for(int j=0;j<c;j++)for(int l=0;l<B;l++)tt[j].v[l]*=tt[j].v[l];
            }
            for(int j=0;j<c;j++){
                #pragma omp simd
                for(int l=0;l<B;l++){
                    pull[j].v[l]+=p[j].v[l];total.v[l]+=p[j].v[l];
                }
            }
            for(int l=0;l<B;l++)total.v[l]=(total.v[l]+(size==1?a.entropy:0.f))/(lev.hi-lev.lo);
            for(int j=lev.lo;j<lev.hi;j++)for(int l=0;l<B;l++)back[j].v[l]+=total.v[l];
        }
        for(int j=0;j<m;j++){
            #pragma omp simd
            for(int l=0;l<B;l++){
                float q=pull[j].v[l]/d[j].v[l];
                dx[j].v[l]*=q;dy[j].v[l]*=q;fx.v[l]+=dx[j].v[l];fy.v[l]+=dy[j].v[l];
            }
        }
        for(int j=0;j<w;j++){
            #pragma omp simd
            for(int l=0;l<B;l++){
                float q=back[j].v[l]/s[j].v[l]; auto pt=Y[id[j].v[l]];
                ax[j].v[l]=q*(x.v[l]-pt.x);ay[j].v[l]=q*(y.v[l]-pt.y);
                fx.v[l]-=ax[j].v[l];fy.v[l]-=ay[j].v[l];
            }
        }
        for(int l=0;l<count;l++){
            int i=base+l;
            for(int j=0;j<m;j++){
                int k=T[size_t(i)*m+j]-first;
                if(k>=0){add[k].x-=dx[j].v[l];add[k].y-=dy[j].v[l];}
            }
            for(int j=0;j<w;j++){
                int k=id[j].v[l]-first;
                if(k>=0){add[k].x+=ax[j].v[l];add[k].y+=ay[j].v[l];}
            }
            add[i].x+=fx.v[l];add[i].y+=fy.v[l];
        }
    }
}
// Each independent map is stored in groups of B rows, column by
// column. Duplicate only the last input lane of a partial register;
// no output from that lane is stored. Row numbers are never permuted.
static int map_count(int n){return min(16,parts(n));}
static I span(int n) {return I(B)*ceil_div(ceil_div(n,map_count(n)),B);}
static I storage(int n) {return span(n)*map_count(n);}

#if MERIDIAN_PACKET
namespace wide {
static void encode(const Call& a){
    int n=a[0].rows(),k=a[0].cols(),maps=map_count(n),limit=a.n(0);
    auto raw=a[0].mat<int>(n,k);
    auto packed=a[1].dest<int>(storage(n),k);
    require(limit>=n && k>0 && k<=INT32_MAX/B);
    int invalid=0;
    #pragma omp parallel for num_threads(a.threads) reduction(|:invalid) schedule(static)
    for(int p=0;p<maps;p++) {
        int first=cut(n,p,maps),end=cut(n,p+1,maps);
        auto base=packed+span(n)*p*k;
        for(I i=first;i<end;i+=B){
            auto dest=base+(i-first)*k;
            for(int l=0;l<B;l++) {
                auto v=raw+min(i+l,I(end-1))*k;
                for(int j=0;j<k;j++) {
                    invalid|=v[j]<0||v[j]>=limit;
                    dest[j*B+l]=v[j];
                }
            }
        }
    }
    if(invalid) throw std::invalid_argument("rank index out of range");
}

#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
using V=packet::V;
using Key=packet::Id;
using packet::Mask;
using packet::points;
using packet::val;
inline Key one(int n){return _mm512_set1_epi32(n);}
inline V distance(V x,V y){return _mm512_max_ps(val(1e-30f),x*x+y*y);}

// Squared distances have already been bounded away from zero. Reduce
// to m in [sqrt(1/2),sqrt(2)) and evaluate 2*atanh((m-1)/(m+1)).
// The omitted series starting at power 13 is < 2e-11 in this interval.
inline V logarithm(V x){
    constexpr int start=std::bit_cast<int>(std::numbers::sqrt2_v<float>/2);
    Key bits=_mm512_castps_si512(x);
    Key e=_mm512_srai_epi32(_mm512_sub_epi32(bits,one(start)),23);
    V n=_mm512_cvtepi32_ps(e);
    V m=_mm512_castsi512_ps(_mm512_sub_epi32(bits,_mm512_slli_epi32(e,23)));
    V u=(m-val(1))/(m+val(1)),v=u*u;
    V p=val(1.f/11);
    p=_mm512_fmadd_ps(p,v,val(1.f/9));p=_mm512_fmadd_ps(p,v,val(1.f/7));
    p=_mm512_fmadd_ps(p,v,val(1.f/5));p=_mm512_fmadd_ps(p,v,val(1.f/3));
    V lo=_mm512_fmadd_ps(u+u,v*p,u+u);
    V result=_mm512_fmadd_ps(n,val(std::numbers::ln2_v<float>),lo);
    return _mm512_mask_mov_ps(result,_mm512_cmp_ps_mask(x,val(INFINITY),_CMP_NLT_UQ),x);
}
// Subtract the nearest multiple of log 2 using two floats. On the
// residual interval [-log(2)/2,log(2)/2], the degree-eight Taylor
// truncation contributes less than 3e-10 before float rounding.
inline V exponential(V x) {
    V n=_mm512_roundscale_ps(x*val(std::numbers::log2e_v<float>),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    constexpr float high=355.f/512;
    V z=_mm512_fnmadd_ps(n,val(high),x);
    z=_mm512_fmadd_ps(n,val(float(high-std::numbers::ln2)),z);
    V p=val(1.f/40320);
    p=_mm512_fmadd_ps(p,z,val(1.f/5040));p=_mm512_fmadd_ps(p,z,val(1.f/720));
    p=_mm512_fmadd_ps(p,z,val(1.f/120));p=_mm512_fmadd_ps(p,z,val(1.f/24));
    p=_mm512_fmadd_ps(p,z,val(1.f/6));p=_mm512_fmadd_ps(p,z,val(.5f));
    p=_mm512_fmadd_ps(p,z,val(1));p=_mm512_fmadd_ps(p,z,val(1));
    V result=_mm512_scalef_ps(p,n);
    result=_mm512_mask_mov_ps(result,_mm512_cmp_ps_mask(x,val(-INFINITY),_CMP_EQ_OQ),V{});
    return _mm512_mask_mov_ps(result,_mm512_cmp_ps_mask(x,val(INFINITY),_CMP_NLT_UQ),x);
}

// AVX unpack interleaves coordinates within each 128-bit subpacket.
// Use a 64-bit load/add/store for each point but keep duplicate scatters
// in the original traversal order; no atomic or horizontal reductions.
using Duo=float __attribute__((vector_size(8),aligned(4)));
inline void scatter_pair(XY& dest,const V& block,int at,bool minus) {
    Duo x,u;
    std::memcpy(&x,&dest,sizeof(XY));
    std::memcpy(&u,(const char*)&block+at*sizeof(XY),sizeof(XY));
    x=minus?x-u:x+u;
    std::memcpy(&dest,&x,sizeof(XY));
}
inline void weave(V& u,V& v) {
    V a=u,b=v;
    u=_mm512_unpacklo_ps(a,b);v=_mm512_unpackhi_ps(a,b);
}
// Provided there are spare address bits, carry the tie ordinal above
// the endpoint. An unsigned compare of two packed addresses then orders
// ties by original slot. Otherwise retain the independent ordinal vector.
template<bool compact>
__attribute__((noinline)) static void step(const args& a,XY* add,int begin,int end,
        const vector<Pair>& net,const vector<int>& counts,Vec* pool,Id* index) {
    int w=a.w,m=a.m;
    int shift=std::bit_width(U(a.N+a.first-1));
    Key mask=one(int((U(1)<<shift)-1));
    V *s=reinterpret_cast<V*>(pool),*back=s+w,*dx=back+w,*dy=dx+m,
      *d=dy+m,*pull=d+m,*ax=pull+m,*ay=ax+w;
    Key *ord=reinterpret_cast<Key*>(index),*id=ord+w,*sel=id+w;
    constexpr Mask all=65535;
    for(I base=begin;base<end;base+=B){
        int count=int(min(I(B),end-base));
        auto x=points(a.Y+a.first+base,_mm512_min_epi32(one(count-1),
            _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)),all);
        auto far=a.W+(base-begin)*w,near=a.T+(base-begin)*m;
        for(int j=0;j<w;j++){
            id[j]=_mm512_loadu_si512(far+B*j);
            auto r=points(a.Y,id[j],all);
            s[j]=distance(x.x-r.x,x.y-r.y);back[j]=V{};
            if constexpr(compact) id[j]=_mm512_or_si512(id[j],one(std::bit_cast<int>(U(j)<<shift)));
            else ord[j]=one(j);
        }
        for(int j=0;j<m;j++){
            sel[j]=_mm512_loadu_si512(near+B*j);
            auto r=points(a.Y,sel[j],all);
            dx[j]=x.x-r.x;dy[j]=x.y-r.y;d[j]=distance(dx[j],dy[j]);pull[j]=V{};
        }
        for(Pair c:net){
            int i=c.i,j=c.j;
            V u=s[i],v=s[j];
            Key left=id[i],right=id[j];
            Mask ties=_mm512_cmp_ps_mask(u,v,_CMP_EQ_OQ);
            Mask flip=_mm512_cmp_ps_mask(u,v,_CMP_GT_OQ);
            if constexpr(compact) flip|=_mm512_mask_cmpgt_epu32_mask(ties,left,right);
            else {
                Key p=ord[i],q=ord[j];
                flip|=_mm512_mask_cmpgt_epi32_mask(ties,p,q);
                ord[i]=_mm512_mask_blend_epi32(flip,p,q);ord[j]=_mm512_mask_blend_epi32(flip,q,p);
            }
            s[i]=_mm512_min_ps(u,v);s[j]=_mm512_max_ps(u,v);
            id[i]=_mm512_mask_blend_epi32(flip,left,right);id[j]=_mm512_mask_blend_epi32(flip,right,left);
        }
        if constexpr(compact) for(int j=0;j<w;j++)id[j]=_mm512_and_si512(mask,id[j]);
        // A quarter packet of upcoming rows hides the latency of a
        // dirty cache line. No address before a frozen prefix is touched.
        constexpr int ahead=B/4;
        auto warm=[&](int l) {
            for(int j=0;j<m;j++)__builtin_prefetch(add+index[2*w+j].v[l],1,1);
            for(int j=0;j<w;j++)__builtin_prefetch(add+index[w+j].v[l],1,1);
        };
        if(!a.first) for(int l=0;l<min(ahead,count);l++)warm(l);
        for(int z=0;z<a.sizes;z++){
            auto lev=a.levels[z];int c=counts[z],size=lev.size;
            V mean{},total{};
            for(int j=lev.lo;j<lev.hi;j++)mean+=logarithm(s[j]);
            mean/=val(lev.hi-lev.lo);
            V inv=exponential(-mean);
            if(z==a.middle)_mm512_mask_storeu_ps(a.radius+base,packet::prefix(count),exponential(mean*val(.5f)));
            // Four independent powers fit in registers. Accumulate in
            // the same order as the scalar recurrence, including a tail.
            constexpr int group=4;
            for(int k=0;k<c;k+=group){
                V term[group],factor[group];
                for(int j=0;j<group;j++){
                    int t=min(k+j,c-1);
                    term[j]=val(a.share[z]*a.weight[t]);
                    V u=d[t]*inv;
                    factor[j]=val(4)/(u+val(2)+val(1)/u);
                }
                for(int e=size;e;e>>=1){
                    if(e&1)for(int j=0;j<group;j++)term[j]*=factor[j];
                    if(e>1)for(int j=0;j<group;j++)factor[j]*=factor[j];
                }
                for(int j=0;j<group && k+j<c;j++) {pull[k+j]+=term[j];total+=term[j];}
            }
            total=(total+val(size==1?a.entropy:0.f))/val(lev.hi-lev.lo);
            for(int j=lev.lo;j<lev.hi;j++)back[j]+=total;
        }
        V fx{},fy{};
        for(int j=0;j<m;j++){
            V u=pull[j]/d[j];dx[j]*=u;dy[j]*=u;fx+=dx[j];fy+=dy[j];
            weave(dx[j],dy[j]);
        }
        for(int j=0;j<w;j++){
            V u=back[j]/s[j];auto r=points(a.Y,id[j],all);
            ax[j]=u*(x.x-r.x);ay[j]=u*(x.y-r.y);fx-=ax[j];fy-=ay[j];
            weave(ax[j],ay[j]);
        }
        // Repeated destinations must never be coalesced or reordered.
        Vec force_x,force_y;
        _mm512_store_ps(force_x.v,fx);_mm512_store_ps(force_y.v,fy);
        for(int l=0;l<count;l++){
            if(!a.first && l+ahead<count)warm(l+ahead);
            auto nearxy=l&2?dy:dx,farxy=l&2?ay:ax;
            int slot=2*(l/4)+(l&1);
            for(int j=0;j<m;j++){
                int k=index[2*w+j].v[l]-a.first;
                if(k<0) continue;
                scatter_pair(add[k],nearxy[j],slot,true);
            }
            for(int j=0;j<w;j++){
                int k=index[w+j].v[l]-a.first;
                if(k<0) continue;
                scatter_pair(add[k],farxy[j],slot,false);
            }
            add[base+l].x+=force_x.v[l];add[base+l].y+=force_y.v[l];
        }
    }
}
#pragma GCC pop_options
} // namespace wide
#endif

static void forces(const Call& a,bool packed=false) {
    int n=a.n(0), first=a.n(1), m=a.n(2), w=a.n(3), near=a.n(4);
    int sizes=a.n(5), middle=a.n(6);
    require(n<=INT32_MAX-first && near<=w && middle<sizes && w<=INT32_MAX/4);
    auto level=reinterpret_cast<const Size*>(a[3].mat<int>(sizes,3));
    auto rank=a[5].read<int>(m);
    require(w<=INT32_MAX/B && m<=INT32_MAX/B);
    const I rows_in=packed?storage(n):n;
    auto g=a[7].out_xy(n);
    args p={a[0].xy(n+first),a[1].mat<int>(rows_in,m),a[2].mat<int>(rows_in,w),level,
            a[4].read<float>(sizes),rank,a[6].read<float>(m),g,a[8].write<float>(n),n,first,m,w,near,sizes,middle,a.f(7)};
    if(!n) return;
    vector<int> limit(sizes);
    for(int z=0;z<sizes;z++) {
        require(level[z].size>0 && level[z].lo>=0 && level[z].hi<=w && level[z].hi>level[z].lo);
        while(limit[z]<m && rank[limit[z]]<=level[z].size) limit[z]++;
    }
    const auto net=network(near);
    // Match the same input order and 16 partial maps as the CPU reference.
    int maps=map_count(n),workers=min(a.threads,maps);
    auto owned=packed?nullptr:scratch<XY>(maps,n);
    auto reductions=packed?a[9].out_xy(I(maps)*n):owned.get();
    I width=I(6)*m+I(4)*w;
    auto rows=scratch<Vec>(workers,width);
    I columns=I(2)*w+(packed?m:0);
    auto indices=scratch<Id>(workers,columns);
    #pragma omp parallel num_threads(workers)
    {
        I worker=omp_get_thread_num();
        #pragma omp for schedule(static)
        for(int j=0;j<maps;j++) {
            auto h=reductions+I(j)*n;
            std::fill_n(h,n,XY{});
            int lo=cut(n,j,maps),hi=cut(n,j+1,maps);
            auto storage=rows.get()+worker*width;
            auto slots=indices.get()+worker*columns;
#if MERIDIAN_PACKET
            if(packed) {
                args part=p;
                part.T+=span(n)*j*m;part.W+=span(n)*j*w;
                const int bits=std::bit_width(U(n+first-1))+std::bit_width(U(max(w-1,0)));
                auto kernel=bits<=32?wide::step<true>:wide::step<false>;
                kernel(part,h,lo,hi,net,limit,storage,slots);
                continue;
            }
#endif
            step(p,h,lo,hi,net,limit,storage,slots);
        }
        #pragma omp for schedule(static)
        for(I t=0;t<n;t+=4096) {
            for(int j=0;j<maps;j++) for(I i=t;i<min(t+4096,I(n));i++) {
                auto v=reductions[I(j)*n+i];
                g[i].x+=v.x; g[i].y+=v.y;
            }
        }
    }
}

static void apply(const Call& a) {
    int n=a.n(0); float typical=a.f(1),rate=a.f(2);
    auto y=a[0].out_xy(n), grad=a[1].out_xy(n);
    auto radius=a[2].read<float>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        float unit=min(radius[i],typical);
        float dx=grad[i].x*unit,dy=grad[i].y*unit;
        float scale=rate*unit/(1.f+std::sqrt(dx*dx+dy*dy));
        y[i].x-=scale*dx;
        y[i].y-=scale*dy;
        grad[i]={};
    }
}

static bool execute(Name name, const Call& a) {
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        if(name=="rank_layout") {
            auto info=a[0].write<I>(2);
            int n=a.n(0);
            info[0]=storage(n);
            info[1]=I(n)*map_count(n);
            return true;
        }
        if(name=="rank_pack") {wide::encode(a);return true;}
        if(name=="packed_forces") {forces(a,true);return true;}
    }
#endif
    if(name=="rank_forces") forces(a);
    else if(name=="rank_step") apply(a);
    else return false;
    return true;
}
} // namespace meridian::ranks
