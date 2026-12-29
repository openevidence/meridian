// The end of a fit: twins of the kernels of `_order.py`. A thread takes one row at a time and all pairs of its list at once.
// Every sum over a list has 16 parts on any processor, every sum over the rows a number of parts that does not depend on the threads.
#pragma once
#include "packet.hpp"

namespace meridian::descent {
#define MERIDIAN_WITHIN static inline __attribute__((always_inline))
constexpr int L=16;
constexpr float tiny=1e-30f, huge=1e30f;

// The first n rows of a table with m columns, which may have more.
template<class T> const T* table(const Buffer& b,I n,I m) { require(b.ndim()==2 && b.axis(0)>=n && b.axis(1)==m); return b.read<T>(product(n,m)); }
template<class T> T* out_table(const Buffer& b,I n,I m) { require(b.ndim()==2 && b.axis(0)>=n && b.axis(1)==m); return b.write<T>(product(n,m)); }
static const XY* places(const Buffer& b,I n) { return reinterpret_cast<const XY*>(table<float>(b,n,2)); }
static XY* out_places(const Buffer& b,I n) { return reinterpret_cast<XY*>(out_table<float>(b,n,2)); }

struct Lanes {
    float v[L]={};
    MERIDIAN_WITHIN float total(const Lanes& a) {
        float s[L];
        std::copy_n(a.v,L,s);
        for(int k=L/2;k;k/=2) for(int l=0;l<k;l++) s[l]+=s[l+k];
        return s[0];
    }
};
// Two versions of a function: for processors that multiply and add in one operation and have registers of 256 bits, and for all others.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define MERIDIAN_TWO_VERSIONS(result,name,parameters,arguments) \
    __attribute__((target("arch=x86-64-v3"))) static result name##_fused parameters { return name##_with<true> arguments; } \
    static result name parameters { return __builtin_cpu_supports("x86-64-v3") ? name##_fused arguments : name##_with<false> arguments; }
#elif defined(__FP_FAST_FMAF)
#define MERIDIAN_TWO_VERSIONS(result,name,parameters,arguments) static result name parameters { return name##_with<true> arguments; }
#else
#define MERIDIAN_TWO_VERSIONS(result,name,parameters,arguments) static result name parameters { return name##_with<false> arguments; }
#endif
template<bool fused> MERIDIAN_WITHIN float mad(float a,float b,float c) {
    if constexpr(fused) return __builtin_fmaf(a,b,c);
    else return a*b+c;
}
// A polynomial of t, the highest power first.
template<bool fused,class... Rest> MERIDIAN_WITHIN float series(float t,float first,Rest... rest) {
    float s=first;
    ((s=mad<fused>(s,t,rest)),...);
    return s;
}
// The squared distance, 1e30 if it is larger.
template<bool fused> MERIDIAN_WITHIN float gap2(const float* __restrict__ a,const float* __restrict__ b,int dim) {
    Lanes s;
    int c=0;
    for(;c+L<=dim;c+=L) {
        #pragma omp simd
        for(int l=0;l<L;l++) { float e=a[c+l]-b[c+l]; s.v[l]=mad<fused>(e,e,s.v[l]); }
    }
    for(int l=0;c<dim;c++,l++) { float e=a[c]-b[c]; s.v[l]=mad<fused>(e,e,s.v[l]); }
    return min(Lanes::total(s),huge);
}
template<bool fused> MERIDIAN_WITHIN float square(float x,float y) { return min(mad<fused>(x,x,y*y),huge); }
MERIDIAN_WITHIN float apart2(XY a,XY b) { return square<false>(a.x-b.x,a.y-b.y); }

// ln x of a normal positive number: the exponent, and the mantissa from sqrt(1/2) to sqrt(2) by its series.
template<bool fused> MERIDIAN_WITHIN float logarithm(float x) {
    constexpr int start=0x3f3504f3;
    int bits=std::bit_cast<int>(x)-start;
    float power=float(bits>>23), m=std::bit_cast<float>((bits&0x007fffff)+start);
    m=(m-1.f)/(m+1.f);
    return mad<fused>(std::numbers::ln2_v<float>,power,2.f*m*series<fused>(m*m,1.f/9,1.f/7,0.2f,1.f/3,1.f));
}
// exp(16 t) for t from -1 to 0: right to a part in a million down to t = -0.33, below that anything small.
template<bool fused> MERIDIAN_WITHIN float exp16(float t) {
    float e=series<fused>(t,1.f/720,1.f/120,1.f/24,1.f/6,1.f/2,1.f,1.f);
    e*=e; e*=e; e*=e;
    return e*e;
}
// exp x for x from -80 to 80
template<bool fused> MERIDIAN_WITHIN float exponential(float x) {
    x=min(max(x,-80.f),80.f)*std::numbers::log2e_v<float>;
    const int whole=int(x+(x<0.f?-0.5f:0.5f));
    return series<fused>(x-float(whole),1.535336188e-4f,1.339887440e-3f,9.618437357e-3f,5.550332471e-2f,2.402264791e-1f,6.931472028e-1f,1.f)*std::bit_cast<float>(U(whole+127)<<23);
}
// The rank that is packed in 16 bits, as 2048 log2 of it.
template<bool fused> MERIDIAN_WITHIN float rank_of(int code) {
    return std::bit_cast<float>(U((code>>11)+127)<<23)*series<fused>(float(code&2047)*(1.f/2048),0.00015404f,0.00133336f,0.00961813f,0.05550411f,0.24022651f,0.69314718f,1.f);
}
MERIDIAN_WITHIN int data_code(int r) { return int(unsigned(r)>>16); }
MERIDIAN_WITHIN int found_code(int r) { return r&0xffff; }

// The value at v of the line through the n points (x, y), flat beyond its ends. Of points with the same x the first counts.
MERIDIAN_WITHIN float on_line(const float* x,const float* y,int n,float v) {
    int lo=1;
    for(int j=1;j<n-1;j++) lo+=x[j]<v;
    int a=lo-1;
    while(a>0 && x[a-1]==x[a]) --a;
    return y[a]+min(max((v-x[a])/max(x[lo]-x[a],1e-6f),0.f),1.f)*(y[lo]-y[a]);
}

static void group_sums(const Call& a) {
    int n=a.n(0),dim=a.n(1);
    auto x=a[0].read<float>(0);
    const I rows=dim?a[0].count()/dim:0;
    auto index=a[1].read<int>(a[1].count());
    auto weight=a[2].read<float>(a[1].count());
    auto ends=a[3].read<int>(I(n)+1);
    auto out=a[4].write<float>(product(n,dim));
    require(n==0 || (ends[0]>=0 && ends[n]<=a[1].count()));
    int invalid=0;
    #pragma omp parallel for num_threads(a.threads) schedule(static) reduction(|:invalid)
    for(int b=0;b<n;b++) {
        auto s=out+I(b)*dim;
        std::fill_n(s,dim,0.f);
        for(int p=ends[b];p<ends[b+1];p++) {
            if(index[p]<0 || index[p]>=rows) { invalid=1; continue; }
            auto v=x+I(index[p])*dim;
            const float c=weight[p];
            #pragma omp simd
            for(int q=0;q<dim;q++) s[q]+=c*v[q];
        }
    }
    if(invalid) throw std::invalid_argument("member index out of range");
}

template<bool fused> MERIDIAN_WITHIN void profile_with(const float* X,const float* P,const int* V,const int* sample,const int* at,float* out,int begin,int end,int first,int dim,int m,int M,int n,float* d) {
    for(int i=begin;i<end;i++) {
        const float* x=X+I(i)*dim;
        for(int q=0;q<M;q++) d[q]=sample[q]==first+i?huge:gap2<fused>(x,P+I(q)*dim,dim);
        for(int q=n-1,rest=M;q>=0;q--) { std::nth_element(d,d+at[q]-1,d+rest);rest=at[q]-1; }        // the wanted ones in their places, the farthest first
        float v=0;
        for(int q=0;q<m;q++) {
            v=gap2<fused>(x,X+I(V[I(i)*m+q])*dim,dim);
            out[I(i)*(m+n)+q]=logarithm<fused>(max(v,tiny));
        }
        for(int q=0;q<n;q++) out[I(i)*(m+n)+m+q]=logarithm<fused>(max(max(v,d[at[q]-1]),tiny));
    }
}
MERIDIAN_TWO_VERSIONS(void,profile,(const float* X,const float* P,const int* V,const int* sample,const int* at,float* out,int begin,int end,int first,int dim,int m,int M,int n,float* d),(X,P,V,sample,at,out,begin,end,first,dim,m,M,n,d))

struct Around {
    const float *X; const int *V; const XY *found; const int *W; const float *line,*logs,*line0,*logs0,*edge0; int *R;
    int first,all,dim,w,n,n0; float least;
};
template<bool fused> MERIDIAN_WITHIN void around_with(const Around& a,int begin,int end) {
    const float most=float(a.all-1),top=std::log(most),low=std::log(a.least),unit=2048.f*std::numbers::log2e_v<float>;
    for(int i=begin;i<end;i++) for(int q=0;q<a.w;q++) {
        const I at=I(i)*a.w+q;
        const float r=max(min(on_line(a.line+I(i)*a.n,a.logs,a.n,logarithm<fused>(max(gap2<fused>(a.X+I(i)*a.dim,a.X+I(a.V[at])*a.dim,a.dim),tiny))),top),low);
        float s=0;
        if(a.n0) {
            const float e=apart2(a.found[a.first+i],a.found[a.W[at]]),edge=a.edge0[i];
            s=e>edge?logarithm<fused>(min(float(a.w)*(e/edge),most)):min(on_line(a.line0+I(i)*a.n0,a.logs0,a.n0,logarithm<fused>(max(e,tiny))),top);
        }
        a.R[at]=int(unsigned(max(unit*r+0.5f,0.f))<<16|unsigned(max(unit*s+0.5f,0.f)));
    }
}
MERIDIAN_TWO_VERSIONS(void,around,(const Around& a,int begin,int end),(a,begin,end))

static void found_order(const Call& a) {
    int N=a.n(0),w=a.n(1),n0=a.n(2);
    float wide=a.f(3),full=a.f(4),chance=a.f(5);
    auto Y=places(a[0],N);
    auto W=table<int>(a[1],N,w),R=table<int>(a[2],N,w);
    auto counts=a[3].read<float>(w);
    auto at=a[4].read<int>(n0);
    auto line=out_table<float>(a[5],N,n0);
    for(int q=0;q<n0;q++) require(at[q]>0 && at[q]<=w);
    auto edge=a[6].write<float>(N),share=a[7].write<float>(N);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<N;i++) {
        auto Wi=W+I(i)*w,Ri=R+I(i)*w;
        float total=0;
        for(int q=0;q<w;q++) total+=counts[q]/(max(rank_of<false>(data_code(Ri[q])),float(q+1))+wide);
        for(int q=0;q<n0;q++) line[I(i)*n0+q]=std::log(max(apart2(Y[i],Y[Wi[at[q]-1]]),tiny));
        edge[i]=max(apart2(Y[i],Y[Wi[w-1]]),tiny);
        share[i]=min(max((total/full-chance)/(1.f-chance),0.f),1.f);
    }
}

// The ground that a row takes at every place of the map found, over pi, told
// by the discs of 2^b rows around each of the size rows around, from the
// middle size to about k. See the CUDA kernel.
static void found_ground(const Call& a) {
    const int N=a.n(0),w=a.n(1),n0=a.n(2),first=a.n(3),last=a.n(4),size=a.n(5);
    require(size>0 && size<=w && first<=last && last<n0 && n0<=32);
    auto line0=table<float>(a[0],N,n0); auto W=table<int>(a[1],N,w); auto usual=a[2].read<float>(n0); auto ground=a[3].write<float>(N);
    if(!N) return;
    #pragma omp parallel for num_threads(min(a.threads,N)) schedule(static)
    for(int i=0;i<N;i++) {
        const int* Wi=W+I(i)*w;
        float s[32]={},area=0;
        for(int q=0;q<size;q++) { const float* line=line0+I(Wi[q])*n0; for(int b=first;b<=last;b++) s[b]+=line[b]; }
        for(int b=first;b<=last;b++) { const float step=s[b]/float(size)-usual[b]-area; area+=b>first && step>0?step*std::exp(-step):step; }
        ground[i]=std::exp(area);
    }
}

struct Order {
    const XY* Y; const int* T; int *W,*R; const float *share,*rank,*counts; const int* apart; const float *pairs,*mass; const int* parent;
    float* ring; const float* ground; float* radius;
    int N,m,w,parts,own,rows,first,last,columns; float S,wide,least; bool far;
    // A row that is drawn in from `by` rows away by row i passes the blocks at its distance: where they give way to it. None if so many places coincide that there are no blocks.
    int give_way(int i,float by,float pull,float* pulls,U* where) const {
        int b=parent[own+i];
        if(b<0) return 0;
        by*=0.125f;
        while(by>columns && parent[b]>=0) { b=parent[b];by*=0.125f; }
        *pulls=pull;*where=U(b-rows)*U(columns)+U(min(max(int(by)-1,0),columns-1));
        return 1;
    }
    // What the known neighbours of row i beyond the rows around it, whose last is at the squared distance `edge`, and the row do to each other goes to `high`. Returns for how many the blocks have to give way.
    // The squares are rounded as those of the rows around: the last of these is not beyond itself.
    template<bool fused> MERIDIAN_WITHIN int draw_in(const Order& a,int i,float edge,XY* high,float* pulls,U* where,float* __restrict__ pool,int* __restrict__ id) {
        const int w=a.w,m=a.m;
        const float most=float(a.N-1),S=a.S,mine=a.mass[a.own+i],away=1.f-a.share[i];
        float *x=pool,*y=x+m,*e=y+m,*rank=e+m,*counts=rank+m,*by=counts+m,*pull=by+m,*held=pull+m;
        const XY c=a.Y[i];
        int size=0,count=0;
        for(int q=0;q<m;q++) if(a.rank[q]>a.least) {
            const int j=a.T[I(i)*m+q];
            const XY t=a.Y[j];
            x[size]=c.x-t.x;y[size]=c.y-t.y;e[size]=square<fused>(x[size],y[size]);id[size]=j;rank[size]=a.rank[q];counts[size]=a.counts[q];
            size+=e[size]>edge;
        }
        for(int t=0;t<size;t++) held[t]=a.own?away*(1.f-a.share[id[t]]):0.f; // a block is drawn in as far as either can be shown its neighbours
        #pragma omp simd
        for(int t=0;t<size;t++) {
            by[t]=min(float(w)*(e[t]/edge),most);
            const float have=1.f/(by[t]+S),there=1.f/(rank[t]+S),want=there+held[t]*(have-there);
            pull[t]=counts[t]*by[t]*have*(want+(logarithm<fused>(want/have)-1.f)*have);
            x[t]*=pull[t]/e[t];y[t]*=pull[t]/e[t];
        }
        XY sum{};
        for(int t=0;t<size;t++) {
            const int j=id[t];
            const float back=a.own?mine/a.mass[a.own+j]:1.f;
            sum.x+=x[t];sum.y+=y[t];high[j].x-=back*x[t];high[j].y-=back*y[t];
            count+=a.give_way(i,by[t],pull[t]*mine,pulls+count,where+count);
        }
        high[i].x+=sum.x;high[i].y+=sum.y;
        return count;
    }
};
constexpr int tables=18,far_tables=8;       // arrays of w, and of m, numbers that a thread needs

// The rows from `begin` to `end`: what they and those around them feel goes to `add`, the pulls of known neighbours beyond the rows around to `high`. Returns how many of these pulls the blocks at
// their distance have to give way to: `pulls`, at the places `where` of the ring.
template<bool fused> MERIDIAN_WITHIN int piece_with(const Order& a,int begin,int end,XY* add,XY* high,float* pulls,U* where,float* __restrict__ pool,int* __restrict__ slots) {
    const int w=a.w;
    // Beyond the last row the pairs are worth nothing, so that every loop runs over w.
    float *d=pool,*p=d+2*w,*l=p+2*w,*minus=l+2*w,*plus=minus+2*w,*x=plus+w,*y=x+w,*e2=y+w,*v=e2+w,*X=v+w,*Z=X+w,*f=Z+w,*un=f+w,*unseen=un+w;
    int *id=slots,*who=id+w,*code=who+w,count=0;
    for(int q=w;q<2*w;q++) { d[q]=huge;p[q]=1.f;l[q]=0.f; }
    for(int i=begin;i<end;i++) {
        const XY c=a.Y[i];
        int *Wi=a.W+I(i)*w,*Ri=a.R+I(i)*w;
        const bool blocks=a.own!=0;
        const float away=1.f-a.share[i],S=a.S,base=blocks?S:a.wide;
        #pragma omp simd
        for(int q=0;q<w;q++) { XY t=a.Y[Wi[q]]; x[q]=c.x-t.x;y[q]=c.y-t.y;un[q]=away*(1.f-a.share[Wi[q]]); }
        #pragma omp simd
        for(int q=0;q<w;q++) {
            float r=0.f,s=0.f;
            r=rank_of<fused>(data_code(Ri[q]));s=rank_of<fused>(found_code(Ri[q]));
            e2[q]=max(square<fused>(x[q],y[q]),tiny);
            v[q]=mad<fused>(un[q],1.f/((blocks?s:min(r,s))+base)-1.f/(r+base),1.f/(r+S));
        }
        // The next step begins with the order of this one, so that few rows have to move.
        bool moved=false;
        for(int q=0;q<w;q++) {
            const float e=e2[q];
            int k=q;
            while(k>0 && d[k-1]>e) { d[k]=d[k-1];id[k]=id[k-1];--k; }
            d[k]=e;id[k]=q;moved|=k!=q;
        }
        const float *px=x,*py=y,*pv=v,*pu=un;
        if(moved) {
            #pragma omp simd
            for(int q=0;q<w;q++) { int k=id[q]; X[q]=x[k];Z[q]=y[k];f[q]=v[k];unseen[q]=un[k];who[q]=Wi[k];code[q]=Ri[k]; }
            std::copy_n(who,w,Wi);std::copy_n(code,w,Ri);
            px=X;py=Z;pv=f;pu=unseen;
        }
        #pragma omp simd
        for(int q=0;q<w;q++) { p[q]=pv[q];l[q]=logarithm<fused>(pv[q]);plus[q]=0.f; }
        std::fill_n(minus,2*w,0.f);
        // The pairs `gap` ranks apart: what the divergence gains if they change places, times the chance that they do, (1 - u^2)^s with u = (d2 - d1) / (d2 + d1), by its series.
        for(int z=0;z<a.parts;z++) {
            const int gap=a.apart[z];
            const float *s=a.pairs+I(z)*w,*dp=s+I(a.parts)*w,*dl=dp+I(a.parts)*w,*d2=d+gap,*p2=p+gap,*l2=l+gap;
            float* back=minus+gap;
            #pragma omp simd
            for(int q=0;q<w;q++) {
                float u=(d2[q]-d[q])/(d2[q]+d[q]);
                u*=u;
                float t=exp16<fused>(max(-0.0625f*s[q]*u*series<fused>(u,1.f/6,0.2f,0.25f,1.f/3,0.5f,1.f),-1.f));
                t*=mad<fused>(p[q]-p2[q],dp[q],(l[q]-l2[q])*dl[q]);
                plus[q]+=t;back[q]+=t;
            }
        }
        #pragma omp simd
        for(int q=0;q<w;q++) f[q]=plus[q]-minus[q];
        if(a.far) count+=Order::draw_in<fused>(a,i,d[w-1],high,pulls+count,where+count,pool+tables*w,slots+3*w);
        if(a.own) {                        // what the blocks at every distance have to give way to
            const float* mine=a.ring+I(a.own-a.rows+i)*a.columns;
            for(int q=0;q<a.columns;q++) if(mine[q]!=0.f) { // what is farther than the list is long, around a block of the last level, counts for its last place
                const int lo=max(min(q,w-1)-2,0),hi=min(q+2,w-1);
                const float k=mine[q]/(a.mass[a.own+i]*float(hi-lo+1));
                for(int t=lo;t<=hi;t++) f[t]-=k;
            }
        }
        const int* others=moved?who:Wi;
        if(a.ground) {                     // a disc wider than the ground of its rows draws the row at its edge in, a narrower one puts it off
            const float each=a.ground[i];
            #pragma omp simd
            for(int q=0;q<w;q++) { const float s=float(q+1),full=s*each; f[q]+=pu[q]*s/(s+a.wide)*((d[q]-full)/(d[q]+full))*min(full/d[q],1.f); }
        }
        #pragma omp simd
        for(int q=a.first;q<a.last;q++) v[q]=logarithm<fused>(d[q]);
        float mean=0;
        for(int q=a.first;q<a.last;q++) mean+=v[q];
        a.radius[i]=0.5f*mean/float(a.last-a.first);
        #pragma omp simd
        for(int q=0;q<w;q++) { float k=f[q]/d[q]; x[q]=k*px[q];y[q]=k*py[q]; }
        Lanes sx,sy;
        int from=0;
        for(;from+L<=w;from+=L) {
            #pragma omp simd
            for(int t=0;t<L;t++) { sx.v[t]+=x[from+t];sy.v[t]+=y[from+t]; }
        }
        for(int t=0;from+t<w;t++) { sx.v[t]+=x[from+t];sy.v[t]+=y[from+t]; }
        if(a.own) {
            const float mine=a.mass[a.own+i];
            for(int q=0;q<w;q++) { const int j=others[q]; const float back=mine/a.mass[a.own+j]; add[j].x-=back*x[q];add[j].y-=back*y[q]; }
        } else for(int q=0;q<w;q++) { XY& t=add[others[q]]; t.x-=x[q];t.y-=y[q]; }
        add[i].x+=Lanes::total(sx);add[i].y+=Lanes::total(sy);
    }
    return count;
}
MERIDIAN_TWO_VERSIONS(int,piece,(const Order& a,int begin,int end,XY* add,XY* high,float* pulls,U* where,float* pool,int* slots),(a,begin,end,add,high,pulls,where,pool,slots))

#if MERIDIAN_PACKET
// The same with 16 places of a list to a register. A list comes into the order of its distances by a network on numbers that hold the leading bits of a distance and, in their lowest bits, the
// place in the list. The last register of a list is filled up with places at a huge distance, whose pairs are worth nothing.
namespace wide {
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
using packet::V;
using packet::Id;
using packet::Mask;
using packet::val;
struct alignas(64) Block { float v[L]; };
constexpr Mask all=65535;

inline Id whole(int n) { return _mm512_set1_epi32(n); }
inline Id places() { return _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); }
inline V real(Id a) { return _mm512_castsi512_ps(a); }
inline Id bits(V a) { return _mm512_castps_si512(a); }
inline V at_least(V a,float b) { return _mm512_max_ps(a,val(b)); }
inline V at_most(V a,float b) { return _mm512_min_ps(a,val(b)); }
inline V mad(V a,V b,V c) { return _mm512_fmadd_ps(a,b,c); }
inline V square(V x,V y) { return at_most(mad(x,x,y*y),huge); }
inline V one_over(V a) { V y=_mm512_rcp14_ps(a); return mad(y,_mm512_fnmadd_ps(a,y,val(1)),y); }
inline V ratio(V a,V b) { V y=_mm512_rcp14_ps(b),q=a*y; return mad(y,_mm512_fnmadd_ps(q,b,a),q); }
inline float total(V v,Mask in=all) { return _mm512_mask_reduce_add_ps(in,v); }
inline Mask first_of(I n) { return n<=0?0:packet::prefix(n); }

// Several registers in step: what one of them has to wait for, the others use.
template<int G> struct Many {
    V v[G];
    V& operator[](int g) { return v[g]; }
    const V& operator[](int g) const { return v[g]; }
};
template<int G,class F> MERIDIAN_WITHIN Many<G> each(const F& of) {
    Many<G> r;
    #pragma GCC unroll 8
    for(int g=0;g<G;g++) r.v[g]=of(g);
    return r;
}
#define MERIDIAN_EACH(expression) each<G>([&](int g) __attribute__((always_inline)) { return expression; })
template<int G> MERIDIAN_WITHIN Many<G> one_over(const Many<G>& a) {
    const Many<G> y=MERIDIAN_EACH(_mm512_rcp14_ps(a[g])),e=MERIDIAN_EACH(_mm512_fnmadd_ps(a[g],y[g],val(1)));
    return MERIDIAN_EACH(mad(y[g],e[g],y[g]));
}
template<int G> MERIDIAN_WITHIN Many<G> logarithm(const Many<G>& x) {
    constexpr int start=0x3f3504f3;
    const Many<G> e=MERIDIAN_EACH(real(_mm512_srai_epi32(_mm512_sub_epi32(bits(x[g]),whole(start)),23)));
    const Many<G> m=MERIDIAN_EACH(real(_mm512_sub_epi32(bits(x[g]),_mm512_slli_epi32(bits(e[g]),23))));
    const Many<G> y=one_over(MERIDIAN_EACH(m[g]+val(1))),u=MERIDIAN_EACH((m[g]-val(1))*y[g]),v=MERIDIAN_EACH(u[g]*u[g]);
    Many<G> p=MERIDIAN_EACH(mad(v[g],val(1.f/7),val(.2f)));
    p=MERIDIAN_EACH(mad(p[g],v[g],val(1.f/3)));p=MERIDIAN_EACH(p[g]*v[g]);p=MERIDIAN_EACH(mad(u[g]+u[g],p[g],u[g]+u[g]));
    return MERIDIAN_EACH(mad(_mm512_cvtepi32_ps(bits(e[g])),val(std::numbers::ln2_v<float>),p[g]));
}
template<int G> MERIDIAN_WITHIN Many<G> power_of_two(const Many<G>& x) {
    const Many<G> n=MERIDIAN_EACH(_mm512_roundscale_ps(x[g],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC)),f=MERIDIAN_EACH(x[g]-n[g]);
    Many<G> p=MERIDIAN_EACH(mad(f[g],val(1.535336188e-4f),val(1.339887440e-3f)));
    for(float c:{9.618437357e-3f,5.550332471e-2f,2.402264791e-1f,6.931472028e-1f,1.f}) p=MERIDIAN_EACH(mad(p[g],f[g],val(c)));
    return MERIDIAN_EACH(_mm512_scalef_ps(p[g],n[g]));
}
inline V logarithm(V x) { return logarithm(Many<1>{{x}})[0]; }
inline float gap2(const float* a,const float* b,int dim) {
    V s{};
    int c=0;
    for(;c+L<=dim;c+=L) { V e=_mm512_loadu_ps(a+c)-_mm512_loadu_ps(b+c); s=mad(e,e,s); }
    if(c<dim) { Mask in=first_of(dim-c); V e=packet::load(a+c,in)-packet::load(b+c,in); s=mad(e,e,s); }
    return min(total(s),huge);
}

// Of the numbers in lanes i and i ^ flip the larger goes to the lanes in `upper`, in each of n registers.
template<int flip,int upper> inline void exchange(V* k,int n) {
    const Id at=_mm512_xor_si512(places(),whole(flip));
    for(int r=0;r<n;r++) { V a=k[r],b=_mm512_permutexvar_ps(at,a); k[r]=_mm512_mask_max_ps(_mm512_min_ps(a,b),Mask(upper),a,b); }
}
inline void exchange(V& a,V& b) { V c=a; a=_mm512_min_ps(c,b);b=_mm512_max_ps(c,b); }
// Batcher's bitonic network, on several lists of n registers one after the other, `all` in step. n: a power of two.
static inline void sorted(V* k,int n,int all) {
    exchange<1,0xaaaa>(k,all);
    exchange<3,0xcccc>(k,all);exchange<1,0xaaaa>(k,all);
    exchange<7,0xf0f0>(k,all);exchange<2,0xcccc>(k,all);exchange<1,0xaaaa>(k,all);
    exchange<15,0xff00>(k,all);exchange<4,0xf0f0>(k,all);exchange<2,0xcccc>(k,all);exchange<1,0xaaaa>(k,all);
    const Id back=_mm512_xor_si512(places(),whole(15));
    for(int run=1;run<n;run*=2) {
        for(V* s=k;s<k+all;s+=2*run) for(int q=0;q<run;q++) { V& b=s[2*run-1-q]; b=_mm512_permutexvar_ps(back,b);exchange(s[q],b); }
        for(int t=run/2;t;t/=2) for(int q=0;q<all;q++) if(!(q&t)) exchange(k[q],k[q+t]);
        exchange<8,0xff00>(k,all);exchange<4,0xf0f0>(k,all);exchange<2,0xcccc>(k,all);exchange<1,0xaaaa>(k,all);
    }
}
// The places `at` of a table of n registers.
inline V look_up(const float* t,Id at,int n) {
    if(n>4) return _mm512_i32gather_ps(at,t,4);
    V a=_mm512_permutex2var_ps(_mm512_load_ps(t),at,_mm512_load_ps(t+L));
    return n<3?a:_mm512_mask_mov_ps(a,_mm512_test_epi32_mask(at,whole(2*L)),_mm512_permutex2var_ps(_mm512_load_ps(t+2*L),at,_mm512_load_ps(t+3*L)));
}
// Rows by their numbers. One after the other: processors that were taught not to leak what they gather take longer for a gather than for its parts.
template<class T> inline void fetch(const T* from,const int* id,int n,T* to) {
    for(int q=0;q<n;q++) {
        T v=from[id[q]];
        #if defined(__GNUC__)
        asm volatile("" : : : );           // keeps the compiler from making a gather of it
        #endif
        to[q]=v;
    }
}
inline packet::Points apart(const float* xy) {
    const Id even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30),odd=_mm512_add_epi32(even,whole(1));
    const V a=_mm512_loadu_ps(xy),b=_mm512_loadu_ps(xy+L);
    return {_mm512_permutex2var_ps(a,even,b),_mm512_permutex2var_ps(a,odd,b)};
}
struct Line {                              // see on_line
    static constexpr int most=4*L;
    alignas(64) float x[most],y[most];
    alignas(64) int same[most];
    int n;
    void through(const float* at,const float* value,int size) {
        n=size;
        for(int j=0;j<n;j++) { x[j]=at[j];y[j]=value[j];same[j]=j && x[j]==x[j-1]?same[j-1]:j; }
    }
    V operator()(V v) const {
        const int r=ceil_div(n,L);
        Id b=whole(1);
        for(int j=1;j<n-1;j++) b=_mm512_mask_add_epi32(b,_mm512_cmp_ps_mask(val(x[j]),v,_CMP_LT_OQ),b,whole(1));
        const Id a=bits(look_up(reinterpret_cast<const float*>(same),_mm512_sub_epi32(b,whole(1)),r));
        const V u=look_up(x,a,r),s=look_up(y,a,r);
        return mad(at_most(at_least(ratio(v-u,at_least(look_up(x,b,r)-u,1e-6f)),0),1),look_up(y,b,r)-s,s);
    }
};

static void profile(const float* X,const float* P,const int* V_,const int* sample,const int* at,float* out,int begin,int end,int first,int dim,int m,int M,int n,Block* pool) {
    // P: the sample, 16 rows at a time, feature by feature
    const int blocks=ceil_div(M,L),order=int(std::bit_ceil(unsigned(blocks)));
    V* key=reinterpret_cast<V*>(pool);
    float *d=pool->v,*e=d+I(order)*L;
    for(int i=begin;i<end;i++) {
        const float* x=X+I(i)*dim;
        for(int b=0;b<order;b++) {
            V s=val(huge);
            if(b<blocks) {
                const Mask in=first_of(M-L*b);
                V t{};
                for(int c=0;c<dim;c++) { V z=val(x[c])-_mm512_load_ps(P+(I(b)*dim+c)*L); t=mad(z,z,t); }
                s=_mm512_mask_mov_ps(s,_mm512_mask_cmpneq_epi32_mask(in,_mm512_maskz_loadu_epi32(in,sample+L*b),whole(first+i)),t);
            }
            key[b]=at_most(s,huge);
        }
        sorted(key,order,order);
        for(int q=0;q<m;q++) e[q]=gap2(x,X+I(V_[I(i)*m+q])*dim,dim);
        for(int q=0;q<n;q++) e[m+q]=m?max(e[m-1],d[at[q]-1]):d[at[q]-1];
        for(int q=0;q<m+n;q+=L) _mm512_mask_storeu_ps(out+I(i)*(m+n)+q,first_of(m+n-q),logarithm(at_most(at_least(packet::load(e+q,first_of(m+n-q)),tiny),huge)));
    }
}

static void around(const Around& a,int begin,int end,Block* pool) {
    const float most=float(a.all-1),top=std::log(most),low=std::log(a.least);
    const V unit=val(2048.f*std::numbers::log2e_v<float>),half=val(.5f);
    float* e=pool->v;
    Line line,found;
    for(int i=begin;i<end;i++) {
        const int *Vi=a.V+I(i)*a.w,*Wi=a.W+I(i)*a.w;
        const float* x=a.X+I(i)*a.dim;
        for(int q=0;q<a.w;q++) e[q]=gap2(x,a.X+I(Vi[q])*a.dim,a.dim);
        line.through(a.line+I(i)*a.n,a.logs,a.n);
        if(a.n0) found.through(a.line0+I(i)*a.n0,a.logs0,a.n0);
        for(int q=0;q<a.w;q+=L) {
            const Mask in=first_of(a.w-q);
            V r=at_least(at_most(line(logarithm(at_least(packet::load(e+q,in),tiny))),top),low),s{};
            if(a.n0) {
                const XY c=a.found[a.first+i];
                const auto t=packet::points(a.found,_mm512_maskz_loadu_epi32(in,Wi+q),in);
                const V z=square(val(c.x)-t.x,val(c.y)-t.y);
                const Mask out=_mm512_cmp_ps_mask(z,val(a.edge0[i]),_CMP_GT_OQ);
                const V l=logarithm(_mm512_mask_mov_ps(at_least(z,tiny),out,at_most(z*val(float(a.w)/a.edge0[i]),most)));
                s=_mm512_mask_mov_ps(at_most(found(l),top),out,l);
            }
            const Id code=_mm512_slli_epi32(_mm512_cvttps_epi32(at_least(mad(unit,r,half),0)),16);
            _mm512_mask_storeu_epi32(a.R+I(i)*a.w+q,in,_mm512_or_si512(code,_mm512_cvttps_epi32(at_least(mad(unit,s,half),0))));
        }
    }
}

// What the rows of one call share.
struct Shared {
    static constexpr int turns=2,step=6;   // rows that take turns; pairs of registers in step
    struct Pair { int at,gap,gain; const float* worth; };          // a register of the nearer rows, how far away the others are, where the result goes
    const Order& a;
    int n,order,cap,margin,near;           // registers of a list, and the next power of two; numbers of a table of a list; numbers before a row of `gain`; registers of known neighbours
    vector<Pair> pairs;                    // those that are worth something
    vector<Mask> known;                    // the known neighbours that may be far away
    std::unique_ptr<Block[]> worth,ranks,spread,places,sizes;     // sizes: how many rows the disc of every place holds; places: what these are worth beside k
    I size;                                // blocks that a thread needs
    explicit Shared(const Order& a) : a(a) {
        n=ceil_div(a.w,L);order=int(std::bit_ceil(unsigned(n)));cap=L*max(order,2);near=ceil_div(a.m,L);margin=L;
        for(int z=0;z<a.parts;z++) margin=max(margin,L*ceil_div(a.apart[z],L));
        const I rows=I(a.parts)*a.w;
        worth=std::make_unique<Block[]>(product(3*I(a.parts),n)+3);ranks=std::make_unique<Block[]>(2*I(near));spread=std::make_unique<Block[]>(n);places=std::make_unique<Block[]>(n);sizes=std::make_unique<Block[]>(n);known.resize(near);
        for(int z=0;z<a.parts;z++) for(int r=0;r<n;r++) {
            Block* to=worth.get()+3*(I(z)*n+r);
            bool any=false;
            for(int q=0;q<L && L*r+q<a.w;q++) {
                const float* s=a.pairs+I(z)*a.w+L*r+q;
                to[0].v[q]=-std::numbers::log2e_v<float>*s[0];to[1].v[q]=s[rows];to[2].v[q]=s[2*rows];any|=s[rows]!=0.f || s[2*rows]!=0.f;
            }
            if(any) pairs.push_back({L*r,a.apart[z],z*(margin+cap)+L*r,to->v});
        }
        while(pairs.size()%step) pairs.push_back({0,1,a.parts*(margin+cap),worth[3*I(a.parts)*n].v});       // worth nothing
        for(int q=0;q<a.w;q++) {
            spread[q/L].v[q%L]=1.f/float(min(q+2,a.w-1)-max(q-2,0)+1);
            places[q/L].v[q%L]=float(q+1)/(float(q+1)+a.wide);
            sizes[q/L].v[q%L]=float(q+1);
        }
        for(int q=0;q<a.m;q++) {
            Block* to=ranks.get()+2*(q/L);
            to[0].v[q%L]=a.counts[q];to[1].v[q%L]=1.f/(a.rank[q]+a.S);
            if(a.rank[q]>a.least) known[q/L]|=Mask(1u<<q%L);
        }
        size=turns*((I(12)*cap+3*I(margin+cap+L)+2*L+I(a.parts+1)*(margin+cap))/L+order);
    }
};

// The list of one row. As it is: the way to every row, the row, and its two ranks; in the order of the distances: the same, how far neither of the two can be shown, the distances, the weights and their
// logarithms.
struct List {
    float *x,*y,*row,*code,*X,*Z,*who,*unseen,*f,*out,*d,*p,*l,*give,*gain;
    int i;
    float away=0;
    V cx,cy;
};

// The rows of a piece, two by two.
struct Lists {
    const Shared& c;
    const Order& a;
    int w,n,now=Shared::turns;
    List list[Shared::turns];
    V* key;
    struct Register { const List* s; const V* key; int at; Mask in; };
    vector<Register> registers;            // of all lists, 8 in step

    Lists(const Shared& c,float* next) : c(c),a(c.a),w(c.a.w),n(c.n) {
        auto take=[&](int size,float v) { float* p=next; next+=size; std::fill_n(p,size,v); return p; };
        const int step=c.margin+c.cap;
        key=reinterpret_cast<V*>(take(Shared::turns*c.order*L,0.f));
        for(List& s:list) {
            for(float** t:{&s.x,&s.y,&s.row,&s.code,&s.X,&s.Z,&s.who,&s.unseen,&s.f}) *t=take(c.cap,0.f);
            for(int r=0;r<n;r++) registers.push_back({&s,key+(&s-list)*c.order+r,L*r,in(r)});
            s.out=take(2*c.cap,0.f);s.d=take(step+L,huge);s.p=take(step+L,1.f);s.l=take(step+L,0.f);s.give=take(c.cap+2*L,0.f)+L;s.gain=take((a.parts+1)*step,0.f)+c.margin;
        }
        while(registers.size()%8) registers.push_back(registers.back());
    }
    Mask in(int r) const { return first_of(w-L*r); }

    void read(int begin) {
        for(int t=0;t<now;t++) {
            List& s=list[t];
            const int i=s.i=begin+t;
            s.away=1.f-a.share[i];s.cx=val(a.Y[i].x);s.cy=val(a.Y[i].y);
            fetch(a.Y,a.W+I(i)*w,w,reinterpret_cast<XY*>(s.out));
        }
        for(int t=0;t<now;t++) {
            List& s=list[t];
            const int i=s.i;
            for(int r=0;r<c.order;r++) {
                V e=val(huge);
                if(r<n) {
                    const Id id=_mm512_maskz_loadu_epi32(in(r),a.W+I(i)*w+L*r);
                    const auto to=apart(s.out+2*L*r);
                    const V ex=s.cx-to.x,ey=s.cy-to.y;
                    _mm512_store_ps(s.x+L*r,ex);_mm512_store_ps(s.y+L*r,ey);_mm512_store_ps(s.row+L*r,real(id));_mm512_store_ps(s.code+L*r,real(_mm512_maskz_loadu_epi32(in(r),a.R+I(i)*w+L*r)));
                    e=_mm512_mask_mov_ps(e,in(r),at_least(square(ex,ey),tiny));
                }
                key[t*c.order+r]=real(_mm512_ternarylogic_epi32(bits(e),_mm512_add_epi32(places(),whole(L*r)),whole(L*c.order-1),0xd8));        // the place in the lowest bits
            }
        }
        sorted(key,c.order,now*c.order);
    }
    void order() {
        constexpr int G=8;
        const Mask blocks=a.own?all:Mask(0);
        const V S=val(a.S),base=blocks?S:val(a.wide),unit=val(1.f/2048),low=real(whole(L*c.order-1));
        for(int first=0;first<now*n;first+=G) {
            const Register* s=registers.data()+first;
            const Many<G> at=MERIDIAN_EACH(_mm512_and_ps(*s[g].key,low));
            const Many<G> q=MERIDIAN_EACH(look_up(s[g].s->code,bits(at[g]),c.order)),ex=MERIDIAN_EACH(look_up(s[g].s->x,bits(at[g]),c.order)),ey=MERIDIAN_EACH(look_up(s[g].s->y,bits(at[g]),c.order));
            for(int g=0;g<G;g++) {
                _mm512_store_ps(s[g].s->X+s[g].at,ex[g]);_mm512_store_ps(s[g].s->Z+s[g].at,ey[g]);_mm512_store_ps(s[g].s->who+s[g].at,look_up(s[g].s->row,bits(at[g]),c.order));
                _mm512_store_ps(s[g].s->d+s[g].at,_mm512_mask_mov_ps(val(huge),s[g].in,at_least(square(ex[g],ey[g]),tiny)));
            }
            for(int g=0;g<G;g++) {
                const List& t=*s[g].s;
                fetch(a.share,reinterpret_cast<const int*>(t.who)+s[g].at,L,t.unseen+s[g].at);
                _mm512_store_ps(t.unseen+s[g].at,val(t.away)*(val(1)-_mm512_load_ps(t.unseen+s[g].at)));
            }
            const Many<G> u=power_of_two(MERIDIAN_EACH(_mm512_cvtepi32_ps(_mm512_srli_epi32(bits(q[g]),16))*unit)),v=power_of_two(MERIDIAN_EACH(_mm512_cvtepi32_ps(_mm512_and_si512(bits(q[g]),whole(0xffff)))*unit));
            const Many<G> data=one_over(MERIDIAN_EACH(u[g]+base)),found=one_over(MERIDIAN_EACH(_mm512_mask_mov_ps(_mm512_min_ps(u[g],v[g]),blocks,v[g])+base)),want=one_over(MERIDIAN_EACH(u[g]+S));
            const Many<G> p=MERIDIAN_EACH(_mm512_mask_mov_ps(val(1),s[g].in,mad(_mm512_load_ps(s[g].s->unseen+s[g].at),found[g]-data[g],want[g]))),l=logarithm(p);
            for(int g=0;g<G;g++) { _mm512_store_ps(s[g].s->p+s[g].at,p[g]);_mm512_store_ps(s[g].s->l+s[g].at,l[g]); }
        }
        for(int t=0;t<now;t++) {           // the keys do not tell distances apart that are nearly the same
            const List& s=list[t];
            bool inverted=false;
            for(int r=0;r<n;r++) inverted|=_mm512_cmp_ps_mask(_mm512_load_ps(s.d+L*r),_mm512_loadu_ps(s.d+L*r+1),_CMP_GT_OQ)!=0;
            if(inverted) for(int q=1;q<w;q++) for(int k=q;k>0 && s.d[k-1]>s.d[k];k--) for(float* v:{s.d,s.p,s.l,s.X,s.Z,s.who,s.unseen}) std::swap(v[k-1],v[k]);
        }
    }
    void compare() {                       // the pairs: see the other piece
        constexpr int G=Shared::step;
        for(int t=0;t<now;t++) for(size_t first=0;first<c.pairs.size();first+=G) {
            const List& s=list[t];
            const Shared::Pair* q=c.pairs.data()+first;
            const Many<G> one=MERIDIAN_EACH(_mm512_load_ps(s.d+q[g].at)),two=MERIDIAN_EACH(_mm512_loadu_ps(s.d+q[g].at+q[g].gap)),less=MERIDIAN_EACH(two[g]-one[g]),sum=MERIDIAN_EACH(two[g]+one[g]);
            const Many<G> y=MERIDIAN_EACH(_mm512_rcp14_ps(sum[g])),rough=MERIDIAN_EACH(less[g]*y[g]),rest=MERIDIAN_EACH(_mm512_fnmadd_ps(rough[g],sum[g],less[g])),v=MERIDIAN_EACH(mad(y[g],rest[g],rough[g]));
            const Many<G> u=MERIDIAN_EACH(v[g]*v[g]);
            Many<G> e=MERIDIAN_EACH(mad(u[g],val(1.f/6),val(.2f)));
            for(float k:{.25f,1.f/3,.5f,1.f}) e=MERIDIAN_EACH(mad(e[g],u[g],val(k)));
            e=MERIDIAN_EACH(e[g]*u[g]);
            const Many<G> chance=power_of_two(MERIDIAN_EACH(at_least(e[g]*_mm512_load_ps(q[g].worth),-24)));
            const Many<G> dl=MERIDIAN_EACH((_mm512_load_ps(s.l+q[g].at)-_mm512_loadu_ps(s.l+q[g].at+q[g].gap))*_mm512_load_ps(q[g].worth+2*L));
            const Many<G> worth=MERIDIAN_EACH(mad(_mm512_load_ps(s.p+q[g].at)-_mm512_loadu_ps(s.p+q[g].at+q[g].gap),_mm512_load_ps(q[g].worth+L),dl[g]));
            for(int g=0;g<G;g++) _mm512_store_ps(s.gain+q[g].gain,chance[g]*worth[g]);
        }
        for(int t=0;t<now;t++) for(int r=0;r<n;r++) {
            V f{};
            for(int z=0;z<a.parts;z++) { const float* v=list[t].gain+z*(c.margin+c.cap)+L*r; f+=_mm512_load_ps(v)-_mm512_loadu_ps(v-a.apart[z]); }
            _mm512_store_ps(list[t].f+L*r,f);
        }
    }
    int far(const List& s,XY* high,float* pulls,U* where) const {          // known neighbours beyond the rows around
        const int i=s.i;
        const float edge=s.d[w-1],most=float(a.N-1),mine=a.mass[a.own+i];
        int count=0;
        alignas(64) U chain[L]={};       // the blocks that the row is in, from the smallest on
        int depth=0;
        V sx{},sy{};
        for(int r=0;r<c.near;r++) if(c.known[r]) {
            const int* id=a.T+I(i)*a.m+L*r;
            const int size=min(L,a.m-L*r);
            fetch(a.Y,id,size,reinterpret_cast<XY*>(s.out));
            const auto t=apart(s.out);
            const V ex=s.cx-t.x,ey=s.cy-t.y,e=square(ex,ey);
            const Mask out=_mm512_mask_cmp_ps_mask(c.known[r],e,val(edge),_CMP_GT_OQ);
            if(!out) continue;
            if(!depth) for(int b=a.parent[a.own+i];b>=0 && depth<L;b=a.parent[b]) chain[depth++]=U(b-a.rows)*U(a.columns);
            const Block* q=c.ranks.get()+2*r;
            const V S=val(a.S),by=at_most(e*val(float(w)/edge),most),have=one_over(by+S);
            V want=_mm512_load_ps(q[1].v);
            if(a.own) {                    // a block is drawn in as far as either can be shown its neighbours
                fetch(a.share,id,size,s.x);
                want=mad(val(s.away)*(val(1)-_mm512_load_ps(s.x)),have-want,want);
            }
            const V pull=_mm512_load_ps(q[0].v)*by*have*mad(logarithm(_mm512_mask_mov_ps(val(1),out,want*(by+S)))-val(1),have,want),k=ratio(pull,e);
            V to_x=k*ex,to_y=k*ey;
            sx=_mm512_mask_add_ps(sx,out,sx,to_x);sy=_mm512_mask_add_ps(sy,out,sy,to_y);
            if(a.own) {
                fetch(a.mass+a.own,id,size,s.x);
                const V back=val(mine)*one_over(_mm512_mask_mov_ps(val(1),out,_mm512_load_ps(s.x)));
                to_x*=back;to_y*=back;
            }
            Block ways[2];
            _mm512_store_ps(ways[0].v,to_x);_mm512_store_ps(ways[1].v,to_y);
            for(unsigned set=out;set;set&=set-1) {
                const int g=std::countr_zero(set);
                XY& to=high[id[g]];
                to.x-=ways[0].v[g];to.y-=ways[1].v[g];
            }
            if(!depth) continue;           // so many places coincide that there are no blocks
            V steps=by*val(.125f);         // see give_way
            Id level=_mm512_setzero_si512();
            for(int l=1;l<depth;l++) {
                const Mask on=_mm512_cmp_ps_mask(steps,val(float(a.columns)),_CMP_GT_OQ);
                if(!on) break;
                steps=_mm512_mask_mul_ps(steps,on,steps,val(.125f));level=_mm512_mask_add_epi32(level,on,level,whole(1));
            }
            const Id column=_mm512_min_epi32(_mm512_max_epi32(_mm512_sub_epi32(_mm512_cvttps_epi32(steps),whole(1)),_mm512_setzero_si512()),whole(a.columns-1));
            _mm512_storeu_ps(pulls+count,_mm512_maskz_compress_ps(out,pull*val(mine)));
            _mm512_storeu_si512(where+count,_mm512_maskz_compress_epi32(out,_mm512_add_epi32(_mm512_permutexvar_epi32(level,_mm512_load_si512(chain)),column)));
            count+=std::popcount(unsigned(out));
        }
        high[i].x+=total(sx);high[i].y+=total(sy);
        return count;
    }
    void make_room(const List& s) const {  // what a block has to give way to, and the ground of a disc
        const int i=s.i;
        if(a.own) {
            const float* mine=a.ring+I(a.own-a.rows+i)*a.columns;
            const V scale=val(1.f/a.mass[a.own+i]);
            for(int r=0;r<n;r++) _mm512_store_ps(s.give+L*r,packet::load(mine+L*r,in(r))*scale*_mm512_load_ps(c.spread[r].v));
            if(a.w<a.columns) s.give[a.w-1]+=std::accumulate(mine+a.w,mine+a.columns,0.f)/a.mass[a.own+i]*c.spread[(a.w-1)/L].v[(a.w-1)%L]; // what is farther than the list is long counts for its last place
            for(int r=0;r<n;r++) {
                const float* v=s.give+L*r;
                _mm512_store_ps(s.f+L*r,_mm512_maskz_sub_ps(in(r),_mm512_load_ps(s.f+L*r),_mm512_load_ps(v)+(_mm512_loadu_ps(v-1)+_mm512_loadu_ps(v+1))+(_mm512_loadu_ps(v-2)+_mm512_loadu_ps(v+2))));
            }
        }
        if(a.ground) {                     // a disc wider than the ground of its rows draws the row at its edge in, a narrower one puts it off
            const V each=val(a.ground[i]);
            for(int r=0;r<n;r++) {
                const V now=_mm512_load_ps(s.d+L*r),full=_mm512_load_ps(c.sizes[r].v)*each,rest=_mm512_div_ps(now-full,now+full)*_mm512_min_ps(_mm512_div_ps(full,now),val(1.f));
                _mm512_store_ps(s.f+L*r,mad(_mm512_load_ps(s.unseen+L*r)*_mm512_load_ps(c.places[r].v),rest,_mm512_load_ps(s.f+L*r)));
            }
        }
        float mean=0;
        for(int r=a.first/L;L*r<a.last;r++) mean+=total(logarithm(_mm512_load_ps(s.d+L*r)),disc(r));
        a.radius[i]=0.5f*mean/float(a.last-a.first);
    }
    Mask disc(int r) const { return Mask(first_of(a.last-L*r)&~first_of(a.first-L*r)); }
    void pull(const List& s,XY* add) const {
        V sx{},sy{};
        const Id left=_mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23),right=_mm512_add_epi32(left,whole(8));
        for(int r=0;r<n;r++) {
            const V k=ratio(_mm512_load_ps(s.f+L*r),_mm512_load_ps(s.d+L*r));
            V fx=k*_mm512_load_ps(s.X+L*r),fy=k*_mm512_load_ps(s.Z+L*r);
            sx+=fx;sy+=fy;
            if(a.own) {
                fetch(a.mass+a.own,reinterpret_cast<const int*>(s.who)+L*r,L,s.y);
                const V back=val(a.mass[a.own+s.i])*one_over(_mm512_load_ps(s.y));
                fx*=back;fy*=back;
            }
            _mm512_store_ps(s.out+2*L*r,_mm512_permutex2var_ps(fx,left,fy));_mm512_store_ps(s.out+2*L*r+L,_mm512_permutex2var_ps(fx,right,fy));
        }
        const int* others=reinterpret_cast<const int*>(s.who);
        for(int q=0;q<w;q++) {
            __m64* to=reinterpret_cast<__m64*>(add+others[q]);
            _mm_storel_pi(to,_mm_sub_ps(_mm_loadl_pi(__m128{},to),_mm_loadl_pi(__m128{},reinterpret_cast<const __m64*>(s.out+2*q))));
        }
        add[s.i].x+=total(sx);add[s.i].y+=total(sy);
    }
};

static int piece(const Shared& c,int begin,int end,XY* add,XY* high,float* pulls,U* where,Block* pool) {
    Lists s(c,pool->v);
    int count=0;
    for(int i=begin;i<end;i+=s.now) {
        s.now=min(Shared::turns,end-i);
        s.read(i);
        s.order();
        s.compare();
        if(c.a.far) for(int t=0;t<s.now;t++) count+=s.far(s.list[t],high,pulls+count,where+count);
        for(int t=0;t<s.now;t++) s.make_room(s.list[t]);
        for(int t=0;t<s.now;t++) s.pull(s.list[t],add);
    }
    return count;
}
#undef MERIDIAN_EACH
#pragma GCC pop_options
} // namespace wide
#endif

static void rank_profile(const Call& a) {
    int N=a.n(0),first=a.n(1),dim=a.n(2),m=a.n(3),M=a.n(4),n=a.n(5);
    auto X=table<float>(a[0],N,dim),P=table<float>(a[1],M,dim);
    auto V=table<int>(a[2],N,m);
    auto sample=a[3].read<int>(M),at=a[4].read<int>(n);
    auto out=out_table<float>(a[5],N,I(m)+n);
    for(int q=0;q<n;q++) require(at[q]>(q?at[q-1]:0) && at[q]<=M);
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        const I blocks=ceil_div(M,L),each=std::bit_ceil(std::uint64_t(blocks))+ceil_div(m+n,L);
        auto turned=std::make_unique<wide::Block[]>(product(blocks,dim)),pool=scratch<wide::Block>(a.threads,each);
        for(int q=0;q<M;q++) for(int c=0;c<dim;c++) turned[I(q/L)*dim+c].v[q%L]=P[I(q)*dim+c];
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(int t=0;t<ceil_div(N,64);t++) wide::profile(X,turned[0].v,V,sample,at,out,64*t,min(64*t+64,N),first,dim,m,M,n,pool.get()+I(omp_get_thread_num())*each);
        return;
    }
#endif
    auto d=scratch<float>(a.threads,M);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int t=0;t<ceil_div(N,64);t++) profile(X,P,V,sample,at,out,64*t,min(64*t+64,N),first,dim,m,M,n,d.get()+I(omp_get_thread_num())*M);
}
static void ranks_around(const Call& a) {
    int N=a.n(0);
    Around p{};
    p.first=a.n(1);p.all=a.n(2);p.dim=a.n(3);p.w=a.n(4);p.n=a.n(5);p.n0=a.n(6);p.least=a.f(7);
    require(p.n>1 && p.n0!=1 && p.all>1);
    p.X=table<float>(a[0],N,p.dim);
    p.V=table<int>(a[1],N,p.w);p.W=table<int>(a[3],N,p.w);
    p.line=table<float>(a[4],N,p.n);p.logs=a[5].read<float>(p.n);
    if(p.n0) { p.found=places(a[2],p.all);p.line0=table<float>(a[6],N,p.n0);p.logs0=a[7].read<float>(p.n0);p.edge0=a[8].read<float>(N); }
    p.R=out_table<int>(a[9],N,p.w);
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4") && max(p.n,p.n0)<=wide::Line::most) {
        const I each=ceil_div(p.w,L);
        auto pool=scratch<wide::Block>(a.threads,each);
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(int t=0;t<ceil_div(N,64);t++) wide::around(p,64*t,min(64*t+64,N),pool.get()+I(omp_get_thread_num())*each);
        return;
    }
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int t=0;t<ceil_div(N,64);t++) around(p,64*t,min(64*t+64,N));
}

static void rank_order(const Call& a) {
    Order p{};
    const int N=p.N=a.n(0),m=p.m=a.n(1),w=p.w=a.n(2);
    p.parts=a.n(3);p.own=a.n(4);p.rows=a.n(5);p.first=a.n(6);p.last=a.n(7);p.wide=a.f(8);p.least=a.f(9);
    require(w>0 && w<=INT32_MAX/64 && p.first<p.last && p.last<=w && N<=INT32_MAX-p.own);
    p.Y=places(a[0],N);p.T=table<int>(a[1],N,m);p.W=out_table<int>(a[2],N,w);p.R=out_table<int>(a[3],N,w);
    p.share=a[4].read<float>(N);p.rank=a[5].read<float>(m);p.counts=a[6].read<float>(m);p.apart=a[7].read<int>(p.parts);
    require(a[8].ndim()==3 && a[8].axis(0)==3 && a[8].axis(1)==p.parts && a[8].axis(2)==w);
    p.pairs=a[8].read<float>(product(3*I(p.parts),w));
    p.S=a[9].read<float>(1)[0];            // the rows that are added to every rank at this step
    p.mass=a[10].read<float>(I(p.own)+N);p.parent=a[11].opt<int>(I(p.own)+N);p.far=p.parent!=nullptr;
    p.columns=a[12].cols();p.ring=a[12].write<float>(a[12].count());p.ground=a[13].opt<float>(N);
    auto g=out_places(a[14],N);
    auto up=a[15].present()?out_places(a[15],N):nullptr;
    p.radius=a[16].write<float>(N);
    require(w<=p.columns && (!p.own || (p.own>=p.rows && I(p.own-p.rows+N)*p.columns<=a[12].count())));
    for(int z=0;z<p.parts;z++) require(p.apart[z]>0 && p.apart[z]<=w);
    if(!N) return;
    const int pieces=min(16,parts(N)),workers=min(a.threads,pieces);
    const bool afar=p.far && up;           // else the pulls from afar go to g like the others
    const I most=p.far?product(N/pieces+1,m)+L:0,cells=a[12].count();
    require(cells<=UINT32_MAX);
    auto low=scratch<XY>(pieces,N),high=scratch<XY>(afar?pieces:0,N);
    auto pulls=scratch<float>(pieces,most);
    auto where=scratch<U>(pieces,most);
    vector<int> many(pieces);
#if MERIDIAN_PACKET
    std::unique_ptr<wide::Shared> shared;
    if(__builtin_cpu_supports("x86-64-v4")) shared=std::make_unique<wide::Shared>(p);
    auto blocks=scratch<wide::Block>(shared?workers:0,shared?shared->size:0);
#endif
    const I floats=I(tables)*w+I(far_tables)*m,ints=I(3)*w+m;
    auto pool=scratch<float>(workers,floats);
    auto slots=scratch<int>(workers,ints);
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp for schedule(static)
        for(int t=0;t<pieces;t++) {
            auto add=low.get()+I(t)*N,beyond=afar?high.get()+I(t)*N:add;
            std::fill_n(add,N,XY{});
            if(afar) std::fill_n(beyond,N,XY{});
            const I worker=omp_get_thread_num();
#if MERIDIAN_PACKET
            if(shared) { many[t]=wide::piece(*shared,cut(N,t,pieces),cut(N,t+1,pieces),add,beyond,pulls.get()+most*t,where.get()+most*t,blocks.get()+worker*shared->size);continue; }
#endif
            many[t]=piece(p,cut(N,t,pieces),cut(N,t+1,pieces),add,beyond,pulls.get()+most*t,where.get()+most*t,pool.get()+worker*floats,slots.get()+worker*ints);
        }
        #pragma omp for schedule(static) nowait
        for(I s=0;s<N;s+=4096) for(int t=0;t<pieces;t++) {
            const XY *v=low.get()+I(t)*N,*u=afar?high.get()+I(t)*N:nullptr;
            const I end=min(s+4096,I(N));
            for(I i=s;i<end;i++) { g[i].x+=v[i].x;g[i].y+=v[i].y; }
            if(u) for(I i=s;i<end;i++) { up[i].x+=u[i].x;up[i].y+=u[i].y; }
        }
        if(p.far) {                        // every worker adds what falls into its part of the ring, in the order of the rows
            const I me=omp_get_thread_num(),all=omp_get_num_threads();
            const U from=U(cells*me/all),size=U(cells*(me+1)/all-cells*me/all);
            for(int t=0;t<pieces;t++) {
                const U* to=where.get()+most*t;
                const float* v=pulls.get()+most*t;
                for(int q=0;q<many[t];q++) if(to[q]-from<size) p.ring[to[q]]+=v[q];
            }
        }
    }
}

static void carried_by(const Call& a) {
    int N=a.n(0),w=a.n(1),fold=a[3].cols();
    auto W=table<int>(a[0],N,w),R=table<int>(a[1],N,w);
    auto cell=a[2].read<int>(N);
    auto over=out_table<int>(a[3],N,fold);
    auto part=out_table<float>(a[4],N,fold);
    require(fold>0);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<N;i++) {
        auto b=over+I(i)*fold;
        auto p=part+I(i)*fold;
        int have=1;
        float total=1.f/float(fold);
        b[0]=cell[i];p[0]=total;
        for(int q=0;q<w;q++) {
            const int c=cell[W[I(i)*w+q]];
            int z=0;
            while(z<have && b[z]!=c) ++z;
            if(z==fold) continue;
            if(z==have) { b[z]=c;p[z]=0.f;++have; }
            const float k=1.f/(float(fold)+rank_of<false>(data_code(R[I(i)*w+q])));
            p[z]+=k;total+=k;
        }
        for(int z=0;z<fold;z++) {
            if(z<have) p[z]/=total;
            else { b[z]=cell[i];p[z]=0.f; }
        }
    }
}

static void pass_on(const Call& a) {
    int N=a.n(0);
    auto g=out_places(a[0],N);
    auto above=places(a[1],a[1].rows());
    const int fold=a[2].cols();
    auto over=table<int>(a[2],N,fold);
    auto part=table<float>(a[3],N,fold);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<N;i++) {
        XY s=g[i];
        for(int q=0;q<fold;q++) { const XY t=above[over[I(i)*fold+q]]; const float k=part[I(i)*fold+q]; s.x+=k*t.x;s.y+=k*t.y; }
        g[i]=s;
    }
}

template<bool fused> MERIDIAN_WITHIN void move_with(const Call& a,XY* __restrict__ Y,XY* __restrict__ g,const XY* __restrict__ beyond,XY* __restrict__ v,const float* __restrict__ radius,int begin,int end) {
    const float *pace=a[5].read<float>(2),weight=pace[0],rate=pace[1],typical=a.f(1),keep=a.f(2),soft=a.f(3);
    if(beyond) for(int i=begin;i<end;i++) { g[i].x+=beyond[i].x;g[i].y+=beyond[i].y; }
    #pragma omp simd
    for(int i=begin;i<end;i++) {
        const float unit=exponential<fused>(min(radius[i],typical)),k=-2.f*weight*unit,x=k*g[i].x,y=k*g[i].y,c=(1.f-keep)/(soft+std::sqrt(x*x+y*y));
        v[i].x=keep*v[i].x+c*x;v[i].y=keep*v[i].y+c*y;
        Y[i].x+=rate*unit*v[i].x;Y[i].y+=rate*unit*v[i].y;
        g[i].x=0;g[i].y=0;
    }
}
MERIDIAN_TWO_VERSIONS(void,move,(const Call& a,XY* Y,XY* g,const XY* beyond,XY* v,const float* radius,int begin,int end),(a,Y,g,beyond,v,radius,begin,end))
static void order_step(const Call& a) {
    int N=a.n(0);
    auto Y=out_places(a[0],N),g=out_places(a[1],N),v=out_places(a[3],N);
    auto beyond=a[2].present()?places(a[2],N):nullptr;
    auto radius=a[4].read<float>(N);
    a[5].read<float>(2);a.f(3);            // all numbers are there: nothing is thrown among the threads
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int t=0;t<ceil_div(N,1024);t++) move(a,Y,g,beyond,v,radius,1024*t,min(1024*t+1024,N));
}

static bool execute(Name name,const Call& a) {
    if(name=="rank_order") rank_order(a);
    else if(name=="order_step") order_step(a);
    else if(name=="pass_on") pass_on(a);
    else if(name=="group_sums") group_sums(a);
    else if(name=="carried_by") carried_by(a);
    else if(name=="ranks_around") ranks_around(a);
    else if(name=="rank_profile") rank_profile(a);
    else if(name=="found_order") found_order(a);
    else if(name=="found_ground") found_ground(a);
    else return false;
    return true;
}
#undef MERIDIAN_WITHIN
#undef MERIDIAN_TWO_VERSIONS
} // namespace meridian::descent
