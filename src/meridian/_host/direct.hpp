// Direct pairs that complete the open part of the push on a mesh, all
// pairs of a small map, and whole sums for rows outside the mesh.
#pragma once
#include "field.hpp"
#include "kernel.hpp"
#include "packet.hpp"
namespace meridian::direct {
using kernel::cauchy;using kernel::flat;using kernel::taylor1;using kernel::taylor2;

inline int cell(float y,float zero,float inv,int n) {
    float t=(y-zero)*inv;
    return !(t>0)?0:t>=n?n-1:int(t);
}
static void count(const Call& a) {
    int n=a.n(0),nc=a.n(1),extent=num(I(nc)*nc);
    auto y=a[0].xy(n); auto far=a[1].read<Byte>(n);auto box=a[2].read<float>(3);
    auto hist=a[3].write<int>(I(extent)+1),slot=a[4].write<int>(n),id=a[5].write<int>(n);
    float inv=1.f/(a.f(2)*box[2]);
    for(int i=0;i<n;i++) {
        int c=far[i]?extent:cell(y[i].x,box[0],inv,nc)*nc+cell(y[i].y,box[1],inv,nc);
        id[i]=c;slot[i]=hist[c]++;
    }
}
static void reorder(const Call& a) {
    int n=a.n(0),m=a[3].rows();
    auto y=a[0].xy(n);auto id=a[1].read<int>(n),slot=a[2].read<int>(n);
    auto end=a[3].read<int>(m),hist=a[4].read<int>(m);
    auto x=a[5].out_xy(n);auto row=a[6].write<int>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        int c=id[i],p=end[c]-hist[c]+slot[i];
        x[p]=y[i];row[p]=i;
    }
}

// The cells of the direct pairs. T is s at the edge of their range, where
// the open part is the kernel itself: edge1 = T^-3/2, edge2 = T^-5/2.
struct Cells {
    const int* end;
    int nc;
    float x,y,inv,near,edge1,edge2;
    Cells(const Buffer& ranges,const Buffer& origin,int n,float reach):Cells(origin,n,reach) {
        end=ranges.opt<int>(I(n)*n);
    }
    Cells(const Buffer& origin,int n,float reach):end(nullptr),nc(n) {
        auto box=origin.read<float>(3); x=box[0]; y=box[1];
        float radius=reach*box[2];
        inv=1.f/radius;near=1.f/(sq(radius)*flat);
        edge1=near*std::sqrt(near);edge2=edge1*near;
    }
    int size() const { return end&&nc?end[I(nc)*nc-1]:0; }
    template<class Fn> inline void ranges(XY at,Fn fn) const {
        int i=cell(at.x,x,inv,nc),j=cell(at.y,y,inv,nc);
        for(int c=max(i-1,0);c<=min(i+1,nc-1);c++) {
            I first=I(c)*nc+max(j-1,0),last=I(c)*nc+min(j+1,nc-1);
            fn(first?end[first-1]:0,end[last]);
        }
    }
};

// What a row gets: its gradient, the potential, the rows that it holds.
// u: the weights of its partners, or none.
struct Image {
    XY *g;
    float *p,*held;
    const float *u=nullptr;
    Image(const Call& a,int j,int n,bool weighted=true) {
        g=a[j].out_xy(n);p=a[j+1].write<float>(n);held=a[j+2].opt_out<float>(n);
        if(weighted) u=a[j+3].opt<float>(n);
    }
    void add(int i,float fx,float fy,float pot,float rows,bool alone) const {
        if(alone) { g[i]={0,0};p[i]=0;if(held) held[i]=0; }
        p[i]+=pot;g[i].x-=2*fx;g[i].y-=2*fy;
        if(held) held[i]+=rows;
    }
};

template<bool weighted> MERIDIAN_MULTIVERSION static void pairs(
        const Image& out,const Cells& cells,const int* row,const XY* xy,
        const float* x,const float* z,int begin,int finish,bool alone) {
    for(int p=begin;p<finish;p++) {
        XY v=xy[p];
        float fx=0,fy=0,pot=0,rows=0;
        cells.ranges(v,[&](int lo,int hi) {
            float ux=0,uy=0,s=0,h=0;
            #pragma omp simd reduction(+:ux,uy,s,h)
            for(int j=lo;j<hi;j++) {
                float dx=v.x-x[j],dy=v.y-z[j],t=1.f+(sq(dx)+sq(dy))*flat,w=1.f-t*cells.near;
                auto l=cauchy(t);
                bool in=w>0.f && j!=p;
                float e=in?l.k-cells.edge1*taylor1(w):0.f,g=in?l.k*l.q-cells.edge2*taylor2(w):0.f;
                h+=g;
                if constexpr(weighted) { e*=out.u[j];g*=out.u[j]; }
                s+=e;ux+=g*dx;uy+=g*dy;
            }
            fx+=ux;fy+=uy;pot+=s;rows+=h;
        });
        out.add(row[p],fx,fy,pot,rows,alone);
    }
}
#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;

// The sums of one row over strips of its neighbours, whole packets with a
// masked tail. Every lane has the same polynomials as the portable loop.
struct Sums {
    V x,y,near,edge1,edge2,s{},h{},fx{},fy{};
    Sums(float px,float py,const Cells& c):x(val(px)),y(val(py)),near(val(c.near)),edge1(val(c.edge1)),edge2(val(c.edge2)) {}
    template<bool weighted> MERIDIAN_INLINE void strip(const float* bx,const float* by,const float* u,I self,I lo,I hi) {
        for(I j=lo;j<hi;j+=16) {
            Mask m=prefix(hi-j);
            if(U(self-j)<16) m&=~(1u<<(self-j));
            V dx=x-load(bx+j,m),dy=y-load(by+j,m);
            V t=1.f+(dx*dx+dy*dy)*flat,w=1.f-t*near;
            Mask in=_mm512_mask_cmp_ps_mask(m,w,V{},_CMP_GT_OQ);
            auto l=cauchy(t);
            V e=_mm512_maskz_sub_ps(in,l.k,edge1*taylor1(w)),g=_mm512_maskz_sub_ps(in,l.k*l.q,edge2*taylor2(w));
            h+=g;
            if constexpr(weighted) { V q=load(u+j,m);e*=q;g*=q; }
            s+=e;fx+=g*dx;fy+=g*dy;
        }
    }
};
template<bool weighted>
__attribute__((noinline)) static void pairs(
        const Image& out,const Cells& cells,const int* row,const XY* xy,
        const float* x,const float* z,int begin,int finish,bool alone) {
    for(int p=begin;p<finish;p++) {
        Sums sums(xy[p].x,xy[p].y,cells);
        cells.ranges(xy[p],[&](int lo,int hi) __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma"))) { sums.strip<weighted>(x,z,out.u,p,lo,hi); });
        out.add(row[p],sum(sums.fx),sum(sums.fy),sum(sums.s),sum(sums.h),alone);
    }
}

// Fused direct completion from raw row order. x strips, then y within x.
struct Stripe {
    const XY *xy; const Byte *far; const float *weight; int *row;
    int n, nx, ny, parts;
    float x0,y0,sx,sy,r;
    float *x,*y,*q;
    int *offs,*order,*h;
};
static void build(const Stripe& b) {
    #pragma omp for schedule(static)
    for(int p=0;p<b.parts;p++) {
        auto h=b.h+I(p)*b.nx;
        std::fill_n(h,b.nx,0);
        for(int i=cut(b.n,p,b.parts);i<cut(b.n,p+1,b.parts);i++) {
            if(b.far[i])continue;
            h[direct::cell(b.xy[i].x,b.x0,b.sx,b.nx)]++;
        }
    }
    #pragma omp single
    {
        int cur=0;
        for(int ci=0;ci<b.nx;ci++) {
            for(int p=0;p<b.parts;p++) {
                auto& at=b.h[I(p)*b.nx+ci]; int snap=at;
                at=cur;cur+=snap;
            }
        }
        b.offs[I(b.nx)*b.ny]=cur;
    }
    #pragma omp for schedule(static)
    for(int p=0;p<b.parts;p++) {
        auto h=b.h+I(p)*b.nx;
        for(int i=cut(b.n,p,b.parts);i<cut(b.n,p+1,b.parts);i++) {
            if(b.far[i])continue;
            b.order[h[direct::cell(b.xy[i].x,b.x0,b.sx,b.nx)]++]=i;
        }
    }
    #pragma omp for schedule(dynamic,1)
    for(int ci=0;ci<b.nx;ci++) {
        auto base=b.offs+I(ci)*b.ny;
        int *ends=b.h+I(b.parts-1)*b.nx;
        int lo=ci?ends[ci-1]:0,hi=ends[ci];
        std::fill_n(base,b.ny,0);
        for(int j=lo;j<hi;j++) {
            int i=b.order[j];
            base[direct::cell(b.xy[i].y,b.y0,b.sy,b.ny)]++;
        }
        int cur=lo;
        for(int l=0;l<b.ny;l++){cur+=base[l];base[l]=cur;}
        for(int j=hi-1;j>=lo;j--) {
            int i=b.order[j];
            int at=--base[direct::cell(b.xy[i].y,b.y0,b.sy,b.ny)];
            b.row[at]=i;
            b.x[at]=b.xy[i].x;b.y[at]=b.xy[i].y;b.q[at]=b.weight[i];
        }
    }
}
// A passing pair has each coordinate strictly less than r apart.
// Project its disk on both axes; rounding each endpoint and then
// mapping it to a cell is monotone. The test s < T, not membership
// in the coarse square, determines the support.
__attribute__((noinline)) static void pair_grad(const Stripe& b,const Cells& c,const Image& out,int begin,int end) {
    for(int p=begin;p<end;p++) {
        float x=b.x[p],y=b.y[p];
        int left=direct::cell(x-b.r,b.x0,b.sx,b.nx),right=direct::cell(x+b.r,b.x0,b.sx,b.nx);
        int bottom=direct::cell(y-b.r,b.y0,b.sy,b.ny),top=direct::cell(y+b.r,b.y0,b.sy,b.ny);
        Sums sums(x,y,c);
        for(int ci=left;ci<=right;ci++) sums.strip<true>(b.x,b.y,b.q,p,b.offs[I(ci)*b.ny+bottom],b.offs[I(ci)*b.ny+top+1]);
        out.add(b.row[p],sum(sums.fx),sum(sums.fy),sum(sums.s),sum(sums.h),false);
    }
}
// A step keeps values only at the original sites. When the cell
// index is needed later at trial positions, the general path retains it.
static void weighted(const Call& a){
    int n=a.n(0),nc=a.n(1);
    // The CPU cutoff spans four mesh cells. Put one mesh column
    // per inner bucket and two rows per strip to group contiguous loads.
    constexpr int q=2,w=4;
    int nx=num(I(nc)*q),ny=num(I(nc)*w);
    auto xy=a[0].xy(n);auto far=a[1].read<Byte>(n);
    Cells c(a[2],nc,a.f(2));
    Image out(a,4,n,false);                // each brings the weight of the other itself
    auto weight=a[3].read<float>(n);
    require(n>0 && nc>0 && I(nc)*nc<=INT32_MAX);
    int blocks=parts(n);
    auto data=scratch<float>(n,3);auto ids=scratch<int>(n,2);
    auto hist=scratch<int>(1,I(nx)*(ny+blocks)+1);
    Stripe b{xy,far,weight,ids.get(),n,nx,ny,blocks,c.x,c.y,c.inv*q,c.inv*w,a.f(2)*a[2].read<float>(3)[2],
             data.get(),data.get()+n,data.get()+I(2)*n,hist.get(),ids.get()+n,hist.get()+I(nx)*ny+1};
    #pragma omp parallel num_threads(a.threads)
    {
        build(b);
        int used=b.offs[I(nx)*ny];
        #pragma omp for schedule(dynamic,1)
        for(I i=0;i<used;i+=256) pair_grad(b,c,out,int(i),int(min(i+256,I(used))));
    }
}

// Long-range sums. A lane owns one destination, so the source order,
// including the wider accumulator in the reverse direction, never changes.
template<bool> struct Precision;
template<> struct Precision<true> { using F=__m256; using A=__m512d; };
template<> struct Precision<false> { using F=V; using A=V; };
template<bool outside>
__attribute__((noinline)) static void across(const Image& out,const XY* y,const int* far,
        const Byte* is_far,int cols,int first,int stop) {
    constexpr int lanes=outside?8:16;
    using F=typename Precision<outside>::F;
    using A=typename Precision<outside>::A;
    for(I start=first;start<stop;start+=lanes) {
        int count=int(min(I(lanes),stop-start));
        F x{},z{};
        for(int l=0;l<count;l++) {
            auto v=y[outside?far[start+l]:start+l];x[l]=v.x;z[l]=v.y;
        }
        A p{},h{},fx{},fy{};
        for(int k=0;k<cols;k++) {
            int j=outside?k:far[k];
            if constexpr(outside) if(is_far[j]) continue;
            F dx=x-y[j].x,dy=z-y[j].y;
            auto l=cauchy(1.f+(dx*dx+dy*dy)*flat);
            if constexpr(!outside) {
                if(j>=start && j<start+lanes) l.k[j-start]=0.f;
            }
            F g=l.k*l.q;
            h+=__builtin_convertvector(g,A);
            if(out.u) { l.k*=out.u[j];g*=out.u[j]; }
            p+=__builtin_convertvector(l.k,A);
            fx+=__builtin_convertvector(g*dx,A);fy+=__builtin_convertvector(g*dy,A);
        }
        for(int l=0;l<count;l++) out.add(outside?far[start+l]:int(start)+l,float(fx[l]),float(fy[l]),float(p[l]),float(h[l]),false);
    }
}

// Rigid proposals: the rows outside the mesh at the new places.
__attribute__((noinline)) static void edge(const XY* q,const XY* s,const float* weight,
        int m,float* out,int first,int stop) {
    constexpr int lanes=16;
    for(I start=first;start<stop;start+=lanes) {
        int count=int(min(I(lanes),stop-start));
        V x{},y{},total{};
        for(int l=0;l<count;l++) { auto p=q[start+l];x[l]=p.x;y[l]=p.y; }
        for(int j=0;j<m;j++) {
            V dx=x-s[j].x,dy=y-s[j].y;
            total+=(weight?weight[j]:1.f)*cauchy(1.f+(dx*dx+dy*dy)*flat).k;
        }
        for(int l=0;l<count;l++) if(std::isfinite(out[start+l])) out[start+l]+=total[l];
    }
}

// The three bars of a stencil have different lengths. Evaluate their
// terms in packets but add each bar in original distance-table order.
__attribute__((noinline)) static float field_at(const Cells& cells,XY v,const XY* points,const float* q) {
    V vx=val(v.x),vy=val(v.y);
    Id even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    Id odd=_mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
    float result=0;
    int x=cell(v.x,cells.x,cells.inv,cells.nc),y=cell(v.y,cells.y,cells.inv,cells.nc);
    for(int j=max(0,x-1);j<=min(cells.nc-1,x+1);j++) {
        I first=I(j)*cells.nc+max(0,y-1),last=I(j)*cells.nc+min(cells.nc-1,y+1);
        int lo=first?cells.end[first-1]:0,hi=cells.end[last];float s=0;
        for(I p=lo;p<hi;p+=16) {
            Mask valid=prefix(hi-p);
            V a=_mm512_maskz_loadu_ps(prefix(2*(hi-p)),points+p);
            V b=p+8<hi?_mm512_maskz_loadu_ps(prefix(2*(hi-p-8)),points+p+8):V{};
            V dx=vx-_mm512_permutex2var_ps(a,even,b),dy=vy-_mm512_permutex2var_ps(a,odd,b);
            V t=1.f+(dx*dx+dy*dy)*flat,w=1.f-t*cells.near;
            Mask keep=_mm512_mask_cmp_ps_mask(valid,w,V{},_CMP_GT_OQ);
            if(!keep) continue;
            V u=_mm512_maskz_sub_ps(keep,cauchy(t).k,cells.edge1*taylor1(w));
            if(q) u*=load(q+p,valid);
            for(int l=0;l<16;l++)s+=u[l];
        }
        result+=s;
    }
    return result;
}
} // wide
#pragma GCC pop_options
#endif

static void near(const Call& a) {
    int n=a.n(0);bool alone=a.n(3)!=0;
    auto xy=a[0].xy(n);auto row=a[2].read<int>(n);
    Cells cells(a[1],a[3],a.n(1),a.f(2));
    Image out(a,4,n);
    int count=cells.size(); require(count>=0 && count<=n);
    auto x=scratch<float>(count,2);auto y=x.get()+count;
    auto call=out.u?pairs<true>:pairs<false>;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) call=out.u?wide::pairs<true>:wide::pairs<false>;
#endif
    #pragma omp parallel num_threads(a.threads)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<count;i++) { x[i]=xy[i].x;y[i]=xy[i].y; }
        #pragma omp for schedule(dynamic,1)
        for(I i=0;i<count;i+=256) {
            call(out,cells,row,xy,x.get(),y,int(i),int(min(i+256,I(count))),alone);
        }
    }
}

static void potential(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto y=a[0].xy(n);
    Cells cells(a[3],a[4],a.n(3),a.f(4));
    int nf=cells.size();
    auto source=a[1].present()?a[1].xy(a[1].rows()):nullptr;
    auto weight=a[2].opt<float>(nf);
    auto phi=a[5].present()?a[5].mat<float>(m,m):nullptr;
    auto out=a[6].write<float>(n);
    bool near=a.n(5) && nf;
    require(!near || (source && a[1].rows()>=nf));
    field::Origin box(a[4],0,0,max(4,m),max(4,m));
#if MERIDIAN_PACKET
    bool packet=__builtin_cpu_supports("x86-64-v4");
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,256)
    for(int i=0;i<n;i++) {
        XY v=y[i];float p=0;
        if(phi) {
            auto r=box.map(v);
            if(!box.contains(r)) { out[i]=INFINITY;continue; }
            p=box.value(r,phi);
        }
        if(near) {
#if MERIDIAN_PACKET
            if(packet) {
                out[i]=p+wide::field_at(cells,v,source,weight);
                continue;
            }
#endif
            float s=0;
            cells.ranges(v,[&](int lo,int hi) {
                float u=0;
                #pragma omp simd reduction(+:u)
                for(int j=lo;j<hi;j++) {
                    float t=1.f+(sq(v.x-source[j].x)+sq(v.y-source[j].y))*flat,w=1.f-t*cells.near;
                    float e=w>0.f?cauchy(t).k-cells.edge1*taylor1(w):0.f;
                    u+=weight?weight[j]*e:e;
                }
                s+=u;
            });
            p+=s;
        }
        out[i]=p;
    }
}

static void fringe(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto q=a[0].xy(n),s=a[1].xy(m);auto weight=a[2].opt<float>(m);
    auto out=a[3].write<float>(n);
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(I i=0;i<n;i+=16) wide::edge(q,s,weight,m,out,int(i),int(min(i+16,I(n))));
        return;
    }
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        if(!std::isfinite(out[i])) continue;
        XY v=q[i];float u=0;
        #pragma omp simd reduction(+:u)
        for(int j=0;j<m;j++) u+=(weight?weight[j]:1.f)*cauchy(1.f+(sq(v.x-s[j].x)+sq(v.y-s[j].y))*flat).k;
        out[i]+=u;
    }
}

// Fringes are evaluated in both directions. The potentially much longer
// interior-to-fringe sum retains the portable double accumulators.
template<bool outside> static void beyond(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto y=a[0].xy(n);auto far=a[1].read<int>(m);
    auto is_far=outside?a[2].read<Byte>(n):nullptr;
    Image out(a,2+outside,n);
    int rows=outside?m:n,cols=outside?n:m;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        constexpr int width=outside?8:16;
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(I i=0;i<rows;i+=width) wide::across<outside>(out,y,far,is_far,cols,int(i),int(min(i+width,I(rows))));
        return;
    }
#endif
    using Sum=std::conditional_t<outside,double,float>;
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int t=0;t<rows;t++) {
        int i=outside?far[t]:t;auto v=y[i];
        Sum fx=0,fy=0,p=0,h=0;
        #pragma omp simd reduction(+:fx,fy,p,h)
        for(int l=0;l<cols;l++) {
            int j=outside?l:far[l];
            float x=v.x-y[j].x,z=v.y-y[j].y,u=out.u?out.u[j]:1.f;
            auto s=cauchy(1.f+(x*x+z*z)*flat);
            float k=(outside?is_far[j]!=0:i==j)?0.f:s.k,g=k*s.q;
            p+=u*k;h+=g;fx+=u*g*x;fy+=u*g*z;
        }
        out.add(i,float(fx),float(fy),float(p),float(h),false);
    }
}

// The field is complete but for the row itself. The potential of a lone
// row can be less than what a Fourier plane rounds: it is never less than
// what all others on the mesh give from the far corner of its window.
static void finish(const Call& a) {
    int n=a.n(0);float own=a.f(1);double least=a.d(2);
    auto far=a[0].read<Byte>(n);Image out(a,1,n);
    auto load=a[5].write<float>(n);auto total=a[6].write<double>(1);
    constexpr int blocks=64;
    auto summed=[&](auto&& block) {
        double partial[blocks]{};
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(int p=0;p<blocks;p++) partial[p]=block(cut(n,p,blocks),cut(n,p+1,blocks));
        return std::accumulate(partial,partial+blocks,0.);
    };
    double inside=summed([&](int lo,int hi) { double s=0;for(int i=lo;i<hi;i++) if(!far[i]) s+=out.u?out.u[i]:1.f;return s; });
    double sum=summed([&](int lo,int hi) {
        double s=0;
        for(int i=lo;i<hi;i++) {
            float u=out.u?out.u[i]:1.f;
            if(!far[i]) out.p[i]=max(out.p[i]-u*own,float(least*(inside-u)));
            if(out.held) out.held[i]=max(out.held[i],0.f);
            load[i]=u*out.p[i];s+=load[i];
        }
        return s;
    });
    total[0]=max(sum,1.e-30);
    float scale=float(2./total[0]);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        float f=scale*(out.u?out.u[i]:1.f);
        out.g[i].x*=f;out.g[i].y*=f;
    }
}

static bool execute(Name name,const Call& a) {
#if MERIDIAN_PACKET
    if(name=="weighted_pairs" && __builtin_cpu_supports("x86-64-v4")) {
        wide::weighted(a);
        return true;
    }
#endif
    if(name=="count_cells") count(a);
    else if(name=="sort_cells") reorder(a);
    else if(name=="near_pairs") near(a);
    else if(name=="potential_at") potential(a);
    else if(name=="add_fringe") fringe(a);
    else if(name=="far_on_all") beyond<false>(a);
    else if(name=="all_on_far") beyond<true>(a);
    else if(name=="finish") finish(a);
    else return false;
    return true;
}
} // namespace meridian::direct
