// The order of the rows around the patches. Row panels and slots use
// exactly the compact encoding from targets.hpp.
#pragma once
#include "packet.hpp"
#include "kernel.hpp"
#include <cstring>

namespace meridian::order {
// A curve: what rank a distance on the map usually has in the data. Bins of
// the squared distance: its exponent and the first bits of its mantissa, one
// for all pairs, three inside of a body. Four rows of values per curve, as
// in _targets_cuda.py: offset and slope of E (pairwise), the integral of E
// up to where the bin begins, and the root of the distance there. Curve 0 is
// that of all pairs, 1 + j that of the body around patch j.
constexpr int places=64,one=0x3f800000,fine=22,finer=20;
template<int width> MERIDIAN_INLINE int bin(float e) {
    int b; std::memcpy(&b,&e,sizeof b);
    b=(b-one)>>width;
    return b<0?0:b>=places?places-1:b;
}
// What it is worth to a pair of this rank to be as far apart as a.
MERIDIAN_INLINE float worth(const float* curve,float e,float a,float goal) {
    const int k=bin<fine>(e);
    const float from=curve[3*places+k],t=a-from;
    return goal*a-(curve[2*places+k]+t*(curve[2*k]+curve[2*k+1]*(from+.5f*t)));
}

// The patches, four numbers each (place, variance, share of all rows), and
// the ranks in the data, a byte a pair: panels of 256 rows, patch by patch.
struct Table {
    const float *patch,*curve;
    const Byte* code;
    float low,step;
    int rows,n;
    Table(const Call& a,int b,int total,int count,bool known=true) : rows(total),n(count) {
        patch=a[b].mat<float>(n,4); code=a[b+1].read<Byte>(product(rows,n));
        auto d=a[b+2].read<float>(2); low=d[0]; step=d[1];
        curve=known?a[b+3].read<float>(4*places):nullptr;
    }
    int panel(int i) const { return min(256,rows-(i&~255)); }        // the rows of the panel that row i is in
    const Byte* ranks(int i) const { return code+I(i&~255)*n+(i&255); }      // of row i: the next patch is as many bytes further
};

// What the bytes of the ranks among all pairs ask for inside of a body: the
// rank in the column of a patch, if every row counts by its share in the
// body around that patch.
static void body_ranks(const Call& a) {
    const int rows=a.n(0),n=a.n(1),m=a[2].cols();
    auto code=a[0].read<Byte>(product(rows,n)); auto main=a[1].read<int>(rows);
    auto share=a[2].mat<float>(n,m); auto goal=a[3].dest<float>(n,256);
    for(int i=0;i<rows;i++) require(main[i]>=0 && main[i]<m);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<n;p++) {
        const float* own=share+I(p)*m;
        double sum[256]{},all=0,below=0;
        for(int i=0;i<rows;i+=256) {
            const int count=min(256,rows-i); const Byte* c=code+I(i)*n+I(p)*count;
            for(int l=0;l<count;l++) sum[c[l]]+=own[main[i+l]];
        }
        for(double x:sum) all+=x;
        for(int k=0;k<256;k++) {
            goal[I(p)*256+k]=float(std::sqrt(12.)*((below+.5*sum[k])/max(all,1e-300)-.5));
            below+=sum[k];
        }
    }
}

// Weight, weighted root and weighted rank of the pairs in every bin, from
// the rows that stand for all: over all pairs, and in every body, whose
// distances are told in units of their mean square there. The parts of the
// patches are summed in their order, whatever the number of workers.
MERIDIAN_MULTIVERSION static void roots(const float* x,const float* y,int m,const float* z,float b2,float wide,float* a,int* k,float* b,int* q) {
    #pragma omp simd
    for(int s=0;s<m;s++) {
        const float dx=x[s]-z[0],dy=y[s]-z[1],d=dx*dx+dy*dy+z[2],e=d+b2,f=1.f+d/wide;
        a[s]=std::sqrt(std::sqrt(e)); k[s]=bin<fine>(e);
        b[s]=std::sqrt(std::sqrt(f)); q[s]=bin<finer>(f);
    }
}
static void bins(const Call& a) {
    const int m=a.n(0),n=a.n(1),rows=a[0].rows(),wide=a[5].cols(); const float b2=a.f(2);
    Table t(a,1,rows,n,false);
    auto y=a[0].xy(rows); auto main=a[4].read<int>(rows); auto share=a[5].mat<float>(n,wide),goal=a[6].mat<float>(n,256);
    auto sample=a[7].read<int>(m); auto each=a[8].read<float>(m); auto unit=a[9].write<float>(n); auto total=a[10].write<double>(I(1+n)*places*3);
    auto at=scratch<float>(2,m); auto from=scratch<const Byte*>(m,1); auto own=scratch<int>(m,2);
    for(int s=0;s<m;s++) {
        const int i=sample[s]; require(i>=0 && i<rows && main[i]>=0 && main[i]<wide);
        at[s]=y[i].x; at[m+s]=y[i].y; from[s]=t.ranks(i); own[2*s]=main[i]; own[2*s+1]=t.panel(i);
    }
    auto part=scratch<double>(n,places*3);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<n;p++) {
        const float *z=t.patch+4*p,*with=share+I(p)*wide,*ask=goal+I(p)*256;
        double *all=part.get()+I(p)*places*3,*body=total+I(1+p)*places*3,w=0,d=0;
        std::fill(all,all+places*3,0.); std::fill(body,body+places*3,0.);
        for(int s=0;s<m;s++) {
            const float dx=at[s]-z[0],dy=at[m+s]-z[1],u=each[s]*with[own[2*s]];
            w+=u; d+=double(u)*(dx*dx+dy*dy+z[2]);
        }
        const float mean=w>0?max(float(d/w),1e-20f):1e12f; // a body that no row of the sample tells adds nothing
        unit[p]=mean;
        for(int s=0;s<m;s+=256) {
            const int count=min(256,m-s);
            float ra[256],rb[256]; int k[256],q[256];
            roots(at.get()+s,at.get()+m+s,count,z,b2,mean,ra,k,rb,q);
            for(int l=0;l<count;l++) {
                const int c=from[s+l][I(own[2*(s+l)+1])*p]; const float h=each[s+l],u=h*with[own[2*(s+l)]];
                double *x=all+3*k[l],*v=body+3*q[l];
                x[0]+=double(h);x[1]+=double(h*ra[l]);x[2]+=double(h*(t.low+t.step*float(c)));
                v[0]+=double(u);v[1]+=double(u*rb[l]);v[2]+=double(u*ask[c]);
            }
        }
    }
    for(int p=0;p<n;p++) for(int k=0;k<places*3;k++) total[k]+=double(t.patch[4*p+3])*part[I(p)*places*3+k];
}

inline double root_at(int k,int width) {
    float e; int b=one+(k<<width);
    std::memcpy(&e,&b,sizeof e);
    return std::sqrt(std::sqrt(double(e)));
}
// Through the means of the bins. A bin of n rows' worth of pairs counts as n
// against one of the straight line through all pairs.
static void curve(const Call& a) {
    const int nc=a.n(0);
    auto bins=a[0].read<double>(I(nc)*places*3),size=a[1].read<double>(nc); auto to=a[2].dest<float>(nc,4*places);
    for(int c=0;c<nc;c++) {
        auto root_at=[&](int k) { return order::root_at(k,c?finer:fine); };
        const double* m=bins+I(c)*places*3; float* out=to+I(c)*4*places;
        double v[places+1]{},a0=0,T0=0,a_first=0,T_first=0,all=0;
        int first=-1,last=-1;
        for(int k=0;k<places;k++) {
            if(!(m[3*k]>0)) continue;
            const double a1=m[3*k+1]/m[3*k],T1=m[3*k+2]/m[3*k];
            all+=m[3*k];
            for(int q=last+1;q<=k;q++) v[q]=last<0?T1:T0+(T1-T0)*min(max((root_at(q)-a0)/max(a1-a0,1e-300),0.),1.);
            if(last<0) { first=k;a_first=a1;T_first=T1; }
            last=k;a0=a1;T0=T1;
        }
        if(last>first) {
            v[first]=T_first-(v[first+1]-T_first)*min((a_first-root_at(first))/max(root_at(first+1)-a_first,1e-300),1.);
            T0+=(T0-v[last])*min((root_at(last+1)-a0)/max(a0-root_at(last),1e-300),1.);
        }
        v[last+1]=T0;
        double am=0,Tm=0,aa=0,aT=0;
        for(int k=0;k<places;k++) if(m[3*k]>0) { am+=m[3*k+1]/all;Tm+=m[3*k+2]/all; }
        for(int k=0;k<places;k++) if(m[3*k]>0) {
            const double x=m[3*k+1]/m[3*k]-am;
            aa+=m[3*k]/all*x*x;aT+=m[3*k]/all*x*(m[3*k+2]/m[3*k]-Tm);
        }
        const double steep=aa>1e-12?max(aT/aa,0.):0,level=Tm-steep*am;
        double sum=0;
        for(int k=0;k<places;k++) {
            const double here=root_at(k),end=root_at(k+1),one=1/((all>0?m[3*k]/all*size[c]:0)+1);
            const double low=v[k]+one*(level+steep*here-v[k]),high=v[k+1]+one*(level+steep*end-v[k+1]),slope=(high-low)/(end-here);
            out[2*k]=float(low-slope*here);out[2*k+1]=float(slope);out[2*places+k]=float(sum);out[3*places+k]=float(here);
            sum+=.5*(low+high)*(end-here);
        }
    }
}

// Every row is compared with all patches, and once more with those of its
// body, by the curve around each of them.
struct Inside {
    const int* main;                          // the patch of a row
    const float *share,*goal,*unit;           // the share of another in its body; what a byte asks for there; and how far apart its rows are
    int wide;
    Inside(const Call& a,int b,int rows,int n) {
        main=a[b].read<int>(rows); wide=a[b+1].cols(); share=a[b+1].mat<float>(n,wide); goal=a[b+2].mat<float>(n,256); unit=a[b+3].read<float>(n);
        for(int i=0;i<rows;i++) require(main[i]>=0 && main[i]<wide);
    }
};
MERIDIAN_MULTIVERSION static void panel(const Table& t,const Inside& in,const XY* y,XY* out,int i,float b2) {
    alignas(64) float w[4][256];
    const int count=t.panel(i); const int* main=in.main+i;
    for(int l=0;l<count;l++) { w[0][l]=y[i+l].x; w[1][l]=y[i+l].y; w[2][l]=w[3][l]=0.f; }
    const Byte* data=t.ranks(i);
    const float* line=t.curve;
    for(int p=0;p<t.n;p++,data+=count) {
        const float *z=t.patch+4*p,*own=in.share+I(p)*in.wide,*goal=in.goal+I(p)*256,*body=t.curve+I(1+p)*4*places;
        const float unit=in.unit[p];
        #pragma omp simd
        for(int l=0;l<count;l++) {
            float dx=w[0][l]-z[0],dy=w[1][l]-z[1],d=dx*dx+dy*dy+z[2];
            float e=d+b2,r=std::sqrt(e),x=std::sqrt(r);
            int k=bin<fine>(e),c=data[l];
            float g=z[3]*(t.low+t.step*float(c)-line[2*k]-line[2*k+1]*x)/(x*r);
            float far=unit+d,f=far/unit,s=std::sqrt(far);
            int q=bin<finer>(f);
            g+=own[main[l]]*(goal[c]-body[2*q]-body[2*q+1]*std::sqrt(std::sqrt(f)))/(s*std::sqrt(s));
            w[2][l]+=g*dx; w[3][l]+=g*dy;
        }
    }
    const float mass=-.5f/float(t.rows);
    for(int l=0;l<count;l++) out[i+l]={mass*w[2][l],mass*w[3][l]};
}

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;
constexpr int width=16;
inline Id bytes(const Byte* p,Mask valid) { return _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(valid,p)); }
inline V codes(const Byte* p,Mask valid) { return _mm512_cvtepi32_ps(bytes(p,valid)); }
template<int size> inline Id bin(V e) {
    Id b=_mm512_srai_epi32(_mm512_sub_epi32(_mm512_castps_si512(e),_mm512_set1_epi32(one)),size);
    return _mm512_min_epi32(_mm512_max_epi32(b,_mm512_setzero_si512()),_mm512_set1_epi32(places-1));
}
// 64 numbers in four registers: two permutations read all of them.
struct Row {
    V v[4];
    void load(const float* p,int step=1) {
        for(int j=0;j<4;j++) for(int l=0;l<width;l++) v[j][l]=p[(j*width+l)*step];
    }
    V operator()(Id k,Mask upper) const {
        return _mm512_mask_blend_ps(upper,_mm512_permutex2var_ps(v[0],k,v[1]),_mm512_permutex2var_ps(v[2],k,v[3]));
    }
};
inline Mask upper(Id k) { return _mm512_test_epi32_mask(k,_mm512_set1_epi32(places/2)); }
struct Pull {   // T - E
    Row offset,slope;
    explicit Pull(const float* curve) { offset.load(curve,2);slope.load(curve+1,2); }
    V operator()(V e,V a,V goal) const {
        Id k=bin<fine>(e); Mask far=upper(k);
        return goal-offset(k,far)-slope(k,far)*a;
    }
};
struct Worth {  // its integral
    Row offset,slope,sum,root;
    explicit Worth(const float* curve) { offset.load(curve,2);slope.load(curve+1,2);sum.load(curve+2*places);root.load(curve+3*places); }
    V operator()(V e,V a,V goal) const {
        Id k=bin<fine>(e); Mask far=upper(k);
        V from=root(k,far),t=a-from;
        return goal*a-(sum(k,far)+t*(offset(k,far)+slope(k,far)*(from+val(.5f)*t)));
    }
};
// Keep both force components in registers throughout a panel. Each SIMD
// lane follows the original centre order.
__attribute__((noinline)) static void panel(const Table& t,const Inside& in,const XY* y,XY* out,int i,float b2) {
    const Id index=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const int count=t.panel(i); const Byte* data=t.ranks(i);
    const V low=val(t.low),step=val(t.step);
    const Pull pull(t.curve);
    const float mass=-.5f/float(t.rows);
    for(int start=0;start<count;start+=width) {
        Mask valid=prefix(count-start);
        auto pos=points(y+i+start,index,valid);
        Id who=_mm512_maskz_loadu_epi32(valid,in.main+i+start);
        V fx{},fy{};
        for(int p=0;p<t.n;p++) {
            const float *z=t.patch+4*p,*body=t.curve+I(1+p)*4*places;
            V dx=pos.x-val(z[0]),dy=pos.y-val(z[1]),d=dx*dx+dy*dy+val(z[2]);
            V e=d+val(b2),r=_mm512_sqrt_ps(e),x=_mm512_sqrt_ps(r);
            Id c=bytes(data+I(p)*count+start,valid);
            V g=val(z[3])*pull(e,x,low+step*_mm512_cvtepi32_ps(c))/(x*r);
            V unit=val(in.unit[p]),far=unit+d,f=far/unit,s=_mm512_sqrt_ps(far),b=_mm512_sqrt_ps(_mm512_sqrt_ps(f));
            Id q=bin<finer>(f);
            V offset=_mm512_i32gather_ps(q,body,8),slope=_mm512_i32gather_ps(q,body+1,8);
            V own=_mm512_i32gather_ps(who,in.share+I(p)*in.wide,4),goal=_mm512_i32gather_ps(c,in.goal+I(p)*256,4);
            g+=own*(goal-offset-slope*b)/(s*_mm512_sqrt_ps(s));
            fx+=g*dx;fy+=g*dy;
        }
        for(int l=0;l<min(width,count-start);l++) out[i+start+l]={mass*fx[l],mass*fy[l]};
    }
}
} // namespace wide
#pragma GCC pop_options
#endif

static void pull(const Call& a) {
    const int rows=a.n(0),n=a.n(1); const float b2=a.f(2);
    Table t(a,1,rows,n); Inside in(a,5,rows,n);
    (void)a[4].read<float>(I(1+n)*4*places);
    auto y=a[0].xy(rows); auto out=a[9].out_xy(rows);
    auto fn=panel;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) fn=wide::panel;
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(I i=0;i<rows;i+=256) fn(t,in,y,out,int(i),b2);
}

// The same original row can have several independent proposals. Group
// their requests by compressed panel, not by proposal number, to visit
// each cache line of target codes once. Within each request, accumulate
// over all centres in the same order as the scalar pass.
struct Batch {
    static constexpr int width=256;
    int count=0;
    int request[width],slot[width];
    alignas(64) float x[width],y[width],u[width],v[width],sum[width];
    void add(int r,int col,XY old,XY updated) {
        request[count]=r; slot[count]=col;
        x[count]=old.x; y[count]=old.y;
        u[count]=updated.x; v[count]=updated.y;
        sum[count]=0.f;
        ++count;
    }
    MERIDIAN_MULTIVERSION void evaluate(const Table& t,int i,float* out,float b2) {
        const I stride=t.panel(i);
        const float* curve=t.curve;
        auto code=t.ranks(i);
        for(int p=0;p<t.n;p++,code+=stride) {
            const float* z=t.patch+4*p;
            #pragma omp simd
            for(int r=0;r<count;r++) {
                float dx=x[r]-z[0],dy=y[r]-z[1],du=u[r]-z[0],dv=v[r]-z[1];
                float ea=dx*dx+dy*dy+z[2]+b2,a=std::sqrt(std::sqrt(ea));
                float eb=du*du+dv*dv+z[2]+b2,b=std::sqrt(std::sqrt(eb));
                float goal=t.low+t.step*float(code[slot[r]]);
                sum[r]-=z[3]*(worth(curve,eb,b,goal)-worth(curve,ea,a,goal));
            }
        }
        for(int j=0;j<count;j++) out[request[j]]=sum[j];
        count=0;
    }
};

static void change(const Call& a) {
    const int n=a.n(0),rows=a.n(1); const float b2=a.f(3);
    Table t(a,3,rows,a.n(2));
    auto y=a[0].xy(n),next=a[1].xy(n);auto row=a[2].read<int>(n);
    auto out=a[7].write<float>(n);
    vector<int> head(rows,-1);auto link=scratch<int>(n,1);
    for(int r=n-1;r>=0;r--) {
        int i=row[r]; require(i>=0 && i<rows);
        link[r]=head[i];head[i]=r;
    }
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
    for(I start=0;start<rows;start+=Batch::width) {
        const int i=int(start),count=t.panel(i);
        Batch work;
        for(int col=0;col<count;col++) for(int r=head[i+col];r>=0;r=link[r]) {
            work.add(r,col,y[r],next[r]);
            if(work.count==Batch::width) work.evaluate(t,i,out,b2);
        }
        if(work.count) work.evaluate(t,i,out,b2);
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="patch_pull") pull(a);
    else if(name=="patch_change") change(a);
    else if(name=="order_bins") bins(a);
    else if(name=="order_curve") curve(a);
    else if(name=="body_ranks") body_ranks(a);
    else return false;
    return true;
}
} // namespace meridian::order
