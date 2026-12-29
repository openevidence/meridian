// Competing rigid moves reuse the same source coordinates, patch table
// and lottery. A worker owns all candidates
// of a source panel or piece, so there are no atomic reductions.
#pragma once
#include "order.hpp"
#include "edges.hpp"
namespace meridian::proposals {
using namespace order;

struct Trial {
    int n,rows,components,tries;
    const XY *origin,*shift;
    const I *piece;
    const int *request;
    float *change;
    float b2;
    Trial(const Call& a):n(a.n(1)),rows(a.n(0)),components(a.n(2)),tries(a[1].rows()),
        origin(a[0].xy(n)),shift(reinterpret_cast<const XY*>(a[1].read<float>(I(components)*tries*2))),piece(a[2].read<I>(n)),
        request(a[3].read<int>(rows)),change(a[8].dest<float>(tries,n)),b2(a.f(4)) {}
};

template<int lanes>
MERIDIAN_MULTIVERSION static void joint(const Table& t,const Trial& moves,int begin,int end,int offset) {
    constexpr int width=Batch::width;
    int slot[width],request[width];
    alignas(64) float x[width],y[width],px[lanes][width],py[lanes][width],sum[lanes][width];
    for(int i=begin;i<end;i+=width){
        const int stride=t.panel(i);
        int count=0;
        for(int s=0;s<stride;s++) {
            int j=moves.request[i+s];
            if(j<0)continue;
            int l=count++;
            slot[l]=s;request[l]=j;
            XY a=moves.origin[j]; x[l]=a.x;y[l]=a.y;
            for(int b=0;b<lanes;b++) {
                XY d=moves.shift[I(offset+b)*moves.components+moves.piece[j]];
                px[b][l]=a.x+d.x;py[b][l]=a.y+d.y;sum[b][l]=0.f;
            }
        }
        if(!count)continue;
        const float low=t.low,step=t.step,*curve=t.curve;
        auto code=t.ranks(i);
        for(int p=0;p<t.n;p++,code+=stride){
            const float *z=t.patch+4*p,var=z[2],mass=z[3];
            #pragma omp simd
            for(int r=0;r<count;r++) {
                float dx=x[r]-z[0],dy=y[r]-z[1];
                float ea=dx*dx+dy*dy+var+moves.b2;
                float goal=low+step*float(code[slot[r]]),before=worth(curve,ea,std::sqrt(std::sqrt(ea)),goal);
                #pragma GCC unroll 4
                for(int l=0;l<lanes;l++) {
                    float du=px[l][r]-z[0],dv=py[l][r]-z[1];
                    float eb=du*du+dv*dv+var+moves.b2;
                    sum[l][r]-=mass*(worth(curve,eb,std::sqrt(std::sqrt(eb)),goal)-before);
                }
            }
        }
        for(int l=0;l<lanes;l++)for(int r=0;r<count;r++){
            moves.change[I(offset+l)*moves.n+request[r]]=sum[l][r];
        }
    }
}
#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;
using order::wide::codes;
using order::wide::width;
using order::wide::Worth;
inline V squares(V dx,V dy,V v,V b2) { return dx*dx+dy*dy+v+b2; }
inline V root(V e) { return _mm512_sqrt_ps(_mm512_sqrt_ps(e)); }
// A point moves in all proposals for its piece. Pack only requested
// slots, then reuse its old radius and decoded target for every trial.
template<int lanes>
__attribute__((noinline)) static void joint(const Table& t,const Trial& m,int begin,int end,int offset) {
    for(int i=begin;i<end;i+=Batch::width) {
        const int stride=t.panel(i);
        int slot[Batch::width],count=0;
        for(int l=0;l<stride;l++) if(m.request[i+l]>=0) slot[count++]=l;
        if(!count) continue;
        auto base=t.ranks(i);
        const V low=val(t.low),step=val(t.step);
        const Worth worth(t.curve);
        for(int b=0;b<count;b+=width) {
            V x{},y{},u[lanes]{},v[lanes]{},sum[lanes]{};
            int size=min(count-b,width);
            for(int l=0;l<size;l++) {
                int j=m.request[i+slot[b+l]];
                auto a=m.origin[j];x[l]=a.x;y[l]=a.y;
                for(int trial=0;trial<lanes;trial++) {
                    auto d=m.shift[I(offset+trial)*m.components+m.piece[j]];
                    u[trial][l]=a.x+d.x;v[trial][l]=a.y+d.y;
                }
            }
            Mask valid=prefix(size);
            Id which=_mm512_maskz_loadu_epi32(valid,slot+b);
            bool contiguous=slot[b+size-1]-slot[b]==size-1;
            // The hardware gathers 32 bits. Read the final bytes from
            // the last complete word, never from the next panel.
            Id word=_mm512_min_epi32(which,_mm512_set1_epi32(max(0,stride-4)));
            Id shift=_mm512_slli_epi32(_mm512_sub_epi32(which,word),3);
            for(int p=0;p<t.n;p++) {
                auto code=base+I(p)*stride;
                const float* z=t.patch+4*p;
                V cx=val(z[0]),cy=val(z[1]),var=val(z[2]),w=val(z[3]);
                V near=squares(x-cx,y-cy,var,val(m.b2));
                V col;
                if(contiguous) col=codes(code+slot[b],valid);
                else if(stride>=4) {
                    Id raw=_mm512_i32gather_epi32(word,code,1);
                    auto bytes=_mm512_and_si512(_mm512_srlv_epi32(raw,shift),_mm512_set1_epi32(255));
                    col=_mm512_cvtepi32_ps(bytes);
                } else col=_mm512_permutexvar_ps(which,codes(code,prefix(stride)));
                V target=low+step*col,before=worth(near,root(near),target);
                #pragma GCC unroll 4
                for(int trial=0;trial<lanes;trial++) {
                    V there=squares(u[trial]-cx,v[trial]-cy,var,val(m.b2));
                    sum[trial]-=w*(worth(there,root(there),target)-before);
                }
            }
            for(int trial=0;trial<lanes;trial++) for(int l=0;l<size;l++) {
                int r=i+slot[b+l];
                m.change[I(offset+trial)*m.n+m.request[r]]=sum[trial][l];
            }
        }
    }
}
} // namespace wide
#pragma GCC pop_options
#endif

static void changes(const Call& a){
    Trial moves(a);Table patch(a,4,moves.rows,a.n(3));
    require(a[1].ndim()==3 && a[1].axis(2)==2 &&
            a[1].cols()==moves.components);
    auto group=joint<4>,single=joint<1>;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {group=wide::joint<4>;single=wide::joint<1>;}
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
    for(I i=0;i<moves.rows;i+=Batch::width) {
        int end=int(min(i+Batch::width,I(moves.rows)));
        int j=0;
        for(;j+4<=moves.tries;j+=4)group(patch,moves,int(i),end,j);
        for(;j<moves.tries;j++)single(patch,moves,int(i),end,j);
    }
}
static void spaces(const Call& a){
    int n=a[0].rows(),m=a[1].rows(),p=a[1].cols();
    require(a[1].ndim()==3 && a[1].axis(2)==2);
    auto origin=a[0].xy(n);
    auto delta=reinterpret_cast<const XY*>(a[1].read<float>(I(m)*p*2));
    auto piece=a[2].read<I>(n);
    auto result=a[3].out_xy(I(n)*m);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) for(int t=0;t<m;t++) {
        XY d=delta[I(t)*p+piece[i]],x=origin[i];
        result[I(t)*n+i]={x.x+d.x,x.y+d.y};
    }
}

static void choose(const Call& a) {
    int n=a[2].rows(),m=a[5].rows(),rows=a[0].rows(),k=a[0].cols();
    int p=a[4].rows(),s=a.n(0);float mass=a.f(1);
    auto edge=a[0].mat<int>(rows,k);auto owner=a[1].read<int>(rows);auto row=a[2].read<int>(n);
    require(n>0);
    auto end=a[3].read<int>(I(p)+1);auto bold=a[4].read<Byte>(p);
    auto col=a[5].mat<I>(m,n),tickets=a[6].mat<I>(m,n);
    const I count=I(m)*n;
    auto level=a[7].opt<I>(count);auto prob=a[8].opt<float>(count);auto other=a[9].opt<I>(count);
    int width=level?a[10].cols():0;
    bool compact=level && a[10].type<Code>();
    require(bool(level)==bool(prob) && bool(level)==bool(other) && (!level || (s>0 && width%s==0)));
    auto to=level&&!compact?a[10].mat<int>(rows,width):nullptr;
    auto low=compact?a[10].mat<Code>(rows,width):nullptr;
    auto high=compact?a[11].read<Byte>(I(rows)*width):nullptr;
    auto selected=a[12].dest<int>(m,p);auto active=a[13].dest<Byte>(m,p);
    U mask=edges::endpoint_mask(rows);
    auto target=[&](int t,int i) {
        I r=I(t)*n+i, id=row[i];
        if(prob && prob[r]<mass) {
            I j=id*width+level[r]*s+other[r];
            return compact?low[j]|(int(high[j])<<16):to[j];
        }
        return int(U(edge[id*k+col[r]])&mask);
    };
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int h=0;h<p;h++) {
        for(int t=0;t<m;t++) {
            int chosen=0;
            I best=-1;
            // The portable lottery uses (ticket,row) as its key. At
            // equal tickets this increasing scan must take the later row.
            for(int i=end[h];i<end[h+1];i++) {
                I r=I(t)*n+i;
                int j=target(t,i), who=owner[j];
                if(who!=h && (bold[h] || who<0) && tickets[r]>=best) {
                    best=tickets[r];chosen=j;
                }
            }
            active[I(t)*p+h]=best>=0;
            selected[I(t)*p+h]=best>=0?chosen:target(t,n-1);
        }
    }
}
static void totals(const Call& a){
    int tries=a[0].rows(),n=a[0].cols(),p=a[1].cols();
    auto value=a[0].mat<float>(tries,n);auto use=a[1].mat<Byte>(tries,p);auto end=a[2].read<int>(I(p)+1);
    auto out=a[3].dest<float>(tries,p);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int j=0;j<p;j++) for(int t=0;t<tries;t++) {
        float sum=0;
        if(use[I(t)*p+j]) for(int r=end[j];r<end[j+1];r++)sum+=value[I(t)*n+r];
        out[I(t)*p+j]=sum;
    }
}
static bool execute(Name name,const Call& a){
    if(name=="changes") changes(a);
    else if(name=="spaces") spaces(a);
    else if(name=="choose") choose(a);
    else if(name=="totals") totals(a);
    else return false;
    return true;
}
} // namespace meridian::proposals
