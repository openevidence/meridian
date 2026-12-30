// Kernels shared by the force pass and the move proposals. A directed
// graph row has k outgoing edges and a variable-length incoming tail.
#pragma once
#include "array.hpp"
#include "packet.hpp"
#include "kernel.hpp"

namespace meridian::edges {
constexpr U mask=0x00ffffffu, short_mask=0x000fffffu;
// The lowest address that fits all row ids is also a valid mask for an
// uncompressed table and for shorter ids in the older byte-tag layout.
inline U endpoint_mask(int n) {
    return n<=int(short_mask)+1?short_mask:n<=int(mask)+1?mask:UINT32_MAX;
}
inline bool paired(const Buffer& tag, int n, I count) {
    return n<=int(short_mask)+1 && tag.type<Byte>() && tag.axis(0)==1 && tag.count()==(count+1)/2;
}
struct Row {
    const int* word;
    const Code* value;
    const Byte* high;
    bool pairs;
    Row(const Buffer& ids,const Buffer& codes,I count,bool pairs):word(ids.read<int>(count)),
        value(codes.type<Code>()?codes.read<Code>(count):nullptr),
        high(value?nullptr:codes.read<Byte>(pairs?(count+1)/2:count)),pairs(pairs) {}
    template<bool packed> int id(I p) const {
        return packed?int(U(word[p])&(pairs?short_mask:mask)):word[p];
    }
    template<bool packed> Code code(I p) const {
        if(!packed) return value[p];
        if(pairs) return Code((U(high[p/2]>>((p&1)*4))<<12)|(U(word[p])>>20));
        return Code((U(high[p])<<8)|(U(word[p])>>24));
    }
};
struct Graph {
    int n,k;
    const I* offsets;
    Row out,in;
    Graph(const Call& a,int base,int n,int k): n(n),k(k),offsets(a[base+2].read<I>(I(n)+1)),
        out(a[base],a[base+1],I(n)*k,paired(a[base+1],n,I(n)*k)),
        in(a[base+3],a[base+4],offsets[n],out.pairs) {
        require(bool(out.high)==bool(in.high));
    }
};

// Preserve both directed codes. When at most 20 bits address every row,
// 12 bits of the weight share the endpoint and two high nibbles share a
// byte. With 21--24 address bits one byte per edge remains outside.
static void fold(const Call& a) {
    require(a.n(0)<=I(mask)+1);
    bool pairs=paired(a[2],a.n(0),a[0].count());
    struct Buffers { I n; int* ids; const Code* code; Byte* tag; };
    auto table=[&](int i) {
        I n=a[i].count();
        return Buffers{n,a[i].write<int>(n),a[i+1].read<Code>(n),a[i+2].write<Byte>(pairs?(n+1)/2:n)};
    };
    for(const Buffers b:{table(0),table(3)}) {
        const I count=b.n; int* ids=b.ids; const Code* code=b.code; Byte* tag=b.tag;
        if(pairs) {
            #pragma omp parallel for simd schedule(static) num_threads(a.threads)
            for(I p=0;p<count-1;p+=2) {
                ids[p]=int(U(ids[p])|(U(code[p])<<20));
                ids[p+1]=int(U(ids[p+1])|(U(code[p+1])<<20));
                tag[p/2]=Byte((code[p]>>12)|((code[p+1]>>12)<<4));
            }
            if(count&1) {
                ids[count-1]=int(U(ids[count-1])|(U(code[count-1])<<20));
                tag[count/2]=Byte(code[count-1]>>12);
            }
        } else {
            #pragma omp parallel for simd schedule(static) num_threads(a.threads)
            for(I p=0;p<count;p++) {
                ids[p]=int(U(ids[p])|(U(code[p])<<24));
                tag[p]=Byte(code[p]>>8);
            }
        }
    }
}

static void sums(const Call& a) {
    int n=a[0].rows(),k=a[0].cols();
    Graph g(a,0,n,k);
    require(g.out.high);
    auto table=a[5].read<float>(65536); auto out=a[6].write<double>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        double s=0;
        for(int j=0;j<k;j++) s+=table[g.out.code<true>(I(i)*k+j)];
        for(I p=g.offsets[i];p<g.offsets[i+1];p++) s+=table[g.in.code<true>(p)];
        out[i]=s;
    }
}

// Consecutive groups of edges occupy SIMD lanes. Every row accumulates
// in the same order regardless of the number of threads.
constexpr int lanes=16;
template<bool packed>
inline void pull(const XY* y,XY x,const Row& row,I lo,I hi,float* sx,float* sy) {
    for(I block=lo;block<hi;block+=lanes) {
        int count=int(min(hi-block,I(lanes)));
        #pragma omp simd
        for(int j=0;j<count;j++) {
            I at=block+j;
            XY p=y[row.id<packed>(at)];
            float dx=x.x-p.x,dy=x.y-p.y;
            float f=weight(row.code<packed>(at))/(1.f+(dx*dx+dy*dy)*kernel::flat);
            sx[j]+=f*dx;
            sy[j]+=f*dy;
        }
    }
}

template<bool packed>
MERIDIAN_MULTIVERSION static void attraction(const XY* y,const Graph& g,XY* out,float scale,int lo,int hi) {
    for(int i=lo;i<hi;i++) {
        alignas(64) float sx[lanes]{},sy[lanes]{};
        pull<packed>(y,y[i],g.out,I(i)*g.k,I(i+1)*g.k,sx,sy);
        pull<packed>(y,y[i],g.in,g.offsets[i],g.offsets[i+1],sx,sy);
        for(int n=lanes/2;n;n/=2) for(int j=0;j<n;j++) {
            sx[j]+=sx[j+n]; sy[j]+=sy[j+n];
        }
        out[i]={scale*sx[0],scale*sy[0]};
    }
}

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;

inline void pull(const XY* y,const Row& row,I lo,I hi,Points z,Points& f) {
    for(I j=lo;j<hi;j+=lanes) {
        Mask m=prefix(hi-j);
        Id word=_mm512_maskz_loadu_epi32(m,row.word+j);
        Id id=_mm512_and_si512(word,_mm512_set1_epi32(row.pairs?short_mask:mask));
        auto p=points(y,id,m);
        Id code;
        if(row.pairs) {
            int odd=int(j&1),bytes=int(min(I(16),hi-j)+odd+1)/2;
            auto block=_mm_maskz_loadu_epi8((1u<<bytes)-1,row.high+j/2);
            auto slot=odd?_mm_setr_epi8(0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8):_mm_setr_epi8(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
            auto top=_mm512_cvtepu8_epi32(_mm_shuffle_epi8(block,slot));
            top=_mm512_mask_srli_epi32(top,odd?0x5555:0xaaaa,top,4);
            // A valid low nibble can share its byte with a masked endpoint.
            top=_mm512_maskz_and_epi32(m,top,_mm512_set1_epi32(15));
            code=_mm512_or_si512(_mm512_srli_epi32(word,20),_mm512_slli_epi32(top,12));
        } else {
            Id top=_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(m,row.high+j));
            code=_mm512_or_si512(_mm512_srli_epi32(word,24),_mm512_slli_epi32(top,8));
        }
        V w=_mm512_cvtepi32_ps(code)*val(1.f/65535.f);
        V x=z.x-p.x,v=z.y-p.y;
        V strength=(w*w)/(val(1)+(x*x+v*v)*val(kernel::flat));
        f.x+=strength*x; f.y+=strength*v;
    }
}

__attribute__((noinline)) static void local(const XY* y,const Graph& g,XY* out,float scale,int lo,int hi) {
    for(int i=lo;i<hi;i++) {
        Points z{val(y[i].x),val(y[i].y)},f{};
        pull(y,g.out,I(i)*g.k,I(i+1)*g.k,z,f);
        pull(y,g.in,g.offsets[i],g.offsets[i+1],z,f);
        out[i]={scale*sum(f.x),scale*sum(f.y)};
    }
}
} // namespace wide
#pragma GCC pop_options
#endif

static void attract(const Call& a) {
    int n=a.n(0), k=a.n(1); float factor=a.f(2);
    Graph g(a,1,n,k);
    auto y=a[0].xy(n); auto out=a[6].out_xy(n);
    auto kernel=g.out.high?attraction<true>:attraction<false>;
#if MERIDIAN_PACKET
    if(g.out.high && __builtin_cpu_supports("x86-64-v4")) kernel=wide::local;
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(I i=0;i<n;i+=256) {
        int end=int(min(i+256,I(n)));
        kernel(y,g,out,factor,int(i),end);
    }
}

// The mean of a force over a row and the rows nearest to it, the first of
// its edges. Of its own force the row keeps a part, and more the less it is
// one of them. x, y, s: sums of the differences and of their squares; d2: how
// far its force is from the mean of theirs; usual: how far that of one of
// them would be, from their variance.
static void among(const Call& a) {
    const int n=a.n(0),k=a.n(1),near=a.n(2); const float own=a.f(3);
    require(near>0 && near<=k);
    auto force=a[0].xy(n); auto id=a[1].read<int>(I(n)*k); auto out=a[2].out_xy(n);
    const U bits=endpoint_mask(n); const float m=float(near);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        const auto f=force[i];
        float x=0.f,y=0.f,s=0.f;
        for(int j=0;j<near;j++) {
            const auto& g=force[U(id[I(i)*k+j])&bits]; const float u=g.x-f.x,v=g.y-f.y;
            x+=u;y+=v;s+=u*u+v*v;
        }
        const float d2=(x/m)*(x/m)+(y/m)*(y/m),usual=near>1?max(s/m-d2,0.f)*(m+1.f)/(m-1.f):0.f;
        const float part=(1.f-own)*(d2>usual?usual/d2:1.f)/(m+1.f);
        out[i]={f.x+part*x,f.y+part*y};
    }
}

// A long-range edge has no independent weight. Pack a 20-bit address
// and a four-bit level into three bytes where the graph permits it.
static void fold_far(const Call& a) {
    int n=a[0].rows(),m=a[0].cols(); I size=I(n)*m,back=a[1].count();
    require(n<=int(short_mask)+1 && a.n(0)<=16 && a[2].count()==back);
    auto out=a[0].read<int>(size),in=a[1].read<int>(back);
    auto level=a[2].read<Byte>(back);auto to=a[3].write<Code>(size),rev=a[4].write<Code>(back);
    auto side=a[5].write<Byte>(size+back);
    #pragma omp parallel num_threads(a.threads)
    {
        #pragma omp for simd schedule(static)
        for(I j=0;j<size;j++) { to[j]=Code(out[j]); side[j]=Byte(out[j]>>16); }
        #pragma omp for simd schedule(static)
        for(I j=0;j<back;j++) { rev[j]=Code(in[j]); side[size+j]=Byte((level[j]<<4)|(in[j]>>16)); }
    }
}

struct Far {
    int n,m,s,levels;
    const int *to=nullptr,*rev=nullptr;
    const Code *lo=nullptr,*back=nullptr;
    const I *offsets;
    const Byte *level,*high=nullptr;
    const float *active,*kept,*width2;
    Far(const Call& a,int base,int n,int m,int s,bool proposal): n(n),m(m),s(s) {
        require(s && m%s==0);
        levels=m/s;
        if(!m) return;
        offsets=a[base+1].read<I>(I(n)+1);
        if(a[base].type<Code>()) {
            require(n<=int(short_mask)+1 && levels<=16);
            lo=a[base].mat<Code>(n,m);
            back=a[base+2].read<Code>(offsets[n]);
            high=a[base+3].read<Byte>(I(n)*m+offsets[n]);
            level=high+I(n)*m;
        } else {
            to=a[base].mat<int>(n,m);
            rev=a[base+2].read<int>(offsets[n]);
            level=a[base+3].read<Byte>(offsets[n]);
        }
        active=a[base+4].read<float>(levels);
        kept=proposal?a[base+5].read<float>(levels):nullptr;
        width2=a[base+5+int(proposal)].read<float>(levels);
    }
    template<class F> void each(int i,F&& f) const {
        if(!m) return;
        for(int z=0;z<levels;z++) if(active[z] || (kept && kept[z])) {
            I first=I(i)*m+z*s;
            for(I j=first;j<first+s;j++) f(high?lo[j]|(int(high[j])<<16):to[j],z);
        }
        for(I p=offsets[i];p<offsets[i+1];p++) {
            int z=high?level[p]>>4:level[p];
            if(active[z] || (kept && kept[z])) f(high?back[p]|((level[p]&15)<<16):rev[p],z);
        }
    }
};

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
// Powers of four up to a signed 32-bit row count fit in one register.
// Each incoming entry indexes the same two vectors of shell attributes.
__attribute__((noinline)) static void distant(const XY* y,const Far& links,XY* out,float* mass,
        float scale,int lo,int hi,const float* weights,const float* widths,int first,int last) {
    Mask live=prefix(links.levels);
    V by_level=val(.5f/links.s)*load(links.active,live);
    V reach=load(links.width2,live);
    for(int i=lo;i<hi;i++) {
        V fx{},fy{},total{},x=val(y[i].x),v=val(y[i].y);
        for(int j=first;j<last;j+=lanes) {
            Mask m=prefix(last-j);
            I idx=I(i)*links.m+j;
            Id ids;
            if(links.high) {
                Id low=_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m,links.lo+idx));
                Id tag=_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(m,links.high+idx));
                ids=_mm512_or_si512(low,_mm512_slli_epi32(tag,16));
            } else ids=_mm512_maskz_loadu_epi32(m,links.to+idx);
            auto z=points(y,ids,m);
            V u=x-z.x,w=v-z.y,weight=load(weights+j,m);
            V g=_mm512_maskz_div_ps(m,weight,load(widths+j,m)+(u*u+w*w)*val(kernel::flat));
            fx+=u*g; fy+=w*g; total+=weight;
        }
        for(I j=links.offsets[i];j<links.offsets[i+1];j+=lanes) {
            Mask m=prefix(links.offsets[i+1]-j);
            Id l=_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(m,links.level+j));
            Id ids;
            if(links.high) {
                Id low=_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m,links.back+j));
                Id tag=_mm512_and_si512(l,_mm512_set1_epi32(15));
                ids=_mm512_or_si512(low,_mm512_slli_epi32(tag,16));
                l=_mm512_srli_epi32(l,4);
            } else ids=_mm512_maskz_loadu_epi32(m,links.rev+j);
            V weight=_mm512_maskz_permutexvar_ps(m,l,by_level),width=_mm512_permutexvar_ps(l,reach);
            auto z=points(y,ids,m);
            V u=x-z.x,w=v-z.y;
            Mask used=_mm512_mask_cmp_ps_mask(m,weight,V{},_CMP_NEQ_UQ);
            V g=_mm512_maskz_div_ps(used,weight,width+(u*u+w*w)*val(kernel::flat));
            fx+=u*g; fy+=w*g; total+=weight;
        }
        out[i]={scale*sum(fx),scale*sum(fy)};
        if(mass) mass[i]=sum(total);
    }
}
} // namespace wide
#pragma GCC pop_options
#endif

static void attract_far(const Call& a) {
    int n=a.n(0),m=a.n(1),s=a.n(2);
    Far links(a,1,n,m,s,false);
    float scale=a.f(3),half=0.5f/s;
    auto y=a[0].xy(n); auto out=a[7].out_xy(n); auto mass=a[8].opt_out<float>(n);
#if MERIDIAN_PACKET
    if(m && links.levels<=lanes && __builtin_cpu_supports("x86-64-v4")) {
        vector<float> weights(m),widths(m);
        int first=m,last=0;
        for(int j=0;j<m;j++) {
            int l=j/s;
            weights[j]=half*links.active[l];
            widths[j]=weights[j]?links.width2[l]:1.f;
            if(weights[j]) { first=min(first,j);last=j+1; }
        }
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(I i=0;i<n;i+=256)
            wide::distant(y,links,out,mass,scale,int(i),int(min(I(n),i+256)),weights.data(),widths.data(),first,last);
        return;
    }
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        XY c=y[i];
        float fx=0,fy=0,sum=0;
        links.each(i,[&](int j,int lev) {
            float w=half*links.active[lev];
            float dx=c.x-y[j].x,dy=c.y-y[j].y;
            float f=w/(links.width2[lev]+(dx*dx+dy*dy)*kernel::flat);
            fx+=f*dx; fy+=f*dy; sum+=w;
        });
        out[i]={fx*scale,fy*scale};
        if(mass) mass[i]=sum;
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="attract") attract(a);
    else if(name=="among") among(a);
    else if(name=="attract_far") attract_far(a);
    else if(name=="fold_edges") fold(a);
    else if(name=="fold_far") fold_far(a);
    else if(name=="folded_sums") sums(a);
    else return false;
    return true;
}
} // namespace meridian::edges
