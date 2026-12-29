// Zero-padded real 2-D convolution, row lengths 2*n and 2*m. For
// a column padded by m zeros, frequencies 2k and 2k+1 are the m-point
// transforms of the live rows and of those rows times exp(-pi*i*j/m).
// Invert the two sets separately to keep only the m physical sites.
// The same real quarter-spectrum multiplies every conjugate frequency.
#pragma once
#include "array.hpp"
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#include <immintrin.h>
#endif

namespace meridian::fourier {
constexpr int B=8;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#pragma GCC push_options
#pragma GCC target("avx2")
using V=float __attribute__((vector_size(B*sizeof(float)), aligned(4)));
struct Z {V x,y;};
static_assert(sizeof(Z)==2*B*sizeof(float) && alignof(Z)==alignof(float));
struct Unit {float x,y;};
inline Z operator+(Z a,Z b) {return {a.x+b.x,a.y+b.y};}
inline Z operator-(Z a,Z b) {return {a.x-b.x,a.y-b.y};}
inline Z operator*(Z a,float b) {return {a.x*b,a.y*b};}
inline Z operator*(Z a,V b) {return {a.x*b,a.y*b};}
inline Z operator*(Z a,Unit b){return {a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y};}
inline Z conj(Z a){return {a.x,-a.y};}
inline Unit conj(Unit a){return {a.x,-a.y};}
inline Z by_i(Z a){return {-a.y,a.x};}
inline Unit phase(int j,int n){
    double t=-2*std::numbers::pi*j/n;
    return {float(std::cos(t)),float(std::sin(t))};
}
inline void turn(V *p){
    // In-register 8×8 transpose. Group pairs and then groups of four
    // inside a 128-bit half before exchanging the two halves.
    V t[B], u[B];
    for(int i=0;i<B;i+=2) {
        t[i]=_mm256_unpacklo_ps(p[i],p[i+1]);
        t[i+1]=_mm256_unpackhi_ps(p[i],p[i+1]);
    }
    for(int i=0;i<B;i+=4) {
        u[i]=_mm256_shuffle_ps(t[i],t[i+2],0x44);
        u[i+1]=_mm256_shuffle_ps(t[i],t[i+2],0xee);
        u[i+2]=_mm256_shuffle_ps(t[i+1],t[i+3],0x44);
        u[i+3]=_mm256_shuffle_ps(t[i+1],t[i+3],0xee);
    }
    for(int i=0;i<4;i++) {
        p[i]=_mm256_permute2f128_ps(u[i],u[i+4],0x20);
        p[i+4]=_mm256_permute2f128_ps(u[i],u[i+4],0x31);
    }
}
inline void turn(Z *p){
    V a[B],b[B];
    for(int k=0;k<B;k++){a[k]=p[k].x; b[k]=p[k].y;}
    turn(a); turn(b);
    for(int k=0;k<B;k++)p[k]={a[k],b[k]};
}

template<int R,bool Inverse> inline __attribute__((always_inline)) void butterfly(Z* p){
    const Z a=p[0],b=p[1];
    if constexpr(R==2){p[0]=a+b;p[1]=a-b;}
    if constexpr(R==4){
        const Z c=p[2],d=p[3],u=a+c,v=a-c,s=b+d,t=Inverse?by_i(b-d):by_i(d-b);
        p[0]=u+s;p[2]=u-s;p[1]=v+t;p[3]=v-t;
    }
    if constexpr(R==3){
        const Z c=p[2],s=b+c,t=by_i(b-c)*(Inverse?0.8660254037844386468f:-0.8660254037844386468f),v=a-s*.5f;
        p[0]=a+s;p[1]=v+t;p[2]=v-t;
    }
    if constexpr(R==5){
        const Z c=p[2],d=p[3],e=p[4],h=b+e,k=c+d,v=by_i(Inverse?b-e:e-b),w=by_i(Inverse?c-d:d-c);
        constexpr float x=0.309016994374947424f,y=-0.809016994374947424f,s=0.951056516295153572f,t=0.587785252292473129f;
        const Z even=a+h*x+k*y,odd=a+h*y+k*x,o=v*s+w*t,q=v*t-w*s;
        p[0]=a+(h+k);p[1]=even+o;p[4]=even-o;p[2]=odd+q;p[3]=odd-q;
    }
}

struct Stage{
    int length,radix,step;
    std::vector<Unit> tw;
    explicit Stage(int n):length(n),radix(n%4==0?4:n%2==0?2:n%3==0?3:n%5==0?5:0) {
        if(!radix)throw std::invalid_argument("unsupported FFT size");
        step=n/radix;
        tw.resize(step*(radix-1));
        for(int j=0;j<step;j++)for(int k=1;k<radix;k++)tw[j*(radix-1)+k-1]=phase(k*j,n);
    }
    template<int R, bool inverse> inline __attribute__((always_inline)) void process(Z* __restrict__ x, int n) const {
        int m=step;
        if(m==1){for(int i=0;i<n;i+=R)butterfly<R,inverse>(x+i);return;}
        const Unit* __restrict__ w=tw.data();
        for(int block=0;block<n;block+=R*m){
            Z* q=x+block;
            for(int j=0;j<m;j++){
                Z f[R]; f[0]=q[j];
                #pragma GCC unroll 5
                for(int k=1;k<R;k++){
                    Z z=q[j+k*m];
                    if constexpr(inverse) z=z*conj(w[j*(R-1)+k-1]);
                    f[k]=z;
                }
                butterfly<R,inverse>(f);
                q[j]=f[0];
                #pragma GCC unroll 5
                for(int k=1;k<R;k++){
                    Z z=f[k];
                    if constexpr(!inverse) z=z*w[j*(R-1)+k-1];
                    q[j+k*m]=z;
                }
            }
        }
    }
    template<bool inv> inline void apply(Z* x,int n) const {
        switch(radix){
            case 2:process<2,inv>(x,n);break;
            case 3:process<3,inv>(x,n);break;
            case 4:process<4,inv>(x,n);break;
            case 5:process<5,inv>(x,n);break;
        }
    }
};
struct Plan{
    int n;
    std::vector<Stage> stages;
    std::vector<Unit> w;
    std::vector<int> pos,freq;
    Plan(int n):n(n),w(n),pos(n),freq(n){
        for(int len=n;len>1;len=stages.back().step)stages.emplace_back(len);
        for(int j=0;j<n;j++){
            int q=j,k=0;
            for(auto& s:stages){k+=s.step*(q%s.radix);q/=s.radix;}
            pos[j]=k;freq[k]=j;w[j]=phase(j,2*n);
        }
    }
    // Packet width is eight, so the first butterfly has radix four.
    // Real rows use only the first n/2 complex pairs. Read those
    // records once; the second half is zero in the forward transform,
    // and the caller reads only the first half of the inverse.
    void from_real(Z* __restrict__ x)const {
        const int q=n/4;const Unit* __restrict__ t=stages.front().tw.data();
        for(int j=0;j<q;j++) {
            Z a=x[j],b=x[j+q],z=by_i(b);
            x[j]=a+b;x[j+q]=(a-z)*t[3*j];
            x[j+2*q]=(a-b)*t[3*j+1];x[j+3*q]=(a+z)*t[3*j+2];
        }
        for(size_t s=1;s<stages.size();s++)stages[s].apply<false>(x,n);
    }
    void to_real(Z* __restrict__ x)const {
        for(size_t s=stages.size();s>1;s--)stages[s-1].apply<true>(x,n);
        const int q=n/4;const Unit* __restrict__ t=stages.front().tw.data();
        for(int j=0;j<q;j++) {
            Z a=x[j],b=x[j+q]*conj(t[j*3]),c=x[j+2*q]*conj(t[j*3+1]),d=x[j+3*q]*conj(t[j*3+2]);
            x[j]=(a+c)+(b+d);x[j+q]=(a-c)+by_i(b-d);
        }
    }
    void forward(Z* x) const {for(auto& s:stages)s.apply<false>(x,n);}
    void inverse(Z* x) const {for(auto s=stages.rbegin();s!=stages.rend();++s)s->apply<true>(x,n);}
};

inline void input(const float* start,int n,Z *raw){
    const int pitch=n;
    for(int j=0;j<n;j+=B){
        V b[B];
        for(int l=0;l<B;l++)std::memcpy(b+l,start+l*pitch+j,sizeof(V));
        turn(b);
        for(int l=0;l<B;l+=2)raw[(j+l)/2]={b[l],b[l+1]};
    }
}
inline void output(float* start,int n,const Z *raw){
    const int pitch=n;
    for(int j=0;j<n;j+=B){
        V b[B];
        for(int l=0;l<B;l+=2){Z a=raw[(j+l)/2];b[l]=a.x;b[l+1]=a.y;}
        turn(b);
        for(int l=0;l<B;l++)std::memcpy(start+l*pitch+j,b+l,sizeof(V));
    }
}

// Put the low frequencies of each packet in its own source interval,
// high frequencies at the same offset in a second plane. A packet
// therefore cannot overwrite another packet's unread input or output.
struct Plane {
    int m,n;
    Z *low(float* p,int i) const { return reinterpret_cast<Z*>(p+I(i)*n); }
    Z *high(float* p,int i) const { return reinterpret_cast<Z*>(p+I(m)*n+I(i)*(n+2*B)); }
    void rows_to_freq(const Plan& plan,float *p,int i,Z *raw) const {
        input(p+I(i)*n,n,raw);
        plan.from_real(raw);
        Z *lo=low(p,i),*hi=high(p,i);
        for(int j=0;j<=n/2;j++) {
            Z a=raw[plan.pos[j]],b=conj(raw[plan.pos[j? n-j:0]]);
            Z e=(a+b)*.5f,o=by_i(b-a)*.5f,t=o*plan.w[j];
            if(j<n/2) lo[j]=e+t;
            hi[n/2-j]=conj(e-t);
        }
        std::memset(hi+n/2+1,0,(B-1)*sizeof(Z));
    }
    void freq_to_rows(const Plan& plan,float *p,int i,Z *raw) const {
        Z *lo=low(p,i),*hi=high(p,i);
        for(int j=0;j<=n/2;j++) {
            Z a=j<n/2?lo[j]:hi[0],b=conj(hi[n/2-j]);
            Z e=a+b,o=by_i((a-b)*conj(plan.w[j]));
            raw[plan.pos[j]]=e+o;
            raw[plan.pos[j? n-j:0]]=conj(e-o);
        }
        plan.to_real(raw);
        output(p+I(i)*n,n,raw);
    }
    template<bool write> void transfer(float* data,int j,Z *local) const {
        for(int i=0;i<m;i+=B) {
            Z* t=local+i;
            if constexpr(write) turn(t);
            auto copy=[](Z* area,Z* buf,int count){
                if constexpr(write)std::memcpy(area,buf,count*sizeof(Z));
                else std::memcpy(buf,area,count*sizeof(Z));
            };
            if(j+B<=n/2)copy(low(data,i)+j,t,B);
            else if(j>=n/2)copy(high(data,i)+(j-n/2),t,B);
            else {
                int len=n/2-j;
                copy(low(data,i)+j,t,len);copy(high(data,i),t+len,B-len);
            }
            if constexpr(!write) turn(t);
        }
    }
};

struct Volume {
    int m,n;
    Plan y,x;
    std::vector<int> where[2];
    Volume(int m,int n):m(m),n(n),y(m),x(n){
        if(m%B || n%B)throw std::invalid_argument("partial packets");
        for(int s=0;s<2;s++){
            where[s].resize(m);
            for(int j=0;j<m;j++){
                int q=2*y.freq[j]+s;
                where[s][j]=std::min(q,2*m-q);
            }
        }
    }
    void pack(const float* in,float* out,int threads)const {
        const float scale=.25f/(float(m)*n);
        // A row packet and its transpose cover the same interval. Stage
        // only this packet when the spectrum is packed into its own buffer.
        const I extent=I(m+1)*B;
        auto tmp=scratch<float>(threads,extent);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int j=0;j<=n;j+=B) {
            const float* source=in+I(j)*(m+1);
            float* dest=out+I(j)*(m+1);
            if(in==out) {
                float* saved=tmp.get()+I(omp_get_thread_num())*extent;
                std::copy_n(source,I(min(B,n+1-j))*(m+1),saved);
                source=saved;
            }
            for(int i=0;i<=m;i++) {
                for(int b=0;b<B;b++) dest[I(i)*B+b]=j+b<=n?source[I(b)*(m+1)+i]*scale:0.f;
            }
        }
    }
    void column(int j,float* data,const float* weights,Z* scratch)const {
        Z *even=scratch,*odd=even+m;
        Plane{m,n}.transfer<false>(data,j,even);
        for(int i=0;i<m;i++)odd[i]=even[i]*y.w[i];
        y.forward(even);y.forward(odd);
        const float* green=weights+I(j)*(m+1);
        for(int i=0;i<m;i++){
            V u,v;std::memcpy(&u,green+I(where[0][i])*B,sizeof(V));
            std::memcpy(&v,green+I(where[1][i])*B,sizeof(V));
            even[i]=even[i]*u;odd[i]=odd[i]*v;
        }
        y.inverse(even);y.inverse(odd);
        for(int i=0;i<m;i++)even[i]=even[i]+odd[i]*conj(y.w[i]);
        Plane{m,n}.transfer<true>(data,j,even);
    }
    void apply(float* data,const float* weights,int threads) const {
        int chunk=std::max(2*m,n);
        auto tmp=scratch<Z>(threads,chunk);
        #pragma omp parallel num_threads(threads)
        {
            Z* buf=tmp.get()+I(omp_get_thread_num())*chunk;
            #pragma omp for schedule(static)
            for(int i=0;i<m;i+=B) Plane{m,n}.rows_to_freq(x,data,i,buf);
            #pragma omp for schedule(static)
            for(int j=0;j<=n;j+=B) column(j,data,weights,buf);
            #pragma omp for schedule(static)
            for(int i=0;i<m;i+=B) Plane{m,n}.freq_to_rows(x,data,i,buf);
        }
    }
};

__attribute__((noinline)) static void apply(Name name,const Call& a,int m,int n) {
    Volume plan(m,n);
    if(name=="pack_spectrum") {
        auto in=a[0].mat<float>(n+1,m+1);
        auto out=a[1].dest<float>(n+B,m+1);
        plan.pack(in,out,a.threads);
    } else {
        plan.apply(a[0].write<float>(I(m)*2*(n+B)),a[1].mat<float>(n+B,m+1),a.threads);
    }
}
#pragma GCC pop_options

static bool smooth(int n) {
    if(n<=0||n%B||n>INT32_MAX/(B+2)) return false;
    for(int p:{2,3,5}) while(n%p==0) n/=p;
    return n==1;
}

static bool execute(Name name,const Call& a) {
    if(name!="fourier_support" && name!="pack_spectrum" && name!="convolve") return false;
    int m=a.n(0),n=a.n(1);
    if(!__builtin_cpu_supports("avx2")|| !smooth(m)|| !smooth(n)) return false;
    if(name!="fourier_support") apply(name,a,m,n);
    return true;
}
#else
static bool execute(Name,const Call&) { return false; }
#endif
} // namespace meridian::fourier
