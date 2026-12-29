// Disjoint-set labels and edge-energy differences for rigid translations.
#pragma once
#include "array.hpp"
#include "edges.hpp"
#include "kernel.hpp"

namespace meridian::moves {
inline int root(int* parent,int v) {
    while(parent[v]!=v) {
        parent[v]=parent[parent[v]];
        v=parent[v];
    }
    return v;
}
inline void unite(int* parent,int i,int j) {
    int a=root(parent,i),b=root(parent,j);
    if(a!=b) parent[max(a,b)]=min(a,b);
}

static void join(const Call& a) {
    int n=a.n(0),k=a.n(1); float reach2=a.f(2);
    auto y=a[0].xy(n); auto ids=a[1].mat<int>(n,k); auto parent=a[2].write<int>(n);
    U mask=edges::endpoint_mask(n);
    constexpr int blocks=64;
    int words=ceil_div(k,64);
    auto cross=scratch<std::uint64_t>(n,words);
    // Edges local to one disjoint range can be processed immediately.
    // Only the flags for the remaining edges survive to the serial pass.
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int p=0;p<blocks;p++) {
        int lo=cut(n,p,blocks),hi=cut(n,p+1,blocks);
        for(int i=lo;i<hi;i++) {
            auto point=y[i];
            for(int w=0;w<words;w++) {
                std::uint64_t bits=0;
                int count=min(k-64*w,64);
                for(int r=0;r<count;r++) {
                    int j=int(U(ids[I(i)*k+64*w+r])&mask);
                    float dx=point.x-y[j].x,dy=point.y-y[j].y;
                    if(dx*dx+dy*dy<reach2) {
                        if(lo<=j && j<hi) unite(parent,i,j);
                        else bits|=std::uint64_t(1)<<r;
                    }
                }
                cross[I(i)*words+w]=bits;
            }
        }
    }
    for(int i=0;i<n;i++) for(int w=0;w<words;w++) {
        auto flags=cross[I(i)*words+w];
        while(flags) {
            int r=std::countr_zero(flags);
            int j=int(U(ids[I(i)*k+64*w+r])&mask);
            unite(parent,i,j);
            flags&=flags-1;
        }
    }
}

static void flatten(const Call& a) {
    int n=a.n(0);
    auto p=a[0].write<int>(n);
    // The parent is no larger than its child, so one increasing pass
    // suffices. No worker reads a parent while another is changing it.
    for(int i=0;i<n;i++) p[i]=p[p[i]];
}

// Host twin of mutual()/roots(). Each worker packs its own interval
// of the scratch edge array. Only bridges between patches survive the
// union, which always points at the smallest member of each component.
static void mutual(const Call& a) {
    int n=a.n(0),first=a.n(1),count=a.n(2),k=a.n(3),pitch=a.n(4);
    require(k>0 && pitch==k && !(count%k) && first<=n-count/k);
    auto nb=a[0].mat<int>(n,k);auto patch=a[1].read<I>(n);
    auto parent=a[2].write<int>(n),ends=a[3].write<int>(I(count)*2),used=a[4].write<int>(1);
    int workers=min(a.threads,max(1,count));
    vector<int> sizes(workers);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int p=0;p<workers;p++) {
        int at=cut(count,p,workers),stop=cut(count,p+1,workers);
        for(int t=at;t<stop;t++) {
            int i=first+t/k,j=nb[I(first)*k+t];
            if(j<=i || j>=n) continue;
            auto row=nb+I(j)*k;
            if(std::find(row,row+k,i)!=row+k) {
                ends[I(at)*2]=i;ends[I(at)*2+1]=j;at++;
            }
        }
        sizes[p]=at;
    }
    int dst=0;
    // The write cursor never passes the read cursor. Keep all upper
    // edges in their original row order, even at worker boundaries.
    for(int p=0;p<workers;p++) for(int t=cut(count,p,workers);t<sizes[p];t++) {
        int i=ends[I(t)*2],j=ends[I(t)*2+1];
        if(patch[i]==patch[j]) unite(parent,i,j);
        else {ends[I(dst)*2]=i;ends[I(dst)*2+1]=j;dst++;}
    }
    *used=dst;
}
static void roots(const Call& a) {
    int n=a.n(0);
    auto parent=a[0].read<int>(n);auto output=a[1].write<int>(n);
    for(int i=0;i<n;i++) output[i]=parent[i]==i?i:output[parent[i]];
}

// Every translation of one component shares its graph row and its old
// squared lengths. Group them in registers. A draw with no ticket has
// zero total in totals() and cannot compete for an accepted move.
template<bool packed>
static void links(const Call& a) {
    int rows=a.n(0),n=a[0].rows(),k=a.n(1),m=a.n(2),s=a.n(3);
    bool grouped=a[1].ndim()==3;
    int trials=grouped?a[1].rows():1,pieces=grouped?a[1].cols():0;
    require(!grouped || a[1].axis(2)==2);
    auto y=a[0].xy(n);
    auto delta=grouped?reinterpret_cast<const XY*>(a[1].read<float>(I(trials)*pieces*2)):nullptr;
    auto proposal=grouped?nullptr:a[1].xy(rows);
    auto row=a[2].read<int>(rows),piece=a[3].read<int>(n);
    edges::Graph g(a,4,n,k);
    edges::Far distant(a,9,n,m,s,true);
    float half=0.5f/s;
    auto active=grouped?a[16].read<Byte>(I(trials)*pieces):nullptr;
    auto out=grouped?a[17].dest<float>(trials,rows):a[16].write<float>(rows);
    constexpr int group=4;
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int h=0;h<rows;h++) {
        int i=row[h],own=piece[i];auto x=y[i];
        for(int t=0;t<trials;t+=group) {
            int ids[group],used=0;XY p[group];float cost[group]{};
            if(grouped) {
                for(int b=t;b<min(t+group,trials);b++) {
                    I at=I(b)*pieces+own;
                    if(active[at]) {
                        XY v=delta[at];
                        ids[used]=b;p[used++]={x.x+v.x,x.y+v.y};
                    } else out[I(b)*rows+h]=0;
                }
            } else {
                ids[0]=0;p[0]=proposal[h];used=1;
            }
            if(!used) continue;
            auto edge=[&](XY z,float w,float width) {
                float base=kernel::tail*width,before=base+sq(x.x-z.x)+sq(x.y-z.y);
                for(int j=0;j<used;j++) {
                    float after=base+sq(p[j].x-z.x)+sq(p[j].y-z.y);
                    cost[j]+=kernel::tail*w*std::log(after/before);
                }
            };
            auto add=[&](const edges::Row& table,I q) {
                int j=table.id<packed>(q);
                if(piece[j]!=own) edge(y[j],weight(table.code<packed>(q)),1.f);
            };
            for(int b=0;b<k;b++) add(g.out,I(i)*k+b);
            for(I q=g.offsets[i];q<g.offsets[i+1];q++) add(g.in,q);
            distant.each(i,[&](int j,int l) {
                if(piece[j]==own) return;
                if(distant.active[l]) edge(y[j],half*distant.active[l],1.f);
                if(distant.kept[l]) edge(y[j],half*distant.kept[l],distant.width2[l]);
            });
            for(int j=0;j<used;j++)out[I(ids[j])*rows+h]=cost[j];
        }
    }
}

// Each point has the same translation as every other point of its piece.
// Remove these pairs from the field evaluated for the moved point.
template<bool weighted>
MERIDIAN_MULTIVERSION static void internal(int begin,int end,const XY* y,const XY* q,
                                         const int* first,const int* last,const float* u,float* result,float width) {
    constexpr int lanes=16;
    const float unit=kernel::flat/width;
    for(int i=begin;i<end;i++) {
        auto old=y[i],next=q[i];
        alignas(64) float sum[lanes]{};
        for(int j=first[i];j<last[i];j+=lanes) {
            int k=min(last[i]-j,lanes);
            #pragma omp simd
            for(int l=0;l<k;l++) {
                auto p=y[j+l];
                float before=kernel::cauchy(1.f+(sq(old.x-p.x)+sq(old.y-p.y))*unit).k;
                float after=kernel::cauchy(1.f+(sq(next.x-p.x)+sq(next.y-p.y))*unit).k;
                float less=before-after;
                if constexpr(weighted) less*=u[j+l];
                sum[l]+=less;
            }
        }
        for(int k=lanes/2;k;k/=2) for(int l=0;l<k;l++) sum[l]+=sum[l+k];
        result[i]=sum[0]-(weighted?u[i]:1.f);
    }
}

static void own_part(const Call& a) {
    int n=a.n(0); float width=a.f(1);
    auto y=a[0].xy(n),q=a[1].xy(n);
    auto first=a[2].read<int>(n),last=a[3].read<int>(n);
    auto u=a[4].opt<float>(n);
    auto output=a[5].write<float>(n);
    auto part=u?internal<true>:internal<false>;
    #pragma omp parallel for schedule(dynamic,1) num_threads(a.threads)
    for(I r=0;r<n;r+=64) part(int(r),int(min(I(n),r+64)),y,q,first,last,u,output,width);
}

// Union in the same input order as the serial path-halving traversal.
// Minimum roots let the final pass consume parents in increasing order.
static void sparse_components(const Call& a) {
    int n=a[2].rows();
    I count=a[0].count();
    auto u=a[0].read<I>(count),v=a[1].read<I>(count);
    auto roots=a[2].write<int>(n);
    std::iota(roots,roots+n,0);
    for(I i=0;i<count;i++) {
        require(0<=u[i] && u[i]<n && 0<=v[i] && v[i]<n);
        unite(roots,int(u[i]),int(v[i]));
    }
    for(int i=0;i<n;i++) roots[i]=roots[roots[i]];
}

static bool execute(Name name,const Call& a) {
    if(name=="mutual") mutual(a);
    else if(name=="roots") roots(a);
    else if(name=="sparse_components") sparse_components(a);
    else if(name=="join") join(a);
    else if(name=="flatten") flatten(a);
    else if(name=="link_change") {
        if(a[5].type<Byte>()) links<true>(a); else links<false>(a);
    }
    else if(name=="own_part") own_part(a);
    else return false;
    return true;
}
} // namespace meridian::moves
