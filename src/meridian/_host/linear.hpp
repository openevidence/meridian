// Fixed-order dense arithmetic. Products emit an explicit FMA per term;
// the direct solvers use separate multiply and add for the same order as
// the portable implementation. Threads split independent output rows.
#pragma once
#include "array.hpp"

namespace meridian {

template<class T>
MERIDIAN_MULTIVERSION static void stripe(const T* __restrict__ x, const T* __restrict__ y,
                                         T* __restrict__ out, int d, int m, int rows) {
    // A register tile spans two 64-byte packets. The tail has exactly
    // the same reduction order as a complete tile.
    constexpr int width = 128 / sizeof(T);
    for (int j=0;j<m;j+=width) {
        int cols=min(width,m-j);
        alignas(64) T acc[4][width]{};
        if(rows==4 && cols==width) {
            for(int k=0;k<d;k++) {
                const T* v=y+I(k)*m+j;
                #pragma omp simd
                for(int c=0;c<width;c++) {
                    acc[0][c]=std::fma(x[k],v[c],acc[0][c]);
                    acc[1][c]=std::fma(x[d+k],v[c],acc[1][c]);
                    acc[2][c]=std::fma(x[I(2)*d+k],v[c],acc[2][c]);
                    acc[3][c]=std::fma(x[I(3)*d+k],v[c],acc[3][c]);
                }
            }
        } else {
            for (int r=0;r<rows;r++) {
                for(int k=0;k<d;k++) {
                    const T* v=y+I(k)*m+j;
                    #pragma omp simd
                    for(int c=0;c<cols;c++) acc[r][c]=std::fma(x[I(r)*d+k],v[c],acc[r][c]);
                }
            }
        }
        for(int r=0;r<rows;r++) std::copy_n(acc[r],cols,out+I(r)*m+j);
    }
}

template<class T> static void multiply(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].cols();
    const T *x=a[0].mat<T>(n,d), *y=a[1].mat<T>(d,m);
    T *out=a[2].dest<T>(n,m);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for (int i=0;i<n;i+=4) stripe(x+I(i)*d,y,out+I(i)*m,d,m,min(4,n-i));
}

static bool solve(double* a,double* b,int n,int m) {
    for(int k=0;k<n;k++) {
        int p=k;
        for(int i=k+1;i<n;i++) if(std::abs(a[I(i)*n+k])>std::abs(a[I(p)*n+k])) p=i;
        if(p!=k) {
            for(int j=k;j<n;j++) std::swap(a[I(p)*n+j],a[I(k)*n+j]);
            for(int j=0;j<m;j++) std::swap(b[I(p)*m+j],b[I(k)*m+j]);
        }
        if(a[I(k)*n+k]==0) return false;
        double inv=1/a[I(k)*n+k];
        for(int i=k+1;i<n;i++) {
            double t=a[I(i)*n+k]*inv;
            a[I(i)*n+k]=0;
            for(int j=k+1;j<n;j++) a[I(i)*n+j]-=t*a[I(k)*n+j];
            for(int j=0;j<m;j++) b[I(i)*m+j]-=t*b[I(k)*m+j];
        }
    }
    for(int i=n-1;i>=0;i--) {
        double inv=1/a[I(i)*n+i];
        for(int j=0;j<m;j++) {
            double s=b[I(i)*m+j];
            for(int k=i+1;k<n;k++) s-=a[I(i)*n+k]*b[I(k)*m+j];
            b[I(i)*m+j]=s*inv;
        }
    }
    return true;
}

// Householder tridiagonalization, followed by implicit QL with the
// Wilkinson shift. Keep the column vectors in row-major memory so a
// rotation of two successive columns touches consecutive entries.
MERIDIAN_MULTIVERSION static bool eigensystem(const double* a, int n, double* d, double* data, double* e, bool vectors) {
    auto z=[=](int i,int j)->double& { return data[I(i)*n+j]; };
    if(n==0) return true;
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) z(i,j)=.5*(a[I(i)*n+j]+a[I(j)*n+i]);
    d[0]=e[0]=0;
    for(int i=n-1;i>0;i--) {
        double h=0, scale=0;
        if(i>1) for(int k=0;k<i;k++) scale+=std::abs(z(i,k));
        if(scale==0) {
            e[i]=z(i,i-1);
        } else {
            double inv=1/scale;
            for(int k=0;k<i;k++) { z(i,k)*=inv; h+=z(i,k)*z(i,k); }
            double f=z(i,i-1), g=f>=0 ? -std::sqrt(h):std::sqrt(h);
            e[i]=scale*g; h-=f*g; z(i,i-1)=f-g; f=0;
            for(int j=0;j<i;j++) {
                if(vectors) z(j,i)=z(i,j)/h;
                g=0;
                for(int k=0;k<=j;k++) g+=z(j,k)*z(i,k);
                for(int k=j+1;k<i;k++) g+=z(k,j)*z(i,k);
                e[j]=g/h; f+=e[j]*z(i,j);
            }
            double half=f/(h+h);
            for(int j=0;j<i;j++) {
                f=z(i,j); g=e[j]-half*f; e[j]=g;
                for(int k=0;k<=j;k++) z(j,k)-=f*e[k]+g*z(i,k);
            }
        }
        d[i]=h;
    }
    // Apply each reflector to a block of neighboring columns. Its
    // inner product is still evaluated strictly from row 0 to row i-1.
    constexpr int block=64;
    for(int i=0;i<n;i++) {
        if(vectors && d[i]!=0) for(int s=0;s<i;s+=block) {
            alignas(64) double dot[block]{};
            int w=min(block,i-s);
            for(int k=0;k<i;k++) {
                double f=z(i,k);
                #pragma omp simd
                for(int j=0;j<w;j++) dot[j]+=f*z(k,s+j);
            }
            for(int k=0;k<i;k++) {
                double f=z(k,i);
                #pragma omp simd
                for(int j=0;j<w;j++) z(k,s+j)-=dot[j]*f;
            }
        }
        d[i]=z(i,i);
        if(vectors) {
            z(i,i)=1;
            for(int j=0;j<i;j++) z(j,i)=z(i,j)=0;
        }
    }
    auto transpose=[&](){
        for(int i=0;i<n;i++) for(int j=0;j<i;j++) std::swap(z(i,j),z(j,i));
    };
    if(vectors) transpose();
    for(int i=1;i<n;i++) e[i-1]=e[i];
    e[n-1]=0;
    for(int l=0;l<n;l++) {
        for(int iter=0;;iter++) {
            int m=l;
            while(m<n-1 && std::abs(e[m]) > std::numeric_limits<double>::epsilon()*(std::abs(d[m])+std::abs(d[m+1]))) m++;
            if(m==l) break;
            // The original QL routine allows 60 steps per root. Never
            // return an unconverged diagonal as a valid eigensystem.
            if(iter==60) return false;
            double g=(d[l+1]-d[l])/(2*e[l]), r=std::hypot(g,1.);
            g=d[m]-d[l]+e[l]/(g+(g>=0?r:-r));
            double s=1,c=1,p=0;
            bool split=false; // r is written again below, and can be 0 at the end of a complete sweep as well
            for(int i=m-1;i>=l;i--) {
                double f=s*e[i], b=c*e[i];
                r=std::hypot(f,g); e[i+1]=r;
                if(r==0) { d[i+1]-=p; e[m]=0; split=true; break; }
                s=f/r; c=g/r; g=d[i+1]-p;
                r=(d[i]-g)*s+2*c*b; p=s*r; d[i+1]=g+p; g=c*r-b;
                if(vectors) {
                    #pragma omp simd
                    for(int k=0;k<n;k++) {
                        double t=z(i+1,k),u=z(i,k);
                        z(i+1,k)=s*u+c*t; z(i,k)=c*u-s*t;
                    }
                }
            }
            if(split) continue;
            d[l]-=p; e[l]=g; e[m]=0;
        }
    }
    for(int i=0;i<n-1;i++) {
        int k=i;
        for(int j=i+1;j<n;j++) if(d[j]<d[k]) k=j;
        if(k!=i) {
            std::swap(d[i],d[k]);
            if(vectors) for(int j=0;j<n;j++) std::swap(z(i,j),z(k,j));
        }
    }
    if(vectors) transpose();
    return true;
}

// Accumulate repeated row ids in exactly the original order. Parallelism
// is over columns only: two updates of the same scalar cannot race.
template<class T,class Index> static void add_rows(const Call& a) {
    int n=a[1].rows(), m=a[0].rows();
    I width=a[0].count()/max(m,1);
    require(a[1].ndim()==1 && a[2].rows()==n && product(n,width)==a[2].count());
    auto target=a[0].write<T>(product(m,width));
    auto ids=a[1].read<Index>(n);
    auto source=a[2].read<T>(product(n,width));
    for(int i=0;i<n;i++) require(ids[i]>=0 && ids[i]<m);
    for(int i=0;i<n;i++) {
        auto row=target+I(ids[i])*width;
        #pragma omp simd
        for(I j=0;j<width;j++) row[j]+=source[I(i)*width+j];
    }
}

template<class T> static void add_rows(const Call& a) {
    if(a[1].type<int>()) add_rows<T,int>(a);
    else add_rows<T,I>(a);
}

static bool linear(Name op,const Call& a) {
    if(op=="add_rows") {
        if(a[0].type<float>()) add_rows<float>(a);
        else add_rows<double>(a);
    } else if(op=="multiply") {
        if(a[0].type<float>()) multiply<float>(a); else multiply<double>(a);
    } else if(op=="solve") {
        int n=a[0].rows(), m=a[1].cols();
        auto x=a[0].dest<double>(n,n), b=a[1].dest<double>(n,m);
        auto flag=a[2].write<Byte>(1);
        flag[0]=!solve(x,b,n,m);
    } else if(op=="eigh") {
        int n=a[0].rows(); auto x=a[0].mat<double>(n,n);
        auto d=a[1].write<double>(n), z=a[2].dest<double>(n,n);
        vector<double> e(n);
        if(!eigensystem(x,n,d,z,e.data(),true)) throw std::runtime_error("CPU eigenvalue iteration did not converge");
    } else if(op=="eigvalsh") {
        int batches=a[0].rows(), n=a[0].cols();
        require(a[0].ndim()==3 && a[0].axis(2)==n);
        auto x=a[0].read<double>(product(batches,I(n)*n));
        auto d=a[1].dest<double>(batches,n);
        auto buf=scratch<double>(a.threads,I(n)*(I(n)+1));
        int failed=0;
        #pragma omp parallel for num_threads(a.threads) reduction(|:failed)
        for(int i=0;i<batches;i++) {
            double* z=buf.get()+I(omp_get_thread_num())*n*(I(n)+1);
            failed|=!eigensystem(x+I(i)*n*n,n,d+I(i)*n,z,z+I(n)*n,false);
        }
        if(failed) throw std::runtime_error("CPU eigenvalue iteration did not converge");
    } else return false;
    return true;
}
} // namespace meridian
