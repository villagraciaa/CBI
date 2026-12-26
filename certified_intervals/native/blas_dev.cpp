// Stage 61: independent row-major FP64 kernels. No external BLAS dependency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
struct Z { double r,i; };
static_assert(sizeof(Z)==2*sizeof(double), "complex layout");
inline Z operator+(Z a,Z b){return {a.r+b.r,a.i+b.i};}
inline Z operator*(Z a,Z b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
inline Z cj(Z a){return {a.r,-a.i};}
inline double cj(double a){return a;}
template<class T> T load(const void* p,int64_t i){T a;std::memcpy(&a,static_cast<const unsigned char*>(p)+i*sizeof(T),sizeof(T));return a;}
template<class T> void store(void* p,int64_t i,T a){std::memcpy(static_cast<unsigned char*>(p)+i*sizeof(T),&a,sizeof(T));}
template<class T> void gemm(int64_t m,int64_t n,int64_t k,const void* a,const void* b,void* c){
    // Row tiles have disjoint output, fixed per-element accumulation order.
    constexpr int64_t BI=32,BJ=64,BK=64;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for(int64_t ii=0;ii<m;ii+=BI){
      for(int64_t i=ii;i<std::min(m,ii+BI);++i) for(int64_t j=0;j<n;++j) store<T>(c,i*n+j,T{});
      for(int64_t kk=0;kk<k;kk+=BK) for(int64_t jj=0;jj<n;jj+=BJ)
       for(int64_t i=ii;i<std::min(m,ii+BI);++i) for(int64_t l=kk;l<std::min(k,kk+BK);++l){
        const T v=load<T>(a,i*k+l);
        #ifdef _OPENMP
        #pragma omp simd
        #endif
        for(int64_t j=jj;j<std::min(n,jj+BJ);++j) store<T>(c,i*n+j,load<T>(c,i*n+j)+v*load<T>(b,l*n+j));
       }
    }
}
template<class T> void gemv(int64_t m,int64_t n,const void* a,const void* x,void* y){
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for(int64_t i=0;i<m;++i){T s{};for(int64_t j=0;j<n;++j)s=s+load<T>(a,i*n+j)*load<T>(x,j);store<T>(y,i,s);}
}
template<class T> void axpy(int64_t n,const void* a,const void* x,const void* y,void* z){
    const T alpha=load<T>(a,0);
    #ifdef _OPENMP
    #pragma omp parallel for simd schedule(static)
    #endif
    for(int64_t i=0;i<n;++i)store<T>(z,i,alpha*load<T>(x,i)+load<T>(y,i));
}
template<class T> void dot(int64_t n,const void* x,const void* y,void* out,int conjugate){T s{};for(int64_t i=0;i<n;++i){T a=load<T>(x,i);s=s+(conjugate?cj(a):a)*load<T>(y,i);}store<T>(out,0,s);}
static void lassq(double a,double& scale,double& ss){a=std::abs(a);if(a==0)return;if(scale<a){double r=scale/a;ss=1+ss*r*r;scale=a;}else{double r=a/scale;ss+=r*r;}}
extern "C" {
int cbi_blas_dev_abi(){return 1;}
void cbi_dgemm(int64_t m,int64_t n,int64_t k,const void*a,const void*b,void*c){gemm<double>(m,n,k,a,b,c);}
void cbi_zgemm(int64_t m,int64_t n,int64_t k,const void*a,const void*b,void*c){gemm<Z>(m,n,k,a,b,c);}
void cbi_dgemv(int64_t m,int64_t n,const void*a,const void*x,void*y){gemv<double>(m,n,a,x,y);}
void cbi_zgemv(int64_t m,int64_t n,const void*a,const void*x,void*y){gemv<Z>(m,n,a,x,y);}
void cbi_daxpy(int64_t n,const void*a,const void*x,const void*y,void*z){axpy<double>(n,a,x,y,z);}
void cbi_zaxpy(int64_t n,const void*a,const void*x,const void*y,void*z){axpy<Z>(n,a,x,y,z);}
void cbi_ddot(int64_t n,const void*x,const void*y,void*out,int c){dot<double>(n,x,y,out,c);}
void cbi_zdot(int64_t n,const void*x,const void*y,void*out,int c){dot<Z>(n,x,y,out,c);}
double cbi_dnrm2(int64_t n,const void*x){double s=0,q=1;for(int64_t i=0;i<n;++i)lassq(load<double>(x,i),s,q);return s*std::sqrt(q);}
double cbi_znrm2(int64_t n,const void*x){double s=0,q=1;for(int64_t i=0;i<n;++i){Z a=load<Z>(x,i);lassq(a.r,s,q);lassq(a.i,s,q);}return s*std::sqrt(q);}
}
