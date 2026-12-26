// Stage62 independent row-major factorization kernels, no external LAPACK.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>
#include <limits>
using Z=std::complex<double>;
using I=int64_t;
static_assert(sizeof(Z)==2*sizeof(double),"complex buffer layout");
inline double conjv(double x){return x;}
inline Z conjv(Z x){return std::conj(x);}
inline double realv(double x){return x;}
inline double realv(Z x){return x.real();}
inline bool finitev(double x){return std::isfinite(x);}
inline bool finitev(Z x){return std::isfinite(x.real())&&std::isfinite(x.imag());}
template<class T> std::vector<T> read(const void* p,I n){std::vector<T> a(static_cast<size_t>(n));std::memcpy(a.data(),p,a.size()*sizeof(T));return a;}
template<class T> void write(void* p,const std::vector<T>& a){std::memcpy(p,a.data(),a.size()*sizeof(T));}
template<class T> bool allfinite(const std::vector<T>& a){for(auto x:a)if(!finitev(x))return false;return true;}
// 0 success, positive numerical pivot index (1-based), -1 nonfinite,
// -2 C++ exception, -3 invalid sizes, -4 iteration cap.
// The custom ABI assumes correctly sized nonoverlapping buffers.
static bool sizeok(I m,I n){return m>0&&n>0&&m<=2147483647&&n<=2147483647&&m<=std::numeric_limits<I>::max()/n&&static_cast<uint64_t>(m*n)<=std::numeric_limits<size_t>::max()/sizeof(Z);}
template<class T> int lu(I n,const void* ap,void* fp,I* piv){
 if(!sizeok(n,n))return -3;auto a=read<T>(ap,n*n);
 for(I k=0;k<n;++k){I p=k;double best=std::abs(a[k*n+k]);for(I i=k+1;i<n;++i){double v=std::abs(a[i*n+k]);if(v>best){best=v;p=i;}}if(!std::isfinite(best))return -1;if(best==0)return static_cast<int>(k+1);piv[k]=p;
  if(p!=k)for(I j=0;j<n;++j)std::swap(a[k*n+j],a[p*n+j]);
  for(I i=k+1;i<n;++i)a[i*n+k]/=a[k*n+k];
  // Tiled rank-one update, disjoint row segments, compiler-vectorizable.
  for(I jj=k+1;jj<n;jj+=64)for(I i=k+1;i<n;++i){T v=a[i*n+k];for(I j=jj;j<std::min(n,jj+64);++j)a[i*n+j]-=v*a[k*n+j];}
 }
 if(!allfinite(a))return -1;write(fp,a);return 0;
}
template<class T> int lusolve(I n,I nr,const void* fp,const I* piv,const void* bp,void* xp){
 if(!sizeok(n,n)||!sizeok(n,nr))return -3;auto f=read<T>(fp,n*n),x=read<T>(bp,n*nr);
 for(I k=0;k<n;++k){I p=piv[k];if(p<k||p>=n)return -3;if(p!=k)for(I j=0;j<nr;++j)std::swap(x[k*nr+j],x[p*nr+j]);}
 for(I i=0;i<n;++i)for(I k=0;k<i;++k)for(I j=0;j<nr;++j)x[i*nr+j]-=f[i*n+k]*x[k*nr+j];
 for(I i=n;i-->0;){if(std::abs(f[i*n+i])==0)return static_cast<int>(i+1);for(I k=i+1;k<n;++k)for(I j=0;j<nr;++j)x[i*nr+j]-=f[i*n+k]*x[k*nr+j];for(I j=0;j<nr;++j)x[i*nr+j]/=f[i*n+i];}
 if(!allfinite(x))return -1;write(xp,x);return 0;
}
// Cholesky or unpivoted LDL^H, diagonal D real; caller checks Hermitian input.
template<class T> int chol(I n,const void* ap,void* lp,double* d,bool ldl){
 if(!sizeok(n,n))return -3;auto a=read<T>(ap,n*n);std::vector<T> l(static_cast<size_t>(n*n));
 for(I j=0;j<n;++j){double s=realv(a[j*n+j]);for(I k=0;k<j;++k){double v=std::abs(l[j*n+k]);s-=v*v*(ldl?d[k]:1.0);}
  if(!std::isfinite(s))return -1;if(ldl?s==0:s<=0)return static_cast<int>(j+1);
  d[j]=ldl?s:1.0;l[j*n+j]=ldl?T(1):T(std::sqrt(s));
  for(I i=j+1;i<n;++i){T v=a[i*n+j];for(I k=0;k<j;++k)v-=l[i*n+k]*conjv(l[j*n+k])*(ldl?d[k]:1.0);l[i*n+j]=v/(ldl?T(s):l[j*n+j]);}
 }
 if(!allfinite(l))return -1;write(lp,l);return 0;
}
// Economy Householder QR (m>=n), compact reflectors and reverse Q formation.
template<class T> int qr(I m,I n,const void* ap,void* qp,void* rp){
 if(m<n||!sizeok(m,n)||!sizeok(n,n))return -3;auto a=read<T>(ap,m*n);std::vector<double> tau(static_cast<size_t>(n));
 for(I k=0;k<n;++k){double norm=0;for(I i=k;i<m;++i)norm=std::hypot(norm,std::abs(a[i*n+k]));if(!std::isfinite(norm))return -1;if(norm==0){tau[k]=0;continue;}
  T x=a[k*n+k];double ax=std::abs(x);T phase=ax==0?T(1):x/ax;T v0=x/norm+phase;double ss=1;
  for(I i=k+1;i<m;++i){T v=(a[i*n+k]/norm)/v0;a[i*n+k]=v;double av=std::abs(v);ss+=av*av;}
  tau[k]=2/ss;a[k*n+k]=-phase*norm;
  for(I j=k+1;j<n;++j){T t=a[k*n+j];for(I i=k+1;i<m;++i)t+=conjv(a[i*n+k])*a[i*n+j];t*=tau[k];a[k*n+j]-=t;for(I i=k+1;i<m;++i)a[i*n+j]-=a[i*n+k]*t;}
 }
 std::vector<T> q(static_cast<size_t>(m*n)),r(static_cast<size_t>(n*n));for(I i=0;i<n;++i){q[i*n+i]=T(1);for(I j=i;j<n;++j)r[i*n+j]=a[i*n+j];}
 for(I k=n;k-->0;){if(tau[k]==0)continue;for(I j=k;j<n;++j){T t=q[k*n+j];for(I i=k+1;i<m;++i)t+=conjv(a[i*n+k])*q[i*n+j];t*=tau[k];q[k*n+j]-=t;for(I i=k+1;i<m;++i)q[i*n+j]-=a[i*n+k]*t;}}
 if(!allfinite(q)||!allfinite(r))return -1;write(qp,q);write(rp,r);return 0;
}
// Jacobi rotation columns p'=c*p-s*q, q'=s*p+c*q.
static void rot(long double a,long double d,long double b,double& c,double& s){
 long double delta=(d-a)/2;long double t;
 if(delta==0)t=1;else t=b/(delta+std::copysign(std::hypot(delta,b),delta));
 long double cc=1/std::sqrt(1+t*t);c=static_cast<double>(cc);s=static_cast<double>(t*cc);
}
// Real symmetric cyclic Jacobi. Scale input to avoid excessive intermediate range.
static int eigh(I n,const void* ap,void* wp,void* vp,double tol,I sweeps){
 if(!sizeok(n,n)||!(tol>0)||sweeps<=0)return -3;auto a=read<double>(ap,n*n);std::vector<double> v(static_cast<size_t>(n*n)),w(static_cast<size_t>(n));
 double scale=0;for(double x:a)scale=std::max(scale,std::abs(x));if(scale==0)scale=1;for(auto& x:a)x/=scale;for(I i=0;i<n;++i)v[i*n+i]=1;
 bool done=false;for(I sweep=0;sweep<=sweeps;++sweep){double off=0,diag=0;for(I p=0;p<n;++p){diag=std::max(diag,std::abs(a[p*n+p]));for(I q=p+1;q<n;++q)off=std::max(off,std::abs(a[p*n+q]));}
  if(off<=tol*std::max(1.0,diag)){done=true;break;}if(sweep==sweeps)break;
  for(I p=0;p<n;++p)for(I q=p+1;q<n;++q){double b=a[p*n+q];if(b==0)continue;double c,s;rot(a[p*n+p],a[q*n+q],b,c,s);double aa=a[p*n+p],dd=a[q*n+q];a[p*n+p]=c*c*aa-2*c*s*b+s*s*dd;a[q*n+q]=s*s*aa+2*c*s*b+c*c*dd;a[p*n+q]=a[q*n+p]=0;
   for(I i=0;i<n;++i){if(i!=p&&i!=q){double x=a[i*n+p],y=a[i*n+q];a[i*n+p]=a[p*n+i]=c*x-s*y;a[i*n+q]=a[q*n+i]=s*x+c*y;}double x=v[i*n+p],y=v[i*n+q];v[i*n+p]=c*x-s*y;v[i*n+q]=s*x+c*y;}
  }
 }
 if(!done)return -4;for(I i=0;i<n;++i)w[i]=scale*a[i*n+i];if(!allfinite(w)||!allfinite(v))return -1;write(wp,w);write(vp,v);return 0;
}
// Real tall one-sided Jacobi SVD. No Gram matrix formation. Zero singular
// directions are completed in the Python wrapper; no numerical-rank certificate.
static int svd(I m,I n,const void* ap,void* up,void* sp,void* vp,double tol,I sweeps){
 if(m<n||!sizeok(m,n)||!sizeok(n,n)||!(tol>0)||sweeps<=0)return -3;auto a=read<double>(ap,m*n);std::vector<double> v(static_cast<size_t>(n*n)),sval(static_cast<size_t>(n));
 double scale=0;for(double x:a)scale=std::max(scale,std::abs(x));if(scale==0)scale=1;for(auto& x:a)x/=scale;for(I i=0;i<n;++i)v[i*n+i]=1;
 bool done=false;for(I sweep=0;sweep<=sweeps;++sweep){bool changed=false;for(I p=0;p<n;++p)for(I q=p+1;q<n;++q){long double aa=0,dd=0,b=0;for(I i=0;i<m;++i){long double x=a[i*n+p],y=a[i*n+q];aa+=x*x;dd+=y*y;b+=x*y;}
   if(aa==0||dd==0||std::abs(b)<=tol*std::sqrt(aa)*std::sqrt(dd))continue;changed=true;if(sweep==sweeps)continue;double c,s;rot(aa,dd,b,c,s);for(I i=0;i<m;++i){double x=a[i*n+p],y=a[i*n+q];a[i*n+p]=c*x-s*y;a[i*n+q]=s*x+c*y;}for(I i=0;i<n;++i){double x=v[i*n+p],y=v[i*n+q];v[i*n+p]=c*x-s*y;v[i*n+q]=s*x+c*y;}
  }if(!changed){done=true;break;}}
 if(!done)return -4;for(I j=0;j<n;++j){double norm=0;for(I i=0;i<m;++i)norm=std::hypot(norm,a[i*n+j]);sval[j]=scale*norm;if(norm>0&&sval[j]>0)for(I i=0;i<m;++i)a[i*n+j]/=norm;else for(I i=0;i<m;++i)a[i*n+j]=0;}
 if(!allfinite(a)||!allfinite(sval)||!allfinite(v))return -1;write(up,a);write(sp,sval);write(vp,v);return 0;
}
extern "C" {
int cbi_lapack_dev_abi(){return 1;}
#define CBI(T,P) \
int cbi_##P##getrf(I n,const void*a,void*f,I*p){try{return lu<T>(n,a,f,p);}catch(...){return -2;}} \
int cbi_##P##getrs(I n,I nr,const void*f,const I*p,const void*b,void*x){try{return lusolve<T>(n,nr,f,p,b,x);}catch(...){return -2;}} \
int cbi_##P##potrf(I n,const void*a,void*l,double*d){try{return chol<T>(n,a,l,d,false);}catch(...){return -2;}} \
int cbi_##P##ldl(I n,const void*a,void*l,double*d){try{return chol<T>(n,a,l,d,true);}catch(...){return -2;}} \
int cbi_##P##geqrf(I m,I n,const void*a,void*q,void*r){try{return qr<T>(m,n,a,q,r);}catch(...){return -2;}}
CBI(double,d) CBI(Z,z)
#undef CBI
int cbi_dsyev(I n,const void*a,void*w,void*v,double tol,I sweeps){try{return eigh(n,a,w,v,tol,sweeps);}catch(...){return -2;}}
int cbi_dgesvd(I m,I n,const void*a,void*u,void*s,void*v,double tol,I sweeps){try{return svd(m,n,a,u,s,v,tol,sweeps);}catch(...){return -2;}}
}
