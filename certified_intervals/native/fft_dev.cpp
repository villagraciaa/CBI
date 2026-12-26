// Native FP64 complex FFT candidate, custom C ABI. No external FFT dependency.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>
using Z=std::complex<double>;
using I=std::int64_t;
struct Plan {
    I n,m; bool blue;
    std::vector<Z> roots,chirp,kernel;
    void radix(std::vector<Z>& a,bool inverse) const {
        for(I i=1,j=0;i<m;++i){I bit=m>>1;while(j&bit){j^=bit;bit>>=1;}j^=bit;if(i<j)std::swap(a[i],a[j]);}
        for(I len=2;len<=m;len*=2){I half=len/2, stride=m/len;
            for(I i=0;i<m;i+=len)for(I j=0;j<half;++j){Z w=roots[j*stride];if(inverse)w=std::conj(w);Z u=a[i+j],v=a[i+j+half]*w;a[i+j]=u+v;a[i+j+half]=u-v;}
        }
        if(inverse)for(auto& x:a)x/=double(m);
    }
    explicit Plan(I length):n(length),m(length),blue((n&(n-1))!=0){
        if(blue){m=1;while(m<2*n-1)m*=2;}
        const long double pi=std::acos(-1.0L);
        roots.resize(m/2);
        for(I j=0;j<m/2;++j){long double a=-2*pi*j/m;roots[j]=Z(double(std::cos(a)),double(std::sin(a)));}
        if(blue){chirp.resize(n);kernel.resize(m);
            for(I j=0;j<n;++j){ // integer phase reduction; n <= 2^30 ensures j*j fits int64
                long double a=-pi*((j*j)%(2*n))/n;
                chirp[j]=Z(double(std::cos(a)),double(std::sin(a)));
                kernel[j]=std::conj(chirp[j]);if(j)kernel[m-j]=kernel[j];
            }
            radix(kernel,false);
        }
    }
    void apply(I batch,const double* in,double* out,bool backward) const {
        std::vector<Z> a(m);
        for(I row=0;row<batch;++row){
            std::fill(a.begin(),a.end(),Z{});
            for(I j=0;j<n;++j){I k=2*(row*n+j);Z v(in[k],in[k+1]);if(backward)v=std::conj(v);a[j]=blue?v*chirp[j]:v;}
            radix(a,false);
            if(blue){for(I j=0;j<m;++j)a[j]*=kernel[j];radix(a,true);}
            for(I j=0;j<n;++j){Z v=blue?a[j]*chirp[j]:a[j];if(backward)v=std::conj(v);I k=2*(row*n+j);out[k]=v.real();out[k+1]=v.imag();}
        }
    }
};
extern "C" {
int cbi_fft_dev_abi(){return 1;}
void* cbi_fft_plan(I n){if(n<1||n>(I(1)<<30))return nullptr;try{return new Plan(n);}catch(...){return nullptr;}}
void cbi_fft_destroy(void* p){delete static_cast<Plan*>(p);}
int cbi_fft_execute(void* p,I batch,const double* in,double* out,int backward){
    if(!p||batch<0||!in||!out||(backward!=0&&backward!=1))return 1;
    const auto* plan=static_cast<const Plan*>(p);
    if(batch>INT64_MAX/2/plan->n)return 1;
    try{plan->apply(batch,in,out,backward!=0);return 0;}catch(...){return 2;}
}
}
