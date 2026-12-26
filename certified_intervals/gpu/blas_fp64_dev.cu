// Stage 61 native CUDA tiled FP64 GEMM (row major, no cuBLAS).
#include <cuda_runtime.h>
using I=long long;
__device__ inline double add(double a,double b){return a+b;}
__device__ inline double mul(double a,double b){return a*b;}
__device__ inline double2 add(double2 a,double2 b){return make_double2(a.x+b.x,a.y+b.y);}
__device__ inline double2 mul(double2 a,double2 b){return make_double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
template<typename T> __device__ void tiled(I m,I n,I k,const T*a,const T*b,T*c,T (&as)[16][16],T (&bs)[16][16]){
  int x=threadIdx.x,y=threadIdx.y; I i=I(blockIdx.y)*16+y,j=I(blockIdx.x)*16+x; T s{};
  for(I l=0;l<k;l+=16){
    as[y][x]=(i<m && l+x<k)?a[i*k+l+x]:T{};
    bs[y][x]=(l+y<k && j<n)?b[(l+y)*n+j]:T{};
    __syncthreads();
    #pragma unroll
    for(int t=0;t<16;++t)s=add(s,mul(as[y][t],bs[t][x]));
    __syncthreads();
  }
  if(i<m && j<n)c[i*n+j]=s;
}
extern "C" __global__ void cbi_dgemm_cuda(I m,I n,I k,const double*a,const double*b,double*c){__shared__ double as[16][16],bs[16][16];tiled(m,n,k,a,b,c,as,bs);}
extern "C" __global__ void cbi_zgemm_cuda(I m,I n,I k,const double2*a,const double2*b,double2*c){__shared__ double2 as[16][16],bs[16][16];tiled(m,n,k,a,b,c,as,bs);}
