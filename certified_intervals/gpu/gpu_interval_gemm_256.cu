// Exact outward-rounded interval GEMM on a 256-bit binary proof grid.
//
// Scientific contract
// -------------------
// Input interval endpoints are signed magnitudes with four uint64 limbs and a
// common per-matrix outward scaling shift.  If q is an original raw endpoint
// on the 2^-256 grid, the host encodes
//
//     lower -> floor(q / 2^shift),
//     upper -> ceil (q / 2^shift).
//
// Therefore the encoded matrix encloses the original matrix exactly.  For A
// and B with shifts sA and sB, an exact endpoint product p is converted back
// to the 2^-256 output grid by outward division by
//
//     2^(256 - sA - sB).
//
// The host rejects sA+sB>256.  Dot products accumulate in signed 640-bit
// magnitudes.  Any 640-bit carry overflow is reported and the proof must fail
// closed.  No binary floating-point arithmetic occurs in this kernel.

#include <cuda_runtime.h>
// Private fixed-width CUDA types: no host libc headers required by NVRTC.
using cbi_u64 = unsigned long long;
using cbi_u32 = unsigned int;
using cbi_i8 = signed char;
using cbi_i64 = long long;
static_assert(sizeof(cbi_u64)==8 && sizeof(cbi_u32)==4 && sizeof(cbi_i8)==1 && sizeof(cbi_i64)==8, "CBI CUDA integer ABI");

struct U256 { cbi_u64 v[4]; };
struct S256 { cbi_i8 sign; U256 mag; };
struct U512 { cbi_u64 v[8]; };
struct S512 { cbi_i8 sign; U512 mag; };
struct U640 { cbi_u64 v[10]; };
struct S640 { cbi_i8 sign; U640 mag; };

__device__ __forceinline__ bool z256(const U256& a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}
__device__ __forceinline__ bool z512(const U512& a) {
    return (a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7]) == 0ULL;
}
__device__ __forceinline__ bool z640(const U640& a) {
    cbi_u64 q=0ULL;
    #pragma unroll
    for (int i=0;i<10;++i) q |= a.v[i];
    return q==0ULL;
}
__device__ __forceinline__ int cmp512mag(const U512& a, const U512& b) {
    #pragma unroll
    for (int i=7;i>=0;--i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}
__device__ __forceinline__ int cmp640mag(const U640& a, const U640& b) {
    #pragma unroll
    for (int i=9;i>=0;--i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}
__device__ __forceinline__ int cmps512(const S512& a, const S512& b) {
    int sa=a.sign, sb=b.sign;
    if (sa < sb) return -1;
    if (sa > sb) return 1;
    if (sa==0) return 0;
    int c=cmp512mag(a.mag,b.mag);
    return sa>0 ? c : -c;
}
__device__ __forceinline__ cbi_u64 addword(cbi_u64& dst, cbi_u64 x) {
    cbi_u64 old=dst;
    dst=old+x;
    return dst<old;
}
__device__ __forceinline__ void zero512(U512& a) {
    #pragma unroll
    for (int i=0;i<8;++i) a.v[i]=0ULL;
}
__device__ __forceinline__ void zero640(U640& a) {
    #pragma unroll
    for (int i=0;i<10;++i) a.v[i]=0ULL;
}
__device__ __forceinline__ void add128(U512& out, int k, cbi_u64 lo, cbi_u64 hi) {
    cbi_u64 c0=addword(out.v[k],lo);
    cbi_u64 hi2=hi+c0;
    cbi_u64 cpre=(hi2<hi);
    cbi_u64 c1=addword(out.v[k+1],hi2);
    cbi_u64 c=(cpre|c1);
    int idx=k+2;
    while (c && idx<8) {
        c=addword(out.v[idx],1ULL);
        ++idx;
    }
}
__device__ __forceinline__ S512 mul256(const S256& a, const S256& b) {
    S512 r; r.sign=0; zero512(r.mag);
    if (a.sign==0 || b.sign==0 || z256(a.mag) || z256(b.mag)) return r;
    r.sign=(cbi_i8)(a.sign*b.sign);
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            cbi_u64 lo=a.mag.v[i]*b.mag.v[j];
            cbi_u64 hi=__umul64hi(a.mag.v[i],b.mag.v[j]);
            add128(r.mag,i+j,lo,hi);
        }
    }
    if (z512(r.mag)) r.sign=0;
    return r;
}
__device__ __forceinline__ bool low_bits_nonzero512(const U512& a, unsigned shift) {
    if (shift==0) return false;
    if (shift>=512) return !z512(a);
    unsigned whole=shift>>6;
    unsigned rem=shift&63U;
    for (unsigned i=0;i<whole;++i) if (a.v[i]) return true;
    if (rem) {
        cbi_u64 mask=(1ULL<<rem)-1ULL;
        if (a.v[whole]&mask) return true;
    }
    return false;
}
__device__ __forceinline__ U640 shr512_to640(const U512& a, unsigned shift) {
    U640 q; zero640(q);
    if (shift>=512) return q;
    unsigned whole=shift>>6;
    unsigned rem=shift&63U;
    for (unsigned d=0; d<8; ++d) {
        unsigned s=d+whole;
        if (s>=8) break;
        cbi_u64 x=a.v[s]>>rem;
        if (rem && s+1<8) x |= a.v[s+1]<<(64-rem);
        q.v[d]=x;
    }
    return q;
}
__device__ __forceinline__ bool inc640(U640& a) {
    #pragma unroll
    for (int i=0;i<10;++i) {
        cbi_u64 old=a.v[i];
        a.v[i]=old+1ULL;
        if (a.v[i]!=0ULL) return false;
    }
    return true;
}
__device__ __forceinline__ S640 scale512_outward(const S512& x, unsigned shift, bool floor_mode, bool& overflow) {
    S640 r; r.sign=0; zero640(r.mag);
    if (x.sign==0 || z512(x.mag)) return r;
    r.mag=shr512_to640(x.mag,shift);
    bool rem=low_bits_nonzero512(x.mag,shift);
    if (x.sign>0) {
        if (!floor_mode && rem) overflow |= inc640(r.mag);
        r.sign=z640(r.mag)?0:1;
    } else {
        if (floor_mode && rem) overflow |= inc640(r.mag);
        r.sign=z640(r.mag)?0:-1;
    }
    return r;
}
__device__ __forceinline__ bool add640mag(U640& a, const U640& b) {
    cbi_u64 carry=0ULL;
    #pragma unroll
    for (int i=0;i<10;++i) {
        cbi_u64 x=a.v[i];
        cbi_u64 y=b.v[i];
        cbi_u64 s=x+y;
        cbi_u64 c1=(s<x);
        cbi_u64 s2=s+carry;
        cbi_u64 c2=(s2<s);
        a.v[i]=s2;
        carry=(c1|c2);
    }
    return carry!=0ULL;
}
__device__ __forceinline__ void sub640mag(U640& a, const U640& b) {
    cbi_u64 borrow=0ULL;
    #pragma unroll
    for (int i=0;i<10;++i) {
        cbi_u64 x=a.v[i];
        cbi_u64 y=b.v[i];
        cbi_u64 t=x-y;
        cbi_u64 b1=(x<y);
        cbi_u64 t2=t-borrow;
        cbi_u64 b2=(t<borrow);
        a.v[i]=t2;
        borrow=(b1|b2);
    }
}
__device__ __forceinline__ bool adds640(S640& a, const S640& b) {
    if (b.sign==0 || z640(b.mag)) return false;
    if (a.sign==0 || z640(a.mag)) { a=b; return false; }
    if (a.sign==b.sign) return add640mag(a.mag,b.mag);
    int c=cmp640mag(a.mag,b.mag);
    if (c==0) { a.sign=0; zero640(a.mag); return false; }
    if (c>0) {
        sub640mag(a.mag,b.mag);
        if (z640(a.mag)) a.sign=0;
        return false;
    }
    U640 tmp=b.mag;
    sub640mag(tmp,a.mag);
    a.mag=tmp;
    a.sign=b.sign;
    if (z640(a.mag)) a.sign=0;
    return false;
}
__device__ __forceinline__ S256 load_s256(const cbi_i8* sign, const cbi_u64* mag, size_t idx) {
    S256 x; x.sign=sign[idx];
    size_t b=idx*4ULL;
    x.mag.v[0]=mag[b+0]; x.mag.v[1]=mag[b+1]; x.mag.v[2]=mag[b+2]; x.mag.v[3]=mag[b+3];
    if (z256(x.mag)) x.sign=0;
    return x;
}
__device__ __forceinline__ void product_interval_scaled(
    const S256& a_lo, const S256& a_hi,
    const S256& b_lo, const S256& b_hi,
    unsigned shift,
    S640& lo, S640& hi, bool& overflow)
{
    S512 p[4];
    p[0]=mul256(a_lo,b_lo);
    p[1]=mul256(a_lo,b_hi);
    p[2]=mul256(a_hi,b_lo);
    p[3]=mul256(a_hi,b_hi);
    int imin=0, imax=0;
    #pragma unroll
    for (int k=1;k<4;++k) {
        if (cmps512(p[k],p[imin])<0) imin=k;
        if (cmps512(p[k],p[imax])>0) imax=k;
    }
    lo=scale512_outward(p[imin],shift,true,overflow);
    hi=scale512_outward(p[imax],shift,false,overflow);
}

extern "C" __global__ void cbi_interval_gemm_256(
    const cbi_i8* a_lo_sign, const cbi_u64* a_lo_mag,
    const cbi_i8* a_hi_sign, const cbi_u64* a_hi_mag,
    const cbi_i8* b_lo_sign, const cbi_u64* b_lo_mag,
    const cbi_i8* b_hi_sign, const cbi_u64* b_hi_mag,
    int m, int inner, int n,
    unsigned shift_a, unsigned shift_b,
    int row_start, int row_count,
    cbi_i8* out_lo_sign, cbi_u64* out_lo_mag,
    cbi_i8* out_hi_sign, cbi_u64* out_hi_mag,
    cbi_u32* out_overflow)
{
    size_t idx=(size_t)blockIdx.x*(size_t)blockDim.x+(size_t)threadIdx.x;
    size_t total=(size_t)row_count*(size_t)n;
    if (idx>=total) return;
    int local_i=(int)(idx/(size_t)n);
    int j=(int)(idx%(size_t)n);
    int i=row_start+local_i;
    bool overflow=false;
    if (shift_a+shift_b>256U) overflow=true;
    unsigned prod_shift=overflow?0U:(256U-shift_a-shift_b);
    S640 acc_lo; acc_lo.sign=0; zero640(acc_lo.mag);
    S640 acc_hi; acc_hi.sign=0; zero640(acc_hi.mag);
    if (!overflow) {
        for (int p=0;p<inner;++p) {
            size_t ia=(size_t)i*(size_t)inner+(size_t)p;
            size_t ib=(size_t)p*(size_t)n+(size_t)j;
            S256 alo=load_s256(a_lo_sign,a_lo_mag,ia);
            S256 ahi=load_s256(a_hi_sign,a_hi_mag,ia);
            S256 blo=load_s256(b_lo_sign,b_lo_mag,ib);
            S256 bhi=load_s256(b_hi_sign,b_hi_mag,ib);
            S640 plo,phi;
            product_interval_scaled(alo,ahi,blo,bhi,prod_shift,plo,phi,overflow);
            if (overflow) break;
            overflow |= adds640(acc_lo,plo);
            overflow |= adds640(acc_hi,phi);
            if (overflow) break;
        }
    }
    out_lo_sign[idx]=acc_lo.sign;
    out_hi_sign[idx]=acc_hi.sign;
    size_t o=idx*10ULL;
    #pragma unroll
    for (int q=0;q<10;++q) {
        out_lo_mag[o+q]=acc_lo.mag.v[q];
        out_hi_mag[o+q]=acc_hi.mag.v[q];
    }
    out_overflow[idx]=overflow?1U:0U;
}
