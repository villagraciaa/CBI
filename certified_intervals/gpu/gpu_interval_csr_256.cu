// Appended to the immutable Stage39 gpu_interval_gemm_256.cu at compile time.
// Accumulate exact products on the encoded 512-bit grid, without term rounding.
// Host rounds each complete row once, with the two input scales included.
__device__ __forceinline__ bool equal_s256(const S256& a, const S256& b) {
    return a.sign==b.sign && a.mag.v[0]==b.mag.v[0] && a.mag.v[1]==b.mag.v[1]
        && a.mag.v[2]==b.mag.v[2] && a.mag.v[3]==b.mag.v[3];
}
extern "C" __global__ void cbi_interval_csr_256(
    const cbi_i64* ptr, const cbi_i64* col,
    const cbi_i8* a_lo_sign, const cbi_u64* a_lo_mag,
    const cbi_i8* a_hi_sign, const cbi_u64* a_hi_mag,
    const cbi_i8* x_lo_sign, const cbi_u64* x_lo_mag,
    const cbi_i8* x_hi_sign, const cbi_u64* x_hi_mag,
    cbi_i64 rows,
    cbi_i8* out_lo_sign, cbi_u64* out_lo_mag,
    cbi_i8* out_hi_sign, cbi_u64* out_hi_mag, cbi_u32* out_overflow)
{
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= (size_t)rows) return;
    S640 acc_lo,acc_hi;
    acc_lo.sign=acc_hi.sign=0; zero640(acc_lo.mag); zero640(acc_hi.mag);
    bool overflow=false;
    for (cbi_i64 k=ptr[i]; k<ptr[i+1]; ++k) {
        size_t j=(size_t)col[k];
        S256 al=load_s256(a_lo_sign,a_lo_mag,(size_t)k);
        S256 ah=load_s256(a_hi_sign,a_hi_mag,(size_t)k);
        S256 xl=load_s256(x_lo_sign,x_lo_mag,j);
        S256 xh=load_s256(x_hi_sign,x_hi_mag,j);
        S640 lo,hi;
        if (equal_s256(xl,xh)) {
            S512 p=mul256(al,xl), q=mul256(ah,xl);
            if (cmps512(p,q)>0) { S512 t=p; p=q; q=t; }
            lo=scale512_outward(p,0,true,overflow);
            hi=scale512_outward(q,0,false,overflow);
        } else {
            product_interval_scaled(al,ah,xl,xh,0,lo,hi,overflow);
        }
        overflow |= adds640(acc_lo,lo);
        overflow |= adds640(acc_hi,hi);
        if (overflow) break;
    }
    out_lo_sign[i]=acc_lo.sign; out_hi_sign[i]=acc_hi.sign;
    size_t off=i*10ULL;
    #pragma unroll
    for (int k=0;k<10;++k) {
        out_lo_mag[off+k]=acc_lo.mag.v[k];
        out_hi_mag[off+k]=acc_hi.mag.v[k];
    }
    out_overflow[i]=overflow?1U:0U;
}
