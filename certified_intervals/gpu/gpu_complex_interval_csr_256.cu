// Append after the unchanged Stage39 and Stage50 sources. Interleaved
// real/imag interval entries, common scaling per operand. No FP arithmetic.
__device__ __forceinline__ void cbi_cprod(
    const S256& al,const S256& ah,const S256& xl,const S256& xh,
    S640& lo,S640& hi,bool& ov) {
    if (equal_s256(xl,xh)) {
        S512 p=mul256(al,xl),q=mul256(ah,xl);
        if(cmps512(p,q)>0){S512 t=p;p=q;q=t;}
        lo=scale512_outward(p,0,true,ov);
        hi=scale512_outward(q,0,false,ov);
    } else product_interval_scaled(al,ah,xl,xh,0,lo,hi,ov);
}
__device__ __forceinline__ void cbi_cacc(
    const S256& al,const S256& ah,const S256& xl,const S256& xh,
    S640& L,S640& U,bool negate,bool& ov) {
    S640 l,u; cbi_cprod(al,ah,xl,xh,l,u,ov);
    if(negate){l.sign=-l.sign;u.sign=-u.sign;ov|=adds640(L,u);ov|=adds640(U,l);}
    else {ov|=adds640(L,l);ov|=adds640(U,u);}
}
extern "C" __global__ void cbi_complex_interval_csr_256(
    const cbi_i64* ptr,const cbi_i64* col,
    const cbi_i8* als,const cbi_u64* alm,const cbi_i8* ahs,const cbi_u64* ahm,
    const cbi_i8* xls,const cbi_u64* xlm,const cbi_i8* xhs,const cbi_u64* xhm,
    cbi_i64 rows,cbi_i8* ols,cbi_u64* olm,cbi_i8* ohs,cbi_u64* ohm,cbi_u32* flags) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(size_t)rows)return;
    S640 L[2],U[2]; bool ov=false;
    for(int t=0;t<2;++t){L[t].sign=U[t].sign=0;zero640(L[t].mag);zero640(U[t].mag);}
    for(cbi_i64 k=ptr[i];k<ptr[i+1];++k){
        size_t a=2*(size_t)k,x=2*(size_t)col[k];
        S256 arl=load_s256(als,alm,a),arh=load_s256(ahs,ahm,a);
        S256 ail=load_s256(als,alm,a+1),aih=load_s256(ahs,ahm,a+1);
        S256 xrl=load_s256(xls,xlm,x),xrh=load_s256(xhs,xhm,x);
        S256 xil=load_s256(xls,xlm,x+1),xih=load_s256(xhs,xhm,x+1);
        cbi_cacc(arl,arh,xrl,xrh,L[0],U[0],false,ov);
        cbi_cacc(ail,aih,xil,xih,L[0],U[0],true,ov);
        cbi_cacc(arl,arh,xil,xih,L[1],U[1],false,ov);
        cbi_cacc(ail,aih,xrl,xrh,L[1],U[1],false,ov);
        if(ov)break;
    }
    for(int t=0;t<2;++t){size_t o=2*i+t;ols[o]=L[t].sign;ohs[o]=U[t].sign;
        for(int k=0;k<10;++k){olm[10*o+k]=L[t].mag.v[k];ohm[10*o+k]=U[t].mag.v[k];}}
    flags[i]=ov?1U:0U;
}
