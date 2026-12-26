"""Exact raw-integer matrix kernels for dyadic point matrices.

The kernels operate on integer fixed-grid numerators.  They do not perform any
rounding internally.  Certified outward rounding is applied only once by the
calling interval layer after the exact matrix product has been formed.
"""
from __future__ import annotations

from .tuning import matrix_override, whole_signknown_override


def matmul_classical_int(A,B):
    if not A or not B:return []
    n=len(A); inner=len(B); p=len(B[0])
    BT=list(zip(*B)); out=[]
    for r in A:
        row=[]
        for c in BT:
            s=0
            for x,y in zip(r,c): s += x*y
            row.append(s)
        out.append(row)
    return out



def matmul_blocked_int(A,B,*,block=16):
    """Exact cache-friendly blocked integer GEMM.

    This is primarily useful for rectangular products where Strassen padding is
    unattractive.  It accumulates exact Python integers and performs no
    reduction or rounding.
    """
    if not A or not B:return []
    nr=len(A); inner=len(B); nc=len(B[0])
    if len(A[0])!=inner: raise ValueError('incompatible shapes')
    C=[[0]*nc for _ in range(nr)]
    bs=max(1,int(block))
    for kk in range(0,inner,bs):
        kend=min(inner,kk+bs)
        for i in range(nr):
            ci=C[i]; ai=A[i]
            for k in range(kk,kend):
                x=ai[k]
                if x==0: continue
                bk=B[k]
                for j in range(nc):
                    ci[j]+=x*bk[j]
    return C


def matmul_waksman_int(A,B):
    """Exact Waksman matrix multiplication.

    For an even inner dimension, each pair of inner products uses the identity

        (a0+b1)(a1+b0) - a0*a1 - b0*b1
        = a0*b0 + a1*b1.

    This roughly halves the number of expensive big-integer multiplications at
    the cost of more additions.  It is useful for small/moderate matrices with
    very large integer entries.
    """
    if not A or not B:return []
    nr=len(A); inner=len(B); nc=len(B[0])
    if len(A[0])!=inner: raise ValueError('incompatible shapes')
    pairs=inner//2
    rowcorr=[0]*nr
    for i in range(nr):
        r=A[i]; s=0
        for t in range(pairs):
            s += r[2*t]*r[2*t+1]
        rowcorr[i]=s
    colcorr=[0]*nc
    for j in range(nc):
        s=0
        for t in range(pairs):
            s += B[2*t][j]*B[2*t+1][j]
        colcorr[j]=s
    C=[[0]*nc for _ in range(nr)]
    odd=inner&1
    last=inner-1
    for i in range(nr):
        ai=A[i]; ci=C[i]; rc=rowcorr[i]
        for j in range(nc):
            s=-rc-colcorr[j]
            for t in range(pairs):
                k=2*t
                s += (ai[k]+B[k+1][j])*(ai[k+1]+B[k][j])
            if odd:
                s += ai[last]*B[last][j]
            ci[j]=s
    return C


def _matrix_max_bits(A,B):
    m=0
    for M in (A,B):
        for r in M:
            for x in r:
                b=abs(x).bit_length()
                if b>m:m=b
    return m

def _add(A,B,sign=1):
    return [[x+sign*y for x,y in zip(ra,rb)] for ra,rb in zip(A,B)]


def _pad_square(A,n):
    rows=len(A); cols=len(A[0]) if A else 0
    return [list(A[i])+[0]*(n-cols) if i<rows else [0]*n for i in range(n)]


def _strassen_square(A,B,threshold):
    n=len(A)
    if n<=threshold:
        return matmul_classical_int(A,B)
    h=n//2
    def q(M,ri,ci): return [r[ci:ci+h] for r in M[ri:ri+h]]
    A11,A12,A21,A22=q(A,0,0),q(A,0,h),q(A,h,0),q(A,h,h)
    B11,B12,B21,B22=q(B,0,0),q(B,0,h),q(B,h,0),q(B,h,h)
    M1=_strassen_square(_add(A11,A22),_add(B11,B22),threshold)
    M2=_strassen_square(_add(A21,A22),B11,threshold)
    M3=_strassen_square(A11,_add(B12,B22,-1),threshold)
    M4=_strassen_square(A22,_add(B21,B11,-1),threshold)
    M5=_strassen_square(_add(A11,A12),B22,threshold)
    M6=_strassen_square(_add(A21,A11,-1),_add(B11,B12),threshold)
    M7=_strassen_square(_add(A12,A22,-1),_add(B21,B22),threshold)
    C11=_add(_add(_add(M1,M4),M5,-1),M7)
    C12=_add(M3,M5)
    C21=_add(M2,M4)
    C22=_add(_add(_add(M1,M2,-1),M3),M6)
    C=[[0]*n for _ in range(n)]
    for i in range(h):
        C[i][:h]=C11[i]; C[i][h:]=C12[i]
        C[i+h][:h]=C21[i]; C[i+h][h:]=C22[i]
    return C


def matmul_strassen_int(A,B,*,threshold=48):
    """Exact integer matrix product using padded Strassen for large squares."""
    if not A or not B:return []
    nr=len(A); inner=len(B); nc=len(B[0])
    if len(A[0])!=inner: raise ValueError('incompatible shapes')
    # Padding is worthwhile primarily for nearly square large products.
    n=1
    target=max(nr,inner,nc)
    while n<target:n<<=1
    if target<=threshold or n>2*min(nr,inner,nc):
        return matmul_classical_int(A,B)
    Ap=_pad_square(A,n); Bp=_pad_square(B,n)
    C=_strassen_square(Ap,Bp,threshold)
    return [r[:nc] for r in C[:nr]]




def _mat_abs(A):
    return [[abs(x) for x in r] for r in A]


def _mat_sum(*Ms):
    if not Ms:return []
    nr=len(Ms[0]); nc=len(Ms[0][0]) if nr else 0
    return [[sum(M[i][j] for M in Ms) for j in range(nc)] for i in range(nr)]


def _mat_sub(A,B):
    return [[x-y for x,y in zip(ra,rb)] for ra,rb in zip(A,B)]


def _mat_add_reuse(A,B,sign=1):
    """Row-wise exact accumulation while reusing ``A`` as the result matrix.

    Replacing one row at a time keeps only one old/result row live together and
    is materially lower-memory than building a third full matrix with
    ``_mat_sum``.  Inputs are private temporaries in every caller below.
    """
    if sign == 1:
        for i,(ra,rb) in enumerate(zip(A,B)):
            A[i]=[x+y for x,y in zip(ra,rb)]
    else:
        for i,(ra,rb) in enumerate(zip(A,B)):
            A[i]=[x-y for x,y in zip(ra,rb)]
    return A


def _mat_abs_add(A,R):
    """Return ``abs(A)+R`` elementwise without materializing ``abs(A)``."""
    return [[abs(x)+r for x,r in zip(ra,rr)] for ra,rr in zip(A,R)]


def _mat_finish_pm_reuse(center,radius,divisor=None):
    """Transform private center/radius matrices into lower/upper in place."""
    for i,(cr,rr) in enumerate(zip(center,radius)):
        if divisor is None:
            center[i]=[c-r for c,r in zip(cr,rr)]
            radius[i]=[c+r for c,r in zip(cr,rr)]
        else:
            center[i]=[(c-r)//divisor for c,r in zip(cr,rr)]
            radius[i]=[(c+r)//divisor for c,r in zip(cr,rr)]
    return center,radius




def _interval_product_num_bounds(alo,ahi,blo,bhi):
    """Exact product numerator hull at denominator S**2, sign optimized."""
    if alo>=0:
        if blo>=0:return alo*blo,ahi*bhi
        if bhi<=0:return ahi*blo,alo*bhi
        return ahi*blo,ahi*bhi
    if ahi<=0:
        if blo>=0:return alo*bhi,ahi*blo
        if bhi<=0:return ahi*bhi,alo*blo
        return alo*bhi,alo*blo
    if blo>=0:return alo*bhi,ahi*bhi
    if bhi<=0:return ahi*blo,alo*blo
    p1=alo*bhi; p2=ahi*blo; p3=alo*blo; p4=ahi*bhi
    return min(p1,p2),max(p3,p4)


def _sign_class(lo,hi):
    """Return +1/-1 if every interval entry has that sign, else 0."""
    pos=True; neg=True
    for rl,rh in zip(lo,hi):
        for l,h in zip(rl,rh):
            if l<0:pos=False
            if h>0:neg=False
            if not pos and not neg:return 0
    return 1 if pos else (-1 if neg else 0)


def _all_sign_known(lo,hi):
    """True when no scalar interval strictly straddles zero."""
    return all(not (l < 0 < h) for rl,rh in zip(lo,hi) for l,h in zip(rl,rh))


def interval_matmul_signknown_hull_raw(alo,ahi,blo,bhi,*,method='auto'):
    """Exact rectangular hull for elementwise sign-known interval matrices.

    Individual entries may have mixed signs across the matrices, but no entry
    may strictly straddle zero.  With doubled center/radius integers

        C = lo + hi,  R = hi - lo,  D = sign(C) R,

    each scalar product has the exact hull center/radius

        center = Ca*Cb + Da*Db,
        radius = |Ca|*Rb + Ra*|Cb|.

    Summing these identities over the inner dimension gives the exact same
    pairwise rectangular hull as scalar interval multiplication.  Four exact
    integer GEMMs replace the branch-heavy scalar mixed-sign fallback.
    Returned numerators have denominator S**2.
    """
    if not alo or not blo:return [],[]
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    if len(alo[0])!=inner:raise ValueError('incompatible shapes')
    if not (_all_sign_known(alo,ahi) and _all_sign_known(blo,bhi)):
        raise ValueError('sign-known hull requires intervals that do not straddle zero')
    ca=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    ra=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    cb=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    rb=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    da=[[r if c>=0 else -r for c,r in zip(cr,rr)] for cr,rr in zip(ca,ra)]
    db=[[r if c>=0 else -r for c,r in zip(cr,rr)] for cr,rr in zip(cb,rb)]
    c1=matmul_int(ca,cb,method=method); c2=matmul_int(da,db,method=method)
    r1=matmul_int(_mat_abs(ca),rb,method=method); r2=matmul_int(ra,_mat_abs(cb),method=method)
    center=_mat_sum(c1,c2); radius=_mat_sum(r1,r2)
    # Each C+-R entry is exactly divisible by four because it is the sum of
    # endpoint products rewritten in doubled center/radius coordinates.
    lo=[[(center[i][j]-radius[i][j])//4 for j in range(nc)] for i in range(nr)]
    hi=[[(center[i][j]+radius[i][j])//4 for j in range(nc)] for i in range(nr)]
    return lo,hi


def _whole_signknown_gemm_profitable(alo,ahi,blo,bhi):
    """Conservative gate for bypassing 32x32 tiling on whole sign-known GEMMs.

    This is deliberately separate from the tile-level gate.  Whole-matrix
    integer GEMM can cross algorithm boundaries differently from 32x32 tiles,
    so only repeatedly measured winning bands are enabled automatically.
    The decision has no proof authority; both routes return the same exact
    rectangular hull.
    """
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    d=min(nr,inner,nc)
    mb=_matrix_max_bits(alo+ahi,blo+bhi)
    # Whole-matrix crossover is non-monotone for rectangular shapes because
    # matmul_int changes kernel with both shape and operand width.  Keep the
    # deterministic automatic path square-only; rectangular callers retain
    # the established tiled exact-hull dispatcher.
    tuned=whole_signknown_override(nr,inner,nc,mb)
    if tuned is not None:
        return tuned
    square = (nr == inner == nc)
    if 235 <= mb < 285:
        return square and d >= 96
    if 285 <= mb < 350:
        return square and d >= 64
    if 350 <= mb < 430:
        return square and d >= 96
    return False


def _signknown_gemm_profitable(alo,ahi,blo,bhi):
    """Conservative deterministic gate based on actual raw integer cost."""
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    d=min(nr,inner,nc); volume=nr*inner*nc
    mb=_matrix_max_bits(alo+ahi,blo+bhi)
    if mb >= 900:
        # Very large integers favor the kernel except for tiny 16^3 tiles.
        return d >= 16 and volume >= 16384
    if mb >= 480:
        return d >= 16
    if mb >= 340:
        # At this width, rectangular 32x32x16-class tiles win reliably, while
        # isolated 16^3 tiles are too close to break-even.
        return d >= 16 and volume >= 16384
    return False


def interval_matmul_block_hull_raw(alo,ahi,blo,bhi,*,block=32,method='auto',_allow_whole=True):
    """Exact rectangular-hull interval matrix product with sign-coherent blocks.

    For sign-homogeneous blocks, two exact integer GEMMs compute the lower and
    upper endpoint sums directly. Mixed-sign blocks fall back to the exact
    sign-aware scalar hull.  The result is therefore the same pairwise interval
    hull as the classical dot-product algorithm, not a midpoint-radius widening.
    Returned numerators have denominator ``S**2``.
    """
    if not alo or not blo:return [],[]
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    if len(alo[0])!=inner:raise ValueError('incompatible shapes')
    CLo=[[0]*nc for _ in range(nr)]; CHi=[[0]*nc for _ in range(nr)]
    bs=max(2,int(block))
    # Whole-matrix homogeneous fast path avoids tile overhead entirely.
    sa=_sign_class(alo,ahi); sb=_sign_class(blo,bhi)
    if sa and sb:
        if sa>0 and sb>0: L1,L2,U1,U2=alo,blo,ahi,bhi
        elif sa>0 and sb<0: L1,L2,U1,U2=ahi,blo,alo,bhi
        elif sa<0 and sb>0: L1,L2,U1,U2=alo,bhi,ahi,blo
        else: L1,L2,U1,U2=ahi,bhi,alo,blo
        return matmul_int(L1,L2,method=method),matmul_int(U1,U2,method=method)
    if (_allow_whole and _all_sign_known(alo,ahi) and _all_sign_known(blo,bhi) and
            _whole_signknown_gemm_profitable(alo,ahi,blo,bhi)):
        return interval_matmul_signknown_hull_raw(alo,ahi,blo,bhi,method=method)
    for i0 in range(0,nr,bs):
        i1=min(nr,i0+bs)
        for j0 in range(0,nc,bs):
            j1=min(nc,j0+bs)
            for k0 in range(0,inner,bs):
                k1=min(inner,k0+bs)
                Al=[r[k0:k1] for r in alo[i0:i1]]; Ah=[r[k0:k1] for r in ahi[i0:i1]]
                Bl=[r[j0:j1] for r in blo[k0:k1]]; Bh=[r[j0:j1] for r in bhi[k0:k1]]
                sa=_sign_class(Al,Ah); sb=_sign_class(Bl,Bh)
                if sa and sb:
                    if sa>0 and sb>0: L1,L2,U1,U2=Al,Bl,Ah,Bh
                    elif sa>0 and sb<0: L1,L2,U1,U2=Ah,Bl,Al,Bh
                    elif sa<0 and sb>0: L1,L2,U1,U2=Al,Bh,Ah,Bl
                    else: L1,L2,U1,U2=Ah,Bh,Al,Bl
                    LL=matmul_int(L1,L2,method=method); UU=matmul_int(U1,U2,method=method)
                    for ii in range(i1-i0):
                        clo=CLo[i0+ii]; chi=CHi[i0+ii]
                        for jj in range(j1-j0):clo[j0+jj]+=LL[ii][jj];chi[j0+jj]+=UU[ii][jj]
                else:
                    if (_all_sign_known(Al,Ah) and _all_sign_known(Bl,Bh) and
                            _signknown_gemm_profitable(Al,Ah,Bl,Bh)):
                        LL,UU=interval_matmul_signknown_hull_raw(Al,Ah,Bl,Bh,method=method)
                        for ii in range(i1-i0):
                            clo=CLo[i0+ii]; chi=CHi[i0+ii]
                            for jj in range(j1-j0):clo[j0+jj]+=LL[ii][jj];chi[j0+jj]+=UU[ii][jj]
                    else:
                        for i in range(i0,i1):
                            clo=CLo[i]; chi=CHi[i]
                            for k in range(k0,k1):
                                al=alo[i][k]; ah=ahi[i][k]
                                for j in range(j0,j1):
                                    pl,ph=_interval_product_num_bounds(al,ah,blo[k][j],bhi[k][j])
                                    clo[j]+=pl; chi[j]+=ph
    return CLo,CHi


def _interval_matmul_midrad_raw_legacy(alo, ahi, blo, bhi, *, method='auto'):
    """0.28 midpoint-radius formulation retained as an exact fallback."""
    ca=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    ra=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    cb=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    rb=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    c=matmul_int(ca,cb,method=method)
    r1=matmul_int(_mat_abs(ca),rb,method=method)
    r2=matmul_int(ra,_mat_abs(cb),method=method)
    r3=matmul_int(ra,rb,method=method)
    rad=_mat_sum(r1,r2,r3)
    lo=[[c[i][j]-rad[i][j] for j in range(len(c[0]))] for i in range(len(c))]
    hi=[[c[i][j]+rad[i][j] for j in range(len(c[0]))] for i in range(len(c))]
    return lo,hi


def _interval_midrad_fused_profitable(alo,ahi,blo,bhi):
    if not alo or not blo:return False
    d=min(len(alo),len(blo),len(blo[0]))
    # Stage 11 paired measurements show a robust simultaneous time/memory win
    # from the three-GEMM formulation at moderate matrix dimensions.  Smaller
    # shapes retain the 0.28 path because Python scheduling overhead can erase
    # the saved integer GEMM.
    mb=_matrix_max_bits(alo+ahi,blo+bhi)
    return d >= 24 and mb < 224


def _interval_matmul_midrad_fused_raw(alo, ahi, blo, bhi, *, method='auto'):
    """Exact three-GEMM real midpoint-radius product with low live memory."""
    ca=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    ra=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(alo,ahi)]
    cb=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    rb=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(blo,bhi)]
    center=matmul_int(ca,cb,method=method)
    # |Ca|Rb + Ra|Cb| + RaRb = (|Ca|+Ra)Rb + Ra|Cb|.
    radius=matmul_int(_mat_abs_add(ca,ra),rb,method=method)
    tmp=matmul_int(ra,_mat_abs(cb),method=method)
    _mat_add_reuse(radius,tmp); del tmp
    return _mat_finish_pm_reuse(center,radius)


def interval_matmul_midrad_raw(alo, ahi, blo, bhi, *, method='auto'):
    """Rigorous real interval-matrix product in doubled midpoint-radius form.

    Stage 11 uses the algebraically identical three-GEMM radius fusion in
    measured winning dimensions.  Smaller/non-winning geometries retain the
    frozen 0.28 four-GEMM path.  Both return exactly the same raw endpoints.
    """
    if _interval_midrad_fused_profitable(alo,ahi,blo,bhi):
        return _interval_matmul_midrad_fused_raw(alo,ahi,blo,bhi,method=method)
    return _interval_matmul_midrad_raw_legacy(alo,ahi,blo,bhi,method=method)


def _complex_sign_known(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
    return (_all_sign_known(arlo,arhi) and _all_sign_known(ailo,aihi) and
            _all_sign_known(brlo,brhi) and _all_sign_known(bilo,bihi))


def _complex_raw_max_bits(*Ms):
    m=0
    for M in Ms:
        for row in M:
            for x in row:
                b=abs(x).bit_length()
                if b>m:m=b
    return m


def complex_signknown_gemm_profitable(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
    """Conservative gate for the exact 12-GEMM complex sign-known kernel."""
    nr=len(arlo); inner=len(brlo); nc=len(brlo[0]); d=min(nr,inner,nc)
    mb=_complex_raw_max_bits(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
    # The crossover is non-monotone because matmul_int changes algorithms.
    # Keep automatic use only in benchmarked winning bands. The exact method
    # remains explicitly callable outside these bands.
    if 700 <= mb < 900:return d >= 16
    if 480 <= mb < 700:return d >= 32
    return False


def _complex_mul3_int(ar,ai,br,bi,*,method='auto'):
    p=matmul_int(ar,br,method=method); q=matmul_int(ai,bi,method=method)
    ss=matmul_int(_mat_sum(ar,ai),_mat_sum(br,bi),method=method)
    real=_mat_sub(p,q)
    imag=[[ss[i][j]-p[i][j]-q[i][j] for j in range(len(p[0]))] for i in range(len(p))]
    return real,imag


def _complex_mul3_int_lowmem(ar,ai,br,bi,*,method='auto'):
    """Gauss three-product complex GEMM reusing the three product matrices."""
    p=matmul_int(ar,br,method=method); q=matmul_int(ai,bi,method=method)
    ss=matmul_int(_mat_sum(ar,ai),_mat_sum(br,bi),method=method)
    for i,(rp,rq,rs) in enumerate(zip(p,q,ss)):
        p[i]=[x-y for x,y in zip(rp,rq)]
        ss[i]=[z-x-y for z,x,y in zip(rs,rp,rq)]
    return p,ss


def _sym2_mul3_int(x,y,u,v,*,method='auto'):
    """Return (xu+yv, xv+yu) using three exact matrix products."""
    p=matmul_int(x,u,method=method); q=matmul_int(y,v,method=method)
    ss=matmul_int(_mat_sum(x,y),_mat_sum(u,v),method=method)
    same=_mat_sum(p,q)
    cross=[[ss[i][j]-p[i][j]-q[i][j] for j in range(len(p[0]))] for i in range(len(p))]
    return same,cross


def complex_interval_matmul_signknown_hull_raw(
    arlo, arhi, ailo, aihi, brlo, brhi, bilo, bihi, *, method='auto'
):
    """Exact rectangular-complex hull for elementwise sign-known components.

    The frozen 0.28 12-GEMM schedule is intentionally retained in Stage 11.
    A lower-memory product-reuse experiment reduced memory substantially but did
    not deliver a robust speed win across paired data realizations, so it is not
    part of the production 0.29 path.
    """
    if not _complex_sign_known(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
        raise ValueError('complex sign-known hull requires non-crossing component intervals')
    def split(lo,hi):
        c=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(lo,hi)]
        r=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(lo,hi)]
        d=[[rr if cc>=0 else -rr for cc,rr in zip(cr,rrr)] for cr,rrr in zip(c,r)]
        return c,r,d
    acr,arr,adr=split(arlo,arhi); aci,air,adi=split(ailo,aihi)
    bcr,brr,bdr=split(brlo,brhi); bci,bir,bdi=split(bilo,bihi)
    rc0,ic0=_complex_mul3_int(acr,aci,bcr,bci,method=method)
    rc1,ic1=_complex_mul3_int(adr,adi,bdr,bdi,method=method)
    rc=_mat_sum(rc0,rc1); ic=_mat_sum(ic0,ic1)
    rr0,ir0=_sym2_mul3_int(_mat_abs(acr),_mat_abs(aci),brr,bir,method=method)
    rr1,ir1=_sym2_mul3_int(arr,air,_mat_abs(bcr),_mat_abs(bci),method=method)
    rr=_mat_sum(rr0,rr1); ir=_mat_sum(ir0,ir1)
    rlo=_mat_sub(rc,rr); rhi=_mat_sum(rc,rr)
    ilo=_mat_sub(ic,ir); ihi=_mat_sum(ic,ir)
    return rlo,rhi,ilo,ihi


def _complex_interval_matmul_midrad_raw_legacy(
    arlo, arhi, ailo, aihi, brlo, brhi, bilo, bihi, *, method='auto'
):
    acr=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(arlo,arhi)]
    arr=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(arlo,arhi)]
    aci=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(ailo,aihi)]
    air=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(ailo,aihi)]
    bcr=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(brlo,brhi)]
    brr=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(brlo,brhi)]
    bci=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(bilo,bihi)]
    bir=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(bilo,bihi)]
    p=matmul_int(acr,bcr,method=method)
    q=matmul_int(aci,bci,method=method)
    aps=[[x+y for x,y in zip(r,s)] for r,s in zip(acr,aci)]
    bps=[[x+y for x,y in zip(r,s)] for r,s in zip(bcr,bci)]
    ss=matmul_int(aps,bps,method=method)
    rc=_mat_sub(p,q)
    ic=[[ss[i][j]-p[i][j]-q[i][j] for j in range(len(p[0]))] for i in range(len(p))]
    rr=_mat_sum(
        matmul_int(_mat_abs(acr),brr,method=method), matmul_int(arr,_mat_abs(bcr),method=method), matmul_int(arr,brr,method=method),
        matmul_int(_mat_abs(aci),bir,method=method), matmul_int(air,_mat_abs(bci),method=method), matmul_int(air,bir,method=method),
    )
    ir=_mat_sum(
        matmul_int(_mat_abs(acr),bir,method=method), matmul_int(arr,_mat_abs(bci),method=method), matmul_int(arr,bir,method=method),
        matmul_int(_mat_abs(aci),brr,method=method), matmul_int(air,_mat_abs(bcr),method=method), matmul_int(air,brr,method=method),
    )
    rlo=[[rc[i][j]-rr[i][j] for j in range(len(rc[0]))] for i in range(len(rc))]
    rhi=[[rc[i][j]+rr[i][j] for j in range(len(rc[0]))] for i in range(len(rc))]
    ilo=[[ic[i][j]-ir[i][j] for j in range(len(ic[0]))] for i in range(len(ic))]
    ihi=[[ic[i][j]+ir[i][j] for j in range(len(ic[0]))] for i in range(len(ic))]
    return rlo,rhi,ilo,ihi


def _complex_midrad_fused_profitable(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
    if not arlo or not brlo:return False
    d=min(len(arlo),len(brlo),len(brlo[0]))
    mb=_complex_raw_max_bits(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
    # High-margin Stage 11 regions only.  Moderate/large shapes consistently
    # amortize Python scheduling; small shapes are enabled only at modest raw
    # widths where the 11-vs-15 GEMM reduction is repeatedly decisive.
    return d >= 12 and mb < 300


def _complex_interval_matmul_midrad_fused_raw(
    arlo, arhi, ailo, aihi, brlo, brhi, bilo, bihi, *, method='auto'
):
    acr=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(arlo,arhi)]
    arr=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(arlo,arhi)]
    aci=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(ailo,aihi)]
    air=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(ailo,aihi)]
    bcr=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(brlo,brhi)]
    brr=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(brlo,brhi)]
    bci=[[l+h for l,h in zip(rl,rh)] for rl,rh in zip(bilo,bihi)]
    bir=[[h-l for l,h in zip(rl,rh)] for rl,rh in zip(bilo,bihi)]
    rc,ic=_complex_mul3_int_lowmem(acr,aci,bcr,bci,method=method)
    # Real radius: (|acr|+arr)brr + arr|bcr| + (|aci|+air)bir + air|bci|.
    rr=matmul_int(_mat_abs_add(acr,arr),brr,method=method)
    tmp=matmul_int(arr,_mat_abs(bcr),method=method); _mat_add_reuse(rr,tmp); del tmp
    tmp=matmul_int(_mat_abs_add(aci,air),bir,method=method); _mat_add_reuse(rr,tmp); del tmp
    tmp=matmul_int(air,_mat_abs(bci),method=method); _mat_add_reuse(rr,tmp); del tmp
    rlo,rhi=_mat_finish_pm_reuse(rc,rr)
    # Imag radius: (|acr|+arr)bir + arr|bci| + (|aci|+air)brr + air|bcr|.
    ir=matmul_int(_mat_abs_add(acr,arr),bir,method=method)
    tmp=matmul_int(arr,_mat_abs(bci),method=method); _mat_add_reuse(ir,tmp); del tmp
    tmp=matmul_int(_mat_abs_add(aci,air),brr,method=method); _mat_add_reuse(ir,tmp); del tmp
    tmp=matmul_int(air,_mat_abs(bcr),method=method); _mat_add_reuse(ir,tmp); del tmp
    ilo,ihi=_mat_finish_pm_reuse(ic,ir)
    return rlo,rhi,ilo,ihi


def complex_interval_matmul_midrad_raw(
    arlo, arhi, ailo, aihi, brlo, brhi, bilo, bihi, *, method='auto'
):
    """Rigorous rectangular-complex interval matrix product at denominator 4*S**2.

    Stage 11 uses an algebraically identical 11-GEMM formulation in measured
    winning geometries and retains the frozen 0.28 15-GEMM path elsewhere.
    """
    if _complex_midrad_fused_profitable(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
        return _complex_interval_matmul_midrad_fused_raw(
            arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi,method=method)
    return _complex_interval_matmul_midrad_raw_legacy(
        arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi,method=method)


def interval_midrad_quality(alo, ahi, blo, bhi):
    """Return max doubled-radius / doubled-center magnitude as an integer pair.

    The result ``(r,c)`` represents ``r/c``; ``c=0`` indicates that the data is
    centered near zero and midpoint-radius auto dispatch should be conservative.
    """
    rmax=0; cmax=0
    for lo,hi in ((alo,ahi),(blo,bhi)):
        for rl,rh in zip(lo,hi):
            for l,h in zip(rl,rh):
                rmax=max(rmax,h-l); cmax=max(cmax,abs(l+h))
    return rmax,cmax


def matmul_int(A,B,*,method='auto',strassen_threshold=96,block=16):
    if method=='classical':return matmul_classical_int(A,B)
    if method=='blocked':return matmul_blocked_int(A,B,block=block)
    if method=='waksman':return matmul_waksman_int(A,B)
    if method=='strassen':return matmul_strassen_int(A,B,threshold=max(16,strassen_threshold//2))
    if method!='auto':raise ValueError('unknown matrix method')
    if not A or not B:return []
    nr=len(A); inner=len(B); nc=len(B[0])
    bits=_matrix_max_bits(A,B)
    tuned=matrix_override(nr,inner,nc,bits)
    if tuned is not None:
        if tuned=='classical': return matmul_classical_int(A,B)
        if tuned=='waksman': return matmul_waksman_int(A,B)
        if tuned=='strassen': return matmul_strassen_int(A,B,threshold=max(16,min(48,max(nr,inner,nc)//2)))
        if tuned=='blocked': return matmul_blocked_int(A,B,block=block)
    # Waksman is attractive only when multiplication is much more expensive
    # than addition. Keep its domain deliberately narrow.
    if bits>=768 and max(nr,inner,nc)<=24 and min(nr,inner,nc)>=4:
        return matmul_waksman_int(A,B)
    if nr==inner==nc:
        n=nr; power2=(n & (n-1))==0
        # Pure-Python Strassen pays a substantial slicing/addition overhead.
        # Measured crossover is strongly coefficient-bit dependent and padding
        # to the next power of two is often counterproductive, so automatic
        # recursion is restricted to already power-of-two squares.
        if power2:
            cutoff = 64 if bits>=512 else (128 if bits>=192 else 256)
            if n>=max(cutoff,strassen_threshold if bits<192 else 1):
                return matmul_strassen_int(A,B,threshold=48)
    # The blocked kernel remains explicitly available. On the validated CPython
    # host, the transposed-dot classical kernel is faster for ordinary integer
    # sizes, so auto dispatch does not force blocking below a proven crossover.
    return matmul_classical_int(A,B)


__all__=['matmul_classical_int','matmul_blocked_int','matmul_waksman_int','matmul_strassen_int','matmul_int','interval_matmul_block_hull_raw','interval_matmul_midrad_raw','complex_interval_matmul_midrad_raw','interval_midrad_quality']
