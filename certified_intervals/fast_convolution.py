"""Exact integer convolution engines used by certified polynomial/series kernels.

All algorithms return the exact integer convolution.  They are therefore safe
building blocks for interval arithmetic when used on exact fixed-grid point
coefficients; outward rounding remains a separate final step.

Implemented methods:
- schoolbook O(n*m)
- Karatsuba
- Toom-Cook 3-way
- exact Kronecker substitution (packed Python big integers)
- NTT/CRT (exact FFT-family convolution)
"""
from __future__ import annotations

from functools import lru_cache
from .tuning import convolution_override


def _as_list(x):
    """Return list inputs without copying; materialize other iterables once."""
    return x if isinstance(x,list) else list(x)


def _add(a, b):
    n=max(len(a),len(b))
    return [(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(n)]


def _sub(a, b):
    n=max(len(a),len(b))
    return [(a[i] if i<len(a) else 0)-(b[i] if i<len(b) else 0) for i in range(n)]


def _scale(a, k):
    return [x*k for x in a]


def _add_shift(out, a, shift):
    end=shift+len(a)
    if len(out)<end:
        out.extend([0]*(end-len(out)))
    for i,x in enumerate(a):
        out[shift+i]+=x


def convolution_schoolbook(a, b, *, truncate=None):
    a=_as_list(a); b=_as_list(b)
    if not a or not b:
        return []
    L=len(a)+len(b)-1
    if truncate is not None:
        L=min(L,int(truncate))
    out=[0]*L
    for i,x in enumerate(a):
        upto=min(len(b),L-i)
        if upto<=0: break
        for j in range(upto):
            out[i+j]+=x*b[j]
    return out


def convolution_karatsuba(a, b, *, threshold=24, truncate=None):
    a=_as_list(a); b=_as_list(b)
    if not a or not b: return []
    full_len=len(a)+len(b)-1
    if min(len(a),len(b))<=threshold:
        return convolution_schoolbook(a,b,truncate=truncate)
    n=max(len(a),len(b)); m=n//2
    a0,a1=a[:m],a[m:]; b0,b1=b[:m],b[m:]
    z0=convolution_karatsuba(a0,b0,threshold=threshold)
    z2=convolution_karatsuba(a1,b1,threshold=threshold)
    z1=_sub(_sub(convolution_karatsuba(_add(a0,a1),_add(b0,b1),threshold=threshold),z0),z2)
    del a0,a1,b0,b1
    out=[0]*full_len
    _add_shift(out,z0,0); _add_shift(out,z1,m); _add_shift(out,z2,2*m)
    if truncate is not None: return out[:truncate]
    return out


def _div_exact_vec(a, d):
    out=[]
    for x in a:
        q,r=divmod(x,d)
        if r:
            raise ArithmeticError('Toom interpolation lost exact divisibility')
        out.append(q)
    return out


def convolution_toom3(a, b, *, threshold=72, karatsuba_threshold=24, truncate=None):
    a=_as_list(a); b=_as_list(b)
    if not a or not b: return []
    full_len=len(a)+len(b)-1
    if min(len(a),len(b))<=threshold:
        return convolution_karatsuba(a,b,threshold=karatsuba_threshold,truncate=truncate)
    n=max(len(a),len(b)); m=(n+2)//3
    def chunk(x,k): return x[k*m:(k+1)*m]
    a0,a1,a2=chunk(a,0),chunk(a,1),chunk(a,2)
    b0,b1,b2=chunk(b,0),chunk(b,1),chunk(b,2)
    # Evaluate each Toom point just in time so only one temporary evaluation
    # pair is live across a recursive product.  This changes no arithmetic but
    # materially lowers peak Python-object memory at large sizes.
    r0=convolution_toom3(a0,b0,threshold=threshold,karatsuba_threshold=karatsuba_threshold)
    p=_add(_add(a0,a1),a2); q=_add(_add(b0,b1),b2)
    r1=convolution_toom3(p,q,threshold=threshold,karatsuba_threshold=karatsuba_threshold); del p,q
    p=_add(_sub(a0,a1),a2); q=_add(_sub(b0,b1),b2)
    rm1=convolution_toom3(p,q,threshold=threshold,karatsuba_threshold=karatsuba_threshold); del p,q
    p=_add(_add(a0,_scale(a1,2)),_scale(a2,4)); q=_add(_add(b0,_scale(b1,2)),_scale(b2,4))
    r2=convolution_toom3(p,q,threshold=threshold,karatsuba_threshold=karatsuba_threshold); del p,q
    r4=convolution_toom3(a2,b2,threshold=threshold,karatsuba_threshold=karatsuba_threshold)
    del a0,a1,a2,b0,b1,b2
    # Exact interpolation of block coefficients w0..w4.
    w0=r0; w4=r4
    s1=_div_exact_vec(_sub(r1,rm1),2) # w1+w3
    w2=_sub(_div_exact_vec(_add(r1,rm1),2),_add(w0,w4))
    t=_div_exact_vec(_sub(_sub(_sub(r2,w0),_scale(w2,4)),_scale(w4,16)),2) # w1+4w3
    w3=_div_exact_vec(_sub(t,s1),3)
    w1=_sub(s1,w3)
    out=[0]*full_len
    for w,s in ((w0,0),(w1,m),(w2,2*m),(w3,3*m),(w4,4*m)):
        _add_shift(out,w,s)
    if truncate is not None: return out[:truncate]
    return out


def _pack_nonnegative(a, width):
    x=0
    for v in reversed(a):
        x=(x<<width)+v
    return x


def _convolution_kronecker_nonnegative(a,b):
    if not a or not b:return []
    maxa=max(a,default=0); maxb=max(b,default=0)
    if maxa==0 or maxb==0:return [0]*(len(a)+len(b)-1)
    bound=min(len(a),len(b))*maxa*maxb
    width=max(1,bound.bit_length()+1)
    mask=(1<<width)-1
    p=_pack_nonnegative(a,width)*_pack_nonnegative(b,width)
    out=[]
    for _ in range(len(a)+len(b)-1):
        out.append(p & mask); p >>= width
    return out


def _convolution_kronecker_stream_truncated(a, b, L):
    """Exact low Kronecker product without materializing unused high digits.

    This path is used only when at most the low half of the full product is
    requested.  It packs shifted nonnegative digits directly from the source
    arrays, decodes one product digit at a time, and maintains the two sliding
    coefficient sums needed for signed-offset correction.  Therefore it avoids
    the shifted operand arrays, two prefix-sum arrays, and the unused high-half
    decoded coefficient list of the historical implementation.
    """
    a=_as_list(a); b=_as_list(b); na=len(a); nb=len(b); L=int(L)
    if not a or not b or L <= 0:
        return []
    full=na+nb-1
    L=min(L,full)
    amin=min(a); bmin=min(b)
    A=max(0,-amin); B=max(0,-bmin)
    maxa=max(a)+A; maxb=max(b)+B
    bound=min(na,nb)*maxa*maxb
    width=max(1,bound.bit_length()+1) if bound else 1
    mask=(1<<width)-1
    pa=0
    for v in reversed(a):
        pa=(pa<<width)+(v+A)
    pb=0
    for v in reversed(b):
        pb=(pb<<width)+(v+B)
    packed=pa*pb
    AB=A*B; sa=0; sb=0; out=[]
    for k in range(L):
        if k < na:
            sa += a[k]
        j=k-nb
        if 0 <= j < na:
            sa -= a[j]
        if k < nb:
            sb += b[k]
        i=k-na
        if 0 <= i < nb:
            sb -= b[i]
        ia0=max(0,k-(nb-1)); ia1=min(na-1,k)
        cnt=ia1-ia0+1
        digit=packed & mask
        packed >>= width
        out.append(digit-B*sa-A*sb-AB*cnt)
    return out


def convolution_kronecker(a,b,*,truncate=None):
    """Exact signed convolution using one packed big-int multiplication.

    Choose offsets A,B so every packed digit is nonnegative.  If
    a'_i=a_i+A and b'_j=b_j+B, then

        conv(a',b')_k = conv(a,b)_k
          + B * sum_{i+j=k} a_i
          + A * sum_{i+j=k} b_j
          + A*B * count_k.

    Full products retain the historical prefix-sum decoder.  True low-half
    requests use a streaming decoder that never materializes unused high
    coefficients and therefore reduces both Python-object traffic and peak
    memory without changing a single returned integer.
    """
    a=_as_list(a); b=_as_list(b)
    if not a or not b:return []
    full=len(a)+len(b)-1
    if truncate is not None:
        t=int(truncate)
        if 0 < t <= (full+1)//2:
            return _convolution_kronecker_stream_truncated(a,b,t)
    A=max(0,-min(a)); B=max(0,-min(b))
    ap=[x+A for x in a]; bp=[x+B for x in b]
    packed=_convolution_kronecker_nonnegative(ap,bp)
    pa=[0]
    for x in a: pa.append(pa[-1]+x)
    pb=[0]
    for x in b: pb.append(pb[-1]+x)
    na=len(a); nb=len(b); L=na+nb-1; out=[0]*L
    for k in range(L):
        ia0=max(0,k-(nb-1)); ia1=min(na-1,k)
        cnt=ia1-ia0+1
        sa=pa[ia1+1]-pa[ia0]
        jb0=max(0,k-(na-1)); jb1=min(nb-1,k)
        sb=pb[jb1+1]-pb[jb0]
        out[k]=packed[k]-B*sa-A*sb-A*B*cnt
    if truncate is not None:return out[:truncate]
    return out


# 32-bit NTT primes with at least 2**20-th roots of unity and primitive roots.
_NTT_PRIMES=(
(2130706433,3),(2114977793,3),(2113929217,5),(2099249153,3),
(2095054849,11),(2088763393,5),(2077229057,3),(2070937601,6),
(2047868929,13),(2035286017,10),(2025848833,10),(2013265921,31),
(1998585857,3),(1978662913,5),(1963982849,3),(1953497089,7),
(1945108481,3),(1931476993,5),(1922039809,19),(1894776833,3),
(1893728257,5),(1888485377,3),(1868562433,7),(1866465281,3),
(1863319553,3),(1835008001,6),(1811939329,13),(1790967809,13),
(1724907521,3),(1711276033,29),(1709178881,3),(1699741697,3),
)


def _ntt(a, invert, mod, primitive_root):
    n=len(a); j=0
    for i in range(1,n):
        bit=n>>1
        while j & bit:
            j ^= bit; bit >>= 1
        j ^= bit
        if i<j: a[i],a[j]=a[j],a[i]
    length=2
    while length<=n:
        wlen=pow(primitive_root,(mod-1)//length,mod)
        if invert: wlen=pow(wlen,mod-2,mod)
        half=length>>1
        for i in range(0,n,length):
            w=1
            for j in range(i,i+half):
                u=a[j]; v=a[j+half]*w % mod
                a[j]=(u+v)%mod; a[j+half]=(u-v)%mod
                w=w*wlen%mod
        length <<= 1
    if invert:
        invn=pow(n,mod-2,mod)
        for i in range(n): a[i]=a[i]*invn%mod


def convolution_ntt(a,b,*,truncate=None):
    """Exact signed convolution by NTT + CRT.

    This is the package's exact certified FFT-family convolution.  No floating
    roundoff is involved.  It is limited to transforms of length <= 2**20 and
    coefficient bounds covered by the bundled prime product.
    """
    a=_as_list(a); b=_as_list(b)
    if not a or not b:return []
    L=len(a)+len(b)-1; n=1
    while n<L:n<<=1
    if n>(1<<20):
        raise ValueError('NTT transform length exceeds certified prime table capacity')
    maxa=max(map(abs,a),default=0); maxb=max(map(abs,b),default=0)
    bound=min(len(a),len(b))*maxa*maxb
    if bound==0:
        out=[0]*L
        return out[:truncate] if truncate is not None else out
    need=2*bound+1
    residues=[]; M=1
    for mod,g in _NTT_PRIMES:
        aa=[x%mod for x in a]+[0]*(n-len(a)); bb=[x%mod for x in b]+[0]*(n-len(b))
        _ntt(aa,False,mod,g); _ntt(bb,False,mod,g)
        cc=[x*y%mod for x,y in zip(aa,bb)]
        _ntt(cc,True,mod,g)
        residues.append((mod,cc[:L])); M*=mod
        if M>need: break
    if M<=need:
        raise OverflowError('NTT prime table insufficient for exact CRT reconstruction')
    mod0,r0=residues[0]; out=list(r0); curM=mod0
    for mod,r in residues[1:]:
        inv=pow(curM%mod,-1,mod)
        for i in range(L):
            t=((r[i]-out[i])%mod)*inv%mod
            out[i]+=curM*t
        curM*=mod
    half=curM//2
    for i,x in enumerate(out):
        if x>half: out[i]=x-curM
    if truncate is not None:return out[:truncate]
    return out


# Empirical pure-Python dispatch thresholds.  They are intentionally based on
# coefficient bit-width because the crossover differs sharply between 32-bit
# and 128/256-bit integer kernels.
KARATSUBA_MIN=24
TOOM3_MIN=96
KRONECKER_MIN=48
NTT_MIN=8192


def _max_coeff_bits(a,b):
    m=0
    for x in a:
        m=max(m,abs(x).bit_length())
    for x in b:
        m=max(m,abs(x).bit_length())
    return m


def _convolution_method_from_bits(na, nb, cb):
    """Choose an exact full-product kernel from execution geometry.

    Stage 10 centralizes method selection here so truncated products can reuse
    a bit-width scan performed only on coefficients that can contribute.  The
    public :func:`convolution_method` remains the full-product entry point.
    """
    na=int(na); nb=int(nb); cb=max(0,int(cb))
    n=max(na,nb); mn=min(na,nb)
    tuned=convolution_override(na,nb,cb)
    if tuned is not None:
        return tuned
    if mn<KARATSUBA_MIN:return 'schoolbook'
    if cb<=48:
        if n>=16384:return 'ntt'
        if n>=KRONECKER_MIN:return 'kronecker'
        return 'karatsuba'
    if cb<=160:
        if n>=640:return 'toom3'
        if n>=64:return 'kronecker'
        return 'karatsuba'
    if n>=TOOM3_MIN:return 'toom3'
    return 'karatsuba'


def convolution_method(a,b):
    a=_as_list(a); b=_as_list(b)
    if not a or not b:return 'schoolbook'
    cb=_max_coeff_bits(a,b)
    return _convolution_method_from_bits(len(a),len(b),cb)


def _short_product_beta(bits, L):
    """Deterministic Mulders split for profitable low products, or ``None``.

    The split is intentionally conservative.  Small low-bit products retain
    the packed-Kronecker path, which is already very efficient.  Wider or
    larger truncated products use a short-product recursion only in measured
    winning regions.  The returned value affects scheduling only; all
    arithmetic remains exact Python integer arithmetic.
    """
    bits=max(1,int(bits)); L=max(1,int(L))
    if bits <= 48:
        return 0.72 if L >= 1536 else None
    if bits <= 80:
        return 0.72 if L >= 768 else None
    if bits <= 160:
        if L < 384: return None
        return 0.694 if L < 768 else 0.72
    if bits <= 224:
        if L < 384: return 0.65
        return 0.68 if L < 768 else 0.62
    if bits <= 320:
        return 0.65 if L < 768 else 0.694
    if bits <= 448:
        if L < 384: return 0.65
        return 0.62 if L < 768 else 0.75
    if L < 384: return 0.65
    return 0.694 if L < 768 else 0.68


def _short_schoolbook_range(a,ao,an,b,bo,bn,L):
    """Exact low product of two list ranges without materializing slices."""
    L=min(int(L),an+bn-1)
    if L <= 0 or an <= 0 or bn <= 0:
        return []
    out=[0]*L
    for ii in range(an):
        upto=min(bn,L-ii)
        if upto <= 0: break
        x=a[ao+ii]
        for jj in range(upto):
            out[ii+jj]+=x*b[bo+jj]
    return out


def _short_materialize(x,off,n):
    if off==0 and n==len(x):
        return x
    return x[off:off+n]


def _convolution_short_mulders_range(a,ao,an,b,bo,bn,L,*,beta,basecase):
    if L <= 0 or an <= 0 or bn <= 0:
        return []
    L=min(int(L),an+bn-1)
    # Terms at local indices >= L cannot affect the requested low prefix.
    an=min(an,L); bn=min(bn,L)
    cropped_full=an+bn-1
    if L >= cropped_full:
        aa=_short_materialize(a,ao,an); bb=_short_materialize(b,bo,bn)
        return convolution_exact(aa,bb)
    if L <= int(basecase) or min(an,bn) <= 16:
        return _short_schoolbook_range(a,ao,an,b,bo,bn,L)

    s=max((L+1)//2,min(L-1,int(float(beta)*L+0.5)))
    if s <= 0 or s >= L:
        return _short_schoolbook_range(a,ao,an,b,bo,bn,L)
    a0n=min(an,s); b0n=min(bn,s)
    a1n=max(0,an-s); b1n=max(0,bn-s)

    aa=_short_materialize(a,ao,a0n); bb=_short_materialize(b,bo,b0n)
    z0=convolution_exact(aa,bb)
    del aa,bb
    # Drop low-block coefficients that the clipped parent cannot consume.
    if len(z0) > L:
        del z0[L:]
    if len(z0) < L:
        z0.extend([0]*(L-len(z0)))
    q=L-s

    # Accumulate cross products sequentially.  The recursive range form does
    # not allocate a1/b1 slices, and only one cross result exists at a time.
    if b1n:
        c=_convolution_short_mulders_range(a,ao,a0n,b,bo+s,b1n,q,
                                            beta=beta,basecase=basecase)
        for i,x in enumerate(c): z0[s+i]+=x
        del c
    if a1n:
        c=_convolution_short_mulders_range(a,ao+s,a1n,b,bo,b0n,q,
                                            beta=beta,basecase=basecase)
        for i,x in enumerate(c): z0[s+i]+=x
        del c
    return z0


def convolution_short_mulders(a, b, L, *, beta=None, basecase=48):
    """Exact low ``L`` coefficients using Mulders-style short multiplication.

    Let ``s >= ceil(L/2)`` and split

        a = a0 + x**s a1,   b = b0 + x**s b1.

    Since ``2*s >= L``, ``a1*b1`` cannot contribute below degree ``L``.  Thus

        (a*b)[:L] = (a0*b0)[:L]
                    + x**s * (a0*b1 + a1*b0)[:L-s].

    The low-low block is one exact full product and the two cross terms recurse
    only to the shorter requested prefix.  The implementation carries source
    ranges rather than recursively slicing high blocks, lowering temporary
    Python-object memory while preserving exact integer arithmetic.
    """
    a=_as_list(a); b=_as_list(b)
    if not a or not b or int(L) <= 0:
        return []
    full=len(a)+len(b)-1
    L=min(int(L),full)
    if beta is None:
        beta=0.694
    return _convolution_short_mulders_range(a,0,len(a),b,0,len(b),L,
                                             beta=float(beta),basecase=int(basecase))


def _max_coeff_bits_prefix(a, b, limit):
    """Maximum bit width among coefficients relevant to a low prefix."""
    limit=max(0,int(limit)); m=0
    for i in range(min(len(a),limit)):
        m=max(m,abs(a[i]).bit_length())
    for i in range(min(len(b),limit)):
        m=max(m,abs(b[i]).bit_length())
    return m


def _max_coeff_bits_suffix(a, b, limit):
    """Maximum bit width among coefficients relevant to a high suffix."""
    limit=max(0,int(limit)); m=0
    for i in range(1,min(len(a),limit)+1):
        m=max(m,abs(a[-i]).bit_length())
    for i in range(1,min(len(b),limit)+1):
        m=max(m,abs(b[-i]).bit_length())
    return m


def _low_prefix_inputs(a, b, limit):
    """Materialize only source coefficients capable of affecting ``[:limit]``."""
    limit=max(0,int(limit))
    aa=a if len(a)<=limit else a[:limit]
    bb=b if len(b)<=limit else b[:limit]
    return aa,bb


def _reversed_suffix_inputs(a, b, limit):
    """Reverse only source suffixes capable of affecting a high window."""
    limit=max(0,int(limit))
    na=min(len(a),limit); nb=min(len(b),limit)
    la=len(a); lb=len(b)
    return ([a[la-1-i] for i in range(na)],
            [b[lb-1-i] for i in range(nb)])


def _call_convolution_method(a,b,method,truncate):
    if method=='schoolbook': return convolution_schoolbook(a,b,truncate=truncate)
    if method=='karatsuba': return convolution_karatsuba(a,b,truncate=truncate)
    if method=='toom3': return convolution_toom3(a,b,truncate=truncate)
    if method=='kronecker': return convolution_kronecker(a,b,truncate=truncate)
    if method=='ntt': return convolution_ntt(a,b,truncate=truncate)
    raise ValueError('unknown convolution method')


_AUTO_UNSET=object()

def _auto_truncated_low(a,b,t,*,bits=None,beta=_AUTO_UNSET):
    """Exact low product with one relevant-geometry dispatch decision.

    Mulders-short keeps its range-based zero-copy path.  When that gate
    declines, coefficients at indices >= ``t`` are mathematically irrelevant
    and are removed *before* method selection, packing, or recursive full
    multiplication.  This is a scheduling/memory optimization only.
    """
    full=len(a)+len(b)-1
    t=min(max(0,int(t)),full)
    if t<=0:return []
    cb=_max_coeff_bits_prefix(a,b,t) if bits is None else max(0,int(bits))
    if beta is _AUTO_UNSET:
        beta=_short_product_beta(cb,t) if t <= (full+1)//2 else None
    if beta is not None:
        return convolution_short_mulders(a,b,t,beta=beta)
    aa,bb=_low_prefix_inputs(a,b,t)
    method=_convolution_method_from_bits(len(aa),len(bb),cb)
    return _call_convolution_method(aa,bb,method,t)


def convolution_exact(a,b,*,method='auto',truncate=None):
    """Exact integer convolution with certified automatic algorithm dispatch."""
    a=_as_list(a); b=_as_list(b)
    if not a or not b:return []
    full=len(a)+len(b)-1
    if method=='auto':
        if truncate is not None and int(truncate) < full:
            return _auto_truncated_low(a,b,truncate)
        cb=_max_coeff_bits(a,b)
        method=_convolution_method_from_bits(len(a),len(b),cb)
    if method=='short':
        t=full if truncate is None else int(truncate)
        return convolution_short_mulders(a,b,t)
    return _call_convolution_method(a,b,method,truncate)




def convolution_window_schoolbook(a, b, nlo, nhi):
    """Exact coefficient window ``[nlo, nhi)`` of the integer convolution.

    This avoids materializing coefficients that cannot contribute to the
    requested window.  It is the basecase used by the middle-product layer.
    """
    a=_as_list(a); b=_as_list(b)
    if not a or not b:
        return []
    L=len(a)+len(b)-1
    nlo=int(nlo); nhi=int(nhi)
    if nlo < 0 or nhi < nlo or nhi > L:
        raise ValueError('invalid convolution window')
    out=[0]*(nhi-nlo)
    if not out:
        return out
    nb=len(b)
    for i,x in enumerate(a):
        # nlo <= i+j < nhi
        j0=max(0,nlo-i)
        j1=min(nb,nhi-i)
        for j in range(j0,j1):
            out[i+j-nlo]+=x*b[j]
    return out


def convolution_middle_hqz(y, z, *, threshold=16):
    """Exact HQZ Karatsuba middle product over Python integers.

    For ``len(y) == n`` and ``len(z) == 2*n-1``, return exactly
    ``conv(y,z)[n-1:2*n-1]``.  The Hanrot-Quercia-Zimmermann recursion
    uses the same Karatsuba multiplication count as one full ``n x n``
    product while forming only the middle ``n`` coefficients.

    ``threshold`` is a deterministic schoolbook base-case cutoff.  No
    floating arithmetic is used.
    """
    y=_as_list(y); z=_as_list(z)
    n=len(y)
    if n < 1 or len(z) != 2*n-1:
        raise ValueError('HQZ middle product requires lengths n and 2*n-1')
    threshold=max(1,int(threshold))
    if n <= threshold:
        return convolution_window_schoolbook(y,z,n-1,2*n-1)

    n0=n//2
    n1=n-n0

    # alpha, beta have size n1. gamma has size n0.  These slices are the
    # odd-size generalization in HQZ, Theorem 2.
    za=[z[i]+z[n1+i] for i in range(2*n1-1)]
    alpha=convolution_middle_hqz(y[n0:],za,threshold=threshold)
    del za

    zb=z[n1:3*n1-1]
    if n0 == n1:
        yb=[y[n1+i]-y[i] for i in range(n0)]
    else:
        yb=[y[n0]]+[y[n1+i]-y[i] for i in range(n0)]
    beta=convolution_middle_hqz(yb,zb,threshold=threshold)
    del yb, zb

    zg=[z[n1+i]+z[2*n1+i] for i in range(2*n0-1)]
    gamma=convolution_middle_hqz(y[:n0],zg,threshold=threshold)
    del zg

    return ([alpha[i]-beta[i] for i in range(n1)] +
            [gamma[i]+beta[i] for i in range(n0)])


def _direct_clipped_window_profitable(na, nb, w):
    """Conservative geometry gate for exact direct interior clipping.

    The direct coefficient-window kernel costs only the requested convolution
    columns and allocates only the returned vector.  It is substantially faster
    than forming a prefix/suffix in narrow interior regions.  The thresholds are
    deliberately length-only so dispatch itself does not scan coefficient bit
    widths or allocate temporaries.  They were chosen from same-host square and
    rectangular sweeps against the frozen 0.26 dispatcher.
    """
    na=int(na); nb=int(nb); w=int(w)
    if na <= 0 or nb <= 0 or w <= 0:
        return False
    mn=min(na,nb); mx=max(na,nb)
    # Strongly rectangular products profit from direct clipping over a much
    # broader interior window because side-prefix reduction scales with mx.
    if mx >= 2*mn:
        return w <= max(8,mn//4)
    # Near-square products use conservative size-dependent gates.
    if mn <= 256:
        return w <= max(8,mn//4)
    if mn <= 1024:
        return w <= max(8,mn//8)
    return w <= max(8,mn//16)


def convolution_range_exact(a, b, nlo, nhi, *, method='auto'):
    """Exact coefficient window of an integer convolution.

    The result is ``conv(a,b)[nlo:nhi]``.  Windows touching the low end use a
    truncated low product.  Windows touching the high end are reduced by the
    reversal identity

        conv(a,b)[k] = conv(reverse(a), reverse(b))[L-1-k],

    so the upper half needed by Newton iterations costs one product at the
    *window* scale instead of one product at the doubled series length.

    Interior windows choose the cheaper low- or high-side reduction, with a
    direct window basecase for very small windows.
    """
    a=_as_list(a); b=_as_list(b)
    if not a or not b:
        return []
    L=len(a)+len(b)-1
    nlo=int(nlo); nhi=int(nhi)
    if nlo < 0 or nhi < nlo or nhi > L:
        raise ValueError('invalid convolution window')
    w=nhi-nlo
    if w==0:
        return []
    # Tiny windows are cheaper without recursive setup and avoid producing
    # irrelevant coefficients entirely.  For true interior windows, extend
    # this idea to a conservative clipped-classical region: compute only the
    # requested coefficient columns instead of forming a much larger prefix or
    # reversed suffix.  This path uses exact Python integer multiplication and
    # returns bit-identical coefficients.
    if w <= 12 and min(len(a),len(b)) <= 96:
        return convolution_window_schoolbook(a,b,nlo,nhi)
    if nlo > 0 and nhi < L and _direct_clipped_window_profitable(len(a),len(b),w):
        return convolution_window_schoolbook(a,b,nlo,nhi)
    if nlo==0:
        return convolution_exact(a,b,method=method,truncate=nhi)
    high_cost=L-nlo
    if nhi==L:
        # Preserve the established range-based Mulders route whenever it is
        # active.  Otherwise reverse only the suffix that can contribute.
        if method=='auto':
            cb=_max_coeff_bits_suffix(a,b,high_cost)
            beta=_short_product_beta(cb,high_cost) if high_cost <= (L+1)//2 else None
            if beta is None:
                ar,br=_reversed_suffix_inputs(a,b,high_cost)
            else:
                ar,br=a[::-1],b[::-1]
            d=_auto_truncated_low(ar,br,high_cost,bits=cb,beta=beta)
        else:
            d=convolution_exact(a[::-1],b[::-1],method=method,truncate=high_cost)
        d.reverse()
        return d
    low_cost=nhi
    if high_cost < low_cost:
        if method=='auto':
            cb=_max_coeff_bits_suffix(a,b,high_cost)
            beta=_short_product_beta(cb,high_cost) if high_cost <= (L+1)//2 else None
            if beta is None:
                ar,br=_reversed_suffix_inputs(a,b,high_cost)
            else:
                ar,br=a[::-1],b[::-1]
            d=_auto_truncated_low(ar,br,high_cost,bits=cb,beta=beta)
        else:
            d=convolution_exact(a[::-1],b[::-1],method=method,truncate=high_cost)
        d.reverse()  # coefficients nlo .. L-1
        return d[:w]
    c=convolution_exact(a,b,method=method,truncate=nhi)
    return c[nlo:nhi]


def convolution_middle_exact(a, b, nlo, nhi, *, method='auto'):
    """Alias for :func:`convolution_range_exact` using middle-product naming."""
    return convolution_range_exact(a,b,nlo,nhi,method=method)


def interval_convolution_center_radius(alo,ahi,blo,bhi,*,truncate=None,method='auto'):
    """Rigorous fast convolution enclosure using midpoint-radius raw integers.

    Inputs are fixed-grid endpoint integers.  The returned bounds live at
    denominator ``4*S**2`` where ``S`` is the caller's fixed-grid scale.
    This permits asymptotically fast convolution while preserving a rigorous
    enclosure.  It can be wider than the exact pairwise rectangular hull.
    """
    ca=[l+h for l,h in zip(alo,ahi)]; ra=[h-l for l,h in zip(alo,ahi)]
    cb=[l+h for l,h in zip(blo,bhi)]; rb=[h-l for l,h in zip(blo,bhi)]
    c=convolution_exact(ca,cb,method=method,truncate=truncate)
    # Exact distributive fusion of the three radius convolutions:
    #   |ca|*rb + ra*|cb| + ra*rb
    # = (|ca|+ra)*rb + ra*|cb|.
    # This removes one exact convolution with no enclosure change.
    rad=convolution_exact([abs(x)+r for x,r in zip(ca,ra)],rb,method=method,truncate=truncate)
    tmp=convolution_exact(ra,[abs(x) for x in cb],method=method,truncate=truncate)
    for i in range(len(rad)):
        rad[i]+=tmp[i]
    L=len(c)
    return [c[i]-rad[i] for i in range(L)],[c[i]+rad[i] for i in range(L)]


def complex_interval_convolution_center_radius(
    arlo,arhi,ailo,aihi, brlo,brhi,bilo,bihi, *, truncate=None, method='auto'
):
    """Rigorous rectangular complex convolution at denominator ``4*S**2``."""
    acr=[l+h for l,h in zip(arlo,arhi)]; arr=[h-l for l,h in zip(arlo,arhi)]
    aci=[l+h for l,h in zip(ailo,aihi)]; air=[h-l for l,h in zip(ailo,aihi)]
    bcr=[l+h for l,h in zip(brlo,brhi)]; brr=[h-l for l,h in zip(brlo,brhi)]
    bci=[l+h for l,h in zip(bilo,bihi)]; bir=[h-l for l,h in zip(bilo,bihi)]
    conv=lambda x,y: convolution_exact(x,y,method=method,truncate=truncate)
    p=conv(acr,bcr); q=conv(aci,bci)
    s=conv([x+y for x,y in zip(acr,aci)],[x+y for x,y in zip(bcr,bci)])
    rc=[p[i]-q[i] for i in range(len(p))]
    ic=[s[i]-p[i]-q[i] for i in range(len(p))]
    # Fuse each three-term real radius group by distributivity.  The two
    # complex radii therefore need eight exact convolutions instead of twelve.
    rr=conv([abs(x)+r for x,r in zip(acr,arr)],brr)
    tmp=conv(arr,[abs(x) for x in bcr])
    for i in range(len(rr)): rr[i]+=tmp[i]
    tmp=conv([abs(x)+r for x,r in zip(aci,air)],bir)
    for i in range(len(rr)): rr[i]+=tmp[i]
    tmp=conv(air,[abs(x) for x in bci])
    for i in range(len(rr)): rr[i]+=tmp[i]
    ir=conv([abs(x)+r for x,r in zip(acr,arr)],bir)
    tmp=conv(arr,[abs(x) for x in bci])
    for i in range(len(ir)): ir[i]+=tmp[i]
    tmp=conv([abs(x)+r for x,r in zip(aci,air)],brr)
    for i in range(len(ir)): ir[i]+=tmp[i]
    tmp=conv(air,[abs(x) for x in bcr])
    for i in range(len(ir)): ir[i]+=tmp[i]
    return ([rc[i]-rr[i] for i in range(len(p))],[rc[i]+rr[i] for i in range(len(p))],
            [ic[i]-ir[i] for i in range(len(p))],[ic[i]+ir[i] for i in range(len(p))])




def interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi,*,method='auto'):
    """Rigorous midpoint-radius enclosure for a coefficient window.

    Returned integer bounds use denominator ``4*S**2`` exactly as
    :func:`interval_convolution_center_radius`, but only the requested product
    coefficients are formed.
    """
    ca=[l+h for l,h in zip(alo,ahi)]; ra=[h-l for l,h in zip(alo,ahi)]
    cb=[l+h for l,h in zip(blo,bhi)]; rb=[h-l for l,h in zip(blo,bhi)]
    conv=lambda x,y: convolution_range_exact(x,y,nlo,nhi,method=method)
    c=conv(ca,cb)
    rad=conv([abs(x)+r for x,r in zip(ca,ra)],rb)
    tmp=conv(ra,[abs(x) for x in cb])
    for i in range(len(rad)):
        rad[i]+=tmp[i]
    return [c[i]-rad[i] for i in range(len(c))],[c[i]+rad[i] for i in range(len(c))]


def interval_convolution_center_radius_middle(
    slo, shi, llo, lhi, *, threshold=16
):
    """Rigorous midpoint-radius HQZ middle-product enclosure.

    The first endpoint pair has length ``n`` and the second has length
    ``2*n-1``.  Returned integer bounds correspond to the middle ``n``
    coefficients and use denominator ``4*S**2``, exactly as the existing
    midpoint-radius convolution helpers.
    """
    slo=_as_list(slo); shi=_as_list(shi); llo=_as_list(llo); lhi=_as_list(lhi)
    n=len(slo)
    if len(shi)!=n or len(llo)!=2*n-1 or len(lhi)!=2*n-1:
        raise ValueError('middle interval convolution requires n and 2*n-1 endpoint arrays')
    cs=[l+h for l,h in zip(slo,shi)]; rs=[h-l for l,h in zip(slo,shi)]
    cl=[l+h for l,h in zip(llo,lhi)]; rl=[h-l for l,h in zip(llo,lhi)]
    conv=lambda x,y: convolution_middle_hqz(x,y,threshold=threshold)
    c=conv(cs,cl)
    rad=conv([abs(x)+r for x,r in zip(cs,rs)],rl)
    tmp=conv(rs,[abs(x) for x in cl])
    for i in range(n):
        rad[i]+=tmp[i]
    return [c[i]-rad[i] for i in range(n)],[c[i]+rad[i] for i in range(n)]


def interval_square_center_radius_range(alo, ahi, nlo, nhi, *, method='auto'):
    """Rigorous midpoint-radius window enclosure for a real interval square.

    This is algebraically identical to calling
    :func:`interval_convolution_center_radius_range` with the same operand
    twice, but exploits the equality of the two center-radius cross terms:

        rad = 2 * conv(abs(c), r) + conv(r, r).

    One exact integer convolution is therefore removed with no change to the
    returned enclosure.  Bounds retain denominator ``4*S**2``.
    """
    alo=_as_list(alo); ahi=_as_list(ahi)
    if len(alo) != len(ahi):
        raise ValueError('square endpoint arrays must have equal length')
    c=[l+h for l,h in zip(alo,ahi)]
    r=[h-l for l,h in zip(alo,ahi)]
    conv=lambda x,y: convolution_range_exact(x,y,nlo,nhi,method=method)
    cc=conv(c,c)
    # 2*conv(|c|,r)+conv(r,r) = conv(2|c|+r,r) exactly.
    rad=conv([2*abs(x)+y for x,y in zip(c,r)],r)
    return [cc[i]-rad[i] for i in range(len(cc))],[cc[i]+rad[i] for i in range(len(cc))]


def complex_interval_convolution_center_radius_range(
    arlo,arhi,ailo,aihi, brlo,brhi,bilo,bihi, nlo,nhi, *, method='auto'
):
    """Rigorous rectangular complex convolution window at denominator 4*S**2."""
    acr=[l+h for l,h in zip(arlo,arhi)]; arr=[h-l for l,h in zip(arlo,arhi)]
    aci=[l+h for l,h in zip(ailo,aihi)]; air=[h-l for l,h in zip(ailo,aihi)]
    bcr=[l+h for l,h in zip(brlo,brhi)]; brr=[h-l for l,h in zip(brlo,brhi)]
    bci=[l+h for l,h in zip(bilo,bihi)]; bir=[h-l for l,h in zip(bilo,bihi)]
    conv=lambda x,y: convolution_range_exact(x,y,nlo,nhi,method=method)
    p=conv(acr,bcr); q=conv(aci,bci)
    s=conv([x+y for x,y in zip(acr,aci)],[x+y for x,y in zip(bcr,bci)])
    rc=[p[i]-q[i] for i in range(len(p))]
    ic=[s[i]-p[i]-q[i] for i in range(len(p))]
    # Fuse each three-term real radius group by distributivity.  The two
    # complex radii therefore need eight exact convolutions instead of twelve.
    rr=conv([abs(x)+r for x,r in zip(acr,arr)],brr)
    tmp=conv(arr,[abs(x) for x in bcr])
    for i in range(len(rr)): rr[i]+=tmp[i]
    tmp=conv([abs(x)+r for x,r in zip(aci,air)],bir)
    for i in range(len(rr)): rr[i]+=tmp[i]
    tmp=conv(air,[abs(x) for x in bci])
    for i in range(len(rr)): rr[i]+=tmp[i]
    ir=conv([abs(x)+r for x,r in zip(acr,arr)],bir)
    tmp=conv(arr,[abs(x) for x in bci])
    for i in range(len(ir)): ir[i]+=tmp[i]
    tmp=conv([abs(x)+r for x,r in zip(aci,air)],brr)
    for i in range(len(ir)): ir[i]+=tmp[i]
    tmp=conv(air,[abs(x) for x in bcr])
    for i in range(len(ir)): ir[i]+=tmp[i]
    return ([rc[i]-rr[i] for i in range(len(p))],[rc[i]+rr[i] for i in range(len(p))],
            [ic[i]-ir[i] for i in range(len(p))],[ic[i]+ir[i] for i in range(len(p))])


def certified_fft_convolution(a,b,*,truncate=None):
    """Exact certified FFT-family convolution using NTT plus CRT.

    Unlike a floating complex FFT, the transform is performed modulo several
    NTT primes and reconstructed exactly once the CRT modulus exceeds twice the
    proven coefficient bound.
    """
    return convolution_ntt(a,b,truncate=truncate)


__all__=['convolution_schoolbook','convolution_short_mulders','convolution_window_schoolbook','convolution_karatsuba','convolution_toom3','convolution_kronecker','convolution_ntt','convolution_exact','convolution_middle_hqz','convolution_range_exact','convolution_middle_exact','convolution_method','interval_convolution_center_radius','interval_convolution_center_radius_range','interval_convolution_center_radius_middle','interval_square_center_radius_range','complex_interval_convolution_center_radius','complex_interval_convolution_center_radius_range','certified_fft_convolution']
