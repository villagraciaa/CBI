"""Truncated formal power series with certified interval/complex coefficients."""
from __future__ import annotations

from dataclasses import dataclass

from .core import Interval, _new_interval, _mul_num_bounds_raw, _round_num_bounds_raw
from .complex import ComplexBall, _new_complex
from .tuning import series_threshold
from .fast_convolution import (
    convolution_exact, convolution_range_exact, convolution_middle_hqz,
    interval_convolution_center_radius, interval_convolution_center_radius_range,
    interval_convolution_center_radius_middle, interval_square_center_radius_range,
    complex_interval_convolution_center_radius, complex_interval_convolution_center_radius_range,
)


def _bits(x):
    return x.bits if isinstance(x, (Interval, ComplexBall)) else None


def _coerce(x, sample, bits):
    if isinstance(sample, ComplexBall):
        if isinstance(x, ComplexBall): return x
        if isinstance(x, complex): return ComplexBall.point(x.real, x.imag, bits)
        return ComplexBall.point(x, 0, bits)
    if isinstance(x, Interval): return x
    return Interval.point(x, bits)


def _exact_zero(x):
    if isinstance(x, ComplexBall):
        return x.real.lo == x.real.hi == 0 and x.imag.lo == x.imag.hi == 0
    return x.lo == x.hi == 0


def _contains_zero(x):
    return x.contains_zero() if isinstance(x, ComplexBall) else x.lo <= 0 <= x.hi


def _crosses_complex_branch_cut(x):
    return isinstance(x, ComplexBall) and x.real.lo <= 0 and x.imag.lo <= 0 <= x.imag.hi


def _new_series(coeffs):
    obj=object.__new__(Series)
    object.__setattr__(obj,'coeffs',tuple(coeffs))
    return obj


@dataclass(frozen=True, slots=True)
class Series:
    """Power series modulo x**n, coefficients in ascending degree order."""
    coeffs: tuple

    def __init__(self, coeffs, length=None, bits=None, complex_=False):
        vals = list(coeffs)
        if length is None:
            length = len(vals)
        if length < 1:
            raise ValueError('series length must be positive')
        inferred = next((_bits(v) for v in vals if _bits(v) is not None), None)
        bits = bits or inferred or 128
        sample = next((v for v in vals if isinstance(v, ComplexBall)), None)
        if complex_ and sample is None:
            sample = ComplexBall.point(0,0,bits)
        if sample is None:
            sample = next((v for v in vals if isinstance(v, Interval)), Interval.point(0,bits))
        z = _coerce(0, sample, bits)
        vals = vals[:length] + [0]*max(0, length-len(vals))
        out=[]
        for v in vals:
            c=_coerce(v,sample,bits)
            if c.bits != bits: raise ValueError('series precision mismatch')
            out.append(c)
        object.__setattr__(self,'coeffs',tuple(out))

    @property
    def length(self): return len(self.coeffs)
    @property
    def bits(self): return self.coeffs[0].bits
    @property
    def is_complex(self): return isinstance(self.coeffs[0], ComplexBall)
    def __len__(self): return self.length
    def __getitem__(self,i): return self.coeffs[i]
    def _zero(self): return _coerce(0,self.coeffs[0],self.bits)
    def _one(self): return _coerce(1,self.coeffs[0],self.bits)
    def _scalar(self,x): return _coerce(x,self.coeffs[0],self.bits)

    def _other(self,other):
        if isinstance(other,Series):
            if other.length!=self.length or other.bits!=self.bits or other.is_complex!=self.is_complex:
                raise ValueError('series representation mismatch')
            return other
        return Series([other],length=self.length,bits=self.bits,complex_=self.is_complex)

    def __neg__(self):
        return Series([-c for c in self.coeffs],length=self.length,bits=self.bits,complex_=self.is_complex)
    def __add__(self,other):
        q=self._other(other)
        return Series([a+b for a,b in zip(self.coeffs,q.coeffs)],length=self.length,bits=self.bits,complex_=self.is_complex)
    __radd__=__add__
    def __sub__(self,other): return self+(-self._other(other))
    def __rsub__(self,other): return self._other(other)-self

    def __mul__(self,other):
        if not isinstance(other,Series):
            c=self._scalar(other)
            return Series([a*c for a in self.coeffs],length=self.length,bits=self.bits,complex_=self.is_complex)
        q=self._other(other); L=self.length; bits=self.bits; mulnum=_mul_num_bounds_raw; roundnum=_round_num_bounds_raw
        # Exact-point asymptotic convolution.  Compute in raw integer units and
        # truncate modulo x**L before the single final outward rounding.
        if self.is_complex:
            exact_points=(all(a.real.lo==a.real.hi and a.imag.lo==a.imag.hi for a in self.coeffs) and
                          all(b.real.lo==b.real.hi and b.imag.lo==b.imag.hi for b in q.coeffs))
            if exact_points:
                ar=[a.real.lo for a in self.coeffs]; ai=[a.imag.lo for a in self.coeffs]
                br=[b.real.lo for b in q.coeffs]; bi=[b.imag.lo for b in q.coeffs]
                if all(x==0 for x in ai) and all(x==0 for x in bi):
                    rr=convolution_exact(ar,br,truncate=L); ii=[0]*len(rr)
                else:
                    rr0=convolution_exact(ar,br,truncate=L); ii0=convolution_exact(ai,bi,truncate=L)
                    ss=convolution_exact([x+y for x,y in zip(ar,ai)],[x+y for x,y in zip(br,bi)],truncate=L)
                    rr=[x-y for x,y in zip(rr0,ii0)]
                    ii=[ss[k]-rr0[k]-ii0[k] for k in range(len(rr))]
                out=[]
                for rn,in_ in zip(rr,ii):
                    rl,rh=roundnum(rn,rn,bits); il,ih=roundnum(in_,in_,bits)
                    out.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
                if len(out)<L:
                    z=_new_complex(_new_interval(0,0,bits),_new_interval(0,0,bits)); out += [z]*(L-len(out))
                return _new_series(out[:L])
        else:
            if all(a.lo==a.hi for a in self.coeffs) and all(b.lo==b.hi for b in q.coeffs):
                nums=convolution_exact([a.lo for a in self.coeffs],[b.lo for b in q.coeffs],truncate=L)
                out=[_new_interval(*roundnum(x,x,bits),bits) for x in nums]
                if len(out)<L: out += [_new_interval(0,0,bits)]*(L-len(out))
                return _new_series(out[:L])
        if L >= 64:
            den=4*(1<<bits); cdiv=lambda x: -((-x)//den)
            if self.is_complex:
                narrow=(all((a.real.hi-a.real.lo)<=4 and (a.imag.hi-a.imag.lo)<=4 for a in self.coeffs) and
                        all((b.real.hi-b.real.lo)<=4 and (b.imag.hi-b.imag.lo)<=4 for b in q.coeffs))
                if narrow:
                    rlo,rhi,ilo,ihi=complex_interval_convolution_center_radius(
                        [a.real.lo for a in self.coeffs],[a.real.hi for a in self.coeffs],
                        [a.imag.lo for a in self.coeffs],[a.imag.hi for a in self.coeffs],
                        [b.real.lo for b in q.coeffs],[b.real.hi for b in q.coeffs],
                        [b.imag.lo for b in q.coeffs],[b.imag.hi for b in q.coeffs],truncate=L)
                    out=[_new_complex(_new_interval(rlo[k]//den,cdiv(rhi[k]),bits),
                                      _new_interval(ilo[k]//den,cdiv(ihi[k]),bits)) for k in range(len(rlo))]
                    if len(out)<L:
                        z=_new_complex(_new_interval(0,0,bits),_new_interval(0,0,bits)); out += [z]*(L-len(out))
                    return _new_series(out[:L])
            else:
                narrow=(all((a.hi-a.lo)<=4 for a in self.coeffs) and all((b.hi-b.lo)<=4 for b in q.coeffs))
                if narrow:
                    lo,hi=interval_convolution_center_radius([a.lo for a in self.coeffs],[a.hi for a in self.coeffs],
                                                              [b.lo for b in q.coeffs],[b.hi for b in q.coeffs],truncate=L)
                    out=[_new_interval(lo[k]//den,cdiv(hi[k]),bits) for k in range(len(lo))]
                    if len(out)<L: out += [_new_interval(0,0,bits)]*(L-len(out))
                    return _new_series(out[:L])
        if self.is_complex:
            real_only=(all(a.imag.lo==0 and a.imag.hi==0 for a in self.coeffs) and
                       all(b.imag.lo==0 and b.imag.hi==0 for b in q.coeffs))
            if real_only:
                lo=[0]*L; hi=[0]*L
                A=tuple((a.real.lo,a.real.hi) for a in self.coeffs); B=tuple((b.real.lo,b.real.hi) for b in q.coeffs)
                for i,a in enumerate(A):
                    upto=L-i
                    for j,b in enumerate(B[:upto]):
                        pl,ph=mulnum(a[0],a[1],b[0],b[1]); k=i+j
                        lo[k]+=pl; hi[k]+=ph
                zi=_new_interval(0,0,bits); out=[]
                for k in range(L):
                    l,h=roundnum(lo[k],hi[k],bits); out.append(_new_complex(_new_interval(l,h,bits),zi))
                return _new_series(out)
            rlo=[0]*L; rhi=[0]*L; ilo=[0]*L; ihi=[0]*L
            A=tuple((a.real.lo,a.real.hi,a.imag.lo,a.imag.hi) for a in self.coeffs)
            B=tuple((b.real.lo,b.real.hi,b.imag.lo,b.imag.hi) for b in q.coeffs)
            for i,a in enumerate(A):
                arl,arh,ail,aih=a; upto=L-i
                for j,b in enumerate(B[:upto]):
                    brl,brh,bil,bih=b; k=i+j
                    p1l,p1h=mulnum(arl,arh,brl,brh); p2l,p2h=mulnum(ail,aih,bil,bih)
                    p3l,p3h=mulnum(arl,arh,bil,bih); p4l,p4h=mulnum(ail,aih,brl,brh)
                    rlo[k]+=p1l-p2h; rhi[k]+=p1h-p2l; ilo[k]+=p3l+p4l; ihi[k]+=p3h+p4h
            out=[]
            for k in range(L):
                rl,rh=roundnum(rlo[k],rhi[k],bits); il,ih=roundnum(ilo[k],ihi[k],bits)
                out.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
            return _new_series(out)
        lo=[0]*L; hi=[0]*L; A=tuple((a.lo,a.hi) for a in self.coeffs); B=tuple((b.lo,b.hi) for b in q.coeffs)
        for i,a in enumerate(A):
            upto=L-i
            for j,b in enumerate(B[:upto]):
                pl,ph=mulnum(a[0],a[1],b[0],b[1]); k=i+j; lo[k]+=pl; hi[k]+=ph
        out=[]
        for k in range(L):
            l,h=roundnum(lo[k],hi[k],bits); out.append(_new_interval(l,h,bits))
        return _new_series(out)

    __rmul__=__mul__

    def _resize(self, length):
        """Internal prefix/zero-extension without public revalidation."""
        if length < 1:
            raise ValueError('series length must be positive')
        if length <= self.length:
            return _new_series(self.coeffs[:length])
        z=self._zero()
        return _new_series(self.coeffs + (z,)*(length-self.length))

    def truncate(self, length):
        """Return this formal series modulo ``x**length``."""
        return self._resize(length)

    def _mul_window_coeffs(self, other, nlo, nhi):
        """Return certified coefficients ``[nlo, nhi)`` of ``self*other``.

        This is the middle-product kernel used by relaxed Newton iterations.
        Exact-point and narrow midpoint-radius operands use asymptotically fast
        integer convolution windows.  Broad interval operands use a direct
        window hull and therefore never compute coefficients outside the
        requested range.
        """
        if not isinstance(other, Series):
            raise TypeError('window product requires Series operands')
        if self.bits != other.bits or self.is_complex != other.is_complex:
            raise ValueError('series representation mismatch')
        nlo=int(nlo); nhi=int(nhi)
        if nlo < 0 or nhi < nlo:
            raise ValueError('invalid product window')
        w=nhi-nlo
        if w==0:
            return []
        bits=self.bits; z=self._zero()
        # Strip exact trailing zeros. Newton iterates deliberately pad their
        # known prefix with zeros, and keeping those zeros in the convolution
        # size defeats the purpose of a middle product.
        A=list(self.coeffs); B=list(other.coeffs)
        while A and _exact_zero(A[-1]): A.pop()
        while B and _exact_zero(B[-1]): B.pop()
        if not A or not B:
            return [z]*w
        full=len(A)+len(B)-1
        lo=max(0,nlo); hi=min(nhi,full)
        if lo>=hi:
            return [z]*w
        pre=lo-nlo
        post=nhi-hi
        roundnum=_round_num_bounds_raw; mulnum=_mul_num_bounds_raw
        core=[]
        if self.is_complex:
            exact_points=(all(a.real.lo==a.real.hi and a.imag.lo==a.imag.hi for a in A) and
                          all(b.real.lo==b.real.hi and b.imag.lo==b.imag.hi for b in B))
            if exact_points:
                ar=[a.real.lo for a in A]; ai=[a.imag.lo for a in A]
                br=[b.real.lo for b in B]; bi=[b.imag.lo for b in B]
                del A,B
                if all(x==0 for x in ai) and all(x==0 for x in bi):
                    rr=convolution_range_exact(ar,br,lo,hi); ii=[0]*len(rr)
                else:
                    rr0=convolution_range_exact(ar,br,lo,hi)
                    ii0=convolution_range_exact(ai,bi,lo,hi)
                    ss=convolution_range_exact([x+y for x,y in zip(ar,ai)],
                                               [x+y for x,y in zip(br,bi)],lo,hi)
                    rr=[x-y for x,y in zip(rr0,ii0)]
                    ii=[ss[k]-rr0[k]-ii0[k] for k in range(len(rr0))]
                for rn,in_ in zip(rr,ii):
                    rl,rh=roundnum(rn,rn,bits); il,ih=roundnum(in_,in_,bits)
                    core.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
            else:
                # Midpoint-radius is particularly effective for Newton balls,
                # which normally have narrow ulp-scale radii. Keep a generous
                # but finite gate so very broad boxes retain the tighter direct
                # rectangular hull below.
                maxw=max([a.real.hi-a.real.lo for a in A]+[a.imag.hi-a.imag.lo for a in A]+
                         [b.real.hi-b.real.lo for b in B]+[b.imag.hi-b.imag.lo for b in B])
                if maxw <= 256 and (hi-lo)>=8:
                    arlo=[a.real.lo for a in A]; arhi=[a.real.hi for a in A]
                    ailo=[a.imag.lo for a in A]; aihi=[a.imag.hi for a in A]
                    brlo=[b.real.lo for b in B]; brhi=[b.real.hi for b in B]
                    bilo=[b.imag.lo for b in B]; bihi=[b.imag.hi for b in B]
                    del A,B
                    rlo,rhi,ilo,ihi=complex_interval_convolution_center_radius_range(
                        arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi,lo,hi)
                    den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
                    core=[_new_complex(_new_interval(rlo[k]//den,cdiv(rhi[k]),bits),
                                       _new_interval(ilo[k]//den,cdiv(ihi[k]),bits)) for k in range(len(rlo))]
                else:
                    for k in range(lo,hi):
                        rlo_n=rhi_n=ilo_n=ihi_n=0
                        i0=max(0,k-(len(B)-1)); i1=min(len(A)-1,k)
                        for i in range(i0,i1+1):
                            a=A[i]; b=B[k-i]
                            arl,arh,ail,aih=a.real.lo,a.real.hi,a.imag.lo,a.imag.hi
                            brl,brh,bil,bih=b.real.lo,b.real.hi,b.imag.lo,b.imag.hi
                            p1l,p1h=mulnum(arl,arh,brl,brh); p2l,p2h=mulnum(ail,aih,bil,bih)
                            p3l,p3h=mulnum(arl,arh,bil,bih); p4l,p4h=mulnum(ail,aih,brl,brh)
                            rlo_n+=p1l-p2h; rhi_n+=p1h-p2l
                            ilo_n+=p3l+p4l; ihi_n+=p3h+p4h
                        rl,rh=roundnum(rlo_n,rhi_n,bits); il,ih=roundnum(ilo_n,ihi_n,bits)
                        core.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
        else:
            exact_points=all(a.lo==a.hi for a in A) and all(b.lo==b.hi for b in B)
            if exact_points:
                aa=[a.lo for a in A]; bb=[b.lo for b in B]
                del A,B
                nums=convolution_range_exact(aa,bb,lo,hi)
                core=[_new_interval(*roundnum(x,x,bits),bits) for x in nums]
            else:
                maxw=max([a.hi-a.lo for a in A]+[b.hi-b.lo for b in B])
                if maxw <= 256 and (hi-lo)>=8:
                    alo=[a.lo for a in A]; ahi=[a.hi for a in A]
                    same=self is other
                    if same:
                        del A,B
                        rlo,rhi=interval_square_center_radius_range(alo,ahi,lo,hi)
                    else:
                        blo=[b.lo for b in B]; bhi=[b.hi for b in B]
                        del A,B
                        rlo,rhi=interval_convolution_center_radius_range(
                            alo,ahi,blo,bhi,lo,hi)
                    den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
                    core=[_new_interval(rlo[k]//den,cdiv(rhi[k]),bits) for k in range(len(rlo))]
                else:
                    for k in range(lo,hi):
                        lo_n=hi_n=0
                        i0=max(0,k-(len(B)-1)); i1=min(len(A)-1,k)
                        for i in range(i0,i1+1):
                            a=A[i]; b=B[k-i]
                            pl,ph=mulnum(a.lo,a.hi,b.lo,b.hi); lo_n+=pl; hi_n+=ph
                        l,h=roundnum(lo_n,hi_n,bits); core.append(_new_interval(l,h,bits))
        return [z]*pre + core + [z]*post

    def _mul_hqz_middle_coeffs(self, long_other):
        """Certified HQZ middle product for the exact Newton geometry.

        ``self`` has ``n`` coefficients and ``long_other`` has ``2*n-1``.
        The result is the middle ``n`` coefficients.  Real exact-point and
        narrow interval operands use the integer HQZ kernel.  All unsupported
        cases fall back to the frozen 0.20 window implementation.
        """
        if not isinstance(long_other, Series):
            raise TypeError('HQZ middle product requires Series operands')
        if self.bits != long_other.bits or self.is_complex != long_other.is_complex:
            raise ValueError('series representation mismatch')
        n=len(self.coeffs)
        if n < 1 or len(long_other.coeffs) != 2*n-1:
            raise ValueError('HQZ middle product requires lengths n and 2*n-1')
        if self.is_complex:
            return self._mul_window_coeffs(long_other,n-1,2*n-1)

        A=list(self.coeffs); B=list(long_other.coeffs)
        bits=self.bits; roundnum=_round_num_bounds_raw
        exact_points=(all(a.lo==a.hi for a in A) and all(b.lo==b.hi for b in B))
        if exact_points:
            aa=[a.lo for a in A]; bb=[b.lo for b in B]
            del A,B
            nums=convolution_middle_hqz(aa,bb)
            return [_new_interval(*roundnum(x,x,bits),bits) for x in nums]

        # This kernel is used only for the structured Newton residual.
        # Midpoint-radius is rigorous for arbitrary widths, and here the single
        # combined residual product is also slightly tighter than summing two
        # separately rounded half-product enclosures.
        if n >= 8:
            alo=[a.lo for a in A]; ahi=[a.hi for a in A]
            blo=[b.lo for b in B]; bhi=[b.hi for b in B]
            del A,B
            rlo,rhi=interval_convolution_center_radius_middle(
                alo,ahi,blo,bhi)
            den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
            return [_new_interval(rlo[k]//den,cdiv(rhi[k]),bits) for k in range(n)]

        return self._mul_window_coeffs(long_other,n-1,2*n-1)

    def middle_product(self, other, nlo, nhi):
        """Return ``(self*other)[nlo:nhi]`` shifted to start at degree zero."""
        if not isinstance(other,Series):
            other=Series([other],length=1,bits=self.bits,complex_=self.is_complex)
        return _new_series(self._mul_window_coeffs(other,nlo,nhi))

    def _mul_window_split(self, other, nlo, nhi, split):
        """Window product assembled from low/high operand blocks.

        This is useful in Newton doubling where ``nlo`` is at the known/unknown
        boundary.  Each contributing block product is computed at the smaller
        block scale, so no doubled-length convolution is performed merely to
        discard its known half.
        """
        if self.bits!=other.bits or self.is_complex!=other.is_complex:
            raise ValueError('series representation mismatch')
        split=int(split); nlo=int(nlo); nhi=int(nhi)
        if split<0 or nlo<0 or nhi<nlo: raise ValueError('invalid split/window')
        out=[self._zero() for _ in range(nhi-nlo)]
        Achunks=((0,_new_series(self.coeffs[:split])),
                 (split,_new_series(self.coeffs[split:])))
        Bchunks=((0,_new_series(other.coeffs[:split])),
                 (split,_new_series(other.coeffs[split:])))
        for sa,A in Achunks:
            if not A.coeffs: continue
            for sb,B in Bchunks:
                if not B.coeffs: continue
                shift=sa+sb
                plen=len(A.coeffs)+len(B.coeffs)-1
                lo=max(nlo,shift); hi=min(nhi,shift+plen)
                if lo>=hi: continue
                part=A._mul_window_coeffs(B,lo-shift,hi-shift)
                off=lo-nlo
                for j,x in enumerate(part): out[off+j]=out[off+j]+x
        return out

    def _inverse_recurrence(self, length):
        a0=self.coeffs[0]
        if _contains_zero(a0):
            raise ZeroDivisionError('series constant coefficient contains zero')
        b=[self._zero() for _ in range(length)]
        b[0]=self._one()/a0
        for n in range(1,length):
            s=self._zero()
            for k in range(1,n+1):
                s=s+self.coeffs[k]*b[n-k]
            b[n]=-(b[0]*s)
        return _new_series(b)

    def inverse(self, method='auto'):
        """Certified reciprocal modulo ``x**length``.

        The production Newton path is *relaxed*: at each doubling step it forms
        only the unknown half of ``A*Q-1`` and only the low product needed for
        the correction.  This is the middle-product structure used by mature
        fast series implementations and avoids doubled-length products whose
        low half is already known exactly.

        ``method='recurrence'`` preserves the historical O(n**2) reference
        algorithm for independent regression.
        """
        if method not in ('auto','newton','recurrence'):
            raise ValueError('unknown inverse method')
        L=self.length
        if method=='recurrence' or (method=='auto' and L<=series_threshold('inverse',24)):
            return self._inverse_recurrence(L)
        seed=min(8,L)
        q=self._inverse_recurrence(seed)
        m=seed
        while m<L:
            m2=min(2*m,L); t=m2-m
            # E = A*Q - 1 has E[0:m] == 0 exactly.  With Q having only the
            # known low m coefficients, E[m:m2] is the upper half of A0*Q
            # plus the low half of A1*Q.
            if (not self.is_complex) and m2 == 2*m and m >= 8:
                # Shift A by one coefficient.  HQZ(q, A[1:2m]) returns
                # conv(q,A[1:2m])[m-1:2m-1] = (A*q)[m:2m].
                # The missing A[0]*q[k] terms vanish here because q[k]=0
                # for k >= m.  Thus one n-by-(2n-1) middle product replaces
                # the two half-products of the frozen 0.20 implementation.
                atail=_new_series(self.coeffs[1:2*m])
                e=q._mul_hqz_middle_coeffs(atail)
            else:
                A0=_new_series(self.coeffs[:m])
                A1=_new_series(self.coeffs[m:m2])
                e0=A0._mul_window_coeffs(q,m,m+t)
                e1=A1._mul_window_coeffs(q,0,t)
                e=[e0[i]+e1[i] for i in range(t)]
            # Q_new = Q - Q*E. Since E starts at x**m, only a low t-term
            # product is needed for the new half.
            qhead=_new_series(q.coeffs[:t])
            es=_new_series(e)
            corr=qhead._mul_window_coeffs(es,0,t)
            q=_new_series(q.coeffs + tuple(-x for x in corr))
            m=m2
        return q

    def _divide_recurrence(self, denominator, length):
        """Reference quotient recurrence through ``length`` coefficients."""
        a0=denominator.coeffs[0]
        if _contains_zero(a0):
            raise ZeroDivisionError('series constant coefficient contains zero')
        q=[]
        for n in range(length):
            s=self._zero()
            for k in range(1,n+1):
                s=s+denominator.coeffs[k]*q[n-k]
            q.append((self.coeffs[n]-s)/a0)
        return _new_series(q)

    def _divide_relaxed(self, denominator):
        """Certified relaxed quotient by high-residual correction.

        If ``Q`` is known through degree ``m-1``, form only
        ``R=(B-A*Q)[m:m2]`` and solve the shifted correction with the old
        reciprocal prefix.  A quotient of total length ``L`` needs at most
        ``ceil(L/2)`` reciprocal coefficients, so no full-length inverse is
        constructed merely for the final quotient multiplication.
        """
        L=self.length
        a0=denominator.coeffs[0]
        if _contains_zero(a0):
            raise ZeroDivisionError('series constant coefficient contains zero')
        seed=min(8,L)
        q=self._divide_recurrence(denominator,seed)
        if L<=seed:
            return q
        need_inv=(L+1)//2
        aden=_new_series(denominator.coeffs[:need_inv])
        inv=aden.inverse(method='newton' if need_inv>8 else 'recurrence')
        m=seed
        while m<L:
            m2=min(2*m,L); t=m2-m
            if (not self.is_complex) and m2==2*m and m>=8:
                atail=_new_series(denominator.coeffs[1:2*m])
                aq_hi=q._mul_hqz_middle_coeffs(atail)
            else:
                A0=_new_series(denominator.coeffs[:m])
                A1=_new_series(denominator.coeffs[m:m2])
                e0=A0._mul_window_coeffs(q,m,m+t)
                e1=A1._mul_window_coeffs(q,0,t)
                aq_hi=[e0[i]+e1[i] for i in range(t)]
            residual=[self.coeffs[m+j]-aq_hi[j] for j in range(t)]
            delta=_new_series(inv.coeffs[:t])._mul_window_coeffs(_new_series(residual),0,t)
            q=_new_series(q.coeffs+tuple(delta))
            m=m2
        return q

    def _division_relaxed_gate(self, denominator):
        """Conservative enclosure-quality gate for relaxed quotient routing."""
        n=self.length
        if self.is_complex or n < series_threshold('division',256):
            return False
        a0=denominator.coeffs[0]
        if a0.lo <= 0 <= a0.hi:
            return False
        a0min=min(abs(a0.lo),abs(a0.hi))
        if a0min == 0:
            return False
        amag=max((max(abs(x.lo),abs(x.hi)) for x in denominator.coeffs[1:]),default=0)
        if amag == 0:
            return False
        bmag=max((max(abs(x.lo),abs(x.hi)) for x in self.coeffs[1:]),default=max(abs(self.coeffs[0].lo),abs(self.coeffs[0].hi)))
        if bmag < 2*amag:
            return False
        # The retained 0.21 product-of-inverse route is tighter for very tiny
        # perturbations.  The crossover is length dependent; these bounds are
        # deliberately conservative and are certified by parity22.
        if n >= 512:
            return amag*256 >= a0min
        return amag*64 >= a0min

    def _log_relaxed_gate(self):
        """Quality gate specialized to the derivative/self log quotient."""
        n=self.length
        if self.is_complex or n < series_threshold('log_division',256):
            return False
        a0=self.coeffs[0]
        if a0.lo <= 0:
            return False
        a0min=a0.lo
        amag=max((max(abs(x.lo),abs(x.hi)) for x in self.coeffs[1:]),default=0)
        return amag > 0 and amag*256 >= a0min

    def __truediv__(self,other):
        if isinstance(other,Series):
            q=self._other(other)
            if self._division_relaxed_gate(q):
                return self._divide_relaxed(q)
            return self*q.inverse()
        return self*(self._one()/self._scalar(other))
    def __rtruediv__(self,other): return self._other(other)/self

    def __pow__(self,n):
        if isinstance(n,bool) or not isinstance(n,int): raise TypeError('series exponent must be integer')
        if n<0: return (self**(-n)).inverse()
        r=Series([1],length=self.length,bits=self.bits,complex_=self.is_complex)
        b=self
        while n:
            if n&1: r=r*b
            n//=2
            if n: b=b*b
        return r

    def derivative(self):
        return _new_series(tuple(self.coeffs[k]*k for k in range(1,self.length))+(self._zero(),))

    def integral(self,constant=0):
        return _new_series((self._scalar(constant),)+tuple(self.coeffs[k-1]/k for k in range(1,self.length)))

    def _exp_recurrence(self, length):
        g=[self._zero() for _ in range(length)]
        g[0]=self.coeffs[0].exp()
        for n in range(1,length):
            s=self._zero()
            for k in range(1,n+1):
                s=s+(self.coeffs[k]*k)*g[n-k]
            g[n]=s/n
        return _new_series(g)

    def exp(self, method='auto'):
        """Certified exponential series with relaxed Newton doubling.

        For real long series, the unknown half of ``log(G)`` and the correction
        product are computed as product windows. Complex series retain the
        branch-safe differential recurrence.
        """
        if method not in ('auto','newton','recurrence'):
            raise ValueError('unknown exp method')
        L=self.length
        if self.is_complex or method=='recurrence' or (method=='auto' and L<=series_threshold('exp',24)):
            return self._exp_recurrence(L)
        seed=min(8,L)
        g=self._resize(seed)._exp_recurrence(seed)
        m=seed
        while m<L:
            m2=min(2*m,L); t=m2-m
            z=g._zero()
            ge=_new_series(g.coeffs + (z,)*t)
            f=self._resize(m2)
            # log(G)' = G'/G.  Only log coefficients m:m2 are needed.
            inv=ge.inverse(method='newton')
            der=ge.derivative()
            if m2 == 2*m and m >= 8:
                # der(g) has only m-1 nonzero coefficients.  Padding it to m
                # terms gives exactly the HQZ geometry for
                # (g'/g)[m-1:2m-1], combining the two frozen half-products.
                d0=_new_series(der.coeffs[:m])
                itail=_new_series(inv.coeffs[:2*m-1])
                qwin=d0._mul_hqz_middle_coeffs(itail)
            else:
                qwin=der._mul_window_split(inv,m-1,m2-1,m)
            lg_hi=[qwin[j]/(m+j) for j in range(t)]
            h=[f.coeffs[m+j]-lg_hi[j] for j in range(t)]
            # 1+F-log(G) = 1 + x**m H.  The new half of G_new is therefore
            # simply the low t coefficients of G*H.
            gh=_new_series(g.coeffs[:t])._mul_window_coeffs(_new_series(h),0,t)
            g=_new_series(g.coeffs + tuple(gh))
            m=m2
        return g

    def log(self, method='auto'):
        a0=self.coeffs[0]
        if _contains_zero(a0):
            raise ValueError('series log constant coefficient contains zero')
        if not self.is_complex and a0.lo <= 0:
            raise ValueError('real series log requires positive constant coefficient')
        if self.is_complex and _crosses_complex_branch_cut(a0):
            raise ValueError('complex series log constant enclosure crosses the principal branch cut')
        if method=='recurrence':
            q=self.derivative()*self.inverse(method='recurrence')
        elif method in ('auto','newton') and self._log_relaxed_gate():
            q=self.derivative()._divide_relaxed(self)
        else:
            q=self.derivative()*self.inverse(method=method)
        return q.integral(a0.log())

    def _sqrt_recurrence(self, length):
        g=[self._zero() for _ in range(length)]
        if self.is_complex and _crosses_complex_branch_cut(self.coeffs[0]):
            raise ValueError('complex series sqrt constant enclosure crosses the principal branch cut')
        g[0]=self.coeffs[0].sqrt()
        if _contains_zero(g[0]):
            raise ZeroDivisionError('series sqrt requires a constant square-root excluding zero')
        for n in range(1,length):
            s=self._zero()
            for k in range(1,n):
                s=s+g[k]*g[n-k]
            g[n]=(self.coeffs[n]-s)/(2*g[0])
        return _new_series(g)

    def sqrt(self, method='auto'):
        """Certified square-root series with relaxed Newton high-half products."""
        if method not in ('auto','newton','recurrence'):
            raise ValueError('unknown sqrt method')
        L=self.length
        if self.is_complex or method=='recurrence' or (method=='auto' and L<=series_threshold('sqrt',128)):
            return self._sqrt_recurrence(L)
        if self.coeffs[0].lo <= 0:
            raise ValueError('real Newton sqrt requires positive constant coefficient')
        seed=min(8,L)
        g=self._resize(seed)._sqrt_recurrence(seed)
        m=seed
        while m<L:
            m2=min(2*m,L); t=m2-m
            f=self._resize(m2)
            # Write the unknown correction as g_new = g + x**m delta.
            # Since g**2 = f (mod x**m), modulo x**m after shifting:
            #     2*g*delta = (f-g**2)[m:m2].
            # This avoids constructing 1/g to the doubled precision.  Only
            # the old m-term inverse and the high square window are required.
            g2_hi=g._mul_window_coeffs(g,m,m2)
            r=[f.coeffs[m+j]-g2_hi[j] for j in range(t)]
            inv=g.inverse(method='newton')
            delta=_new_series(inv.coeffs[:t])._mul_window_coeffs(_new_series(r),0,t)
            g=_new_series(g.coeffs + tuple(x/2 for x in delta))
            m=m2
        return g

    def rsqrt(self, method='auto'):
        """Certified reciprocal square-root with relaxed Newton windows."""
        if self.is_complex or method=='recurrence' or (method=='auto' and self.length<=series_threshold('rsqrt',24)):
            return self.sqrt(method='recurrence').inverse(method='recurrence')
        if method not in ('auto','newton','recurrence'):
            raise ValueError('unknown rsqrt method')
        if self.coeffs[0].lo <= 0:
            raise ValueError('real reciprocal sqrt requires positive constant coefficient')
        L=self.length; seed=min(8,L)
        g=self._resize(seed)._sqrt_recurrence(seed).inverse(method='recurrence')
        m=seed
        while m<L:
            m2=min(2*m,L); t=m2-m
            # Form G^2 only at the m-scale, then only the unknown high half of
            # F*G^2.  Since 3-FG^2 = 2 mod x^m, the new half is the low product
            # of G with the high correction.
            g2=_new_series(g._mul_window_coeffs(g,0,m2))
            f=self._resize(m2)
            if m2 == 2*m and m >= 8:
                # For k in [m,2m), split only the high part of F.  HQZ
                # combines F_low*G2_low(high) and F_low*G2_high(low) into
                # one middle product; F_high*G2_low remains one low product.
                f0=_new_series(f.coeffs[:m])
                g2tail=_new_series(g2.coeffs[1:2*m])
                e0=f0._mul_hqz_middle_coeffs(g2tail)
                f1=_new_series(f.coeffs[m:2*m])
                g20=_new_series(g2.coeffs[:m])
                e1=f1._mul_window_coeffs(g20,0,m)
                fg_hi=[e0[i]+e1[i] for i in range(m)]
            else:
                fg_hi=f._mul_window_split(g2,m,m2,m)
            c_hi=[-x for x in fg_hi]
            new_hi=_new_series(g.coeffs[:t])._mul_window_coeffs(_new_series(c_hi),0,t)
            g=_new_series(g.coeffs + tuple(x/2 for x in new_hi))
            m=m2
        return g

    def sin_cos(self):
        s=[self._zero() for _ in range(self.length)]
        c=[self._zero() for _ in range(self.length)]
        s[0]=self.coeffs[0].sin(); c[0]=self.coeffs[0].cos()
        for n in range(1,self.length):
            ss=self._zero(); cc=self._zero()
            for k in range(1,n+1):
                ka=self.coeffs[k]*k
                ss=ss+ka*c[n-k]
                cc=cc-ka*s[n-k]
            s[n]=ss/n; c[n]=cc/n
        return (Series(s,length=self.length,bits=self.bits,complex_=self.is_complex),
                Series(c,length=self.length,bits=self.bits,complex_=self.is_complex))

    def sin(self): return self.sin_cos()[0]
    def cos(self): return self.sin_cos()[1]

    def evaluate(self,x):
        if self.is_complex:
            if not isinstance(x,ComplexBall): x=ComplexBall.point(x.real,x.imag,self.bits) if isinstance(x,complex) else ComplexBall.point(x,0,self.bits)
        else:
            if not isinstance(x,Interval): x=Interval.point(x,self.bits)
        y=self._zero()
        for c in reversed(self.coeffs): y=y*x+c
        return y

    __call__=evaluate

    def __repr__(self):
        return f'Series({list(self.coeffs)!r}, length={self.length}, bits={self.bits}, complex_={self.is_complex})'
