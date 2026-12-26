"""Certified dense polynomial arithmetic and exact real-root isolation."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .core import Interval, _new_interval, _mul_num_bounds_raw, _round_num_bounds_raw
from .complex import ComplexBall, _new_complex
from .fast_convolution import convolution_exact, interval_convolution_center_radius, complex_interval_convolution_center_radius


def _is_exact_zero(x) -> bool:
    if isinstance(x, Interval):
        return x.lo == 0 and x.hi == 0
    if isinstance(x, ComplexBall):
        return _is_exact_zero(x.real) and _is_exact_zero(x.imag)
    return x == 0


def _bits_of(x):
    if isinstance(x, (Interval, ComplexBall)):
        return x.bits
    return None


def _coerce_like(value, sample, bits):
    if isinstance(sample, ComplexBall):
        if isinstance(value, ComplexBall):
            return value
        if isinstance(value, complex):
            return ComplexBall.point(value.real, value.imag, bits)
        return ComplexBall.point(value, 0, bits)
    if isinstance(value, Interval):
        return value
    return Interval.point(value, bits)


def _new_polynomial(coeffs):
    """Construct a Polynomial from already-validated homogeneous coefficients."""
    obj=object.__new__(Polynomial)
    object.__setattr__(obj,'coeffs',tuple(coeffs))
    return obj


@dataclass(frozen=True, slots=True)
class Polynomial:
    """Dense univariate polynomial with Interval or ComplexBall coefficients.

    Coefficients are stored in ascending order: ``c[k]`` multiplies ``x**k``.
    """
    coeffs: tuple

    def __init__(self, coeffs: Iterable, bits: int | None = None, complex_: bool = False):
        vals = list(coeffs)
        if not vals:
            vals = [0]
        inferred = next((_bits_of(v) for v in vals if _bits_of(v) is not None), None)
        if bits is None:
            bits = inferred or 128
        sample = next((v for v in vals if isinstance(v, ComplexBall)), None)
        if complex_ and sample is None:
            sample = ComplexBall.point(0, 0, bits)
        if sample is None:
            sample = next((v for v in vals if isinstance(v, Interval)), Interval.point(0, bits))
        out = []
        for v in vals:
            c = _coerce_like(v, sample, bits)
            if c.bits != bits:
                raise ValueError('coefficient precision mismatch')
            out.append(c)
        while len(out) > 1 and _is_exact_zero(out[-1]):
            out.pop()
        object.__setattr__(self, 'coeffs', tuple(out))

    @property
    def bits(self):
        return self.coeffs[0].bits

    @property
    def degree(self):
        return len(self.coeffs) - 1

    @property
    def is_complex(self):
        return isinstance(self.coeffs[0], ComplexBall)

    def __len__(self):
        return len(self.coeffs)

    def __getitem__(self, i):
        return self.coeffs[i]

    def _zero(self):
        return ComplexBall.point(0, 0, self.bits) if self.is_complex else Interval.point(0, self.bits)

    def _one(self):
        return ComplexBall.point(1, 0, self.bits) if self.is_complex else Interval.point(1, self.bits)

    def _coerce_poly(self, other):
        if isinstance(other, Polynomial):
            if other.bits != self.bits or other.is_complex != self.is_complex:
                raise ValueError('polynomial representation mismatch')
            return other
        return Polynomial([other], bits=self.bits, complex_=self.is_complex)

    def __neg__(self):
        return Polynomial([-c for c in self.coeffs], bits=self.bits, complex_=self.is_complex)

    def __add__(self, other):
        q = self._coerce_poly(other)
        n = max(len(self), len(q))
        z = self._zero()
        out = []
        for i in range(n):
            a = self.coeffs[i] if i < len(self) else z
            b = q.coeffs[i] if i < len(q) else z
            out.append(a + b)
        return Polynomial(out, bits=self.bits, complex_=self.is_complex)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self._coerce_poly(other))

    def __rsub__(self, other):
        return self._coerce_poly(other) - self

    def __mul__(self, other):
        if not isinstance(other, Polynomial):
            c = _coerce_like(other, self.coeffs[0], self.bits)
            return Polynomial([a * c for a in self.coeffs], bits=self.bits, complex_=self.is_complex)
        q = self._coerce_poly(other)
        bits=self.bits; L=len(self)+len(q)-1; mulnum=_mul_num_bounds_raw; roundnum=_round_num_bounds_raw
        # Asymptotically fast exact-point path.  Coefficients are raw dyadic
        # numerators at scale 2**bits; convolution is exact in Z and rounded
        # outward once per output coefficient.  Interval-valued coefficients
        # keep the historical rectangular-hull kernel below.
        if self.is_complex:
            exact_points=(all(a.real.lo==a.real.hi and a.imag.lo==a.imag.hi for a in self.coeffs) and
                          all(b.real.lo==b.real.hi and b.imag.lo==b.imag.hi for b in q.coeffs))
            if exact_points:
                ar=[a.real.lo for a in self.coeffs]; ai=[a.imag.lo for a in self.coeffs]
                br=[b.real.lo for b in q.coeffs]; bi=[b.imag.lo for b in q.coeffs]
                if all(x==0 for x in ai) and all(x==0 for x in bi):
                    rr=convolution_exact(ar,br); ii=[0]*L
                else:
                    rr0=convolution_exact(ar,br); ii0=convolution_exact(ai,bi)
                    ss=convolution_exact([x+y for x,y in zip(ar,ai)],[x+y for x,y in zip(br,bi)])
                    rr=[x-y for x,y in zip(rr0,ii0)]
                    ii=[ss[k]-rr0[k]-ii0[k] for k in range(L)]
                out=[]
                for rn,in_ in zip(rr,ii):
                    rl,rh=roundnum(rn,rn,bits); il,ih=roundnum(in_,in_,bits)
                    out.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
                return _new_polynomial(out)
        else:
            if all(a.lo==a.hi for a in self.coeffs) and all(b.lo==b.hi for b in q.coeffs):
                nums=convolution_exact([a.lo for a in self.coeffs],[b.lo for b in q.coeffs])
                return _new_polynomial([_new_interval(*roundnum(x,x,bits),bits) for x in nums])
        # Narrow interval coefficients (for example non-dyadic point inputs)
        # use a midpoint-radius asymptotic convolution.  Its denominator is
        # 4*S**2, hence the final divide by 4*S.  Broad intervals retain the
        # exact pairwise hull kernel below to avoid unnecessary widening.
        if max(len(self),len(q)) >= 64:
            den=4*(1<<bits)
            cdiv=lambda x: -((-x)//den)
            if self.is_complex:
                narrow=(all((a.real.hi-a.real.lo)<=4 and (a.imag.hi-a.imag.lo)<=4 for a in self.coeffs) and
                        all((b.real.hi-b.real.lo)<=4 and (b.imag.hi-b.imag.lo)<=4 for b in q.coeffs))
                if narrow:
                    arlo=[a.real.lo for a in self.coeffs]; arhi=[a.real.hi for a in self.coeffs]
                    ailo=[a.imag.lo for a in self.coeffs]; aihi=[a.imag.hi for a in self.coeffs]
                    brlo=[b.real.lo for b in q.coeffs]; brhi=[b.real.hi for b in q.coeffs]
                    bilo=[b.imag.lo for b in q.coeffs]; bihi=[b.imag.hi for b in q.coeffs]
                    rlo,rhi,ilo,ihi=complex_interval_convolution_center_radius(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
                    return _new_polynomial([_new_complex(_new_interval(rlo[k]//den,cdiv(rhi[k]),bits),
                                                                 _new_interval(ilo[k]//den,cdiv(ihi[k]),bits))
                                            for k in range(len(rlo))])
            else:
                narrow=(all((a.hi-a.lo)<=4 for a in self.coeffs) and all((b.hi-b.lo)<=4 for b in q.coeffs))
                if narrow:
                    lo,hi=interval_convolution_center_radius([a.lo for a in self.coeffs],[a.hi for a in self.coeffs],
                                                              [b.lo for b in q.coeffs],[b.hi for b in q.coeffs])
                    return _new_polynomial([_new_interval(lo[k]//den,cdiv(hi[k]),bits) for k in range(len(lo))])
        # Dense convolution hot path. Accumulate exact product numerators for
        # every output coefficient and round outward once per coefficient.
        if self.is_complex:
            real_only=(all(a.imag.lo==0 and a.imag.hi==0 for a in self.coeffs) and
                       all(b.imag.lo==0 and b.imag.hi==0 for b in q.coeffs))
            if real_only:
                lo=[0]*L; hi=[0]*L
                A=tuple((a.real.lo,a.real.hi) for a in self.coeffs); B=tuple((b.real.lo,b.real.hi) for b in q.coeffs)
                for i,a in enumerate(A):
                    for j,b in enumerate(B):
                        pl,ph=mulnum(a[0],a[1],b[0],b[1]); k=i+j
                        lo[k]+=pl; hi[k]+=ph
                zi=_new_interval(0,0,bits); out=[]
                for k in range(L):
                    l,h=roundnum(lo[k],hi[k],bits)
                    out.append(_new_complex(_new_interval(l,h,bits),zi))
                return _new_polynomial(out)
            rlo=[0]*L; rhi=[0]*L; ilo=[0]*L; ihi=[0]*L
            A=tuple((a.real.lo,a.real.hi,a.imag.lo,a.imag.hi) for a in self.coeffs)
            B=tuple((b.real.lo,b.real.hi,b.imag.lo,b.imag.hi) for b in q.coeffs)
            for i,a in enumerate(A):
                arl,arh,ail,aih=a
                for j,b in enumerate(B):
                    brl,brh,bil,bih=b; k=i+j
                    p1l,p1h=mulnum(arl,arh,brl,brh); p2l,p2h=mulnum(ail,aih,bil,bih)
                    p3l,p3h=mulnum(arl,arh,bil,bih); p4l,p4h=mulnum(ail,aih,brl,brh)
                    rlo[k]+=p1l-p2h; rhi[k]+=p1h-p2l
                    ilo[k]+=p3l+p4l; ihi[k]+=p3h+p4h
            out=[]
            for k in range(L):
                rl,rh=roundnum(rlo[k],rhi[k],bits); il,ih=roundnum(ilo[k],ihi[k],bits)
                out.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
            return _new_polynomial(out)
        lo=[0]*L; hi=[0]*L
        A=tuple((a.lo,a.hi) for a in self.coeffs); B=tuple((b.lo,b.hi) for b in q.coeffs)
        for i,a in enumerate(A):
            for j,b in enumerate(B):
                pl,ph=mulnum(a[0],a[1],b[0],b[1]); k=i+j
                lo[k]+=pl; hi[k]+=ph
        out=[]
        for k in range(L):
            l,h=roundnum(lo[k],hi[k],bits); out.append(_new_interval(l,h,bits))
        return _new_polynomial(out)

    __rmul__ = __mul__

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError('polynomial exponent must be a nonnegative integer')
        result = Polynomial([1], bits=self.bits, complex_=self.is_complex)
        base = self
        while n:
            if n & 1:
                result = result * base
            n >>= 1
            if n:
                base = base * base
        return result

    def derivative(self, order=1):
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            raise ValueError('derivative order must be a nonnegative integer')
        p = self
        for _ in range(order):
            if p.degree == 0:
                return Polynomial([0], bits=self.bits, complex_=self.is_complex)
            p = Polynomial([p.coeffs[k] * k for k in range(1, len(p))], bits=self.bits, complex_=self.is_complex)
        return p

    def integral(self, constant=0):
        out = [_coerce_like(constant, self.coeffs[0], self.bits)]
        for k, c in enumerate(self.coeffs, 1):
            out.append(c / k)
        return Polynomial(out, bits=self.bits, complex_=self.is_complex)

    def evaluate(self, x):
        if self.is_complex:
            if not isinstance(x, ComplexBall):
                if isinstance(x, complex):
                    x = ComplexBall.point(x.real, x.imag, self.bits)
                else:
                    x = ComplexBall.point(x, 0, self.bits)
        else:
            if not isinstance(x, Interval):
                x = Interval.point(x, self.bits)
        if x.bits != self.bits:
            raise ValueError('evaluation precision mismatch')
        bits=self.bits; scale=1<<bits; mulnum=_mul_num_bounds_raw; roundnum=_round_num_bounds_raw
        # Fused Horner: multiply on the 2**(2*bits) numerator grid, add the
        # next coefficient on that same grid, then round once per Horner step.
        if self.is_complex:
            xr=(x.real.lo,x.real.hi,x.imag.lo,x.imag.hi)
            c=self.coeffs[-1]; acc=(c.real.lo,c.real.hi,c.imag.lo,c.imag.hi)
            xrl,xrh,xil,xih=xr
            for c in reversed(self.coeffs[:-1]):
                arl,arh,ail,aih=acc
                p1l,p1h=mulnum(arl,arh,xrl,xrh); p2l,p2h=mulnum(ail,aih,xil,xih)
                p3l,p3h=mulnum(arl,arh,xil,xih); p4l,p4h=mulnum(ail,aih,xrl,xrh)
                rl,rh=roundnum(p1l-p2h+c.real.lo*scale,p1h-p2l+c.real.hi*scale,bits)
                il,ih=roundnum(p3l+p4l+c.imag.lo*scale,p3h+p4h+c.imag.hi*scale,bits)
                acc=(rl,rh,il,ih)
            return _new_complex(_new_interval(acc[0],acc[1],bits),_new_interval(acc[2],acc[3],bits))
        xl,xh=x.lo,x.hi; c=self.coeffs[-1]; al,ah=c.lo,c.hi
        for c in reversed(self.coeffs[:-1]):
            pl,ph=mulnum(al,ah,xl,xh)
            al,ah=roundnum(pl+c.lo*scale,ph+c.hi*scale,bits)
        return _new_interval(al,ah,bits)

    __call__ = evaluate

    def compose(self, other):
        q = self._coerce_poly(other)
        acc = Polynomial([0], bits=self.bits, complex_=self.is_complex)
        for c in reversed(self.coeffs):
            acc = acc*q + c
        return acc

    def __repr__(self):
        return f'Polynomial({list(self.coeffs)!r}, bits={self.bits}, complex_={self.is_complex})'


# ---------- Exact rational polynomial utilities and Sturm isolation ----------

def _qtrim(p):
    p = [Fraction(c) for c in p]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _qderivative(p):
    p = _qtrim(p)
    return _qtrim([k*p[k] for k in range(1, len(p))] or [0])


def _qeval(p, x):
    x = Fraction(x)
    y = Fraction(0)
    for c in reversed(_qtrim(p)):
        y = y*x + c
    return y


def _qdivmod(a, b):
    a, b = _qtrim(a), _qtrim(b)
    if len(b) == 1 and b[0] == 0:
        raise ZeroDivisionError('polynomial division by zero')
    if len(a) < len(b):
        return [Fraction(0)], a
    q = [Fraction(0)] * (len(a)-len(b)+1)
    r = a[:]
    while not (len(r) == 1 and r[0] == 0) and len(r) >= len(b):
        k = len(r)-len(b)
        t = r[-1] / b[-1]
        q[k] = t
        for j in range(len(b)):
            r[j+k] -= t*b[j]
        r = _qtrim(r)
    return _qtrim(q), _qtrim(r)


def _qgcd(a, b):
    a, b = _qtrim(a), _qtrim(b)
    while not (len(b) == 1 and b[0] == 0):
        _, r = _qdivmod(a, b)
        a, b = b, r
    if len(a) == 1 and a[0] == 0:
        return [Fraction(0)]
    lead = a[-1]
    return [c/lead for c in a]


def square_free_part(coeffs):
    """Return the monic square-free part of an exact rational polynomial."""
    p = _qtrim(coeffs)
    if len(p) <= 1:
        return p
    g = _qgcd(p, _qderivative(p))
    q, r = _qdivmod(p, g)
    if any(r):
        raise ArithmeticError('internal polynomial gcd failure')
    lead = q[-1]
    return [c/lead for c in q]


def sturm_sequence(coeffs):
    p0 = square_free_part(coeffs)
    if len(p0) <= 1:
        return [p0]
    p1 = _qderivative(p0)
    seq = [p0, p1]
    while not (len(seq[-1]) == 1 and seq[-1][0] == 0):
        _, r = _qdivmod(seq[-2], seq[-1])
        if len(r) == 1 and r[0] == 0:
            break
        seq.append([-c for c in r])
    return seq


def _variations_at(seq, x):
    signs = []
    for p in seq:
        v = _qeval(p, x)
        if v > 0:
            signs.append(1)
        elif v < 0:
            signs.append(-1)
    return sum(a != b for a, b in zip(signs, signs[1:]))


def sturm_root_count(coeffs, a, b):
    """Count distinct real roots in (a,b) when endpoints are not roots."""
    a, b = Fraction(a), Fraction(b)
    if a >= b:
        raise ValueError('require a < b')
    p = square_free_part(coeffs)
    if len(p) <= 1:
        return 0
    if _qeval(p, a) == 0 or _qeval(p, b) == 0:
        raise ValueError('Sturm count endpoints must not be roots')
    seq = sturm_sequence(p)
    return _variations_at(seq, a) - _variations_at(seq, b)


@dataclass(frozen=True, slots=True)
class RootInterval:
    lower: Fraction
    upper: Fraction

    @property
    def width(self):
        return self.upper - self.lower


def isolate_real_roots(coeffs, bits=64):
    """Isolate every distinct real root of an exact rational polynomial.

    Returns pairwise disjoint rational intervals, each containing exactly one
    distinct real root.  The width of each non-exact interval is <= 2**(-bits).
    Repeated roots are represented once because the Sturm sequence is formed
    from the square-free part.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError('bits must be a positive integer')
    p = square_free_part(coeffs)
    if len(p) <= 1:
        return []
    # Cauchy bound: every root satisfies |r| <= 1 + max |a_i/a_n|.
    lead = abs(p[-1])
    B = Fraction(1) + max((abs(c)/lead for c in p[:-1]), default=Fraction(0))
    M = B.numerator // B.denominator + 2
    a, b = Fraction(-M), Fraction(M)
    seq = sturm_sequence(p)
    total = _variations_at(seq, a) - _variations_at(seq, b)
    target = Fraction(1, 1 << bits)
    out = []
    stack = [(a, b, total)]
    while stack:
        lo, hi, count = stack.pop()
        if count == 0:
            continue
        if count == 1 and hi-lo <= target:
            out.append(RootInterval(lo, hi))
            continue
        # Choose an interior rational point that is not itself a root.
        split = None
        for m in range(2, len(p) + 4):
            c = (lo*(m-1) + hi) / m
            if _qeval(p, c) != 0:
                split = c
                break
        if split is None:
            raise ArithmeticError('failed to find non-root subdivision point')
        left = _variations_at(seq, lo) - _variations_at(seq, split)
        right = _variations_at(seq, split) - _variations_at(seq, hi)
        if left + right != count:
            raise ArithmeticError('Sturm subdivision count inconsistency')
        # Push right first so output naturally sorts after final sort.
        stack.append((split, hi, right))
        stack.append((lo, split, left))
    out.sort(key=lambda r: r.lower)
    return out
