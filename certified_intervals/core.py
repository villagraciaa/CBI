"""Rigorous binary fixed-point intervals and balls. No native dependencies.

All endpoints are integers scaled by 2**bits. Every arithmetic operation rounds
outward. Inputs from float are interpreted as their exact binary values.

The hot runtime elementary layer uses certified outward-rounded fixed-point integer
kernels for exp, log/atanh, atan, sin and cos. Argument reduction and finite-series
remainder inequalities are unchanged mathematically from the earlier certified
algorithms, but temporary exact Fraction growth is avoided. Pi uses Machin's
identity through the fixed-point arctangent kernel. Tan, inverse trigonometric and
hyperbolic functions compose these certified primitives with interval monotonicity
and algebraic identities.

Separate exact-rational and interval-integral validators remain independent of the
runtime kernels and are used by the certification suite. These are mathematically
rigorous enclosure algorithms, not formal proof-assistant proofs of the underlying
calculus theorems.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from numbers import Integral


def _bits(bits):
    # Hot path: all internal arithmetic already carries an exact built-in int.
    # Avoid the comparatively expensive numbers.Integral ABC machinery there,
    # while preserving the public acceptance of other Integral subclasses.
    if type(bits) is int:
        if 1 <= bits <= 1_000_000:
            return bits
        raise ValueError('bits must be an integer from 1 to 1,000,000')
    if isinstance(bits, bool) or not isinstance(bits, Integral) or not 1 <= bits <= 1_000_000:
        raise ValueError('bits must be an integer from 1 to 1,000,000')
    return int(bits)


def _fraction(value):
    if type(value) is Fraction:
        return value
    if type(value) is int or type(value) is float or type(value) is str:
        return Fraction(value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        return Fraction(value)
    raise TypeError('Use int, float, decimal string, or Fraction')


def _ceildiv(a, b):
    return -((-a) // b)


def _floor_scaled(x, scale):
    return (x.numerator * scale) // x.denominator


def _ceil_scaled(x, scale):
    return _ceildiv(x.numerator * scale, x.denominator)


def _floor_fraction(x: Fraction) -> int:
    return x.numerator // x.denominator


def _ceil_fraction(x: Fraction) -> int:
    return _ceildiv(x.numerator, x.denominator)


def _interval_mul_scalar(lo: Fraction, hi: Fraction, k: int) -> tuple[Fraction, Fraction]:
    if k >= 0:
        return k * lo, k * hi
    return k * hi, k * lo



def _fp_from_fraction(x: Fraction, precision: int) -> tuple[int, int]:
    """Outward fixed-point enclosure of an exact rational at 2**-precision."""
    scale = 1 << precision
    return _floor_scaled(x, scale), _ceil_scaled(x, scale)


def _fp_div_int(lo: int, hi: int, n: int) -> tuple[int, int]:
    """Outward division of a fixed-point interval by a positive integer."""
    if n <= 0:
        raise ValueError('positive integer divisor required')
    return lo // n, _ceildiv(hi, n)


def _fp_mul(a: tuple[int,int], b: tuple[int,int], precision: int) -> tuple[int,int]:
    return _mul_bounds_raw(a[0], a[1], b[0], b[1], precision)


def _fp_add(a: tuple[int,int], b: tuple[int,int]) -> tuple[int,int]:
    return a[0] + b[0], a[1] + b[1]


def _fp_sub(a: tuple[int,int], b: tuple[int,int]) -> tuple[int,int]:
    return a[0] - b[1], a[1] - b[0]


def _fp_to_fraction(a: tuple[int,int], precision: int) -> tuple[Fraction, Fraction]:
    scale = 1 << precision
    return Fraction(a[0], scale), Fraction(a[1], scale)


def _fp_abs_upper(a: tuple[int,int]) -> int:
    return max(abs(a[0]), abs(a[1]))

def _exp_positive_bounds(x, bits):
    """Fast certified exp(x), x>=0, using fixed-point Taylor arithmetic.

    The Taylor tail is bounded by twice the next positive term after reducing
    x/2**k <= 1/2.  Every finite operation is outward-rounded on an integer
    binary grid, so no exact-rational numerator/denominator growth occurs.
    """
    x=Fraction(x)
    if x < 0:
        raise ValueError('internal exp domain')
    if x == 0:
        return Fraction(1), Fraction(1)
    k=max(0,(x.numerator.bit_length()-x.denominator.bit_length())+2)
    t=x/(1 << k)
    while t > Fraction(1,2):
        k += 1; t /= 2
    P=_bits(bits)+k+48
    scale=1 << P
    tx=_fp_from_fraction(t,P)
    term=(scale,scale)
    total=(scale,scale)
    n=0
    # Tail target safely below the requested precision after k squarings.
    target_shift=P-(bits+k+18)
    target=1 << max(0,target_shift)
    while True:
        n += 1
        term=_fp_div_int(*_fp_mul(term,tx,P),n)
        total=_fp_add(total,term)
        nxt=_fp_div_int(*_fp_mul(term,tx,P),n+1)
        if 2*nxt[1] <= target:
            out=(total[0], total[1]+2*nxt[1])
            break
    for _ in range(k):
        out=_fp_mul(out,out,P)
    return _fp_to_fraction(out,P)


def _exp_bounds(x, bits):
    if x >= 0:
        return _exp_positive_bounds(x, bits)
    low, high = _exp_positive_bounds(-x, bits)
    return 1 / high, 1 / low


def _atanh_bounds(t, bits):
    """Certified atanh(t), 0<=t<=1/3, using fixed-point positive series."""
    t=Fraction(t)
    if not 0 <= t <= Fraction(1,3):
        raise ValueError('internal atanh domain')
    if t == 0:
        return Fraction(0), Fraction(0)
    P=_bits(bits)+40
    scale=1 << P
    ti=_fp_from_fraction(t,P)
    t2=_fp_mul(ti,ti,P)
    power=ti
    total=(0,0)
    n=0
    target=1 << max(0,P-(bits+16))
    den_lo=scale-t2[1]
    if den_lo <= 0:
        raise ArithmeticError('atanh fixed-point denominator lost positivity')
    while True:
        denom=2*n+1
        term=_fp_div_int(power[0],power[1],denom)
        total=_fp_add(total,term)
        power=_fp_mul(power,t2,P)
        n += 1
        tail_hi=_ceildiv(power[1]*scale,(2*n+1)*den_lo)
        if tail_hi <= target:
            return _fp_to_fraction((total[0],total[1]+tail_hi),P)


def _log_positive_bounds(x, bits):
    """Certified log(x) for positive rational x using binary reduction."""
    if x <= 0:
        raise ValueError('log requires positive arguments')
    k = x.numerator.bit_length() - x.denominator.bit_length()
    y = x / (1 << k) if k >= 0 else x * (1 << (-k))
    if y < 1:
        k -= 1
        y *= 2
    elif y >= 2:
        k += 1
        y /= 2
    t = (y - 1) / (y + 1)
    lo, hi = _atanh_bounds(t, bits + abs(k).bit_length() + 8)
    lo *= 2
    hi *= 2
    if k:
        a, b = _atanh_bounds(Fraction(1, 3), bits + abs(k).bit_length() + 8)
        if k > 0:
            lo += k * 2 * a
            hi += k * 2 * b
        else:
            lo += k * 2 * b
            hi += k * 2 * a
    return lo, hi


def _atan_small_positive_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified atan(x), 0<=x<=1/2, via fixed-point alternating series."""
    x=Fraction(x)
    if not 0 <= x <= Fraction(1,2):
        raise ValueError('internal atan small-domain violation')
    if x == 0:
        return Fraction(0), Fraction(0)
    P=_bits(bits)+40
    xi=_fp_from_fraction(x,P)
    x2=_fp_mul(xi,xi,P)
    power=xi
    total=(0,0)
    n=0
    target=1 << max(0,P-(bits+18))
    while True:
        term=_fp_div_int(power[0],power[1],2*n+1)
        if n & 1:
            total=_fp_sub(total,term)
        else:
            total=_fp_add(total,term)
        power=_fp_mul(power,x2,P)
        n += 1
        nxt=_fp_div_int(power[0],power[1],2*n+1)
        if nxt[1] <= target:
            # Alternating remainder has the sign of the next term.
            if n & 1:  # next term is negative
                out=(total[0]-nxt[1],total[1])
            else:
                out=(total[0],total[1]+nxt[1])
            return _fp_to_fraction(out,P)


def _atan_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified atan(x) for any rational x."""
    x = Fraction(x)
    if x < 0:
        lo, hi = _atan_bounds(-x, bits)
        return -hi, -lo
    if x <= Fraction(1, 2):
        return _atan_small_positive_bounds(x, bits)

    plo, phi = _pi_bounds(bits + 20)
    if x <= 1:
        # atan(x) = pi/4 + atan((x-1)/(x+1)); transformed argument in [-1/3,0].
        t = (x - 1) / (x + 1)
        tlo, thi = _atan_bounds(t, bits + 12)
        return plo/4 + tlo, phi/4 + thi

    # atan(x) = pi/2 - atan(1/x), x > 1.
    alo, ahi = _atan_bounds(1/x, bits + 12)
    return plo/2 - ahi, phi/2 - alo


@lru_cache(maxsize=128)
def _pi_bounds(bits: int) -> tuple[Fraction, Fraction]:
    """Rigorous pi enclosure from Machin's identity.

    pi = 16 atan(1/5) - 4 atan(1/239).
    Each atan is enclosed independently by its alternating series.
    """
    bits = _bits(bits)
    a_lo, a_hi = _atan_small_positive_bounds(Fraction(1, 5), bits + 12)
    b_lo, b_hi = _atan_small_positive_bounds(Fraction(1, 239), bits + 12)
    return 16*a_lo - 4*b_hi, 16*a_hi - 4*b_lo


def _sin_small_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified sin(x) for |x|<=4/5 using fixed-point alternating Taylor."""
    x=Fraction(x)
    if x < 0:
        lo,hi=_sin_small_bounds(-x,bits); return -hi,-lo
    if x > Fraction(4,5):
        raise ValueError('internal sin reduced-domain violation')
    if x == 0:
        return Fraction(0),Fraction(0)
    P=_bits(bits)+44
    xi=_fp_from_fraction(x,P); x2=_fp_mul(xi,xi,P)
    term=xi; total=xi; j=0
    target=1 << max(0,P-(bits+20))
    while True:
        denom=(2*j+2)*(2*j+3)
        nxt=_fp_div_int(*_fp_mul(term,x2,P),denom)
        if nxt[1] <= target:
            # next sign after term j is negative when j is even
            if j % 2 == 0:
                out=(total[0]-nxt[1],total[1])
            else:
                out=(total[0],total[1]+nxt[1])
            return _fp_to_fraction(out,P)
        if j % 2 == 0:
            total=_fp_sub(total,nxt)
        else:
            total=_fp_add(total,nxt)
        term=nxt; j += 1


def _cos_small_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified cos(x) for |x|<=4/5 using fixed-point alternating Taylor."""
    x=abs(Fraction(x))
    if x > Fraction(4,5):
        raise ValueError('internal cos reduced-domain violation')
    if x == 0:
        return Fraction(1),Fraction(1)
    P=_bits(bits)+44; scale=1 << P
    xi=_fp_from_fraction(x,P); x2=_fp_mul(xi,xi,P)
    term=(scale,scale); total=term; j=0
    target=1 << max(0,P-(bits+20))
    while True:
        denom=(2*j+1)*(2*j+2)
        nxt=_fp_div_int(*_fp_mul(term,x2,P),denom)
        if nxt[1] <= target:
            if j % 2 == 0:
                out=(total[0]-nxt[1],total[1])
            else:
                out=(total[0],total[1]+nxt[1])
            return _fp_to_fraction(out,P)
        if j % 2 == 0:
            total=_fp_sub(total,nxt)
        else:
            total=_fp_add(total,nxt)
        term=nxt; j += 1


def _magnitude_bits(x: Fraction) -> int:
    x = abs(x)
    if x == 0:
        return 0
    return max(0, x.numerator.bit_length() - x.denominator.bit_length() + 1)


def _reduce_quarter_point(x: Fraction, bits: int) -> tuple[int, Fraction, Fraction]:
    """Return k and an enclosure of r=x-k*pi/2 with |r|<=4/5."""
    x = Fraction(x)
    prec = bits + _magnitude_bits(x) + 48
    for _ in range(10):
        plo, phi = _pi_bounds(prec)
        pmid = (plo + phi) / 2
        q = 2*x/pmid
        k = _floor_fraction(q + Fraction(1, 2))
        clo, chi = _interval_mul_scalar(plo/2, phi/2, k)
        rlo, rhi = x - chi, x - clo
        if max(abs(rlo), abs(rhi)) <= Fraction(4, 5):
            return k, rlo, rhi
        prec = prec * 2
    raise ArithmeticError('certified trigonometric argument reduction failed')


def _sin_cos_point_bounds(x: Fraction, bits: int) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Return certified (sin bounds, cos bounds) for rational point x."""
    k, rlo, rhi = _reduce_quarter_point(x, bits)

    slo, _ = _sin_small_bounds(rlo, bits + 16)
    _, shi = _sin_small_bounds(rhi, bits + 16)
    sin_r = (max(Fraction(-1), slo), min(Fraction(1), shi))

    if rlo <= 0 <= rhi:
        c1_lo, _ = _cos_small_bounds(rlo, bits + 16)
        c2_lo, _ = _cos_small_bounds(rhi, bits + 16)
        cos_r = (max(Fraction(-1), min(c1_lo, c2_lo)), Fraction(1))
    elif rhi < 0:
        c_lo, _ = _cos_small_bounds(rlo, bits + 16)
        _, c_hi = _cos_small_bounds(rhi, bits + 16)
        cos_r = (max(Fraction(-1), c_lo), min(Fraction(1), c_hi))
    else:
        c_lo, _ = _cos_small_bounds(rhi, bits + 16)
        _, c_hi = _cos_small_bounds(rlo, bits + 16)
        cos_r = (max(Fraction(-1), c_lo), min(Fraction(1), c_hi))

    sl, sh = sin_r
    cl, ch = cos_r
    q = k % 4
    if q == 0:
        return (sl, sh), (cl, ch)
    if q == 1:
        return (cl, ch), (-sh, -sl)
    if q == 2:
        return (-sh, -sl), (-ch, -cl)
    return (-ch, -cl), (sl, sh)


def _quarter_candidates(a: Fraction, b: Fraction, bits: int) -> list[tuple[int, Fraction, Fraction]]:
    """Possible j with j*pi/2 intersecting [a,b], conservatively."""
    if a > b:
        raise ValueError('invalid interval')
    prec = bits + max(_magnitude_bits(a), _magnitude_bits(b)) + 48
    for _ in range(8):
        plo, phi = _pi_bounds(prec)
        vals = (2*a/plo, 2*a/phi, 2*b/plo, 2*b/phi)
        qlo, qhi = min(vals), max(vals)
        j0 = _floor_fraction(qlo) - 1
        j1 = _ceil_fraction(qhi) + 1
        if j1 - j0 <= 64:
            out = []
            for j in range(j0, j1 + 1):
                clo, chi = _interval_mul_scalar(plo/2, phi/2, j)
                if chi >= a and clo <= b:
                    out.append((j, clo, chi))
            return out
        prec *= 2
    raise ArithmeticError('critical-point isolation failed')


def _has_tan_pole(a: Fraction, b: Fraction, bits: int) -> bool:
    """Decide whether [a,b] contains an odd multiple of pi/2."""
    prec = bits + max(_magnitude_bits(a), _magnitude_bits(b)) + 48
    for _ in range(12):
        plo, phi = _pi_bounds(prec)
        vals = (2*a/plo, 2*a/phi, 2*b/plo, 2*b/phi)
        j0 = _floor_fraction(min(vals)) - 1
        j1 = _ceil_fraction(max(vals)) + 1
        uncertain = False
        for j in range(j0, j1 + 1):
            if j % 2 == 0:
                continue
            clo, chi = _interval_mul_scalar(plo/2, phi/2, j)
            if clo >= a and chi <= b:
                return True
            if chi >= a and clo <= b:
                uncertain = True
        if not uncertain:
            return False
        prec *= 2
    raise ArithmeticError('could not separate interval from a tangent pole')


def _tan_point_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified tangent enclosure for a rational point (never an exact pole)."""
    x = Fraction(x)
    work = bits + 32
    for _ in range(10):
        (sl, sh), (cl, ch) = _sin_cos_point_bounds(x, work)
        if not (cl <= 0 <= ch):
            vals = (sl/cl, sl/ch, sh/cl, sh/ch)
            return min(vals), max(vals)
        work *= 2
    raise ArithmeticError('tangent point too close to a pole for requested certification')


def _sinh_point_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    e_lo, e_hi = _exp_bounds(x, bits + 12)
    m_lo, m_hi = _exp_bounds(-x, bits + 12)
    return (e_lo - m_hi)/2, (e_hi - m_lo)/2


def _cosh_point_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    e_lo, e_hi = _exp_bounds(x, bits + 12)
    m_lo, m_hi = _exp_bounds(-x, bits + 12)
    return (e_lo + m_lo)/2, (e_hi + m_hi)/2


def _tanh_point_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    e_lo, e_hi = _exp_bounds(2*x, bits + 16)
    # f(e)=(e-1)/(e+1) is increasing for e>0.
    return (e_lo - 1)/(e_lo + 1), (e_hi - 1)/(e_hi + 1)


def _asin_point_bounds(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    x = Fraction(x)
    if not -1 <= x <= 1:
        raise ValueError('asin domain is [-1,1]')
    plo, phi = _pi_bounds(bits + 32)
    if x == 1:
        return plo/2, phi/2
    if x == -1:
        return -phi/2, -plo/2
    if x == 0:
        return Fraction(0), Fraction(0)

    y = 1 - x*x
    work = bits + max(40, _magnitude_bits(1/y) + 8)
    for _ in range(8):
        root = Interval.point(y, work).sqrt()
        if root.lower > 0:
            q = Interval.point(x, work) / root
            lo, _ = _atan_bounds(q.lower, bits + 20)
            _, hi = _atan_bounds(q.upper, bits + 20)
            return lo, hi
        work *= 2
    raise ArithmeticError('asin argument too close to an endpoint for requested certification')


def _iroot_floor(x: int, n: int) -> int:
    """Return floor(x**(1/n)) exactly for integers x >= 0, n >= 1."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError('root degree must be a positive integer')
    n = int(n)
    if x < 0:
        raise ValueError('integer root input must be nonnegative')
    if n == 1 or x < 2:
        return x
    # Integer Newton iteration. Start at a power of two known to be >= root.
    g = 1 << ((x.bit_length() + n - 1) // n)
    while True:
        gp = g ** (n - 1)
        y = ((n - 1) * g + x // gp) // n
        if y >= g:
            break
        g = y
    while (g + 1) ** n <= x:
        g += 1
    while g ** n > x:
        g -= 1
    return g


def _iroot_ceil(x: int, n: int) -> int:
    r = _iroot_floor(x, n)
    return r if r ** n == x else r + 1


def _scaled_root_floor(endpoint: int, bits: int, n: int) -> int:
    """Floor of (endpoint/2**bits)**(1/n) * 2**bits for valid real root."""
    factor = 1 << (bits * (n - 1))
    if endpoint >= 0:
        return _iroot_floor(endpoint * factor, n)
    if n % 2 == 0:
        raise ValueError('even root of a negative value')
    return -_iroot_ceil((-endpoint) * factor, n)


def _scaled_root_ceil(endpoint: int, bits: int, n: int) -> int:
    factor = 1 << (bits * (n - 1))
    if endpoint >= 0:
        return _iroot_ceil(endpoint * factor, n)
    if n % 2 == 0:
        raise ValueError('even root of a negative value')
    return -_iroot_floor((-endpoint) * factor, n)


def _new_interval(lo: int, hi: int, bits: int):
    """Construct an Interval from already-validated internal integers.

    This bypasses public type/range validation and is therefore private.  Every
    caller must already know that ``lo <= hi`` and that ``bits`` is a validated
    precision.  It removes constructor-validation overhead from dense certified
    arithmetic without changing the public API or mathematical semantics.
    """
    obj = object.__new__(Interval)
    object.__setattr__(obj, 'lo', lo)
    object.__setattr__(obj, 'hi', hi)
    object.__setattr__(obj, 'bits', bits)
    return obj


def _mul_num_bounds_raw(alo: int, ahi: int, blo: int, bhi: int) -> tuple[int,int]:
    """Exact numerator bounds for a product of same-grid intervals.

    If the operands represent [alo,ahi]/S and [blo,bhi]/S, this returns
    integer bounds for the unscaled product numerator at denominator S**2.
    Keeping the numerator unrounded lets dense dot products and polynomial
    convolutions sum many products exactly before a *single* outward rounding.
    """
    # Sign-aware formulas avoid four large integer products in common cases.
    if alo >= 0:
        if blo >= 0:
            return alo*blo, ahi*bhi
        if bhi <= 0:
            return ahi*blo, alo*bhi
        return ahi*blo, ahi*bhi
    if ahi <= 0:
        if blo >= 0:
            return alo*bhi, ahi*blo
        if bhi <= 0:
            return ahi*bhi, alo*blo
        return alo*bhi, alo*blo
    if blo >= 0:
        return alo*bhi, ahi*bhi
    if bhi <= 0:
        return ahi*blo, alo*blo
    p1=alo*bhi; p2=ahi*blo; p3=alo*blo; p4=ahi*bhi
    return min(p1,p2), max(p3,p4)


def _round_num_bounds_raw(low_num: int, high_num: int, bits: int) -> tuple[int,int]:
    """Round product-numerator bounds from scale 2**(2*bits) to 2**bits."""
    scale = 1 << bits
    return low_num // scale, _ceildiv(high_num, scale)


def _mul_bounds_raw(alo: int, ahi: int, blo: int, bhi: int, bits: int) -> tuple[int,int]:
    """Outward product bounds for same-grid integer interval endpoints."""
    return _round_num_bounds_raw(*_mul_num_bounds_raw(alo,ahi,blo,bhi),bits)


def _square_bounds_raw(lo: int, hi: int, bits: int) -> tuple[int,int]:
    scale=1 << bits
    if lo <= 0 <= hi:
        low_num=0
    else:
        low_num=min(lo*lo,hi*hi)
    high_num=max(lo*lo,hi*hi)
    return low_num // scale, _ceildiv(high_num,scale)


@dataclass(frozen=True, slots=True)
class Interval:
    """Closed interval [lo/2**bits, hi/2**bits]."""
    lo: int
    hi: int
    bits: int = 128

    def __post_init__(self):
        b = _bits(self.bits)
        if type(self.lo) is not int or type(self.hi) is not int:
            if isinstance(self.lo, bool) or isinstance(self.hi, bool) or not isinstance(self.lo, Integral) or not isinstance(self.hi, Integral):
                raise TypeError('endpoints must be integers')
        if self.lo > self.hi:
            raise ValueError('lower endpoint exceeds upper endpoint')
        object.__setattr__(self, 'bits', b)

    @classmethod
    def point(cls, value, bits=128):
        bits = _bits(bits)
        x = _fraction(value)
        scale = 1 << bits
        return cls(_floor_scaled(x, scale), _ceil_scaled(x, scale), bits)

    @classmethod
    def bounds(cls, lower, upper, bits=128):
        bits = _bits(bits)
        a = _fraction(lower)
        b = _fraction(upper)
        if a > b:
            raise ValueError('lower bound exceeds upper bound')
        scale = 1 << bits
        return cls(_floor_scaled(a, scale), _ceil_scaled(b, scale), bits)

    @property
    def lower(self):
        return Fraction(self.lo, 1 << self.bits)

    @property
    def upper(self):
        return Fraction(self.hi, 1 << self.bits)

    @property
    def width(self):
        return Fraction(self.hi - self.lo, 1 << self.bits)

    @property
    def midpoint(self):
        return Fraction(self.lo + self.hi, 2 << self.bits)

    @property
    def magnitude(self):
        return Fraction(max(abs(self.lo), abs(self.hi)), 1 << self.bits)

    @property
    def mignitude(self):
        if self.lo <= 0 <= self.hi:
            return Fraction(0)
        return Fraction(min(abs(self.lo), abs(self.hi)), 1 << self.bits)

    @property
    def relative_diameter(self):
        m = self.mignitude
        if m == 0:
            return None
        return self.width / m

    def contains(self, value):
        x = _fraction(value)
        s = 1 << self.bits
        return self.lo * x.denominator <= x.numerator * s <= self.hi * x.denominator

    def contains_interval(self, other):
        y = self._other(other)
        return self.lo <= y.lo and y.hi <= self.hi

    def strictly_contains_interval(self, other):
        y = self._other(other)
        return self.lo < y.lo and y.hi < self.hi

    def hull(self, other):
        y = self._other(other)
        return _new_interval(min(self.lo, y.lo), max(self.hi, y.hi), self.bits)

    union = hull

    def bisect(self):
        mid = (self.lower + self.upper) / 2
        return (Interval.bounds(self.lower, mid, self.bits),
                Interval.bounds(mid, self.upper, self.bits))

    def increase(self, amount):
        a = _fraction(amount)
        if a < 0:
            raise ValueError('increase amount must be nonnegative')
        return Interval.bounds(self.lower-a, self.upper+a, self.bits)

    def blow(self, factor):
        f = abs(_fraction(factor))
        m = self.midpoint
        r = self.width/2
        nr = r * (1 + f)
        return Interval.bounds(m-nr, m+nr, self.bits)

    def scale_power_of_two(self, exponent):
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError('power-of-two exponent must be an integer')
        e = int(exponent)
        if e >= 0:
            return self * (1 << e)
        return self / (1 << (-e))

    def _other(self, other):
        if not isinstance(other, Interval):
            return Interval.point(other, self.bits)
        if other.bits != self.bits:
            raise ValueError('precision mismatch; use rescale(bits) explicitly')
        return other

    def rescale(self, bits):
        bits = _bits(bits)
        if bits >= self.bits:
            shift = bits - self.bits
            return _new_interval(self.lo << shift, self.hi << shift, bits)
        shift = self.bits - bits
        divisor = 1 << shift
        return _new_interval(self.lo // divisor, _ceildiv(self.hi, divisor), bits)

    def __neg__(self):
        return _new_interval(-self.hi, -self.lo, self.bits)

    def __abs__(self):
        if self.lo <= 0 <= self.hi:
            return _new_interval(0, max(-self.lo, self.hi), self.bits)
        if self.hi < 0:
            return -self
        return self

    def __add__(self, other):
        y = self._other(other)
        return _new_interval(self.lo + y.lo, self.hi + y.hi, self.bits)

    __radd__ = __add__

    def __sub__(self, other):
        y = self._other(other)
        return _new_interval(self.lo - y.hi, self.hi - y.lo, self.bits)

    def __rsub__(self, other):
        return self._other(other) - self

    def __mul__(self, other):
        y = self._other(other)
        lo,hi=_mul_bounds_raw(self.lo,self.hi,y.lo,y.hi,self.bits)
        return _new_interval(lo,hi,self.bits)

    __rmul__ = __mul__

    def reciprocal(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError('interval contains zero')
        s2 = 1 << (2*self.bits)
        return _new_interval(s2 // self.hi, _ceildiv(s2, self.lo), self.bits)

    def __truediv__(self, other):
        return self * self._other(other).reciprocal()

    def __rtruediv__(self, other):
        return self._other(other) / self

    def __pow__(self, exponent):
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError('interval exponent must be an integer')
        n = int(exponent)
        if n == 0:
            return Interval.point(1, self.bits)
        if n < 0:
            return (self ** (-n)).reciprocal()
        if n == 2:
            return self.square()
        a, b = self.lower, self.upper
        if n % 2:
            return Interval.bounds(a**n, b**n, self.bits)
        if a <= 0 <= b:
            return Interval.bounds(0, max(abs(a), abs(b))**n, self.bits)
        vals = (a**n, b**n)
        return Interval.bounds(min(vals), max(vals), self.bits)

    def square(self):
        low,high=_square_bounds_raw(self.lo,self.hi,self.bits)
        return _new_interval(low,high,self.bits)

    def sqrt(self):
        if self.lo < 0:
            raise ValueError('sqrt interval includes negative values')
        s = 1 << self.bits
        low = isqrt(self.lo*s)
        high = isqrt(self.hi*s)
        if high*high < self.hi*s:
            high += 1
        return _new_interval(low, high, self.bits)

    def root(self, degree):
        """Certified real integer-degree root. Odd roots support negative inputs."""
        if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 1:
            raise ValueError('root degree must be a positive integer')
        n = int(degree)
        if n == 1:
            return self
        if n == 2:
            return self.sqrt()
        if n % 2 == 0 and self.lo < 0:
            raise ValueError('even root interval includes negative values')
        return _new_interval(
            _scaled_root_floor(self.lo, self.bits, n),
            _scaled_root_ceil(self.hi, self.bits, n),
            self.bits,
        )

    def cbrt(self):
        return self.root(3)

    def pow_real(self, exponent):
        """Certified x**y for strictly positive x using exp(y*log(x))."""
        if self.lo <= 0:
            raise ValueError('real noninteger powers require a strictly positive base interval')
        y = exponent if isinstance(exponent, Interval) else Interval.point(exponent, self.bits)
        if y.bits != self.bits:
            raise ValueError('precision mismatch; use rescale(bits) explicitly')
        return (y * self.log()).exp()

    def exp(self):
        s = 1 << self.bits
        low, _ = _exp_bounds(Fraction(self.lo, s), self.bits)
        _, high = _exp_bounds(Fraction(self.hi, s), self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def expm1(self):
        return self.exp() - 1

    def exp2(self):
        return (self * log2_interval(self.bits)).exp()

    def log(self):
        if self.lo <= 0:
            raise ValueError('log requires a strictly positive interval')
        s = 1 << self.bits
        low, _ = _log_positive_bounds(Fraction(self.lo, s), self.bits)
        _, high = _log_positive_bounds(Fraction(self.hi, s), self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def log1p(self):
        return (self + 1).log()

    def log2(self):
        return self.log() / log2_interval(self.bits)

    def log10(self):
        return self.log() / Interval.point(10, self.bits).log()

    def hypot(self, other):
        y = self._other(other)
        return (self.square() + y.square()).sqrt()

    def atan(self):
        s = 1 << self.bits
        low, _ = _atan_bounds(Fraction(self.lo, s), self.bits)
        _, high = _atan_bounds(Fraction(self.hi, s), self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def asin(self):
        if self.lo < -(1 << self.bits) or self.hi > (1 << self.bits):
            raise ValueError('asin interval must lie in [-1,1]')
        s = 1 << self.bits
        low, _ = _asin_point_bounds(Fraction(self.lo, s), self.bits)
        _, high = _asin_point_bounds(Fraction(self.hi, s), self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def acos(self):
        if self.lo < -(1 << self.bits) or self.hi > (1 << self.bits):
            raise ValueError('acos interval must lie in [-1,1]')
        s = 1 << self.bits
        plo, phi = _pi_bounds(self.bits + 32)
        asin_b_lo, asin_b_hi = _asin_point_bounds(Fraction(self.hi, s), self.bits + 12)
        asin_a_lo, asin_a_hi = _asin_point_bounds(Fraction(self.lo, s), self.bits + 12)
        low = plo/2 - asin_b_hi
        high = phi/2 - asin_a_lo
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def sin(self):
        a, b = self.lower, self.upper
        s = 1 << self.bits
        plo, phi = _pi_bounds(self.bits + max(_magnitude_bits(a), _magnitude_bits(b)) + 48)
        if b - a >= 2*phi:
            return Interval(-s, s, self.bits)

        (sa_lo, sa_hi), _ = _sin_cos_point_bounds(a, self.bits + 16)
        (sb_lo, sb_hi), _ = _sin_cos_point_bounds(b, self.bits + 16)
        lo, hi = min(sa_lo, sb_lo), max(sa_hi, sb_hi)
        for j, _, _ in _quarter_candidates(a, b, self.bits + 16):
            if j % 2 == 0:
                continue
            if j % 4 == 1:
                hi = Fraction(1)
            else:
                lo = Fraction(-1)
        lo, hi = max(Fraction(-1), lo), min(Fraction(1), hi)
        return Interval(_floor_scaled(lo, s), _ceil_scaled(hi, s), self.bits)

    def cos(self):
        a, b = self.lower, self.upper
        s = 1 << self.bits
        plo, phi = _pi_bounds(self.bits + max(_magnitude_bits(a), _magnitude_bits(b)) + 48)
        if b - a >= 2*phi:
            return Interval(-s, s, self.bits)

        _, (ca_lo, ca_hi) = _sin_cos_point_bounds(a, self.bits + 16)
        _, (cb_lo, cb_hi) = _sin_cos_point_bounds(b, self.bits + 16)
        lo, hi = min(ca_lo, cb_lo), max(ca_hi, cb_hi)
        for j, _, _ in _quarter_candidates(a, b, self.bits + 16):
            if j % 2:
                continue
            if j % 4 == 0:
                hi = Fraction(1)
            else:
                lo = Fraction(-1)
        lo, hi = max(Fraction(-1), lo), min(Fraction(1), hi)
        return Interval(_floor_scaled(lo, s), _ceil_scaled(hi, s), self.bits)

    def tan(self):
        a, b = self.lower, self.upper
        if _has_tan_pole(a, b, self.bits + 16):
            raise ValueError('tan interval contains a pole')
        s = 1 << self.bits
        lo, _ = _tan_point_bounds(a, self.bits + 24)
        _, hi = _tan_point_bounds(b, self.bits + 24)
        return Interval(_floor_scaled(lo, s), _ceil_scaled(hi, s), self.bits)

    def sec(self):
        return self.cos().reciprocal()

    def csc(self):
        return self.sin().reciprocal()

    def cot(self):
        return self.cos() / self.sin()

    def sinh(self):
        s = 1 << self.bits
        low, _ = _sinh_point_bounds(self.lower, self.bits)
        _, high = _sinh_point_bounds(self.upper, self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def cosh(self):
        s = 1 << self.bits
        a, b = self.lower, self.upper
        a_lo, a_hi = _cosh_point_bounds(a, self.bits)
        b_lo, b_hi = _cosh_point_bounds(b, self.bits)
        if a <= 0 <= b:
            low = Fraction(1)
        else:
            low = min(a_lo, b_lo)
        high = max(a_hi, b_hi)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def tanh(self):
        s = 1 << self.bits
        low, _ = _tanh_point_bounds(self.lower, self.bits)
        _, high = _tanh_point_bounds(self.upper, self.bits)
        return Interval(_floor_scaled(low, s), _ceil_scaled(high, s), self.bits)

    def sech(self):
        return self.cosh().reciprocal()

    def csch(self):
        return self.sinh().reciprocal()

    def coth(self):
        return self.cosh() / self.sinh()

    def atanh(self):
        """Certified inverse hyperbolic tangent on intervals contained in (-1,1)."""
        scale = 1 << self.bits
        if self.lo <= -scale or self.hi >= scale:
            raise ValueError('atanh interval must lie strictly inside (-1,1)')
        two = Interval.point(2, self.bits)
        one = Interval.point(1, self.bits)
        return ((one + self).log() - (one - self).log()) / two

    def asinh(self):
        """Certified inverse hyperbolic sine, evaluated monotonically at endpoints."""
        work = min(1_000_000, self.bits + 32)
        out = []
        for x, want_lower in ((self.lower, True), (self.upper, False)):
            ax = abs(x)
            p = Interval.point(ax, work)
            val = (p + (p.square() + 1).sqrt()).log()
            if x < 0:
                val = -val
            out.append(val.lower if want_lower else val.upper)
        return Interval.bounds(out[0], out[1], self.bits)

    def acosh(self):
        """Certified inverse hyperbolic cosine on [1,+inf)."""
        scale = 1 << self.bits
        if self.lo < scale:
            raise ValueError('acosh interval must lie in [1,+inf)')
        work = min(1_000_000, self.bits + 32)
        vals = []
        for x, want_lower in ((self.lower, True), (self.upper, False)):
            p = Interval.point(x, work)
            val = (p + (p - 1).sqrt() * (p + 1).sqrt()).log()
            vals.append(val.lower if want_lower else val.upper)
        return Interval.bounds(vals[0], vals[1], self.bits)

    def intersect(self, other):
        y = self._other(other)
        if max(self.lo, y.lo) > min(self.hi, y.hi):
            return None
        return Interval(max(self.lo, y.lo), min(self.hi, y.hi), self.bits)

    def __repr__(self):
        return f'Interval.bounds({str(self.lower)!r}, {str(self.upper)!r}, bits={self.bits})'


@dataclass(frozen=True, slots=True)
class Ball:
    """Midpoint-radius view backed by a certified closed interval."""
    enclosure: Interval

    def __post_init__(self):
        if not isinstance(self.enclosure, Interval):
            raise TypeError('Ball enclosure must be an Interval')

    @classmethod
    def point(cls, value, bits=128):
        return cls(Interval.point(value, bits))

    @classmethod
    def bounds(cls, lower, upper, bits=128):
        return cls(Interval.bounds(lower, upper, bits))

    @property
    def midpoint(self):
        return (self.enclosure.lower + self.enclosure.upper)/2

    @property
    def radius(self):
        return self.enclosure.width/2

    @property
    def lower(self):
        return self.enclosure.lower

    @property
    def upper(self):
        return self.enclosure.upper

    @property
    def bits(self):
        return self.enclosure.bits

    def _other(self, other):
        return other.enclosure if isinstance(other, Ball) else other

    def __neg__(self):
        return Ball(-self.enclosure)

    def __abs__(self):
        return Ball(abs(self.enclosure))

    def __add__(self, other):
        return Ball(self.enclosure + self._other(other))
    __radd__ = __add__

    def __sub__(self, other):
        return Ball(self.enclosure - self._other(other))

    def __rsub__(self, other):
        return Ball(self.enclosure.__rsub__(self._other(other)))

    def __mul__(self, other):
        return Ball(self.enclosure * self._other(other))
    __rmul__ = __mul__

    def __truediv__(self, other):
        return Ball(self.enclosure / self._other(other))

    def __rtruediv__(self, other):
        return Ball(self.enclosure.__rtruediv__(self._other(other)))

    def __pow__(self, exponent):
        return Ball(self.enclosure ** exponent)

    def sqrt(self):
        return Ball(self.enclosure.sqrt())

    def root(self, degree):
        return Ball(self.enclosure.root(degree))

    def cbrt(self):
        return Ball(self.enclosure.cbrt())

    def pow_real(self, exponent):
        return Ball(self.enclosure.pow_real(self._other(exponent)))

    def square(self):
        return Ball(self.enclosure.square())

    def exp(self):
        return Ball(self.enclosure.exp())

    def expm1(self):
        return Ball(self.enclosure.expm1())

    def exp2(self):
        return Ball(self.enclosure.exp2())

    def log(self):
        return Ball(self.enclosure.log())

    def log1p(self):
        return Ball(self.enclosure.log1p())

    def log2(self):
        return Ball(self.enclosure.log2())

    def log10(self):
        return Ball(self.enclosure.log10())

    def hypot(self, other):
        return Ball(self.enclosure.hypot(self._other(other)))

    def sin(self):
        return Ball(self.enclosure.sin())

    def cos(self):
        return Ball(self.enclosure.cos())

    def tan(self):
        return Ball(self.enclosure.tan())

    def sec(self):
        return Ball(self.enclosure.sec())

    def csc(self):
        return Ball(self.enclosure.csc())

    def cot(self):
        return Ball(self.enclosure.cot())

    def atan(self):
        return Ball(self.enclosure.atan())

    def asin(self):
        return Ball(self.enclosure.asin())

    def acos(self):
        return Ball(self.enclosure.acos())

    def sinh(self):
        return Ball(self.enclosure.sinh())

    def cosh(self):
        return Ball(self.enclosure.cosh())

    def tanh(self):
        return Ball(self.enclosure.tanh())

    def sech(self):
        return Ball(self.enclosure.sech())

    def csch(self):
        return Ball(self.enclosure.csch())

    def coth(self):
        return Ball(self.enclosure.coth())

    def atanh(self):
        return Ball(self.enclosure.atanh())

    def asinh(self):
        return Ball(self.enclosure.asinh())

    def acosh(self):
        return Ball(self.enclosure.acosh())


def pi_interval(bits=128) -> Interval:
    """Return a certified enclosure of pi at the requested binary precision."""
    bits = _bits(bits)
    lo, hi = _pi_bounds(bits + 16)
    s = 1 << bits
    return Interval(_floor_scaled(lo, s), _ceil_scaled(hi, s), bits)


def e_interval(bits=128) -> Interval:
    """Return a certified enclosure of Euler's number e."""
    return Interval.point(1, bits).exp()


def log2_interval(bits=128) -> Interval:
    """Return a certified enclosure of log(2)."""
    return Interval.point(2, bits).log()
