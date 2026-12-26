"""Validated dense linear algebra over real intervals and complex rectangles."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

from .core import Interval, _new_interval, _mul_bounds_raw, _mul_num_bounds_raw, _round_num_bounds_raw
from .complex import ComplexBall, _new_complex
from .tuning import interval_midrad_policy
from .fast_matrix import (matmul_int, interval_matmul_block_hull_raw, interval_matmul_midrad_raw,
    complex_interval_matmul_midrad_raw, complex_interval_matmul_signknown_hull_raw,
    complex_signknown_gemm_profitable, interval_midrad_quality)



def _midpoint_numeric(x):
    if isinstance(x, ComplexBall):
        return complex(float(x.real.midpoint), float(x.imag.midpoint))
    return float(x.midpoint)


def _numeric_inverse(A):
    """Floating candidate inverse with partial pivoting, proof-free by design."""
    n=len(A)
    M=[list(r)+[1.0 if i==j else 0.0 for j in range(n)] for i,r in enumerate(A)]
    for k in range(n):
        p=max(range(k,n),key=lambda i: abs(M[i][k]))
        if abs(M[p][k])==0:
            raise ZeroDivisionError('singular midpoint matrix')
        if p!=k:M[k],M[p]=M[p],M[k]
        piv=M[k][k]
        if isinstance(piv,complex):
            if not (math.isfinite(piv.real) and math.isfinite(piv.imag)):
                raise ArithmeticError('nonfinite midpoint inverse pivot')
        elif not math.isfinite(piv):
            raise ArithmeticError('nonfinite midpoint inverse pivot')
        invp=1/piv
        M[k]=[x*invp for x in M[k]]
        for i in range(n):
            if i==k:continue
            f=M[i][k]
            if f==0:continue
            M[i]=[x-f*y for x,y in zip(M[i],M[k])]
    return [r[n:] for r in M]


def _numeric_matmul(A,B):
    if not A or not B:return []
    BT=list(zip(*B))
    return [[sum(x*y for x,y in zip(r,c)) for c in BT] for r in A]


def _point_numeric(x,bits,complex_):
    if complex_:
        z=complex(x)
        return ComplexBall.point(z.real,z.imag,bits)
    return Interval.point(float(x),bits)


def _abs_upper_scalar(x):
    if isinstance(x, ComplexBall):
        return x.abs().upper
    return max(abs(x.lower),abs(x.upper))

def _zero_like(x):
    return ComplexBall.point(0, 0, x.bits) if isinstance(x, ComplexBall) else Interval.point(0, x.bits)


def _one_like(x):
    return ComplexBall.point(1, 0, x.bits) if isinstance(x, ComplexBall) else Interval.point(1, x.bits)


def _coerce(value, sample):
    if isinstance(sample, ComplexBall):
        if isinstance(value, ComplexBall):
            return value
        if isinstance(value, complex):
            return ComplexBall.point(value.real, value.imag, sample.bits)
        return ComplexBall.point(value, 0, sample.bits)
    if isinstance(value, Interval):
        return value
    return Interval.point(value, sample.bits)


def _contains_zero(x):
    if isinstance(x, ComplexBall):
        return x.contains_zero()
    return x.lo <= 0 <= x.hi


def _new_matrix(rows):
    """Construct a Matrix from already-validated homogeneous rows.

    Internal arithmetic uses this to avoid re-coercing and re-validating every
    temporary matrix element. Public Matrix(...) construction is unchanged.
    """
    obj = object.__new__(Matrix)
    object.__setattr__(obj, 'rows', tuple(tuple(r) for r in rows))
    return obj


@dataclass(frozen=True, slots=True)
class Matrix:
    rows: tuple

    def __init__(self, rows, bits: int | None = None, complex_: bool = False):
        raw = [list(r) for r in rows]
        if not raw or not raw[0]:
            raise ValueError('matrix must be nonempty')
        ncols = len(raw[0])
        if any(len(r) != ncols for r in raw):
            raise ValueError('matrix rows must have equal length')
        sample = None
        for r in raw:
            for x in r:
                if isinstance(x, ComplexBall):
                    sample = x
                    break
                if sample is None and isinstance(x, Interval):
                    sample = x
            if isinstance(sample, ComplexBall):
                break
        if bits is None:
            bits = sample.bits if sample is not None else 128
        if complex_ and not isinstance(sample, ComplexBall):
            sample = ComplexBall.point(0, 0, bits)
        if sample is None:
            sample = Interval.point(0, bits)
        out = []
        for r in raw:
            rr = []
            for x in r:
                y = _coerce(x, sample)
                if y.bits != bits:
                    raise ValueError('matrix precision mismatch')
                rr.append(y)
            out.append(tuple(rr))
        object.__setattr__(self, 'rows', tuple(out))

    @classmethod
    def identity(cls, n, bits=128, complex_=False):
        if n < 1:
            raise ValueError('dimension must be positive')
        if complex_:
            z=ComplexBall.point(0,0,bits); o=ComplexBall.point(1,0,bits)
        else:
            z=Interval.point(0,bits); o=Interval.point(1,bits)
        return _new_matrix([[o if i==j else z for j in range(n)] for i in range(n)])

    @property
    def nrows(self):
        return len(self.rows)

    @property
    def ncols(self):
        return len(self.rows[0])

    @property
    def bits(self):
        return self.rows[0][0].bits

    @property
    def is_complex(self):
        return isinstance(self.rows[0][0], ComplexBall)

    @property
    def shape(self):
        return self.nrows, self.ncols

    def __getitem__(self, item):
        if isinstance(item, tuple):
            i, j = item
            return self.rows[i][j]
        return self.rows[item]

    def _coerce_matrix(self, other):
        if not isinstance(other, Matrix):
            raise TypeError('expected Matrix')
        if self.shape != other.shape or self.bits != other.bits or self.is_complex != other.is_complex:
            raise ValueError('matrix shape/representation mismatch')
        return other

    def __neg__(self):
        return _new_matrix([[-x for x in r] for r in self.rows])

    def __add__(self, other):
        b = self._coerce_matrix(other)
        return _new_matrix([[x + y for x, y in zip(ra, rb)] for ra, rb in zip(self.rows, b.rows)])

    def __sub__(self, other):
        b = self._coerce_matrix(other)
        return _new_matrix([[x - y for x, y in zip(ra, rb)] for ra, rb in zip(self.rows, b.rows)])

    def __mul__(self, scalar):
        if isinstance(scalar, Matrix):
            return self.__matmul__(scalar)
        c = _coerce(scalar, self.rows[0][0])
        return _new_matrix([[x*c for x in r] for r in self.rows])

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        c = _coerce(scalar, self.rows[0][0])
        return _new_matrix([[x/c for x in r] for r in self.rows])

    def matmul_block_hull(self, other, *, block=32):
        """Certified exact-hull real interval matrix product using sign blocks.

        Sign-homogeneous blocks are reduced to two exact integer GEMMs; mixed
        blocks use the historical sign-aware scalar interval hull.  The output
        is therefore not widened relative to the standard rectangular product.
        """
        if not isinstance(other,Matrix) or self.is_complex or other.is_complex:
            raise TypeError('matmul_block_hull currently supports real interval matrices')
        if self.ncols!=other.nrows or self.bits!=other.bits:
            raise ValueError('incompatible matrix product')
        bits=self.bits
        alo=[[x.lo for x in r] for r in self.rows]; ahi=[[x.hi for x in r] for r in self.rows]
        blo=[[x.lo for x in r] for r in other.rows]; bhi=[[x.hi for x in r] for r in other.rows]
        lo,hi=interval_matmul_block_hull_raw(alo,ahi,blo,bhi,block=block)
        roundnum=_round_num_bounds_raw
        return _new_matrix([[_new_interval(*roundnum(lo[i][j],hi[i][j],bits),bits)
                             for j in range(other.ncols)] for i in range(self.nrows)])

    def matmul_complex_signknown_hull(self, other):
        """Exact rectangular-complex hull for non-crossing component intervals."""
        if not isinstance(other,Matrix) or not self.is_complex or not other.is_complex:
            raise TypeError('complex sign-known hull requires complex interval matrices')
        if self.ncols != other.nrows or self.bits != other.bits:
            raise ValueError('incompatible matrix product')
        bits=self.bits; den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
        arlo=[[x.real.lo for x in r] for r in self.rows]; arhi=[[x.real.hi for x in r] for r in self.rows]
        ailo=[[x.imag.lo for x in r] for r in self.rows]; aihi=[[x.imag.hi for x in r] for r in self.rows]
        brlo=[[x.real.lo for x in r] for r in other.rows]; brhi=[[x.real.hi for x in r] for r in other.rows]
        bilo=[[x.imag.lo for x in r] for r in other.rows]; bihi=[[x.imag.hi for x in r] for r in other.rows]
        rlo,rhi,ilo,ihi=complex_interval_matmul_signknown_hull_raw(
            arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
        return _new_matrix([[_new_complex(_new_interval(rlo[i][j]//den,cdiv(rhi[i][j]),bits),
                                          _new_interval(ilo[i][j]//den,cdiv(ihi[i][j]),bits))
                             for j in range(other.ncols)] for i in range(self.nrows)])

    def matmul_midrad(self, other):
        """Certified midpoint-radius matrix product.

        This path converts interval entries to doubled midpoint/radius integers,
        performs exact integer matrix products, and rounds outward once.  It is
        rigorous for arbitrary interval widths, although very broad boxes can
        be wider than the pairwise rectangular hull used by ``@``'s fallback.
        """
        if not isinstance(other,Matrix):
            raise TypeError('expected Matrix')
        if self.ncols != other.nrows or self.bits != other.bits or self.is_complex != other.is_complex:
            raise ValueError('incompatible matrix product')
        bits=self.bits; den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
        if not self.is_complex:
            alo=[[x.lo for x in r] for r in self.rows]; ahi=[[x.hi for x in r] for r in self.rows]
            blo=[[x.lo for x in r] for r in other.rows]; bhi=[[x.hi for x in r] for r in other.rows]
            lo,hi=interval_matmul_midrad_raw(alo,ahi,blo,bhi)
            return _new_matrix([[_new_interval(lo[i][j]//den,cdiv(hi[i][j]),bits)
                                 for j in range(other.ncols)] for i in range(self.nrows)])
        arlo=[[x.real.lo for x in r] for r in self.rows]; arhi=[[x.real.hi for x in r] for r in self.rows]
        ailo=[[x.imag.lo for x in r] for r in self.rows]; aihi=[[x.imag.hi for x in r] for r in self.rows]
        brlo=[[x.real.lo for x in r] for r in other.rows]; brhi=[[x.real.hi for x in r] for r in other.rows]
        bilo=[[x.imag.lo for x in r] for r in other.rows]; bihi=[[x.imag.hi for x in r] for r in other.rows]
        rlo,rhi,ilo,ihi=complex_interval_matmul_midrad_raw(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
        return _new_matrix([[_new_complex(_new_interval(rlo[i][j]//den,cdiv(rhi[i][j]),bits),
                                          _new_interval(ilo[i][j]//den,cdiv(ihi[i][j]),bits))
                             for j in range(other.ncols)] for i in range(self.nrows)])

    def _midrad_auto_ok(self, other):
        """Conservative accuracy/performance gate for automatic midpoint-radius GEMM."""
        min_dim,ratio_den=interval_midrad_policy(12,8)
        if min(self.nrows,self.ncols,other.ncols) < min_dim:
            return False
        if not self.is_complex:
            alo=[[x.lo for x in r] for r in self.rows]; ahi=[[x.hi for x in r] for r in self.rows]
            blo=[[x.lo for x in r] for r in other.rows]; bhi=[[x.hi for x in r] for r in other.rows]
            r,c=interval_midrad_quality(alo,ahi,blo,bhi)
            return c>0 and r*ratio_den <= c
        rmax=cmax=0
        for M in (self,other):
            for row in M.rows:
                for x in row:
                    for z in (x.real,x.imag):
                        rmax=max(rmax,z.hi-z.lo); cmax=max(cmax,abs(z.lo+z.hi))
        return cmax>0 and rmax*ratio_den <= cmax

    def __matmul__(self, other):
        if isinstance(other, Matrix):
            if self.ncols != other.nrows or self.bits != other.bits or self.is_complex != other.is_complex:
                raise ValueError('incompatible matrix product')
            arows=self.rows; brows=other.rows; inner=self.ncols; out_cols=other.ncols; bits=self.bits
            data=[]
            # Exact dyadic point matrices admit a much faster integer kernel.
            # The raw product is exact at scale 2**(2*bits), and every output
            # component is outward-rounded only once afterward.  Square large
            # matrices may use Strassen; interval-valued entries fall through
            # to the rigorous hull kernel below.
            roundnum=_round_num_bounds_raw
            if self.is_complex:
                exact_points=(all(x.real.lo==x.real.hi and x.imag.lo==x.imag.hi for r in arows for x in r) and
                              all(x.real.lo==x.real.hi and x.imag.lo==x.imag.hi for r in brows for x in r))
                if exact_points:
                    ar=[[x.real.lo for x in r] for r in arows]; ai=[[x.imag.lo for x in r] for r in arows]
                    br=[[x.real.lo for x in r] for r in brows]; bi=[[x.imag.lo for x in r] for r in brows]
                    if all(x==0 for r in ai for x in r) and all(x==0 for r in bi for x in r):
                        rr=matmul_int(ar,br); ii=[[0]*out_cols for _ in range(self.nrows)]
                    else:
                        rr0=matmul_int(ar,br); ii0=matmul_int(ai,bi)
                        aps=[[x+y for x,y in zip(r,s)] for r,s in zip(ar,ai)]
                        bps=[[x+y for x,y in zip(r,s)] for r,s in zip(br,bi)]
                        ss=matmul_int(aps,bps)
                        rr=[[rr0[i][j]-ii0[i][j] for j in range(out_cols)] for i in range(self.nrows)]
                        ii=[[ss[i][j]-rr0[i][j]-ii0[i][j] for j in range(out_cols)] for i in range(self.nrows)]
                    for i in range(self.nrows):
                        row=[]
                        for j in range(out_cols):
                            rl,rh=roundnum(rr[i][j],rr[i][j],bits); il,ih=roundnum(ii[i][j],ii[i][j],bits)
                            row.append(_new_complex(_new_interval(rl,rh,bits),_new_interval(il,ih,bits)))
                        data.append(row)
                    return _new_matrix(data)
            else:
                exact_points=(all(x.lo==x.hi for r in arows for x in r) and all(x.lo==x.hi for r in brows for x in r))
                if exact_points:
                    raw=matmul_int([[x.lo for x in r] for r in arows],[[x.lo for x in r] for r in brows])
                    return _new_matrix([[_new_interval(*roundnum(v,v,bits),bits) for v in r] for r in raw])
            # Exact-hull sign-block acceleration. At moderate/large real
            # dimensions the block algorithm is at least competitive even for
            # mixed signs, and it preserves the historical rectangular hull
            # exactly. At smaller dimensions it is used only when the whole
            # operands are sign-homogeneous.
            if not self.is_complex and min(self.nrows,self.ncols,other.ncols) >= 12:
                dim=min(self.nrows,self.ncols,other.ncols)
                if dim >= 32:
                    return self.matmul_block_hull(other)
                alo=[[x.lo for x in r] for r in arows]; ahi=[[x.hi for x in r] for r in arows]
                blo=[[x.lo for x in r] for r in brows]; bhi=[[x.hi for x in r] for r in brows]
                def _sgn(lo,hi):
                    pos=all(x>=0 for r in lo for x in r); neg=all(x<=0 for r in hi for x in r)
                    return 1 if pos else (-1 if neg else 0)
                if _sgn(alo,ahi) and _sgn(blo,bhi):
                    return self.matmul_block_hull(other)
            # Midpoint-radius acceleration remains available automatically for
            # complex interval matrices where sign-block decomposition is not
            # directly applicable. Real callers may request it explicitly.
            if self.is_complex and self._midrad_auto_ok(other):
                arlo=[[x.real.lo for x in r] for r in arows]; arhi=[[x.real.hi for x in r] for r in arows]
                ailo=[[x.imag.lo for x in r] for r in arows]; aihi=[[x.imag.hi for x in r] for r in arows]
                brlo=[[x.real.lo for x in r] for r in brows]; brhi=[[x.real.hi for x in r] for r in brows]
                bilo=[[x.imag.lo for x in r] for r in brows]; bihi=[[x.imag.hi for x in r] for r in brows]
                signknown=(all(not (l<0<h) for L,H in ((arlo,arhi),(ailo,aihi),(brlo,brhi),(bilo,bihi))
                               for rl,rh in zip(L,H) for l,h in zip(rl,rh)))
                if signknown and complex_signknown_gemm_profitable(
                        arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
                    rlo,rhi,ilo,ihi=complex_interval_matmul_signknown_hull_raw(
                        arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi)
                    den=4*(1<<bits); cdiv=lambda x:-((-x)//den)
                    return _new_matrix([[_new_complex(
                        _new_interval(rlo[i][j]//den,cdiv(rhi[i][j]),bits),
                        _new_interval(ilo[i][j]//den,cdiv(ihi[i][j]),bits))
                        for j in range(out_cols)] for i in range(self.nrows)])
                return self.matmul_midrad(other)
            # Dense hot path: transpose B once and accumulate exact product
            # numerators at scale 2**(2*bits).  Each output component is rounded
            # outward only once after the full dot product.  This is rigorous,
            # tighter than termwise rounding, and removes O(n^3) big-int divides.
            mulnum=_mul_num_bounds_raw; roundnum=_round_num_bounds_raw
            if self.is_complex:
                # Common spectral/root case: matrices are represented as complex
                # rectangles but every imaginary component is exactly zero.  Use
                # one real interval product instead of four per scalar multiply.
                real_only=(all(x.imag.lo==0 and x.imag.hi==0 for r in arows for x in r) and
                           all(x.imag.lo==0 and x.imag.hi==0 for r in brows for x in r))
                if real_only:
                    araw=tuple(tuple((x.real.lo,x.real.hi) for x in r) for r in arows)
                    bcols=tuple(tuple((brows[k][j].real.lo,brows[k][j].real.hi) for k in range(inner)) for j in range(out_cols))
                    zi=_new_interval(0,0,bits)
                    for ra in araw:
                        row=[]
                        for cb in bcols:
                            lo_n=hi_n=0
                            for a,b in zip(ra,cb):
                                pl,ph=mulnum(a[0],a[1],b[0],b[1]); lo_n+=pl; hi_n+=ph
                            lo,hi=roundnum(lo_n,hi_n,bits)
                            row.append(_new_complex(_new_interval(lo,hi,bits),zi))
                        data.append(row)
                else:
                    araw=tuple(tuple((x.real.lo,x.real.hi,x.imag.lo,x.imag.hi) for x in r) for r in arows)
                    bcols=tuple(tuple((brows[k][j].real.lo,brows[k][j].real.hi,
                                       brows[k][j].imag.lo,brows[k][j].imag.hi)
                                      for k in range(inner)) for j in range(out_cols))
                    for ra in araw:
                        row=[]
                        for cb in bcols:
                            rlo_n=rhi_n=ilo_n=ihi_n=0
                            for a,b in zip(ra,cb):
                                arl,arh,ail,aih=a; brl,brh,bil,bih=b
                                p1l,p1h=mulnum(arl,arh,brl,brh)
                                p2l,p2h=mulnum(ail,aih,bil,bih)
                                p3l,p3h=mulnum(arl,arh,bil,bih)
                                p4l,p4h=mulnum(ail,aih,brl,brh)
                                rlo_n += p1l-p2h; rhi_n += p1h-p2l
                                ilo_n += p3l+p4l; ihi_n += p3h+p4h
                            rlo,rhi=roundnum(rlo_n,rhi_n,bits)
                            ilo,ihi=roundnum(ilo_n,ihi_n,bits)
                            row.append(_new_complex(_new_interval(rlo,rhi,bits),_new_interval(ilo,ihi,bits)))
                        data.append(row)
            else:
                araw=tuple(tuple((x.lo,x.hi) for x in r) for r in arows)
                bcols=tuple(tuple((brows[k][j].lo,brows[k][j].hi) for k in range(inner)) for j in range(out_cols))
                for ra in araw:
                    row=[]
                    for cb in bcols:
                        lo_n=hi_n=0
                        for a,b in zip(ra,cb):
                            pl,ph=mulnum(a[0],a[1],b[0],b[1])
                            lo_n += pl; hi_n += ph
                        lo,hi=roundnum(lo_n,hi_n,bits)
                        row.append(_new_interval(lo,hi,bits))
                    data.append(row)
            return _new_matrix(data)
        # vector
        v=list(other)
        if len(v)!=self.ncols:
            raise ValueError('vector length mismatch')
        sample=self.rows[0][0]; v=[_coerce(x,sample) for x in v]; bits=self.bits
        out=[]; mulnum=_mul_num_bounds_raw; roundnum=_round_num_bounds_raw
        if self.is_complex:
            vb=tuple((b.real.lo,b.real.hi,b.imag.lo,b.imag.hi) for b in v)
            for ra0 in self.rows:
                rlo_n=rhi_n=ilo_n=ihi_n=0
                for a0,b in zip(ra0,vb):
                    arl,arh,ail,aih=a0.real.lo,a0.real.hi,a0.imag.lo,a0.imag.hi
                    brl,brh,bil,bih=b
                    p1l,p1h=mulnum(arl,arh,brl,brh); p2l,p2h=mulnum(ail,aih,bil,bih)
                    p3l,p3h=mulnum(arl,arh,bil,bih); p4l,p4h=mulnum(ail,aih,brl,brh)
                    rlo_n += p1l-p2h; rhi_n += p1h-p2l
                    ilo_n += p3l+p4l; ihi_n += p3h+p4h
                rlo,rhi=roundnum(rlo_n,rhi_n,bits); ilo,ihi=roundnum(ilo_n,ihi_n,bits)
                out.append(_new_complex(_new_interval(rlo,rhi,bits),_new_interval(ilo,ihi,bits)))
        else:
            vb=tuple((b.lo,b.hi) for b in v)
            for ra0 in self.rows:
                lo_n=hi_n=0
                for a0,b in zip(ra0,vb):
                    pl,ph=mulnum(a0.lo,a0.hi,b[0],b[1]); lo_n += pl; hi_n += ph
                lo,hi=roundnum(lo_n,hi_n,bits); out.append(_new_interval(lo,hi,bits))
        return out

    def transpose(self):
        return _new_matrix([[self.rows[i][j] for i in range(self.nrows)] for j in range(self.ncols)])

    T = property(transpose)

    def conjugate_transpose(self):
        if not self.is_complex:
            return self.transpose()
        return _new_matrix([[self.rows[i][j].conjugate() for i in range(self.nrows)] for j in range(self.ncols)])

    def trace(self):
        if self.nrows != self.ncols:
            raise ValueError('trace requires a square matrix')
        acc = self.rows[0][0]
        for i in range(1, self.nrows):
            acc = acc + self.rows[i][i]
        return acc

    def _eliminate(self, rhs=None):
        if self.nrows != self.ncols:
            raise ValueError('elimination requires a square matrix')
        n = self.nrows
        a = [list(r) for r in self.rows]
        b = None if rhs is None else [list(r) for r in rhs]
        swaps = 0
        pivots = []
        for k in range(n):
            pivot_row = next((i for i in range(k, n) if not _contains_zero(a[i][k])), None)
            if pivot_row is None:
                raise ZeroDivisionError('no certifiably nonzero pivot; matrix may be singular or enclosure too wide')
            if pivot_row != k:
                a[k], a[pivot_row] = a[pivot_row], a[k]
                if b is not None:
                    b[k], b[pivot_row] = b[pivot_row], b[k]
                swaps += 1
            pivot = a[k][k]
            pivots.append(pivot)
            for i in range(k+1, n):
                factor = a[i][k] / pivot
                a[i][k] = _zero_like(pivot)
                for j in range(k+1, n):
                    a[i][j] = a[i][j] - factor*a[k][j]
                if b is not None:
                    for j in range(len(b[0])):
                        b[i][j] = b[i][j] - factor*b[k][j]
        return a, b, swaps, pivots

    def determinant(self):
        a, _, swaps, pivots = self._eliminate()
        det = _one_like(self.rows[0][0])
        for p in pivots:
            det = det*p
        return -det if swaps % 2 else det

    def solve(self, rhs):
        """Certified Gaussian solve. rhs may be a vector or a Matrix."""
        if self.nrows != self.ncols:
            raise ValueError('solve requires a square matrix')
        n = self.nrows
        vector = not isinstance(rhs, Matrix)
        if vector:
            vals = list(rhs)
            if len(vals) != n:
                raise ValueError('right-hand vector length mismatch')
            rhs_rows = [[_coerce(vals[i], self.rows[0][0])] for i in range(n)]
        else:
            if rhs.nrows != n or rhs.bits != self.bits or rhs.is_complex != self.is_complex:
                raise ValueError('right-hand matrix mismatch')
            rhs_rows = [list(r) for r in rhs.rows]
        a, b, _, _ = self._eliminate(rhs_rows)
        m = len(b[0])
        x = [[_zero_like(self.rows[0][0]) for _ in range(m)] for _ in range(n)]
        for i in range(n-1, -1, -1):
            if _contains_zero(a[i][i]):
                raise ZeroDivisionError('back-substitution pivot contains zero')
            for col in range(m):
                s = b[i][col]
                for j in range(i+1, n):
                    s = s - a[i][j]*x[j][col]
                x[i][col] = s / a[i][i]
        if vector:
            return [x[i][0] for i in range(n)]
        return Matrix(x, bits=self.bits, complex_=self.is_complex)

    def _slice(self, r0, r1, c0, c1):
        return _new_matrix([list(r[c0:c1]) for r in self.rows[r0:r1]])

    def solve_recursive(self, rhs, *, cutoff=8):
        """Certified recursive block solve using Schur complements.

        This is an exact interval-algebra identity, not an approximate solver.
        It is mainly a parity/reference path for large structured systems.  If
        a leading block cannot be certified invertible, the method falls back
        to the classical pivoted interval elimination for the whole system.
        """
        if self.nrows != self.ncols:
            raise ValueError('solve requires a square matrix')
        n=self.nrows; vector=not isinstance(rhs,Matrix)
        if vector:
            vals=list(rhs)
            if len(vals)!=n: raise ValueError('right-hand vector length mismatch')
            B=_new_matrix([[_coerce(vals[i],self.rows[0][0])] for i in range(n)])
        else:
            if rhs.nrows!=n or rhs.bits!=self.bits or rhs.is_complex!=self.is_complex:
                raise ValueError('right-hand matrix mismatch')
            B=rhs
        if n<=max(2,int(cutoff)):
            X=self.solve(B)
            return [X[i,0] for i in range(n)] if vector else X
        k=n//2
        A11=self._slice(0,k,0,k); A12=self._slice(0,k,k,n)
        A21=self._slice(k,n,0,k); A22=self._slice(k,n,k,n)
        B1=B._slice(0,k,0,B.ncols); B2=B._slice(k,n,0,B.ncols)
        try:
            Y=A11.solve_recursive(B1,cutoff=cutoff)
            Z=A11.solve_recursive(A12,cutoff=cutoff)
            S=A22-(A21@Z)
            R2=B2-(A21@Y)
            X2=S.solve_recursive(R2,cutoff=cutoff)
            X1=Y-(Z@X2)
            rows=[list(r) for r in X1.rows]+[list(r) for r in X2.rows]
            X=_new_matrix(rows)
        except (ZeroDivisionError,ArithmeticError,ValueError):
            X=self.solve(B)
        return [X[i,0] for i in range(n)] if vector else X

    def inverse_recursive(self, *, cutoff=8):
        if self.nrows != self.ncols:
            raise ValueError('inverse requires a square matrix')
        return self.solve_recursive(Matrix.identity(self.nrows,bits=self.bits,complex_=self.is_complex),cutoff=cutoff)

    def solve_fast(self, rhs, *, return_certificate=False):
        """Verified fast solve by a dyadic preconditioner and Neumann bound.

        A floating midpoint inverse is only a candidate.  It is quantized to
        exact dyadic point entries ``R`` and then the interval matrix

            C = I - R A

        is formed rigorously.  If ``gamma = ||C||_inf < 1``, then ``RA`` is
        invertible and the correction equation ``d = e + C d`` is a contraction.
        For each right-hand side,

            ||d||_inf <= ||e||_inf / (1-gamma),
            e = R (b - A x0).

        The returned boxes therefore contain the unique solution for every
        matrix/right-hand-side represented by the input intervals.  Failure of
        the contraction is explicit and callers may fall back to Gaussian
        elimination.
        """
        if self.nrows != self.ncols:
            raise ValueError('solve requires a square matrix')
        n=self.nrows; vector=not isinstance(rhs,Matrix)
        if vector:
            vals=list(rhs)
            if len(vals)!=n: raise ValueError('right-hand vector length mismatch')
            rhs_rows=[[_coerce(vals[i],self.rows[0][0])] for i in range(n)]
            B=_new_matrix(rhs_rows)
        else:
            if rhs.nrows!=n or rhs.bits!=self.bits or rhs.is_complex!=self.is_complex:
                raise ValueError('right-hand matrix mismatch')
            B=rhs
        Amid=[[_midpoint_numeric(x) for x in r] for r in self.rows]
        Rf=_numeric_inverse(Amid)
        Bmid=[[_midpoint_numeric(x) for x in r] for r in B.rows]
        Xf=_numeric_matmul(Rf,Bmid)
        bits=self.bits; cx=self.is_complex
        R=_new_matrix([[_point_numeric(x,bits,cx) for x in r] for r in Rf])
        X0=_new_matrix([[_point_numeric(x,bits,cx) for x in r] for r in Xf])
        I=Matrix.identity(n,bits=bits,complex_=cx)
        C=I-(R@self)
        gamma=C.norm_inf_upper()
        if not gamma < 1:
            raise ArithmeticError('fast solve contraction failed: ||I-RA||_inf >= 1')
        E=R@(B-(self@X0))
        denom=Fraction(1)-gamma
        radii=[]
        for j in range(B.ncols):
            eta=max((_abs_upper_scalar(E[i,j]) for i in range(n)),default=Fraction(0))
            radii.append(eta/denom)
        out=[]
        for i in range(n):
            row=[]
            for j in range(B.ncols):
                r=radii[j]; x=X0[i,j]
                if cx:
                    row.append(ComplexBall.bounds(x.real.lower-r,x.real.upper+r,
                                                  x.imag.lower-r,x.imag.upper+r,bits))
                else:
                    row.append(Interval.bounds(x.lower-r,x.upper+r,bits))
            out.append(row)
        result=_new_matrix(out)
        final=[result[i,0] for i in range(n)] if vector else result
        if return_certificate:
            return final, {'gamma':gamma,'radii':tuple(radii),'preconditioner':R,'center':X0}
        return final

    def solve_auto(self, rhs):
        """Measured certified solver dispatch with conservative fallbacks."""
        n=self.nrows
        if n < 12:
            return self.solve(rhs)
        # Recursive Schur complements reduce object-level cubic overhead on the
        # validated CPython host. The recursive method itself falls back to the
        # pivoted Gaussian solver if a leading block is not certifiably invertible.
        if n >= 12:
            return self.solve_recursive(rhs,cutoff=8)
        try:
            return self.solve_fast(rhs)
        except (ArithmeticError,ZeroDivisionError,OverflowError,ValueError):
            return self.solve(rhs)

    def inverse_fast(self, *, return_certificate=False):
        if self.nrows != self.ncols:
            raise ValueError('inverse requires a square matrix')
        return self.solve_fast(Matrix.identity(self.nrows,bits=self.bits,complex_=self.is_complex),
                               return_certificate=return_certificate)

    def inverse_auto(self):
        if self.nrows != self.ncols:
            raise ValueError('inverse requires a square matrix')
        if self.nrows >= 12:
            return self.inverse_recursive(cutoff=8)
        return self.inverse()

    def inverse(self):
        if self.nrows != self.ncols:
            raise ValueError('inverse requires a square matrix')
        return self.solve(Matrix.identity(self.nrows, bits=self.bits, complex_=self.is_complex))



    def characteristic_polynomial(self):
        """Certified characteristic polynomial via Faddeev-LeVerrier.

        Returns coefficients in the package Polynomial convention (ascending
        powers).  Interval dependency may widen coefficients but inclusion is
        preserved.
        """
        if self.nrows != self.ncols:
            raise ValueError('characteristic polynomial requires a square matrix')
        from .polynomial import Polynomial
        n = self.nrows
        I = Matrix.identity(n, bits=self.bits, complex_=self.is_complex)
        B = I
        coeff_desc = [self.rows[0][0] * 0 + 1]  # leading coefficient 1
        for k in range(1, n + 1):
            AB = self @ B
            ck = -(AB.trace() / k)
            coeff_desc.append(ck)
            B = AB + I * ck
        return Polynomial(list(reversed(coeff_desc)), bits=self.bits, complex_=self.is_complex)

    def gershgorin(self):
        """Return certified Gershgorin enclosures.

        Real matrices return real intervals [center-r, center+r]. Complex
        matrices return (center_box, radius_upper) pairs representing discs.
        Every eigenvalue is contained in the union of these sets.
        """
        if self.nrows != self.ncols:
            raise ValueError('Gershgorin bounds require a square matrix')
        discs=[]
        for i in range(self.nrows):
            radius=0
            for j in range(self.ncols):
                if i==j: continue
                x=self[i,j]
                if isinstance(x, ComplexBall):
                    radius += x.abs().upper
                else:
                    radius += max(abs(x.lower), abs(x.upper))
            c=self[i,i]
            if isinstance(c, ComplexBall):
                discs.append((c, radius))
            else:
                discs.append(Interval.bounds(c.lower-radius, c.upper+radius, self.bits))
        return discs

    def norm_inf_upper(self):
        """Exact rational upper bound for the induced infinity norm."""
        bounds = []
        for i in range(self.nrows):
            total = 0
            for j in range(self.ncols):
                x = self[i,j]
                if isinstance(x, ComplexBall):
                    total += x.abs().upper
                else:
                    total += max(abs(x.lower), abs(x.upper))
            bounds.append(total)
        return max(bounds, default=0)

    def exp(self, guard_bits=12, max_terms=10000):
        """Certified matrix exponential by Taylor series with a norm tail bound."""
        if self.nrows != self.ncols:
            raise ValueError('matrix exponential requires a square matrix')
        from fractions import Fraction
        n = self.nrows
        I = Matrix.identity(n, bits=self.bits, complex_=self.is_complex)
        total = I
        term = I
        M = self.norm_inf_upper()
        if M == 0:
            return I
        target = Fraction(1, 1 << min(1_000_000, self.bits + guard_bits))
        scalar_term = Fraction(1)
        tail = None
        for k in range(1, max_terms + 1):
            term = (term @ self) / k
            total = total + term
            scalar_term = scalar_term * M / k
            # Tail after k terms.  If M/(k+2)<1, subsequent term ratios are
            # bounded by q=M/(k+2), hence geometric domination.
            q = M / (k + 2)
            next_scalar = scalar_term * M / (k + 1)
            if q < 1:
                tail = next_scalar / (1 - q)
                if tail <= target:
                    break
        else:
            raise ArithmeticError('matrix exponential Taylor series did not converge within max_terms')
        if tail is None:
            raise ArithmeticError('matrix exponential failed to establish a tail bound')
        # ||R||_inf <= tail implies each component magnitude <= tail.
        if self.is_complex:
            data = []
            for i in range(n):
                row = []
                for j in range(n):
                    z = total[i,j]
                    row.append(ComplexBall(
                        Interval.bounds(z.real.lower-tail, z.real.upper+tail, self.bits),
                        Interval.bounds(z.imag.lower-tail, z.imag.upper+tail, self.bits),
                    ))
                data.append(row)
            return Matrix(data, bits=self.bits, complex_=True)
        return Matrix([
            [Interval.bounds(total[i,j].lower-tail, total[i,j].upper+tail, self.bits) for j in range(n)]
            for i in range(n)
        ], bits=self.bits)

    def cholesky(self):
        """Certified lower-triangular Cholesky factor for real SPD interval matrices.

        Success certifies that every pivot expression encountered stays strictly
        positive.  Failure is conservative and does not prove non-SPD.
        """
        if self.is_complex or self.nrows != self.ncols:
            raise ValueError('cholesky requires a square real matrix')
        n=self.nrows
        z=Interval.point(0,self.bits)
        L=[[z for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(i+1):
                acc=self[i,j]
                for k in range(j): acc=acc-L[i][k]*L[j][k]
                if i==j:
                    if acc.lower<=0: raise ValueError('matrix is not certifiably positive definite')
                    L[i][j]=acc.sqrt()
                else:
                    L[i][j]=acc/L[j][j]
        return Matrix(L,bits=self.bits)

    def ldlt(self):
        """Certified LDL^T factorization for a real symmetric matrix with nonzero pivots."""
        if self.is_complex or self.nrows!=self.ncols:
            raise ValueError('ldlt requires a square real matrix')
        n=self.nrows; z=Interval.point(0,self.bits); one=Interval.point(1,self.bits)
        L=[[z for _ in range(n)] for _ in range(n)]; D=[z for _ in range(n)]
        for i in range(n): L[i][i]=one
        for j in range(n):
            d=self[j,j]
            for k in range(j): d=d-L[j][k].square()*D[k]
            if d.lo<=0<=d.hi: raise ZeroDivisionError('LDL pivot contains zero')
            D[j]=d
            for i in range(j+1,n):
                v=self[i,j]
                for k in range(j): v=v-L[i][k]*L[j][k]*D[k]
                L[i][j]=v/D[j]
        return Matrix(L,bits=self.bits), tuple(D)

    def exact_point_eigenvalue_intervals(self, bits=None):
        """Exact real eigenvalue isolation for a rational point matrix.

        The matrix must be real and every entry must be an exact point interval.
        For a symmetric matrix all characteristic roots are real; Sturm isolation
        then gives certified pairwise isolating rational intervals.
        """
        if self.is_complex or self.nrows!=self.ncols:
            raise ValueError('requires a square real matrix')
        from fractions import Fraction
        from .polynomial import isolate_real_roots
        n=self.nrows
        A=[]
        for i in range(n):
            row=[]
            for j in range(n):
                x=self[i,j]
                if x.lower!=x.upper: raise ValueError('matrix entries must be exact point intervals')
                row.append(Fraction(x.lower))
            A.append(row)
        # Check exact symmetry so the all-real-root premise is explicit.
        if any(A[i][j]!=A[j][i] for i in range(n) for j in range(n)):
            raise ValueError('exact point eigenvalue isolation currently requires symmetry')
        B=[[Fraction(int(i==j)) for j in range(n)] for i in range(n)]
        coeff_desc=[Fraction(1)]
        for k in range(1,n+1):
            AB=[[sum((A[i][t]*B[t][j] for t in range(n)),Fraction(0)) for j in range(n)] for i in range(n)]
            ck=-sum((AB[i][i] for i in range(n)),Fraction(0))/k
            coeff_desc.append(ck)
            B=[[AB[i][j]+(ck if i==j else 0) for j in range(n)] for i in range(n)]
        roots=isolate_real_roots(list(reversed(coeff_desc)),bits=self.bits if bits is None else bits)
        if len(roots)!=n:
            raise ArithmeticError('characteristic polynomial did not yield n distinct real roots; repeated eigenvalues need multiplicity handling')
        return roots

    def certify_eigenpair_residual(self, eigenvalue, vector):
        """Return certified residual A*v-lambda*v and its infinity-norm upper bound.

        This is a verification primitive, not by itself an existence theorem for
        a nearby eigenpair.  It is useful together with isolated eigenvalue boxes.
        """
        lam=_coerce(eigenvalue,self.rows[0][0])
        v=[_coerce(x,self.rows[0][0]) for x in vector]
        if len(v)!=self.ncols: raise ValueError('vector length mismatch')
        Av=self@v
        r=[Av[i]-lam*v[i] for i in range(self.nrows)]
        bound=0
        for x in r:
            bound=max(bound,x.abs().upper if isinstance(x,ComplexBall) else max(abs(x.lower),abs(x.upper)))
        return r,bound

    def __repr__(self):
        return f'Matrix({[list(r) for r in self.rows]!r}, bits={self.bits}, complex_={self.is_complex})'
