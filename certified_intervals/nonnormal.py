"""Krawczyk certification of eigenpairs and invariant pairs for general matrices.

For an n x n complex interval matrix A and an n x k basis X, we solve

    A X - X J = 0,
    X[rows, :] = I_k,

for X and a k x k restriction matrix J.  The normalization removes the basis
change freedom.  An exact Gaussian-rational inverse of the midpoint Jacobian is
used only as a fixed preconditioner.  All residuals and Jacobian ranges in the
Krawczyk operator are evaluated with the package's complex interval arithmetic.

If K(Xbox) is strictly contained in Xbox, the standard Krawczyk theorem proves
existence and uniqueness of the normalized invariant pair inside the box.  When
A itself has interval entries, the inclusion is uniform over the represented
matrix family because the Krawczyk enclosure contains the operator for every
fixed A in that family.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .core import Interval, _new_interval
from .complex import ComplexBall, _new_complex
from .linalg import Matrix, _new_matrix
from ._exact_complex import (
    g, gadd, gsub, gmul, gdiv, giszero, gmat_mul, gmat_inverse, choose_invertible_rows,
)


def _cb(value, bits):
    if isinstance(value, ComplexBall):
        return value if value.bits == bits else value.rescale(bits)
    if isinstance(value, Interval):
        x = value if value.bits == bits else value.rescale(bits)
        return ComplexBall(x, Interval.point(0,bits))
    if isinstance(value, complex):
        return ComplexBall.point(value.real,value.imag,bits)
    if isinstance(value, tuple) and len(value)==2:
        return ComplexBall.point(value[0],value[1],bits)
    return ComplexBall.point(value,0,bits)


def _complex_matrix(M, bits):
    if isinstance(M, Matrix):
        return _new_matrix([[_cb(x,bits) for x in r] for r in M.rows])
    rows=[list(r) for r in M]
    return Matrix([[_cb(x,bits) for x in r] for r in rows],bits=bits,complex_=True)


def _nearest_dyadic_int(x: Fraction, bits: int) -> int:
    """Nearest integer to x*2**bits, with ties toward floor as historically."""
    if type(x) is not Fraction:
        x=Fraction(x)
    num=x.numerator << bits
    q,r=divmod(num,x.denominator)
    if (r << 1) > x.denominator:
        q += 1
    return q

def _nearest_dyadic(x: Fraction, bits: int) -> Fraction:
    return Fraction(_nearest_dyadic_int(x,bits), 1 << bits)


def _midpoint_g(z: ComplexBall):
    return z.real.midpoint, z.imag.midpoint


def _quantize_g(z, bits):
    return _nearest_dyadic(z[0],bits), _nearest_dyadic(z[1],bits)


def _matrix_midpoint_g(M: Matrix):
    return [[_midpoint_g(M[i,j]) for j in range(M.ncols)] for i in range(M.nrows)]


def _gmat_to_point(M, bits):
    # Directly materialize the scaled integer endpoints instead of routing each
    # component through Fraction multiplication + public constructors.
    rows=[]
    for r in M:
        rr=[]
        for z in r:
            re=_nearest_dyadic_int(z[0],bits)
            im=_nearest_dyadic_int(z[1],bits)
            rr.append(_new_complex(_new_interval(re,re,bits),_new_interval(im,im,bits)))
        rows.append(rr)
    return _new_matrix(rows)


def _scaled_gmat_to_point(M, bits):
    """Materialize exact dyadic complex points from integer scaled pairs."""
    return _new_matrix([
        [_new_complex(_new_interval(re,re,bits),_new_interval(im,im,bits)) for re,im in row]
        for row in M
    ])


def _point_g_matrix(M: Matrix):
    out=[]
    for i in range(M.nrows):
        row=[]
        for j in range(M.ncols):
            z=M[i,j]
            if z.real.lower!=z.real.upper or z.imag.lower!=z.imag.upper:
                raise ValueError('matrix is not a point matrix')
            row.append((z.real.lower,z.imag.lower))
        out.append(row)
    return out


def _normalise_centers(X0: Matrix, J0: Matrix, rows=None):
    x=_matrix_midpoint_g(X0); j=_matrix_midpoint_g(J0)
    n=len(x); k=len(x[0])
    if J0.shape!=(k,k): raise ValueError('J0 must be k by k')
    if rows is None:
        if k==1:
            row=next((i for i in range(n) if not giszero(x[i][0])),None)
            if row is None:
                raise ZeroDivisionError('zero eigenvector candidate')
            rows=(row,)
        else:
            rows=choose_invertible_rows(x)
    rows=tuple(int(v) for v in rows)
    if len(rows)!=k or len(set(rows))!=k or any(v<0 or v>=n for v in rows):
        raise ValueError('normalization_rows must contain k distinct valid row indices')
    if k==1:
        pivot=x[rows[0]][0]
        if giszero(pivot):
            raise ZeroDivisionError('normalization pivot is zero')
        inv=gdiv(g(1),pivot)
        xn=[[gmul(x[i][0],inv)] for i in range(n)]
        xn[rows[0]][0]=g(1)
        # Scalar restriction is invariant under the one-dimensional basis scale.
        jn=[[j[0][0]]]
        return xn,jn,rows
    M=[[x[rows[a]][b] for b in range(k)] for a in range(k)]
    Minv=gmat_inverse(M)
    xn=gmat_mul(x,Minv)
    jn=gmat_mul(gmat_mul(M,j),Minv)
    # Algebraically force the normalization block to the exact identity before
    # dyadic quantization, preventing harmless rational noise from changing the
    # gauge equations.
    for a in range(k):
        for b in range(k):
            xn[rows[a]][b]=g(1 if a==b else 0)
    return xn,jn,rows


def _flatten(X: Matrix,J: Matrix):
    return [X[i,j] for i in range(X.nrows) for j in range(X.ncols)] + [J[a,b] for a in range(J.nrows) for b in range(J.ncols)]


def _unpack(v,n,k,bits):
    X=_new_matrix([[v[i*k+j] for j in range(k)] for i in range(n)])
    off=n*k
    J=_new_matrix([[v[off+a*k+b] for b in range(k)] for a in range(k)])
    return X,J


def _f(A: Matrix,X: Matrix,J: Matrix,rows):
    n,k=X.shape; bits=A.bits
    R=A@X-X@J
    vals=[R[i,b] for i in range(n) for b in range(k)]
    for a in range(k):
        for b in range(k):
            vals.append(X[rows[a],b]-ComplexBall.point(1 if a==b else 0,0,bits))
    return vals


def _jacobian_interval(A: Matrix,X: Matrix,J: Matrix,rows):
    n,k=X.shape; bits=A.bits; m=n*k+k*k
    zero=ComplexBall.point(0,0,bits); one=ComplexBall.point(1,0,bits)
    data=[[zero for _ in range(m)] for _ in range(m)]
    def cx(u,v): return u*k+v
    def cj(a,c): return n*k+a*k+c
    for i in range(n):
        for b in range(k):
            rr=i*k+b
            for u in range(n):
                for v in range(k):
                    val=zero
                    if v==b: val=val+A[i,u]
                    if u==i: val=val-J[v,b]
                    data[rr][cx(u,v)]=val
            for a in range(k):
                for c in range(k):
                    if c==b: data[rr][cj(a,c)]=-X[i,a]
    off=n*k
    for a in range(k):
        for b in range(k):
            rr=off+a*k+b
            data[rr][cx(rows[a],b)]=one
    return _new_matrix(data)


def _jacobian_exact(A0,X0,J0,rows):
    n=len(X0); k=len(X0[0]); m=n*k+k*k; z=g(0); one=g(1)
    data=[[z for _ in range(m)] for _ in range(m)]
    def cx(u,v): return u*k+v
    def cj(a,c): return n*k+a*k+c
    for i in range(n):
        for b in range(k):
            rr=i*k+b
            for u in range(n):
                for v in range(k):
                    val=z
                    if v==b: val=gadd(val,A0[i][u])
                    if u==i: val=gsub(val,J0[v][b])
                    data[rr][cx(u,v)]=val
            for a in range(k):
                for c in range(k):
                    if c==b: data[rr][cj(a,c)]=(-X0[i][a][0],-X0[i][a][1])
    off=n*k
    for a in range(k):
        for b in range(k):
            data[off+a*k+b][cx(rows[a],b)]=one
    return data



def _fast_inverse_quantized(a, bits):
    """Heuristic complex inverse, quantized to an exact dyadic G-matrix.

    This is only a Krawczyk preconditioner.  Correctness does not depend on the
    floating inverse: the returned dyadic matrix is subsequently used inside
    the rigorous interval Krawczyk inclusion.  Failure falls back to exact
    Gaussian-rational inversion.
    """
    n = len(a)
    if n == 0 or any(len(r) != n for r in a):
        raise ValueError('inverse requires a nonempty square matrix')
    aug = []
    for i, row in enumerate(a):
        rr = []
        for z in row:
            v = complex(float(z[0]), float(z[1]))
            if not (isfinite(v.real) and isfinite(v.imag)):
                raise ArithmeticError('nonfinite midpoint in fast inverse')
            rr.append(v)
        rr.extend(1+0j if i == j else 0j for j in range(n))
        aug.append(rr)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(aug[i][k]))
        pv = aug[pivot][k]
        if not isfinite(abs(pv)) or abs(pv) <= 1e-300:
            raise ArithmeticError('singular/ill-conditioned fast midpoint inverse')
        if pivot != k:
            aug[k], aug[pivot] = aug[pivot], aug[k]
        invp = 1 / aug[k][k]
        rk = aug[k]
        for j in range(2*n):
            rk[j] *= invp
        for i in range(n):
            if i == k:
                continue
            f = aug[i][k]
            if f == 0:
                continue
            ri = aug[i]
            for j in range(2*n):
                ri[j] -= f * rk[j]
    out = []
    for i in range(n):
        row = []
        for z in aug[i][n:]:
            if not (isfinite(z.real) and isfinite(z.imag)):
                raise ArithmeticError('nonfinite fast inverse result')
            rn,rd=z.real.as_integer_ratio(); in_,id_=z.imag.as_integer_ratio()
            rnum=rn << bits; re,rr=divmod(rnum,rd)
            if (rr << 1) > rd: re += 1
            inum=in_ << bits; im,ir=divmod(inum,id_)
            if (ir << 1) > id_: im += 1
            row.append((re,im))
        out.append(row)
    return out

def _radius_units_ceil(r: Fraction, bits: int) -> int:
    num=r.numerator << bits
    return -((-num)//r.denominator)


def _box_around_units(z: ComplexBall, d: int):
    b=z.bits
    return _new_complex(
        _new_interval(z.real.lo-d,z.real.hi+d,b),
        _new_interval(z.imag.lo-d,z.imag.hi+d,b),
    )


def _strict_inside(inner: ComplexBall,outer: ComplexBall):
    return (outer.real.lo < inner.real.lo and inner.real.hi < outer.real.hi and
            outer.imag.lo < inner.imag.lo and inner.imag.hi < outer.imag.hi)


def _intersection(a: ComplexBall,b: ComplexBall):
    rl=max(a.real.lo,b.real.lo); ru=min(a.real.hi,b.real.hi)
    il=max(a.imag.lo,b.imag.lo); iu=min(a.imag.hi,b.imag.hi)
    if rl>ru or il>iu: raise ArithmeticError('empty Krawczyk intersection')
    return _new_complex(_new_interval(rl,ru,a.bits),_new_interval(il,iu,a.bits))


@dataclass(frozen=True, slots=True)
class NonnormalInvariantPairCertificate:
    basis: Matrix
    restriction: Matrix
    normalization_rows: tuple[int,...]
    box_radius: Fraction
    strict_krawczyk_inclusion: bool
    matrix_family_is_inexact: bool
    work_bits: int
    preconditioner: str = 'unknown'

    @property
    def dimension(self):
        return self.basis.ncols

    @property
    def eigenvalue(self):
        if self.dimension != 1:
            raise AttributeError('eigenvalue is available only for dimension-one certificates')
        return self.restriction[0,0]


def certify_nonnormal_invariant_pair(A, X0, J0, *, normalization_rows=None,
                                     initial_radius=Fraction(1,1024), max_tries=14,
                                     guard_bits=32):
    """Certify a normalized invariant pair for a general complex matrix family.

    Parameters
    ----------
    A : Matrix
        Real or complex interval matrix, square.
    X0 : Matrix or rows
        Approximate n x k right invariant basis.
    J0 : Matrix or rows
        Approximate k x k restriction matrix.
    normalization_rows : sequence, optional
        k rows whose X submatrix is used to fix the basis gauge.  If omitted,
        an invertible row block is selected from the midpoint of X0.

    Returns a Krawczyk certificate.  Failure is conservative: it means the
    supplied approximation/radius did not prove the invariant pair, not that no
    such pair exists.
    """
    if not isinstance(A,Matrix) or A.nrows!=A.ncols:
        raise ValueError('A must be a square Matrix')
    n=A.nrows
    base_bits=A.bits
    bits=min(1_000_000,base_bits+max(16,int(guard_bits)))
    Ac=_complex_matrix(A,bits)
    Xraw=_complex_matrix(X0,bits)
    Jraw=_complex_matrix(J0,bits)
    if Xraw.nrows!=n or Xraw.ncols<1 or Xraw.ncols>n:
        raise ValueError('X0 must be n by k with 1 <= k <= n')
    k=Xraw.ncols
    if Jraw.shape!=(k,k): raise ValueError('J0 must be k by k')

    xg,jg,rows=_normalise_centers(Xraw,Jraw,normalization_rows)
    Xc=_gmat_to_point(xg,bits); Jc=_gmat_to_point(jg,bits)
    # Re-extract the quantized centers so the exact Jacobian matches the points
    # actually used by the interval Krawczyk operator.
    xg=_point_g_matrix(Xc); jg=_point_g_matrix(Jc)
    A0=_matrix_midpoint_g(Ac)

    exact_jac=_jacobian_exact(A0,xg,jg,rows)

    z0=_flatten(Xc,Jc); m=len(z0)
    F0=_f(Ac,Xc,Jc,rows)
    I=Matrix.identity(m,bits=bits,complex_=True)

    r0=Fraction(initial_radius)
    if r0<=0: raise ValueError('initial_radius must be positive')
    exponents=[0,-1,-2,-3]
    exponents.extend(range(1,max_tries+1))
    last_reason='no radius attempted'

    # Fast exact-dyadic preconditioner first.  If its interval contraction does
    # not certify, fall back lazily to the historical exact Q(i) inverse.  The
    # proof is the Krawczyk inclusion itself, so either preconditioner is rigorous.
    fast_failed = False
    for preconditioner_name in ('dyadic-float', 'exact-rational'):
        if preconditioner_name == 'dyadic-float':
            try:
                Yg = _fast_inverse_quantized(exact_jac,bits)
            except (ArithmeticError, OverflowError, ZeroDivisionError, ValueError):
                fast_failed = True
                continue
        else:
            try:
                Yg = gmat_inverse(exact_jac)
            except ZeroDivisionError as exc:
                if fast_failed:
                    raise ArithmeticError('midpoint augmented eigenproblem Jacobian is singular') from exc
                continue
        Y=_scaled_gmat_to_point(Yg,bits) if preconditioner_name == 'dyadic-float' else _gmat_to_point(Yg,bits)
        correction=Y@F0
        scale=1 << bits
        for e in exponents:
            r=r0*(1<<e) if e>=0 else r0/Fraction(1<<(-e))
            d=_radius_units_ceil(r,bits)
            r_eff=Fraction(d,scale)
            zbox=[_box_around_units(z,d) for z in z0]
            Xb,Jb=_unpack(zbox,n,k,bits)
            Jrange=_jacobian_interval(Ac,Xb,Jb,rows)
            defect=I-Y@Jrange
            delta=[zb-zc for zb,zc in zip(zbox,z0)]
            linear=defect@delta
            K=[zc-corr+lin for zc,corr,lin in zip(z0,correction,linear)]
            if all(_strict_inside(ki,xi) for ki,xi in zip(K,zbox)):
                tight=[_intersection(ki,xi) for ki,xi in zip(K,zbox)]
                Xcert,Jcert=_unpack(tight,n,k,bits)
                residual=_f(Ac,Xcert,Jcert,rows)
                if not all(v.contains_zero() for v in residual):
                    last_reason=f'{preconditioner_name}: returned enclosure failed residual-zero inclusion'
                    continue
                inexact=any(
                    Ac[i,j].real.lower!=Ac[i,j].real.upper or Ac[i,j].imag.lower!=Ac[i,j].imag.upper
                    for i in range(n) for j in range(n)
                )
                return NonnormalInvariantPairCertificate(Xcert,Jcert,rows,r_eff,True,inexact,bits,preconditioner_name)
            last_reason=f'{preconditioner_name}: Krawczyk inclusion failed at radius {r_eff}'
    raise ArithmeticError(last_reason)


def certify_nonnormal_eigenpair(A, vector0, eigenvalue0, *, normalization_row=None,
                                initial_radius=Fraction(1,1024), max_tries=14,
                                guard_bits=32):
    """Convenience wrapper for a dimension-one general nonnormal eigenpair."""
    n=A.nrows if isinstance(A,Matrix) else len(A)
    if isinstance(vector0,Matrix):
        X0=vector0
    else:
        vals=list(vector0)
        if len(vals)!=n: raise ValueError('vector length mismatch')
        X0=[[v] for v in vals]
    rows=None if normalization_row is None else [int(normalization_row)]
    return certify_nonnormal_invariant_pair(
        A,X0,[[eigenvalue0]],normalization_rows=rows,
        initial_radius=initial_radius,max_tries=max_tries,guard_bits=guard_bits,
    )


__all__=[
    'NonnormalInvariantPairCertificate',
    'certify_nonnormal_invariant_pair',
    'certify_nonnormal_eigenpair',
]
