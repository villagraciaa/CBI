"""Exact Gaussian-rational helpers used only by certification algorithms.

A Gaussian rational is stored as ``(Fraction(real), Fraction(imag))``.  These
helpers deliberately avoid Python ``complex`` arithmetic in proof-generating
paths.  Floating complex values may still be used by separate heuristic root
or eigenvalue initializers, but every accepted certificate is recomputed here
with exact rational algebra and interval arithmetic.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations

G = tuple[Fraction, Fraction]


def g(value=0, imag=None) -> G:
    if imag is not None:
        return Fraction(value), Fraction(imag)
    if isinstance(value, tuple) and len(value) == 2:
        return Fraction(value[0]), Fraction(value[1])
    if isinstance(value, complex):
        # This is intended only for heuristic input conversion. Fraction(float)
        # captures the exact binary float supplied by the caller.
        return Fraction(value.real), Fraction(value.imag)
    return Fraction(value), Fraction(0)


def gadd(a: G, b: G) -> G:
    return a[0] + b[0], a[1] + b[1]


def gsub(a: G, b: G) -> G:
    return a[0] - b[0], a[1] - b[1]


def gneg(a: G) -> G:
    return -a[0], -a[1]


def gmul(a: G, b: G) -> G:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def gconj(a: G) -> G:
    return a[0], -a[1]


def gabs2(a: G) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def giszero(a: G) -> bool:
    return a[0] == 0 and a[1] == 0


def gdiv(a: G, b: G) -> G:
    d = gabs2(b)
    if d == 0:
        raise ZeroDivisionError("Gaussian-rational division by zero")
    return (
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    )


def gpow(a: G, n: int) -> G:
    if n < 0:
        return gpow(gdiv(g(1), a), -n)
    out = g(1)
    base = a
    while n:
        if n & 1:
            out = gmul(out, base)
        n >>= 1
        if n:
            base = gmul(base, base)
    return out


def gto_complex(a: G) -> complex:
    return complex(float(a[0]), float(a[1]))


# ---------- Gaussian-rational polynomials, ascending coefficient order ----------

def gpoly_trim(p):
    out = [g(c) for c in p]
    while len(out) > 1 and giszero(out[-1]):
        out.pop()
    return out or [g(0)]


def gpoly_derivative(p):
    p = gpoly_trim(p)
    if len(p) <= 1:
        return [g(0)]
    return gpoly_trim([gmul(g(k), p[k]) for k in range(1, len(p))])


def gpoly_divmod(a, b):
    a, b = gpoly_trim(a), gpoly_trim(b)
    if len(b) == 1 and giszero(b[0]):
        raise ZeroDivisionError("polynomial division by zero")
    if len(a) < len(b):
        return [g(0)], a
    q = [g(0) for _ in range(len(a) - len(b) + 1)]
    r = a[:]
    while not (len(r) == 1 and giszero(r[0])) and len(r) >= len(b):
        k = len(r) - len(b)
        t = gdiv(r[-1], b[-1])
        q[k] = t
        for j in range(len(b)):
            r[j + k] = gsub(r[j + k], gmul(t, b[j]))
        r = gpoly_trim(r)
    return gpoly_trim(q), gpoly_trim(r)


def gpoly_monic(p):
    p = gpoly_trim(p)
    if len(p) == 1 and giszero(p[0]):
        return p
    lead = p[-1]
    return [gdiv(c, lead) for c in p]


def gpoly_gcd(a, b):
    a, b = gpoly_trim(a), gpoly_trim(b)
    while not (len(b) == 1 and giszero(b[0])):
        _, r = gpoly_divmod(a, b)
        a, b = b, r
    if len(a) == 1 and giszero(a[0]):
        return [g(0)]
    return gpoly_monic(a)


def gpoly_exact_div(a, b):
    q, r = gpoly_divmod(a, b)
    if any(not giszero(x) for x in r):
        raise ArithmeticError("non-exact Gaussian-rational polynomial division")
    return q


def gpoly_square_free_decomposition(coeffs):
    """Characteristic-zero square-free decomposition over Q(i)."""
    f = gpoly_monic(coeffs)
    if len(f) <= 1:
        return []
    fp = gpoly_derivative(f)
    gg = gpoly_gcd(f, fp)
    w = gpoly_exact_div(f, gg)
    out = []
    i = 1
    one = [g(1)]
    while gpoly_trim(w) != one:
        y = gpoly_gcd(w, gg)
        z = gpoly_exact_div(w, y)
        if gpoly_trim(z) != one:
            out.append((gpoly_monic(z), i))
        w = y
        gg = gpoly_exact_div(gg, y)
        i += 1
    if gpoly_trim(gg) != one:
        raise ArithmeticError("unexpected inseparable Gaussian-rational remainder")
    return out


def gpoly_eval_float(coeffs, z: complex) -> complex:
    y = 0j
    for c in reversed(gpoly_trim(coeffs)):
        y = y * z + gto_complex(c)
    return y


def gpoly_cauchy_radius(coeffs) -> float:
    p = gpoly_monic(coeffs)
    if len(p) <= 1:
        return 0.0
    return 1.0 + max((abs(gto_complex(c)) for c in p[:-1]), default=0.0)


def gpoly_durand_kerner(coeffs, max_iter=3000, tol=1e-15):
    """Heuristic floating roots.  No proof obligation depends on convergence."""
    from math import cos, sin, tau

    p = gpoly_monic(coeffs)
    n = len(p) - 1
    if n <= 0:
        return []
    if n == 1:
        return [-gto_complex(p[0])]
    R = max(1.0, gpoly_cauchy_radius(p))
    roots = [R * complex(cos(tau * (k + 0.371) / n), sin(tau * (k + 0.371) / n)) for k in range(n)]
    for _ in range(max_iter):
        new = roots[:]
        max_delta = 0.0
        for i, zi in enumerate(roots):
            den = 1 + 0j
            for j, zj in enumerate(roots):
                if i != j:
                    den *= zi - zj
            if den == 0:
                zi += complex(1e-13 * (i + 1), -1e-13 * (i + 2))
                den = 1 + 0j
                for j, zj in enumerate(roots):
                    if i != j:
                        den *= zi - zj
            delta = gpoly_eval_float(p, zi) / den
            new[i] = zi - delta
            max_delta = max(max_delta, abs(delta))
        roots = new
        if max_delta <= tol:
            break
    return roots


# ---------- Exact Gaussian-rational dense matrices ----------

def gmat_identity(n):
    return [[g(1 if i == j else 0) for j in range(n)] for i in range(n)]


def gmat_mul(a, b):
    if not a or not b or len(a[0]) != len(b):
        raise ValueError("incompatible exact matrix product")
    out = [[g(0) for _ in range(len(b[0]))] for _ in range(len(a))]
    for i in range(len(a)):
        for k in range(len(b)):
            if giszero(a[i][k]):
                continue
            for j in range(len(b[0])):
                out[i][j] = gadd(out[i][j], gmul(a[i][k], b[k][j]))
    return out


def gmat_inverse(a):
    n = len(a)
    if n == 0 or any(len(r) != n for r in a):
        raise ValueError("exact inverse requires a nonempty square matrix")
    aug = [[g(x) for x in row] + ident for row, ident in zip(a, gmat_identity(n))]
    for k in range(n):
        pivot = next((i for i in range(k, n) if not giszero(aug[i][k])), None)
        if pivot is None:
            raise ZeroDivisionError("exact Gaussian-rational matrix is singular")
        if pivot != k:
            aug[k], aug[pivot] = aug[pivot], aug[k]
        p = aug[k][k]
        aug[k] = [gdiv(x, p) for x in aug[k]]
        for i in range(n):
            if i == k:
                continue
            f = aug[i][k]
            if giszero(f):
                continue
            aug[i] = [gsub(x, gmul(f, y)) for x, y in zip(aug[i], aug[k])]
    return [row[n:] for row in aug]


def choose_invertible_rows(x):
    """Return row indices selecting an invertible square submatrix of n x k X."""
    n = len(x)
    if n == 0:
        raise ValueError("empty matrix")
    k = len(x[0])
    if any(len(r) != k for r in x) or k == 0 or k > n:
        raise ValueError("expected n x k matrix with 1 <= k <= n")
    for rows in combinations(range(n), k):
        sub = [[x[i][j] for j in range(k)] for i in rows]
        try:
            gmat_inverse(sub)
            return tuple(rows)
        except ZeroDivisionError:
            pass
    raise ZeroDivisionError("no invertible normalization row block found")


__all__ = [
    "G", "g", "gadd", "gsub", "gneg", "gmul", "gdiv", "gconj", "gabs2", "giszero", "gpow", "gto_complex",
    "gpoly_trim", "gpoly_derivative", "gpoly_divmod", "gpoly_monic", "gpoly_gcd", "gpoly_exact_div",
    "gpoly_square_free_decomposition", "gpoly_eval_float", "gpoly_durand_kerner",
    "gmat_identity", "gmat_mul", "gmat_inverse", "choose_invertible_rows",
]

# ---------- Exact Gaussian-rational rank / nullspace helpers ----------

def gmat_rref(a):
    """Return (RREF, pivot_columns) over Q(i), exactly."""
    if not a:
        return [], tuple()
    m=len(a); n=len(a[0])
    if any(len(r)!=n for r in a):
        raise ValueError('ragged exact matrix')
    r=[[g(x) for x in row] for row in a]
    piv=[]; row=0
    for col in range(n):
        pivot=next((i for i in range(row,m) if not giszero(r[i][col])),None)
        if pivot is None:
            continue
        if pivot!=row:
            r[row],r[pivot]=r[pivot],r[row]
        p=r[row][col]
        r[row]=[gdiv(x,p) for x in r[row]]
        for i in range(m):
            if i==row: continue
            f=r[i][col]
            if giszero(f): continue
            r[i]=[gsub(x,gmul(f,y)) for x,y in zip(r[i],r[row])]
        piv.append(col); row+=1
        if row==m: break
    return r,tuple(piv)


def gmat_rank(a):
    return len(gmat_rref(a)[1])


def gmat_nullspace(a):
    """Exact basis of the right nullspace of a matrix over Q(i)."""
    if not a:
        return []
    n=len(a[0])
    r,piv=gmat_rref(a)
    free=[j for j in range(n) if j not in piv]
    basis=[]
    for f in free:
        v=[g(0) for _ in range(n)]
        v[f]=g(1)
        for i,p in enumerate(piv):
            v[p]=gneg(r[i][f])
        basis.append(v)
    return basis


def gmat_add(a,b):
    if len(a)!=len(b) or (a and len(a[0])!=len(b[0])):
        raise ValueError('incompatible exact matrix sum')
    return [[gadd(a[i][j],b[i][j]) for j in range(len(a[0]))] for i in range(len(a))]


def gmat_sub(a,b):
    if len(a)!=len(b) or (a and len(a[0])!=len(b[0])):
        raise ValueError('incompatible exact matrix difference')
    return [[gsub(a[i][j],b[i][j]) for j in range(len(a[0]))] for i in range(len(a))]


def gmat_pow(a,n):
    if isinstance(n,bool) or not isinstance(n,int) or n<0:
        raise ValueError('exact matrix power requires a nonnegative integer')
    if not a or len(a)!=len(a[0]):
        raise ValueError('exact matrix power requires square matrix')
    out=gmat_identity(len(a)); base=[[g(x) for x in row] for row in a]
    while n:
        if n&1: out=gmat_mul(out,base)
        n>>=1
        if n: base=gmat_mul(base,base)
    return out


def gmat_vec_mul(a,v):
    if not a or len(a[0])!=len(v):
        raise ValueError('incompatible exact matrix-vector product')
    out=[]
    for i in range(len(a)):
        acc=g(0)
        for j in range(len(v)):
            acc=gadd(acc,gmul(a[i][j],v[j]))
        out.append(acc)
    return out

# Extend public helper list without changing earlier compatibility.
__all__ += [
    'gmat_rref','gmat_rank','gmat_nullspace','gmat_add','gmat_sub','gmat_pow','gmat_vec_mul',
]
