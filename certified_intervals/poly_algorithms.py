"""Additional certified polynomial algorithms: division, product trees, multipoint evaluation and interpolation."""
from __future__ import annotations
from .polynomial import Polynomial, _is_exact_zero
from .core import Interval
from .complex import ComplexBall


def polynomial_divmod(a: Polynomial, b: Polynomial):
    if not isinstance(a,Polynomial) or not isinstance(b,Polynomial): raise TypeError('Polynomial arguments required')
    if a.bits!=b.bits or a.is_complex!=b.is_complex: raise ValueError('polynomial representation mismatch')
    if b.degree==0 and _is_exact_zero(b[0]): raise ZeroDivisionError('polynomial division by zero')
    if a.degree<b.degree: return Polynomial([0],bits=a.bits,complex_=a.is_complex),a
    r=list(a.coeffs); q=[a._zero() for _ in range(a.degree-b.degree+1)]
    lead=b.coeffs[-1]
    # Division is certified only if leading coefficient excludes zero.
    if isinstance(lead,Interval):
        if lead.lo<=0<=lead.hi: raise ZeroDivisionError('divisor leading coefficient contains zero')
    else:
        if lead.contains_zero(): raise ZeroDivisionError('divisor leading coefficient contains zero')
    while len(r)-1>=b.degree:
        k=len(r)-1-b.degree
        t=r[-1]/lead
        q[k]=t
        for j,c in enumerate(b.coeffs): r[k+j]=r[k+j]-t*c
        while len(r)>1 and _is_exact_zero(r[-1]): r.pop()
        # Interval arithmetic may leave a narrow nonzero remainder at the
        # canceled leading coefficient.  Stop if degree does not decrease.
        if len(r)-1>=b.degree+k:
            break
    return Polynomial(q,bits=a.bits,complex_=a.is_complex),Polynomial(r,bits=a.bits,complex_=a.is_complex)


def product_tree(points, *, bits=128, complex_=False):
    """Return levels of product tree with leaves (x-x_i)."""
    pts=list(points)
    leaves=[]
    for x in pts:
        leaves.append(Polynomial([-x,1],bits=bits,complex_=complex_))
    if not leaves: return [[Polynomial([1],bits=bits,complex_=complex_)]]
    levels=[leaves]
    cur=leaves
    while len(cur)>1:
        nxt=[]
        for i in range(0,len(cur),2):
            nxt.append(cur[i]*cur[i+1] if i+1<len(cur) else cur[i])
        levels.append(nxt); cur=nxt
    return levels


def multipoint_evaluate(poly: Polynomial, points):
    """Certified multipoint evaluation. Functional O(n*d) reference algorithm."""
    return [poly.evaluate(x) for x in points]


def lagrange_interpolate(points, values, *, bits=128, complex_=False):
    """Certified Lagrange interpolation through exact/narrow point boxes."""
    xs=list(points); ys=list(values)
    if len(xs)!=len(ys) or not xs: raise ValueError('points and values must have equal nonzero length')
    result=Polynomial([0],bits=bits,complex_=complex_)
    for i,(xi,yi) in enumerate(zip(xs,ys)):
        basis=Polynomial([1],bits=bits,complex_=complex_)
        denom=None
        for j,xj in enumerate(xs):
            if i==j: continue
            basis=basis*Polynomial([-xj,1],bits=bits,complex_=complex_)
            diff=(ComplexBall.point(xi.real,xi.imag,bits)-ComplexBall.point(xj.real,xj.imag,bits)) if complex_ and isinstance(xi,complex) else None
            if diff is None:
                diff=Interval.point(xi,bits)-Interval.point(xj,bits)
            denom=diff if denom is None else denom*diff
        if denom is None:
            scale=ComplexBall.point(yi.real,yi.imag,bits) if complex_ and isinstance(yi,complex) else (ComplexBall.point(yi,0,bits) if complex_ else Interval.point(yi,bits))
        else:
            ybox=ComplexBall.point(yi.real,yi.imag,bits) if complex_ and isinstance(yi,complex) else (ComplexBall.point(yi,0,bits) if complex_ else Interval.point(yi,bits))
            scale=ybox/denom
        result=result+basis*scale
    return result


def taylor_shift(poly: Polynomial, shift):
    """Return p(x+shift) by certified composition."""
    return poly.compose(Polynomial([shift,1],bits=poly.bits,complex_=poly.is_complex))


__all__=['polynomial_divmod','product_tree','multipoint_evaluate','lagrange_interpolate','taylor_shift']
