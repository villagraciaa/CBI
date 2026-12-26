"""Stage65 reuse-first interpolation/approximation. DEV, not runtime certified.
Real exact rational nodes; interval samples. All independent proof evaluations
use CBI's existing outward-rounded Interval/Polynomial arithmetic. FP64 batch
candidates are not proof inputs. No extrapolation for interval proofs.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from bisect import bisect_left, bisect_right
from math import factorial
from .core import Interval, _fraction, _bits
from .polynomial import Polynomial
from .sparse_solvers_dev import solve_tridiagonal_dev


@dataclass(frozen=True, slots=True)
class ApproximationDEVResult:
    enclosure: Interval
    function_enclosure: Interval | None = None
    approximation_error_upper: Fraction | None = None
    status: str = 'DEV_CPU_PROOF_PENDING'
    verification_certified: bool = False


def _iv(x, bits):
    if isinstance(x, Interval):
        if x.bits != bits:
            raise ValueError('precision mismatch')
        return x
    return Interval.point(x, bits)


def _scale(a, q):
    # One outward rounding even for non-dyadic or very small exact factors.
    q = _fraction(q)
    l, u = a.lower*q, a.upper*q
    return Interval.bounds(min(l,u),max(l,u),a.bits)


def _nodes(nodes, values, bits, max_nodes):
    x = tuple(_fraction(v) for v in nodes)
    y = tuple(_iv(v,bits) for v in values)
    if not x or len(x)!=len(y) or len(x)>max_nodes:
        raise ValueError('node/value count or cap')
    if any(b<=a for a,b in zip(x,x[1:])):
        raise ValueError('nodes must be strictly increasing exact rationals')
    return x,y


def _query(x,bits,a,b):
    if isinstance(x,Interval):
        x=_iv(x,bits); l,u=x.lower,x.upper
    else:
        l=u=_fraction(x)
    if l<a or u>b:
        raise ValueError('query outside interpolation domain')
    return l,u


def _bound(value):
    v=_fraction(value)
    if v<0: raise ValueError('error/derivative bound must be nonnegative')
    return v


def _result(value,err=None):
    return ApproximationDEVResult(value, None if err is None else value.increase(err),err)


class NewtonInterpolationDEV:
    """O(n^2) setup, O(n) storage and interval evaluation per query.
    Input sample boxes contain f(x_i); derivative bound covers full node hull.
    Candidate barycentric weights are scaled FP64, not exact proof weights.
    """
    def __init__(self,nodes,values,*,bits=128,max_nodes=256):
        self.bits=_bits(bits)
        self.nodes,self.values=_nodes(nodes,values,self.bits,max_nodes)
        c=list(self.values); n=len(c)
        for k in range(1,n):
            for j in range(n-1,k-1,-1):
                c[j]=_scale(c[j]-c[j-1],1/(self.nodes[j]-self.nodes[j-k]))
        self.coefficients=tuple(c)
        self._candidate_cache=None

    def evaluate(self,x,*,derivative_bound=None):
        l,u=_query(x,self.bits,self.nodes[0],self.nodes[-1])
        D=None if derivative_bound is None else _bound(derivative_bound)
        j=bisect_left(self.nodes,l)
        if l==u and j<len(self.nodes) and self.nodes[j]==l:
            return _result(self.values[j],None if derivative_bound is None else Fraction(0))
        v=self.coefficients[-1]
        for j in range(len(self.nodes)-2,-1,-1):
            v=v*Interval.bounds(l-self.nodes[j],u-self.nodes[j],self.bits)+self.coefficients[j]
        err=None
        if derivative_bound is not None:
            err=D/factorial(len(self.nodes))
            for a in self.nodes: err*=max(abs(l-a),abs(u-a))
        return _result(v,err)

    def candidates(self,queries,*,backend='cpu',gpu_device=0,method='barycentric'):
        """FP64 midpoint data; vectorized over caller-local queries, O(q+n) storage.
        No MPI collectives: independent query batches may be assigned per rank.
        """
        import numpy as np
        from contextlib import nullcontext
        if backend=='gpu':
            import cupy as xp
            ctx=xp.cuda.Device(gpu_device)
        elif backend=='cpu': xp=np;ctx=nullcontext()
        else: raise ValueError('backend must be cpu or gpu')
        if method not in ('barycentric','newton'): raise ValueError('unknown candidate method')
        # Center and scale coordinates before conversion to reduce cancellation.
        a=self.nodes[0]; span=self.nodes[-1]-a or Fraction(1)
        xn=np.array([float((v-a)/span) for v in self.nodes],dtype=np.float64)
        yn=np.array([float(v.midpoint) for v in self.values],dtype=np.float64)
        if not np.all(np.isfinite(yn)) or np.any(np.diff(xn)<=0):
            raise ArithmeticError('FP64 node collapse or nonfinite data')
        # Accept exact scalar/rational queries; CPU/GPU batch receives normalized FP64.
        raw=np.asarray(queries,dtype=object); flat=[]
        for v in raw.flat:
            l,u=_query(v,self.bits,self.nodes[0],self.nodes[-1])
            if l!=u: raise ValueError("candidate queries must be points")
            flat.append(float((l-a)/span))
        with ctx:
            z=xp.asarray(np.array(flat,dtype=np.float64).reshape(raw.shape));
            if method=='newton':
                c=np.array([float(v.midpoint*span**i) for i,v in enumerate(self.coefficients)])
                if not np.all(np.isfinite(c)): raise ArithmeticError('nonfinite coefficients')
                y=xp.full(z.shape,c[-1],dtype=xp.float64)
                for i in range(len(c)-2,-1,-1): y=y*(z-xn[i])+c[i]
            else:
                if self._candidate_cache is None:
                    logs=[]; signs=[]
                    for i in range(len(xn)):
                        dif=xn[i]-np.delete(xn,i)
                        logs.append(-float(np.log(np.abs(dif)).sum()))
                        signs.append(-1 if (len(xn)-1-i)%2 else 1)
                    w=np.array(signs)*np.exp(np.array(logs)-max(logs))
                    if not np.all(np.isfinite(w)) or np.any(w==0):
                        raise ArithmeticError('FP64 barycentric weights underflow; use interval route')
                    self._candidate_cache=w
                w=self._candidate_cache
                num=xp.zeros_like(z); den=xp.zeros_like(z);hit=xp.zeros(z.shape,dtype=bool); val=xp.zeros_like(z)
                for i in range(len(xn)):
                    delta=z-xn[i]; same=delta==0
                    # Exact FP64 hits avoid division by zero.
                    hit=hit|same; val=xp.where(same,yn[i],val)
                dist=xp.full(z.shape,float('inf'),dtype=xp.float64)
                for v in xn: dist=xp.minimum(dist,xp.abs(z-v))
                for i in range(len(xn)):
                    delta=z-xn[i]; safe=xp.where(hit,1.,delta)
                    term=w[i]*xp.where(hit,0.,dist)/safe
                    num+=term*yn[i];den+=term
                y=xp.where(hit,val,num/xp.where(hit,1.,den))
            if not bool(xp.all(xp.isfinite(y)).item()): raise ArithmeticError('nonfinite candidate')
            return y


class PiecewiseSplineDEV:
    """Exact-node piecewise linear, cubic Hermite or natural cubic spline.
    Cubic pieces use interval Bernstein controls; natural spline reuses the
    Stage40 interval Thomas solver. No generic natural-spline f4 error claim.
    """
    def __init__(self,nodes,values,*,method='linear',slopes=None,bits=128,max_nodes=100000):
        self.bits=_bits(bits); self.nodes,self.values=_nodes(nodes,values,self.bits,max_nodes)
        n=len(self.nodes)
        if n<2: raise ValueError('spline needs at least two knots')
        self.method=method; h=tuple(b-a for a,b in zip(self.nodes,self.nodes[1:]))
        y=self.values; sec=tuple(_scale(y[i+1]-y[i],1/h[i]) for i in range(n-1))
        if method=='linear':
            if slopes is not None: raise ValueError('slopes only for Hermite')
            self.controls=tuple((y[i],y[i+1]) for i in range(n-1));return
        if method=='hermite':
            if slopes is None: raise ValueError('Hermite needs enclosed knot derivatives')
            s=tuple(_iv(v,self.bits) for v in slopes)
            if len(s)!=n: raise ValueError('wrong slope count')
            left=s[:-1];right=s[1:]
        elif method=='natural':
            if slopes is not None: raise ValueError('natural spline uses zero endpoint curvature')
            zero=Interval.point(0,self.bits)
            if n>2:
                result=solve_tridiagonal_dev(h[1:-1], [2*(h[i-1]+h[i]) for i in range(1,n-1)],h[1:-1],
                    [6*(sec[i]-sec[i-1]) for i in range(1,n-1)],bits=self.bits)
                if result.enclosure is None: raise ArithmeticError('interval spline factorization inconclusive')
                M=(zero,*result.enclosure,zero)
            else: M=(zero,zero)
            left=tuple(sec[i]-_scale(2*M[i]+M[i+1],h[i]/6) for i in range(n-1))
            right=tuple(sec[i]+_scale(M[i]+2*M[i+1],h[i]/6) for i in range(n-1))
        else: raise ValueError('unknown spline method')
        self.controls=tuple((y[i],y[i]+_scale(left[i],h[i]/3),y[i+1]-_scale(right[i],h[i]/3),y[i+1]) for i in range(n-1))

    def evaluate(self,x,*,derivative_bound=None,max_segments=100000):
        """derivative_bound: sup |f''| for linear or |f^(4)| for Hermite.
        For natural cubic, evaluation enclosure only. Caller supplies actual
        sampled function/derivative containment and smoothness assumptions.
        """
        l,u=_query(x,self.bits,self.nodes[0],self.nodes[-1]);n=len(self.nodes)
        if derivative_bound is not None:
            if self.method=='natural': raise ValueError('natural spline requires separate approximation theorem')
            D=_bound(derivative_bound)
        else: D=None
        j=bisect_left(self.nodes,l)
        if l==u and j<n and self.nodes[j]==l: return _result(self.values[j],None if D is None else Fraction(0))
        start=max(0,bisect_right(self.nodes,l)-1);end=min(n-2,bisect_left(self.nodes,u))
        if end-start+1>max_segments: raise ValueError('query segment cap exceeded')
        enclosure=None; err=Fraction(0)
        for i in range(start,end+1):
            a,b=self.nodes[i:i+2];h=b-a
            s,t=(max(l,a)-a)/h,(min(u,b)-a)/h
            if s>t: continue
            T=Interval.bounds(s,t,self.bits); U=Interval.bounds(1-t,1-s,self.bits)
            c=self.controls[i]; work=list(c)
            while len(work)>1: work=[U*v+T*w for v,w in zip(work,work[1:])]
            # Convex hull property of Bernstein basis for exact t in [0,1].
            val=Interval(max(work[0].lo,min(v.lo for v in c)),min(work[0].hi,max(v.hi for v in c)),self.bits)
            enclosure=val if enclosure is None else enclosure.hull(val)
            if D is not None:
                err=max(err,D*h*h/8 if self.method=='linear' else D*h**4/384)
        return _result(enclosure,None if D is None else err)


class ChebyshevApproximationDEV:
    """Clenshaw evaluation on exact rational [a,b], coefficients of T_k.
    Optional caller-supplied bound on omitted tail (sum of absolute coefficients).
    No automatic analytic regularity or truncation assumption.
    """
    def __init__(self,coefficients,*,domain=(-1,1),bits=128,max_terms=100000):
        self.bits=_bits(bits);self.a,self.b=map(_fraction,domain)
        if self.a>=self.b: raise ValueError('invalid Chebyshev domain')
        self.coefficients=tuple(_iv(v,self.bits) for v in coefficients)
        if not 1<=len(self.coefficients)<=max_terms: raise ValueError('coefficient cap')

    def evaluate(self,x,*,tail_bound=None):
        l,u=_query(x,self.bits,self.a,self.b)
        z=Interval.bounds(2*(l-self.a)/(self.b-self.a)-1,2*(u-self.a)/(self.b-self.a)-1,self.bits)
        b1=b2=Interval.point(0,self.bits)
        for c in reversed(self.coefficients[1:]): b1,b2=c+2*z*b1-b2,b1
        v=self.coefficients[0]+z*b1-b2
        # |T_k|<=1 in exact mapped domain; intersect independent enclosure.
        rad=sum((c.magnitude for c in self.coefficients[1:]),Fraction(0))
        hull=self.coefficients[0].increase(rad)
        v=Interval(max(v.lo,hull.lo),min(v.hi,hull.hi),self.bits)
        return _result(v,None if tail_bound is None else _bound(tail_bound))


class RationalApproximationDEV:
    """Reuse Polynomial Horner for P/Q; fail closed if Q may vanish.
    Optional caller-provided enclosure of Q*f-P on the query domain.
    Does not construct Padé/minimax coefficients or isolate poles globally.
    """
    def __init__(self,numerator,denominator,*,bits=128):
        self.bits=_bits(bits)
        self.numerator=Polynomial(numerator,bits=self.bits)
        self.denominator=Polynomial(denominator,bits=self.bits)
        if self.numerator.is_complex or self.denominator.is_complex: raise ValueError('real polynomial required')

    def evaluate(self,x,*,residual_bound=None):
        X=_iv(x,self.bits); p=self.numerator.evaluate(X);q=self.denominator.evaluate(X)
        if q.mignitude==0: raise ArithmeticError('denominator enclosure contains zero; pole exclusion inconclusive')
        v=p/q
        return _result(v,None if residual_bound is None else _bound(residual_bound)/q.mignitude)
