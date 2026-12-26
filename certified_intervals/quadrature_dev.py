"""Development-only bounded adaptive quadrature/cubature using the frozen Interval core.

All enclosure claims are conditional on inclusion callbacks and the documented
smoothness assumptions. No runtime certification or automatic dispatch.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from heapq import heappush, heappop
from itertools import product
from math import prod
from .core import Interval


@dataclass(frozen=True, slots=True)
class CubatureDEVResult:
    enclosure: Interval
    cells: int
    evaluations: int
    tolerance_met: bool
    reason: str
    status: str = 'DEV_PROOF_PENDING'
    verification_certified: bool = False


def _count(x, name, minimum=1):
    if type(x) is not int or x < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return x


def _domain(bounds):
    pairs = tuple((Fraction(a), Fraction(b)) for a, b in bounds)
    if not 1 <= len(pairs) <= 32 or any(a > b for a, b in pairs):
        raise ValueError('require 1..32 ordered finite rational coordinate intervals')
    return pairs


def _scale(x, a):
    """One outward rounding after exact rational scaling of dyadic endpoints."""
    a = Fraction(a)
    l, u = sorted((x.lo * a.numerator, x.hi * a.numerator))
    return Interval(l // a.denominator, -((-u) // a.denominator), x.bits)


def _require_interval(y, bits):
    if not isinstance(y, Interval) or y.bits != bits:
        raise TypeError('inclusion callback must return Interval at requested bits')
    return y


def _bound(v, bits):
    if isinstance(v, Interval):
        _require_interval(v, bits)
        return max(abs(v.lower), abs(v.upper))
    v = Fraction(v)
    if v < 0:
        raise ValueError('derivative magnitude bound must be nonnegative')
    return v


def _intersection(x, y):
    z = x.intersect(y)
    if z is None:
        raise ArithmeticError('inconsistent enclosures; check callback contracts')
    return z


def _adaptive(domain, evaluate, *, bits, width_tolerance, max_cells, max_depth):
    # evaluate returns (contribution, splitting scores, function evaluations).
    zero = Interval.point(0, bits)
    tol = Fraction(width_tolerance)
    if tol < 0:
        raise ValueError('width_tolerance must be nonnegative')
    max_cells = _count(max_cells, 'max_cells')
    max_depth = _count(max_depth, 'max_depth', 0)
    if any(a == b for a, b in domain):
        return CubatureDEVResult(zero, 0, 0, True, 'zero volume')
    original_widths = tuple(b-a for a, b in domain)
    heap = []
    serial = 0
    evaluations = 0

    def assess(box, depth):
        nonlocal serial, evaluations
        value, scores, calls = evaluate(box)
        evaluations += calls
        if depth < max_depth and value.hi > value.lo:
            # Scores are exact derivative error indicators, not assumptions of convergence.
            relative_widths = tuple((b-a)/w for (a,b),w in zip(box,original_widths))
            axis = max(range(len(box)), key=lambda i: (scores[i], relative_widths[i]))
            serial += 1
            heappush(heap, (-(value.hi-value.lo), serial, box, depth, value, axis))
        return value

    first = assess(domain, 0)
    lo, hi = first.lo, first.hi
    best = first
    cells = 1
    # Replacing an old contribution uses exact endpoint bookkeeping, not
    # interval subtraction (which would unnecessarily inflate the sum).
    target = (tol.numerator * (1 << bits)) // tol.denominator
    while best.hi-best.lo > target and cells < max_cells and heap:
        _, _, box, depth, old, axis = heappop(heap)
        a,b = box[axis]
        mid = (a+b)/2
        left = box[:axis]+((a,mid),)+box[axis+1:]
        right = box[:axis]+((mid,b),)+box[axis+1:]
        l = assess(left, depth+1)
        r = assess(right, depth+1)
        lo += l.lo+r.lo-old.lo
        hi += l.hi+r.hi-old.hi
        best = _intersection(best, Interval(lo, hi, bits))
        cells += 1
    ok = best.hi-best.lo <= target
    reason = 'global width tolerance' if ok else ('cell budget exhausted' if cells >= max_cells else 'no refinable cells within depth cap')
    return CubatureDEVResult(best, cells, evaluations, ok, reason)


def integrate_box_dev(func, bounds, *, bits=128, method='range', derivative_bounds=None,
                      width_tolerance='1e-10', max_cells=4096, max_depth=24,
                      max_rule_nodes=729):
    """Adaptive real integration over a finite rational box.

    func(tuple[Interval]) encloses the integrand on that box. For midpoint or
    tensor Simpson, derivative_bounds(box) supplies one rigorous magnitude
    bound (or interval enclosure) per pure second/fourth partial derivative.
    All mixed derivatives are unnecessary; smoothness along each axis and
    continuity on the box are required. Range-only requires integrability.
    Returned tolerance refers to full global interval width, not local error.
    """
    domain = _domain(bounds)
    if method not in ('range','midpoint','simpson'):
        raise ValueError('unknown cubature method')
    if method != 'range' and not callable(derivative_bounds):
        raise ValueError('rigorous derivative callback required for higher-order rule')
    cap = _count(max_rule_nodes,'max_rule_nodes')
    if method == 'simpson' and 3**len(domain) > cap:
        raise ValueError('tensor Simpson node budget exceeded; use midpoint or range')
    order = 2 if method == 'midpoint' else 4
    denom = 24 if order == 2 else 2880

    def evaluate(box):
        h = tuple(b-a for a,b in box)
        vol = prod(h)
        I = tuple(Interval.bounds(a,b,bits) for a,b in box)
        base = _scale(_require_interval(func(I),bits),vol)
        if method == 'range':
            return base, (0,)*len(h), 1
        ds = tuple(_bound(v,bits) for v in derivative_bounds(I))
        if len(ds) != len(h):
            raise ValueError('one derivative magnitude bound per coordinate required')
        scores = tuple(d*w**order for d,w in zip(ds,h))
        error = vol*sum(scores)/denom
        mid = tuple((a+b)/2 for a,b in box)
        if method == 'midpoint':
            q = _scale(_require_interval(func(tuple(Interval.point(x,bits) for x in mid)),bits),vol)
            calls = 2
        else:
            # Integer tensor weights accumulate on the original binary grid.
            # A single final rational scaling gives the normalized rule.
            axes = tuple(((a,1),(m,4),(b,1)) for (a,b),m in zip(box,mid))
            l = u = 0
            for entries in product(*axes):
                weight = prod(w for _,w in entries)
                v = _require_interval(func(tuple(Interval.point(x,bits) for x,_ in entries)),bits)
                l += weight*v.lo
                u += weight*v.hi
            q = _scale(Interval(l,u,bits),vol/6**len(h))
            calls = 1+3**len(h)
        proof = q + Interval.bounds(-error,error,bits)
        return _intersection(base,proof),scores,calls

    return _adaptive(domain,evaluate,bits=bits,width_tolerance=width_tolerance,
                     max_cells=max_cells,max_depth=max_depth)


def integrate_oscillatory_dev(func, a, b, omega, *, weight='cos', second_derivative,
                              bits=128, width_tolerance='1e-10', max_cells=4096,
                              max_depth=24):
    """Piecewise-linear Filon enclosure of integral f(x)*sin/cos(omega*x).

    func and second_derivative take a scalar Interval. The latter returns a
    rigorous bound on |f''| or an interval enclosing f''. Real C^2 amplitude;
    finite ordered rational limits and fixed real rational angular frequency.
    Exact rational prefactors avoid a near-zero rounded denominator. Interval
    sin/cos cancellation can widen results; range intersection is independent.
    """
    domain = _domain(((a,b),))
    w = Fraction(omega)
    if weight not in ('sin','cos') or not callable(second_derivative):
        raise ValueError('require sin/cos weight and rigorous second derivative callback')
    def trig(x):
        z = Interval.point(w*x,bits)
        return z.sin(),z.cos()

    def evaluate(box):
        (l,r), = box
        h = r-l
        if not w and weight == 'sin':
            return Interval.point(0,bits),(0,),0
        I = Interval.bounds(l,r,bits)
        amp = _require_interval(func(I),bits)
        phase = Interval.bounds(min(w*l,w*r),max(w*l,w*r),bits)
        base = _scale(amp*(phase.cos() if weight=='cos' else phase.sin()),h)
        fl = _require_interval(func(Interval.point(l,bits)),bits)
        fr = _require_interval(func(Interval.point(r,bits)),bits)
        d = _bound(second_derivative(I),bits)
        if not w:
            q = _scale(fl+fr,h/2)
        else:
            sl,cl = trig(l)
            sr,cr = trig(r)
            if weight == 'cos':
                total = _scale(sr-sl,1/w)
                moment = _scale(sr,h/w)+_scale(cr-cl,1/(w*w))
            else:
                total = _scale(cl-cr,1/w)
                moment = _scale(cr,-h/w)+_scale(sr-sl,1/(w*w))
            W = Interval.bounds(-h/2,h/2,bits)
            wr = _intersection(_scale(moment,1/h),W)
            wl = _intersection(total-wr,W)
            q = fl*wl + fr*wr
        err = d*h**3/12
        return _intersection(base,q+Interval.bounds(-err,err,bits)),(err,),3
    return _adaptive(domain,evaluate,bits=bits,width_tolerance=width_tolerance,
                     max_cells=max_cells,max_depth=max_depth)


def integrate_box_mpi_dev(func, bounds, *, comm=None, bits=128, width_tolerance='1e-10',
                          max_cells=4096, **kwargs):
    """Static disjoint box slabs, exact global integer endpoint summation.

    Every rank supplies the same mathematical function/derivative contract and
    parameters. The first axis is split into equal rational parts; the global
    cell/width budgets are divided among ranks. No adaptive work stealing.
    Callback failures during local computation are collectively reported.
    """
    if comm is None:
        return integrate_box_dev(func,bounds,bits=bits,width_tolerance=width_tolerance,max_cells=max_cells,**kwargs)
    rank,size = comm.Get_rank(),comm.Get_size()
    try:
        domain = _domain(bounds)
        tol = Fraction(width_tolerance)
        budget = _count(max_cells,'max_cells')
        Interval.point(0,bits)
        if tol < 0 or budget < size:
            raise ValueError('nonnegative tolerance and max_cells >= communicator size required')
        config = (domain,bits,tol,budget,kwargs.get('method','range'),kwargs.get('max_depth',24),kwargs.get('max_rule_nodes',729))
        problem = None
    except Exception as e:
        config = None
        problem = f'{type(e).__name__}: {e}'
    configs = comm.allgather((config,problem))
    if any(e is not None for _,e in configs):
        raise ValueError(f'MPI configuration failure: {configs}')
    if any(c != config for c,_ in configs):
        raise ValueError('MPI integration configuration mismatch')
    a,b = domain[0]
    slab = ((a+(b-a)*rank/size,a+(b-a)*(rank+1)/size),)+domain[1:]
    try:
        result = integrate_box_dev(func,slab,bits=bits,width_tolerance=tol/size,
                                   max_cells=budget//size+int(rank<budget%size),**kwargs)
        record = (result.enclosure.lo,result.enclosure.hi,result.cells,result.evaluations,result.reason)
        error = None
    except Exception as e:
        record = None
        error = f'{type(e).__name__}: {e}'
    records = comm.allgather((record,error))
    if any(e is not None for _,e in records):
        raise ArithmeticError(f'MPI integration failed: {[e for _,e in records]}')
    vals = [v for v,_ in records]
    I = Interval(sum(v[0] for v in vals),sum(v[1] for v in vals),bits)
    ok = I.width <= tol
    return CubatureDEVResult(I,sum(v[2] for v in vals),sum(v[3] for v in vals),ok,
        'global width tolerance' if ok else 'rank-local cell/depth budgets exhausted')
