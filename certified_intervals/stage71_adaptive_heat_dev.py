"""DEV95 dyadic time refinement, exact segment residual error propagation."""
from dataclasses import dataclass
from fractions import Fraction
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_heat_residual_dev import _grid,_row,_precision,_eval
from .stage71_heat_candidate_dev import solve_continuum_heat_collocation_dev
from .stage71_hybrid_extensions_dev import _rational
from .core import Interval

@dataclass(frozen=True,slots=True)
class AdaptiveHeatDEVResult:
    status:str
    error_bound:Fraction
    segments:tuple
    final_values:tuple
    attempted_solves:int
    work_reserved:int


def _split_rows(a):
    """Exact de Casteljau restriction to the two half intervals."""
    l=[a[0]];r=[a[-1]]
    while len(a)>1:
        a=tuple(tuple((x+y)/2 for x,y in zip(u,v)) for u,v in zip(a,a[1:]))
        l.append(a[0]);r.append(a[-1])
    return tuple(l),tuple(reversed(r))


def solve_adaptive_continuum_heat_dev(diffusivity,source,initial,positions,duration,length,*,boundary='dirichlet',left=None,right=None,time_degree=6,space_degree=8,rounding_bits=48,tolerance=Fraction(1,10**6),initial_tail_bound=0,bits=128,max_segments=16,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Refine uniform dyadic time partitions, retaining the best complete result.
    Each segment starts at the previous exact polynomial endpoint; the true
    initial discrepancy and certified residual errors add by contractivity.
    No tolerance claim for LIMIT. Work is reserved for *all* attempted solves.
    """
    n=_nat(time_degree,1,16);m=_nat(space_degree,3,16);b=_nat(bits,32,256)
    rb=_nat(rounding_bits,8,80);limit=_nat(max_segments,1,256);work=_nat(max_work,1);cap=_nat(max_workspace_bytes,1)
    N=_nat(len(positions),0,100000);D=n*(m-1)
    T,L,eps,tol=map(_rational,(duration,length,initial_tail_bound,tolerance))
    if T<=0 or L<=0 or eps<0 or tol<=0:raise ValueError('invalid heat parameters')
    # Store at most one best and one current partition, plus restricted input controls.
    reserve=16_000_000+128*(D+1)**2+4096*(n+1)*(m+1)+4096*N+2*limit*4096*((n+1)*(m+1)+4*17*17)
    _guard(cap,reserve)
    a,f=map(_grid,(diffusivity,source));u0=_row(initial)
    for v in (a,f,(u0,)):_precision(v)
    xs=tuple(_rational(x) for x in positions)
    if len(xs)!=N or any(x<0 or x>L for x in xs):raise ValueError('position outside interval')
    if boundary=='dirichlet':
        le,ri=tuple((x,) for x in _row(left)),tuple((x,) for x in _row(right))
    elif boundary=='neumann' and left is None and right is None:le=ri=None
    else:raise ValueError('invalid boundary')
    if eps>tol: # still return a valid enclosure, but refinement cannot meet tolerance
        limit=1
    partition=[(a,f,le,ri)];used=attempts=0;best=None
    # Include conservative exact input subdivision and final evaluation allowances.
    step_work=D**3+10*D*(n+1)*(m+1)+200000+10000
    final_work=1000*N
    while len(partition)<=limit and used+len(partition)*step_work+final_work<=work:
        row=u0;error=eps;segments=[]
        for ac,fc,lc,rc in partition:
            r=solve_continuum_heat_collocation_dev(ac,fc,row,(),T/len(partition),L,boundary=boundary,left=None if lc is None else tuple(x[0] for x in lc),right=None if rc is None else tuple(x[0] for x in rc),time_degree=n,space_degree=m,rounding_bits=rb,tolerance=tol,bits=b,max_work=step_work,max_workspace_bytes=cap)
            used+=step_work;attempts+=1;error+=r.certificate.error_bound;row=r.candidate[-1];segments.append(r.candidate)
        if best is None or error<best[0]:best=(error,tuple(segments),row)
        if error<=tol or len(partition)*2>limit or used+2*len(partition)*step_work+final_work>work:break
        nxt=[]
        for record in partition:
            halves=[_split_rows(v) if v is not None else (None,None) for v in record]
            nxt.extend((tuple(x[0] for x in halves),tuple(x[1] for x in halves)))
        partition=nxt
    if best is None:raise ValueError('adaptive heat work admission')
    error,segments,row=best;values=[]
    for x in xs:
        q=x/L;z=_eval(row,q);e=0 if boundary=='dirichlet' and q in (0,1) else error
        values.append(Interval.bounds(z-e,z+e,b))
    return AdaptiveHeatDEVResult('CERTIFIED' if error<=tol else 'LIMIT',error,segments,tuple(values),attempts,used+final_work)
