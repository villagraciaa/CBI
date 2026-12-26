"""Locally selected exact spatial restriction; DEV CPU candidate generation."""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _grid,_row,_product,_derivative,_combine
from .stage71_variable_transmission_dev import solve_variable_transmission_heat_dev,_work
from .stage71_adaptive_heat_dev import _split_rows
from .stage71_heat_transmission_dev import HeatTransmissionDEVResult

@dataclass(frozen=True,slots=True)
class LocalAdaptiveHeatDEVResult:
    status:str
    result:HeatTransmissionDEVResult
    breakpoints:tuple
    diffusivities:tuple
    sources:tuple
    initials:tuple
    trials:tuple
    work_reserved:int


def _indicator(v,a,f,T,L):
    # Cell-local L-infinity spatial residual envelope integrated in time.
    # Selection heuristic only: global certificate is independently verified.
    R=_combine(((1,_derivative(v,0)),(-T/L**2,_derivative(_product(a,_derivative(v,1)),1)),(-T,f)))
    return sum((max(map(abs,row)) for row in R),F(0))/len(R)


def solve_local_adaptive_heat_dev(diffusivities,sources,initials,positions,duration,breakpoints,*,left,right,time_degree=4,space_degree=5,tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_iterations=300,max_cells=16,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Bisect only the cell with largest exact local integrated residual indicator.

    Ties prefer greater physical width then leftmost index. Each trial solves
    the same original PDE and is independently certified; retain best trial.
    Does not assert refinement convergence or an optimal mesh. Fixed interfaces,
    positive polynomial diffusivities, compatible polynomial Dirichlet data.
    Trial tuple: (breakpoints,error_bound,selected_cell_or_None,indicators).
    """
    C=_nat(len(diffusivities),1,16);limit=_nat(max_cells,C,16);n=_nat(time_degree,1,8);m=_nat(space_degree,3,8);N=_nat(len(positions),0,100000);it=_nat(max_iterations,1,10000);work=_nat(max_work,1);cap=_nat(max_workspace_bytes,1)
    _guard(cap,2*(24_000_000+2_000_000*limit+4096*N+16384*limit*(n+1)**2*(m+1)))
    if any(len(z)!=C for z in (sources,initials)) or len(breakpoints)!=C+1:raise ValueError('cell count mismatch')
    a=tuple(map(_grid,diffusivities));f=tuple(map(_grid,sources));u=tuple(map(_row,initials));xs=tuple(map(_rational,breakpoints));T,tol=map(_rational,(duration,tolerance))
    if T<=0 or tol<=0 or any(y<=x for x,y in zip(xs,xs[1:])):raise ValueError('invalid geometry or tolerance')
    def split(z):return tuple(tuple(zip(*h)) for h in _split_rows(tuple(zip(*z))))
    best=None;trials=[];used=0
    while C<=limit:
        cost=_work(C,n,m,N,it)+410000*C
        if used+cost>work:break
        r=solve_variable_transmission_heat_dev(a,f,u,positions,T,xs,left=left,right=right,time_degree=n,space_degree=m,tolerance=tol,rounding_bits=rounding_bits,initial_tail_bound=initial_tail_bound,bits=bits,max_iterations=it,max_work=cost,max_workspace_bytes=cap//2)
        used+=cost
        if best is None or r.certificate.error_bound<best[0].certificate.error_bound:best=(r,xs,a,f,u)
        L=tuple(y-x for x,y in zip(xs,xs[1:]))
        scores=tuple(_indicator(v,aa,ff,T,ell) for v,aa,ff,ell in zip(r.candidates,a,f,L))
        j=max(range(C),key=lambda i:(scores[i],L[i],-i)) if r.status!='CERTIFIED' and C<limit else None
        if j is not None and used+_work(C+1,n,m,N,it)+410000*(C+1)>work:j=None
        trials.append((xs,r.certificate.error_bound,j,scores))
        if j is None:break
        a=a[:j]+split(a[j])+a[j+1:];f=f[:j]+split(f[j])+f[j+1:];u=u[:j]+tuple(h[0] for h in split((u[j],)))+u[j+1:]
        xs=xs[:j+1]+((xs[j]+xs[j+1])/2,)+xs[j+1:];C+=1
    if best is None:raise ValueError('local refinement work admission')
    return LocalAdaptiveHeatDEVResult(best[0].status,*best,tuple(trials),used)
