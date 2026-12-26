"""DEV94: floating collocation candidate, exact Bernstein residual acceptance."""
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import (_grid,_row,_precision,_elevate,_same_trace,_derivative,_eval,continuum_heat_residual_dev,ContinuumHeatResidualDEVResult)

@dataclass(frozen=True,slots=True)
class HeatCollocationDEVResult:
    status:str
    candidate:tuple
    certificate:ContinuumHeatResidualDEVResult
    tolerance:Fraction


def _basis(x,n):
    return [comb(n,j)*x**j*(1-x)**(n-j) for j in range(n+1)]


def _basis_derivatives(x,n):
    b=_basis(x,n);p=_basis(x,n-1) if n else [];q=_basis(x,n-2) if n>=2 else []
    def at(a,i):return a[i] if 0<=i<len(a) else 0.
    return b,[n*(at(p,j-1)-at(p,j)) for j in range(n+1)],[n*(n-1)*(at(q,j-2)-2*at(q,j-1)+at(q,j)) for j in range(n+1)]


def solve_continuum_heat_collocation_dev(diffusivity,source,initial,positions,duration,length,*,boundary='dirichlet',left=None,right=None,time_degree=6,space_degree=8,rounding_bits=48,tolerance=Fraction(1,10**6),initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Tensor Bernstein collocation, exact boundary/initial traces and independent residual.
    FP64 solve is heuristic only. CERTIFIED iff exact global error <= tolerance.
    LIMIT retains valid enclosure; singular/nonfinite candidate generation raises.
    Normalized time and space, rational inputs, degrees <=16. Insulated endpoints
    require compatible initial derivative. No continuum discretization error claim
    apart from the independently evaluated exact residual bound.
    """
    n=_nat(time_degree,1,16);m=_nat(space_degree,3,16);rb=_nat(rounding_bits,8,80)
    N=_nat(len(positions),0,100000);D=n*(m-1);cap=_nat(max_workspace_bytes,1);work=_nat(max_work,1)
    certwork=200000+1000*N
    if D**3+10*D*(n+1)*(m+1)+certwork>work:raise ValueError('collocation work admission')
    _guard(cap,16_000_000+4096*N+128*(D+1)**2+4096*(n+1)*(m+1))
    T,L,eps,tol=map(_rational,(duration,length,initial_tail_bound,tolerance))
    if T<=0 or L<=0 or eps<0 or tol<=0:raise ValueError('invalid heat parameters')
    a,f=map(_grid,(diffusivity,source));u0=_row(initial)
    for c in (a,f,(u0,)):_precision(c)
    if min(min(r) for r in a)<=0:raise ValueError('strictly positive diffusivity controls required')
    if len(u0)>m+1:raise ValueError('space degree too small')
    initial_row=_elevate((u0,),0,m)[0];v=[[Fraction(0)]*(m+1) for _ in range(n+1)];v[0]=list(initial_row)
    if boundary=='dirichlet':
        if left is None or right is None:raise ValueError('required boundary data')
        le,ri=map(_row,(left,right))
        if len(le)>n+1 or len(ri)>n+1:raise ValueError('time degree too small')
        le=_elevate(tuple((x,) for x in le),n,0);ri=_elevate(tuple((x,) for x in ri),n,0)
        if le[0][0]!=initial_row[0] or ri[0][0]!=initial_row[-1]:raise ValueError('incompatible initial boundary')
        for i in range(1,n+1):v[i][0]=le[i][0];v[i][-1]=ri[i][0]
    elif boundary=='neumann':
        if left is not None or right is not None or initial_row[0]!=initial_row[1] or initial_row[-1]!=initial_row[-2]:raise ValueError('incompatible insulated data')
    else:raise ValueError('unknown boundary')
    import numpy as np
    # One unknown per interior control, with endpoint aliases for zero flux.
    idx=[[(i,j)] + ([(i,0)] if boundary=='neumann' and j==1 else []) + ([(i,m)] if boundary=='neumann' and j==m-1 else []) for i in range(1,n+1) for j in range(1,m)]
    base=np.asarray(v,dtype=np.float64);aa=np.asarray(a,dtype=np.float64);ax=np.asarray(_derivative(a,1),dtype=np.float64);ff=np.asarray(f,dtype=np.float64)
    mat=np.empty((D,D));rhs=np.empty(D);scale=float(T/L**2)
    def ev(c,s,x):return np.asarray(_basis(s,c.shape[0]-1))@c@np.asarray(_basis(x,c.shape[1]-1))
    r=0
    for i in range(1,n+1):
        s=(1-np.cos(np.pi*i/n))/2;bt,dt,_=map(np.asarray,_basis_derivatives(s,n))
        for j in range(1,m):
            x=(1-np.cos(np.pi*j/m))/2;bx,dx,ddx=map(np.asarray,_basis_derivatives(x,m))
            op=np.outer(dt,bx)-scale*np.outer(bt,ev(ax,s,x)*dx+ev(aa,s,x)*ddx)
            mat[r]=[sum(op[k,l] for k,l in group) for group in idx];rhs[r]=float(T)*ev(ff,s,x)-np.sum(op*base);r+=1
    if not np.all(np.isfinite(mat)) or not np.all(np.isfinite(rhs)):raise ValueError('nonfinite collocation system')
    sol=np.linalg.solve(mat,rhs)
    if not np.all(np.isfinite(sol)):raise ValueError('nonfinite collocation result')
    S=1<<rb
    for value,group in zip(sol,idx):
        q=Fraction(round(Fraction(float(value))*S),S);_rational(q)
        for i,j in group:v[i][j]=q
    v=tuple(map(tuple,v))
    cert=continuum_heat_residual_dev(v,a,f,u0,positions,T,L,boundary=boundary,left=left,right=right,initial_tail_bound=eps,bits=bits,max_work=certwork,max_workspace_bytes=cap)
    return HeatCollocationDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',v,cert,tol)
