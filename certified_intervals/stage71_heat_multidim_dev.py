"""DEV96 exact continuum residuals and matrix-free 2D heat candidates.
Tensor Bernstein order is (normalized time, x, y); physical lengths explicit.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb,lcm
from itertools import islice
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import (_grid,_row,_precision,_combine,_derivative,_product,_eval)
from .stage71_heat_candidate_dev import _basis_derivatives
from .core import Interval

@dataclass(frozen=True,slots=True)
class HeatRobinDEVResult:
    error_bound:F
    initial_bound:F
    boundary_bound:F
    residual_bound:F
    final_values:tuple


def continuum_heat_robin_dev(candidate,diffusivity,source,initial,positions,duration,length,*,left,right,initial_tail_bound=0,bits=128,max_work=2_000_000,max_workspace_bytes=_CAP):
    """Robin: alpha*u+beta*a*normal_derivative(u)=g(t), alpha,beta>=0.
    left/right each (alpha,beta,Bernstein g controls). Pure Neumann requires
    exact flux equality, including nonzero flux. Assumes comparison solution.
    Boundary mismatch for alpha>0 is bounded by a constant supersolution.
    """
    N=_nat(len(positions),0,100000);b=_nat(bits,32,256)
    if 400000+1000*N>_nat(max_work,1):raise ValueError('Robin work admission')
    _guard(max_workspace_bytes,24_000_000+4096*N)
    T,L,eps=map(_rational,(duration,length,initial_tail_bound))
    if T<=0 or L<=0 or eps<0:raise ValueError('invalid heat parameters')
    v,a,f=map(_grid,(candidate,diffusivity,source));u0=_row(initial)
    for c in (v,a,f,(u0,)):_precision(c)
    if min(min(r) for r in a)<=0:raise ValueError('positive diffusivity required')
    flux=_product(a,_derivative(v,1));Ebc=F(0)
    for j,sign,data in ((0,-1,left),(-1,1,right)):
        alpha,beta,g=data;alpha,beta=map(_rational,(alpha,beta));g=_row(g);_precision((g,))
        if min(alpha,beta)<0 or alpha+beta==0:raise ValueError('invalid Robin coefficients')
        r=_combine(((alpha,(tuple(row[j] for row in v),)),(beta*sign/L,(tuple(row[j] for row in flux),)),(-1,(g,))))[0]
        defect=max(map(abs,r))
        if alpha==0:
            if defect:raise ValueError('pure Neumann flux mismatch')
        else:Ebc=max(Ebc,defect/alpha)
    E0=max(map(abs,_combine(((1,(v[0],)),(-1,(u0,))))[0]))+eps
    R=_combine(((1,_derivative(v,0)),(-T/L**2,_derivative(flux,1)),(-T,f)))
    Er=sum((max(map(abs,row)) for row in R),F(0))/len(R);E=max(E0,Ebc)+Er
    out=[]
    for x in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        q=_rational(x)/L
        if not 0<=q<=1:raise ValueError('position outside interval')
        z=_eval(v[-1],q);out.append(Interval.bounds(z-E,z+E,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return HeatRobinDEVResult(E,E0,Ebc,Er,tuple(out))


@dataclass(frozen=True,slots=True)
class Heat2DDEVResult:
    error_bound:F
    initial_bound:F
    residual_bound:F
    final_values:tuple

@dataclass(frozen=True,slots=True)
class Heat2DCollocationDEVResult:
    status:str
    candidate:tuple
    certificate:Heat2DDEVResult
    gmres_info:int
    matvecs:int


def _tensor(values,ndim):
    import numpy as np
    # Check sizes before materializing. Inputs must be sized rectangular sequences.
    def parse(v,d):
        if d==0:return _rational(v)
        n=_nat(len(v),1,7);out=tuple(parse(x,d-1) for x in islice(iter(v),n+1))
        if len(out)!=n:raise ValueError('control count mismatch')
        return out
    a=np.asarray(parse(values,ndim),dtype=object)
    if a.ndim!=ndim or any(not 1<=s<=7 for s in a.shape):raise ValueError('tensor shape/degree limit 6')
    den=1
    for x in a.flat:
        den=lcm(den,x.denominator)
        if den.bit_length()>2048:raise ValueError('tensor common denominator precision limit')
    return a


def _diff(a,axis):
    import numpy as np
    n=a.shape[axis]-1
    if n:return np.diff(a,axis=axis)*n
    return np.full(a.shape,F(0),dtype=object)


def _elev(a,shape):
    import numpy as np
    for axis,k in enumerate(shape):
        n=a.shape[axis]-1;m=k-1
        if n==m:continue
        w=np.array([[F(comb(n,i)*comb(m-n,j-i),comb(m,j)) if 0<=j-i<=m-n else F(0) for i in range(n+1)] for j in range(m+1)],dtype=object)
        a=np.moveaxis(np.tensordot(w,a,axes=(1,axis)),0,axis)
    return a


def _sum(terms):
    shape=tuple(max(a.shape[i] for _,a in terms) for i in range(terms[0][1].ndim))
    return sum((c*_elev(a,shape) for c,a in terms))


def _prod(a,b):
    import numpy as np
    shape=tuple(x+y-1 for x,y in zip(a.shape,b.shape));out=np.full(shape,F(0),dtype=object)
    weights=[np.array([[F(comb(n,i)*comb(m,j),comb(n+m,i+j)) for j in range(m+1)] for i in range(n+1)],dtype=object) for n,m in zip((x-1 for x in a.shape),(x-1 for x in b.shape))]
    for i in np.ndindex(a.shape):
        if not a[i]:continue
        w=weights[0][i[0]][:,None,None]*weights[1][i[1]][None,:,None]*weights[2][i[2]][None,None,:]
        sl=tuple(slice(k,k+s) for k,s in zip(i,b.shape));out[sl]+=a[i]*w*b
    return out


def _model(ax,ay,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes):
    N=_nat(len(positions),0,10000);b=_nat(bits,32,256)
    if 2_000_000+1000*N>_nat(max_work,1):raise ValueError('2D residual work admission')
    _guard(max_workspace_bytes,64_000_000+4096*N)
    T=_rational(duration);Lx,Ly=map(_rational,lengths)
    if min(T,Lx,Ly)<=0:raise ValueError('invalid heat scales')
    a,c,f=(_tensor(z,3) for z in (ax,ay,source));u=_tensor(initial,2)
    if min(a.flat)<=0 or min(c.flat)<=0:raise ValueError('positive diagonal diffusivity required')
    return N,b,T,Lx,Ly,a,c,f,u


def _zero_faces(v):
    return all(not any(z.flat) for z in (v[...,0,:],v[...,-1,:],v[..., :,0],v[..., :,-1]))


def continuum_heat_2d_residual_dev(candidate,ax,ay,source,initial,positions,duration,lengths,*,initial_tail_bound=0,bits=128,max_work=5_000_000,max_workspace_bytes=_CAP):
    """Rectangular homogeneous Dirichlet, diagonal positive polynomial diffusion.
    Exact global sup bound via comparison, assuming compatible classical data.
    No mixed derivative terms. All input tensor degrees <=6.
    """
    import numpy as np
    N,b,T,Lx,Ly,a,c,f,u=_model(ax,ay,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes)
    v=_tensor(candidate,3);eps=_rational(initial_tail_bound)
    if eps<0 or not _zero_faces(v) or not _zero_faces(u):raise ValueError('incompatible Dirichlet data')
    E0=max(map(abs,_sum(((1,v[0]),(-1,u))).flat))+eps
    R=_sum(((1,_diff(v,0)),(-T/Lx**2,_diff(_prod(a,_diff(v,1)),1)),(-T/Ly**2,_diff(_prod(c,_diff(v,2)),2)),(-T,f)))
    Er=sum((max(map(abs,row.flat)) for row in R),F(0))/R.shape[0];E=E0+Er
    out=[]
    for x,y in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        x=_rational(x)/Lx;y=_rational(y)/Ly
        if not (0<=x<=1 and 0<=y<=1):raise ValueError('position outside rectangle')
        z=_eval(tuple(_eval(tuple(row),y) for row in v[-1]),x);e=0 if x in (0,1) or y in (0,1) else E
        out.append(Interval.bounds(z-e,z+e,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return Heat2DDEVResult(E,E0,Er,tuple(out))


def solve_continuum_heat_2d_dev(ax,ay,source,initial,positions,duration,lengths,*,degrees=(4,4,4),tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_cycles=12,max_work=20_000_000,max_workspace_bytes=_CAP):
    """Matrix-free tensor collocation, exact independent residual acceptance.
    GMRES nonconvergence may still return valid LIMIT enclosure. No dense D^2 matrix.
    """
    import numpy as np
    from scipy.sparse.linalg import LinearOperator,gmres
    n,m,l=map(lambda x:_nat(x,2,6),degrees);rb=_nat(rounding_bits,8,80);cycles=_nat(max_cycles,1,100)
    tol=_rational(tolerance);eps=_rational(initial_tail_bound)
    if tol<=0 or eps<0:raise ValueError('invalid tolerance or tail')
    D=n*(m-1)*(l-1);restart=min(D,20);N,b,T,Lx,Ly,a,c,f,u=_model(ax,ay,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes)
    work=2_000_000+1000*N+(cycles*(restart+1)+3)*(20*(n+1)*(m+1)*(l+1)*(n+m+l+3)+4*D*(restart+1))
    if work>_nat(max_work,1):raise ValueError('2D collocation work admission')
    _guard(max_workspace_bytes,64_000_000+4096*N+128*D*(restart+1)+4096*(n+1)*(m+1)*(l+1))
    if not _zero_faces(u) or any(x>y for x,y in zip(u.shape,(m+1,l+1))):raise ValueError('incompatible initial controls')
    initial_row=_elev(u,(m+1,l+1));base=np.zeros((n+1,m+1,l+1));base[0]=np.asarray(initial_row,dtype=float)
    nodes=[(1-np.cos(np.pi*np.arange(1,j+(1 if i==0 else 0))/j))/2 for i,j in enumerate((n,m,l))]
    def mats(j,x):return tuple(np.array([_basis_derivatives(t,j)[i] for t in x]) for i in range(3))
    bt,dt,_=mats(n,nodes[0]);bx,dx,ddx=mats(m,nodes[1]);by,dy,ddy=mats(l,nodes[2])
    def ev(v,X,Y,Z):
        # Separable contractions; no repeated einsum path search or dense operator.
        return np.moveaxis(np.tensordot(Z,np.moveaxis(np.tensordot(Y,np.tensordot(X,v,axes=(1,0)),axes=(1,1)),0,1),axes=(1,2)),0,2)
    def at(v):return ev(np.asarray(v,dtype=float),*(mats(j-1,x)[0] for j,x in zip(v.shape,nodes)))
    A,Ax,C,Cy,G=map(at,(a,_diff(a,1),c,_diff(c,2),f));sx=float(T/Lx**2);sy=float(T/Ly**2)
    def apply(v):return ev(v,dt,bx,by)-sx*(Ax*ev(v,bt,dx,by)+A*ev(v,bt,ddx,by))-sy*(Cy*ev(v,bt,bx,dy)+C*ev(v,bt,bx,ddy))
    rhs=(float(T)*G-apply(base)).ravel();calls=0
    def mv(x):
        nonlocal calls
        calls+=1;v=np.zeros_like(base);v[1:,1:-1,1:-1]=x.reshape(n,m-1,l-1);return apply(v).ravel()
    if not np.all(np.isfinite(rhs)):raise ValueError('nonfinite 2D candidate system')
    sol,info=gmres(LinearOperator((D,D),matvec=mv,dtype=np.float64),rhs,rtol=1e-12,atol=0,restart=restart,maxiter=cycles)
    if not np.all(np.isfinite(sol)):raise ValueError('nonfinite 2D candidate')
    v=np.full(base.shape,F(0),dtype=object);v[0]=initial_row;S=1<<rb
    v[1:,1:-1,1:-1]=np.array([_rational(F(round(F(float(x))*S),S)) for x in sol],dtype=object).reshape(n,m-1,l-1)
    candidate=tuple(tuple(tuple(row) for row in plane) for plane in v)
    cert=continuum_heat_2d_residual_dev(candidate,ax,ay,source,initial,positions,duration,lengths,initial_tail_bound=eps,bits=b,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    return Heat2DCollocationDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidate,cert,int(info),calls)

@dataclass(frozen=True,slots=True)
class PiecewiseHeatDEVResult:
    error_bound:F
    initial_bound:F
    residual_bound:F
    cell_count:int
    final_values:tuple


def continuum_heat_piecewise_dev(candidates,diffusivities,sources,initials,positions,duration,breakpoints,*,left,right,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Spatial Bernstein cells, exact temperature and flux transmission.
    Fixed or time-dependent Dirichlet outer boundaries. Diffusivity may jump
    between cells. Assumes continuous comparison solution of the transmission
    problem. Exact flux matching is mandatory; no interface defect ignored.
    """
    from bisect import bisect_right
    from .stage71_heat_residual_dev import _same_trace,_elevate
    C=_nat(len(candidates),1,256);N=_nat(len(positions),0,100000);b=_nat(bits,32,256)
    if any(len(z)!=C for z in (diffusivities,sources,initials)) or len(breakpoints)!=C+1:raise ValueError('cell count mismatch')
    if 400000*C+1000*N>_nat(max_work,1):raise ValueError('piecewise heat work admission')
    _guard(max_workspace_bytes,24_000_000+4096*N+2_000_000*C)
    T,eps=map(_rational,(duration,initial_tail_bound));xs=tuple(map(_rational,breakpoints))
    if T<=0 or eps<0 or len(xs)!=C+1 or any(y<=x for x,y in zip(xs,xs[1:])):raise ValueError('invalid cell geometry')
    le,ri=map(_row,(left,right));_precision((le,));_precision((ri,))
    E0=F(0);envelopes=[];rows=[];previous_v=previous_flux=None
    for i,(vv,aa,ff,uu) in enumerate(zip(candidates,diffusivities,sources,initials)):
        if i>=C:raise ValueError('cell count mismatch')
        v,a,f=map(_grid,(vv,aa,ff));u=_row(uu);L=xs[i+1]-xs[i]
        for z in (v,a,f,(u,)):_precision(z)
        if min(min(row) for row in a)<=0:raise ValueError('positive diffusivity required')
        flux=tuple(tuple(q/L for q in row) for row in _product(a,_derivative(v,1)))
        lv=tuple(row[0] for row in v);lf=tuple(row[0] for row in flux)
        if not _same_trace(lv,le if i==0 else previous_v):raise ValueError('temperature trace mismatch')
        if i and not _same_trace(lf,previous_flux):raise ValueError('interface flux mismatch')
        previous_v=tuple(row[-1] for row in v);previous_flux=tuple(row[-1] for row in flux)
        E0=max(E0,max(map(abs,_combine(((1,(v[0],)),(-1,(u,))))[0])))
        R=_combine(((1,_derivative(v,0)),(-T/L,_derivative(flux,1)),(-T,f)))
        envelopes.append(tuple(max(map(abs,row)) for row in R));rows.append(v[-1])
    if len(rows)!=C or not _same_trace(previous_v,ri):raise ValueError('right boundary mismatch')
    d=max(map(len,envelopes))-1
    # Degree elevation of each nonnegative temporal majorant before max.
    env=[_elevate(tuple((x,) for x in row),d,0) for row in envelopes]
    Er=sum((max(z[i][0] for z in env) for i in range(d+1)),F(0))/(d+1);E0+=eps;E=E0+Er
    out=[]
    for x in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        x=_rational(x)
        if not xs[0]<=x<=xs[-1]:raise ValueError('position outside domain')
        i=min(C-1,bisect_right(xs,x)-1);q=(x-xs[i])/(xs[i+1]-xs[i]);z=_eval(rows[i],q);e=0 if x in (xs[0],xs[-1]) else E
        out.append(Interval.bounds(z-e,z+e,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return PiecewiseHeatDEVResult(E,E0,Er,C,tuple(out))
