"""DEV97 constrained matrix-free heat collocation with exact transmission.
Endpoint diffusivities must be constant in normalized time. Interior may vary.
Numerical candidates are never accepted without the independent DEV96 certificate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _grid,_row,_precision,_elevate,_derivative
from .stage71_heat_candidate_dev import _basis_derivatives
from .stage71_heat_multidim_dev import continuum_heat_robin_dev,continuum_heat_piecewise_dev

@dataclass(frozen=True,slots=True)
class HeatTransmissionDEVResult:
    status:str
    candidates:tuple
    certificate:object
    gmres_info:int
    matvecs:int


def _solve(diffusivities,sources,initials,positions,duration,breakpoints,left,right,robin,*,time_degree,space_degree,tolerance,rounding_bits,initial_tail_bound,bits,max_cycles,max_work,max_workspace_bytes):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator,gmres
    C=_nat(len(diffusivities),1,64);N=_nat(len(positions),0,100000)
    n=_nat(time_degree,1,16);m=_nat(space_degree,3,16);rb=_nat(rounding_bits,8,80);cycles=_nat(max_cycles,1,100)
    D=n*C*(m-1);restart=min(20,D);K=C*(m-1)
    work=400000*C+1000*N+(cycles*(restart+1)+4)*(30*C*(n+1)*(m+1)*(n+m+2)+8*D*(restart+1))
    if work>_nat(max_work,1):raise ValueError('transmission collocation work admission')
    _guard(max_workspace_bytes,24_000_000+2_000_000*C+4096*N+128*D*(restart+1)+8192*C*(n+1)*(m+1))
    if len(sources)!=C or len(initials)!=C or len(breakpoints)!=C+1 or (robin and C!=1):raise ValueError('cell count mismatch')
    T,eps,tol=map(_rational,(duration,initial_tail_bound,tolerance));xs=tuple(map(_rational,breakpoints));L=tuple(y-x for x,y in zip(xs,xs[1:]))
    if T<=0 or min(L)<=0 or eps<0 or tol<=0:raise ValueError('invalid heat parameters')
    a=tuple(map(_grid,diffusivities));f=tuple(map(_grid,sources));u=tuple(map(_row,initials))
    for z in (*a,*f,*((r,) for r in u)):_precision(z)
    if any(min(min(row) for row in z)<=0 for z in a):raise ValueError('positive diffusivity required')
    if any(any(row[j]!=z[0][j] for row in z) for z in a for j in (0,-1)):raise ValueError('time-varying endpoint diffusivity unsupported')
    if any(len(z)>m+1 for z in u):raise ValueError('initial space degree too large')
    u=tuple(_elevate((z,),0,m)[0] for z in u)
    def bc(data,sign):
        alpha,beta,g=data;alpha,beta=map(_rational,(alpha,beta));g=_row(g);_precision((g,))
        if min(alpha,beta)<0 or alpha+beta==0 or len(g)>n+1:raise ValueError('invalid boundary controls')
        g=_elevate(tuple((x,) for x in g),n,0)
        return alpha,beta*sign,tuple(x[0] for x in g)
    le=bc(left if robin else (1,0,left),-1);ri=bc(right if robin else (1,0,right),1)
    # Exact row reconstruction from one scalar per outer face, two per
    # internal face (temperature, physical +x flux), and interior controls.
    # Affine sparse map is reused in every temporal control row.
    scaleL=tuple(L[i]/(m*a[i][0][0]) for i in range(C));scaleR=tuple(L[i]/(m*a[i][0][-1]) for i in range(C))
    def boundary(z,b,g):
        alpha,beta,_=b
        # Choose the larger pivot in the natural endpoint-control equation.
        # Here flux is a separate unknown, so avoid division by tiny alpha
        # by solving for flux whenever |beta| >= alpha and beta != 0.
        if beta and abs(beta)>=alpha:return z,(g-alpha*z)/beta
        return (g-beta*z)/alpha,z
    def reconstruct(z,gl,gr):
        lv,lf=boundary(z[0],le,gl);rv,rf=boundary(z[1],ri,gr)
        faces=[(lv,lf)]+[(z[2*i],z[2*i+1]) for i in range(1,C)]+[(rv,rf)]
        out=[]
        for i in range(C):
            vl,jl=faces[i];vr,jr=faces[i+1];off=2*C+i*(m-3)
            out.append((vl,vl+scaleL[i]*jl,*z[off:off+m-3],vr-scaleR[i]*jr,vr))
        return tuple(out)
    # Exact compatibility at t=0; no projection of supplied initial data.
    for i in range(C):
        lflux=(u[i][1]-u[i][0])/scaleL[i];rflux=(u[i][-1]-u[i][-2])/scaleR[i]
        if i and (u[i][0]!=u[i-1][-1] or lflux!=(u[i-1][-1]-u[i-1][-2])/scaleR[i-1]):raise ValueError('incompatible initial interface')
        if i==0 and le[0]*u[i][0]+le[1]*lflux!=le[2][0]:raise ValueError('incompatible initial left boundary')
        if i==C-1 and ri[0]*u[i][-1]+ri[1]*rflux!=ri[2][0]:raise ValueError('incompatible initial right boundary')
    zero=[F(0)]*K
    base_exact=[u]+[reconstruct(zero,le[2][i],ri[2][i]) for i in range(1,n+1)]
    # Sparse local map. Each column affects at most two cells, four controls.
    # Construct by direct local formula: two boundary and C-1 interior faces.
    rows=[];cols=[];vals=[]
    def add(i,j,k,v):
        if v:rows.append(i*(m+1)+j);cols.append(k);vals.append(float(v))
    def face(i,k,v,j):
        if i<C:add(i,0,k,v);add(i,1,k,v+scaleL[i]*j)
        if i>0:add(i-1,m,k,v);add(i-1,m-1,k,v-scaleR[i-1]*j)
    face(0,0,*boundary(F(1),le,F(0)));face(C,1,*boundary(F(1),ri,F(0)))
    for i in range(1,C):face(i,2*i,F(1),F(0));face(i,2*i+1,F(0),F(1))
    for i in range(C):
        for j in range(m-3):add(i,j+2,2*C+i*(m-3)+j,F(1))
    P=csr_matrix((vals,(rows,cols)),shape=(C*(m+1),K));base=np.asarray(base_exact,dtype=float).transpose(1,0,2)
    s=(1-np.cos(np.pi*np.arange(1,n+1)/n))/2;q=(1-np.cos(np.pi*np.arange(1,m)/m))/2
    def mats(k,x):return tuple(np.array([_basis_derivatives(t,k)[i] for t in x]) for i in range(3))
    bt,dt,_=mats(n,s);bx,dx,ddx=mats(m,q)
    def ev(z):return mats(len(z)-1,s)[0]@np.asarray(z,dtype=float)@mats(len(z[0])-1,q)[0].T
    A=np.array([ev(z) for z in a]);Ax=np.array([ev(_derivative(z,1)) for z in a]);G=np.array([ev(z) for z in f]);lam=np.array([float(T/x**2) for x in L])[:,None,None]
    def apply(v):return dt@v@bx.T-lam*(Ax*(bt@v@dx.T)+A*(bt@v@ddx.T))
    rhs=(float(T)*G-apply(base)).ravel();calls=0
    def mv(z):
        nonlocal calls
        calls+=1;v=np.zeros_like(base);v[:,1:,:]=(P@z.reshape(n,K).T).T.reshape(n,C,m+1).transpose(1,0,2);return apply(v).ravel()
    if not np.all(np.isfinite(rhs)) or not np.all(np.isfinite(P.data)):raise ValueError('nonfinite collocation system')
    sol,info=gmres(LinearOperator((D,D),matvec=mv,dtype=np.float64),rhs,rtol=1e-12,atol=0,restart=restart,maxiter=cycles)
    if not np.all(np.isfinite(sol)):raise ValueError('nonfinite collocation candidate')
    S=1<<rb;exact=[u]+[reconstruct(tuple(_rational(F(round(F(float(x))*S),S)) for x in row),le[2][i],ri[2][i]) for i,row in enumerate(sol.reshape(n,K),1)]
    candidates=tuple(tuple(row[i] for row in exact) for i in range(C))
    if robin:cert=continuum_heat_robin_dev(candidates[0],a[0],f[0],u[0],positions,T,L[0],left=left,right=right,initial_tail_bound=eps,bits=bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    else:cert=continuum_heat_piecewise_dev(candidates,a,f,u,positions,T,xs,left=left,right=right,initial_tail_bound=eps,bits=bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    return HeatTransmissionDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidates,cert,int(info),calls)


def solve_continuum_heat_robin_dev(diffusivity,source,initial,positions,duration,length,*,left,right,time_degree=4,space_degree=5,tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_cycles=12,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Exact boundary-constrained candidate; constant endpoint diffusivities."""
    return _solve((diffusivity,),(source,),(initial,),positions,duration,(0,length),left,right,True,time_degree=time_degree,space_degree=space_degree,tolerance=tolerance,rounding_bits=rounding_bits,initial_tail_bound=initial_tail_bound,bits=bits,max_cycles=max_cycles,max_work=max_work,max_workspace_bytes=max_workspace_bytes)


def solve_continuum_heat_piecewise_dev(diffusivities,sources,initials,positions,duration,breakpoints,*,left,right,time_degree=4,space_degree=5,tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_cycles=12,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Exact temperature/flux constraints; constant face diffusivities."""
    return _solve(diffusivities,sources,initials,positions,duration,breakpoints,left,right,False,time_degree=time_degree,space_degree=space_degree,tolerance=tolerance,rounding_bits=rounding_bits,initial_tail_bound=initial_tail_bound,bits=bits,max_cycles=max_cycles,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
