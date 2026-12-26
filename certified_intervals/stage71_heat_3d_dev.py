"""DEV98: rectangular 3D full-tensor continuum heat, independent exact residual.
Tensor Bernstein order (t,x,y,z). Homogeneous Dirichlet, rational model.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb,prod
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _eval
from .stage71_heat_candidate_dev import _basis_derivatives
from .stage71_heat_multidim_dev import _tensor,_diff,_elev,_sum
from .core import Interval

@dataclass(frozen=True,slots=True)
class Heat3DDEVResult:
    error_bound:F
    initial_bound:F
    residual_bound:F
    final_values:tuple

@dataclass(frozen=True,slots=True)
class Heat3DCollocationDEVResult:
    status:str
    candidate:tuple
    certificate:Heat3DDEVResult
    gmres_info:int
    matvecs:int


def _product(a,b):
    import numpy as np
    shape=tuple(x+y-1 for x,y in zip(a.shape,b.shape));out=np.full(shape,F(0),dtype=object)
    weights=[np.array([[F(comb(n,i)*comb(m,j),comb(n+m,i+j)) for j in range(m+1)] for i in range(n+1)],dtype=object) for n,m in zip((x-1 for x in a.shape),(x-1 for x in b.shape))]
    for i in np.ndindex(a.shape):
        if not a[i]:continue
        w=F(1)
        for k in range(a.ndim):
            sh=[1]*a.ndim;sh[k]=b.shape[k];w=w*weights[k][i[k]].reshape(sh)
        sl=tuple(slice(k,k+s) for k,s in zip(i,b.shape));out[sl]+=a[i]*w*b
    return out


def _bounded_tensor(v,d):
    # Bound input shape before recursively materializing the full tensor.
    def check(x,k):
        if k:
            n=_nat(len(x),1,5)
            for i in range(n):check(x[i],k-1)
    check(v,d)
    return _tensor(v,d)


def _zero_faces(v):
    return all(not any(v.take(j,axis=ax).flat) for ax in range(v.ndim-3,v.ndim) for j in (0,-1))


def _model(diagonal,cross,source,initial,positions,duration,lengths,bits,max_workspace_bytes):
    import numpy as np
    N=_nat(len(positions),0,10000);b=_nat(bits,32,256)
    _guard(max_workspace_bytes,112_000_000+8192*N)
    T=_rational(duration);L=tuple(map(_rational,lengths))
    if len(L)!=3 or min((T,)+L)<=0:raise ValueError('invalid physical scales')
    if len(diagonal)!=3 or len(cross)!=3:raise ValueError('three diagonal and three cross controls required')
    a,c,e=(_bounded_tensor(z,4) for z in diagonal);h,i,j=(_bounded_tensor(z,4) for z in cross)
    f=_bounded_tensor(source,4);u=_bounded_tensor(initial,3)
    shape=tuple(max(z.shape[k] for z in (a,c,e,h,i,j)) for k in range(4))
    for x,y,z,p,q,r in zip(*(_elev(v,shape).flat for v in (a,c,e,h,i,j))):
        if x<=0 or x*y-p*p<=0 or x*y*z+2*p*q*r-x*r*r-y*q*q-z*p*p<=0:
            raise ValueError('strictly positive-definite diffusion controls required')
    A=((a,h,i),(h,c,j),(i,j,e))
    return N,b,T,L,A,f,u


def _admit(A,vshape,N,max_work,max_workspace_bytes,extra=0,extra_memory=0):
    # Logical operation/entry proxies; not Python bigint bit complexity or RSS.
    # All inputs degrees <=4, product degrees <=8, 9^4 residual controls.
    pairs=sum(a.size*prod(vshape) for row in A for a in row)
    work=2_000_000+12*pairs+2000*N+extra
    if work>_nat(max_work,1):raise ValueError('3D continuum work admission')
    _guard(max_workspace_bytes,112_000_000+8192*N+extra_memory)


def continuum_heat_3d_residual_dev(candidate,diagonal,cross,source,initial,positions,duration,lengths,*,initial_tail_bound=0,bits=128,max_work=50_000_000,max_workspace_bytes=_CAP):
    """Full symmetric tensor; cross controls ordered xy,xz,yz. Strict SPD
    Bernstein controls imply uniform ellipticity. Assumes compatible comparison
    solution. Exact Bernstein bound covers the entire space-time cylinder.
    """
    N,b,T,L,A,f,u=_model(diagonal,cross,source,initial,positions,duration,lengths,bits,max_workspace_bytes)
    v=_bounded_tensor(candidate,4);eps=_rational(initial_tail_bound)
    _admit(A,v.shape,N,max_work,max_workspace_bytes)
    if eps<0 or not _zero_faces(v) or not _zero_faces(u):raise ValueError('incompatible Dirichlet data')
    E0=max(map(abs,_sum(((1,v[0]),(-1,u))).flat))+eps
    grad=[_diff(v,k+1) for k in range(3)]
    terms=[(1,_diff(v,0)),(-T,f)]
    # Avoid creating 9 simultaneous product tensors; combine row fluxes first.
    for i in range(3):
        flux=_sum(tuple((1/L[j],_product(A[i][j],grad[j])) for j in range(3)))
        terms.append((-T/L[i],_diff(flux,i+1)))
    R=_sum(tuple(terms));Er=sum((max(map(abs,row.flat)) for row in R),F(0))/R.shape[0];E=E0+Er
    out=[]
    for xyz in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        x,y,z=tuple(_rational(q)/l for q,l in zip(xyz,L))
        if len(xyz)!=3 or not all(0<=q<=1 for q in (x,y,z)):raise ValueError('position outside box')
        val=_eval(tuple(_eval(tuple(_eval(tuple(row),z) for row in plane),y) for plane in v[-1]),x)
        err=0 if any(q in (0,1) for q in (x,y,z)) else E
        out.append(Interval.bounds(val-err,val+err,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return Heat3DDEVResult(E,E0,Er,tuple(out))


def solve_continuum_heat_3d_dev(diagonal,cross,source,initial,positions,duration,lengths,*,degrees=(2,3,3,3),tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_cycles=12,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Matrix-free separable collocation; FP64 candidate only, exact CPU acceptance."""
    import numpy as np
    from scipy.sparse.linalg import LinearOperator,gmres
    n,m,l,p=map(lambda x:_nat(x,2,4),degrees);rb=_nat(rounding_bits,8,80);cycles=_nat(max_cycles,1,100)
    tol,eps=map(_rational,(tolerance,initial_tail_bound))
    if tol<=0 or eps<0:raise ValueError('invalid tolerance or tail')
    N,b,T,L,A,f,u=_model(diagonal,cross,source,initial,positions,duration,lengths,bits,max_workspace_bytes)
    shape=(n+1,m+1,l+1,p+1);D=n*(m-1)*(l-1)*(p-1);restart=min(D,20)
    # Tensor contraction work proxy, including all mixed derivatives and restart workspace.
    extra=(cycles*(restart+1)+3)*(80*prod(shape)*sum(shape)+8*D*(restart+1))
    _admit(A,shape,N,max_work,max_workspace_bytes,extra,128*D*(restart+1)+8192*prod(shape))
    if not _zero_faces(u) or any(x>y for x,y in zip(u.shape,shape[1:])):raise ValueError('incompatible initial controls')
    initial_row=_elev(u,shape[1:]);base=np.zeros(shape);base[0]=np.asarray(initial_row,dtype=float)
    nodes=[(1-np.cos(np.pi*np.arange(1,k+(1 if i==0 else 0))/k))/2 for i,k in enumerate((n,m,l,p))]
    def mats(k,x):return tuple(np.array([_basis_derivatives(t,k)[i] for t in x]) for i in range(3))
    matrices=[mats(k,x) for k,x in zip((n,m,l,p),nodes)]
    def ev(v,M):
        for ax,X in enumerate(M):v=np.moveaxis(np.tensordot(X,v,axes=(1,ax)),0,ax)
        return v
    def at(v):return ev(np.asarray(v,dtype=float),[mats(k-1,x)[0] for k,x in zip(v.shape,nodes)])
    def derivative(v,axes):return ev(v,[M[axes.count(i)] for i,M in enumerate(matrices)])
    # Cache evaluated coefficients, and sum coefficient derivatives by column.
    scaled=[[float(T/(L[i]*L[j]))*at(A[i][j]) for j in range(3)] for i in range(3)]
    drift=[sum(float(T/(L[i]*L[j]))*at(_diff(A[i][j],i+1)) for i in range(3)) for j in range(3)]
    G=float(T)*at(f)
    def apply(v):
        r=derivative(v,(0,))
        for j in range(3):
            r-=drift[j]*derivative(v,(j+1,))
            r-=scaled[j][j]*derivative(v,(j+1,j+1))
            for i in range(j):r-=2*scaled[i][j]*derivative(v,(i+1,j+1))
        return r
    rhs=(G-apply(base)).ravel();calls=0
    def mv(z):
        nonlocal calls
        calls+=1;v=np.zeros_like(base);v[1:,1:-1,1:-1,1:-1]=z.reshape(n,m-1,l-1,p-1);return apply(v).ravel()
    if not np.all(np.isfinite(rhs)):raise ValueError('nonfinite tensor system')
    sol,info=gmres(LinearOperator((D,D),matvec=mv,dtype=np.float64),rhs,rtol=1e-12,atol=0,restart=restart,maxiter=cycles)
    if not np.all(np.isfinite(sol)):raise ValueError('nonfinite tensor candidate')
    v=np.full(shape,F(0),dtype=object);v[0]=initial_row;S=1<<rb
    v[1:,1:-1,1:-1,1:-1]=np.array([_rational(F(round(F(float(x))*S),S)) for x in sol],dtype=object).reshape(n,m-1,l-1,p-1)
    def tup(x):return tuple(tup(y) for y in x) if isinstance(x,np.ndarray) else x
    candidate=tup(v)
    cert=continuum_heat_3d_residual_dev(candidate,diagonal,cross,source,initial,positions,T,L,initial_tail_bound=eps,bits=b,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    return Heat3DCollocationDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidate,cert,int(info),calls)
