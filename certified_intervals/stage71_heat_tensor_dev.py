"""DEV97 full symmetric diffusion tensor on a rectangle, exact residual proof.
Uniform ellipticity is sufficient via positive-definite Bernstein controls.
"""
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _eval
from .stage71_heat_candidate_dev import _basis_derivatives
from .stage71_heat_multidim_dev import (_tensor,_diff,_elev,_sum,_prod,_zero_faces,Heat2DDEVResult,Heat2DCollocationDEVResult)
from .core import Interval


def _model(ax,ay,axy,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes):
    N=_nat(len(positions),0,10000);b=_nat(bits,32,256)
    if 4_000_000+1000*N>_nat(max_work,1):raise ValueError('tensor residual work admission')
    _guard(max_workspace_bytes,88_000_000+4096*N)
    T=_rational(duration);Lx,Ly=map(_rational,lengths)
    if min(T,Lx,Ly)<=0:raise ValueError('invalid physical scales')
    a,c,h,f=(_tensor(z,3) for z in (ax,ay,axy,source));u=_tensor(initial,2)
    shape=tuple(max(a.shape[i],c.shape[i],h.shape[i]) for i in range(3))
    for x,y,z in zip(_elev(a,shape).flat,_elev(c,shape).flat,_elev(h,shape).flat):
        if x<=0 or y<=0 or x*y<=z*z:raise ValueError('strictly positive-definite diffusion controls required')
    return N,b,T,Lx,Ly,a,c,h,f,u


def continuum_heat_tensor_residual_dev(candidate,ax,ay,axy,source,initial,positions,duration,lengths,*,initial_tail_bound=0,bits=128,max_work=10_000_000,max_workspace_bytes=_CAP):
    """Exact certificate for div(A grad u), symmetric polynomial A, zero Dirichlet.
    A control SPD check suffices for uniform ellipticity by convexity. The
    domain is a physical rectangle. Caller supplies a compatible comparison problem.
    """
    N,b,T,Lx,Ly,a,c,h,f,u=_model(ax,ay,axy,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes)
    v=_tensor(candidate,3);eps=_rational(initial_tail_bound)
    if eps<0 or not _zero_faces(v) or not _zero_faces(u):raise ValueError('incompatible Dirichlet data')
    E0=max(map(abs,_sum(((1,v[0]),(-1,u))).flat))+eps
    vq,vr=_diff(v,1),_diff(v,2)
    R=_sum(((1,_diff(v,0)),(-T/Lx**2,_diff(_prod(a,vq),1)),(-T/Ly**2,_diff(_prod(c,vr),2)),(-T/(Lx*Ly),_diff(_prod(h,vr),1)),(-T/(Lx*Ly),_diff(_prod(h,vq),2)),(-T,f)))
    Er=sum((max(map(abs,row.flat)) for row in R),F(0))/R.shape[0];E=E0+Er
    out=[]
    for x,y in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        x=_rational(x)/Lx;y=_rational(y)/Ly
        if not(0<=x<=1 and 0<=y<=1):raise ValueError('position outside rectangle')
        z=_eval(tuple(_eval(tuple(row),y) for row in v[-1]),x);e=0 if x in (0,1) or y in (0,1) else E
        out.append(Interval.bounds(z-e,z+e,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return Heat2DDEVResult(E,E0,Er,tuple(out))


def solve_continuum_heat_tensor_dev(ax,ay,axy,source,initial,positions,duration,lengths,*,degrees=(3,4,4),tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_cycles=12,max_work=40_000_000,max_workspace_bytes=_CAP):
    """Matrix-free full tensor candidate with independent exact residual replay."""
    import numpy as np
    from scipy.sparse.linalg import LinearOperator,gmres
    n,m,l=map(lambda x:_nat(x,2,6),degrees);rb=_nat(rounding_bits,8,80);cycles=_nat(max_cycles,1,100)
    tol,eps=map(_rational,(tolerance,initial_tail_bound));D=n*(m-1)*(l-1);restart=min(D,20)
    if tol<=0 or eps<0:raise ValueError('invalid tolerance or tail')
    N,b,T,Lx,Ly,a,c,h,f,u=_model(ax,ay,axy,source,initial,positions,duration,lengths,bits,max_work,max_workspace_bytes)
    work=4_000_000+1000*N+(cycles*(restart+1)+3)*(40*(n+1)*(m+1)*(l+1)*(n+m+l+3)+4*D*(restart+1))
    if work>_nat(max_work,1):raise ValueError('tensor collocation work admission')
    _guard(max_workspace_bytes,88_000_000+4096*N+128*D*(restart+1)+8192*(n+1)*(m+1)*(l+1))
    if not _zero_faces(u) or any(x>y for x,y in zip(u.shape,(m+1,l+1))):raise ValueError('incompatible initial controls')
    initial_row=_elev(u,(m+1,l+1));base=np.zeros((n+1,m+1,l+1));base[0]=np.asarray(initial_row,dtype=float)
    nodes=[(1-np.cos(np.pi*np.arange(1,j+(1 if i==0 else 0))/j))/2 for i,j in enumerate((n,m,l))]
    def mats(j,x):return tuple(np.array([_basis_derivatives(t,j)[i] for t in x]) for i in range(3))
    bt,dt,_=mats(n,nodes[0]);bx,dx,ddx=mats(m,nodes[1]);by,dy,ddy=mats(l,nodes[2])
    def ev(v,X,Y,Z):return np.moveaxis(np.tensordot(Z,np.moveaxis(np.tensordot(Y,np.tensordot(X,v,axes=(1,0)),axes=(1,1)),0,1),axes=(1,2)),0,2)
    def at(v):return ev(np.asarray(v,dtype=float),*(mats(j-1,x)[0] for j,x in zip(v.shape,nodes)))
    A,Ax,C,Cy,H,Hx,Hy,G=map(at,(a,_diff(a,1),c,_diff(c,2),h,_diff(h,1),_diff(h,2),f))
    sx,sy,sxy=map(float,(T/Lx**2,T/Ly**2,T/(Lx*Ly)))
    def apply(v):
        q=ev(v,bt,dx,by);r=ev(v,bt,bx,dy)
        return ev(v,dt,bx,by)-sx*(Ax*q+A*ev(v,bt,ddx,by))-sy*(Cy*r+C*ev(v,bt,bx,ddy))-sxy*(Hx*r+Hy*q+2*H*ev(v,bt,dx,dy))
    rhs=(float(T)*G-apply(base)).ravel();calls=0
    def mv(z):
        nonlocal calls
        calls+=1;v=np.zeros_like(base);v[1:,1:-1,1:-1]=z.reshape(n,m-1,l-1);return apply(v).ravel()
    if not np.all(np.isfinite(rhs)):raise ValueError('nonfinite tensor system')
    sol,info=gmres(LinearOperator((D,D),matvec=mv,dtype=np.float64),rhs,rtol=1e-12,atol=0,restart=restart,maxiter=cycles)
    if not np.all(np.isfinite(sol)):raise ValueError('nonfinite tensor candidate')
    v=np.full(base.shape,F(0),dtype=object);v[0]=initial_row;S=1<<rb
    v[1:,1:-1,1:-1]=np.array([_rational(F(round(F(float(x))*S),S)) for x in sol],dtype=object).reshape(n,m-1,l-1)
    candidate=tuple(tuple(tuple(row) for row in plane) for plane in v)
    cert=continuum_heat_tensor_residual_dev(candidate,ax,ay,axy,source,initial,positions,T,(Lx,Ly),initial_tail_bound=eps,bits=b,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    return Heat2DCollocationDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidate,cert,int(info),calls)
