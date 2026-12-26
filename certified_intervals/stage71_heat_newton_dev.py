"""Sparse matrix-free FP64 Newton candidate with exact residual acceptance.
No continuum or hardware certification. Reject inadequate candidates.
"""
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .stage71_adaptive_physics_dev import certify_implicit_radiative_heat_candidate_dev,ImplicitRadiativeHeatDEVResult


def accelerated_implicit_radiative_heat_dev(temperature,capacity,edges,step,*,edge_count,tolerance=F(1,10**9),grid_bits=64,max_newton=50,restart=20,max_matvec=10000,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Matrix-free damped Newton-GMRES; exact weighted-l1 residual certificate.
    Candidate solve in SciPy/NumPy FP64, no trust in floating-point convergence.
    Explicit work/admission caps. Raises if the target exact enclosure fails.
    """
    import numpy as np
    from scipy.sparse.linalg import LinearOperator,gmres
    n=_nat(len(temperature),1,100000);m=_nat(edge_count,0,1000000);b=_nat(grid_bits,8,128);rb=_nat(max_rational_bits,256,65536);nit=_nat(max_newton,1,10000);rs=min(n,_nat(restart,1,128));lim=_nat(max_matvec,1,1000000)
    certificate_need=65536+(12*n+4*m)*(192+2*((rb+7)//8))
    _guard(max_workspace_bytes,certificate_need+65536+1024*n+1024*m+32*n*(rs+8)+32*rs*rs)
    T=tuple(_rational(x) for x in _bounded(temperature,n));C=tuple(_rational(x) for x in _bounded(capacity,n));h=_rational(step);tol=_rational(tolerance)
    if min(T)<0 or min(C)<=0 or h<0 or tol<=0:raise ValueError('invalid thermal input')
    e=[]
    for u,v,g,s in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);g=_rational(g);s=_rational(s)
        if u==v or min(g,s)<0:raise ValueError('invalid edge')
        e.append((u,v,g,s))
    energy=sum(x*y for x,y in zip(C,T));a=min(T);z=max(T)
    if a==z or not h:return ImplicitRadiativeHeatDEVResult(T,T,energy,0,F(0))
    scale=max(F(1),z);S=1<<b
    u=np.array([x[0] for x in e],dtype=np.int64);v=np.array([x[1] for x in e],dtype=np.int64)
    g=np.array([float(h*x[2]) for x in e]);s=np.array([float(h*x[3]*scale**3) for x in e]);c=np.array([float(x) for x in C]);t=np.array([float(x/scale) for x in T]);x=t.copy();lo=float(a/scale);hi=float(z/scale)
    if not all(np.isfinite(y).all() for y in (g,s,c,t)) or min(c)<=0:raise ValueError('FP64 candidate range')
    def divergence(flux):return np.bincount(u,weights=flux,minlength=n)-np.bincount(v,weights=flux,minlength=n)
    G=np.bincount(u,weights=g,minlength=n)+np.bincount(v,weights=g,minlength=n)
    R=np.bincount(u,weights=s,minlength=n)+np.bincount(v,weights=s,minlength=n)
    def residual(y):
        y4=y**4;return c*(y-t)+divergence(g*(y[u]-y[v])+s*(y4[u]-y4[v]))
    matvecs=0
    for i in range(nit+1):
        candidate=tuple(min(z,max(a,F(round(F(float(y))*scale*S),S))) for y in x)
        cert=certify_implicit_radiative_heat_candidate_dev(T,C,e,h,candidate,edge_count=m,max_rational_bits=rb,max_workspace_bytes=certificate_need)
        width=max(y-v for v,y in zip(cert.lower,cert.upper))
        if width<=tol:return ImplicitRadiativeHeatDEVResult(cert.lower,cert.upper,energy,i,width)
        if i==nit:break
        f=residual(x);d=4*x**3;diagonal=c+G+R*d
        if not np.isfinite(f).all() or not np.isfinite(diagonal).all() or np.any(diagonal<=0):raise ValueError('FP64 candidate range')
        def mv(y):
            nonlocal matvecs
            matvecs+=1
            if matvecs>lim:raise ValueError('Newton matvec limit')
            dy=d*y;return c*y+divergence(g*(y[u]-y[v])+s*(dy[u]-dy[v]))
        A=LinearOperator((n,n),matvec=mv,dtype=np.float64);M=LinearOperator((n,n),matvec=lambda y:y/diagonal,dtype=np.float64)
        correction,info=gmres(A,-f,M=M,restart=rs,maxiter=max(1,min(100,lim//rs)),rtol=1e-12,atol=0.0)
        if not np.isfinite(correction).all():raise ValueError('nonfinite Newton correction')
        old=np.linalg.norm(f/diagonal,np.inf);accepted=False
        for j in range(32):
            trial=np.clip(x+2.0**(-j)*correction,lo,hi);v0=np.linalg.norm(residual(trial)/diagonal,np.inf)
            if v0<old:x=trial;accepted=True;break
        if not accepted:break
    raise ValueError('exact thermal residual target not attained')
