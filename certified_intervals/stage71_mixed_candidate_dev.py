"""Bounded mixed-face 3D heat candidates; exact pure Neumann constraints.
FP64 least squares is a proposal only. Independent DEV101 verifier accepts.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb,prod
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_candidate_dev import _basis_derivatives
from .stage71_heat_multidim_dev import _elev,_diff
from .stage71_heat_3d_dev import _model,_admit,_bounded_tensor
from .stage71_mixed_heat3d_dev import continuum_mixed_heat_3d_residual_dev

@dataclass(frozen=True,slots=True)
class MixedHeat3DCollocationDEVResult:
    status:str
    candidate:tuple
    certificate:object
    free_coefficients:int
    exact_constraint_rank:int
    numerical_rank:int


def _basis(d,x,deriv=False):
    if not deriv:return tuple(F(comb(d,i))*x**i*(1-x)**(d-i) for i in range(d+1))
    if d==0:return (F(0),)
    z=(F(0),)+_basis(d-1,x)+(F(0),)
    return tuple(d*(z[i]-z[i+1]) for i in range(d+1))


def _value(a,xyz):
    b=[_basis(k-1,x) for k,x in zip(a.shape,xyz)]
    return sum((v*prod(b[i][j] for i,j in enumerate(idx)) for idx,v in zip(product(*(range(k) for k in a.shape)),a.flat) if v),F(0))


def solve_continuum_mixed_heat_3d_dev(diagonal,cross,source,initial,positions,duration,lengths,*,faces,degrees=(2,2,2,2),tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP,candidate_backend="dense",max_iterations=300):
    """Bounded dense LS candidate generation with exact sparse affine elimination.
    Fix initial controls. Pure Neumann faces are enforced at an exact rational
    unisolvent tensor grid for the polynomial beta*conormal-g. Other faces
    contribute LS rows; final exact residual and boundary certificate controls
    acceptance. Infeasible exact polynomial constraints raise ValueError; this
    does not establish PDE nonexistence. Degree 1..4. Dense cap 192; explicit matrix_free cap 500.
    Matrix-free numerical_rank is -1 (not estimated).
    """
    import numpy as np
    if candidate_backend not in ("dense","matrix_free"):raise ValueError("invalid candidate backend")
    mf=candidate_backend=="matrix_free";iterations=_nat(max_iterations,1,2000)
    ds=tuple(_nat(x,1,4) for x in degrees)
    if len(ds)!=4:raise ValueError('four degrees required')
    rb=_nat(rounding_bits,8,80);tol,eps=map(_rational,(tolerance,initial_tail_bound))
    work=_nat(max_work,1)
    if tol<=0 or eps<0 or len(faces)!=6:raise ValueError('invalid tolerance, tail or face count')
    N,b,T,L,A,f,u=_model(diagonal,cross,source,initial,positions,duration,lengths,bits,max_workspace_bytes)
    shape=tuple(k+1 for k in ds);K=prod(shape[1:]);D=ds[0]*K
    if D>(500 if mf else 192) or any(x>y for x,y in zip(u.shape,shape[1:])):raise ValueError('mixed candidate degree/work admission')
    ff=tuple(tuple(_bounded_tensor(z,3) for z in face) for face in faces)
    if any(len(z)!=3 for z in ff):raise ValueError('three face controls required')
    # Exact Neumann constraint degree and number of rows, before allocation.
    pure=[];rows=0
    for i,(a,c,g) in enumerate(ff):
        amin,bmin=min(a.flat),min(c.flat)
        if amin<0 or bmin<0 or (amin==0 and (any(a.flat) or bmin<=0)):raise ValueError('invalid Robin controls')
        if amin:continue
        ax=i//2+1;axes=tuple(j for j in range(4) if j!=ax)
        deg=tuple(max(g.shape[k]-1,c.shape[k]-1+ds[j]+max(A[ax-1][l].shape[j]-1 for l in range(3))) for k,j in enumerate(axes))
        pure.append((i,axes,deg));rows+=prod(d+1 for d in deg)
    # Include exact row construction, bounded dense numerical operator and LS.
    M=prod(shape)+sum(prod(shape[j] for j in range(4) if j!=i//2+1) for i in range(6) if min(ff[i][0].flat)>0)
    estimate=rows*(20*D+1000)+2_000_000
    if mf:
        estimate+=iterations*(40*M*sum(shape)+8*D*D)
        memory=16_000_000+256*D*D+1024*M+256*D
    else:
        estimate+=10*M*D*sum(shape)+4*M*D*D
        memory=16_000_000+256*D*D+32*M*D
    _admit(A,shape,N,work,max_workspace_bytes,estimate,memory)
    init=_elev(u,shape[1:]);initial_flat=tuple(init.flat);indices=list(product(*(range(k) for k in shape)))
    pivots={};used=0
    def charge(k):
        nonlocal used
        used+=k
        if used+estimate>work:raise ValueError('mixed candidate exact elimination work limit')
    def bounded(x):
        if max(x.numerator.bit_length(),x.denominator.bit_length())>2048:raise ValueError('mixed candidate rational precision limit')
        return x
    def insert(row,rhs):
        # Forward elimination; only stored pivot rows visited. No tolerance.
        for p in sorted(pivots):
            if p not in row:continue
            c=row.pop(p);pr,r=pivots[p];rhs=bounded(rhs-c*r);charge(len(pr)+1)
            for j,v in pr.items():
                z=bounded(row.get(j,F(0))-c*v)
                if z:row[j]=z
                else:row.pop(j,None)
        if not row:
            if rhs:raise ValueError('incompatible pure Neumann polynomial constraints')
            return
        p=min(row);c=row.pop(p);charge(len(row)+1)
        pivots[p]=({j:bounded(v/c) for j,v in row.items()},bounded(rhs/c))
    for i,axes,deg in pure:
        ax=i//2+1;sign=-1 if i%2==0 else 1;_,beta,g=ff[i]
        for y in product(*(tuple(F(j,d) for j in range(d+1)) if d else (F(0),) for d in deg)):
            xyz=list(y);xyz.insert(ax,F(i%2));c=_value(beta,y)*sign
            flux=tuple(c*_value(A[ax-1][j],xyz)/L[j] for j in range(3));rhs=_value(g,y)
            B=[_basis(d,x) for d,x in zip(ds,xyz)];G=[_basis(d,x,True) for d,x in zip(ds,xyz)]
            row={}
            for k,idx in enumerate(indices):
                v=sum((flux[j]*prod((G[h] if h==j+1 else B[h])[p] for h,p in enumerate(idx)) for j in range(3) if flux[j]),F(0))
                if not v:continue
                if k<K:rhs-=v*initial_flat[k]
                else:row[k-K]=v
            insert(row,rhs)
    free=tuple(i for i in range(D) if i not in pivots)
    def expand(vals,affine):
        x=[F(0)]*D
        for j,v in zip(free,vals):x[j]=v
        for p,(row,rhs) in sorted(pivots.items(),reverse=True):
            charge(len(row)+1);x[p]=bounded((rhs if affine else F(0))-sum((v*x[j] for j,v in row.items()),F(0)))
        return x
    base=expand((F(0),)*len(free),True)
    cols=[]
    for k in range(0 if mf else len(free)):
        z=[F(0)]*len(free);z[k]=F(1);cols.append(expand(z,False))
    # Separable tensor evaluations on a Chebyshev-Lobatto grid (time excludes 0).
    nodes=[(1-np.cos(np.pi*np.arange(1 if j==0 else 0,d+1)/d))/2 for j,d in enumerate(ds)]
    def mats(d,x):return tuple(np.array([_basis_derivatives(t,d)[i] for t in x]) for i in range(3))
    def ev(v,ms):
        for ax,X in enumerate(ms):v=np.moveaxis(np.tensordot(X,v,axes=(1,ax)),0,ax)
        return v
    def at(v,nd):return ev(np.asarray(v,dtype=float),[mats(k-1,x)[0] for k,x in zip(v.shape,nd)])
    mm=[mats(d,x) for d,x in zip(ds,nodes)]
    scaled=[[float(T/(L[i]*L[j]))*at(A[i][j],nodes) for j in range(3)] for i in range(3)]
    drift=[sum(float(T/(L[i]*L[j]))*at(_diff(A[i][j],i+1),nodes) for i in range(3)) for j in range(3)]
    force=float(T)*at(f,nodes)
    face_data=[]
    for i,(a,c,g) in enumerate(ff):
        if not min(a.flat):continue
        ax=i//2+1;nd=list(nodes);nd[ax]=np.array([float(i%2)]);fd=tuple(x for j,x in enumerate(nd) if j!=ax)
        ms=[mats(d,x) for d,x in zip(ds,nd)];av=at(a,fd);cv=at(c,fd)*(-1 if i%2==0 else 1)
        coeff=[cv*at(A[ax-1][j],nd).squeeze(axis=ax)/float(L[j]) for j in range(3)]
        face_data.append((ax,ms,av,coeff,at(g,fd)))
    def der(v,ms,axes):return ev(v,[m[axes.count(i)] for i,m in enumerate(ms)])
    def apply(v):
        r=der(v,mm,(0,))
        for j in range(3):
            r-=drift[j]*der(v,mm,(j+1,));r-=scaled[j][j]*der(v,mm,(j+1,j+1))
            for i in range(j):r-=2*scaled[i][j]*der(v,mm,(i+1,j+1))
        blocks=[r.ravel()]
        for ax,ms,av,coeff,_ in face_data:
            z=av*der(v,ms,()).squeeze(axis=ax)
            for j in range(3):z+=coeff[j]*der(v,ms,(j+1,)).squeeze(axis=ax)
            blocks.append(z.ravel())
        return np.concatenate(blocks)
    def adj_ev(v,ms):
        for ax in reversed(range(len(ms))):
            v=np.moveaxis(np.tensordot(ms[ax].T,v,axes=(1,ax)),0,ax)
        return v
    def adj_der(v,ms,axes):return adj_ev(v,[m[axes.count(i)] for i,m in enumerate(ms)])
    def adjoint(y):
        # Exact algebraic transpose of the floating tensor operator, including
        # all boundary rows; no dense Jacobian or dense nullspace matrix.
        count=prod(len(x) for x in nodes);r=y[:count].reshape(tuple(len(x) for x in nodes));off=count
        z=adj_der(r,mm,(0,))
        for j in range(3):
            z-=adj_der(drift[j]*r,mm,(j+1,));z-=adj_der(scaled[j][j]*r,mm,(j+1,j+1))
            for i in range(j):z-=adj_der(2*scaled[i][j]*r,mm,(i+1,j+1))
        for ax,ms,av,coeff,g in face_data:
            r=y[off:off+g.size].reshape(g.shape);off+=g.size
            z+=adj_der(np.expand_dims(av*r,ax),ms,())
            for j in range(3):z+=adj_der(np.expand_dims(coeff[j]*r,ax),ms,(j+1,))
        return z.ravel()[K:]
    B=np.asarray(initial_flat+tuple(base),dtype=float).reshape(shape)
    rhs=np.concatenate([force.ravel()]+[z[-1].ravel() for z in face_data])-apply(B)
    if free and mf:
        from scipy.sparse.linalg import LinearOperator,lsqr
        # Float triangular map; exact reconstruction at final acceptance.
        pr=[(p,np.array(tuple(row),dtype=np.intp),np.array(tuple(row.values()),dtype=float)) for p,(row,_) in sorted(pivots.items())]
        free_idx=np.array(free,dtype=np.intp)
        def mv(y):
            z=np.zeros(D);z[free_idx]=y
            for p,idx,val in reversed(pr):z[p]=-np.dot(val,z[idx])
            return apply(np.concatenate((np.zeros(K),z)).reshape(shape))
        def rmv(y):
            z=adjoint(y).copy()
            for p,idx,val in pr:z[idx]-=val*z[p]
            return z[free_idx]
        if not np.all(np.isfinite(rhs)):raise ValueError('nonfinite mixed candidate system')
        # Explicit adjoint identity check, diagnostic only; exact residual is
        # still the independent proof. Bound LSQR work through iteration cap.
        probe=np.linspace(-1,1,len(free));test=np.linspace(1,-1,len(rhs))
        a=float(np.dot(mv(probe),test));c=float(np.dot(probe,rmv(test)))
        if not np.isfinite(a+c) or abs(a-c)>1e-9*max(1,abs(a),abs(c)):raise ValueError('mixed candidate adjoint mismatch')
        sol=lsqr(LinearOperator((len(rhs),len(free)),matvec=mv,rmatvec=rmv,dtype=float),rhs,atol=1e-13,btol=1e-13,iter_lim=iterations)[0]
        if not np.all(np.isfinite(sol)):raise ValueError('nonfinite mixed candidate')
        S=1<<rb;xx=expand(tuple(_rational(F(round(F(float(x))*S),S)) for x in sol),True);rank=-1
    elif free:
        J=np.column_stack([apply(np.array((F(0),)*K+tuple(z),dtype=float).reshape(shape)) for z in cols])
        if not np.all(np.isfinite(J)) or not np.all(np.isfinite(rhs)):raise ValueError('nonfinite mixed candidate system')
        sol,_,rank,_=np.linalg.lstsq(J,rhs,rcond=None)
        if not np.all(np.isfinite(sol)):raise ValueError('nonfinite mixed candidate')
        S=1<<rb;xx=expand(tuple(_rational(F(round(F(float(x))*S),S)) for x in sol),True)
    else:xx=base;rank=0
    def tup(x):return tuple(tup(y) for y in x) if isinstance(x,np.ndarray) else x
    candidate=tup(np.array(initial_flat+tuple(xx),dtype=object).reshape(shape))
    cert=continuum_mixed_heat_3d_residual_dev(candidate,diagonal,cross,source,initial,positions,T,L,faces=faces,initial_tail_bound=eps,bits=b,max_work=work,max_workspace_bytes=max_workspace_bytes)
    return MixedHeat3DCollocationDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidate,cert,len(free),len(pivots),int(rank))
