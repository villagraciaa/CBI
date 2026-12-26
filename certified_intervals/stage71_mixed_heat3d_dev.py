"""DEV independent 3D full-tensor heat residual with mixed face conditions."""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _eval
from .stage71_heat_multidim_dev import _diff,_sum
from .stage71_heat_3d_dev import _model,_admit,_bounded_tensor,_product
from .core import Interval

@dataclass(frozen=True,slots=True)
class MixedHeat3DDEVResult:
    error_bound:F
    initial_bound:F
    boundary_bound:F
    residual_bound:F
    final_values:tuple


def continuum_mixed_heat_3d_residual_dev(candidate,diagonal,cross,source,initial,positions,duration,lengths,*,faces,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Six faces ordered x-,x+,y-,y+,z-,z+; each (alpha,beta,g).
    Face controls tensor Bernstein (time, remaining axes in original order),
    alpha*v + beta*n.A.grad(v)=g. alpha/beta nonnegative controls; alpha
    uniformly positive or identically zero, beta positive controls in latter
    case. Pure flux faces must match exactly. Assumes compatible classical
    comparison solution and comparison principle for these boundary data.
    Degree <=4 per input axis. Logical resource proxies, not RSS.
    """
    N,b,T,L,A,f,u=_model(diagonal,cross,source,initial,positions,duration,lengths,bits,max_workspace_bytes)
    v=_bounded_tensor(candidate,4);eps=_rational(initial_tail_bound)
    if eps<0 or len(faces)!=6:raise ValueError('invalid tail or six-face data')
    _admit(A,v.shape,N,max_work,max_workspace_bytes,12_000_000,16_000_000)
    E0=max(map(abs,_sum(((1,v[0]),(-1,u))).flat))+eps
    grad=[_diff(v,k+1) for k in range(3)];terms=[(1,_diff(v,0)),(-T,f)];Ebc=F(0)
    for i in range(3):
        flux=_sum(tuple((1/L[j],_product(A[i][j],grad[j])) for j in range(3)))
        terms.append((-T/L[i],_diff(flux,i+1)))
        for j,sign in ((0,-1),(-1,1)):
            a,c,g=(_bounded_tensor(z,3) for z in faces[2*i+(j==-1)])
            amin=min(a.flat);bmin=min(c.flat)
            if amin<0 or bmin<0 or (amin==0 and (any(a.flat) or bmin<=0)):
                raise ValueError('invalid Robin control bounds')
            r=_sum(((1,_product(a,v.take(j,axis=i+1))),(sign,_product(c,flux.take(j,axis=i+1))),(-1,g)))
            defect=max(map(abs,r.flat))
            if amin==0:
                if defect:raise ValueError('pure Neumann flux mismatch')
            else:Ebc=max(Ebc,defect/amin)
    R=_sum(tuple(terms));Er=sum((max(map(abs,row.flat)) for row in R),F(0))/R.shape[0];E=max(E0,Ebc)+Er
    out=[]
    for xyz in positions:
        if len(out)>=N or len(xyz)!=3:raise ValueError('position count mismatch')
        x,y,z=tuple(_rational(q)/l for q,l in zip(xyz,L))
        if not all(0<=q<=1 for q in (x,y,z)):raise ValueError('position outside box')
        val=_eval(tuple(_eval(tuple(_eval(tuple(row),z) for row in plane),y) for plane in v[-1]),x)
        out.append(Interval.bounds(val-E,val+E,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return MixedHeat3DDEVResult(E,E0,Ebc,Er,tuple(out))
