"""Opt-in Lohner-style affine enclosure propagation, not runtime certified.

All enclosing arithmetic is on the exact CBI integer grid. FP64 QR merely
proposes an orientation; no assertion of exact orthogonality is made.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _mag
from .time_pde_dev import _rational, _taylor_term


def _ceil(a,b):
    return -((-a)//b)


def _cap(n, cap):
    if n<1 or index(cap)<n*n:
        raise MemoryError('affine dense-basis entry cap exceeded')


def _identity(n,B):
    return tuple(tuple(B if i==j else 0 for j in range(n)) for i in range(n))


@dataclass(frozen=True, slots=True)
class AffineBoxDEV:
    """c+Q[-r,r], raw integer center, basis and radii on 2**bits grid.

    Q need not be invertible for this representation. Coordinates are real;
    radii nonnegative. Entries are exact points, not uncertain matrices.
    """
    center: tuple[int,...]
    basis: tuple[tuple[int,...],...]
    radii: tuple[int,...]
    bits: int=128

    def __post_init__(self):
        bits=index(self.bits); Interval.point(0,bits)
        c=tuple(map(index,self.center)); n=len(c)
        q=tuple(tuple(map(index,row)) for row in self.basis)
        r=tuple(map(index,self.radii))
        if n<1 or len(q)!=n or any(len(row)!=n for row in q) or len(r)!=n or min(r)<0:
            raise ValueError('invalid affine enclosure shape/radii')
        object.__setattr__(self,'center',c);object.__setattr__(self,'basis',q)
        object.__setattr__(self,'radii',r);object.__setattr__(self,'bits',bits)

    @property
    def n(self): return len(self.center)

    @classmethod
    def from_intervals(cls, values, *, bits=128, max_basis_entries=65536):
        values=tuple(values);n=len(values);_cap(n,max_basis_entries)
        v=_vec(values,n,bits);c=tuple((a.lo+a.hi)//2 for a in v)
        r=tuple(max(x-a.lo,a.hi-x) for a,x in zip(v,c))
        return cls(c,_identity(n,1<<bits),r,bits)

    def hull(self):
        B=1<<self.bits
        r=(_ceil(sum(abs(a)*v for a,v in zip(row,self.radii)),B) for row in self.basis)
        return tuple(Interval(c-d,c+d,self.bits) for c,d in zip(self.center,r))

    def generators(self):
        # Columns include the radii, so the remaining coordinates lie in [-1,1].
        B=1<<self.bits
        return tuple(tuple(Interval((a*r)//B,_ceil(a*r,B),self.bits)
                           for a,r in zip(row,self.radii)) for row in self.basis)


@dataclass(frozen=True, slots=True)
class AffineReconditionDEVResult:
    box: AffineBoxDEV
    method: str
    inverse_defect: Fraction
    status: str='DEV_AFFINE_PROOF_PENDING'
    verification_certified: bool=False


def _basis_candidate(G,bits,backend,gpu_device):
    import numpy as np
    n=len(G); scale=max(_mag(a) for row in G for a in row)
    if scale==0:return _identity(n,1<<bits)
    # Column sorting is a heuristic; exact inclusion uses all columns.
    perm=sorted(range(n),key=lambda j:max(_mag(G[i][j]) for i in range(n)),reverse=True)
    m=np.array([[float(Fraction(G[i][j].lo+G[i][j].hi,2*scale)) for j in perm] for i in range(n)],dtype=np.float64)
    if backend=='gpu':
        import cupy as cp
        with cp.cuda.Device(cp.cuda.Device().id if gpu_device is None else index(gpu_device)):
            q=cp.asnumpy(cp.linalg.qr(cp.asarray(m),mode='reduced')[0])
    else:q=np.linalg.qr(m,mode='reduced')[0]
    if q.shape!=(n,n) or not np.isfinite(q).all():return None
    out=[]
    for row in q:
        v=[Interval.point(float(a),bits) for a in row]
        out.append(tuple((a.lo+a.hi)//2 for a in v))
    return tuple(out)


def _transform_abs(qcol,v,B):
    # exact sum on B**2 grid, no interval rounding before abs upper bound
    lo=hi=0
    for q,a in zip(qcol,v):
        l,u=q*a.lo,q*a.hi
        lo+=min(l,u);hi+=max(l,u)
    return max(abs(lo),abs(hi))


def recondition_affine_dev(center_image,generators,*,bits=128,method='qr',
        qr_backend='cpu',gpu_device=None,max_basis_entries=65536):
    """Enclose c_interval + G_interval[-1,1]^n in exact dyadic coordinates.

    QR basis candidate is independently checked via ||I-Q^T Q||_inf<1.
    Identity fallback on unacceptable defect; no fallback for missing GPU.
    The caller supplies the valid center and generator enclosures.
    """
    c=tuple(center_image);n=len(c);_cap(n,max_basis_entries)
    c=_vec(c,n,bits);G=tuple(_vec(row,n,bits) for row in generators)
    if len(G)!=n or method not in ('qr','identity') or qr_backend not in ('cpu','gpu'):
        raise ValueError('invalid generators or reconditioning method/backend')
    B=1<<bits; c0=tuple((a.lo+a.hi)//2 for a in c)
    e=tuple(Interval(a.lo-x,a.hi-x,bits) for a,x in zip(c,c0))
    Q=_identity(n,B) if method=='identity' else _basis_candidate(G,bits,qr_backend,gpu_device)
    used=method
    if Q is None:Q=_identity(n,B);used='identity_fallback'
    cols=tuple(zip(*Q)); B2=B*B
    defects=tuple(sum(abs((B2 if i==j else 0)-sum(a*b for a,b in zip(col,cj)))
                      for j,cj in enumerate(cols)) for i,col in enumerate(cols)) if used=='qr' else (0,)*n
    d=max(defects)
    if d>=B2:
        Q=_identity(n,B);cols=tuple(zip(*Q));defects=(0,)*n;d=0;used='identity_fallback'
    if used=='qr':
        gc=tuple(zip(*G))
        # w_i raw numerator on B**2 grid, all contributions exact.
        w=tuple(_transform_abs(q,e,B)+sum(_transform_abs(q,g,B) for g in gc) for q in cols)
        # |z_i| <= w_i/B^2 + (defect_i/B^2)*max(w)/(B^2-d).
        wmax=max(w)
        radii=tuple(_ceil(wi*(B2-d)+di*wmax,B*(B2-d)) for wi,di in zip(w,defects))
    else:radii=tuple(_mag(a)+sum(map(_mag,row)) for a,row in zip(e,G))
    return AffineReconditionDEVResult(AffineBoxDEV(c0,Q,radii,bits),used,Fraction(d,B2))


def advance_affine_map_dev(box,jacobian,center_image,*,method='qr',qr_backend='cpu',
        gpu_device=None,max_basis_entries=65536):
    """Mean-value enclosure for a map Phi, conditional on supplied data.

    center_image encloses Phi(c), and interval CSR jacobian encloses D Phi on
    the entire hull(box), including any segment from c to an initial point.
    Structural zeros must be rigorous. No derivative or flow proof is implied.
    """
    if not isinstance(box,AffineBoxDEV) or not isinstance(jacobian,RealIntervalCSR) or (box.n,box.bits)!=(jacobian.n,jacobian.bits):
        raise ValueError('box/Jacobian dimension or precision mismatch')
    n=box.n;_cap(n,max_basis_entries);g=tuple(zip(*box.generators()))
    cols=tuple(_taylor_term(jacobian,v,Fraction(1),1) for v in g)
    return recondition_affine_dev(center_image,tuple(zip(*cols)),bits=box.bits,method=method,
        qr_backend=qr_backend,gpu_device=gpu_device,max_basis_entries=max_basis_entries)


@dataclass(frozen=True, slots=True)
class AffineLinearODEDEVResult:
    box: AffineBoxDEV
    time: Fraction
    accepted_steps: int
    rejected_steps: int
    identity_fallbacks: int
    last_max_tail: Fraction|None
    completed: bool
    status: str
    verification_certified: bool=False


def _action(A,v,h,p,tail):
    B=1<<A.bits;term=v;total=list(v)
    for k in range(1,p+1):
        term=_taylor_term(A,term,h,k)
        total=[Interval(a.lo+b.lo,a.hi+b.hi,A.bits) for a,b in zip(total,term)]
    pad=_ceil(tail.numerator*B,tail.denominator)
    return tuple(Interval(a.lo-pad,a.hi+pad,A.bits) for a in total)


def propagate_affine_linear_ode_dev(A,initial,t_final,*,order=16,initial_step='0.01',
        min_step='1e-12',max_step='0.1',atol='1e-20',rtol='1e-18',max_attempts=100000,
        method='qr',qr_backend='cpu',gpu_device=None,max_basis_entries=65536,on_accept=None):
    """Lohner-style affine propagation for fixed real interval CSR A, u'=Au.

    Each center/generator action is independently enclosed by Taylor series.
    Local tail tolerance applies per column, not a global accuracy guarantee.
    Optional on_accept(time,box) streams immutable accepted enclosures.
    """
    if not isinstance(A,RealIntervalCSR):raise TypeError('RealIntervalCSR required')
    n=A.n;_cap(n,max_basis_entries);B=1<<A.bits
    box=initial if isinstance(initial,AffineBoxDEV) else AffineBoxDEV.from_intervals(initial,bits=A.bits,max_basis_entries=max_basis_entries)
    if (box.n,box.bits)!=(n,A.bits):raise ValueError('initial mismatch')
    p,limit=map(index,(order,max_attempts))
    end,h,hmin,hmax,atol,rtol=map(_rational,(t_final,initial_step,min_step,max_step,atol,rtol))
    if not (1<=p<=128 and limit>=1 and 0<hmin<=h<=hmax and atol>=0 and rtol>=0 and atol+rtol>0 and method in ('qr','identity') and qr_backend in ('cpu','gpu')):
        raise ValueError('invalid proof controls')
    normA=Fraction(max(sum(_mag(A.data[j]) for j in A.row(i)) for i in range(n)),B)
    fact=factorial(p+1);t=Fraction(0);direction=1 if end>=0 else -1
    acc=rej=fallback=0;last=None
    for _ in range(limit):
        if t==end:break
        step=min(h,abs(end-t));q=step*normA
        if q>=p+2:
            rej+=1
            if step/2<hmin:break
            h=step/2;continue
        v=(tuple(Interval(c,c,A.bits) for c in box.center),)+tuple(zip(*box.generators()))
        mags=tuple(Fraction(max(map(_mag,col)),B) for col in v)
        factor=q**(p+1)/fact/(1-q/Fraction(p+2))
        tails=tuple(m*factor for m in mags);tols=tuple(atol+rtol*m for m in mags)
        if any(a>b for a,b in zip(tails,tols)):
            rej+=1
            if step/2<hmin:break
            h=step/2;continue
        images=tuple(_action(A,col,direction*step,p,tail) for col,tail in zip(v,tails))
        res=recondition_affine_dev(images[0],tuple(zip(*images[1:])),bits=A.bits,method=method,
            qr_backend=qr_backend,gpu_device=gpu_device,max_basis_entries=max_basis_entries)
        box=res.box;t+=direction*step;acc+=1;last=max(tails);fallback+=res.method=='identity_fallback'
        if on_accept is not None:on_accept(t,box)
        h=min(hmax,step*2) if all(a<b/8 for a,b in zip(tails,tols)) else step
    return AffineLinearODEDEVResult(box,t,acc,rej,fallback,last,t==end,
        'DEV_AFFINE_PROOF_PENDING' if t==end else 'DEV_PROOF_INCONCLUSIVE')


def propagate_affine_linear_ode_batch_dev(A,initial_states,t_final,*,comm=None,**kwargs):
    """Stream independent indexed trajectories, cyclic MPI distribution.

    Every rank supplies the same ordered iterable; no global result gathering.
    Generator returns (global_index, result) only for rank-owned trajectories.
    No collective operations, GPU device assignment is caller responsibility.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    for i,state in enumerate(initial_states):
        if i%size==rank:yield i,propagate_affine_linear_ode_dev(A,state,t_final,**kwargs)
