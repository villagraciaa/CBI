"""Stage56 opt-in sparse real Gram and Krawczyk proofs; not runtime certified.
MPI inputs on rank zero, local GPU device assignment; no automatic routing.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from operator import index
from .core import Interval
from .sparse_solvers_dev import (RealIntervalCSR, SparseSolverDEVResult, _vec,
                                 _weights, _mag, _mig, _point_candidate)
from .structured_solvers_dev import RealRectangularIntervalCSR
from .sparse_gpu_proof_dev import _local_product, _root_prepare


def _prod(a,b,c,d):
    p=(a*c,a*d,b*c,b*d)
    return min(p),max(p)


def _parts(A,m,size):
    for r in range(size):
        i,j=m*r//size,m*(r+1)//size
        s,t=A.indptr[i],A.indptr[j]
        yield i,j,tuple(v-s for v in A.indptr[i:j+1]),A.indices[s:t],A.data[s:t]


def _transpose(ptr,col,data,n):
    """CSR transpose in O(nnz+n), columns sorted by input row order."""
    p=[0]*(n+1)
    for j in col: p[j+1]+=1
    for j in range(n): p[j+1]+=p[j]
    nxt=p[:-1].copy(); c=[0]*len(col); a=[None]*len(col)
    for i in range(len(ptr)-1):
        for k in range(ptr[i],ptr[i+1]):
            j=col[k]; t=nxt[j]; nxt[j]+=1; c[t]=i; a[t]=data[k]
    return p,c,a


def _backend(backend,bits):
    if backend not in ('cpu','gpu'): raise ValueError('backend must be cpu or gpu')
    if backend=='gpu' and bits>256: raise ValueError('GPU precision exceeds 256 bits')


def _collect_local(comm, fn):
    if comm is None: return fn()
    value=None; error=None
    try: value=fn()
    except Exception as exc: error=f'rank {comm.Get_rank()}: {type(exc).__name__}: {exc}'
    errors=comm.allgather(error)
    if any(e is not None for e in errors):
        raise RuntimeError('distributed proof failed: '+'; '.join(e for e in errors if e is not None))
    return value


def _gram_local(part, b, x, w, bits, backend, device, budget):
    i,j,ptr,col,data=part; n=len(x); S=1<<bits
    margins=[0]*n; lo=[0]*n; hi=[0]*n
    for row in range(j-i):
        a0,a1=ptr[row:row+2]
        q=sum(_mag(data[k])*w[col[k]] for k in range(a0,a1))
        for k in range(a0,a1):
            c,a=col[k],data[k]; v=_mag(a)
            margins[c]+=_mig(a)**2*w[c]-v*(q-v*w[c])
    if backend=='gpu' and j>i:
        points=tuple(Interval(v,v,bits) for v in x)
        ax=_local_product(ptr,col,data,points,bits,device,budget).enclosure
        residual=tuple(bi-ai for bi,ai in zip(b,ax))
        p,c,a=_transpose(ptr,col,data,n)
        g=_local_product(p,c,a,residual,bits,device,budget).enclosure
        # GPU returns outward bounds on S^-1 grid; lift to exact S^-3.
        lo=[v.lo*S*S for v in g]; hi=[v.hi*S*S for v in g]
    elif backend=='cpu':
        for row in range(j-i):
            a0,a1=ptr[row:row+2]; l=h=0
            for k in range(a0,a1):
                a,v=data[k],x[col[k]]; p,q=a.lo*v,a.hi*v
                l+=min(p,q); h+=max(p,q)
            rl,rh=b[row].lo*S-h,b[row].hi*S-l
            for k in range(a0,a1):
                a,c=data[k],col[k]; l,h=_prod(a.lo,a.hi,rl,rh)
                lo[c]+=l; hi[c]+=h
    return margins,lo,hi


def solve_distributed_gram_dev(A=None,rhs=None,*,candidate=None,weights=None,
        backend='cpu',comm=None,gpu_device=0,max_device_payload_bytes=128*1024**2):
    """Real least squares enclosure via implicit Gram margins; root result.
    GPU reuses Stage50 row kernel twice; exact CPU margins/reduction. CPU
    reference retains S^-3 products, GPU outward rounds between actions.
    No Gram matrix. O(n) replicated vector storage, O(nnz_local+n) scratch.
    """
    rank=0 if comm is None else comm.Get_rank(); size=1 if comm is None else comm.Get_size()
    def prep():
        if not isinstance(A,RealRectangularIntervalCSR): raise TypeError('rectangular CSR required')
        m,n,bits=A.nrows,A.ncols,A.bits; _backend(backend,bits)
        b=_vec(rhs,m,bits); x=_point_candidate(candidate,n,bits); w=_weights(weights,n)
        shards=[(part,b[part[0]:part[1]]) for part in _parts(A,m,size)]
        return (m,n,bits,x,w,backend),shards
    prepared=_root_prepare(comm,prep)
    meta=prepared[0] if comm is None else comm.bcast(prepared[0] if rank==0 else None,root=0)
    m,n,bits,x,w,mode=meta
    if m<n: return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','distributed_gram') if rank==0 else None
    part,b=prepared[1][0] if comm is None else comm.scatter(prepared[1] if rank==0 else None,root=0)
    local=_collect_local(comm,lambda:_gram_local(part,b,x,w,bits,mode,index(gpu_device),index(max_device_payload_bytes)))
    if comm is not None:
        # Stream one rank at a time rather than gather P*n integers at root.
        # Dedicated communicator or no concurrent traffic required.
        if rank!=0:
            comm.send(local,dest=0,tag=25601); return None
        for r in range(1,size):
            other=comm.recv(source=r,tag=25601)
            for a,c in zip(local,other):
                for k,v in enumerate(c): a[k]+=v
    margins,lo,hi=local; S=1<<bits
    if any(d<=0 for d in margins): return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','distributed_gram')
    mag=[max(abs(a),abs(b)) for a,b in zip(lo,hi)]
    rad=max(Fraction(v,S*d) for v,d in zip(mag,margins))
    out=tuple(Interval.bounds(Fraction(v,S)-wi*rad,Fraction(v,S)+wi*rad,bits) for v,wi in zip(x,w))
    status='DEV_'+('MPI_' if comm is not None else '')+mode.upper()+'_PROOF_PENDING'
    return SparseSolverDEVResult(out,status,'distributed_gram',Fraction(max(mag),S**3),rad)


@dataclass(frozen=True,slots=True)
class DistributedKrawczykDEVResult:
    image: tuple[Interval,...] | None
    contraction_upper: Fraction | None
    strict_inclusion: bool
    contraction_below_one: bool
    status: str
    verification_certified: bool=False
    unique: bool=False


def _kraw_local(part,J,F,X,x,w,bits,backend,device,budget,row_cap,product_cap):
    i,j,ptr,col,data=part; S=1<<bits; s2=S*S; s3=s2*S
    rf=None
    if backend=='gpu' and j>i:
        rf=_local_product(ptr,col,data,F,bits,device,budget).enclosure
    image=[]; gamma=Fraction(0)
    for row in range(j-i):
        rid=i+row; acc={rid:[s2,s2]}; work=0; fl=fh=0
        for k in range(ptr[row],ptr[row+1]):
            t=col[k]; v=data[k].lo
            if not v: continue
            if rf is None:
                a,b=v*F[t].lo,v*F[t].hi; fl+=min(a,b); fh+=max(a,b)
            for l in J.row(t):
                work+=1
                if work>product_cap: raise MemoryError('Krawczyk row product cap exceeded')
                c=J.indices[l]; a,b=v*J.data[l].lo,v*J.data[l].hi
                if c not in acc:
                    if len(acc)>=row_cap: raise MemoryError('Krawczyk row fill cap exceeded')
                    acc[c]=[0,0]
                acc[c][0]-=max(a,b); acc[c][1]-=min(a,b)
        if rf is None: lower=x[rid]*s2-fh*S; upper=x[rid]*s2-fl*S
        else: lower=(x[rid]-rf[row].hi)*s2; upper=(x[rid]-rf[row].lo)*s2
        norm=0
        for c,(a,b) in acc.items():
            l,h=_prod(a,b,X[c].lo-x[c],X[c].hi-x[c]); lower+=l; upper+=h
            norm+=max(abs(a),abs(b))*w[c]
        gamma=max(gamma,Fraction(norm,s2*w[rid]))
        image.append(Interval(lower//s2,-((-upper)//s2),bits))
    return tuple(image),gamma


def distributed_sparse_krawczyk_dev(R=None,J=None,F=None,box=None,*,weights=None,
        backend='cpu',comm=None,gpu_device=0,max_device_payload_bytes=128*1024**2,
        max_row_nnz=65536,max_row_products=1000000):
    """Preconditioned Krawczyk image of real box, explicit inclusion inputs.
    R point CSR approximate inverse; F contains f(midpoint(box)); J contains
    every Jacobian on box (caller contract, C1 on neighborhood). R rows split,
    J and box replicated. GPU optional RF action only, CPU exact RJ row sums.
    Strict inclusion and q<1 are pending diagnostics, never certified flags.
    """
    rank=0 if comm is None else comm.Get_rank(); size=1 if comm is None else comm.Get_size()
    def prep():
        if not isinstance(R,RealIntervalCSR) or not isinstance(J,RealIntervalCSR): raise TypeError('square CSR required')
        if R.n!=J.n or R.bits!=J.bits: raise ValueError('R/J shape or precision mismatch')
        if any(a.lo!=a.hi for a in R.data): raise ValueError('R must be exact point CSR')
        n,bits=R.n,R.bits; _backend(backend,bits)
        X=_vec(box,n,bits); x=tuple((a.lo+a.hi)//2 for a in X); f=_vec(F,n,bits); w=_weights(weights,n)
        cap,work=index(max_row_nnz),index(max_row_products)
        if cap<1 or work<1: raise ValueError('positive Krawczyk caps required')
        return (J,f,X,x,w,bits,backend,cap,work),list(_parts(R,n,size))
    prepared=_root_prepare(comm,prep)
    meta=prepared[0] if comm is None else comm.bcast(prepared[0] if rank==0 else None,root=0)
    J,F,X,x,w,bits,mode,cap,work=meta
    part=prepared[1][0] if comm is None else comm.scatter(prepared[1] if rank==0 else None,root=0)
    local=_collect_local(comm,lambda:_kraw_local(part,J,F,X,x,w,bits,mode,index(gpu_device),index(max_device_payload_bytes),cap,work))
    if comm is None: image,q=local
    else:
        gathered=comm.gather(local,root=0)
        if rank!=0: return None
        image=tuple(v for a,_ in gathered for v in a); q=max(b for _,b in gathered)
    inside=all(b.lo<a.lo and a.hi<b.hi for a,b in zip(image,X))
    status='DEV_'+('MPI_' if comm is not None else '')+mode.upper()+'_PROOF_PENDING'
    return DistributedKrawczykDEVResult(image,q,inside,q<1,status)
