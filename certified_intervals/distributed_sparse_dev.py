"""Opt-in row-sharded CPU/MPI/CUDA candidate + exact CPU/MPI proof.
All ranks enter the same call. Root owns input and returns result; others None.
No GPU result is a certificate. No MPI import unless caller supplies comm.
"""
from __future__ import annotations
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, SparseSolverDEVResult, _vec, _weights, _mag, _mig, _point_candidate
from .structured_solvers_dev import RealRectangularIntervalCSR


def _phase(comm, fn):
    # Catch ordinary rank-local errors before the next collective. Process death
    # or MPI transport failures are outside this protocol.
    try: result,error=fn(),None
    except Exception as exc: result,error=None,f'{type(exc).__name__}: {exc}'
    errors=[error] if comm is None else comm.allgather(error)
    if any(e is not None for e in errors): raise RuntimeError(f'DEV rank failure: {errors}')
    return result


def solve_distributed_sparse_dev(A=None,rhs=None,*,comm=None,candidate_backend='cpu',
        gpu_device=None,problem='linear',candidate=None,weights=None,rtol=1e-12,maxiter=1000):
    """Root supplies full CSR and RHS; scatter contiguous row blocks.
    Distributed FP64 CGLS candidate uses local CSR SpMV / transpose SpMV;
    CUDA via CuPy, host-staged MPI reductions. Explicit candidate bypasses FP64.
    Exact row dominance (linear) or implicit Gram dominance (least_squares)
    independently encloses the result. Root only returns pending proof.
    CGLS can be slow/ill-conditioned; residual proof does not assume convergence.
    """
    rank=0 if comm is None else comm.Get_rank(); size=1 if comm is None else comm.Get_size()
    def prepare():
        if rank: return None
        if problem not in ('linear','least_squares') or candidate_backend not in ('cpu','gpu'):
            raise ValueError('invalid problem/backend')
        if not isfinite(rtol) or not 0<rtol<1 or index(maxiter)<1: raise ValueError('invalid tolerance/iteration cap')
        if problem=='linear' and isinstance(A,RealIntervalCSR): m=n=A.n
        elif problem=='least_squares' and isinstance(A,RealRectangularIntervalCSR): m,n=A.nrows,A.ncols
        else: raise TypeError('CSR type does not match problem')
        b=_vec(rhs,m,A.bits); w=_weights(weights,n)
        x=None if candidate is None else _point_candidate(candidate,n,A.bits)
        blocks=[]
        for r in range(size):
            start,end=m*r//size,m*(r+1)//size; s,t=A.indptr[start],A.indptr[end]
            blocks.append((start,tuple(v-s for v in A.indptr[start:end+1]),A.indices[s:t],A.data[s:t],b[start:end]))
        return (m,n,A.bits,w,x,problem,candidate_backend,float(rtol),index(maxiter)),blocks
    prepared=_phase(comm,prepare)
    if comm is None: meta,blocks=prepared; block=blocks[0]
    else:
        meta=comm.bcast(prepared[0] if rank==0 else None,root=0)
        block=comm.scatter(prepared[1] if rank==0 else None,root=0)
    del prepared
    m,n,bits,w,x,problem,backend,rtol,maxiter=meta
    if m<n: return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','distributed_gram') if rank==0 else None
    start,ptr,idx,data,b=block; S=1<<bits
    def row(i): return range(ptr[i],ptr[i+1])
    if x is None:
        np=_phase(comm,lambda: __import__('numpy'))
        def setup():
            vals=np.fromiter((float(a.midpoint) for a in data),np.float64,count=len(data))
            br=np.fromiter((float(a.midpoint) for a in b),np.float64,count=len(b))
            if not np.isfinite(vals).all() or not np.isfinite(br).all(): raise ArithmeticError('nonfinite midpoint')
            if backend=='gpu':
                import cupy as xp
                from cupyx.scipy.sparse import csr_matrix
                count=xp.cuda.runtime.getDeviceCount()
                device=(0 if count==1 else None) if gpu_device is None else index(gpu_device)
                if device is None or not 0<=device<count: raise ValueError('select a local GPU explicitly when multiple GPUs visible')
                xp.cuda.Device(device).use()
                mat=csr_matrix((xp.asarray(vals),xp.asarray(idx,dtype=xp.int64),xp.asarray(ptr,dtype=xp.int64)),shape=(len(b),n))
                return xp,mat,xp.asarray(br),xp.asnumpy
            from scipy.sparse import csr_matrix
            return np,csr_matrix((vals,idx,ptr),shape=(len(b),n)),br,np.asarray
        xp,mat,r,tohost=_phase(comm,setup)
        def sumvec(v):
            if comm is None: return v
            out=np.empty_like(v); comm.Allreduce(v,out); return out
        def sumscalar(v): return v if comm is None else comm.allreduce(v)
        def trans(): return _phase(comm,lambda: np.ascontiguousarray(tohost(mat.T@r),dtype=np.float64))
        def rootdot(v):
            g=_phase(comm,lambda: float(v@v) if rank==0 else None)
            return g if comm is None else comm.bcast(g,root=0)
        s=sumvec(trans()); p=s.copy(); sol=np.zeros(n); gamma=rootdot(s); initial=gamma
        # CGLS stopping criterion is normal-residual norm, not a proof.
        for _ in range(maxiter):
            if not isfinite(gamma) or gamma<=rtol**2*initial: break
            def forward():
                q=mat@xp.asarray(p); return q,float(xp.vdot(q,q).real)
            q,local=_phase(comm,forward); denom=sumscalar(local)
            if not isfinite(denom) or denom<=0: break
            alpha=gamma/denom
            if not isfinite(alpha): break
            sol+=alpha*p
            r=_phase(comm,lambda: r-alpha*q)
            s=sumvec(trans()); new=rootdot(s)
            if not isfinite(new): break
            p=s+(new/gamma)*p; gamma=new
        def quantize():
            if not np.isfinite(sol).all(): raise ArithmeticError('nonfinite candidate')
            return _point_candidate(tuple(map(float,sol)),n,bits) if rank==0 else None
        x=_phase(comm,quantize)
        if comm is not None: x=comm.bcast(x,root=0)
        del mat,r,s,p,sol
    def local_proof():
        if problem=='linear':
            radius=Fraction(0); residual=0; ok=True
            for i in range(len(b)):
                gi=start+i; margin=lo=hi=0
                for k in row(i):
                    j,a=idx[k],data[k]; margin+=(_mig(a) if j==gi else -_mag(a))*w[j]
                    l,h=a.lo*x[j],a.hi*x[j]; lo+=min(l,h); hi+=max(l,h)
                v=max(abs(b[i].lo*S-hi),abs(b[i].hi*S-lo)); residual=max(residual,v)
                if margin<=0: ok=False
                else: radius=max(radius,Fraction(v,S*margin))
            return ok,radius,residual
        # Sparse dictionary stores only columns touched by this row shard.
        acc={}
        for i in range(len(b)):
            q=sum(_mag(data[k])*w[idx[k]] for k in row(i)); lo=hi=0
            for k in row(i):
                j,a=idx[k],data[k]; l,h=a.lo*x[j],a.hi*x[j]; lo+=min(l,h); hi+=max(l,h)
            rl,rh=b[i].lo*S-hi,b[i].hi*S-lo
            for k in row(i):
                j,a=idx[k],data[k]; v=_mag(a); d,l,h=acc.get(j,(0,0,0)); pp=(a.lo*rl,a.lo*rh,a.hi*rl,a.hi*rh)
                acc[j]=(d+_mig(a)**2*w[j]-v*(q-v*w[j]),l+min(pp),h+max(pp))
        return acc
    part=_phase(comm,local_proof)
    # Stream one rank at a time to bound root memory. No floating proof reduction.
    if comm is not None and rank:
        comm.send(part,dest=0,tag=18421); return None
    def parts():
        yield part
        if comm is not None:
            for r in range(1,size): yield comm.recv(source=r,tag=18421)
    if problem=='linear':
        ok=True; rad=Fraction(0); residual=0
        for valid,r,v in parts(): ok=ok and valid; rad=max(rad,r); residual=max(residual,v)
        scale=S*S
    else:
        D=[0]*n; L=[0]*n; H=[0]*n
        for values in parts():
            for j,(d,l,h) in values.items(): D[j]+=d; L[j]+=l; H[j]+=h
        ok=all(d>0 for d in D); rad=Fraction(0); residual=0
        if ok:
            for d,l,h in zip(D,L,H):
                v=max(abs(l),abs(h)); residual=max(residual,v); rad=max(rad,Fraction(v,S*d))
        scale=S**3
    method='distributed_'+('weighted_csr' if problem=='linear' else 'gram')
    if not ok: return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE',method)
    out=tuple(Interval.bounds(Fraction(v,S)-wi*rad,Fraction(v,S)+wi*rad,bits) for v,wi in zip(x,w))
    return SparseSolverDEVResult(out,'DEV_MPI_CPU_PROOF_PENDING' if size>1 else 'DEV_CPU_PROOF_PENDING',method,Fraction(residual,scale),rad)
