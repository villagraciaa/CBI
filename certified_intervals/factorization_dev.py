"""Opt-in interval symmetric sparse factors. Not runtime certified.
Input is lower-triangular CSR; reflected entries denote the SAME real value.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, SparseSolverDEVResult, _vec, _mig

@dataclass(frozen=True, slots=True)
class SparseSymbolicDEV:
    order: tuple[int, ...]  # permuted index -> original index
    columns: tuple[tuple[int, ...], ...]  # strict lower pattern
    input_pattern: tuple[tuple[int, int], ...]
    factor_nnz: int

@dataclass(frozen=True, slots=True)
class SparseFactorDEV:
    plan: SparseSymbolicDEV
    columns: tuple[tuple[Interval, ...], ...]
    diagonal: tuple[Interval, ...]
    bits: int
    method: str
    status: str = 'DEV_CPU_PROOF_PENDING'
    verification_certified: bool = False


def _lower_pattern(A):
    if not isinstance(A, RealIntervalCSR):
        raise TypeError('expected lower triangular RealIntervalCSR')
    pattern = tuple((i,A.indices[k]) for i in range(A.n) for k in A.row(i))
    if any(j>i for i,j in pattern):
        raise ValueError('supply lower triangle only, including diagonal')
    return pattern


def analyze_sparse_symmetric_dev(A, *, max_factor_nnz, order=None):
    """Symbolic elimination with hard factor entry cap (not a byte cap).
    User permutation optional; natural order default. None if fill cap exceeded.
    """
    pattern = _lower_pattern(A); n=A.n; cap=index(max_factor_nnz)
    if cap<n:
        return None
    p=tuple(range(n)) if order is None else tuple(map(index,order))
    if len(p)!=n or sorted(p)!=list(range(n)):
        raise ValueError('order must be a permutation')
    inv=[0]*n
    for k,i in enumerate(p): inv[i]=k
    adj=[set() for _ in range(n)]; count=n
    for i,j in pattern:
        a,b=sorted((inv[i],inv[j]))
        if a!=b and b not in adj[a]:
            if count==cap: return None
            adj[a].add(b); count+=1
    cols=[]
    for k in range(n):
        neighbors=tuple(sorted(adj[k])); cols.append(neighbors); adj[k].clear()
        for a,i in enumerate(neighbors):
            for j in neighbors[a+1:]:
                if j not in adj[i]:
                    if count==cap: return None
                    adj[i].add(j); count+=1
    return SparseSymbolicDEV(p,tuple(cols),pattern,count)


def factor_sparse_symmetric_dev(A, *, max_factor_nnz, order=None, plan=None,
                                method='ldlt', require_positive=True):
    """LDL^T or Cholesky via sparse Schur updates; no pivoting.
    Returns factor or None on uncertain pivot / fill cap. A plan is reusable
    for the same input structure, permutation and entry cap; validated again
    to prevent forged or stale symbolic patterns from losing fill terms.
    """
    if method not in ('ldlt','cholesky'): raise ValueError('unknown factor method')
    if plan is not None:
        if not isinstance(plan,SparseSymbolicDEV): raise TypeError('invalid plan')
        if order is not None and tuple(order)!=plan.order: raise ValueError('order mismatch')
        order=plan.order
    fresh=analyze_sparse_symmetric_dev(A,max_factor_nnz=max_factor_nnz,order=order)
    if fresh is None: return None
    if plan is not None and plan!=fresh: raise ValueError('symbolic plan mismatch')
    plan=fresh; n=A.n; bits=A.bits; zero=Interval.point(0,bits)
    inv=[0]*n
    for k,i in enumerate(plan.order): inv[i]=k
    work=[{i:zero} for i in range(n)]
    for k,col in enumerate(plan.columns):
        work[k].update((i,zero) for i in col)
    for i in range(n):
        for t in A.row(i):
            k,j=sorted((inv[i],inv[A.indices[t]])); work[k][j]=A.data[t]
    diagonal=[]; factors=[]
    for k,neighbors in enumerate(plan.columns):
        col=work[k]; d=col[k]
        if _mig(d)==0 or ((require_positive or method=='cholesky') and d.lo<=0):
            return None
        pivot=d.sqrt() if method=='cholesky' else d
        if _mig(pivot)==0: return None
        vals=tuple(col[i]/pivot for i in neighbors)
        diagonal.append(pivot); factors.append(vals)
        for a,i in enumerate(neighbors):
            vi=vals[a]
            for b in range(a,len(neighbors)):
                j=neighbors[b]; vj=vals[b]
                # square avoids a dependency-induced negative diagonal product.
                prod=vi.square() if a==b else vi*vj
                work[i][j]=work[i][j]-(prod if method=='cholesky' else prod*d)
        col.clear()
    return SparseFactorDEV(plan,tuple(factors),tuple(diagonal),bits,method)


def solve_sparse_factor_dev(factor, rhs):
    """Reuse a successful factor, O(n+nnz(L)) operations, O(n) extra storage."""
    if not isinstance(factor,SparseFactorDEV): raise TypeError('expected SparseFactorDEV')
    n=len(factor.diagonal); p=factor.plan.order
    b=_vec(rhs,n,factor.bits); y=[b[i] for i in p]
    chol=factor.method=='cholesky'
    for k,(rows,vals) in enumerate(zip(factor.plan.columns,factor.columns)):
        if chol: y[k]=y[k]/factor.diagonal[k]
        for i,v in zip(rows,vals): y[i]=y[i]-v*y[k]
    if not chol:
        for k,d in enumerate(factor.diagonal): y[k]=y[k]/d
    for k in range(n-1,-1,-1):
        for i,v in zip(factor.plan.columns[k],factor.columns[k]): y[k]=y[k]-v*y[i]
        if chol: y[k]=y[k]/factor.diagonal[k]
    out=[None]*n
    for k,i in enumerate(p): out[i]=y[k]
    return SparseSolverDEVResult(tuple(out),'DEV_CPU_PROOF_PENDING','sparse_'+factor.method)


def solve_sparse_factor_batch_mpi_dev(factor=None,rhs_batch=None,*,comm=None):
    """Independent RHS solves. Root provides factor and finite batch.
    MPI replicates the factor once per rank, scatters RHS, returns ordered
    pending results on root only. Batch size is caller-bounded.
    """
    from .distributed_sparse_dev import _phase
    rank=0 if comm is None else comm.Get_rank()
    size=1 if comm is None else comm.Get_size()
    def prepare():
        if rank: return None
        if not isinstance(factor,SparseFactorDEV): raise TypeError('expected SparseFactorDEV')
        batch=tuple(_vec(b,len(factor.diagonal),factor.bits) for b in rhs_batch)
        return [batch[len(batch)*r//size:len(batch)*(r+1)//size] for r in range(size)]
    blocks=_phase(comm,prepare)
    if comm is None: return tuple(solve_sparse_factor_dev(factor,b) for b in blocks[0])
    f=comm.bcast(factor if rank==0 else None,root=0)
    block=comm.scatter(blocks if rank==0 else None,root=0)
    local=_phase(comm,lambda: tuple(solve_sparse_factor_dev(f,b) for b in block))
    gathered=comm.gather(local,root=0)
    return tuple(x for group in gathered for x in group) if rank==0 else None
