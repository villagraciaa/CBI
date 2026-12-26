"""DEV78 exact integer hybrid DP, distributed finite multiscale, heat-step proof.
Logical memory budgets only. CuPy and MPI runtime validation deferred.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from hashlib import sha256
from bisect import bisect_left
from .combinatorial_dev import _nat,_guard,_bits,_CAP
from .advanced_quantum_dev import _collective,_same
from .stage71_optimization_dev import _int64,KnapsackDEVResult,verify_knapsack_dev
from .stage71_multiscale_dev import CorrelationDimensionDEVResult
from .core import Interval


def _hybrid_knapsack(weights,values,capacity,comm,xp,cap,work):
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        n=_nat(len(weights),0,64);C=_nat(capacity,0,100_000_000)
        w=tuple(_nat(x,0,2**63-1) for x in islice(iter(weights),n+1));v=tuple(_int64(x) for x in islice(iter(values),n+1))
        if len(w)!=n or len(v)!=n:raise ValueError('length mismatch')
        if sum(max(0,x) for x in v)>2**63-1:raise OverflowError('int64 objective overflow')
        if n*(C+1)>_nat(work,1):raise ValueError('work limit')
        h=(C+P)//P;length=max(0,min(h,C+1-rank*h));factor=1 if comm is None or hasattr(comm,'alltoall') else P
        _guard(cap,65536+512*n+512*P+(256+256*factor)*h)
        return w,v,C,h,length
    w,v,C,h,length=_collective(comm,admit);_same(comm,(w,v,C,cap,work));start=rank*h
    def allocate():return xp.zeros(length,dtype=xp.int64),xp.zeros(length,dtype=xp.uint64)
    score,mask=_collective(comm,allocate)
    def host(x):return x.tolist() # CuPy synchronizes the selected stream for host transfer
    for i,(wi,vi) in enumerate(zip(w,v)):
        if wi>C or vi<=0:continue
        def pack():
            out=[None]*P;l=start+wi;r=min(start+length+wi,C+1)
            if r>l:
                for dest in range(l//h,(r-1)//h+1):
                    a=max(l,dest*h);b=min(r,(dest+1)*h);sl=slice(a-l,b-l)
                    out[dest]=(a-dest*h,host(score[sl]),host(mask[sl]))
            return out
        out=_collective(comm,pack)
        incoming=out if comm is None else comm.alltoall(out) if hasattr(comm,'alltoall') else [x[rank] for x in comm.allgather(out)]
        def merge():
            for packet in incoming:
                if packet is None:continue
                off,s,m=packet;sl=slice(off,off+len(s));cand=xp.asarray(s,dtype=xp.int64)+vi;cm=xp.asarray(m,dtype=xp.uint64)|xp.uint64(1<<i);take=cand>score[sl]
                score[sl]=xp.where(take,cand,score[sl]);mask[sl]=xp.where(take,cm,mask[sl])
            if xp.__name__=='cupy':xp.cuda.get_current_stream().synchronize()
        _collective(comm,merge)
    owner=C//h
    value=_collective(comm,lambda:(int(score[C-start]),int(mask[C-start])) if rank==owner else None)
    value=value if comm is None else comm.allgather(value)[owner]
    result=KnapsackDEVResult(value[0],tuple(_bits(value[1])))
    # Independent exact serial optimum replay only on root; no trust in GPU results.
    ok=_collective(comm,lambda:verify_knapsack_dev(w,v,C,result,max_workspace_bytes=cap,max_work=work) if rank==0 else True)
    if not (ok if comm is None else all(comm.allgather(ok))):raise ValueError('hybrid knapsack verification failed')
    return result


def hybrid_knapsack_dev(weights,values,capacity,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Rank-local int64 score / uint64 witness vectors, bounded to 64 items.
    Explicit CPU NumPy or CUDA CuPy; no fallback. Host-staged alltoall.
    Root exact CPU optimum replay may itself require full capacity memory.
    """
    _same(comm,backend)
    def init():
        if backend=='cpu':
            import numpy as np
            return np,None
        if backend!='gpu':raise ValueError('backend must be cpu or gpu')
        import cupy as cp
        dev=cp.cuda.Device() if gpu_device is None else cp.cuda.Device(_nat(gpu_device));return cp,dev
    xp,device=_collective(comm,init)
    from contextlib import nullcontext
    with nullcontext() if device is None else device:
        return _hybrid_knapsack(weights,values,capacity,comm,xp,max_workspace_bytes,max_work)


def _rational(x):
    if isinstance(x,bool) or not isinstance(x,(int,Fraction)):raise TypeError('exact rational required')
    q=Fraction(x)
    if max(abs(q.numerator).bit_length(),q.denominator.bit_length())>256:raise ValueError('rational precision limit')
    return q


def distributed_correlation_dimension_dev(points,levels,*,comm=None,bits=128,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Replicated exact points, disjoint cyclic outer pair rows, histogram-only
    collective; no pair-distance matrix. Finite-scale slopes, not asymptotic.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        n=_nat(len(points),2,100000);d=_nat(len(points[0]),1,16);k=_nat(len(levels),1,64);b=_nat(bits,1,4096)
        _guard(max_workspace_bytes,32768+n*d*1024+k*(2048+256*P));pairs=n*(n-1)//2
        if pairs*(d+k.bit_length())>_nat(max_work,1):raise ValueError('pair work limit')
        lv=tuple(_nat(s,0,64) for s in islice(iter(levels),k+1))
        if len(lv)!=k or any(x>=y for x,y in zip(lv,lv[1:])):raise ValueError('increasing levels required')
        a=tuple(tuple(_rational(x) for x in islice(iter(row),d+1)) for row in islice(iter(points),n+1))
        if len(a)!=n or any(len(row)!=d for row in a):raise ValueError('point shape mismatch')
        digest=sha256()
        for row in a:
            for q in row:digest.update(f'{q.numerator}/{q.denominator};'.encode('ascii'))
        return n,d,k,b,lv,a,pairs,digest.hexdigest()
    n,d,k,b,lv,a,pairs,digest=_collective(comm,admit);_same(comm,(n,d,k,b,lv,digest,max_work,max_workspace_bytes))
    radii=[Fraction(1,1<<(2*s)) for s in reversed(lv)]
    def local():
        h=[0]*k
        for i in range(rank,n,P):
            row=a[i]
            for j in range(i):
                dist=sum((x-y)**2 for x,y in zip(row,a[j]));idx=bisect_left(radii,dist)
                if idx<k:h[idx]+=1
        return tuple(h)
    h=_collective(comm,local);parts=[h] if comm is None else comm.allgather(h);counts=[];v=0
    for row in zip(*parts):v+=sum(row);counts.append(v)
    counts=tuple(reversed(counts));slopes=tuple(Interval.point(Fraction(x,y),b).log2()/Interval.point(t-s,b) if y else None for s,t,x,y in zip(lv,lv[1:],counts,counts[1:]))
    return CorrelationDimensionDEVResult(lv,pairs,counts,slopes)


@dataclass(frozen=True,slots=True)
class ConservativeHeatStepDEVResult:
    temperature:tuple
    energy_before:Fraction
    energy_after:Fraction
    boundary_energy:Fraction


def conservative_heat_step_dev(temperature,capacity,conductance,dt,*,left=None,right=None,max_workspace_bytes=_CAP,max_cells=100000):
    """Exact one-dimensional finite-volume forward-Euler heat step.
    Capacity in J/K, face conductance in W/K, dt in s. left/right are fixed
    reservoir temperatures or None (insulated). Face vector length n+1.
    Positivity/maximum principle enforced by dt*(gL+gR)<=C for every cell.
    Nonnegative absolute temperatures; no continuum error guarantee.
    """
    n=_nat(len(temperature),1,_nat(max_cells,1,100000));_guard(max_workspace_bytes,32768+32768*n)
    def vector(x,count):
        a=tuple(_rational(q) for q in islice(iter(x),count+1))
        if len(a)!=count:raise ValueError('wrong vector length')
        return a
    t=vector(temperature,n);c=vector(capacity,n);g=vector(conductance,n+1);h=_rational(dt)
    l=None if left is None else _rational(left);r=None if right is None else _rational(right)
    if h<0 or min(t)<0 or min(c)<=0 or min(g)<0 or (l is not None and l<0) or (r is not None and r<0):raise ValueError('invalid heat data')
    gl=0 if l is None else g[0];gr=0 if r is None else g[-1]
    # q_i = energy flux from left cell to right cell at face i.
    flux=[Fraction(0) if l is None else h*gl*(l-t[0])]
    flux.extend(h*g[i]*(t[i-1]-t[i]) for i in range(1,n));flux.append(Fraction(0) if r is None else h*gr*(t[-1]-r))
    u=[]
    for i in range(n):
        a=gl if i==0 else g[i];b=gr if i==n-1 else g[i+1]
        if h*(a+b)>c[i]:raise ValueError('explicit heat CFL bound exceeded')
        u.append(t[i]+(flux[i]-flux[i+1])/c[i])
    # Avoid unbounded rational denominator accumulation in global energy sums.
    def sum_energy(x):
        e=Fraction(0)
        for a,b in zip(c,x):
            e+=a*b
            if max(abs(e.numerator).bit_length(),e.denominator.bit_length())>16384:raise ValueError('energy rational bit cap')
        return e
    e0=sum_energy(t);e1=sum_energy(u);net=flux[0]-flux[-1]
    if e1-e0!=net:raise ArithmeticError('energy balance invariant failed')
    return ConservativeHeatStepDEVResult(tuple(u),e0,e1,net)
