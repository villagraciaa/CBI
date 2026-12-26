"""Sparse exact elimination-subset closure certificate. No FPT claim.
A negative certificate is a forward-invariant set of eliminated subsets that
contains the empty set but excludes the full set. Independent replay checks it.
"""
from dataclasses import dataclass
from .combinatorial_dev import _CAP,_nat,_guard,_bits
from .graph_theory_dev import GraphCSRDEV
from .stage71_proof_search_dev import verify_elimination_width_dev

@dataclass(frozen=True,slots=True)
class WidthClosureDEVResult:
    status:str
    threshold:int
    order:tuple
    closed_subsets:tuple
    work:int

class _Limit(Exception):pass


def _model(g,k,cap,limit):
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected CSR required')
    n=_nat(g.n,0,128);k=_nat(k,0,n);lim=_nat(limit,1)
    base=65536+512*n+128*len(g.indices)
    _guard(cap,base)
    a=tuple(sum(1<<int(v) for v in g.indices[g.indptr[u]:g.indptr[u+1]]) for u in range(n))
    return n,k,lim,base,a


def certify_width_threshold_dev(graph,width,*,max_states=1000000,max_work=100000000,max_workspace_bytes=_CAP):
    """Search reachable elimination subsets; YES witness or independently
    checkable NO forward-closure certificate. LIMIT has neither certificate.
    At most 128 vertices; work and logical workspace explicitly bounded.
    """
    n,k,lim,base,a=_model(graph,width,max_workspace_bytes,max_work);cap=_nat(max_states,1,1000000);full=(1<<n)-1;work=0
    def tick(x):
        nonlocal work
        work+=x
        if work>lim:raise _Limit
    parents={0:-1};queue=[0];idx=0;_guard(max_workspace_bytes,base+512)
    try:
        while idx<len(queue):
            S=queue[idx];idx+=1;tick(1)
            if S==full:
                order=[];t=S
                while t:
                    v=parents[t];order.append(v);t^=1<<v
                return WidthClosureDEVResult('YES',k,tuple(reversed(order)),(),work)
            # Connected components of eliminated set. Each surviving boundary
            # is made a clique; its contribution is independent of elimination order.
            live=full^S;torso=list(a);remaining=S
            while remaining:
                seed=remaining&-remaining;front=seed;remaining^=seed;boundary=0
                while front:
                    bit=front&-front;front^=bit;adj=a[bit.bit_length()-1];z=adj&remaining
                    remaining^=z;front|=z;boundary|=adj&live;tick(1)
                for v in _bits(boundary):torso[v]|=boundary^(1<<v);tick(1)
            for v in _bits(live):
                tick(1)
                if (torso[v]&live).bit_count()<=k:
                    T=S|(1<<v)
                    if T not in parents:
                        if len(queue)>=cap:raise _Limit
                        _guard(max_workspace_bytes,base+512*(len(queue)+1));parents[T]=v;queue.append(T)
        return WidthClosureDEVResult('NO',k,(),tuple(sorted(queue)),work)
    except (_Limit,MemoryError):return WidthClosureDEVResult('LIMIT',k,(),(),min(work,lim))


def verify_width_threshold_dev(graph,result,*,max_states=1000000,max_work=100000000,max_workspace_bytes=_CAP):
    """Check YES ordering or NO forward closure. For NO, independently compute
    each possible surviving neighbor via paths internal to eliminated vertices.
    The supplied closed set may overapproximate the actual reachable set.
    """
    if not isinstance(result,WidthClosureDEVResult):return False
    try:
        n,k,lim,base,a=_model(graph,result.threshold,max_workspace_bytes,max_work);full=(1<<n)-1
        if result.status=='YES':return not result.closed_subsets and verify_elimination_width_dev(graph,result.order,k,max_work=lim,max_workspace_bytes=max_workspace_bytes)
        if result.status!='NO' or result.order:return False
        count=_nat(len(result.closed_subsets),1,_nat(max_states,1,1000000));_guard(max_workspace_bytes,base+512*count)
        if any(type(s) is not int or not 0<=s<full for s in result.closed_subsets):return False
        closed=set(result.closed_subsets)
        if len(closed)!=count or 0 not in closed:return False
        work=0
        for S in result.closed_subsets:
            for v in _bits(full^S):
                work+=1;reach=a[v];seen=0;front=reach&S
                while front:
                    bit=front&-front;front^=bit;seen|=bit;reach|=a[bit.bit_length()-1];front|=reach&S&~seen;work+=1
                    if work>lim:return False
                if work>lim:return False
                if (reach&~S&~(1<<v)).bit_count()<=k and S|(1<<v) not in closed:return False
        return True
    except (TypeError,ValueError,MemoryError,IndexError):return False
