"""DEV82 owner-local hyperedges, replicated vertex labels, exact collective search.
Costs count derivation trees, not shared Steiner subgraphs. No MPI certification.
"""
from hashlib import sha256
from heapq import heappush,heappop
from itertools import islice
from .combinatorial_dev import _CAP,_nat,_guard
from .advanced_quantum_dev import _collective,_same
from .stage71_network_dynamics_dev import WeightedHypergraphDEVResult


def _digest(*seqs):
    h=sha256()
    for seq in seqs:
        h.update(str(len(seq)).encode()+b':')
        for v in seq:h.update(str(v).encode()+b';')
        h.update(b'|')
    return h.hexdigest()


def _model(n,local_edges,sources,edge_count,max_incidence,max_cost_bits,max_work,cap,comm):
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def gather(x):return [x] if comm is None else comm.allgather(x)
    def admit():
        N=_nat(n,1,1_000_000);m=_nat(edge_count,0,1_000_000);lim=_nat(max_incidence,0,10_000_000);bits=_nat(max_cost_bits,1,4096);work=_nat(max_work,1)
        h=len(range(rank,m,P));_guard(cap,65536+512*P+768*N+768*h+192*lim+((bits+7)//8)*(2*N+3*h))
        if N*P+m+lim>work:raise ValueError('hypergraph collective work cap')
        roots=tuple(islice(iter(sources),N+1))
        if len(roots)>N:raise ValueError('root count cap')
        roots=tuple(sorted(set(_nat(x,0,N-1) for x in roots)))
        return N,m,lim,bits,work,roots
    N,m,lim,bits,work,roots=_collective(comm,admit);_same(comm,(N,m,lim,bits,work,cap,_digest(roots)))
    def ingest():
        E=[];used=0;it=iter(local_edges)
        for i in range(rank,m,P):
            j,t,v,c=next(it)
            if _nat(j)!=i:raise ValueError('edge IDs must be ordered cyclic owner IDs')
            raw=tuple(islice(iter(t),lim-used+1));used+=len(raw)
            if used>lim:raise ValueError('local incidence cap')
            E.append((i,tuple(sorted(set(_nat(u,0,N-1) for u in raw))),_nat(v,0,N-1),_nat(c,0,2**63-1)))
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('extra local edge')
        return E,used
    E,used=_collective(comm,ingest)
    if sum(gather(used))>lim:raise ValueError('global incidence cap')
    return N,m,bits,roots,E,rank,P,gather


def distributed_weighted_hypergraph_shortest_dev(n,local_edges,sources,*,edge_count,comm=None,max_incidence=100000,max_cost_bits=256,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Each rank receives (global_id,tail,head,cost), cyclic ID ownership.
    All ranks settle the same minimum lexicographic proposal. Only the owning
    rank stores edge incidences and counters. Root list is replicated.
    """
    N,m,bits,roots,E,rank,P,gather=_model(n,local_edges,sources,edge_count,max_incidence,max_cost_bits,max_work,max_workspace_bytes,comm)
    d=[None]*N;p=[None]*N;order=[];heap=[];inc={};left=[];sums=[]
    def offer(c,v,i):
        if c.bit_length()>bits:raise OverflowError('derivation cost bit cap')
        if d[v] is None:heappush(heap,(c,v,i))
    def init():
        for v in roots:
            if v%P==rank:offer(0,v,-1)
        for j,(i,t,v,c) in enumerate(E):
            left.append(len(t));sums.append(c)
            if not t:offer(c,v,i)
            for u in t:inc.setdefault(u,[]).append(j)
    _collective(comm,init)
    while True:
        while heap and d[heap[0][1]] is not None:heappop(heap)
        cand=[x for x in gather(heap[0] if heap else None) if x is not None]
        if not cand:break
        c,v,i=min(cand);d[v]=c;p[v]=i;order.append(v)
        def update():
            for j in inc.get(v,()):
                left[j]-=1;sums[j]+=c
                if sums[j].bit_length()>bits:raise OverflowError('derivation cost bit cap')
                if not left[j]:offer(sums[j],E[j][2],E[j][0])
        _collective(comm,update)
    return WeightedHypergraphDEVResult(tuple(d),tuple(p),tuple(order))


def verify_distributed_weighted_hypergraph_dev(n,local_edges,sources,result,*,edge_count,comm=None,max_incidence=100000,max_cost_bits=256,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent owner-local Bellman and witness checks, no search replay.
    Invalid certificate fails closed. Input admission errors raise collectively.
    """
    N,m,bits,roots,E,rank,P,gather=_model(n,local_edges,sources,edge_count,max_incidence,max_cost_bits,max_work,max_workspace_bytes,comm)
    def check_shape():
        if not isinstance(result,WeightedHypergraphDEVResult) or len(result.costs)!=N or len(result.parents)!=N or len(result.order)>N:return None
        d,p=result.costs,result.parents;pos=[-1]*N;root=set(roots)
        try:
            for j,v in enumerate(result.order):
                v=_nat(v,0,N-1)
                if pos[v]>=0 or _nat(d[v]).bit_length()>bits:return None
                if p[v]==-1:
                    if v not in root or d[v]!=0:return None
                else:_nat(p[v],0,m-1)
                pos[v]=j
            if any((pos[v]>=0)!=(d[v] is not None) or (pos[v]<0 and p[v] is not None) for v in range(N)):return None
            if any(d[v]!=0 for v in roots):return None
        except (ValueError,TypeError,IndexError):return None
        return pos,_digest(d,p,result.order)
    shape=_collective(comm,check_shape);digests=gather(None if shape is None else shape[1])
    if any(x is None or x!=digests[0] for x in digests):return False
    pos,_=shape;d,p=result.costs,result.parents
    def local_check():
        count=0
        for i,t,v,c in E:
            if p[v]==i:
                if pos[v]<0 or any(pos[u]<0 or pos[u]>=pos[v] for u in t) or d[v]!=c+sum(d[u] for u in t):return False,0
                count+=1
            if all(pos[u]>=0 for u in t) and (pos[v]<0 or d[v]>c+sum(d[u] for u in t)):return False,0
        return True,count
    checks=gather(_collective(comm,local_check))
    return all(x[0] for x in checks) and sum(x[1] for x in checks)==sum(p[v]!=-1 for v in result.order)
