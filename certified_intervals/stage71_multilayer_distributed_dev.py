"""DEV83 dedicated distributed sparse multilayer shortest path adapter."""
from .combinatorial_dev import _nat,_CAP
from .advanced_quantum_dev import _collective,_same
from .stage71_distributed_hypergraph_dev import distributed_weighted_hypergraph_shortest_dev,verify_distributed_weighted_hypergraph_dev


def _adapter(n,layers,local_edges,sources,edge_count,comm):
    def admit():
        n0=_nat(n,1);l=_nat(layers,1);N=_nat(n0*l,1,1000000);m=_nat(edge_count,0,1000000)
        return n0,l,N,m
    n,l,N,m=_collective(comm,admit);_same(comm,(n,l,m))
    def vertex(v,a):return _nat(a,0,l-1)*n+_nat(v,0,n-1)
    def edges():
        for i,u,a,v,b,w in local_edges:yield i,(vertex(u,a),),vertex(v,b),w
    return N,m,edges(),(vertex(v,a) for v,a in sources)


def distributed_multilayer_shortest_dev(n,layers,local_edges,sources,*,edge_count,comm=None,max_cost_bits=256,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Local edge tuples (global_id,u,layer_u,v,layer_v,nonnegative_cost).
    Cyclic ownership, explicit directed layer transitions, replicated roots.
    No dense supra-matrix, no replicated edge storage; vertex labels replicated.
    """
    N,m,E,R=_adapter(n,layers,local_edges,sources,edge_count,comm)
    return distributed_weighted_hypergraph_shortest_dev(N,E,R,edge_count=m,comm=comm,max_incidence=m,max_cost_bits=max_cost_bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)


def verify_distributed_multilayer_shortest_dev(n,layers,local_edges,sources,result,*,edge_count,comm=None,max_cost_bits=256,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent owner-local derivation and Bellman verification."""
    N,m,E,R=_adapter(n,layers,local_edges,sources,edge_count,comm)
    return verify_distributed_weighted_hypergraph_dev(N,E,R,result,edge_count=m,comm=comm,max_incidence=m,max_cost_bits=max_cost_bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
