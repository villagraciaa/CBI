"""Linear graph work for chordal treewidth, independently certified by PEO and clique.
Nonchordal graphs return NO_CERTIFICATE, not a negative width certificate.
"""
from dataclasses import dataclass
from array import array
from .combinatorial_dev import _nat,_guard,_CAP
from .graph_theory_dev import GraphCSRDEV

@dataclass(frozen=True,slots=True)
class ChordalWidthDEVResult:
    status:str
    width:int|None
    order:tuple
    clique:tuple


def _geometry(g,cap,max_work):
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected simple CSR required')
    n=_nat(g.n,0,1_000_000);a=len(g.indices)
    # Packed arrays and result tuple/int objects; caller graph already resident.
    _guard(cap,65536+192*n+g.storage_bytes)
    if 16*(n+a+1)>_nat(max_work,1):raise ValueError('chordal graph work admission')
    return n


def _peo(g,order):
    """Verify parent inclusion by grouping children under earliest later neighbor.
    Induction from the last vertex proves each later-neighbor set is a clique.
    O(n+m) scans, O(n) packed workspace, no fill graph or dense matrix.
    """
    n=g.n
    if len(order)!=n:return None
    pos=array('q',[-1])*n
    for i,v in enumerate(order):
        if type(v) is not int or not 0<=v<n or pos[v]!=-1:return None
        pos[v]=i
    head=array('q',[-1])*n;nxt=array('q',[-1])*n
    best=-1;width=0
    for v in range(n):
        p=-1;count=0
        for u in g.indices[g.indptr[v]:g.indptr[v+1]]:
            if pos[u]>pos[v]:
                count+=1
                if p<0 or pos[u]<pos[p]:p=u
        if best<0 or count>width:best=v;width=count
        if p>=0:nxt[v]=head[p];head[p]=v
    marks=array('q',[-1])*n
    for p in range(n):
        v=head[p]
        if v<0:continue
        for u in g.indices[g.indptr[p]:g.indptr[p+1]]:marks[u]=p
        while v>=0:
            for u in g.indices[g.indptr[v]:g.indptr[v+1]]:
                if pos[u]>pos[v] and u!=p and marks[u]!=p:return None
            v=nxt[v]
    clique=() if best<0 else (best,)+tuple(int(u) for u in g.indices[g.indptr[best]:g.indptr[best+1]] if pos[u]>pos[best])
    return width,clique


def chordal_treewidth_dev(graph,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Maximum cardinality search with intrusive integer bucket lists.
    Reverse selection order is a PEO iff the graph is chordal (MCS theorem).
    O(n+m) graph work and O(n) auxiliary packed storage. Empty width convention 0.
    """
    n=_geometry(graph,max_workspace_bytes,max_work)
    if not n:return ChordalWidthDEVResult('EXACT',0,(),())
    head=array('q',[-1])*n;prev=array('q',[-1])*n;nxt=array('q',[-1])*n;score=array('q',[0])*n
    head[0]=0
    for v in range(n):
        prev[v]=v-1;nxt[v]=v+1 if v+1<n else -1
    def unlink(v,s):
        a,b=prev[v],nxt[v]
        if a>=0:nxt[a]=b
        else:head[s]=b
        if b>=0:prev[b]=a
    def insert(v,s):
        b=head[s];prev[v]=-1;nxt[v]=b
        if b>=0:prev[b]=v
        head[s]=v
    order=[0]*n;top=0
    for i in range(n-1,-1,-1):
        while head[top]<0:top-=1
        v=head[top];unlink(v,top);score[v]=-1;order[i]=v
        for u in graph.indices[graph.indptr[v]:graph.indptr[v+1]]:
            s=score[u]
            if s<0:continue
            unlink(u,s);s+=1;score[u]=s;insert(u,s)
            if s>top:top=s
    proof=_peo(graph,order)
    if proof is None:return ChordalWidthDEVResult('NO_CERTIFICATE',None,(),())
    width,clique=proof
    return ChordalWidthDEVResult('EXACT',width,tuple(order),clique)


def verify_chordal_treewidth_dev(graph,result,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent optimality check. PEO upper bound + actual clique lower bound.
    Accepts any valid clique of the claimed size; does not repeat MCS.
    """
    try:
        n=_geometry(graph,max_workspace_bytes,max_work)
        if not isinstance(result,ChordalWidthDEVResult) or result.status!='EXACT':return False
        width=_nat(result.width,0,max(0,n-1))
        expected=0 if not n else width+1
        if len(result.clique)!=expected or len(result.order)!=n:return False
        if any(type(v) is not int or not 0<=v<n for v in result.clique):return False
        marks=bytearray(n)
        for v in result.clique:
            if marks[v]:return False
            marks[v]=1
        # Count actual internal arcs; O(m) even for a large clique.
        arcs=sum(marks[u] for v in result.clique for u in graph.indices[graph.indptr[v]:graph.indptr[v+1]])
        if arcs!=expected*(expected-1):return False
        p=_peo(graph,result.order)
        return p is not None and p[0]==width
    except (ValueError,TypeError,MemoryError,OverflowError):return False
