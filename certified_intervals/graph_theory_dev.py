"""Stage 71O, package-owned exact integer graph algorithms (DEV, untested).
CSR stores simple graphs. Exact Python integers for paths avoid int64 overflow.
The logical admission rules are conservative CPython workspace estimates, not RSS limits.
"""
from __future__ import annotations
from array import array
from bisect import bisect_left
from dataclasses import dataclass
from operator import index

_CAP = 256 * 1024**2


def _int(x):
    if isinstance(x, bool):
        raise TypeError('integer, not bool, required')
    return index(x)


def _admit(cap, required):
    cap = _int(cap)
    if cap <= 0 or required > cap:
        raise MemoryError('graph logical workspace admission exceeded')


def _readonly(a):
    return memoryview(a.tobytes()).cast(a.typecode)


class GraphCSRDEV:
    """Canonical simple directed/undirected graph; integer weights in signed int64.

    Input edges (u,v) or (u,v,w), exactly edge_count records; undirected edges
    supplied once in either orientation. Reject loops and duplicate arcs.
    Isolated vertices included. No arbitrary input allocation before preflight.
    Python caller storage, external callbacks and allocator overhead excluded.
    """
    __slots__ = ('n', 'directed', 'indptr', 'indices', 'weights', 'max_workspace_bytes', '_sealed')

    def __setattr__(self, key, value):
        if getattr(self, '_sealed', False):
            raise AttributeError('immutable graph')
        object.__setattr__(self, key, value)

    def __delattr__(self, key):
        if getattr(self, '_sealed', False):
            raise AttributeError('immutable graph')
        object.__delattr__(self, key)

    def __init__(self, n, edges, *, edge_count, directed=True, max_workspace_bytes=_CAP):
        n, m = _int(n), _int(edge_count)
        if n < 0 or n >= 2**63 or m < 0 or not isinstance(directed, bool):
            raise ValueError('invalid graph dimensions or directed flag')
        a = m if directed else 2*m
        if a >= 2**63:
            raise ValueError('too many arcs')
        # Sorted Python edge records, temporary/final packed buffers and offsets.
        _admit(max_workspace_bytes, 32*(n+1) + 320*a + 4096)
        code = 'I' if max(n, a) <= 2**32-1 else 'Q'
        if array('I').itemsize != 4 or array('Q').itemsize != 8 or array('q').itemsize != 8:
            raise RuntimeError('unsupported packed integer sizes')
        records = []
        it = iter(edges)
        for _ in range(m):
            try: e = next(it)
            except StopIteration as exc: raise ValueError('too few edges') from exc
            if len(e) not in (2, 3): raise ValueError('edge must have two or three entries')
            u,v = _int(e[0]),_int(e[1]); w = 1 if len(e)==2 else _int(e[2])
            if not 0 <= u < n or not 0 <= v < n or u == v or not -2**63 <= w < 2**63:
                raise ValueError('invalid vertex, self-loop or int64 weight')
            records.append((u,v,w))
            if not directed: records.append((v,u,w))
        sentinel=object()
        if next(it, sentinel) is not sentinel: raise ValueError('too many edges')
        records.sort()
        ptr = array(code, [0])*(n+1); dst = array(code); wt = array('q')
        last = None
        for u,v,w in records:
            if last == (u,v): raise ValueError('duplicate arc')
            last = (u,v); ptr[u+1] += 1; dst.append(v); wt.append(w)
        for u in range(n): ptr[u+1] += ptr[u]
        del records
        self.n=n; self.directed=directed; self.max_workspace_bytes=_int(max_workspace_bytes)
        self.indptr=_readonly(ptr); self.indices=_readonly(dst); self.weights=_readonly(wt)
        self._sealed=True

    @property
    def arc_count(self): return len(self.indices)

    @property
    def storage_bytes(self): return self.indptr.nbytes+self.indices.nbytes+self.weights.nbytes

    def _guard(self, extra): _admit(self.max_workspace_bytes, self.storage_bytes+extra+4096)

    def _vertex(self, u):
        u=_int(u)
        if not 0<=u<self.n: raise ValueError('vertex outside graph')
        return u

    def neighbors(self,u):
        u=self._vertex(u)
        for k in range(self.indptr[u],self.indptr[u+1]): yield self.indices[k],self.weights[k]

    def edge_weight(self,u,v):
        u=self._vertex(u);v=self._vertex(v)
        k=bisect_left(self.indices,v,self.indptr[u],self.indptr[u+1])
        return self.weights[k] if k<self.indptr[u+1] and self.indices[k]==v else None

    def arcs(self):
        for u in range(self.n):
            for k in range(self.indptr[u],self.indptr[u+1]): yield u,self.indices[k],self.weights[k]


@dataclass(frozen=True, slots=True)
class GraphPathsDEV:
    source: int
    distances: tuple
    predecessors: tuple
    weighted: bool
    status: str = 'DEV_PATHS_PENDING'
    negative_cycle: tuple = ()


@dataclass(frozen=True, slots=True)
class GraphTopologyDEV:
    order: tuple
    cycle: tuple = ()


@dataclass(frozen=True, slots=True)
class GraphForestDEV:
    edges: tuple
    total_weight: int
    components: int


def graph_bfs_dev(g, source):
    """Unweighted hop distances and predecessors, O(V+E), packed queue."""
    s=g._vertex(source); n=g.n; g._guard(192*n)
    d=[None]*n; p=array('q',[-1])*n; queue=array('Q',[s]); d[s]=0
    k=0; ptr=g.indptr; dst=g.indices
    while k<len(queue):
        u=queue[k];k+=1; du=d[u]+1
        for a in range(ptr[u],ptr[u+1]):
            v=dst[a]
            if d[v] is None: d[v]=du;p[v]=u;queue.append(v)
    return GraphPathsDEV(s,tuple(d),tuple(p),False)


def _dfs(g, starts, *, detect_cycle=False):
    """Packed iterative frame stack; avoids recursive depth and duplicate pushes."""
    n=g.n; color=bytearray(n); stack=array('Q'); cursor=array('Q'); pre=array('Q'); post=array('Q')
    ptr=g.indptr; dst=g.indices
    for root in starts:
        if color[root]: continue
        color[root]=1;stack.append(root);cursor.append(ptr[root]);pre.append(root)
        while stack:
            u=stack[-1]; k=cursor[-1]
            if k==ptr[u+1]:
                color[u]=2;post.append(u);stack.pop();cursor.pop();continue
            cursor[-1]=k+1;v=dst[k]
            if color[v]==0:
                color[v]=1;stack.append(v);cursor.append(ptr[v]);pre.append(v)
            elif detect_cycle and color[v]==1:
                start=stack.index(v)
                return pre,post,tuple(stack[start:])+(v,)
    return pre,post,()


def graph_dfs_dev(g, source=None):
    g._guard(192*g.n)
    pre,_,_=_dfs(g, range(g.n) if source is None else (g._vertex(source),))
    return tuple(pre)


def graph_topological_dev(g):
    if not g.directed: raise ValueError('topological ordering requires directed graph')
    g._guard(192*g.n)
    _,post,cycle=_dfs(g,range(g.n),detect_cycle=True)
    return GraphTopologyDEV((),cycle) if cycle else GraphTopologyDEV(tuple(reversed(post)))


def verify_graph_topology_dev(g,result):
    """Independently check order or closed simple directed cycle."""
    if not g.directed: return False
    g._guard(160*g.n)
    if result.cycle:
        c=result.cycle
        return (not result.order and 3<=len(c)<=g.n+1 and c[0]==c[-1]
                and len(set(c[:-1]))==len(c)-1 and all(isinstance(v,int) and 0<=v<g.n for v in c)
                and all(g.edge_weight(u,v) is not None for u,v in zip(c,c[1:])))
    if len(result.order)!=g.n: return False
    pos=array('q',[-1])*g.n
    for i,u in enumerate(result.order):
        if not isinstance(u,int) or not 0<=u<g.n or pos[u]!=-1: return False
        pos[u]=i
    return all(pos[u]<pos[v] for u,v,_ in g.arcs())


class _DSU:
    def __init__(self,n): self.parent=array('Q',range(n));self.size=array('Q',[1])*n;self.count=n
    def find(self,u):
        p=self.parent
        while p[u]!=u: p[u]=p[p[u]];u=p[u]
        return u
    def join(self,u,v):
        u=self.find(u);v=self.find(v)
        if u==v:return False
        if self.size[u]<self.size[v]:u,v=v,u
        self.parent[v]=u;self.size[u]+=self.size[v];self.count-=1;return True


def graph_components_dev(g, *, strong=False):
    """Weak labels by DSU; directed SCC by iterative Kosaraju, packed transpose.
    Labels are deterministic contiguous IDs; not guaranteed identical across modes.
    """
    n=g.n; g._guard(224*n+(16*g.arc_count if strong and g.directed else 0))
    labels=array('q',[-1])*n
    if not strong or not g.directed:
        d=_DSU(n)
        for u,v,_ in g.arcs(): d.join(u,v)
        ids=array('q',[-1])*n;count=0
        for u in range(n):
            r=d.find(u)
            if ids[r]<0:ids[r]=count;count+=1
            labels[u]=ids[r]
        return tuple(labels)
    pre,post,cycle=_dfs(g,range(n))
    del pre,cycle
    ptr=array('Q',[0])*(n+1)
    for v in g.indices:ptr[v+1]+=1
    for u in range(n):ptr[u+1]+=ptr[u]
    cur=array('Q',ptr);dst=array('Q',[0])*g.arc_count
    for u in range(n):
        for k in range(g.indptr[u],g.indptr[u+1]):
            v=g.indices[k];dst[cur[v]]=u;cur[v]+=1
    del cur
    stack=array('Q');count=0
    for root in reversed(post):
        if labels[root]>=0:continue
        labels[root]=count;stack.append(root)
        while stack:
            u=stack.pop()
            for k in range(ptr[u],ptr[u+1]):
                v=dst[k]
                if labels[v]<0:labels[v]=count;stack.append(v)
        count+=1
    return tuple(labels)


def graph_dijkstra_dev(g, source):
    """Indexed binary heap: O(V) heap space, exact integer comparisons."""
    s=g._vertex(source);n=g.n;g._guard(256*n)
    if any(w<0 for w in g.weights):raise ValueError('Dijkstra requires nonnegative weights')
    d=[None]*n;p=array('q',[-1])*n;pos=array('q',[-1])*n;heap=array('Q');d[s]=0
    def less(u,v):return d[u]<d[v] or (d[u]==d[v] and u<v)
    def swap(i,j):
        u,v=heap[i],heap[j];heap[i],heap[j]=v,u;pos[u],pos[v]=j,i
    def up(i):
        while i:
            j=(i-1)//2
            if not less(heap[i],heap[j]):break
            swap(i,j);i=j
    def push(u):pos[u]=len(heap);heap.append(u);up(len(heap)-1)
    push(s)
    ptr=g.indptr;dst=g.indices;wt=g.weights
    while heap:
        u=heap[0];last=heap.pop();pos[u]=-2
        if heap:
            heap[0]=last;pos[last]=0;i=0
            while 2*i+1<len(heap):
                j=2*i+1
                if j+1<len(heap) and less(heap[j+1],heap[j]):j+=1
                if not less(heap[j],heap[i]):break
                swap(i,j);i=j
        for k in range(ptr[u],ptr[u+1]):
            v=dst[k];a=d[u]+wt[k]
            if d[v] is None or a<d[v]:
                if pos[v]==-2:raise ArithmeticError('settled label improved')
                d[v]=a;p[v]=u
                if pos[v]==-1:push(v)
                else:up(pos[v])
    return GraphPathsDEV(s,tuple(d),tuple(p),True)


def graph_bellman_ford_dev(g,source,*,max_relaxations=20_000_000):
    """Exact signed shortest paths or reachable negative cycle witness.
    Admission is conservative worst-case n*arcs; budget failure raises.
    """
    s=g._vertex(source);n=g.n;g._guard(256*n)
    if _int(max_relaxations)<0 or n*g.arc_count>max_relaxations:raise ValueError('Bellman-Ford relaxation budget exceeded')
    d=[None]*n;p=array('q',[-1])*n;d[s]=0
    for _ in range(n):
        changed=-1
        for u,v,w in g.arcs():
            if d[u] is not None:
                a=d[u]+w
                if d[v] is None or a<d[v]:d[v]=a;p[v]=u;changed=v
        if changed<0:return GraphPathsDEV(s,tuple(d),tuple(p),True)
    v=changed
    for _ in range(n):
        v=p[v]
        if v<0:raise ArithmeticError('negative-cycle predecessor missing')
    c=[v];u=p[v]
    while u!=v:
        if u<0 or len(c)>=n:raise ArithmeticError('invalid cycle reconstruction')
        c.append(u);u=p[u]
    c.append(v);c.reverse()
    result=GraphPathsDEV(s,(),(),True,'DEV_NEGATIVE_CYCLE_PENDING',tuple(c))
    if not verify_graph_paths_dev(g,result):raise ArithmeticError('negative-cycle witness failed')
    return result


def verify_graph_paths_dev(g,result):
    """Independent exact certificate: edge feasibility + attaining acyclic paths.
    Negative cycle: reachable closed simple cycle of strictly negative total weight.
    False means witness rejected; no runtime certification promotion.
    """
    n=g.n;g._guard(320*n)
    s=result.source
    if not isinstance(s,int) or not 0<=s<n:return False
    if result.status=='DEV_NEGATIVE_CYCLE_PENDING':
        c=result.negative_cycle
        if (not result.weighted or result.distances or result.predecessors or not 3<=len(c)<=n+1
            or c[0]!=c[-1] or not all(isinstance(v,int) and 0<=v<n for v in c)
            or len(set(c[:-1]))!=len(c)-1):return False
        total=0
        for u,v in zip(c,c[1:]):
            w=g.edge_weight(u,v)
            if w is None:return False
            total+=w
        return total<0 and graph_bfs_dev(g,s).distances[c[0]] is not None
    if result.status!='DEV_PATHS_PENDING' or result.negative_cycle:return False
    d,p=result.distances,result.predecessors
    if len(d)!=n or len(p)!=n or d[s]!=0 or p[s]!=-1:return False
    # A simple int64-weight path fits this exact integer magnitude bound.
    maxdist=n*2**63
    for v in range(n):
        if not isinstance(p[v],int):return False
        if d[v] is None:
            if p[v]!=-1:return False
        elif not isinstance(d[v],int) or abs(d[v])>maxdist:return False
        elif v!=s and (not 0<=p[v]<n or d[p[v]] is None):return False
    attained=bytearray(n);attained[s]=1
    for u,v,w in g.arcs():
        if d[u] is None:continue
        if not result.weighted:w=1
        if d[v] is None or d[v]>d[u]+w:return False
        if p[v]==u and d[v]==d[u]+w:attained[v]=1
    if any(d[v] is not None and not attained[v] for v in range(n)):return False
    color=bytearray(n);color[s]=2;trail=array('Q')
    for v in range(n):
        if d[v] is None:continue
        u=v
        while color[u]==0:
            color[u]=1;trail.append(u);u=p[u]
        if color[u]!=2:return False
        while trail:color[trail.pop()]=2
    return True


def _sorted_undirected(g):
    if g.directed:raise ValueError('spanning forest requires undirected graph')
    return sorted((w,u,v) for u,v,w in g.arcs() if u<v)


def graph_minimum_spanning_forest_dev(g):
    g._guard(256*g.n+192*g.arc_count)
    d=_DSU(g.n);out=[];total=0
    for w,u,v in _sorted_undirected(g):
        if d.join(u,v):out.append((u,v,w));total+=w
    return GraphForestDEV(tuple(out),total,d.count)


def verify_graph_forest_dev(g,result):
    """Check tree membership, acyclicity and bottleneck condition via threshold DSU.
    No all-pairs path table or binary-lifting matrix; O(E log E) sorting.
    """
    if g.directed:return False
    n=g.n;g._guard(320*n+192*g.arc_count)
    if (not isinstance(result.total_weight,int) or not isinstance(result.components,int)
        or len(result.edges)>max(0,n-1)):return False
    d=_DSU(n);tree=[];total=0
    for e in result.edges:
        if len(e)!=3:return False
        u,v,w=e
        if not all(isinstance(x,int) for x in e) or not 0<=u<v<n or g.edge_weight(u,v)!=w:return False
        if not d.join(u,v):return False
        total+=w;tree.append((w,u,v))
    if total!=result.total_weight or d.count!=result.components:return False
    tree.sort();d=_DSU(n);i=0
    for w,u,v in _sorted_undirected(g):
        while i<len(tree) and tree[i][0]<=w:
            _,a,b=tree[i];d.join(a,b);i+=1
        if d.find(u)!=d.find(v):return False
    return True


def graph_dag_paths_dev(g,source):
    """Signed shortest paths on a DAG, O(V+E) after topological ordering."""
    s=g._vertex(source);g._guard(320*g.n)
    t=graph_topological_dev(g)
    if t.cycle:raise ValueError('graph is not a DAG')
    d=[None]*g.n;p=array('q',[-1])*g.n;d[s]=0
    for u in t.order:
        if d[u] is None:continue
        for v,w in g.neighbors(u):
            a=d[u]+w
            if d[v] is None or a<d[v]:d[v]=a;p[v]=u
    return GraphPathsDEV(s,tuple(d),tuple(p),True)


@dataclass(frozen=True, slots=True)
class GraphCutsDEV:
    bridges: tuple
    articulation_vertices: tuple


def graph_cuts_dev(g):
    """Iterative lowlink bridge/articulation algorithm on simple undirected graph."""
    if g.directed:raise ValueError('cuts require undirected graph')
    n=g.n;g._guard(320*n)
    disc=array('q',[-1])*n;low=array('q',[-1])*n;parent=array('q',[-1])*n
    children=array('Q',[0])*n;marked=bytearray(n);stack=array('Q');cursor=array('Q');bridges=[];clock=0
    ptr=g.indptr;dst=g.indices
    for root in range(n):
        if disc[root]>=0:continue
        disc[root]=low[root]=clock;clock+=1;stack.append(root);cursor.append(ptr[root])
        while stack:
            u=stack[-1];k=cursor[-1]
            if k<ptr[u+1]:
                cursor[-1]=k+1;v=dst[k]
                if disc[v]<0:
                    parent[v]=u;children[u]+=1;disc[v]=low[v]=clock;clock+=1
                    stack.append(v);cursor.append(ptr[v])
                elif v!=parent[u]:low[u]=min(low[u],disc[v])
            else:
                stack.pop();cursor.pop();p=parent[u]
                if p<0:
                    if children[u]>1:marked[u]=1
                else:
                    low[p]=min(low[p],low[u])
                    if low[u]>disc[p]:bridges.append((min(u,p),max(u,p)))
                    if parent[p]>=0 and low[u]>=disc[p]:marked[p]=1
    # Canonical output sorting costs O(V log V) beyond O(V+E) traversal.
    return GraphCutsDEV(tuple(sorted(bridges)),tuple(i for i,a in enumerate(marked) if a))


@dataclass(frozen=True, slots=True)
class GraphBipartiteDEV:
    colors: tuple
    odd_cycle: tuple=()


def graph_bipartite_dev(g):
    """Undirected BFS two-coloring or simple closed odd-cycle witness."""
    if g.directed:raise ValueError('bipartite check requires undirected graph')
    n=g.n;g._guard(320*n)
    color=array('b',[-1])*n;parent=array('q',[-1])*n;depth=array('Q',[0])*n
    queue=array('Q');ptr=g.indptr;dst=g.indices
    for root in range(n):
        if color[root]>=0:continue
        color[root]=0;queue.append(root);k=0
        while k<len(queue):
            u=queue[k];k+=1
            for a in range(ptr[u],ptr[u+1]):
                v=dst[a]
                if color[v]<0:
                    color[v]=1-color[u];parent[v]=u;depth[v]=depth[u]+1;queue.append(v)
                elif color[u]==color[v]:
                    # Follow two tree branches to the common ancestor; close with (v,u).
                    x,y=u,v;left=[x];right=[y]
                    while depth[x]>depth[y]:x=parent[x];left.append(x)
                    while depth[y]>depth[x]:y=parent[y];right.append(y)
                    while x!=y:
                        x=parent[x];y=parent[y];left.append(x);right.append(y)
                    return GraphBipartiteDEV((),tuple(left+right[-2::-1]+[u]))
        del queue[:]
    return GraphBipartiteDEV(tuple(color))


def verify_graph_bipartite_dev(g,result):
    """Verify a full 2-coloring or a closed simple odd cycle independently."""
    if g.directed:return False
    g._guard(160*g.n)
    c=result.odd_cycle
    if c:
        return (not result.colors and 4<=len(c)<=g.n+1 and len(c)%2==0 and c[0]==c[-1]
                and all(isinstance(v,int) and 0<=v<g.n for v in c)
                and len(set(c[:-1]))==len(c)-1
                and all(g.edge_weight(u,v) is not None for u,v in zip(c,c[1:])))
    return (len(result.colors)==g.n and all(isinstance(c,int) and c in (0,1) for c in result.colors)
            and all(result.colors[u]!=result.colors[v] for u,v,_ in g.arcs()))
