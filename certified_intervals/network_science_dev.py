"""Stage 71P network science: sparse candidates and independent exact bounds.
Development-only. No numerical runtime certification. All edge weights refer to
GraphCSRDEV's exact integers; structural metrics ignore weight magnitudes.
"""
from __future__ import annotations
from array import array
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from random import Random
from .core import Interval
from .graph_theory_dev import GraphCSRDEV, graph_bfs_dev, _DSU, _admit, _int
from .hermitian_krylov_dev import solve_hermitian_krylov_dev

_CAP=256*1024**2

def _graph(g, *, undirected=False, nonnegative=False, nonempty=False):
    if not isinstance(g,GraphCSRDEV): raise TypeError('GraphCSRDEV required')
    if undirected and g.directed: raise ValueError('undirected graph required')
    if nonempty and not g.n: raise ValueError('empty graph')
    if nonnegative and any(w<0 for w in g.weights): raise ValueError('negative weight')


def _strength(g):
    return [sum(g.weights[k] for k in range(g.indptr[u],g.indptr[u+1])) for u in range(g.n)]


@dataclass(frozen=True,slots=True)
class NetworkMetricsDEV:
    degree: tuple
    triangles_per_vertex: tuple
    triangles: int
    transitivity: Fraction
    core_numbers: tuple
    status: str='DEV_NETWORK_METRICS_PENDING'

    def clustering(self,u):
        u=_int(u)
        if not 0<=u<len(self.degree): raise ValueError('vertex outside graph')
        d=self.degree[u]
        return Fraction(2*self.triangles_per_vertex[u],d*(d-1)) if d>=2 else Fraction(0)


def network_metrics_dev(g, *, max_intersection_steps=20_000_000):
    """Unweighted simple undirected structural metrics, packed forward CSR.
    Triangles counted once by (degree, vertex) orientation; core peeling uses
    linear-time degree buckets. Resource limit raises, no partial exact result.
    """
    _graph(g,undirected=True); n=g.n; E=g.arc_count
    limit=_int(max_intersection_steps)
    if limit<0: raise ValueError('invalid intersection budget')
    g._guard(320*n+16*E)
    d=[g.indptr[i+1]-g.indptr[i] for i in range(n)]
    ptr=array('Q',[0]); dst=array('Q')
    for u in range(n):
        for v,_ in g.neighbors(u):
            if (d[u],u)<(d[v],v): dst.append(v)
        ptr.append(len(dst))
    tri=[0]*n; total=steps=0
    for u in range(n):
        for a in range(ptr[u],ptr[u+1]):
            v=dst[a]; i,j=ptr[u],ptr[v]; ei,ej=ptr[u+1],ptr[v+1]
            while i<ei and j<ej:
                steps+=1
                if steps>limit: raise RuntimeError('triangle intersection budget exceeded')
                x,y=dst[i],dst[j]
                if x==y: tri[u]+=1;tri[v]+=1;tri[x]+=1;total+=1;i+=1;j+=1
                elif x<y: i+=1
                else: j+=1
    del ptr,dst
    # Bucket peeling (Batagelj-Zaversnik), not repeated heap insertion.
    core=array('Q',d); bins=array('Q',[0])*(max(d,default=0)+1)
    for k in core: bins[k]+=1
    start=0
    for k in range(len(bins)): count=bins[k];bins[k]=start;start+=count
    pos=array('Q',[0])*n; vert=array('Q',[0])*n
    for v,k in enumerate(core): pos[v]=bins[k];vert[pos[v]]=v;bins[k]+=1
    for k in range(len(bins)-1,0,-1): bins[k]=bins[k-1]
    bins[0]=0
    for i in range(n):
        v=vert[i]
        for u,_ in g.neighbors(v):
            if core[u]>core[v]:
                du=core[u]; pu=pos[u]; pw=bins[du]; w=vert[pw]
                if u!=w: vert[pu]=w;vert[pw]=u;pos[u]=pw;pos[w]=pu
                bins[du]+=1;core[u]-=1
    wedges=sum(k*(k-1)//2 for k in d)
    return NetworkMetricsDEV(tuple(d),tuple(tri),total,Fraction(3*total,wedges) if wedges else Fraction(0),tuple(core))


def network_harmonic_centrality_dev(g,source,*,bits=128,normalized=True):
    """Directed outgoing hop harmonic centrality; unreachable contributes zero.
    Exact integer endpoint accumulation avoids large LCMs of path lengths.
    """
    _graph(g,nonempty=True);bits=_int(bits)
    if not 16<=bits<=4096: raise ValueError('precision outside [16,4096]')
    g._guard(256*g.n+4096+8*bits)
    p=graph_bfs_dev(g,source);S=1<<bits;lo=hi=0
    for d in p.distances:
        if d is not None and d>0:
            q,r=divmod(S,d);lo+=q;hi+=q+bool(r)
    scale=S*(max(1,g.n-1) if normalized else 1)
    return Interval.bounds(Fraction(lo,scale),Fraction(hi,scale),bits)


def network_modularity_dev(g,labels):
    """Exact weighted undirected Newman-Girvan modularity, gamma=1.
    Zero total edge weight is undefined; reject. Labels are integer IDs 0..n-1.
    """
    _graph(g,undirected=True,nonnegative=True,nonempty=True);g._guard(256*g.n)
    if len(labels)!=g.n: raise ValueError('label length mismatch')
    labels=tuple(_int(a) for a in labels)
    if any(not 0<=a<g.n for a in labels): raise ValueError('invalid label')
    s=[0]*g.n;inside=total=0
    for u,v,w in g.arcs():
        s[labels[u]]+=w;total+=w
        if labels[u]==labels[v]: inside+=w
    if total==0: raise ValueError('zero total edge weight')
    return Fraction(inside*total-sum(a*a for a in s),total*total)


@dataclass(frozen=True,slots=True)
class NetworkCommunityDEV:
    labels: tuple
    modularity: Fraction
    sweeps: int
    fixed_point: bool
    status: str='DEV_LABEL_PROPAGATION_PENDING'


def network_label_propagation_dev(g,*,max_sweeps=20,max_arc_visits=20_000_000):
    """Deterministic sequential weighted label propagation; no optimality claim."""
    _graph(g,undirected=True,nonnegative=True,nonempty=True)
    k,limit=_int(max_sweeps),_int(max_arc_visits)
    if k<1 or limit<0 or k*g.arc_count>limit: raise ValueError('sweep budget exceeded')
    g._guard(320*g.n)
    labels=list(range(g.n))
    for sweep in range(1,k+1):
        changed=False
        for u in range(g.n):
            support={}
            for v,w in g.neighbors(u):
                if w: a=labels[v];support[a]=support.get(a,0)+w
            if not support: continue
            best=max(support.values());old=labels[u]
            if support.get(old,0)!=best:
                labels[u]=min(a for a,s in support.items() if s==best);changed=True
        if not changed: break
    return NetworkCommunityDEV(tuple(labels),network_modularity_dev(g,labels),sweep,not changed)


def network_algebraic_connectivity_bounds_dev(g,*,bits=128):
    """Rigorous lambda_2 bounds for nonnegative undirected combinatorial L.
    Positive-weight support connectivity, not topology including zero edges.
    Connected lower 4*w_min/[n(n-1)] via range/variance and a connecting path.
    Upper n*min(degree_weight)/(n-1) via singleton-cut Rayleigh quotient.
    """
    _graph(g,undirected=True,nonnegative=True);n=g.n;bits=_int(bits)
    if n<2 or not 16<=bits<=4096: raise ValueError('need >=2 vertices and 16..4096 bits')
    g._guard(192*n+4096+8*bits);dsu=_DSU(n);wmin=None
    for u,v,w in g.arcs():
        if u<v and w>0: dsu.join(u,v);wmin=w if wmin is None else min(wmin,w)
    if dsu.count!=1: return Interval.point(0,bits)
    lo=Fraction(4*wmin,n*(n-1));hi=Fraction(n*min(_strength(g)),n-1)
    return Interval.bounds(lo,hi,bits)


def random_fixed_edge_graph_dev(n,m,*,seed=0,max_workspace_bytes=_CAP):
    """Uniform simple undirected G(n,m) under ideal uniform RNG draws.
    Floyd sampling without replacement; no quadratic candidate-edge array.
    Python Random is reproducible pseudorandom, not cryptographic randomness.
    """
    n,m,seed=map(_int,(n,m,seed));cap=_int(max_workspace_bytes)
    if n<0 or n>=2**63 or not 0<=m<=n*(n-1)//2: raise ValueError('invalid graph size')
    _admit(cap,32*(n+1)+896*m+8192)
    total=n*(n-1)//2;rng=Random(seed);chosen=set()
    for j in range(total-m,total):
        t=rng.randrange(j+1);chosen.add(j if t in chosen else t)
    # lexicographic upper triangle offset u*(2*n-u-1)//2; integer binary search
    def edges():
        for t in sorted(chosen):
            lo,hi=0,n-1
            while hi-lo>1:
                u=(lo+hi)//2
                if u*(2*n-u-1)//2<=t: lo=u
                else: hi=u
            yield lo,lo+1+t-lo*(2*n-lo-1)//2
    return GraphCSRDEV(n,edges(),edge_count=m,directed=False,max_workspace_bytes=cap)


class NetworkSparseDEV:
    """Resident FP64 sparse adjacency and cached strengths. CPU SciPy/GPU CuPy.
    Single-device graph; independent graphs can be sharded by Stage71N. No
    coupled MPI communication. Logical cap excludes external library workspace.
    """
    def __init__(self,g,*,backend='cpu',gpu_device=None,max_columns=32,max_workspace_bytes=_CAP):
        _graph(g,nonnegative=True,nonempty=True);n,E=g.n,g.arc_count
        c,cap=_int(max_columns),min(_int(max_workspace_bytes),g.max_workspace_bytes)
        if not 1<=c<=256 or max(n,E)>=2**31: raise ValueError('invalid columns or int32 sparse index capacity')
        _admit(cap,g.storage_bytes+160*(n+E)+256*n*c+128*c*c+8192)
        import numpy as np
        if backend=='cpu':
            from scipy.sparse import csr_matrix
            xp=np
        elif backend=='gpu':
            import cupy as xp
            from cupyx.scipy.sparse import csr_matrix
            if gpu_device is not None: xp.cuda.Device(_int(gpu_device)).use()
        else: raise ValueError('backend must be cpu or gpu')
        self.g,self.xp,self.backend,self.max_columns,self.cap=g,xp,backend,c,cap
        self.device=None if backend=='cpu' else xp.cuda.Device().id
        self.A=csr_matrix((xp.asarray(np.frombuffer(g.weights,dtype=np.int64),dtype=xp.float64),
            xp.asarray(np.frombuffer(g.indices,dtype=np.uint32 if g.indices.itemsize==4 else np.uint64),dtype=xp.int32),
            xp.asarray(np.frombuffer(g.indptr,dtype=np.uint32 if g.indptr.itemsize==4 else np.uint64),dtype=xp.int32)),shape=(n,n))
        self.strength=xp.asarray(self.A.sum(axis=1)).reshape(n)
        self.safe_strength=xp.where(self.strength>0,self.strength,1.)
        self.dangling=self.strength==0;self._AT=None

    def _device(self):
        if self.device is not None: self.xp.cuda.Device(self.device).use()

    def _array(self,x):
        self._device();xp=self.xp
        # require sized numeric array, check shape before conversion
        shape=getattr(x,'shape',None)
        if shape is None or len(shape) not in (1,2) or shape[0]!=self.g.n or (len(shape)==2 and not 1<=shape[1]<=self.max_columns):
            raise ValueError('invalid vector/block shape')
        if getattr(x.dtype,'kind',None) not in ('b','i','u','f'): raise ValueError('real array required')
        return xp.asarray(x,dtype=xp.float64)

    def laplacian(self,x):
        """Unnormalized row Laplacian, symmetric only for undirected graph."""
        x=self._array(x);d=self.strength if x.ndim==1 else self.strength[:,None]
        return d*x-self.A@x

    def transition(self,x):
        """Column-stochastic transition with uniform dangling redistribution."""
        x=self._array(x)
        if x.ndim!=1: raise ValueError('one probability vector required')
        if self._AT is None: self._AT=self.A.T.tocsr()
        return self._AT@(x/self.safe_strength)+self.xp.sum(self.xp.where(self.dangling,x,0.))/self.g.n

    def spectrum(self,x0,*,k=1,which='smallest',max_basis=16,maxiter=100,rtol=1e-10,atol=1e-12):
        """Reuse inherited Hermitian Krylov, candidate only, no index certificate."""
        if self.g.directed: raise ValueError('Hermitian spectrum requires undirected graph')
        basis=_int(max_basis);k=_int(k)
        if not k+1<=basis<=self.max_columns: raise ValueError('basis exceeds admission')
        n,E=self.g.n,self.g.arc_count
        _admit(self.cap,self.g.storage_bytes+160*(n+E)+512*n*self.max_columns+512*basis*basis+8192)
        x0=self._array(x0)
        return solve_hermitian_krylov_dev(self.laplacian,x0,k=k,which=which,max_basis=basis,maxiter=maxiter,rtol=rtol,atol=atol,backend=self.backend,gpu_device=self.device)


@dataclass(frozen=True,slots=True)
class PageRankDEVResult:
    values: object
    iterations: int
    residual_l1: float
    converged: bool
    status: str='DEV_PAGERANK_CANDIDATE_PENDING'


def network_pagerank_dev(operator,*,alpha=0.85,tol=1e-12,maxiter=1000,check_every=8):
    """Uniform teleportation, cached transpose, check scalar residual in batches.
    FP64 candidate only. Independent proof uses original exact integer graph.
    """
    if not isinstance(operator,NetworkSparseDEV): raise TypeError('NetworkSparseDEV required')
    alpha,tol=float(alpha),float(tol);maxiter,check_every=map(_int,(maxiter,check_every))
    if not 0<=alpha<1 or not isfinite(tol) or tol<=0 or maxiter<1 or check_every<1: raise ValueError('invalid iteration controls')
    operator._device();xp=operator.xp;n=operator.g.n
    x=xp.full(n,1./n,dtype=xp.float64);res=float('inf')
    for i in range(1,maxiter+1):
        y=alpha*operator.transition(x)+(1-alpha)/n
        if i%check_every==0 or i==maxiter:
            res=float(xp.sum(xp.abs(y-x)).item())
            if not isfinite(res): raise ArithmeticError('nonfinite PageRank residual')
            if res<=tol: break
        x=y
    # Residual belongs to x, not y. If cap reached retain x for this residual.
    # Loop cap path assigns x=y above; explicitly evaluate fresh residual.
    res=float(xp.sum(xp.abs(alpha*operator.transition(x)+(1-alpha)/n-x)).item())
    if not isfinite(res) or not bool(xp.all(x>=0).item()): raise ArithmeticError('invalid PageRank candidate')
    host=x if operator.backend=='cpu' else xp.asnumpy(x)
    return PageRankDEVResult(host,i,res,res<=tol)


@dataclass(frozen=True,slots=True)
class PageRankBoundDEV:
    residual_l1_upper: Fraction
    error_l1_upper: Fraction
    mass_defect: Fraction
    status: str='DEV_PAGERANK_PROOF_PENDING'
    verification_certified: bool=False


def verify_network_pagerank_dev(g,candidate,*,alpha=Fraction(17,20),bits=128):
    """Independent l1 contraction proof on exact nonnegative integer weights.
    Candidate entries exact dyadic [0,1] (e.g. represented binary64 values).
    Per-arc directed integer rounding avoids denominator LCM across strengths.
    Alpha must be exact scalar rational (float means its represented dyadic).
    Bounds distance to unique normalized fixed point, not release certification.
    """
    _graph(g,nonnegative=True,nonempty=True);n=g.n;bits=_int(bits)
    if not 16<=bits<=4096: raise ValueError('precision outside [16,4096]')
    a=Fraction(alpha)
    if not 0<=a<1 or max(a.numerator.bit_length(),a.denominator.bit_length())>256: raise ValueError('invalid alpha or rational size')
    if len(candidate)!=n: raise ValueError('candidate length mismatch')
    g._guard((1024+4*((bits+7)//8))*n+8192)
    x=[]
    for v in candidate:
        if hasattr(v,'item'): v=v.item()
        f=Fraction(v);d=f.denominator
        if not 0<=f<=1 or d&(d-1) or d.bit_length()>1075: raise ValueError('candidate must be bounded dyadic probability entries')
        x.append(f)
    strengths=_strength(g);S=1<<bits
    base=(1-a+a*sum((v for v,s in zip(x,strengths) if not s),Fraction(0)))/n
    q,r=divmod(base.numerator*S,base.denominator);lo=[q]*n;hi=[q+bool(r)]*n
    for u,s in enumerate(strengths):
        if not s or not x[u]: continue
        f=a*x[u]/s;num=f.numerator*S;den=f.denominator
        for v,w in g.neighbors(u):
            q,r=divmod(num*w,den);lo[v]+=q;hi[v]+=q+bool(r)
    residual=0
    for u,f in enumerate(x):
        q,r=divmod(f.numerator*S,f.denominator)
        residual+=max(abs(lo[u]-q-bool(r)),abs(hi[u]-q))
    b=Fraction(residual,S)
    return PageRankBoundDEV(b,b/(1-a),abs(sum(x,Fraction(0))-1))


def verify_network_laplacian_eigenvalue_dev(g,candidate,eigenvalue,*,bits=128):
    """Exact real dyadic residual for original integer symmetric Laplacian.
    Encloses at least one eigenvalue, not its index or multiplicity. No interval
    CSR expansion; common dyadic scale cancels in the residual/norm ratio.
    """
    from math import isqrt
    from .hermitian_krylov_dev import SparseEigenvalueDEVResult
    _graph(g,undirected=True,nonnegative=True,nonempty=True);n=g.n;bits=_int(bits)
    if not 16<=bits<=4096 or len(candidate)!=n: raise ValueError('invalid precision or candidate length')
    if hasattr(eigenvalue,'item'): eigenvalue=eigenvalue.item()
    mu=Fraction(eigenvalue)
    if max(mu.numerator.bit_length(),mu.denominator.bit_length())>2048: raise ValueError('eigenvalue size limit')
    g._guard((2048+4*((bits+7)//8))*n+8192)
    q=[];shift=0
    for v in candidate:
        if hasattr(v,'item'): v=v.item()
        f=Fraction(v);d=f.denominator
        if d&(d-1) or d.bit_length()>1075 or f.numerator.bit_length()>2048: raise ValueError('bounded dyadic real candidate required')
        q.append(f);shift=max(shift,d.bit_length()-1)
    x=[f.numerator<<(shift-(f.denominator.bit_length()-1)) for f in q];del q
    norm=sum(v*v for v in x)
    if not norm: raise ValueError('zero candidate')
    num,den=mu.numerator,mu.denominator;rsq=0;dmax=0
    for u in range(n):
        v=x[u];z=d=0
        for j,w in g.neighbors(u): z+=w*(v-x[j]);d+=w
        r=den*z-num*v;rsq+=r*r;dmax=max(dmax,d)
    S=1<<bits;N=rsq*S*S;D=norm*den*den
    k=isqrt(N//D)
    if k*k*D<N:k+=1
    rad=Fraction(k,S);lo=max(Fraction(0),mu-rad);hi=min(Fraction(2*dmax),mu+rad)
    if lo>hi: raise ArithmeticError('inconsistent residual bound')
    return SparseEigenvalueDEVResult(Interval.bounds(lo,hi,bits),rad,Interval.bounds(0,2*dmax,bits))
