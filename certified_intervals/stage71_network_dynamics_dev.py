"""DEV80 exact bounded weighted networks and finite-state dynamics.
Integer/rational CPU arithmetic; no MPI/CUDA or continuum certification.
"""
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import islice
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational


def _bounded(seq, count):
    z=tuple(islice(iter(seq),count+1))
    if len(z)!=count: raise ValueError('record count mismatch')
    return z


def _hyper_model(n,edges,sources,edge_count,max_incidence,cap):
    n=_nat(n,1,1_000_000);m=_nat(edge_count,0,1_000_000);lim=_nat(max_incidence,0,10_000_000)
    _guard(cap,65536+512*n+512*m+128*lim)
    raw_roots=tuple(islice(iter(sources),n+1))
    if len(raw_roots)>n:raise ValueError('source count limit')
    roots=tuple(sorted(set(_nat(x,0,n-1) for x in raw_roots)))
    # Allow duplicates but reject an overlong source stream instead of truncating.
    # Source collection must be finite and bounded.
    out=[];used=0;it=iter(edges)
    for _ in range(m):
        try: tail,head,cost=next(it)
        except StopIteration as exc: raise ValueError('too few hyperedges') from exc
        raw=tuple(islice(iter(tail),lim-used+1));used+=len(raw)
        if used>lim:raise ValueError('incidence limit')
        t=tuple(sorted(set(_nat(x,0,n-1) for x in raw)))
        out.append((t,_nat(head,0,n-1),_nat(cost,0,2**63-1)))
    sentinel=object()
    if next(it,sentinel) is not sentinel:raise ValueError('too many hyperedges')
    return n,tuple(out),roots


@dataclass(frozen=True,slots=True)
class WeightedHypergraphDEVResult:
    costs:tuple
    parents:tuple
    order:tuple


def weighted_hypergraph_shortest_dev(n,edges,sources,*,edge_count,max_incidence=100000,max_workspace_bytes=_CAP,max_cost_bits=256):
    """Nonnegative additive derivation-tree cost. Repeated subderivations count
    repeatedly; this is NOT minimum-cost shared subgraph/Steiner optimization.
    Empty tails are axioms with specified cost. None means unreachable.
    """
    n,e,roots=_hyper_model(n,edges,sources,edge_count,max_incidence,max_workspace_bytes)
    bits=_nat(max_cost_bits,1,4096);_guard(max_workspace_bytes,65536+512*n+512*len(e)+128*max_incidence+((bits+7)//8)*(n+2*len(e)))
    inc=[[] for _ in range(n)];left=[];sums=[];heap=[];d=[None]*n;p=[None]*n;order=[]
    def offer(v,c,i):
        if c.bit_length()>bits:raise OverflowError('derivation cost bit limit')
        if d[v] is None:heappush(heap,(c,v,i))
    for v in roots:offer(v,0,-1)
    for i,(tail,v,c) in enumerate(e):
        left.append(len(tail));sums.append(c)
        if not tail:offer(v,c,i)
        for u in tail:inc[u].append(i)
    while heap:
        c,v,i=heappop(heap)
        if d[v] is not None:continue
        d[v]=c;p[v]=i;order.append(v)
        for j in inc[v]:
            left[j]-=1;sums[j]+=c
            if sums[j].bit_length()>bits:raise OverflowError('derivation cost bit limit')
            if not left[j]:offer(e[j][1],sums[j],j)
    return WeightedHypergraphDEVResult(tuple(d),tuple(p),tuple(order))


def verify_weighted_hypergraph_shortest_dev(n,edges,sources,result,*,edge_count,max_incidence=100000,max_workspace_bytes=_CAP,max_cost_bits=256):
    """Independent linear-size certificate: ordered finite witnesses plus all
    Bellman inequalities and unreachable closure. No heap/search replay."""
    try:
        n,e,roots=_hyper_model(n,edges,sources,edge_count,max_incidence,max_workspace_bytes);bits=_nat(max_cost_bits,1,4096)
        _guard(max_workspace_bytes,65536+512*n+512*len(e)+128*max_incidence+((bits+7)//8)*(n+2*len(e)))
        if not isinstance(result,WeightedHypergraphDEVResult) or len(result.costs)!=n or len(result.parents)!=n or len(result.order)>n:return False
        d=result.costs;p=result.parents;seen=set();r=set(roots)
        for v in result.order:
            v=_nat(v,0,n-1)
            if v in seen or d[v] is None or _nat(d[v]).bit_length()>bits:return False
            if p[v]==-1:
                if v not in r or d[v]!=0:return False
            else:
                t,w,c=e[_nat(p[v],0,len(e)-1)]
                if w!=v or any(u not in seen for u in t) or d[v]!=c+sum(d[u] for u in t):return False
            seen.add(v)
        if any((v in seen)!=(d[v] is not None) or (v not in seen and p[v] is not None) for v in range(n)):return False
        if any(d[v]!=0 for v in roots):return False
        for t,v,c in e:
            if all(u in seen for u in t) and (v not in seen or d[v]>c+sum(d[u] for u in t)):return False
        return True
    except (TypeError,ValueError,IndexError,OverflowError,MemoryError):return False


def _layer_edges(n,layers,edges,count):
    for u,a,v,b,w in edges:
        x=_nat(a,0,layers-1)*n+_nat(u,0,n-1);y=_nat(b,0,layers-1)*n+_nat(v,0,n-1)
        yield (x,),y,w


def multilayer_shortest_dev(n,layers,edges,sources,*,edge_count,max_workspace_bytes=_CAP):
    """Sparse directed supra-graph, state index layer*n+vertex. Intralayer
    and interlayer edges are explicit; no implicit layer-change edges."""
    n=_nat(n,1);layers=_nat(layers,1);m=_nat(edge_count,0,1_000_000);N=_nat(n*layers,1,1_000_000)
    _guard(max_workspace_bytes,65536+1024*N+1024*m)
    roots=(_nat(a,0,layers-1)*n+_nat(v,0,n-1) for v,a in sources)
    return weighted_hypergraph_shortest_dev(N,_layer_edges(n,layers,edges,m),roots,edge_count=m,max_incidence=m,max_workspace_bytes=max_workspace_bytes)


def verify_multilayer_shortest_dev(n,layers,edges,sources,result,*,edge_count,max_workspace_bytes=_CAP):
    try:
        n=_nat(n,1);layers=_nat(layers,1);m=_nat(edge_count,0,1_000_000);N=_nat(n*layers,1,1_000_000)
        _guard(max_workspace_bytes,65536+1024*N+1024*m)
        roots=(_nat(a,0,layers-1)*n+_nat(v,0,n-1) for v,a in sources)
        return verify_weighted_hypergraph_shortest_dev(N,_layer_edges(n,layers,edges,m),roots,result,edge_count=m,max_incidence=m,max_workspace_bytes=max_workspace_bytes)
    except (TypeError,ValueError,MemoryError):return False


@dataclass(frozen=True,slots=True)
class CTMCUniformizationDEVResult:
    lower:tuple
    upper:tuple
    tail_bound:Fraction
    terms:int


def ctmc_uniformization_dev(rates,initial,time,*,tail_tolerance=Fraction(1,10**12),max_terms=4096,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Finite conservative CTMC, off-diagonal nonnegative rational rates;
    diagonal must be zero (exit rates inferred). Row distribution convention.
    Uniformization with exact rational normalized Poisson prefix and tail bound.
    """
    n=_nat(len(rates),1,128);kmax=_nat(max_terms,1,100000);bits=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+(n*n+16*n+32)*(128+2*((bits+7)//8)))
    work=_nat(max_work,1);a=tuple(tuple(_rational(x) for x in _bounded(row,n)) for row in _bounded(rates,n));p=tuple(_rational(x) for x in _bounded(initial,n));t=_rational(time);tol=_rational(tail_tolerance)
    if t<0 or not 0<tol<1 or any(x<0 for x in p) or sum(p)!=1 or any(a[i][i] or any(x<0 for x in a[i]) for i in range(n)):raise ValueError('invalid CTMC data')
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>bits:raise OverflowError('rational bit limit')
        return x
    row_sum=tuple(map(sum,a));q=max(row_sum);lam=check(q*t)
    if not lam:return CTMCUniformizationDEVResult(p,p,Fraction(0),1)
    P=tuple(tuple(check(a[i][j]/q if i!=j else 1-row_sum[i]/q) for j in range(n)) for i in range(n));s=list(p);w=total=Fraction(1)
    for k in range(kmax):
        nxt=check(w*lam/(k+1));ratio=lam/(k+2)
        if ratio<1:
            tail=check(nxt/(1-ratio));eps=check(tail/(total+tail))
            if eps<=tol:
                mean=tuple(check(x/total) for x in s)
                return CTMCUniformizationDEVResult(tuple(check((1-eps)*x) for x in mean),tuple(check(x+eps*(1-x)) for x in mean),eps,k+1)
        if k+1>=kmax:break
        if (k+1)*n*n>work:raise ValueError('uniformization work limit')
        p=tuple(check(sum(p[i]*P[i][j] for i in range(n))) for j in range(n));w=nxt;total=check(total+w);s=[check(x+w*y) for x,y in zip(s,p)]
    raise ValueError('uniformization tail tolerance not attained')


@dataclass(frozen=True,slots=True)
class GraphHeatDEVResult:
    temperatures:tuple
    energy_before:Fraction
    energy_after:Fraction
    iterations:int


def graph_implicit_heat_dev(temperature,capacity,edges,step,*,edge_count,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Insulated undirected thermal network: exact rational CG on C+hL.
    Duplicate edges sum conductances. No nonlinear conductivity or continuum claim.
    """
    n=_nat(len(temperature),1,100000);m=_nat(edge_count,0,1000000);bits=_nat(max_rational_bits,256,65536);work=_nat(max_work,1)
    _guard(max_workspace_bytes,65536+(24*n+8*m)*(128+2*((bits+7)//8)))
    t=tuple(_rational(x) for x in _bounded(temperature,n));c=tuple(_rational(x) for x in _bounded(capacity,n));h=_rational(step)
    if h<0 or any(v<0 for v in t) or any(v<=0 for v in c):raise ValueError('nonnegative temperature/timestep and positive capacity required')
    E=[]
    for u,v,g in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);g=_rational(g)
        if u==v or g<0:raise ValueError('invalid conductance edge')
        E.append((u,v,h*g))
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>bits:raise OverflowError('rational bit limit')
        return x
    def mat(x):
        y=[check(a*b) for a,b in zip(c,x)]
        for u,v,g in E:
            z=check(g*(x[u]-x[v]));y[u]=check(y[u]+z);y[v]=check(y[v]-z)
        return y
    def dot(a,b):return check(sum(x*y for x,y in zip(a,b)))
    b=[check(a*z) for a,z in zip(c,t)];x=list(t);r=[check(a-z) for a,z in zip(b,mat(x))];p=r.copy();rr=dot(r,r);k=0
    while rr:
        if k>=n or (k+1)*(n+m)>work:raise ValueError('CG work/convergence limit')
        ap=mat(p);den=dot(p,ap)
        if den<=0:raise ArithmeticError('SPD invariant failed')
        alpha=check(rr/den);x=[check(a+alpha*z) for a,z in zip(x,p)];r=[check(a-alpha*z) for a,z in zip(r,ap)];new=dot(r,r);k+=1
        if not new:break
        beta=check(new/rr);p=[check(a+beta*z) for a,z in zip(r,p)];rr=new
    before=check(sum(b));after=dot(c,x)
    lo,hi=min(t),max(t)
    if mat(x)!=b or before!=after or any(z<lo or z>hi for z in x):raise ArithmeticError('heat certificate failed')
    return GraphHeatDEVResult(tuple(x),before,after,k)
