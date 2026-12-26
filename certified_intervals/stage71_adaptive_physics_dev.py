"""DEV82 exact bounded finite-model enclosures. No hardware or continuum certification."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from .combinatorial_dev import _CAP, _nat, _guard
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .stage71_sparse_dynamics_dev import _poisson_floor_weights, EntropyConfidenceDEVResult, FullStokesSegmentDEVResult
from .advanced_quantum_dev import _collective, _same
from .stage71_multiscale_dev import markov_mixing_bound_dev
from .stage71_consolidated_dev import _counts, shannon_entropy_counts_dev
from .core import Interval


def _check(x, bits):
    if max(abs(x.numerator).bit_length(), x.denominator.bit_length()) > bits:
        raise OverflowError('rational bit cap')
    return x


@dataclass(frozen=True, slots=True)
class SplitCTMCDEVResult:
    lower: tuple
    upper: tuple
    mass_deficit: F
    segments: int
    terms: int
    grid_bits: int


@dataclass(frozen=True, slots=True)
class DistributedSplitCTMCDEVResult:
    n: int
    rank: int
    size: int
    local_lower: tuple
    local_upper: tuple
    mass_deficit: F
    segments: int
    terms: int
    grid_bits: int


def distributed_split_sparse_ctmc_dev(n, local_initial, local_edges, time, *,edge_count,comm=None,
        grid_bits=96,tolerance=F(1,10**12),max_segment_lambda=8,max_segments=4096,
        max_terms=256,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Cyclic source ownership. Prepare transition/Poisson weights ONCE, then
    directly propagate the unnormalized lower mass. One rounding per destination
    per transition and one per segment accumulation; no normalization/rebuild.
    Global missing mass is the exact enclosure width bound. Trusted collectives.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def gather(x):return [x] if comm is None else comm.allgather(x)
    def admit():
        N=_nat(n,1,1_000_000);m=_nat(edge_count,0,10_000_000);b=_nat(grid_bits,8,256);rb=_nat(max_rational_bits,256,65536)
        K=_nat(max_terms,1,100000);cap=_nat(max_segments,1,100000);work=_nat(max_work,1);lim=_nat(max_segment_lambda,1,64)
        t=_rational(time);tol=_rational(tolerance);h=len(range(rank,N,P))
        if t<0 or not 0<tol<1:raise ValueError('invalid CTMC controls')
        if comm is not None and not hasattr(comm,'alltoall'):raise ValueError('alltoall required')
        _guard(max_workspace_bytes,65536+512*P+(16*h+7*m+3*K+32)*(192+2*((rb+7)//8)))
        return N,m,b,rb,K,cap,work,lim,t,tol,h
    N,m,b,rb,K,cap,work,lim,t,tol,h=_collective(comm,admit)
    _same(comm,(N,m,b,rb,K,cap,work,lim,t,tol,max_workspace_bytes));S=1<<b
    def ck(x):return _check(x,rb)
    def floor(x):return (x.numerator*S)//x.denominator
    def ingest():
        p=tuple(_rational(x) for x in _bounded(local_initial,h));ex=[F(0)]*h;E=[];count=0;total=F(0)
        for x in p:
            if x<0:raise ValueError('negative probability')
            total=ck(total+x)
        for u,v,a in local_edges:
            count+=1
            if count>m:raise ValueError('local edge count cap')
            u=_nat(u,0,N-1);v=_nat(v,0,N-1);a=_rational(a)
            if u%P!=rank or u==v or a<0:raise ValueError('invalid owner or edge')
            if a:ex[u//P]=ck(ex[u//P]+a);E.append((u//P,v,a))
        return p,ex,E,(total,max(ex,default=F(0)),count)
    p,ex,E,meta=_collective(comm,ingest);parts=gather(meta)
    total=F(0)
    for x in parts:total=ck(total+x[0])
    if total!=1 or sum(x[2] for x in parts)!=m:raise ValueError('global mass/edge mismatch')
    q=max(x[1] for x in parts);lam=ck(q*t)
    if not lam:return DistributedSplitCTMCDEVResult(N,rank,P,p,p,F(0),0,0,b)
    segments=max(1,-(-lam.numerator//(lim*lam.denominator)))
    if segments>cap or segments*(N+m)>work:raise ValueError('split CTMC admission exceeded')
    def prepare():
        diag=[floor(ck(1-a/q)) for a in ex];edges=[(u,v,floor(ck(a/q))) for u,v,a in E]
        weights,_=_poisson_floor_weights(ck(lam/segments),ck(tol/(4*segments)),K,ck,floor)
        if segments*len(weights)*(N+m)>work:raise ValueError('aggregate CTMC work cap')
        return diag,edges,weights
    diag,edges,weights=_collective(comm,prepare);del ex,E
    cur=[floor(x) for x in p];del p
    for _ in range(segments):
        acc=[0]*h
        for k,c in enumerate(weights):
            for i,x in enumerate(cur):acc[i]+=c*x
            if k+1==len(weights):break
            if comm is None:
                y=[a*x for a,x in zip(diag,cur)]
                for u,v,a in edges:y[v]+=a*cur[u]
                cur=[x>>b for x in y]
                continue
            def proposals():
                bins=[{} for _ in range(P)]
                for u,v,a in edges:
                    x=a*cur[u]
                    if x:
                        d=bins[v%P];j=v//P;d[j]=d.get(j,0)+x
                return bins
            send=_collective(comm,proposals);recv=[send[0]] if comm is None else comm.alltoall(send)
            def update():
                y=[a*x for a,x in zip(diag,cur)]
                for block in recv:
                    for j,x in block.items():y[_nat(j,0,h-1)]+=_nat(x,0,S*S)
                return [x>>b for x in y]
            cur=_collective(comm,update)
        cur=[x>>b for x in acc]
    loss=S-sum(gather(sum(cur)))
    if loss<0:raise ArithmeticError('lower mass exceeds unity')
    if F(loss,S)>tol:raise ValueError('global missing mass tolerance not met')
    return DistributedSplitCTMCDEVResult(N,rank,P,tuple(F(x,S) for x in cur),tuple(F(min(S,x+loss),S) for x in cur),F(loss,S),segments,segments*len(weights),b)


def split_sparse_ctmc_dev(initial,edges,time,*,edge_count,grid_bits=96,tolerance=F(1,10**12),max_segment_lambda=8,max_segments=4096,max_terms=256,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Serial exact lower-mass time splitting with reusable packed operator."""
    r=distributed_split_sparse_ctmc_dev(len(initial),initial,edges,time,edge_count=edge_count,grid_bits=grid_bits,tolerance=tolerance,max_segment_lambda=max_segment_lambda,max_segments=max_segments,max_terms=max_terms,max_rational_bits=max_rational_bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    return SplitCTMCDEVResult(r.local_lower,r.local_upper,r.mass_deficit,r.segments,r.terms,r.grid_bits)


@dataclass(frozen=True, slots=True)
class ImplicitRadiativeHeatDEVResult:
    lower: tuple
    upper: tuple
    energy: F
    sweeps: int
    maximum_width: F


def implicit_radiative_heat_dev(temperature, capacity, edges, step, *, edge_count,
        tolerance=F(1,10**9), grid_bits=64, max_sweeps=10000,
        max_rational_bits=16384, max_work=100_000_000,max_workspace_bytes=_CAP):
    """Backward Euler insulated conductive/radiative graph. Monotone integer-grid
    Gauss-Seidel brackets. Returns only if all residual signs and widths pass.
    Scalar root search is exact, not a floating-point nonlinear solve.
    """
    n=_nat(len(temperature),1,100000);m=_nat(edge_count,0,1000000);b=_nat(grid_bits,8,256)
    rb=_nat(max_rational_bits,256,65536);sw=_nat(max_sweeps,1,1000000);work=_nat(max_work,1);S=1<<b
    _guard(max_workspace_bytes,65536+(20*n+12*m)*(192+2*((rb+7)//8)))
    T=tuple(_rational(x) for x in _bounded(temperature,n));C=tuple(_rational(x) for x in _bounded(capacity,n));h=_rational(step);tol=_rational(tolerance)
    if min(T)<0 or min(C)<=0 or h<0 or tol<=0:raise ValueError('invalid thermal input')
    adj=[[] for _ in range(n)];gs=[F(0)]*n;ss=[F(0)]*n
    for u,v,g,s in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);g=_rational(g);s=_rational(s)
        if u==v or min(g,s)<0:raise ValueError('invalid thermal edge')
        g=_check(h*g,rb);s=_check(h*s,rb)
        for i,j in ((u,v),(v,u)):
            adj[i].append((j,g,s));gs[i]=_check(gs[i]+g,rb);ss[i]=_check(ss[i]+s,rb)
    energy=_check(sum(c*x for c,x in zip(C,T)),rb);a=min(T);r=max(T)-a
    if not r or not h:return ImplicitRadiativeHeatDEVResult(T,T,energy,0,F(0))
    if r/S>tol/4:raise ValueError('thermal grid insufficient')
    lo=[0]*n;hi=[S]*n
    def temp(k):return _check(a+r*k/S,rb)
    def rhs(i,x):
        z=C[i]*T[i]
        for j,g,s in adj[i]:
            y=temp(x[j]);z=_check(z+g*y+s*y**4,rb)
        return z
    def left(i,k):
        y=temp(k);return _check((C[i]+gs[i])*y+ss[i]*y**4,rb)
    def sweep(x,upper):
        for i in range(n):
            target=rhs(i,x);l=0;u=S
            while l<u:
                mid=(l+u)//2
                if left(i,mid)<target:l=mid+1
                else:u=mid
            z=l if upper or left(i,l)==target else l-1
            if (upper and z>x[i]) or (not upper and z<x[i]):raise ArithmeticError('monotonicity violated')
            x[i]=z
    cost=2*(n*(b+3)+2*m)
    for it in range(1,sw+1):
        if it*cost>work:raise ValueError('thermal work cap')
        sweep(lo,False);sweep(hi,True)
        if any(x>y for x,y in zip(lo,hi)):raise ArithmeticError('thermal bracket crossed')
        width=r*max(y-x for x,y in zip(lo,hi))/S
        if width<=tol:
            if any(left(i,lo[i])>rhs(i,lo) or left(i,hi[i])<rhs(i,hi) for i in range(n)):raise ArithmeticError('thermal residual signs')
            L=tuple(temp(x) for x in lo);U=tuple(temp(x) for x in hi)
            if not sum(c*x for c,x in zip(C,L))<=energy<=sum(c*x for c,x in zip(C,U)):raise ArithmeticError('thermal energy enclosure')
            return ImplicitRadiativeHeatDEVResult(L,U,energy,it,width)
    raise ValueError('thermal sweep tolerance not attained')


def affine_stokes_segment_dev(stokes, emissivity_start, emissivity_end,
        absorption_start, absorption_end, dichroism_start, dichroism_end,
        rotation_start, rotation_end, length, *, bits=128,tolerance=F(1,10**12),
        max_terms=1024,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Linearly varying physical Stokes coefficients on a normalized segment.
    Exact power-series action for y'=(A0+x*A1)y, with a two-term norm tail.
    No commuting-generator assumption and no ray-geometry approximation claim.
    """
    b=_nat(bits,8,4096);K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+192*(128+2*((rb+7)//8))+64*b)
    h=_rational(length);tol=_rational(tolerance);s=tuple(_rational(x) for x in _bounded(stokes,4))
    def ck(x):return _check(x,rb)
    def cone(z):return z[0]>=0 and z[0]**2>=sum(x*x for x in z[1:])
    if h<0 or tol<=0 or not cone(s):raise ValueError('invalid Stokes initial state/length')
    def matrix(j,a,d,w):
        j=tuple(_rational(x) for x in _bounded(j,4));d=tuple(_rational(x) for x in _bounded(d,3));w=tuple(_rational(x) for x in _bounded(w,3));a=_rational(a)
        if not cone(j) or a<0 or a*a<sum(x*x for x in d):raise ValueError('nonphysical coefficient endpoint')
        return tuple(tuple(ck(h*x) for x in row) for row in ((-a,-d[0],-d[1],-d[2],j[0]),(-d[0],-a,-w[2],w[1],j[1]),(-d[1],w[2],-a,-w[0],j[2]),(-d[2],-w[1],w[0],-a,j[3]),(0,0,0,0,0)))
    A=matrix(emissivity_start,absorption_start,dichroism_start,rotation_start)
    B=matrix(emissivity_end,absorption_end,dichroism_end,rotation_end)
    D=tuple(tuple(ck(y-x) for x,y in zip(a,b)) for a,b in zip(A,B))
    norm=ck(sum(max(sum(abs(x) for x in row) for row in mat) for mat in (A,D)))
    def nxt(v,u,k):return tuple(ck((sum(x*y for x,y in zip(row,v))+sum(x*y for x,y in zip(dr,u)))/k) for row,dr in zip(A,D))
    v=(*s,F(1));prev=(F(0),)*5;out=list(v)
    for k in range(K):
        p=nxt(v,prev,k+1);q=nxt(p,v,k+2);M=max(map(abs,(*p,*q)));rho=ck(norm/(k+3))
        if not M or rho<1:
            err=ck(2*M/(1-rho)) if M else F(0)
            if err<=tol:return FullStokesSegmentDEVResult(tuple(Interval.bounds(x-err,x+err,b) for x in out[:4]),err,k+1)
        prev,v=v,p;out=[ck(x+y) for x,y in zip(out,v)]
    raise ValueError('affine Stokes Taylor tolerance not attained')


@dataclass(frozen=True,slots=True)
class MarkovEntropyConfidenceDEVResult:
    entropy: EntropyConfidenceDEVResult
    contraction: F
    variance_inflation: F


def stationary_markov_entropy_confidence_dev(counts,transition_counts,*,failure_probability=F(1,20),bits=128,max_count_bits=4096,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Entropy of stationary marginal from a stationary finite Markov chain.
    Exact KNOWN transition counts define P, not an estimate of unknown P.
    Dobrushin contraction bounds covariance; no IID assumption.
    """
    b=_nat(bits,8,4096);m=_nat(len(counts),1,128)
    a=_counts(counts,m,max_count_bits,max_workspace_bytes);N=sum(a);delta=_rational(failure_probability)
    if len(transition_counts)!=m or not 0<delta<1:raise ValueError('invalid transition shape or confidence')
    tau=markov_mixing_bound_dev(transition_counts,0,max_workspace_bytes=max_workspace_bytes,max_work=max_work).contraction
    # Sum of weighted lag contractions <= geometric infinite sum and <= N.
    inflation=min(F(N),1+2*tau/(1-tau)) if tau<1 else F(N)
    emp=shannon_entropy_counts_dev(a,bits=b,max_categories=m,max_count_bits=max_count_bits,max_workspace_bytes=max_workspace_bytes)
    if m==1:return MarkovEntropyConfidenceDEVResult(EntropyConfidenceDEVResult(emp,emp,1-delta,F(0)),tau,inflation)
    S=1<<b;z=F(m-1,4*N)*inflation/delta*S*S;r=isqrt(z.numerator//z.denominator)
    if r*r*z.denominator<z.numerator:r+=1
    e=min(F(1),F(r,S));cap=Interval.point(m.bit_length()-1,b) if not m&(m-1) else Interval.point(m,b).log2()
    if e>=1-F(1,m):enc=Interval(0,cap.hi,b)
    else:
        h=Interval.point(0,b)
        for x in (e,1-e):
            if x:h+=Interval.point(x,b)*Interval.point(1/x,b).log2()
        h+=Interval.point(e,b)*Interval.point(m-1,b).log2()
        enc=Interval(max(0,emp.lo-h.hi),min(cap.hi,emp.hi+h.hi),b)
    return MarkovEntropyConfidenceDEVResult(EntropyConfidenceDEVResult(emp,enc,1-delta,e),tau,inflation)


class OnlineConnectivityDEV:
    """Fully online undirected simple graph: O(1) label query, small-to-large
    insertion, forest-cut repair on deletion. Worst-case linear deletion, not
    a polylogarithmic fully dynamic algorithm. Logical workspace only.
    """
    def __init__(self,n,*,max_edges,max_workspace_bytes=_CAP,max_work=100_000_000):
        self.n=_nat(n,1,1_000_000);self.max_edges=_nat(max_edges,0,10_000_000);self.max_work=_nat(max_work,1)
        _guard(max_workspace_bytes,65536+1536*self.n+640*self.max_edges)
        self._adj=[set() for _ in range(self.n)];self._tree=[set() for _ in range(self.n)]
        self._label=list(range(self.n));self._members={i:{i} for i in range(self.n)};self._m=0
    @property
    def edge_count(self):return self._m
    @property
    def component_count(self):return len(self._members)
    def _uv(self,u,v):return _nat(u,0,self.n-1),_nat(v,0,self.n-1)
    def connected(self,u,v):
        u,v=self._uv(u,v);return self._label[u]==self._label[v]
    def add(self,u,v):
        u,v=self._uv(u,v)
        if u==v or v in self._adj[u]:raise ValueError('self or duplicate edge')
        if self._m==self.max_edges:raise ValueError('edge cap')
        a,b=self._label[u],self._label[v]
        if a!=b:
            if len(self._members[a])<len(self._members[b]):a,b=b,a
            if len(self._members[b])>self.max_work:raise ValueError('merge work cap')
            self._tree[u].add(v);self._tree[v].add(u)
            small=self._members.pop(b)
            for x in small:self._label[x]=a
            self._members[a].update(small)
        self._adj[u].add(v);self._adj[v].add(u);self._m+=1
    def remove(self,u,v):
        u,v=self._uv(u,v)
        if v not in self._adj[u]:raise ValueError('inactive edge')
        if v not in self._tree[u]:
            self._adj[u].remove(v);self._adj[v].remove(u);self._m-=1;return
        # Pre-admit worst-case forest walk and replacement scan before mutation.
        a=self._label[u];members=self._members[a]
        if 4*len(members)+2*self._m>self.max_work:raise ValueError('cut repair work cap')
        self._tree[u].remove(v);self._tree[v].remove(u);self._adj[u].remove(v);self._adj[v].remove(u);self._m-=1
        side={u};todo=[u]
        while todo:
            x=todo.pop()
            for y in self._tree[x]:
                if y not in side:side.add(y);todo.append(y)
        if v in side:raise ArithmeticError('forest invariant')
        if len(side)>len(members)//2:side=members-side
        for x in side:
            for y in self._adj[x]:
                if y not in side:
                    self._tree[x].add(y);self._tree[y].add(x);return
        # No crossing edge; reuse a vertex of the split side as fresh label.
        # Old label may lie on that side, so select a label not currently in use.
        if a in side:
            other=members-side;b=min(other);self._members.pop(a);self._members[a]=side;self._members[b]=other
            for x in other:self._label[x]=b
        else:
            b=min(side);self._members[a].difference_update(side);self._members[b]=side
            for x in side:self._label[x]=b


@dataclass(frozen=True,slots=True)
class ImplicitHeatResidualDEVResult:
    lower:tuple
    upper:tuple
    weighted_l1_error:F
    residual:tuple


def certify_implicit_radiative_heat_candidate_dev(temperature,capacity,edges,step,candidate,*,edge_count,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Independent O(n+m) exact residual certificate for any nonnegative rational
    candidate of the implicit insulated nonlinear heat system. The weighted
    l1 error is bounded by the l1 residual via sign-monotonic pair fluxes.
    No solver replay; no claim about how the candidate was obtained.
    """
    n=_nat(len(temperature),1,100000);m=_nat(edge_count,0,1000000);rb=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+(12*n+4*m)*(192+2*((rb+7)//8)))
    T=tuple(_rational(x) for x in _bounded(temperature,n));C=tuple(_rational(x) for x in _bounded(capacity,n));V=tuple(_rational(x) for x in _bounded(candidate,n));h=_rational(step)
    if min(T)<0 or min(V)<0 or min(C)<=0 or h<0:raise ValueError('invalid thermal data')
    def ck(x):return _check(x,rb)
    r=[ck(c*(v-t)) for c,v,t in zip(C,V,T)];V4=[ck(v**4) for v in V]
    for u,v,g,s in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);g=_rational(g);s=_rational(s)
        if u==v or min(g,s)<0:raise ValueError('invalid thermal edge')
        f=ck(h*(g*(V[u]-V[v])+s*(V4[u]-V4[v])));r[u]=ck(r[u]+f);r[v]=ck(r[v]-f)
    e=ck(sum(abs(x) for x in r));a=min(T);b=max(T)
    lo=tuple(max(a,ck(v-e/c)) for c,v in zip(C,V));hi=tuple(min(b,ck(v+e/c)) for c,v in zip(C,V))
    if any(x>y for x,y in zip(lo,hi)):raise ArithmeticError('residual enclosure contradiction')
    return ImplicitHeatResidualDEVResult(lo,hi,e,tuple(r))
