"""DEV81 bounded sparse finite dynamics and uncertainty. Exact CPU arithmetic;
collective box ownership source path, no real MPI or CUDA certification.
Logical admission estimates exclude Python interpreter and caller-owned inputs.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import isqrt
from .combinatorial_dev import _CAP, _nat, _guard
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .stage71_acceleration_dev import DyadicBoxCountDEVResult
from .stage71_consolidated_dev import _counts, shannon_entropy_counts_dev
from .advanced_quantum_dev import _collective, _same
from .core import Interval


@dataclass(frozen=True, slots=True)
class SparseCTMCDEVResult:
    lower: tuple
    upper: tuple
    mass_deficit: Fraction
    poisson_tail_bound: Fraction
    terms: int
    grid_bits: int


def sparse_ctmc_uniformization_dev(initial, edges, time, *, edge_count,
        grid_bits=64, tolerance=Fraction(1,10**12), max_terms=4096,
        max_rational_bits=16384, max_work=100_000_000, max_workspace_bytes=_CAP):
    """Directed nonnegative rates (u,v,rate), parallel edges add; no self edges.
    Downward dyadic rounding of stochastic transitions and normalized Poisson
    weights. Missing mass bounds all component errors simultaneously.
    No dense matrix; work measured in scalar edge/state visits, not bit operations.
    """
    n=_nat(len(initial),1,1_000_000);m=_nat(edge_count,0,10_000_000)
    b=_nat(grid_bits,8,256);K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536)
    work=_nat(max_work,1);S=1<<b
    _guard(max_workspace_bytes,65536+(12*n+5*m+3*K+32)*(160+2*((rb+7)//8)))
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>rb:raise OverflowError('rational bit limit')
        return x
    def floor(x):return (x.numerator*S)//x.denominator
    p=tuple(_rational(x) for x in _bounded(initial,n));t=_rational(time);tol=_rational(tolerance)
    total=Fraction(0)
    for x in p:
        if x<0:raise ValueError('negative probability')
        total=check(total+x)
    if total!=1 or t<0 or not 0<tol<1:raise ValueError('invalid CTMC probability, time or tolerance')
    rates=[];ex=[Fraction(0)]*n
    for u,v,a in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);a=_rational(a)
        if u==v or a<0:raise ValueError('invalid rate edge')
        if a:rates.append((u,v,a));ex[u]=check(ex[u]+a)
    q=max(ex);lam=check(q*t)
    if not lam:return SparseCTMCDEVResult(p,p,Fraction(0),Fraction(0),1,b)
    # All approximated transition entries are nonnegative lower endpoints.
    diag=[floor(check(1-a/q)) for a in ex]
    E=[(u,v,floor(check(a/q))) for u,v,a in rates]
    del rates,ex
    coeff,eps=_poisson_floor_weights(lam,tol,K,check,floor)
    if len(coeff)*(n+m)>work:raise ValueError('sparse uniformization work cap')
    cur=[floor(x) for x in p];acc=[0]*n
    for k,c in enumerate(coeff):
        for i,x in enumerate(cur):acc[i]+=c*x
        if k+1<len(coeff):
            y=[a*x for a,x in zip(diag,cur)]
            for u,v,a in E:y[v]+=a*cur[u]
            cur=[x>>b for x in y]
    low=[x>>b for x in acc];loss=S-sum(low)
    if loss<0:raise ArithmeticError('lower probability mass exceeds unity')
    if Fraction(loss,S)>tol:raise ValueError('grid precision insufficient for requested tolerance')
    return SparseCTMCDEVResult(tuple(Fraction(x,S) for x in low),tuple(Fraction(min(S,x+loss),S) for x in low),Fraction(loss,S),eps,len(coeff),b)


def _poisson_floor_weights(lam,tol,K,check,floor):
    weights=[Fraction(1)];total=Fraction(1)
    for k in range(K):
        nxt=check(weights[-1]*lam/(k+1));ratio=check(lam/(k+2))
        if ratio<1:
            tail=check(nxt/(1-ratio));den=check(total+tail);eps=check(tail/den)
            if eps<=tol/2:return [floor(check(w/den)) for w in weights],eps
        if k+1>=K:break
        weights.append(nxt);total=check(total+nxt)
    raise ValueError('Poisson tail tolerance not attained')


@dataclass(frozen=True,slots=True)
class DistributedSparseCTMCDEVResult:
    n:int
    rank:int
    size:int
    local_lower:tuple
    local_upper:tuple
    mass_deficit:Fraction
    poisson_tail_bound:Fraction
    terms:int
    grid_bits:int


def distributed_sparse_ctmc_dev(n,local_initial,local_edges,time,*,edge_count,comm=None,
        grid_bits=64,tolerance=Fraction(1,10**12),max_terms=4096,
        max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Cyclic row ownership i%P; edges are local to their source owner.
    No global state vector gathered, exact integer proposal sums at destination
    owner, then one downward rounding. Global edge cap is charged for skew.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        N=_nat(n,1,1_000_000);m=_nat(edge_count,0,10_000_000);b=_nat(grid_bits,8,256)
        K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536);work=_nat(max_work,1)
        t=_rational(time);tol=_rational(tolerance);h=len(range(rank,N,P))
        if t<0 or not 0<tol<1:raise ValueError('invalid CTMC controls')
        if comm is not None and not hasattr(comm,'alltoall'):raise ValueError('alltoall required')
        _guard(max_workspace_bytes,65536+512*P+(12*h+5*m+3*K+32)*(160+2*((rb+7)//8)))
        return N,m,b,K,rb,work,t,tol,h
    N,m,b,K,rb,work,t,tol,h=_collective(comm,admit);_same(comm,(N,m,b,K,rb,work,t,tol,max_workspace_bytes));S=1<<b
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>rb:raise OverflowError('rational bit limit')
        return x
    def floor(x):return (x.numerator*S)//x.denominator
    def ingest():
        p=tuple(_rational(x) for x in _bounded(local_initial,h));total=Fraction(0)
        for x in p:
            if x<0:raise ValueError('negative probability')
            total=check(total+x)
        ex=[Fraction(0)]*h;rates=[];count=0
        for u,v,a in local_edges:
            count+=1
            if count>m:raise ValueError('local edge cap')
            u=_nat(u,0,N-1);v=_nat(v,0,N-1);a=_rational(a)
            if u%P!=rank or u==v or a<0:raise ValueError('invalid owner or rate edge')
            if a:rates.append((u//P,v,a));ex[u//P]=check(ex[u//P]+a)
        return p,ex,rates,(total,max(ex,default=Fraction(0)),count)
    p,ex,rates,meta=_collective(comm,ingest);parts=[meta] if comm is None else comm.allgather(meta)
    total=Fraction(0)
    for part in parts:total=check(total+part[0])
    if total!=1 or sum(part[2] for part in parts)!=m:raise ValueError('global probability or edge count mismatch')
    q=max(part[1] for part in parts);lam=check(q*t)
    if not lam:return DistributedSparseCTMCDEVResult(N,rank,P,p,p,Fraction(0),Fraction(0),1,b)
    def prepare():
        diag=[floor(check(1-a/q)) for a in ex];E=[(u,v,floor(check(a/q))) for u,v,a in rates]
        coeff,eps=_poisson_floor_weights(lam,tol,K,check,floor)
        if len(coeff)*(h+len(rates))>work:raise ValueError('local uniformization work cap')
        # A destination rank can receive up to m contributions even under skew.
        if len(coeff)*(h+m)>work:raise ValueError('uniformization receive work cap')
        return diag,E,coeff,eps
    diag,E,coeff,eps=_collective(comm,prepare);del ex,rates
    cur=[floor(x) for x in p];acc=[0]*h
    for k,c in enumerate(coeff):
        for i,x in enumerate(cur):acc[i]+=c*x
        if k+1==len(coeff):break
        def proposals():
            bins=[{} for _ in range(P)]
            for u,v,a in E:
                x=a*cur[u]
                if x:
                    dst=bins[v%P];j=v//P;dst[j]=dst.get(j,0)+x
            return bins
        send=_collective(comm,proposals);recv=[send[0]] if comm is None else comm.alltoall(send)
        def update():
            y=[a*x for a,x in zip(diag,cur)]
            for block in recv:
                for j,x in block.items():y[_nat(j,0,h-1)]+=_nat(x,0,S*S)
            return [x>>b for x in y]
        cur=_collective(comm,update)
    low=[x>>b for x in acc];z=sum(low);loss=S-(z if comm is None else sum(comm.allgather(z)))
    if loss<0:raise ArithmeticError('lower probability mass exceeds unity')
    if Fraction(loss,S)>tol:raise ValueError('grid precision insufficient for requested tolerance')
    return DistributedSparseCTMCDEVResult(N,rank,P,tuple(Fraction(x,S) for x in low),tuple(Fraction(min(S,x+loss),S) for x in low),Fraction(loss,S),eps,len(coeff),b)


@dataclass(frozen=True,slots=True)
class DynamicConnectivityDEVResult:
    query_times:tuple
    connected:tuple
    interval_records:int


def offline_dynamic_connectivity_dev(n, operations, *, operation_count,
        max_workspace_bytes=_CAP,max_work=100_000_000):
    """Initially empty simple undirected graph. Operations (add/remove/query,u,v).
    Offline edge lifetimes on a segment tree; rollback union by size. Invalid
    duplicate adds and inactive removals are rejected. Self queries allowed.
    """
    n=_nat(n,1,10_000_000);T=_nat(operation_count,0,1_000_000);work=_nat(max_work,1)
    base=1<<max(0,(T-1).bit_length());levels=base.bit_length();bound=2*T*levels
    _guard(max_workspace_bytes,65536+160*n+256*T+128*bound)
    if (bound+T)*max(1,n.bit_length())>work:raise ValueError('dynamic connectivity work cap')
    active={};tree={};queries={};records=0
    def attach(a,b,e):
        nonlocal records
        a+=base;b+=base
        while a<b:
            if a&1:tree.setdefault(a,[]).append(e);records+=1;a+=1
            if b&1:b-=1;tree.setdefault(b,[]).append(e);records+=1
            a//=2;b//=2
    for t,(op,u,v) in enumerate(_bounded(operations,T)):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);e=(min(u,v),max(u,v))
        if op=='query':queries[t]=e;continue
        if u==v:raise ValueError('self edge')
        if op=='add':
            if e in active:raise ValueError('duplicate active edge')
            active[e]=t
        elif op=='remove':
            if e not in active:raise ValueError('inactive edge removal')
            attach(active.pop(e),t,e)
        else:raise ValueError('invalid operation')
    for e,t in active.items():attach(t,T,e)
    parent=list(range(n));size=[1]*n;undo=[];times=[];answers=[]
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    def join(u,v):
        u=root(u);v=root(v)
        if u==v:return
        if size[u]<size[v]:u,v=v,u
        undo.append((u,v));parent[v]=u;size[u]+=size[v]
    def walk(node,l,r):
        if l>=T:return
        mark=len(undo)
        for u,v in tree.get(node,()):join(u,v)
        if r-l==1:
            if l in queries:
                u,v=queries[l];times.append(l);answers.append(root(u)==root(v))
        else:
            mid=(l+r)//2;walk(node*2,l,mid);walk(node*2+1,mid,r)
        while len(undo)>mark:
            u,v=undo.pop();size[u]-=size[v];parent[v]=v
    if T:walk(1,0,base)
    return DynamicConnectivityDEVResult(tuple(times),tuple(answers),records)


def distributed_dyadic_box_count_dev(local_points, levels, *, dimension, comm=None,
        bits=128,max_points=10000,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Disjoint input shards; duplicates may straddle ranks. At each scale,
    unique box keys routed to deterministic owners and deduplicated there.
    Worst-case skew and object exchange charged against global point cap.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        d=_nat(dimension,1,16);b=_nat(bits,1,4096);m=_nat(max_points,1,1_000_000)
        lv=tuple(_nat(x,0,64) for x in _bounded(levels,_nat(len(levels),1,64)))
        if any(x>=y for x,y in zip(lv,lv[1:])):raise ValueError('strictly increasing levels required')
        _guard(max_workspace_bytes,65536+512*P+1024*len(lv)+m*(1024+768*d))
        if m*d*len(lv)>_nat(max_work,1):raise ValueError('box work cap')
        if comm is not None and not hasattr(comm,'alltoall'):raise ValueError('alltoall required')
        return d,b,m,lv
    d,b,m,lv=_collective(comm,admit);_same(comm,(d,b,m,lv,max_workspace_bytes,max_work))
    def ingest():
        a=[]
        for i,row in enumerate(local_points):
            if i>=m:raise ValueError('local point cap')
            a.append(tuple(_rational(x) for x in _bounded(row,d)))
        return a
    a=_collective(comm,ingest);counts=[len(a)] if comm is None else comm.allgather(len(a))
    if not 1<=sum(counts)<=m:raise ValueError('global point cap or empty distribution')
    out=[]
    def owner(key):
        v=0
        for x in key:v=(v*1000003+x)%2305843009213693951
        return v%P
    for s in lv:
        def build():
            bins=[[] for _ in range(P)]
            for key in {tuple((x.numerator<<s)//x.denominator for x in row) for row in a}:bins[owner(key)].append(key)
            return bins
        send=_collective(comm,build);recv=[send[0]] if comm is None else comm.alltoall(send)
        def count():
            keys=set()
            for block in recv:
                for key in block:
                    if owner(key)!=rank:raise ValueError('invalid box owner')
                    keys.add(key)
            return len(keys)
        c=_collective(comm,count);out.append(c if comm is None else sum(comm.allgather(c)))
    slopes=tuple(Interval.point(Fraction(c1,c0),b).log2()/Interval.point(s1-s0,b) for s0,s1,c0,c1 in zip(lv,lv[1:],out,out[1:]))
    return DyadicBoxCountDEVResult(lv,tuple(out),slopes)


@dataclass(frozen=True,slots=True)
class NonlinearHeatDEVResult:
    temperatures:tuple
    energy:Fraction
    maximum_timestep:Fraction|None


def nonlinear_radiative_heat_step_dev(temperature, capacity, edges, step, *,
        edge_count,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Insulated thermal graph with pair flux g(Tu-Tv)+sigma(Tu^4-Tv^4).
    Explicit, not unconditionally stable. sigma includes area/emissivity etc.
    Enforces nonnegative update coefficients by exact frozen secant CFL.
    """
    n=_nat(len(temperature),1,100000);m=_nat(edge_count,0,1000000);bits=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+(12*n+6*m)*(128+2*((bits+7)//8)))
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>bits:raise OverflowError('rational bit cap')
        return x
    T=tuple(_rational(x) for x in _bounded(temperature,n));C=tuple(_rational(x) for x in _bounded(capacity,n));h=_rational(step)
    if h<0 or min(T)<0 or min(C)<=0:raise ValueError('invalid thermal input')
    sums=[Fraction(0)]*n;flux=[Fraction(0)]*n
    for u,v,g,a in _bounded(edges,m):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);g=_rational(g);a=_rational(a)
        if u==v or g<0 or a<0:raise ValueError('invalid thermal edge')
        x,y=T[u],T[v];G=check(g+a*(x+y)*(x*x+y*y));f=check(G*(x-y))
        sums[u]=check(sums[u]+G);sums[v]=check(sums[v]+G);flux[u]=check(flux[u]-f);flux[v]=check(flux[v]+f)
    lim=min((check(c/g) for c,g in zip(C,sums) if g),default=None)
    if lim is not None and h>lim:raise ValueError('nonlinear explicit CFL exceeded')
    U=tuple(check(x+h*f/c) for x,f,c in zip(T,flux,C))
    e0=e1=Fraction(0)
    for c,x,y in zip(C,T,U):e0=check(e0+c*x);e1=check(e1+c*y)
    if e0!=e1 or min(U)<min(T) or max(U)>max(T):raise ArithmeticError('heat invariant violated')
    return NonlinearHeatDEVResult(U,e0,lim)


@dataclass(frozen=True,slots=True)
class EntropyConfidenceDEVResult:
    empirical:Interval
    enclosure:Interval
    confidence:Fraction
    tv_radius:Fraction


def iid_entropy_confidence_dev(counts, *, failure_probability=Fraction(1,20),
        bits=128,max_categories=100000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Distribution-free finite-alphabet iid multinomial entropy interval.
    Fixed known alphabet including zero-count categories. Markov inequality on
    squared L1 empirical error; Fannes-Audenaert continuity. Not a Bayesian CI.
    """
    b=_nat(bits,8,4096);a=_counts(counts,max_categories,max_count_bits,max_workspace_bytes);N=sum(a);m=len(a);delta=_rational(failure_probability)
    if not 0<delta<1:raise ValueError('failure probability must be in (0,1)')
    emp=shannon_entropy_counts_dev(a,bits=b,max_categories=max_categories,max_count_bits=max_count_bits,max_workspace_bytes=max_workspace_bytes)
    if m==1:return EntropyConfidenceDEVResult(emp,emp,1-delta,Fraction(0))
    # E TV^2 <= (m-1)/(4N), by Cauchy-Schwarz and multinomial variances.
    S=1<<b;z=Fraction(m-1,4*N)/delta*S*S
    r=isqrt(z.numerator//z.denominator)
    if r*r*z.denominator<z.numerator:r+=1
    e=min(Fraction(1),Fraction(r,S));cap=Interval.point(m.bit_length()-1,b) if not m&(m-1) else Interval.point(m,b).log2()
    if e>=1-Fraction(1,m):return EntropyConfidenceDEVResult(emp,Interval(0,cap.hi,b),1-delta,e)
    h=Interval.point(0,b)
    for x in (e,1-e):
        if x:h+=Interval.point(x,b)*Interval.point(1/x,b).log2()
    h+=Interval.point(e,b)*Interval.point(m-1,b).log2()
    return EntropyConfidenceDEVResult(emp,Interval(max(0,emp.lo-h.hi),min(cap.hi,emp.hi+h.hi),b),1-delta,e)


@dataclass(frozen=True,slots=True)
class FullStokesSegmentDEVResult:
    stokes:tuple
    truncation_bound:Fraction
    terms:int


def full_stokes_segment_dev(stokes,emissivity,absorption,dichroism,rotation,length,*,
        bits=128,tolerance=Fraction(1,10**12),max_terms=1024,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Constant invariant Stokes segment in supplied transported basis.
    I' = jI - alpha I - d dot P; P' = jP - alpha P - d I + omega cross P.
    omega_z agrees with inherited Q+iU rotation. Exact rational Taylor action
    on the affine augmented vector plus a rigorous norm-tail bound.
    Requires physical input/emissivity cone and alpha >= ||d||; no ray geometry.
    """
    b=_nat(bits,8,4096);K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+128*(128+2*((rb+7)//8))+64*b)
    def check(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>rb:raise OverflowError('rational bit cap')
        return x
    s=tuple(_rational(x) for x in _bounded(stokes,4));j=tuple(_rational(x) for x in _bounded(emissivity,4))
    d=tuple(_rational(x) for x in _bounded(dichroism,3));w=tuple(_rational(x) for x in _bounded(rotation,3));a=_rational(absorption);h=_rational(length);tol=_rational(tolerance)
    if h<0 or a<0 or tol<=0 or a*a<sum(x*x for x in d):raise ValueError('invalid passive transfer coefficients')
    for z in (s,j):
        if z[0]<0 or z[0]**2<sum(x*x for x in z[1:]):raise ValueError('nonphysical Stokes cone')
    A=tuple(tuple(check(h*x) for x in row) for row in ((-a,-d[0],-d[1],-d[2],j[0]),(-d[0],-a,-w[2],w[1],j[1]),(-d[1],w[2],-a,-w[0],j[2]),(-d[2],-w[1],w[0],-a,j[3]),(0,0,0,0,0)))
    norm=max(check(sum(abs(x) for x in row)) for row in A);v=(*s,Fraction(1));out=list(v)
    for k in range(K):
        nxt=tuple(check(sum(x*y for x,y in zip(row,v))/(k+1)) for row in A);r=max(abs(x) for x in nxt)
        ratio=check(norm/(k+2))
        if not r or ratio<1:
            err=check(r/(1-ratio)) if r else Fraction(0)
            if err<=tol:
                return FullStokesSegmentDEVResult(tuple(Interval.bounds(x-err,x+err,b) for x in out[:4]),err,k+1)
        if k+1>=K:break
        v=nxt;out=[check(x+y) for x,y in zip(out,v)]
    raise ValueError('full Stokes Taylor tail tolerance not attained')
