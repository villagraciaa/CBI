"""DEV77 persistent CDCL, layered distributed routing and bounded GPU DP.
DEV only; logical memory estimates exclude interpreter, transport and allocator overhead.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from math import comb
import os,struct
from .combinatorial_dev import CNFDEV,_nat,_guard,_bits,_CAP,verify_sat_assignment_dev
from .advanced_quantum_dev import _collective,_same
from .stage71_acceleration_dev import _prefix_cnf,solve_watched_cdcl_dev
from .stage71_proof_search_dev import CDCLDEVResult,verify_cdcl_dev
from .stage71_optimization_dev import _matrix,_int64,HamiltonianTourDEVResult,KnapsackDEVResult,verify_knapsack_dev

@dataclass(frozen=True,slots=True)
class PersistentPrefixCDCLDEVResult:
    status:str
    assignment:int|None
    depth:int
    model_digest:str
    completed:int


def _identity(cnf,d):
    from .stage71_paged_cnf_dev import _PagedCNF
    if isinstance(cnf,_PagedCNF):return cnf._prefix_identity(d)
    w=max(1,(cnf.n+7)//8);h=sha256(b'CBI-CDCL-PREFIX-1'+struct.pack('<IIQ',cnf.n,d,len(cnf.clauses)))
    for p,q in cnf.clauses:h.update(p.to_bytes(w,'little'));h.update(q.to_bytes(w,'little'))
    return h.hexdigest(),w


def _read_proof(path,key,task,w,n,k):
    # Header = checksum + model identity + task + status + record count.
    maxlen=32+32+4+1+8+max(w,2*w*k)
    with path.open('rb') as f:b=f.read(maxlen+1)
    if len(b)>maxlen or len(b)<77 or sha256(b[32:]).digest()!=b[:32]:raise ValueError('invalid proof checksum/length')
    body=b[32:];tid,kind,count=struct.unpack('<IBQ',body[32:45]);payload=body[45:]
    if body[:32]!=bytes.fromhex(key) or tid!=task:raise ValueError('wrong proof identity')
    if kind==1 and count==0 and len(payload)==w:
        x=int.from_bytes(payload,'little');_nat(x,0,(1<<n)-1)
        return CDCLDEVResult('SAT',x,(),0)
    if kind!=2 or not 1<=count<=k or len(payload)!=2*w*count:raise ValueError('invalid proof record format')
    proof=tuple((int.from_bytes(payload[i:i+w],'little'),int.from_bytes(payload[i+w:i+2*w],'little')) for i in range(0,len(payload),2*w))
    return CDCLDEVResult('UNSAT',None,proof,0)


def _publish(path,key,task,w,r):
    if r.status=='SAT':kind=1;count=0;payload=r.assignment.to_bytes(w,'little')
    elif r.status=='UNSAT':kind=2;count=len(r.proof);payload=b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in r.proof)
    else:raise ValueError('cannot persist incomplete result')
    b=bytes.fromhex(key)+struct.pack('<IBQ',task,kind,count)+payload
    name=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.pending-',delete=False) as f:
            name=f.name;f.write(sha256(b).digest());f.write(b);f.flush();os.fsync(f.fileno())
        os.link(name,path) # immutable publish; never overwrite an existing certificate
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if name is not None:os.unlink(name)


def _prefix_run(cnf,directory,depth,comm,cap,k,visits,verify_visits,solve,backend="cpu",device=None,tile_rows=1024):
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admission():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));kk=_nat(k,1);vv=_nat(visits,1);rv=_nat(verify_visits,1)
        if backend not in ("cpu","gpu"):raise ValueError("invalid prefix backend")
        _nat(tile_rows,1,65536)
        if backend=="gpu":_gpu_proof_admit(cnf,tile_rows,kk,vv,cap)
        _guard(cap,65536+4*cnf.logical_bytes+2048*cnf.n+1024*len(cnf.clauses)+kk*(1024+16*max(1,(cnf.n+7)//8))+256*P)
        key,w=_identity(cnf,d);folder=Path(directory)/key;folder.mkdir(parents=True,exist_ok=True)
        return d,kk,vv,rv,key,w,folder
    d,k,visits,verify_visits,key,w,folder=_collective(comm,admission);_same(comm,(key,d,k,visits,verify_visits,cap,solve,backend,tile_rows))
    def local():
        done=0;witness=None
        for task in range(rank,1<<d,P):
            path=folder/f'{task:04x}.proof';c=_prefix_cnf(cnf,d,task,cap)
            exists=path.exists()
            if exists:r=_read_proof(path,key,task,w,cnf.n,k)
            elif not solve:continue
            else:
                if backend=='cpu':r=solve_watched_cdcl_dev(c,max_clause_visits=visits,max_learned=k,max_workspace_bytes=cap)
                else:
                    tile,_,_=_gpu_proof_admit(c,tile_rows,k,visits,cap)
                    import cupy as cp
                    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
                        r=_gpu_cdcl_engine(c,cp,tile,k,visits)
                if r.status=='LIMIT':continue
            if not verify_cdcl_dev(c,r,max_clause_visits=verify_visits,max_learned=k,max_workspace_bytes=cap):raise ValueError('persistent proof failed replay')
            if not exists:_publish(path,key,task,w,r)
            done+=1
            if r.status=='SAT':witness=r.assignment;break
        return done,witness
    pair=_collective(comm,local);parts=[pair] if comm is None else comm.allgather(pair)
    done=sum(x[0] for x in parts);witness=next((x[1] for x in parts if x[1] is not None),None)
    if witness is not None:
        if not verify_sat_assignment_dev(cnf,witness):raise ValueError('invalid global witness')
        return PersistentPrefixCDCLDEVResult('SAT',witness,d,key,done)
    return PersistentPrefixCDCLDEVResult('UNSAT' if done==1<<d else 'LIMIT',None,d,key,done)


def persistent_prefix_cdcl_dev(cnf,directory,*,depth=2,comm=None,max_clause_visits=10_000_000,max_learned=10000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP,backend="cpu",gpu_device=None,tile_rows=1024):
    """Shared POSIX directory, one campaign at a time, static task ownership.
    Resume completed prefixes across rank counts; incomplete prefixes start over.
    Proofs stay on disk. Only scalar counts and witnesses cross ranks.
    """
    return _prefix_run(cnf,directory,depth,comm,max_workspace_bytes,max_learned,max_clause_visits,max_verify_visits,True,backend,gpu_device,tile_rows)


def verify_persistent_prefix_cdcl_dev(cnf,directory,result,*,comm=None,max_learned=10000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP):
    """Independently replay all UNSAT prefixes. SAT requires only a valid witness."""
    try:
        def admit():
            if not isinstance(result,PersistentPrefixCDCLDEVResult) or not isinstance(cnf,CNFDEV):raise TypeError("invalid prefix result/model")
            d=_nat(result.depth,0,min(12,cnf.n));key,_=_identity(cnf,d)
            if key!=result.model_digest:raise ValueError("invalid model digest")
            return d,key
        d,key=_collective(comm,admit)
        _same(comm,(result,key))
        if result.status=='SAT':
            valid=verify_sat_assignment_dev(cnf,result.assignment)
            return valid if comm is None else all(comm.allgather(valid))
        if result.status!='UNSAT' or result.assignment is not None or result.completed!=1<<d:return False
        replay=_prefix_run(cnf,directory,d,comm,max_workspace_bytes,max_learned,1,max_verify_visits,False)
        return replay.status=='UNSAT' and replay.completed==1<<d
    except (ValueError,TypeError,MemoryError,OSError):return False


def distributed_hamiltonian_tour_dev(cost,*,comm=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Layered Held-Karp; owner=(mask+j*constant)%P, one layer retained.
    Witness paths held per state. Alltoall of local min proposals, allgather
    fallback. Full cost matrix replicated; independent serial verifier retained.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admission():
        a=_matrix(cost,max_workspace_bytes,max_n=22);n=len(a)
        if n<1:raise ValueError('nonempty cost matrix required')
        m=n-1;peak=max((comb(m,k)*k for k in range(1,m+1)),default=1)
        # Worst-case all proposals, local and wire copies (not evenly balanced).
        _guard(max_workspace_bytes,32768+128*n*n+(4*P+8)*peak*(256+48*n)+256*P)
        if (1<<m)*max(1,m*m)>_nat(max_work,1):raise ValueError('tour work admission exceeded')
        return a,n
    a,n=_collective(comm,admission);_same(comm,(a,max_workspace_bytes,max_work))
    if n==1:return HamiltonianTourDEVResult(0,(0,0))
    full=(1<<(n-1))-1
    def owner(mask,j):return (mask*2654435761+j*2246822519)%P
    dp={(1<<(j-1),j):(a[0][j],(j,)) for j in range(1,n) if owner(1<<(j-1),j)==rank}
    for _ in range(1,n-1):
        def propose():
            out=[{} for _ in range(P)]
            for (mask,j),(value,path) in dp.items():
                for v in _bits(full^mask):
                    k=v+1;t=mask|(1<<v);key=(t,k);b=out[owner(t,k)];cand=(value+a[j][k],path+(k,))
                    if key not in b or cand<b[key]:b[key]=cand
            return out
        out=_collective(comm,propose)
        if comm is None:received=out
        elif hasattr(comm,'alltoall'):received=comm.alltoall(out)
        else:received=[x[rank] for x in comm.allgather(out)]
        def merge():
            result={}
            for block in received:
                for key,cand in block.items():
                    if key not in result or cand<result[key]:result[key]=cand
            return result
        dp=_collective(comm,merge)
    best=min(((v+a[j][0],path) for (mask,j),(v,path) in dp.items()),default=None)
    parts=[best] if comm is None else comm.allgather(best);val,path=min(x for x in parts if x is not None)
    return HamiltonianTourDEVResult(val,(0,*path,0))


def _array_knapsack(w,v,C,xp):
    n=len(w);dp=xp.zeros(C+1,dtype=xp.int64);take=xp.zeros((n,C+1),dtype=xp.bool_)
    for i,(wi,vi) in enumerate(zip(w,v)):
        if vi<=0 or wi>C:continue
        candidate=dp[:C+1-wi]+vi;current=dp[wi:];chosen=candidate>current
        take[i,wi:]=chosen;dp[wi:]=xp.where(chosen,candidate,current)
    result=int(dp[C].item());j=C;ids=[]
    for i in range(n-1,-1,-1):
        if bool(take[i,j].item()):ids.append(i);j-=w[i]
    return KnapsackDEVResult(result,tuple(reversed(ids)))


def gpu_knapsack_dev(weights,values,capacity,*,device=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Explicit CuPy signed-int64 DP with decision rows and exact CPU replay.
    No CPU fallback. GPU candidate not independently GPU-certified.
    """
    n=_nat(len(weights),0,4096);C=_nat(capacity,0,100_000_000)
    if len(values)!=n:raise ValueError('length mismatch')
    w=tuple(_nat(x,0,2**63-1) for x in weights);v=tuple(_int64(x) for x in values)
    if len(w)!=n or len(v)!=n:raise ValueError('length changed')
    if sum(max(0,x) for x in v)>2**63-1:raise OverflowError('GPU DP int64 bound exceeded')
    if n*(C+1)>_nat(max_work,1):raise ValueError('knapsack work admission exceeded')
    _guard(max_workspace_bytes,65536+256*n+(C+1)*(n+64))
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        r=_array_knapsack(w,v,C,cp)
    if not verify_knapsack_dev(w,v,C,r,max_workspace_bytes=max_workspace_bytes,max_work=max_work):raise ArithmeticError('GPU candidate failed independent CPU verification')
    return r


def parameterized_vertex_cover_dev(graph,k,*,max_nodes=1_000_000,max_workspace_bytes=_CAP):
    """Exact decision search parameterized by k; None means no cover of size k.
    Exhaustion raises. Degree>remaining budget forces a vertex; maximal matching
    provides a lower bound. Explicit DFS stack, no recursive Python calls.
    """
    from .combinatorial_dev import _adj
    n=graph.n;k=_nat(k,0,n);limit=_nat(max_nodes,1)
    adj=_adj(graph,False,max_workspace_bytes,extra=(k+1)*(256+4*((n+7)//8)))
    # Self-loops require inclusion. _adj preserves them if present.
    chosen=sum(1<<i for i,a in enumerate(adj) if a>>i&1)
    stack=[(((1<<n)-1)^chosen,chosen,k-chosen.bit_count())];nodes=0
    while stack:
        rem,cover,left=stack.pop();nodes+=1
        if nodes>limit:raise RuntimeError('vertex cover node limit')
        if left<0:continue
        while rem:
            forced=next((v for v in _bits(rem) if (adj[v]&rem).bit_count()>left),None)
            if forced is None:break
            bit=1<<forced;rem^=bit;cover|=bit;left-=1
            if left<0:break
        if left<0:continue
        # Greedy matching on residual vertices; disjoint edges each need one cover vertex.
        free=rem;lb=0;edge=None
        while free:
            b=free&-free;free^=b;u=b.bit_length()-1;nb=adj[u]&free
            if nb:
                c=nb&-nb;free^=c;lb+=1
                if edge is None:edge=(b,c)
                if lb>left:break
        if lb>left:continue
        if edge is None:return tuple(_bits(cover))
        b,c=edge;stack.append((rem^c,cover|c,left-1));stack.append((rem^b,cover|b,left-1))
    return None


def verify_parameterized_vertex_cover_dev(graph,k,cover,*,max_nodes=1_000_000,max_workspace_bytes=_CAP):
    """Witness check; for a negative claim replay plain edge branching (no reductions)."""
    from .combinatorial_dev import _adj
    try:
        n=graph.n;k=_nat(k,0,n);limit=_nat(max_nodes,1);a=_adj(graph,False,max_workspace_bytes,extra=(k+1)*(256+4*((n+7)//8)))
        full=(1<<n)-1
        if cover is not None:
            ids=tuple(_nat(i,0,n-1) for i in cover)
            if len(set(ids))!=len(ids) or len(ids)>k:return False
            rem=full^sum(1<<i for i in ids)
            return all(not (a[i]&rem) for i in _bits(rem))
        stack=[(full,k)];nodes=0
        while stack:
            rem,left=stack.pop();nodes+=1
            if nodes>limit:return False
            edge=next(((1<<i,(a[i]&rem)&-(a[i]&rem)) for i in _bits(rem) if a[i]&rem),None)
            if edge is None:return False
            if left:
                b,c=edge;stack.append((rem^b,left-1))
                if b!=c:stack.append((rem^c,left-1))
        return True
    except (ValueError,TypeError,MemoryError,AttributeError):return False


def _array_tour(a,xp,tile):
    """Fixed-width DP with vectorized state tiles. xp NumPy for tests, CuPy for GPU."""
    from itertools import combinations,islice
    n=len(a);m=n-1;N=1<<m;inf=1<<62
    if n==1:return HamiltonianTourDEVResult(0,(0,0))
    dp=xp.full((N,m),inf,dtype=xp.int64);parent=xp.full((N,m),-1,dtype=xp.int8)
    cost=xp.asarray(a,dtype=xp.int64);cols=xp.arange(m,dtype=xp.int64);powers=1<<cols
    for j in range(m):dp[1<<j,j]=cost[0,j+1]
    for size in range(2,m+1):
        for j in range(m):
            other=[1<<i for i in range(m) if i!=j];it=combinations(other,size-1)
            while True:
                masks=[sum(c) for c in islice(it,tile)]
                if not masks:break
                prev=xp.asarray(masks,dtype=xp.int64);v=dp[prev[:,None],cols[None,:]]+cost[1:,j+1]
                v=xp.where((prev[:,None]&powers[None,:])!=0,v,inf)
                arg=xp.argmin(v,axis=1);rows=xp.arange(len(masks));target=prev|(1<<j)
                dp[target,j]=v[rows,arg];parent[target,j]=arg
    total=dp[N-1,:]+cost[1:,0];j=int(xp.argmin(total).item());value=int(total[j].item());mask=N-1;path=[]
    while mask:
        path.append(j+1);k=int(parent[mask,j].item());mask^=1<<j;j=k
    return HamiltonianTourDEVResult(value,(0,*reversed(path),0))


def gpu_hamiltonian_tour_dev(cost,*,device=None,tile_states=1024,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Explicit CuPy exact int64 Held-Karp. Dense bounded table and tiled transitions;
    independent CPU optimum replay, no CPU fallback or certified GPU performance.
    """
    from .stage71_optimization_dev import verify_hamiltonian_tour_dev
    a=_matrix(cost,max_workspace_bytes,max_n=22);n=len(a);tile=_nat(tile_states,1,65536)
    if n<1:raise ValueError('nonempty cost matrix required')
    if n*max(abs(x) for row in a for x in row)>=1<<60:raise OverflowError('GPU tour int64 bound exceeded')
    m=n-1;N=1<<m
    if N*max(1,m*m)>_nat(max_work,1):raise ValueError('tour work admission exceeded')
    _guard(max_workspace_bytes,65536+128*n*n+16*N*m+min(N,tile)*(256+96*m))
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        r=_array_tour(a,cp,tile)
    if not verify_hamiltonian_tour_dev(a,r,max_workspace_bytes=max_workspace_bytes,max_work=max_work):raise ArithmeticError('GPU tour failed independent CPU verification')
    return r


def _scan_array(db,t,f,n,xp,tile,tick):
    """GPU/NumPy tile scan. Return first conflict or one unit. All proposals are
    subsequently checked on exact host masks; untrusted misses cannot certify UNSAT.
    """
    import numpy as np
    L=max(1,(n+63)//64);w=8*L
    def mask(x):return xp.asarray(np.frombuffer(x.to_bytes(w,'little'),dtype='<u8'))
    T,F=mask(t),mask(f)
    for start in range(0,len(db),tile):
        rows=db[start:start+tile];tick(len(rows))
        packed=b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in rows)
        data=xp.asarray(np.frombuffer(packed,dtype='<u8').reshape(-1,2,L));p,q=data[:,0,:],data[:,1,:]
        live=~xp.any((p&q)|(p&T)|(q&F),axis=1)
        free=(p|q)&~(T|F);nz=free!=0;count=xp.sum(nz,axis=1)
        conflict=live&(count==0);unit=live&(count==1)&xp.all((free&(free-xp.uint64(1)))==0,axis=1)
        valid=conflict|unit
        if bool(xp.any(valid).item()):
            i=int(xp.argmax(valid).item())+start;pp,qq=db[i];x=(pp|qq)&~(t|f)
            if pp&qq or pp&t or qq&f or (x and x&(x-1)):raise ArithmeticError('invalid GPU propagation proposal')
            return i,x,bool(pp&x)
    return None


def _gpu_cdcl_engine(cnf,xp,tile,k,limit):
    """First-UIP host conflict analysis, exact checked array propagation proposals."""
    from .stage71_proof_search_dev import _Limit
    n=cnf.n;db=list(cnf.clauses);proof=[];trail=[];levels=[0]*n;reason=[None]*n;t=f=level=visits=0;full=(1<<n)-1
    def tick(v):
        nonlocal visits
        visits+=v
        if visits>limit:raise _Limit
    def assign(bit,positive,why):
        nonlocal t,f
        j=bit.bit_length()-1;levels[j]=level;reason[j]=why;trail.append(bit)
        if positive:t|=bit
        else:f|=bit
    def learn(cl):
        if len(proof)>=k:raise _Limit
        proof.append(cl);db.append(cl)
    try:
        while True:
            prop=_scan_array(db,t,f,n,xp,tile,tick)
            if prop is not None:
                ci,x,pos=prop
                if x:assign(x,pos,ci);continue
                if level==0:learn((0,0));return CDCLDEVResult('UNSAT',None,tuple(proof),visits)
                p,q=db[ci];current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                for bit in reversed(trail):
                    if not current&(current-1):break
                    if not current&bit:continue
                    ci=reason[bit.bit_length()-1];tick(1)
                    if ci is None:raise ArithmeticError('invalid implication graph')
                    a,b=db[ci];p=(p|a)&~bit;q=(q|b)&~bit
                    if p&q:raise ArithmeticError('tautological resolvent')
                    current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                if not current:raise ArithmeticError('missing asserting literal')
                target=max((levels[j] for j in _bits((p|q)&~current)),default=0)
                learn((p,q))
                while trail and levels[trail[-1].bit_length()-1]>target:
                    bit=trail.pop();j=bit.bit_length()-1;t&=~bit;f&=~bit;levels[j]=0;reason[j]=None
                level=target;continue
            free=full&~(t|f)
            if not free:return CDCLDEVResult('SAT',t,tuple(proof),visits)
            level+=1;assign(free&-free,True,None)
    except _Limit:return CDCLDEVResult('LIMIT',None,tuple(proof),visits)


def _gpu_proof_admit(cnf,tile,k,limit,cap):
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    tile=_nat(tile,1,65536);k=_nat(k,1);limit=_nat(limit,1);L=max(1,(cnf.n+63)//64)
    _guard(cap,65536+cnf.logical_bytes+1024*cnf.n+k*(768+32*L)+tile*(256+128*L))
    return tile,k,limit


def solve_gpu_cdcl_dev(cnf,*,device=None,tile_rows=1024,max_learned=10000,max_clause_visits=10_000_000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP):
    """Explicit GPU tiled propagation, host first-UIP analysis and CPU proof replay.
    This is a correctness-oriented development path, not a watched-literal GPU kernel.
    """
    tile,k,limit=_gpu_proof_admit(cnf,tile_rows,max_learned,max_clause_visits,max_workspace_bytes)
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        r=_gpu_cdcl_engine(cnf,cp,tile,k,limit)
    if r.status!='LIMIT' and not verify_cdcl_dev(cnf,r,max_learned=k,max_clause_visits=max_verify_visits,max_workspace_bytes=max_workspace_bytes):raise ArithmeticError('GPU CDCL result failed independent CPU replay')
    return r


def _array_verify_rup(cnf,result,xp,tile,k,limit):
    from .stage71_proof_search_dev import _Limit
    if not isinstance(result,CDCLDEVResult):return False
    if result.status=='SAT':return verify_sat_assignment_dev(cnf,result.assignment)
    if result.status!='UNSAT' or result.assignment is not None or not 1<=len(result.proof)<=k:return False
    db=list(cnf.clauses);visits=0;mask=(1<<cnf.n)-1
    def tick(v):
        nonlocal visits
        visits+=v
        if visits>limit:raise _Limit
    try:
        for i,(p,q) in enumerate(result.proof):
            p,q=_nat(p,0,mask),_nat(q,0,mask)
            if p&q or (not(p|q) and i!=len(result.proof)-1):return False
            t,f=q,p
            while True:
                prop=_scan_array(db,t,f,cnf.n,xp,tile,tick)
                if prop is None:return False
                _,x,pos=prop
                if not x:break
                if pos:t|=x
                else:f|=x
            db.append((p,q))
        return db[-1]==(0,0)
    except (TypeError,ValueError,_Limit):return False


def verify_gpu_cdcl_dev(cnf,result,*,device=None,tile_rows=1024,max_learned=10000,max_clause_visits=100_000_000,max_workspace_bytes=_CAP):
    """Independent RUP replay using GPU propagation proposals and exact host checks.
    Device unavailable raises; no silent fallback. Not GPU-runtime-certified.
    """
    tile,k,limit=_gpu_proof_admit(cnf,tile_rows,max_learned,max_clause_visits,max_workspace_bytes)
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        return _array_verify_rup(cnf,result,cp,tile,k,limit)
