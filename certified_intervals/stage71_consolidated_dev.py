"""Stage 71 campaign increments. Explicit development APIs; no auto promotion.
Single-hot-task recovery, distributed integer subset-sum, interval dot reductions,
and finite information measures. MPI/GPU execution requires separate validation.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import islice, zip_longest
from .core import Interval
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import _nat, _guard
from .paged_graph_dev import _TiledGraphModel, TiledGraphPagedSearchDEV
from .sharded_search_dev import _CAP


class _HotFrontierModel(_TiledGraphModel):
    """One task in memory, never a persistent trusted snapshot.

    Independent startup/final summaries always replay every proof token.
    Only successfully committed same-worker quanta reuse the live frontier.
    """
    _hot = None
    _active = None

    def _marker(self, d, t, seq):
        if not seq or self.path(d,t).exists(): return None
        base=self._taskdir(d,t); prefix=self._prefix(t)
        if (base/(prefix+f'{seq:08d}')).exists(): return None
        try: st=(base/(prefix+f'{seq-1:08d}')).stat()
        except FileNotFoundError: return None
        return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)

    def read(self,d,t):
        hot=self._hot;self._hot=None;self._active=None
        if hot is not None:
            cursor,mark,state=hot
            if cursor[:2]==(d,t) and mark is not None and mark==self._marker(d,t,cursor[2]):
                self._cursor=cursor; self._active=state
                return state
        # Release prior task before allocating another replay frontier.
        del hot
        if 'state' in locals():del state
        state=super().read(d,t);self._active=state
        return state

    def write(self,d,t,records,best,x):
        active=self._active;self._active=None;self._hot=None
        if active is None or active[0] is not records:raise ValueError('missing live frontier')
        before=self._cursor
        super().write(d,t,records,best,x)
        if self._cursor==before or x is not None:return
        # Every nonempty initial subproblem has one node. Each processed node
        # removes one pending entry; each child increments next_id once.
        pending=active[3];nid=len(records)+len(pending)
        marker=self._marker(d,t,self._cursor[2])
        if marker is not None:self._hot=(self._cursor,marker,(records,best,x,pending,nid))

    def summarize(self,d,t):
        self._hot=None;self._active=None
        try:return super().summarize(d,t)
        finally:self._hot=None;self._active=None


class HotFrontierPagedSearchDEV(TiledGraphPagedSearchDEV):
    """Retain one live frontier per worker, with independent disk replay at return.
    No new proof format. A task switch, migration or process restart replays disk.
    Requires inherited exclusive job ownership and immutable model.
    """
    _model_class=_HotFrontierModel
    certified=False


@dataclass(frozen=True,slots=True)
class DistributedSubsetReachDEVResult:
    status: str
    target: int
    reachable: bool|None
    processed: int
    model_digest: str
    verification_certified: bool=False


def _subset_input(values,target,cap,work,size):
    t=_nat(target,0,100_000_000);n=_nat(len(values),0,1_000_000)
    width=(t+size)//size
    # Input replicated, local bitset and at most two outgoing/incoming chunks;
    # object-MPI implementation overhead is not included.
    _guard(cap,8192+80*n+512*size+16*((width+7)//8))
    a=tuple(_nat(x,0,2**63-1) for x in islice(iter(values),n+1))
    if len(a)!=n:raise ValueError('length changed')
    h=sha256();h.update(t.to_bytes(8,'little'));h.update(n.to_bytes(8,'little'))
    for x in a:h.update(x.to_bytes(8,'little'))
    return a,t,width,h.hexdigest(),_nat(work,1)


def _shift_parts(bits,shift,width,rank,size):
    """Shift one old contiguous chunk into at most two destination chunks."""
    q,r=divmod(shift,width);j=rank+q;mask=(1<<width)-1
    out=[0]*size
    if j<size:out[j]=(bits<<r)&mask
    if r and j+1<size:out[j+1]=bits>>(width-r)
    return out


def distributed_subset_reach_dev(values,target,*,comm=None,max_workspace_bytes=_CAP,max_bit_work=100_000_000_000):
    """Coupled exact nonnegative 0/1 subset-sum decision. All ranks input same weights.
    Each rank owns a contiguous sum interval, and exchanges only shifted chunks.
    No witness construction; independent verifier replays exact serial DP.
    """
    size=1 if comm is None else comm.Get_size();rank=0 if comm is None else comm.Get_rank()
    a,t,w,digest,work=_collective(comm,lambda:_subset_input(values,target,max_workspace_bytes,max_bit_work,size))
    _same(comm,(digest,work,max_workspace_bytes))
    if len(a)*(t+1)>work:return DistributedSubsetReachDEVResult('LIMIT',t,None,0,digest)
    local_width=max(0,min(w,t+1-rank*w));mask=(1<<local_width)-1
    bits=int(rank==0)
    for x in a:
        if x==0 or x>t:continue
        out=_shift_parts(bits,x,w,rank,size)
        incoming=out if comm is None else comm.alltoall(out)
        def merge():
            v=bits
            if len(incoming)!=size:raise ValueError('invalid exchange count')
            for z in incoming:
                if type(z) is not int or z<0 or z.bit_length()>w:raise ValueError('invalid bitset chunk')
                v|=z
            return v&mask
        bits=_collective(comm,merge)
    owner,offset=divmod(t,w)
    reach=bool((bits>>offset)&1) if rank==owner else None
    if comm is not None:reach=comm.bcast(reach,root=owner)
    return DistributedSubsetReachDEVResult('REACHABLE_CANDIDATE' if reach else 'UNREACHABLE_CANDIDATE',t,reach,len(a),digest)


def verify_distributed_subset_reach_dev(values,result,*,max_workspace_bytes=_CAP,max_bit_work=100_000_000_000):
    """Independent full exact bitset decision replay; separately admitted memory."""
    if not isinstance(result,DistributedSubsetReachDEVResult) or type(result.reachable) is not bool:return False
    a,t,_,digest,work=_subset_input(values,result.target,max_workspace_bytes,max_bit_work,1)
    if digest!=result.model_digest or result.processed!=len(a) or len(a)*(t+1)>work:return False
    if result.status!=('REACHABLE_CANDIDATE' if result.reachable else 'UNREACHABLE_CANDIDATE'):return False
    mask=(1<<(t+1))-1;r=1
    for x in a:
        if x<=t:r|=(r<<x)&mask
    return bool((r>>t)&1)==result.reachable


def distributed_interval_dot_dev(local_a,local_b,*,bits=128,comm=None,backend='cpu',gpu_device=None,max_terms=1_000_000,max_endpoint_bits=4096,tile=1024,max_workspace_bytes=_CAP):
    """Rank-local disjoint interval vectors; exact CPU products, one final rounding.
    GPU uses inherited integer GEMM per bounded tile and independently recomputes
    exact CPU products; mismatching GPU enclosures fail closed. Result remains DEV.
    Caller supplies correct disjoint ownership; no global vector gather.
    """
    size=1 if comm is None else comm.Get_size()
    def setup():
        b=_nat(bits,1,4096);t=_nat(tile,1,65536);e=_nat(max_endpoint_bits,1,65536);n=_nat(max_terms,1,10_000_000)
        if backend not in ('cpu','gpu') or backend=='gpu' and b>256:raise ValueError('unsupported dot backend/precision')
        _guard(max_workspace_bytes,8192+(size+4)*(256+(2*e+n.bit_length()+7)//8)+(t*(1024+8*((e+7)//8)) if backend=='gpu' else 0))
        return b,t,e,n
    b,t,e,n=_collective(comm,setup);_same(comm,(b,t,e,n,backend,max_workspace_bytes));scale=1<<b
    def local():
        from .linalg import Matrix
        sentinel=object();lo=hi=count=0;aa=[];bb=[];tl=th=0
        def flush():
            if not aa:return
            from .gpu_exact import gpu_interval_gemm_256
            import cupy as cp
            dev=cp.cuda.Device() if gpu_device is None else cp.cuda.Device(_nat(gpu_device,0))
            with dev:g=gpu_interval_gemm_256(Matrix([aa],bits=b),Matrix([[v] for v in bb],bits=b))[0,0]
            if g.lo*scale>tl or g.hi*scale<th:raise ArithmeticError('GPU interval candidate excludes exact endpoint hull')
        for a,c in zip_longest(local_a,local_b,fillvalue=sentinel):
            if a is sentinel or c is sentinel:raise ValueError('vector length mismatch')
            if not isinstance(a,Interval) or not isinstance(c,Interval) or a.bits!=b or c.bits!=b:raise ValueError('common-grid intervals required')
            if any(abs(x).bit_length()>e for x in (a.lo,a.hi,c.lo,c.hi)):raise ValueError('endpoint cap')
            count+=1
            if count>n:raise ValueError('term cap')
            p=(a.lo*c.lo,a.lo*c.hi,a.hi*c.lo,a.hi*c.hi);l=min(p);h=max(p);lo+=l;hi+=h
            if backend=='gpu':
                aa.append(a);bb.append(c);tl+=l;th+=h
                if len(aa)==t:flush();aa.clear();bb.clear();tl=th=0
        if backend=='gpu':flush()
        return lo,hi,count
    v=_collective(comm,local);parts=[v] if comm is None else comm.allgather(v)
    if sum(x[2] for x in parts)>n:raise ValueError('global term cap')
    lo=sum(x[0] for x in parts);hi=sum(x[1] for x in parts)
    return Interval(lo//scale,-((-hi)//scale),b)


def _counts(counts,max_categories,max_count_bits,max_workspace_bytes):
    n=_nat(len(counts),1,_nat(max_categories,1,1_000_000));eb=_nat(max_count_bits,1,65536)
    _guard(max_workspace_bytes,8192+n*(128+(eb+7)//8))
    out=tuple(_nat(v) for v in islice(iter(counts),n+1))
    if len(out)!=n or any(v.bit_length()>eb for v in out) or not sum(out):raise ValueError('invalid count distribution')
    return out


def shannon_entropy_counts_dev(counts,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Finite empirical/model count entropy in bits; no sampling-error claim."""
    b=_nat(bits,1,4096);a=_counts(counts,max_categories,max_count_bits,max_workspace_bytes);N=sum(a)
    # log(N/c) is >=0 and never rounds through zero. Sum exact-rational weights
    # with outward interval arithmetic. 0 log 0 := 0.
    out=Interval.point(0,b)
    for c in a:
        if c:out+=Interval.point(Fraction(c,N),b)*Interval.point(Fraction(N,c),b).log2()
    return Interval(max(0,out.lo),out.hi,b)


def kl_divergence_counts_dev(p_counts,q_counts,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """KL divergence in bits. Positive p outside q support raises ValueError (infinite KL)."""
    b=_nat(bits,1,4096);p=_counts(p_counts,max_categories,max_count_bits,max_workspace_bytes//2);q=_counts(q_counts,max_categories,max_count_bits,max_workspace_bytes//2)
    if len(p)!=len(q):raise ValueError('support length mismatch')
    P,Q=sum(p),sum(q);out=Interval.point(0,b)
    for a,c in zip(p,q):
        if not a:continue
        if not c:raise ValueError('KL is infinite: support mismatch')
        num,den=a*Q,c*P
        # reciprocal for ratios below 1: the log argument is always >=1.
        log=Interval.point(Fraction(max(num,den),min(num,den)),b).log2()
        if num<den:log=-log
        out+=Interval.point(Fraction(a,P),b)*log
    return Interval(max(0,out.lo),out.hi,b)


def mutual_information_counts_dev(joint,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Rectangular joint count table; exact marginalization then interval MI in bits."""
    nr=_nat(len(joint),1,max_categories);nc=_nat(len(joint[0]),1,max_categories)
    _nat(nr*nc,1,max_categories);_guard(max_workspace_bytes,16384+3*(nr*nc+nr+nc)*(128+(max_count_bits+7)//8))
    a=[];xs=[];ys=[0]*nc
    for row in joint:
        if len(row)!=nc:raise ValueError('ragged joint table')
        row=tuple(_nat(v) for v in row)
        if any(v.bit_length()>max_count_bits for v in row):raise ValueError('count cap')
        a.extend(row);xs.append(sum(row))
        for j,c in enumerate(row):ys[j]+=c
    # Marginal counts may grow by log2(number of cells).
    opts=dict(bits=bits,max_categories=max_categories,max_count_bits=max_count_bits+(nr*nc).bit_length(),max_workspace_bytes=max_workspace_bytes//3)
    out=shannon_entropy_counts_dev(xs,**opts)+shannon_entropy_counts_dev(ys,**opts)-shannon_entropy_counts_dev(a,**opts)
    return Interval(max(0,out.lo),out.hi,out.bits)


def renyi2_entropy_counts_dev(counts,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Order-two Renyi entropy in bits, -log2(sum p_i**2)."""
    b=_nat(bits,1,4096);a=_counts(counts,max_categories,max_count_bits,max_workspace_bytes);N=sum(a)
    return Interval.point(Fraction(N*N,sum(c*c for c in a)),b).log2()


def markov_entropy_rate_counts_dev(transitions,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Finite stationary Markov model with integer transition joint weights.
    Exact equal in/out marginals required. Zero-mass states contribute zero.
    Returns H(X_{t+1}|X_t) in bits; no mixing or ergodicity claim.
    """
    b=_nat(bits,1,4096);n=_nat(len(transitions),1,max_categories);_nat(n*n,1,max_categories)
    e=_nat(max_count_bits,1,65536);_guard(max_workspace_bytes,16384+3*(n*n+n)*(128+(e+7)//8))
    a=[];ins=[0]*n;outs=[]
    for row in transitions:
        if len(row)!=n:raise ValueError('square count matrix required')
        row=tuple(_nat(v) for v in row)
        if any(v.bit_length()>e for v in row):raise ValueError('count cap')
        a.append(row);outs.append(sum(row))
        for j,v in enumerate(row):ins[j]+=v
    N=sum(outs)
    if not N or ins!=outs:raise ValueError('positive stationary joint counts required')
    out=Interval.point(0,b)
    for row,s in zip(a,outs):
        for c in row:
            if c:out+=Interval.point(Fraction(c,N),b)*Interval.point(Fraction(s,c),b).log2()
    return Interval(max(0,out.lo),out.hi,b)


def block_entropy_dev(sequence,block_size,*,bits=128,max_symbols=1_000_000,max_categories=100_000,max_workspace_bytes=_CAP):
    """Nonoverlapping complete blocks of nonnegative integer symbols; discard suffix.
    Empirical plug-in entropy per block, not an asymptotic entropy-rate estimate.
    """
    b=_nat(block_size,1,65536);n=_nat(len(sequence),b,max_symbols);k=_nat(max_categories,1,1_000_000)
    # Bounded integer symbols, worst-case dictionary keys and temporary block.
    _guard(max_workspace_bytes,16384+(min(k,n//b)+1)*(128+64*b))
    it=iter(sequence);hist={}
    for _ in range(n//b):
        key=tuple(_nat(x,0,2**63-1) for x in islice(it,b))
        if len(key)!=b:raise ValueError('sequence length changed')
        if key not in hist and len(hist)==k:raise ValueError('category cap')
        hist[key]=hist.get(key,0)+1
    return shannon_entropy_counts_dev(tuple(hist.values()),bits=bits,max_categories=k,max_workspace_bytes=max_workspace_bytes)


def conditional_entropy_counts_dev(joint,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """H(column|row) of a finite joint count table; zero rows contribute zero."""
    b=_nat(bits,1,4096);k=_nat(max_categories,1,1_000_000);e=_nat(max_count_bits,1,65536)
    nr=_nat(len(joint),1,k);nc=_nat(len(joint[0]),1,k);_nat(nr*nc,1,k)
    _guard(max_workspace_bytes,16384+2*(nr*nc+nr)*(128+(e+7)//8))
    rows=[];totals=[]
    for row in joint:
        if len(row)!=nc:raise ValueError('ragged joint table')
        a=tuple(_nat(v) for v in row)
        if any(v.bit_length()>e for v in a):raise ValueError('count cap')
        rows.append(a);totals.append(sum(a))
    N=sum(totals)
    if not N:raise ValueError('empty probability mass')
    out=Interval.point(0,b)
    for a,s in zip(rows,totals):
        for c in a:
            if c:out+=Interval.point(Fraction(c,N),b)*Interval.point(Fraction(s,c),b).log2()
    return Interval(max(0,out.lo),out.hi,b)


def transfer_entropy_counts_dev(joint,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """I(source history; target future | target history), from explicit joint counts.
    Axes: source history, target history, target future. No causal inference claim.
    """
    b=_nat(bits,1,4096);k=_nat(max_categories,1,1_000_000);e=_nat(max_count_bits,1,65536)
    ns=_nat(len(joint),1,k);nh=_nat(len(joint[0]),1,k);nf=_nat(len(joint[0][0]),1,k)
    _nat(ns*nh*nf,1,k);_guard(max_workspace_bytes,32768+8*(ns*nh*nf+nh*nf)*(128+(e+7)//8))
    full=[];marg=[[0]*nf for _ in range(nh)]
    for source in joint:
        if len(source)!=nh:raise ValueError('ragged history axis')
        for h,row in enumerate(source):
            if len(row)!=nf:raise ValueError('ragged future axis')
            a=tuple(_nat(v) for v in row)
            if any(v.bit_length()>e for v in a):raise ValueError('count cap')
            full.append(a)
            for j,v in enumerate(a):marg[h][j]+=v
    opts=dict(bits=b,max_categories=k,max_count_bits=e+ns.bit_length(),max_workspace_bytes=max_workspace_bytes//2)
    out=conditional_entropy_counts_dev(marg,**opts)-conditional_entropy_counts_dev(full,**opts)
    return Interval(max(0,out.lo),out.hi,b)


def lz78_phrase_count_dev(symbols,*,max_symbols=1_000_000,max_phrases=100_000,max_workspace_bytes=_CAP):
    """Streaming LZ78 parsing count (complete phrases, terminal residual flag).
    Dictionary represented by (prefix id, integer symbol); no copied strings.
    A finite parsing statistic, not an exact Kolmogorov complexity estimate.
    """
    n=_nat(max_symbols,1,10_000_000);k=_nat(max_phrases,1,1_000_000)
    _guard(max_workspace_bytes,8192+256*k)
    trie={};state=0
    for i,x in enumerate(symbols):
        if i>=n:raise ValueError('symbol cap')
        key=(state,_nat(x,0,2**63-1));v=trie.get(key)
        if v is None:
            if len(trie)==k:raise ValueError('phrase cap')
            trie[key]=len(trie)+1;state=0
        else:state=v
    return len(trie),bool(state)


@dataclass(frozen=True,slots=True)
class BipartiteMatchingDEVResult:
    status: str
    matching: tuple
    left_cover: tuple
    right_cover: tuple
    verification_certified: bool=False


def _bipartite_input(n_left,n_right,edges,cap):
    nl=_nat(n_left,0,1_000_000);nr=_nat(n_right,0,1_000_000);m=_nat(len(edges),0,10_000_000)
    _guard(cap,16384+512*(nl+nr)+256*m)
    adj=[set() for _ in range(nl)];count=0
    for u,v in islice(iter(edges),m+1):
        u=_nat(u,0,nl-1);v=_nat(v,0,nr-1)
        if v in adj[u]:raise ValueError('duplicate bipartite edge')
        adj[u].add(v);count+=1
    if count!=m:raise ValueError('edge count changed')
    return nl,nr,adj


def bipartite_matching_dev(n_left,n_right,edges,*,max_edge_visits=100_000_000,max_workspace_bytes=_CAP):
    """Exact sparse augmenting paths, with independent equal-size vertex-cover witness.
    CPU only; resource exhaustion returns a feasible matching without optimum claim.
    """
    from collections import deque
    nl,nr,adj=_bipartite_input(n_left,n_right,edges,max_workspace_bytes);budget=_nat(max_edge_visits,1);visits=0
    rows=[tuple(sorted(row)) for row in adj];del adj
    left=[-1]*nl;right=[-1]*nr
    def result(status,lc=(),rc=()):return BipartiteMatchingDEVResult(status,tuple((u,v) for u,v in enumerate(left) if v>=0),tuple(lc),tuple(rc))
    while True:
        # Alternating BFS from every unmatched left vertex.
        seen_l=bytearray(nl);parent=[-1]*nr;q=deque()
        for u,v in enumerate(left):
            if v<0:seen_l[u]=1;q.append(u)
        free=-1
        while q and free<0:
            u=q.popleft()
            for v in rows[u]:
                visits+=1
                if visits>budget:return result('LIMIT')
                if left[u]==v or parent[v]>=0:continue
                parent[v]=u;w=right[v]
                if w<0:free=v;break
                if not seen_l[w]:seen_l[w]=1;q.append(w)
        if free<0:
            # Konig cover (L\Z_L) union Z_R. Every edge is covered.
            return result('OPTIMAL_CANDIDATE',(u for u in range(nl) if not seen_l[u]),(v for v in range(nr) if parent[v]>=0))
        while free>=0:
            u=parent[free];old=left[u];left[u]=free;right[free]=u;free=old


def verify_bipartite_matching_dev(n_left,n_right,edges,result,*,max_workspace_bytes=_CAP):
    """Verify matching feasibility and equal-cardinality cover, not search replay."""
    if not isinstance(result,BipartiteMatchingDEVResult) or result.status!='OPTIMAL_CANDIDATE':return False
    nl,nr,adj=_bipartite_input(n_left,n_right,edges,max_workspace_bytes)
    try:
        lc=set(_nat(u,0,nl-1) for u in result.left_cover);rc=set(_nat(v,0,nr-1) for v in result.right_cover)
        if len(lc)!=len(result.left_cover) or len(rc)!=len(result.right_cover):return False
        used_l=set();used_r=set()
        for u,v in result.matching:
            u=_nat(u,0,nl-1);v=_nat(v,0,nr-1)
            if u in used_l or v in used_r or v not in adj[u]:return False
            used_l.add(u);used_r.add(v)
        return len(used_l)==len(lc)+len(rc) and all(u in lc or v in rc for u,row in enumerate(adj) for v in row)
    except (ValueError,TypeError):return False


def write_graph_exchange_dev(graph,path,*,max_file_bytes=1_000_000_000):
    """Portable canonical zero-based edge list, uint64 vertices/int64 weights, little endian.
    Header magic CBI-GR1, direction, n, logical edge count; SHA-256 trailer.
    Atomic replace of requested path; output file size admitted before writing.
    """
    import os,struct,tempfile
    from pathlib import Path
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
    p=Path(path);m=graph.arc_count if graph.directed else graph.arc_count//2
    header=struct.pack('<8sBQQ',b'CBI-GR1\0',int(graph.directed),graph.n,m)
    _guard(_nat(max_file_bytes,1),len(header)+24*m+32);h=sha256();tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.cbi-graph-',delete=False) as f:
            tmp=f.name;f.write(header);h.update(header);count=0
            for u,v,w in graph.arcs():
                if not graph.directed and u>v:continue
                raw=struct.pack('<QQq',u,v,w);f.write(raw);h.update(raw);count+=1
            if count!=m:raise ArithmeticError('edge count mismatch')
            f.write(h.digest());f.flush();os.fsync(f.fileno())
        os.replace(tmp,p);tmp=None
    finally:
        if tmp is not None:os.unlink(tmp)
    return h.hexdigest()


def read_graph_exchange_dev(path,*,max_file_bytes=1_000_000_000,max_workspace_bytes=_CAP,expected_digest=None):
    """Bounded single-pass edge parser. Verifies canonical order and content SHA-256.
    Graph constructor independently rejects loops, duplicate arcs and invalid IDs.
    """
    import os,struct
    from pathlib import Path
    from .graph_theory_dev import GraphCSRDEV
    with Path(path).open('rb') as f:
        length=os.fstat(f.fileno()).st_size;_guard(_nat(max_file_bytes,1),length)
        header=f.read(25)
        if len(header)!=25:raise ValueError('truncated graph header')
        magic,d,n,m=struct.unpack('<8sBQQ',header)
        if magic!=b'CBI-GR1\0' or d not in (0,1) or length!=25+24*m+32:raise ValueError('invalid graph format/size')
        h=sha256(header)
        def edges():
            prev=None
            for _ in range(m):
                raw=f.read(24)
                if len(raw)!=24:raise ValueError('truncated edge')
                h.update(raw);u,v,w=struct.unpack('<QQq',raw)
                if (not d and u>=v) or (prev is not None and (u,v)<=prev):raise ValueError('noncanonical edge ordering')
                prev=(u,v);yield u,v,w
            trailer=f.read(32)
            if trailer!=h.digest() or f.read(1) or (expected_digest is not None and expected_digest!=h.hexdigest()):raise ValueError('graph checksum mismatch')
        return GraphCSRDEV(n,edges(),edge_count=m,directed=bool(d),max_workspace_bytes=max_workspace_bytes)
