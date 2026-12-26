"""DEV78 bounded learned-clause recovery and exact block-decomposed treewidth.
Logical admission, not allocator/RSS certification. Shared exclusive POSIX campaign.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os,struct
from .combinatorial_dev import CNFDEV,_nat,_guard,_bits,_CAP,verify_sat_assignment_dev
from .stage71_proof_search_dev import CDCLDEVResult,_rup,_Limit,verify_cdcl_dev
from .stage71_acceleration_dev import _prefix_cnf,solve_watched_cdcl_dev,_torso_degree,TreewidthDEVResult,verify_exact_treewidth_dev
from .stage71_persistent_dev import _identity,_publish,_read_proof,_prefix_run,PersistentPrefixCDCLDEVResult
from .advanced_quantum_dev import _collective,_same
from .graph_theory_dev import GraphCSRDEV
from .stage71_paged_cnf_dev import _new_clause_db


def _validate_partial(cnf,proof,k,visits,cap):
    _guard(cap,cnf.logical_bytes+16384+512*cnf.n+k*(512+8*((cnf.n+7)//8)))
    _nat(len(proof),0,k);mask=(1<<cnf.n)-1;db=_new_clause_db(cnf);used=0
    def tick():
        nonlocal used
        used+=1
        if used>visits:raise _Limit
    try:
        for p,q in proof:
            p=_nat(p,0,mask);q=_nat(q,0,mask)
            if p&q or not p|q or not _rup(db,(p,q),cnf.n,tick):raise ValueError('invalid partial RUP proof')
            db.append((p,q))
    except _Limit as exc:raise ValueError('partial proof replay budget exhausted') from exc


def _read_partial(path,key,task,w,k):
    cap=76+2*w*k
    with path.open('rb') as f:b=f.read(cap+1)
    if not 76<=len(b)<=cap or sha256(b[32:]).digest()!=b[:32]:raise ValueError('partial checksum or size')
    body=b[32:];tid,count=struct.unpack('<IQ',body[32:44]);p=body[44:]
    if body[:32]!=bytes.fromhex(key) or tid!=task or count>k or len(p)!=2*w*count:raise ValueError('partial identity or geometry')
    return tuple((int.from_bytes(p[i:i+w],'little'),int.from_bytes(p[i+w:i+2*w],'little')) for i in range(0,len(p),2*w))


def _write_partial(path,key,task,w,proof):
    body=bytes.fromhex(key)+struct.pack('<IQ',task,len(proof))+b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in proof)
    tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.partial-',delete=False) as f:
            tmp=f.name;f.write(sha256(body).digest());f.write(body);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path);tmp=None
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if tmp is not None:os.unlink(tmp)


def resumable_prefix_cdcl_dev(cnf,directory,*,depth=2,comm=None,rounds=1,max_clause_visits=10_000_000,max_learned=10000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP,shared_proof=(),schedule="static",share_limit=0):
    """Resume from verified learned clauses, not a trusted decision trail.
    Each task has a bounded quantum; at LIMIT commit its checked RUP prefix.
    Optional globally RUP-validated lemma bank, no simultaneous campaigns. CPU source.
    Completed proof format compatible with DEV77. No progress is a valid LIMIT.
    Epoch schedule redistributes unfinished tasks and can share a checked bounded
    lemma bank between rounds. Synchronous only; no asynchronous work stealing.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size();cap=max_workspace_bytes
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));k=_nat(max_learned,1,100000);r=_nat(rounds,1,10000);v=_nat(max_clause_visits,1);rv=_nat(max_verify_visits,1)
        w=max(1,(cnf.n+7)//8);_guard(cap,65536+8*cnf.logical_bytes+4096*cnf.n+k*(4096+64*w)+512*P)
        key,w=_identity(cnf,d);folder=Path(directory)/key;folder.mkdir(parents=True,exist_ok=True)
        from itertools import islice
        if schedule not in ('static','epochs'):raise ValueError('invalid schedule')
        sh=_nat(share_limit,0,min(4096,k))
        if schedule=='static' and sh:raise ValueError('automatic lemma sharing requires epochs')
        bank=tuple(islice(iter(shared_proof),k+1));_validate_partial(cnf,bank,k,rv,cap)
        sig=sha256(b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in bank)).hexdigest()
        return d,k,r,v,rv,key,w,folder,bank,sig,sh
    d,k,r,v,rv,key,w,folder,bank,sig,sh=_collective(comm,admit);_same(comm,(d,k,r,v,rv,key,cap,sig,schedule,sh))
    def local(tasks,quanta,bank):
        done=0;witness=None
        for task in tasks:
            c=_prefix_cnf(cnf,d,task,cap);final=folder/f'{task:04x}.proof';partial=folder/f'{task:04x}.partial'
            exists=final.exists()
            if exists:out=_read_proof(final,key,task,w,cnf.n,k)
            else:
                proof=_read_partial(partial,key,task,w,k) if partial.exists() else ()
                _validate_partial(c,proof,k,rv,cap)
                # A global RUP chain is also valid under this prefix. Retain its
                # dependencies in the local proof, and never exceed the cap.
                seen=set(proof);extra=[]
                for cl in bank:
                    if cl in seen:continue
                    if len(proof)+len(extra)>=k:break
                    extra.append(cl);seen.add(cl)
                if extra:
                    proof+=tuple(extra);_validate_partial(c,proof,k,rv,cap);_write_partial(partial,key,task,w,proof)
                out=CDCLDEVResult('LIMIT',None,proof,0)
                for _ in range(quanta):
                    if len(proof)==k:break
                    if proof:
                        def clauses():
                            for p,q in (*c.clauses,*proof):yield tuple(j+1 for j in _bits(p))+tuple(-j-1 for j in _bits(q))
                        aug=CNFDEV(c.n,clauses(),clause_count=len(c.clauses)+len(proof),max_literals=2*c.n*(len(c.clauses)+len(proof)),max_workspace_bytes=cap)
                    else:aug=c
                    trial=solve_watched_cdcl_dev(aug,max_clause_visits=v,max_learned=k-len(proof),max_workspace_bytes=cap)
                    new=proof+trial.proof;out=CDCLDEVResult(trial.status,trial.assignment,new,trial.clause_visits)
                    if out.status!='LIMIT':break
                    if len(new)==len(proof):break
                    _validate_partial(c,new,k,rv,cap);_write_partial(partial,key,task,w,new);proof=new
                if out.status=='LIMIT':continue
            if not verify_cdcl_dev(c,out,max_clause_visits=rv,max_learned=k,max_workspace_bytes=cap):raise ValueError('final proof failed independent replay')
            if not exists:_publish(final,key,task,w,out)
            done+=1
            if out.status=='SAT':witness=out.assignment;break
        return done,witness
    if schedule=='epochs':
        # Collective epoch boundary: root reassigns only unfinished tasks.
        # Rotate owners, allowing completed ranks to accept different prefixes.
        # No concurrent ownership, no asynchronous MPI progress assumptions.
        for epoch in range(r):
            pending=_collective(comm,lambda:tuple(t for t in range(1<<d) if not (folder/f'{t:04x}.proof').exists()) if rank==0 else None)
            pending=pending if comm is None else comm.allgather(pending)[0]
            if not pending:break
            assigned=pending[(rank-epoch)%P::P]
            pair=_collective(comm,lambda:local(assigned,1,bank));parts=[pair] if comm is None else comm.allgather(pair)
            if any(p[1] is not None for p in parts):break
            if sh and epoch+1<r:
                nextbank=_collective(comm,lambda:collect_prefix_lemmas_dev(cnf,directory,depth=d,max_lemmas=sh,max_learned=k,max_verify_visits=rv,max_workspace_bytes=cap) if rank==0 else None)
                nextbank=nextbank if comm is None else comm.allgather(nextbank)[0]
                _collective(comm,lambda:_validate_partial(cnf,nextbank,k,rv,cap));bank=nextbank
        return _prefix_run(cnf,directory,d,comm,cap,k,1,rv,False)
    pair=_collective(comm,lambda:local(range(rank,1<<d,P),r,bank));parts=[pair] if comm is None else comm.allgather(pair)
    done=sum(p[0] for p in parts);witness=next((p[1] for p in parts if p[1] is not None),None)
    if witness is not None and not verify_sat_assignment_dev(cnf,witness):raise ValueError('invalid global witness')
    return PersistentPrefixCDCLDEVResult('SAT' if witness is not None else 'UNSAT' if done==1<<d else 'LIMIT',witness,d,key,done)


def _blocks(g,cap,work):
    """Iterative Tarjan edge-stack blocks, leaf first, with DFS attachment root.
    Singleton root entries terminate components. Each non-root eliminated once.
    """
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected CSR required')
    n=_nat(g.n,0,1_000_000);a=len(g.indices);_guard(cap,32768+512*n+256*a)
    if n+a>work:raise ValueError('decomposition work admission')
    seen=[-1]*n;low=[0]*n;parent=[-1]*n;edges=[];clock=0
    for root in range(n):
        if seen[root]>=0:continue
        seen[root]=low[root]=clock;clock+=1;stack=[(root,int(g.indptr[root]))]
        while stack:
            u,i=stack[-1]
            if i<int(g.indptr[u+1]):
                v=int(g.indices[i]);stack[-1]=(u,i+1)
                if seen[v]<0:
                    parent[v]=u;seen[v]=low[v]=clock;clock+=1;edges.append((u,v));stack.append((v,int(g.indptr[v])))
                elif v!=parent[u] and seen[v]<seen[u]:low[u]=min(low[u],seen[v]);edges.append((u,v))
            else:
                stack.pop();p=parent[u]
                if p>=0:
                    low[p]=min(low[p],low[u])
                    if low[u]>=seen[p]:
                        block=[];vertices=set()
                        while True:
                            e=edges.pop();block.append(e);vertices.update(e)
                            if e==(p,u):break
                        yield p,tuple(sorted(vertices)),tuple(block)
                else:
                    if edges:raise RuntimeError('unclosed edge stack')
                    yield root,(root,),()


def _local_graph(vertices,edges,cap):
    idx={v:i for i,v in enumerate(vertices)}
    return GraphCSRDEV(len(vertices),((idx[u],idx[v]) for u,v in edges),edge_count=len(edges),directed=False,max_workspace_bytes=cap),idx


def _pinned_order(g,root):
    n=g.n;N=1<<n;full=N-1;target=full^(1<<root)
    a=[sum(1<<int(j) for j in g.indices[g.indptr[i]:g.indptr[i+1]]) for i in range(n)]
    dp=bytearray([n])*N;parent=bytearray(N);dp[0]=0
    for S in range(N):
        if S&~target:continue
        for v in _bits(target^S):
            T=S|(1<<v);w=max(dp[S],_torso_degree(a,S,v))
            if w<dp[T]:dp[T]=w;parent[T]=v
    o=[];S=target
    while S:v=parent[S];o.append(v);S^=1<<v
    return TreewidthDEVResult(dp[target],tuple(reversed(o))+(root,))


def decomposed_treewidth_dev(graph,*,max_block_vertices=22,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact treewidth by biconnected-block decomposition and local subset DP.
    Exponential only in largest block, not total graph size. Not general FPT.
    """
    cap=_nat(max_workspace_bytes,1);work=_nat(max_work,1);bmax=_nat(max_block_vertices,1,22)
    if not isinstance(graph,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
    base=32768+512*graph.n+256*len(graph.indices);_guard(cap,base);left=cap-base;used=graph.n+len(graph.indices);width=0;order=[]
    for root,verts,edges in _blocks(graph,cap,work):
        n=len(verts)
        if n==1:order.append(root);continue
        if n>bmax:raise ValueError('biconnected block exceeds exact DP limit')
        used+=(1<<n)*n*n
        if used>work:raise ValueError('aggregate treewidth work limit')
        _guard(left,32768+4*(1<<n)+1024*n+640*len(edges))
        g,idx=_local_graph(verts,edges,left);r=_pinned_order(g,idx[root]);width=max(width,r.width);order.extend(verts[i] for i in r.order[:-1])
    if len(order)!=graph.n:raise RuntimeError('incomplete elimination order')
    return TreewidthDEVResult(width,tuple(order))


def verify_decomposed_treewidth_dev(graph,result,*,max_block_vertices=22,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Reconstruct blocks, check each local witness and independent threshold DP.
    Block-cut theorem yields global exact width, including disconnected graphs.
    """
    try:
        if not isinstance(result,TreewidthDEVResult) or not isinstance(graph,GraphCSRDEV):return False
        cap=_nat(max_workspace_bytes,1);work=_nat(max_work,1);bmax=_nat(max_block_vertices,1,22);base=32768+512*graph.n+256*len(graph.indices);_guard(cap,base);left=cap-base
        if len(result.order)!=graph.n or len(set(result.order))!=graph.n:return False
        w=_nat(result.width,0,max(0,graph.n-1));used=graph.n+len(graph.indices);pos=0;largest=0
        for root,verts,edges in _blocks(graph,cap,work):
            n=len(verts)
            if n==1:
                if result.order[pos]!=root:return False
                pos+=1;continue
            if n>bmax:return False
            used+=(1<<n)*n*n
            if used>work:return False
            _guard(left,32768+4*(1<<n)+1024*n+640*len(edges))
            g,idx=_local_graph(verts,edges,left);o=tuple(idx[v] for v in result.order[pos:pos+n-1])+(idx[root],);pos+=n-1
            if len(set(o))!=n:return False
            a=[sum(1<<int(j) for j in g.indices[g.indptr[i]:g.indptr[i+1]]) for i in range(n)];S=0;local=0
            for v in o:local=max(local,_torso_degree(a,S,v));S|=1<<v
            if local>w or not verify_exact_treewidth_dev(g,TreewidthDEVResult(local,o),max_workspace_bytes=left,max_work=work):return False
            largest=max(largest,local)
        return pos==graph.n and largest==w
    except (ValueError,TypeError,KeyError,IndexError,MemoryError):return False


def collect_prefix_lemmas_dev(cnf,directory,*,depth=2,max_lemmas=256,max_tasks=4096,max_learned=10000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP):
    """Bounded, explicit cross-prefix sharing bank. Lift local RUP additions
    C to C OR negated prefix, and independently check global RUP order.
    Complete UNSAT prefixes yield blocking clauses; skip tautological lifts.
    No peer messaging or asynchronous learned sharing. Caller feeds this bank
    into resumable_prefix_cdcl_dev at a synchronization boundary.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    d=_nat(depth,0,min(cnf.n,12));k=_nat(max_learned,1,100000);limit=_nat(max_lemmas,0,k);tasks=_nat(max_tasks,0,4096);rv=_nat(max_verify_visits,1)
    cap=max_workspace_bytes;key,w=_identity(cnf,d);folder=Path(directory)/key;guard=(1<<d)-1
    _guard(cap,65536+8*cnf.logical_bytes+(k+limit)*(2048+32*w));bank=[];seen=set()
    for task in range(min(tasks,1<<d)):
        if len(bank)>=limit:break
        c=_prefix_cnf(cnf,d,task,cap);p=folder/f'{task:04x}.proof';q=folder/f'{task:04x}.partial'
        if p.exists():
            r=_read_proof(p,key,task,w,cnf.n,k)
            if not verify_cdcl_dev(c,r,max_clause_visits=rv,max_learned=k,max_workspace_bytes=cap):raise ValueError('invalid completed prefix proof')
            if r.status!='UNSAT':continue
            proof=r.proof
        elif q.exists():
            proof=_read_partial(q,key,task,w,k);_validate_partial(c,proof,k,rv,cap)
        else:continue
        for a,b in proof:
            x,y=a|(guard^task),b|task
            if x&y or not x|y or (x,y) in seen:continue
            bank.append((x,y));seen.add((x,y))
            if len(bank)>=limit:break
    result=tuple(bank);_validate_partial(cnf,result,k,rv,cap);return result
