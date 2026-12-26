from dataclasses import replace
from fractions import Fraction as Q
from random import Random
import math
import pytest
from certified_intervals import *
from certified_intervals.stage71_persistent_dev import _identity,_publish
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult
from test_stage71_persistent import run


def test_weighted_hypergraph():
    rng=Random(8001)
    for _ in range(150):
        n=rng.randrange(1,11);E=[(rng.sample(range(n),rng.randrange(min(4,n)+1)),rng.randrange(n),rng.randrange(10)) for _ in range(rng.randrange(30))];S=rng.sample(range(n),rng.randrange(n+1));d=[0 if i in S else None for i in range(n)]
        for i in range(n+1):
            old=d.copy()
            for T,v,c in E:
                if all(d[u] is not None for u in T):
                    x=c+sum(d[u] for u in T)
                    if d[v] is None or x<d[v]:d[v]=x
            if old==d:break
        r=weighted_hypergraph_shortest_dev(n,E,S,edge_count=len(E));assert r.costs==tuple(d) and verify_weighted_hypergraph_shortest_dev(n,E,S,r,edge_count=len(E))
        if r.order:assert not verify_weighted_hypergraph_shortest_dev(n,E,S,replace(r,order=r.order[:-1]),edge_count=len(E))
    E=[([],0,1),([0],1,1),([0,1],2,3),([2],2,0)];assert weighted_hypergraph_shortest_dev(3,E,[],edge_count=4).costs==(1,2,6)
    with pytest.raises(ValueError):weighted_hypergraph_shortest_dev(1,[],[0,0],edge_count=0)
    with pytest.raises(OverflowError):weighted_hypergraph_shortest_dev(1,[([],0,9)],[],edge_count=1,max_cost_bits=3)


def test_multilayer():
    rng=Random(8002)
    for _ in range(100):
        n=rng.randrange(1,7);L=rng.randrange(1,5);N=n*L;E=[(rng.randrange(n),rng.randrange(L),rng.randrange(n),rng.randrange(L),rng.randrange(20)) for _ in range(rng.randrange(60))];d=[None]*N;d[0]=0
        for _ in range(N):
            for u,a,v,b,w in E:
                x=a*n+u;y=b*n+v
                if d[x] is not None and (d[y] is None or d[x]+w<d[y]):d[y]=d[x]+w
        r=multilayer_shortest_dev(n,L,E,[(0,0)],edge_count=len(E));assert r.costs==tuple(d) and verify_multilayer_shortest_dev(n,L,E,[(0,0)],r,edge_count=len(E))


def test_ctmc():
    from decimal import Decimal,localcontext
    rng=Random(8003)
    with localcontext() as ctx:
        ctx.prec=70
        for _ in range(100):
            a=Q(rng.randrange(1,8),3);b=Q(rng.randrange(1,8),5);t=Q(rng.randrange(0,20),7);p=Q(rng.randrange(0,11),10);tol=Q(1,10**14)
            r=ctmc_uniformization_dev([[0,a],[b,0]],[p,1-p],t,tail_tolerance=tol)
            dec=lambda x: Decimal(x.numerator)/Decimal(x.denominator)
            x=dec(b/(a+b))+dec(p-b/(a+b))*(-dec((a+b)*t)).exp()
            for i,z in enumerate((x,1-x)):
                # Decimal is a high-precision diagnostic; t=0 exact rational endpoint.
                assert dec(r.lower[i])-Decimal('1e-68')<=z<=dec(r.upper[i])+Decimal('1e-68')
                assert r.upper[i]-r.lower[i]<=tol
            assert sum(r.lower)<=1<=sum(r.upper) and r.tail_bound<=tol
    assert ctmc_uniformization_dev([[0]],[1],10).lower==(Q(1),)
    with pytest.raises(ValueError):ctmc_uniformization_dev([[0,10],[1,0]],[1,0],10,max_terms=2)
    with pytest.raises(ValueError):ctmc_uniformization_dev([[1]],[1],1)


def dense_heat(t,c,E,h):
    n=len(t);A=[[Q(c[i] if i==j else 0) for j in range(n)]+[Q(c[i]*t[i])] for i in range(n)]
    for u,v,g in E:
        z=h*g;A[u][u]+=z;A[v][v]+=z;A[u][v]-=z;A[v][u]-=z
    for i in range(n):
        x=A[i][i];A[i]=[v/x for v in A[i]]
        for j in range(n):
            if j==i:continue
            x=A[j][i];A[j]=[a-x*b for a,b in zip(A[j],A[i])]
    return tuple(row[-1] for row in A)


def test_graph_heat():
    rng=Random(8004)
    for _ in range(100):
        n=rng.randrange(1,9);t=[Q(rng.randrange(100),3) for _ in range(n)];c=[Q(rng.randrange(1,10),2) for _ in range(n)];h=Q(rng.randrange(100),7);E=[(i,j,Q(rng.randrange(10),5)) for i in range(n) for j in range(i+1,n) if rng.random()<.4]
        r=graph_implicit_heat_dev(t,c,E,h,edge_count=len(E));assert r.temperatures==dense_heat(t,c,E,h) and r.energy_before==r.energy_after and r.iterations<=n
    r=graph_implicit_heat_dev([0,100],[1,1],[(0,1,1)],10**6,edge_count=1);assert r.temperatures==(Q(10**8,2000001),Q(100000100,2000001))
    with pytest.raises(ValueError):graph_implicit_heat_dev([0,1],[0,1],[],1,edge_count=0)


def test_streamed_rup(tmp_path):
    rng=Random(8005)
    for k in range(80):
        n=rng.randrange(1,7);clauses=[tuple(rng.sample(range(1,n+1),rng.randrange(n+1))) for _ in range(rng.randrange(1,20))];clauses=[tuple(x if rng.random()<.5 else -x for x in row) for row in clauses]
        c=CNFDEV(n,clauses,clause_count=len(clauses));d=min(2,n);t=rng.randrange(1<<d);key,w=_identity(c,d);folder=tmp_path/str(k)/key;folder.mkdir(parents=True);p=folder/f'{t:04x}.proof';r=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,256*1024**2));assert r.status in ('SAT','UNSAT');_publish(p,key,t,w,r)
        got=run(1+k%4,lambda comm:verify_streamed_prefix_cdcl_dev(c,folder.parent,depth=d,task=t,comm=comm,block_records=1+k%3));assert all(got)
    c=CNFDEV(1,[(1,)],clause_count=1);key,w=_identity(c,0);folder=tmp_path/'bad'/key;folder.mkdir(parents=True);p=folder/'0000.proof';_publish(p,key,0,w,CDCLDEVResult('UNSAT',None,((0,0),),0));assert not verify_streamed_prefix_cdcl_dev(c,folder.parent,depth=0,task=0,block_records=1)
    p.write_bytes(p.read_bytes()[:-1]);with_error=False
    with pytest.raises(ValueError):verify_streamed_prefix_cdcl_dev(c,folder.parent,depth=0,task=0)


def test_trail_recovery(tmp_path):
    rng=Random(8006);num_checkpoints=0
    for k in range(200):
        n=rng.randrange(3,10);clauses=[tuple(x if rng.random()<.5 else -x for x in rng.sample(range(1,n+1),rng.randrange(2,min(n,4)+1))) for _ in range(rng.randrange(8,35))];c=CNFDEV(n,clauses,clause_count=len(clauses))
        expected=any(all(any((x>0)==bool(a>>(abs(x)-1)&1) for x in cl) for cl in clauses) for a in range(1<<n));cp=None
        for _ in range(300):
            r=resume_trail_cdcl_dev(c,cp,max_transitions=1)
            if r.checkpoint is None:break
            num_checkpoints+=1;cp=r.checkpoint;path=tmp_path/'trail.bin';write_cdcl_trail_checkpoint_dev(c,cp,path);assert read_cdcl_trail_checkpoint_dev(c,path)==cp;cp=read_cdcl_trail_checkpoint_dev(c,path)
        else:pytest.fail('resumable CDCL did not finish')
        assert r.result.status==('SAT' if expected else 'UNSAT') and verify_cdcl_dev(c,r.result)
    assert num_checkpoints>100
    c=CNFDEV(4,[(1,2),(-1,3),(-3,4)],clause_count=3);r=resume_trail_cdcl_dev(c,max_transitions=1);cp=r.checkpoint
    assert cp is not None
    with pytest.raises(ValueError):resume_trail_cdcl_dev(c,replace(cp,trail=cp.trail+cp.trail[:1]))
    p=tmp_path/'trail.bin';write_cdcl_trail_checkpoint_dev(c,cp,p);z=bytearray(p.read_bytes());z[-1]^=1;p.write_bytes(z)
    with pytest.raises(ValueError):read_cdcl_trail_checkpoint_dev(c,p)


def test_async_trail_prefix(tmp_path):
    n=6;clauses=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)];c=CNFDEV(n,clauses,clause_count=len(clauses))
    r=async_trail_prefix_cdcl_dev(c,tmp_path,depth=2,max_dispatches=1,max_transitions=1)
    assert r.status=='LIMIT' and list(tmp_path.rglob('*.trail'))
    r=async_trail_prefix_cdcl_dev(c,tmp_path,depth=2,max_dispatches=1000,max_transitions=1)
    assert r.status=='UNSAT' and r.completed==4 and verify_persistent_prefix_cdcl_dev(c,tmp_path,r)
    assert async_trail_prefix_cdcl_dev(c,tmp_path,depth=2,max_dispatches=1)==r
    c=CNFDEV(4,[(1,2),(-1,3)],clause_count=2);r=async_trail_prefix_cdcl_dev(c,tmp_path,depth=2,max_transitions=1);assert r.status=='SAT' and verify_persistent_prefix_cdcl_dev(c,tmp_path,r)


def test_async_dispatch_transport():
    from queue import Queue
    from threading import Lock
    from concurrent.futures import ThreadPoolExecutor
    from certified_intervals.trail_cdcl_dev import _dispatch_trail_tasks
    for P in (2,3,5):
        for mode in ('unsat','sat','error','limit'):
            boxes=[Queue() for _ in range(P)];lock=Lock();counts={};active=set()
            class Wire:
                def __init__(self,r):self.r=r
                def send(self,x,dest,tag):boxes[dest].put((self.r,tag,x))
                def recv(self,source,tag):
                    r,t,x=boxes[self.r].get(timeout=5);assert t==tag and (source==-1 or r==source);return x
            def work(t):
                with lock:
                    assert t not in active;active.add(t);counts[t]=counts.get(t,0)+1;k=counts[t]
                with lock:active.remove(t)
                if mode=='error' and t==1:raise ValueError('test worker failure')
                if mode=='sat' and t==1:return 'SAT'
                return 'LIMIT' if mode=='limit' or k==1 else 'UNSAT'
            with ThreadPoolExecutor(max_workers=P) as pool:
                out=list(pool.map(lambda r:_dispatch_trail_tasks(Wire(r),r,P,range(8),work,24,-1),range(P)))
            err,count=out[0];assert all(x is None for x in out[1:]) and not active and count<=24
            if mode=='unsat':assert count==16 and set(counts.values())=={2} and err is None
            if mode=='error':assert 'test worker failure' in err
            if mode=='limit':assert count==24 and err is None


def test_real_mpi_async_trails():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI required')
    from mpi4py import MPI
    from tempfile import mkdtemp
    import shutil
    comm=MPI.COMM_WORLD;root=comm.Get_rank()==0;folder=comm.bcast(mkdtemp(prefix='cbi-trail-') if root else None,root=0)
    n=5;clauses=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)];c=CNFDEV(n,clauses,clause_count=len(clauses))
    r=async_trail_prefix_cdcl_dev(c,folder,depth=2,comm=comm,max_transitions=1);assert r.status=='UNSAT' and verify_persistent_prefix_cdcl_dev(c,folder,r,comm=comm)
    comm.Barrier()
    if root:shutil.rmtree(folder)
