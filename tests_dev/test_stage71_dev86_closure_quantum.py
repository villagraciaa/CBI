from dataclasses import replace
from fractions import Fraction as F
from random import Random
from decimal import Decimal,localcontext
import pytest
from certified_intervals import *
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def test_width_closure_certificate():
    rng=Random(8601)
    for _ in range(150):
        n=rng.randrange(1,10);e=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.45];g=GraphCSRDEV(n,e,edge_count=len(e),directed=False)
        k=rng.randrange(n);ref=exact_treewidth_dev(g);z=certify_width_threshold_dev(g,k)
        assert z.status==('YES' if ref.width<=k else 'NO')
        assert verify_width_threshold_dev(g,z)
        if z.status=='YES':assert not verify_width_threshold_dev(g,replace(z,order=z.order[:-1]))
        else:
            assert not verify_width_threshold_dev(g,replace(z,closed_subsets=z.closed_subsets[1:]))
            assert not verify_width_threshold_dev(g,replace(z,closed_subsets=z.closed_subsets+((1<<n)-1,)))
    # A leaf may be legally removed, but remaining triangle cannot fit width one.
    g=GraphCSRDEV(4,[(0,1),(1,2),(2,0),(2,3)],edge_count=4,directed=False)
    z=certify_width_threshold_dev(g,1);assert z.status=='NO' and z.closed_subsets==(0,8)
    assert not verify_width_threshold_dev(g,replace(z,closed_subsets=(0,)))
    assert certify_width_threshold_dev(g,1,max_states=1).status=='LIMIT'
    assert not verify_width_threshold_dev(g,certify_width_threshold_dev(g,1,max_work=1))
    # Dense large lower-bound certificate: min degree alone excludes the first vertex.
    g=GraphCSRDEV(100,((i,j) for i in range(100) for j in range(i+1,100)),edge_count=4950,directed=False)
    z=certify_width_threshold_dev(g,98);assert z.closed_subsets==(0,) and verify_width_threshold_dev(g,z)
    g=GraphCSRDEV(0,[],edge_count=0,directed=False);assert verify_width_threshold_dev(g,certify_width_threshold_dev(g,0))


def test_polynomial_lindblad_analytic():
    zero=[[0,0],[0,0]];exc=[[0,0],[0,1]];L=[[0,1],[0,0]]
    with localcontext() as ctx:
        ctx.prec=80
        for d in (0,1,2,4,8,16):
            for t in (F(0),F(1,4),F(1),F(2)):
                # Controls proportional to j give affine rate; general controls test high-degree conversion.
                rates=[[F(j%3+1,8)] for j in range(d+1)]
                z=polynomial_lindblad_enclosure_dev(exc,[zero]*(d+1),[L],rates,t,dimension=2,degree=d)
                exponent=-t*sum(x[0] for x in rates)/(d+1)
                p=F((Decimal(exponent.numerator)/Decimal(exponent.denominator)).exp())
                assert z.density[1][1].real.lower<=p<=z.density[1][1].real.upper
                assert z.density[0][0].real.lower<=1-p<=z.density[0][0].real.upper
                assert z.truncation_bound<=F(1,10**12)
    with pytest.raises(ValueError,match='nonnegative'):polynomial_lindblad_enclosure_dev(exc,[zero], [L],[[-1]],1,dimension=2,degree=0)
    with pytest.raises(ValueError,match='PSD'):polynomial_lindblad_enclosure_dev([[2,0],[0,-1]],[zero],[],[[]],1,dimension=2,degree=0)
    with pytest.raises(ValueError,match='Hermitian'):polynomial_lindblad_enclosure_dev(exc,[[[0,1],[0,0]]],[],[[]],1,dimension=2,degree=0)
    with pytest.raises(ValueError,match='work'):polynomial_lindblad_enclosure_dev(exc,[zero],[L],[[1]],1,dimension=2,degree=0,max_work=1)


def test_polynomial_lindblad_noncommuting():
    import numpy as np
    from scipy.integrate import solve_ivp
    from math import comb
    rng=Random(8602)
    for case in range(30):
        d=rng.randrange(1,4);t=F(1,2);H=[]
        for _ in range(d+1):
            a,b,c,e=(F(rng.randrange(-2,3),8) for _ in range(4));H.append([[a,(b,c)],[(b,-c),e]])
        L=[[0,1],[0,0]];rates=[[F(rng.randrange(0,5),8)] for _ in H];rho=[[F(1,2),(0,F(1,2))],[(0,F(-1,2)),F(1,2)]]
        z=polynomial_lindblad_enclosure_dev(rho,H,[L],rates,t,dimension=2,degree=d,tolerance=F(1,10**10))
        conv=lambda a:np.array([[complex(float(x[0]),float(x[1])) if isinstance(x,tuple) else complex(float(x)) for x in row] for row in a]);A=np.array([conv(x) for x in H]);B=conv(L);G=B.conj().T@B;R=conv(rho);rr=np.array([float(x[0]) for x in rates])
        def rhs(s,x):
            w=np.array([comb(d,j)*s**j*(1-s)**(d-j) for j in range(d+1)]);h=np.tensordot(w,A,axes=1);x=x.reshape(2,2)
            return (float(t)*(-1j*(h@x-x@h)+(w@rr)*(B@x@B.conj().T-(G@x+x@G)/2))).ravel()
        ref=solve_ivp(rhs,(0,1),R.ravel(),rtol=2e-13,atol=2e-14,method='DOP853').y[:,-1].reshape(2,2)
        for i in range(2):
            for j in range(2):
                v=z.density[i][j];assert float(v.real.lower)-2e-12<=ref[i,j].real<=float(v.real.upper)+2e-12;assert float(v.imag.lower)-2e-12<=ref[i,j].imag<=float(v.imag.upper)+2e-12


def test_cached_owner_proof(tmp_path):
    rng=Random(8603)
    for i in range(36):
        n=rng.randrange(1,6);cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)];rng.shuffle(cs);c=CNFDEV(n,cs,clause_count=len(cs));d=rng.randrange(n+1);t=rng.randrange(1<<d);P=rng.randrange(1,5)
        z=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28));assert z.status=='UNSAT';K=len(z.proof);key=_identity(c,d)[0]
        paths=shard_rup_proof_dev(c,z.proof,tmp_path/str(i),depth=d,task=t,ranks=P,proof_count=K)
        def verify(comm,cache):
            r=comm.Get_rank();return verify_partitioned_cnf_rup_dev(n,len(c.clauses),((j,*c.clauses[j]) for j in range(r,len(c.clauses),P)),paths[r],model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=2,cache_proof=cache)
        assert all(run(P,lambda comm:verify(comm,False))) and all(run(P,lambda comm:verify(comm,True)))
    c=CNFDEV(1,[(1,)],clause_count=1);key=_identity(c,0)[0];p=shard_rup_proof_dev(c,[(0,0)],tmp_path/'false',depth=0,task=0,ranks=1,proof_count=1)[0]
    assert not verify_partitioned_cnf_rup_dev(1,1,[(0,1,0)],p,model_sha256=key,depth=0,task=0,proof_count=1,cache_proof=True)
    with pytest.raises(ValueError,match='workspace'):verify_partitioned_cnf_rup_dev(1,1,[(0,1,0)],p,model_sha256=key,depth=0,task=0,proof_count=1,cache_proof=True,max_workspace_bytes=100)


def test_peer_lemma_exchange():
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    from test_stage71_optimization import _Group
    from certified_intervals.stage71_recovery_dev import _validate_partial
    def run_ring(c,packets,mutate=False):
        P=len(packets);g=_Group(P);queues=[Queue() for _ in packets]
        def work(r):
            comm=g.comm(r)
            def sendrecv(packet,dest,sendtag,source,recvtag):
                if mutate and r==0:packet=packet[:-1]+bytes([packet[-1]^1])
                queues[dest].put(packet);return queues[r].get(timeout=5)
            comm.sendrecv=sendrecv
            return exchange_rup_lemmas_dev(c,packets[r],comm=comm,max_per_rank=8,max_bank=8*P)
        with ThreadPoolExecutor(max_workers=P) as pool:return list(pool.map(work,range(P)))
    rng=Random(8604)
    for case in range(24):
        n=rng.randrange(2,9);c=CNFDEV(n,[(i+1,) for i in range(n)],clause_count=n);P=rng.randrange(1,5)
        # Every packet is a standalone ordered RUP chain (unit implications).
        packets=[tuple((1<<i,0) for i in rng.sample(range(n),rng.randrange(n+1))) for _ in range(P)]
        z=run_ring(c,packets);assert all(x==z[0] for x in z);assert z[0]==tuple(dict.fromkeys(cl for p in packets for cl in p));_validate_partial(c,z[0],32,100000,2**28)
    c=CNFDEV(3,[(1,),(-1,2),(-2,3)],clause_count=3)
    z=run_ring(c,[((2,0),(4,0)),((1,0),)]);assert z[0]==((2,0),(4,0),(1,0));_validate_partial(c,z[0],32,10000,2**28)
    with pytest.raises(ValueError,match='checksum'):run_ring(c,[((1,0),),()],True)
    with pytest.raises(ValueError,match='invalid global'):run_ring(c,[((0,1),),()])


def test_real_mpi_peer_exchange():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;r=c.Get_rank();P=c.Get_size();cnf=CNFDEV(P,[(i+1,) for i in range(P)],clause_count=P)
    assert exchange_rup_lemmas_dev(cnf,[(1<<r,0)],comm=c,max_per_rank=1,max_bank=P)==tuple((1<<i,0) for i in range(P))
