from fractions import Fraction as F
from random import Random
import pytest
from certified_intervals import solve_adaptive_continuum_heat_dev, adaptive_rup_verify_dev
from certified_intervals.stage71_adaptive_heat_dev import _split_rows
from certified_intervals.stage71_heat_residual_dev import _eval
from certified_intervals.combinatorial_dev import CNFDEV
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult,solve_cdcl_dev,verify_cdcl_dev

def test_subdivision_exact():
    rng=Random(95)
    for n in range(17):
        a=tuple((F(rng.randrange(-20,21),7),) for _ in range(n+1));l,r=_split_rows(a)
        for j in range(5):
            x=F(j,4)
            assert _eval(tuple(v[0] for v in l),x)==_eval(tuple(v[0] for v in a),x/2)
            assert _eval(tuple(v[0] for v in r),x)==_eval(tuple(v[0] for v in a),(1+x)/2)

def test_adaptive_heat_manufactured():
    r=solve_adaptive_continuum_heat_dev([[1,2]],[[-1,-5]],[0,0,1],[0,F(1,3),1],1,1,left=[0,1],right=[1,2],time_degree=3,space_degree=4)
    assert r.status=='CERTIFIED' and len(r.segments)==1 and r.error_bound<F(1,10**9)
    assert all(z.lower<=1+x*x<=z.upper for x,z in zip([0,F(1,3),1],r.final_values))
    with pytest.raises(ValueError):solve_adaptive_continuum_heat_dev([[1]],[[0]],[0],[],1,1,left=[0],right=[0],max_work=1)
    with pytest.raises(MemoryError):solve_adaptive_continuum_heat_dev([[1]],[[0]],[0],[],1,1,left=[0],right=[0],max_workspace_bytes=1)

def test_refined_nonpolynomial():
    from mpmath import mp as ctx
    mp=ctx.clone();mp.dps=50
    kw=dict(diffusivity=[[1]],source=[[0]],initial=[0,F(1,2),0],positions=[F(1,2)],duration=F(1,10),length=1,left=[0],right=[0],time_degree=4,space_degree=8,tolerance=F(1,10**18))
    coarse=solve_adaptive_continuum_heat_dev(**kw,max_segments=1)
    fine=solve_adaptive_continuum_heat_dev(**kw,max_segments=4)
    assert fine.attempted_solves==7 and fine.error_bound<=coarse.error_bound
    exact=sum(8/(mp.pi*k)**3*mp.exp(-mp.pi**2*k*k/10)*mp.sin(mp.pi*k/2) for k in range(1,100,2))
    for r in [coarse,fine]:
        z=r.final_values[0];assert mp.mpf(z.lower.numerator)/z.lower.denominator<=exact<=mp.mpf(z.upper.numerator)/z.upper.denominator
    assert fine.status=='LIMIT'

def test_auto_rup_parity():
    rng=Random(950)
    for _ in range(200):
        n=rng.randrange(1,8);cl=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(0,5))) for _ in range(12)];c=CNFDEV(n,cl,clause_count=len(cl));r=solve_cdcl_dev(c)
        assert adaptive_rup_verify_dev(c,r).status=='VERIFIED'
        fake=CDCLDEVResult('UNSAT',None,((0,0),),0)
        assert (adaptive_rup_verify_dev(c,fake).status=='VERIFIED')==verify_cdcl_dev(c,fake)
    n=256;proof=CDCLDEVResult('UNSAT',None,((0,0),),0)
    favorable=[[1]]+[[-i,i+1] for i in range(1,n)]+[[-n]]
    adverse=[[-(n-1),n],[-(n-1),-n]]+[[-i,i+1] for i in range(n-2,0,-1)]+[[1]]
    for clauses,backend in [(favorable,'scan'),(adverse,'indexed')]:
        c=CNFDEV(n,clauses,clause_count=len(clauses));r=adaptive_rup_verify_dev(c,proof);assert r.status=='VERIFIED' and r.backend==backend
        r=adaptive_rup_verify_dev(c,proof,max_clause_visits=5);assert r.status=='LIMIT' and r.clause_visits<=5

def test_variable_time_profile_and_independent_replay():
    from certified_intervals import continuum_heat_residual_dev
    from mpmath import mp as ctx
    mp=ctx.clone();mp.dps=50
    a=((F(1),),(F(2),));f=((F(10),),);bc=((F(0),),(F(1),));u0=(F(0),F(1,2),F(0));T=F(1,10)
    r=solve_adaptive_continuum_heat_dev(a,f,u0,[F(1,2)],T,1,left=[0,1],right=[0,1],time_degree=4,space_degree=8,max_segments=4,tolerance=F(1,10**18),initial_tail_bound=F(1,1000))
    parts=[(a,f,bc)]
    while len(parts)<len(r.segments):
        nxt=[]
        for rec in parts:
            halves=[_split_rows(x) for x in rec];nxt.extend(tuple(x[i] for x in halves) for i in (0,1))
        parts=nxt
    err=F(1,1000);row=u0
    for v,(aa,ff,bb) in zip(r.segments,parts):
        boundary=tuple(x[0] for x in bb)
        cert=continuum_heat_residual_dev(v,aa,ff,row,[],T/len(parts),1,left=boundary,right=boundary)
        err+=cert.error_bound;row=v[-1]
    assert err==r.error_bound
    exact=1+sum(8/(mp.pi*k)**3*mp.exp(-mp.pi**2*k*k*mp.mpf('0.15'))*mp.sin(mp.pi*k/2) for k in range(1,100,2))
    z=r.final_values[0];assert mp.mpf(z.lower.numerator)/z.lower.denominator<=exact<=mp.mpf(z.upper.numerator)/z.upper.denominator
