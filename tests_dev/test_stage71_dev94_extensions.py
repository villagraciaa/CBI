from fractions import Fraction as F
from random import Random
from itertools import product
import pytest
from certified_intervals.stage71_heat_candidate_dev import solve_continuum_heat_collocation_dev
from certified_intervals.stage71_indexed_rup_dev import indexed_rup_verify_dev
from certified_intervals.combinatorial_dev import CNFDEV
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult,solve_cdcl_dev,verify_cdcl_dev

def test_manufactured_heat_candidates():
    # exact u=s+q^2, a=1+q, f=-1-4q
    r=solve_continuum_heat_collocation_dev([[1,2]],[[-1,-5]],[0,0,1],[0,F(1,3),1],1,1,left=[0,1],right=[1,2],time_degree=3,space_degree=4)
    assert r.status=='CERTIFIED' and r.certificate.error_bound<F(1,10**9)
    assert all(z.lower<=1+x*x<=z.upper for x,z in zip([0,F(1,3),1],r.certificate.final_values))
    r=solve_continuum_heat_collocation_dev([[1,2],[2,3]],[[1]],[2],[0,F(1,2),1],1,1,boundary='neumann',time_degree=3,space_degree=4)
    assert r.status=='CERTIFIED' and all(z.lower<=3<=z.upper for z in r.certificate.final_values)

def test_candidate_fail_closed_and_nonpolynomial():
    # Exact solution of heat with polynomial u0=q(1-q) is not a polynomial in time.
    # Check an analytic reference by sine series (diagnostic only).
    from mpmath import mp as context
    mp=context.clone();mp.dps=50
    r=solve_continuum_heat_collocation_dev([[1]],[[0]],[0,F(1,2),0],[F(1,2)],F(1,10),1,left=[0],right=[0],time_degree=4,space_degree=8,tolerance=F(1,10**18))
    assert r.status=='LIMIT'
    exact=sum(8/(mp.pi*k)**3*mp.exp(-mp.pi**2*k*k/10)*mp.sin(mp.pi*k/2) for k in range(1,100,2))
    z=r.certificate.final_values[0];assert mp.mpf(z.lower.numerator)/z.lower.denominator<=exact<=mp.mpf(z.upper.numerator)/z.upper.denominator
    with pytest.raises(ValueError):solve_continuum_heat_collocation_dev([[1]],[[0]],[0,1],[],1,1,left=[1],right=[1])
    with pytest.raises(MemoryError):solve_continuum_heat_collocation_dev([[1]],[[0]],[0],[],1,1,left=[0],right=[0],max_workspace_bytes=1)

def test_indexed_rup_reference():
    rng=Random(941)
    for _ in range(300):
        n=rng.randrange(1,8);clauses=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for j in range(rng.randrange(0,5))) for i in range(rng.randrange(1,20))]
        cnf=CNFDEV(n,clauses,clause_count=len(clauses));r=solve_cdcl_dev(cnf)
        assert verify_cdcl_dev(cnf,r) and indexed_rup_verify_dev(cnf,r).status=='VERIFIED'
        fake=CDCLDEVResult('UNSAT',None,((0,0),),0)
        assert (indexed_rup_verify_dev(cnf,fake).status=='VERIFIED')==verify_cdcl_dev(cnf,fake)
    c=CNFDEV(1,[[1]],clause_count=1)
    assert indexed_rup_verify_dev(c,CDCLDEVResult('UNSAT',None,((0,0),),0)).status=='INVALID'

def test_reverse_chain_and_limits():
    n=1024;clauses=[[-n]]+[[-i,i+1] for i in range(n-1,0,-1)]+[[1]]
    cnf=CNFDEV(n,clauses,clause_count=len(clauses));proof=CDCLDEVResult('UNSAT',None,((0,0),),0)
    result=indexed_rup_verify_dev(cnf,proof)
    assert result.status=='VERIFIED' and result.clause_visits<=2*n+2
    assert indexed_rup_verify_dev(cnf,proof,max_clause_visits=10).status=='LIMIT'
    assert indexed_rup_verify_dev(cnf,proof,max_occurrences=10).status=='LIMIT'
    assert verify_cdcl_dev(cnf,proof)

def test_adversarial_reverse_chain():
    n=1024;clauses=[[-(n-1),n],[-(n-1),-n]]+[[-i,i+1] for i in range(n-2,0,-1)]+[[1]]
    cnf=CNFDEV(n,clauses,clause_count=len(clauses));proof=CDCLDEVResult('UNSAT',None,((0,0),),0)
    r=indexed_rup_verify_dev(cnf,proof)
    assert r.status=='VERIFIED' and r.clause_visits<=2*n+2 and verify_cdcl_dev(cnf,proof)

def test_random_manufactured_collocation():
    # u=A+B*q+C*s+D*s*q+E*q^2, a=alpha+beta*q.
    # f=(C+D*q)/T - [beta*(B+D*s)+2*alpha*E+4*beta*E*q]/L^2.
    rng=Random(942)
    for _ in range(40):
        A,B,C,D,E=[F(rng.randrange(-4,5),4) for j in range(5)]
        alpha=F(rng.randrange(2,8),4);beta=F(rng.randrange(0,5),4);T=F(rng.randrange(1,5),4);L=F(rng.randrange(1,5),2)
        f=lambda s,q:(C+D*q)/T-(beta*(B+D*s)+2*alpha*E+4*beta*E*q)/L**2
        r=solve_continuum_heat_collocation_dev([[alpha,alpha+beta]],[[f(s,q) for q in (0,1)] for s in (0,1)],[A,A+B/2,A+B+E],[F(1,3)*L,F(2,3)*L],T,L,left=[A,A+C],right=[A+B+E,A+B+C+D+E],time_degree=2,space_degree=3)
        assert r.status=='CERTIFIED' and r.certificate.error_bound<F(1,10**8)
        for q,z in zip([F(1,3),F(2,3)],r.certificate.final_values):assert z.lower<=A+B*q+C+D*q+E*q*q<=z.upper
