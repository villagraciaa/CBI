from fractions import Fraction as F
import random
import numpy as np
import pytest
from certified_intervals import (solve_continuum_mixed_heat_3d_dev,continuum_mixed_heat_3d_residual_dev,continuum_prescribed_stefan_residual_dev,continuum_moving_heat_residual_dev)
from test_stage71_dev101_moving_mixed_heat import mixed,contains,c3,c4,tup


def test_matrix_free_mixed_exact():
    p=mixed();p.pop('candidate')
    r=solve_continuum_mixed_heat_3d_dev(**p,degrees=(1,1,1,1),candidate_backend='matrix_free',tolerance=F(1,10**8),max_iterations=100)
    assert r.status=='CERTIFIED',r.certificate.error_bound
    assert r.numerical_rank==-1 and r.exact_constraint_rank>0
    assert r.certificate==continuum_mixed_heat_3d_residual_dev(r.candidate,**p)
    for xyz,iv in zip(p['positions'],r.certificate.final_values):assert contains(iv,xyz[0]+2*xyz[1]+3*xyz[2]+2)
    bad=list(p['faces']);bad[2]=(c3(0),c3(1),c3(0))
    with pytest.raises(ValueError,match='Neumann'):solve_continuum_mixed_heat_3d_dev(**dict(p,faces=tuple(bad)),degrees=(1,1,1,1),candidate_backend='matrix_free',max_iterations=20)


def test_matrix_free_large_constant():
    # 250 unconstrained controls, beyond old dense cap. u=1+t, A=I.
    p=dict(diagonal=(c4(1),)*3,cross=(c4(0),)*3,source=c4(1),initial=(((F(1),),),),positions=((0,0,0),(F(1,2),)*3,(1,1,1)),duration=1,lengths=(1,1,1),faces=((c3(1),c3(0),(((F(1),),),((F(2),),))),)*6)
    with pytest.raises(ValueError,match='admission'):solve_continuum_mixed_heat_3d_dev(**p,degrees=(2,4,4,4))
    r=solve_continuum_mixed_heat_3d_dev(**p,degrees=(2,4,4,4),candidate_backend='matrix_free',max_iterations=100,max_work=400_000_000,tolerance=F(1,10**5))
    assert r.free_coefficients==250 and r.numerical_rank==-1
    assert r.status=='CERTIFIED',float(r.certificate.error_bound)
    assert all(contains(x,F(2)) for x in r.certificate.final_values)
    assert r.certificate==continuum_mixed_heat_3d_residual_dev(r.candidate,**p)


def stefan(b,T,a,c,Lambda,tm):
    # Physical enthalpy jump +Lambda across the interface x=b(t).
    speed=(b[1]-b[0])/T;g1=c/a;g2=(c-Lambda*speed)/(2*a)
    v=(tuple((tm-g1*x,tm) for x in b),tuple((tm,tm+g2*(3-x)) for x in b))
    return dict(candidates=v,diffusivities=(((a,),),((2*a,),)),sources=(((-g1*speed,),),((-g2*speed,),)),initials=tuple(x[0] for x in v),positions=(0,b[-1]/2,b[-1],(b[-1]+3)/2,3),duration=T,interfaces=((0,),b,(3,)),left=tuple(r[0] for r in v[0]),right=tuple(r[-1] for r in v[1]),latent_heats=(Lambda,),melting_temperatures=(tm,)),g1,g2


def test_prescribed_stefan_exact():
    rng=random.Random(103)
    for _ in range(40):
        b=tuple(F(rng.randrange(4,20),10) for _ in range(2));T=F(rng.randrange(1,8),4);a=F(rng.randrange(1,8),3);c=F(rng.randrange(-6,7),4);latent=F(rng.randrange(1,8),5);tm=F(300)
        p,g1,g2=stefan(b,T,a,c,latent,tm);r=continuum_prescribed_stefan_residual_dev(**p)
        assert r.error_bound==0
        for x,iv in zip(p['positions'],r.final_values):assert contains(iv,tm+(g1 if x<=b[-1] else g2)*(x-b[-1]))
        assert continuum_prescribed_stefan_residual_dev(**p,initial_tail_bound=F(1,20)).error_bound==F(1,20)


def test_stefan_reject_and_residual():
    p,_,_=stefan((F(1),F(3,2)),F(2),F(1),F(2),F(3),F(300))
    with pytest.raises(ValueError,match='flux'):continuum_prescribed_stefan_residual_dev(**dict(p,latent_heats=(F(2),)))
    with pytest.raises(ValueError,match='melting'):continuum_prescribed_stefan_residual_dev(**dict(p,melting_temperatures=(F(301),)))
    with pytest.raises(ValueError,match='latent'):continuum_prescribed_stefan_residual_dev(**dict(p,latent_heats=(-1,)))
    old={k:v for k,v in p.items() if k not in ('latent_heats','melting_temperatures')}
    with pytest.raises(ValueError,match='flux'):continuum_moving_heat_residual_dev(**old)
    f=p['sources'];r=continuum_prescribed_stefan_residual_dev(**dict(p,sources=(f[0],((f[1][0][0]+F(1,20),),))))
    assert r.error_bound>=F(1,10)


def test_rank_strided_round_rup():
    from certified_intervals import CNFDEV,round_rup_verify_dev
    from certified_intervals.stage71_proof_search_dev import CDCLDEVResult
    from test_stage71_persistent import run
    rng=random.Random(1031)
    for i in range(40):
        n=rng.choice((1,7,65,129));cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(1,5))) for _ in range(12)]
        if i%2:cs.append(())
        c=CNFDEV(n,cs,clause_count=len(cs));r=CDCLDEVResult('UNSAT',None,tuple((1<<rng.randrange(n),0) for _ in range(i%7))+((0,0),),0)
        ref=round_rup_verify_dev(c,r);P=rng.randrange(1,6)
        out=run(P,lambda comm:round_rup_verify_dev(c,r,comm=comm))
        assert all(x==ref for x in out)


def test_real_mpi_round_rup():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI opt-in')
    from mpi4py import MPI
    from certified_intervals import round_rup_verify_dev,CNFDEV
    from certified_intervals.stage71_proof_search_dev import CDCLDEVResult
    c=CNFDEV(65,[()],clause_count=1);r=CDCLDEVResult('UNSAT',None,((1,0),(2,0),(0,0)),0)
    comm=MPI.COMM_WORLD
    ref=round_rup_verify_dev(c,r)
    assert round_rup_verify_dev(c,r,comm=comm)==ref
    if os.environ.get('CBI_TEST_CUDA')=='1':
        try:
            import cupy as cp
            count=cp.cuda.runtime.getDeviceCount()
        except Exception:count=0
        if not all(comm.allgather(count>0)):pytest.skip('CUDA unavailable on at least one rank')
        gpu=round_rup_verify_dev(c,r,comm=comm,backend='gpu',gpu_device=comm.Get_rank()%count,launch_blocks=1)
        assert gpu.status=='DEV_GPU_PASS_UNCERTIFIED'
        assert (gpu.checked_additions,gpu.successful_additions,gpu.propagation_rounds)==(ref.checked_additions,ref.successful_additions,ref.propagation_rounds)


def test_matrix_free_mixed_higher_degree():
    p=mixed();p.pop('candidate')
    r=solve_continuum_mixed_heat_3d_dev(**p,degrees=(2,2,2,2),candidate_backend='matrix_free',max_iterations=200,max_work=400_000_000,tolerance=F(1,10**6))
    assert r.status=='CERTIFIED',float(r.certificate.error_bound)
    assert r.exact_constraint_rank>0 and r.numerical_rank==-1
    assert r.certificate==continuum_mixed_heat_3d_residual_dev(r.candidate,**p)


def test_rank_strided_model_mismatch():
    from certified_intervals import CNFDEV,round_rup_verify_dev
    from certified_intervals.stage71_proof_search_dev import CDCLDEVResult
    from test_stage71_persistent import run
    r=CDCLDEVResult('UNSAT',None,((0,0),),0)
    def check(comm):
        c=CNFDEV(2,[(1 if comm.Get_rank()==0 else -1,)],clause_count=1)
        with pytest.raises(ValueError,match='inconsistent'):round_rup_verify_dev(c,r,comm=comm)
        return True
    assert all(run(3,check))
