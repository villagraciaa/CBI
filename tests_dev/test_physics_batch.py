"""Deferred fixtures, including actual physics adapter parity."""
import os
import pytest
from certified_intervals import (plan_physics_batch_dev,stream_physics_batch_dev,
                                 harmonic_action_angle_dev)


def test_plan():
    plans=[plan_physics_batch_dev(11,16,fixed_bytes=8,max_workspace_bytes=40,rank=r,size=4) for r in range(4)]
    assert [(p.start,p.stop) for p in plans]==[(0,3),(3,6),(6,9),(9,11)]
    assert all(p.logical_peak_bytes<=40 for p in plans)
    assert [p.chunks for p in plans]==[2,2,2,1]
    assert plan_physics_batch_dev(1,1,rank=2,size=4).chunks==0
    with pytest.raises(ValueError):plan_physics_batch_dev(1,16,max_workspace_bytes=15)


def _run(backend,comm=None):
    seen=[]
    def compute(sl,xp):
        q=xp.arange(sl.start,sl.stop,dtype=xp.float64)
        return harmonic_action_angle_dev(q,xp.zeros_like(q),1,1,step=0.,backend=backend)
    def consume(sl,result):
        values=result.position.tolist()
        assert values==list(range(sl.start,sl.stop))
        seen.extend(values)
    r=stream_physics_batch_dev(11,2048,compute,consume,max_workspace_bytes=4096,
                               backend=backend,comm=comm)
    assert seen==list(range(r.plan.start,r.plan.stop))
    assert r.processed_local==len(seen) and not r.verification_certified
    def fail(sl,xp): raise RuntimeError('fixture failure')
    with pytest.raises(ValueError):stream_physics_batch_dev(11,2048,fail,consume,backend=backend,comm=comm)


def test_cpu():_run('cpu')


@pytest.mark.skipif(os.getenv('CBI_TEST_CUDA')!='1',reason='explicit GPU authorization')
def test_gpu():_run('gpu')


@pytest.mark.skipif(os.getenv('CBI_TEST_MPI')!='1',reason='explicit MPI authorization')
def test_mpi_parity():
    from mpi4py import MPI
    _run('gpu' if os.getenv('CBI_TEST_CUDA')=='1' else 'cpu',MPI.COMM_WORLD)
