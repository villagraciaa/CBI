"""Deferred numerical fixtures. Run only after explicit runtime authorization."""
from fractions import Fraction as Q
import math, os
from certified_intervals import (Interval,LennardJonesDEV,integrate_hamiltonian_dev,
    wrap_positions_dev,verify_hamiltonian_energy_dev,verify_hamiltonian_trajectory_dev)


def main():
    import numpy as np
    for method,tol,calls in [('verlet',2e-5,101),('yoshida4',2e-9,301)]:
        seg=[]
        r=integrate_hamiltonian_dev(lambda q:-q,[[1.]],[[0.]],[1.],step=.01,steps=100,
            method=method,potential=lambda q:float((q*q).sum()/2),on_segment=seg.append)
        assert abs(r.positions[0,0]-math.cos(1))<tol
        assert abs(r.momenta[0,0]+math.sin(1))<tol and r.force_calls==calls
        assert all(a.t1==b.t0 and a.y1==b.y0 for a,b in zip(seg,seg[1:]))
        assert not r.verification_certified
    lj=LennardJonesDEV(tile=1)
    f,e=lj.evaluate([[0.],[1.]])
    assert np.array_equal(f,[[-24.],[24.]]) and e==0
    f,e=lj.interval_evaluate((0,1),2,1)
    assert f[0].contains(-24) and f[1].contains(24) and e.contains(0)
    field,jac=lj.interval_callbacks((1,1),1)
    J=jac(Interval.point(0),(0,1,0,0));row=dict(zip(J.indices[J.indptr[2]:J.indptr[3]],J.data[J.indptr[2]:J.indptr[3]]))
    assert row[0].contains(-456) and row[1].contains(456)
    # Single free particle: exact cubic reference and kinetic energy equality.
    seg=[]
    free=integrate_hamiltonian_dev(lj.force,[[0.]],[[1.]],[1.],step=.125,steps=2,on_segment=seg.append)
    proof=verify_hamiltonian_trajectory_dev(seg,(0,1),lj,(1,),1,bits=128,tube_radius=Q(1,2))
    assert proof.completed and proof.endpoint[0].contains(Q(1,4)) and not proof.verification_certified
    en=verify_hamiltonian_energy_dev((0,1),(Q(1,4),1),(1,),1,lambda q:Interval.point(0))
    assert en.energy_change.contains(0) and en.absolute_change_upper==0
    periodic=LennardJonesDEV(cell=(4,))
    assert wrap_positions_dev([[-1.],[5.]],(4,)).tolist()==[[3.],[1.]]
    a,b=periodic.interval_evaluate((0,3),2,1)
    assert a[0].contains(24) and a[1].contains(-24) and b.contains(0)
    for q in ((0,0),(0,2),(0,Interval.bounds(Q(19,10),Q(21,10)))):
        try:periodic.interval_evaluate(q,2,1)
        except ValueError:pass
        else:raise AssertionError('collision/image switch not rejected')
    if os.environ.get('CBI_TEST_CUDA')=='1':
        gpu=LennardJonesDEV(backend='gpu',gpu_device=0,tile=1)
        g,ge=gpu.evaluate([[0.],[1.]])
        assert np.array_equal(gpu.xp.asnumpy(g),[[-24.],[24.]]) and ge==0
        gr=integrate_hamiltonian_dev(gpu.force,[[0.]],[[1.]],[1.],step=.125,steps=2,backend='gpu')
        assert np.array_equal(gr.positions,free.positions)

if __name__=='__main__':main()
