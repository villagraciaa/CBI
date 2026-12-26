"""Deferred fixtures, not executed during development."""
from fractions import Fraction as Q
from certified_intervals import (Interval,lagrangian_acceleration_dev,verify_lagrangian_acceleration_dev,
    rattle_step_dev,verify_holonomic_residual_dev,rigid_body_midpoint_step_dev,verify_rigid_body_invariants_dev,solve_normal_modes_dev)


def main():
    import numpy as np
    # L=v^2-q^2/2, m=2, k=1.
    a=lagrangian_acceleration_dev([1.],[0.],0.,lambda t,q,v:(-q,[[2.]],[[0.]],[0.]))
    assert a[0]==-.5
    b=verify_lagrangian_acceleration_dev((1,),(0,),0,lambda t,q,v:(-q[0],),lambda t,q,v:(2*v[0],))
    assert b.acceleration[0].contains(Q(-1,2)) and not b.verification_certified
    # Explicit time and mixed derivative: L=(1+t+q)v^2/2.
    b=verify_lagrangian_acceleration_dev((1,),(2,),0,lambda t,q,v:(v[0].square()/2,),lambda t,q,v:((1+t+q[0])*v[0],))
    assert b.acceleration[0].contains(-2)
    # Unit circle, free constrained particle. Reversibility to tolerance.
    g=lambda q:np.array([q@q-1]);G=lambda q:2*q[None,:];f=lambda q:np.zeros_like(q)
    r=rattle_step_dev([1.,0.],[0.,1.],[1.,1.],f,g,G,step=.01)
    assert r.position_residual<=1e-10 and r.velocity_residual<=1e-10
    rev=rattle_step_dev(r.positions,r.momenta,[1.,1.],f,g,G,step=-.01)
    assert np.max(np.abs(rev.positions-[1.,0.]))<1e-8
    c=verify_holonomic_residual_dev((1,0),(0,1),(1,1),lambda q:(sum(x.square() for x in q)-1,),lambda q:(tuple(2*x for x in q),))
    assert c.max_position==c.max_velocity==0
    # Torque-free principal-axis rotation, plus invariant diagnostics.
    r=rigid_body_midpoint_step_dev([1,0,0,0],[0,0,2],[1,2,4],step=.01)
    assert np.array_equal(r.angular_momentum_body,[0,0,2])
    x=verify_rigid_body_invariants_dev((1,0,0,0),(0,0,2),(1,2,4))
    assert x[0].contains(0) and x[1].contains(Q(1,2)) and x[2].contains(4)
    # Generalized mode Kx=lambda Mx, lambda_min=2.
    r=solve_normal_modes_dev(lambda x:np.diag([2.,6.])@x,lambda x:np.diag([1.,2.])@x,np.ones((2,1)),max_basis=3)
    assert abs(r.values[0]-2)<1e-8
    for bad in ([0.,1.],[1.,0.]):
        try:rattle_step_dev([2.,0.],bad,[1.,1.],f,g,G,step=.01)
        except ValueError:pass
        else:raise AssertionError('inconsistent constraint accepted')

if __name__=='__main__':main()
