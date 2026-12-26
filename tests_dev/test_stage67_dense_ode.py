"""Deferred Stage67 fixtures. Run only after explicit numerical authorization."""
from fractions import Fraction as Q
from certified_intervals import (Interval,RealIntervalCSR,CubicHermiteSegmentDEV,integrate_rk45_dev,
    verify_dense_segment_dev,verify_dense_trajectory_dev,isolate_dense_event_dev,verify_dae_algebraic_box_dev)


def main():
    bits=128
    # Exact cubic path u=t^3, derivative 3*t^2. A nonzero interval defect
    # from independent ranges is expected; refine subcells to tighten it.
    s=CubicHermiteSegmentDEV(0,1,(0,),(1,),(0,),(3,))
    assert s.point(Q(1,2))==((Q(1,8),),(Q(3,4),))
    p,v=s.enclose(Q(1,4),Q(3,4),bits=bits)
    assert p[0].lower<=Q(1,64)<=p[0].upper and p[0].lower<=Q(27,64)<=p[0].upper
    assert v[0].lower<=Q(3,16)<=v[0].upper and v[0].lower<=Q(27,16)<=v[0].upper
    # Linear exact solution u'=1, no defect, event at t=1/2.
    s=CubicHermiteSegmentDEV(0,1,(0,),(1,),(1,),(1,))
    J0=RealIntervalCSR((0,0),(),(),bits)
    F=lambda T,X:(Interval.point(1,bits),)
    J=lambda T,X:J0
    proof=verify_dense_segment_dev(s,(0,),F,J,bits=bits,subcells=4)
    assert proof.inclusion_met and proof.uniform_error_upper==0 and not proof.verification_certified
    event=isolate_dense_event_dev(proof,lambda T,X:X[0]-Q(1,2),time_tolerance=Q(1,1024),max_cells=64)
    assert event.existence_bracket[0]<=Q(1,2)<=event.existence_bracket[1]
    assert event.width_target_met and all(b-a<=Q(1,1024) for a,b in event.possible_windows)
    no=isolate_dense_event_dev(proof,lambda T,X:X[0]+1)
    assert not no.possible_windows and no.existence_bracket is None
    cap=isolate_dense_event_dev(proof,lambda T,X:Interval.bounds(-1,1,bits),max_cells=1)
    assert cap.possible_windows==((Q(0),Q(1)),) and not cap.width_target_met
    assert not verify_dense_segment_dev(s,(1,),F,J,bits=bits).inclusion_met
    s2=CubicHermiteSegmentDEV(1,2,(1,),(2,),(1,),(1,))
    traj=verify_dense_trajectory_dev((s,s2),(0,),F,J,bits=bits)
    assert traj.completed and traj.segments==2 and traj.endpoint[0].lower==2
    # Parametric algebraic chart z=y+t over y,t in [0,1/4].
    R=RealIntervalCSR((0,1),(0,),(Interval.point(1,bits),),bits)
    P=Interval.bounds(0,Q(1,4),bits)
    Z=(Interval.bounds(-1,1,bits),)
    chart=verify_dae_algebraic_box_dev(R,P,(P,),Z,lambda T,Y,Z:(Z[0]-Y[0]-T,),lambda T,Y,Z:R)
    assert chart.strict_inclusion and chart.contraction_below_one and not chart.verification_certified
    # Candidate accuracy and FSAL accounting, not proof.
    import math
    segments=[]
    r=integrate_rk45_dev(lambda t,y:y,[1.],t1=1.,atol=1e-11,rtol=1e-10,on_accept=segments.append)
    assert r.completed and abs(r.candidate[0]-math.e)<1e-8
    assert r.field_evaluations==1+6*(r.accepted_steps+r.rejected_steps)
    assert len(segments)==r.accepted_steps
    assert all(a.t1==b.t0 and a.y1==b.y0 for a,b in zip(segments,segments[1:]))
    try:s.enclose(-1,0)
    except ValueError:pass
    else:raise AssertionError('extrapolation allowed')
    import os
    if os.environ.get('CBI_TEST_CUDA')=='1':
        g=integrate_rk45_dev(lambda t,y:y,[1.],backend='gpu',gpu_device=0,t1=1.,atol=1e-11,rtol=1e-10)
        assert g.completed and abs(g.candidate[0]-r.candidate[0])<1e-8

if __name__=='__main__':main()
