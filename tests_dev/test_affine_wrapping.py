"""Deferred fixtures; execute only in authorized runtime campaign."""
from fractions import Fraction as F
import argparse
from certified_intervals import (Interval, RealIntervalCSR, AffineBoxDEV,
    recondition_affine_dev, advance_affine_map_dev, propagate_affine_linear_ode_dev,
    propagate_affine_linear_ode_batch_dev)


def fixtures(backend):
    bits=128; B=1<<bits
    A=RealIntervalCSR((0,1,2),(1,0),(-1,1),bits)
    box=AffineBoxDEV.from_intervals([Interval.bounds(-1,1,bits),Interval.bounds('-0.01','0.01',bits)],bits=bits)
    # Rational rotation with exact known image of corners; two successive maps
    # should retain narrower rotated coordinates than repeated box hulls.
    R=RealIntervalCSR((0,2,4),(0,1,0,1),(F(3,5),F(-4,5),F(4,5),F(3,5)),bits)
    r=advance_affine_map_dev(box,R,(0,0),qr_backend=backend)
    assert r.inverse_defect<1 and not r.verification_certified
    for x in (-1,1):
        for y in (F(-1,100),F(1,100)):
            # test exact affine coordinates, not merely axis-aligned hull
            q=r.box.basis;c=r.box.center;rad=r.box.radii
            vx=F(3,5)*x-F(4,5)*y-F(c[0],B);vy=F(4,5)*x+F(3,5)*y-F(c[1],B)
            a,b=map(lambda v:F(v,B),q[0]);d,e=map(lambda v:F(v,B),q[1]);det=a*e-b*d
            assert abs((e*vx-b*vy)/det)<=F(rad[0],B)
            assert abs((-d*vx+a*vy)/det)<=F(rad[1],B)
    # Identity route is entirely integer, no QR dependency.
    d=propagate_affine_linear_ode_dev(A,box,'0.1',method='identity')
    q=propagate_affine_linear_ode_dev(A,box,'0.1',qr_backend=backend)
    assert d.completed and q.completed and not q.verification_certified
    import math
    h=q.box.hull()
    for x in (-1.,1.):
        for y in (-.01,.01):
            # analytic FP64 oracle uses slack for comparison only
            for iv,v in zip(h,(math.cos(.1)*x-math.sin(.1)*y,math.sin(.1)*x+math.cos(.1)*y)):
                assert float(iv.lower)-1e-14<=v<=float(iv.upper)+1e-14
    z=RealIntervalCSR((0,0,0),(),(),bits)
    same=propagate_affine_linear_ode_dev(z,box,'-0.2',method='identity')
    assert same.completed and all(v.contains_interval(w) for v,w in zip(same.box.hull(),box.hull()))
    try: recondition_affine_dev((0,0),((1,0),(0,1)),max_basis_entries=3)
    except MemoryError: pass
    else: raise AssertionError('cap not enforced')
    return A,box

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mpi',action='store_true');p.add_argument('--gpu',action='store_true');args=p.parse_args()
    comm=None
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    A,box=fixtures('gpu' if args.gpu else 'cpu')
    rows=list(propagate_affine_linear_ode_batch_dev(A,[box]*5,'0.01',comm=comm,method='identity'))
    if comm is not None: rows=[r for part in comm.allgather(rows) for r in part]
    assert sorted(i for i,r in rows)==list(range(5)) and all(r.completed for i,r in rows)
    print('Stage54 deferred fixtures PASS')
