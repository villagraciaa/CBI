"""Deferred runtime fixtures: execute only on explicit certification authorization."""
from fractions import Fraction as F
import sys
from certified_intervals import Interval, integrate_box_dev, integrate_box_mpi_dev, integrate_oscillatory_dev


def contains(r, x):
    assert r.enclosure.lower <= x <= r.enclosure.upper, r
    assert not r.verification_certified


def serial():
    # Exact tensor Simpson for polynomial of degree <=3 on each axis.
    r=integrate_box_dev(lambda x: x[0]**3*x[1]**2, [(0,1),(0,2)],method='simpson',
                        derivative_bounds=lambda x:(0,0), width_tolerance='1e-30')
    contains(r,F(2,3)); assert r.tolerance_met
    r=integrate_box_dev(lambda x: x[0]**2+x[1]**2, [(0,1),(0,1)],method='midpoint',
                        derivative_bounds=lambda x:(2,2),width_tolerance='1e-3',max_cells=4096)
    contains(r,F(2,3)); assert r.tolerance_met
    r=integrate_box_dev(lambda x:x[0],[(F(1,3),F(2,3))],width_tolerance='1e-20',max_cells=2)
    contains(r,F(1,6)); assert not r.tolerance_met and r.cells==2
    r=integrate_box_dev(lambda x: x[0],[(0,0)],max_cells=1)
    contains(r,0); assert r.cells==0 and r.tolerance_met
    # Oscillatory affine amplitude: exact integral formula with rigorous trig.
    for w in (F(7), F(-7), F(1,1000)):
        for weight in ('cos','sin'):
            r=integrate_oscillatory_dev(lambda x:x,0,1,w,weight=weight,
                                        second_derivative=lambda x:0,width_tolerance='1e-15')
            z=Interval.point(w,256)
            expected = z.sin()/z+(z.cos()-1)/z.square() if weight=='cos' else -z.cos()/z+z.sin()/z.square()
            assert r.enclosure.lower<=expected.lower<=expected.upper<=r.enclosure.upper
            assert r.tolerance_met and not r.verification_certified
    r=integrate_oscillatory_dev(lambda x:x,0,1,0,weight='cos',second_derivative=lambda x:0)
    contains(r,F(1,2)); assert r.tolerance_met
    r=integrate_oscillatory_dev(lambda x:x,0,1,0,weight='sin',second_derivative=lambda x:0)
    contains(r,0); assert r.tolerance_met
    # Invalid contracts and node cap.
    for call in (lambda: integrate_box_dev(lambda x:x[0],[(1,0)]),
                 lambda: integrate_box_dev(lambda x:x[0],[(0,1)],method='midpoint'),
                 lambda: integrate_box_dev(lambda x:x[0],[(0,1)]*7,method='simpson',derivative_bounds=lambda x:[0]*7)):
        try: call()
        except ValueError: pass
        else: raise AssertionError('invalid input not rejected')


def mpi():
    from mpi4py import MPI
    c=MPI.COMM_WORLD
    r=integrate_box_mpi_dev(lambda x:x[0]**2+x[1]**2,[(0,1),(0,1)],comm=c,
                method='simpson',derivative_bounds=lambda x:(0,0),width_tolerance='1e-25')
    contains(r,F(2,3)); assert r.tolerance_met
    assert len(set(c.allgather((r.enclosure.lo,r.enclosure.hi))))==1
    if c.Get_size()>1:
        try:
            integrate_box_mpi_dev(lambda x: x[0],[(0,1+c.Get_rank())],comm=c)
        except ValueError: pass
        else: raise AssertionError('inconsistent domain not rejected')
    def broken(x):
        if c.Get_rank()==0: raise ValueError('fixture')
        return x[0]
    try: integrate_box_mpi_dev(broken,[(0,1)],comm=c,max_cells=c.Get_size())
    except ArithmeticError: pass
    else: raise AssertionError('collective failure not reported')


if __name__=='__main__':
    mpi() if '--mpi' in sys.argv else serial()
    print('Stage66 deferred fixtures passed')
