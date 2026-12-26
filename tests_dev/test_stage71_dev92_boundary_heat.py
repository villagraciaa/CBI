from fractions import Fraction as F
import random
import pytest
from certified_intervals.stage71_boundary_heat_dev import bounded_fourier_heat_dev as solve


def test_boundary_heat_exact():
    z=solve([(1,2),(2,3)],[0,F(1,2),1],0,1,1,boundary='dirichlet',left=2,right=4,initial_tail_bound=F(1,10))
    assert z.values[0].lower==z.values[0].upper==2
    assert z.values[-1].lower==z.values[-1].upper==4
    assert z.values[1].lower<=5<=z.values[1].upper
    z=solve([(1,2),(2,3)],[0,F(1,2),1],0,1,1,mean=4)
    assert [v.lower for v in z.values]==[9,1,5]
    assert z.mean.lower==z.mean.upper==4
    assert z.l2_mean_square.lower==z.l2_mean_square.upper==F(45,2)
    for bd in ('dirichlet','neumann'):
        z=solve([(1,5)],[],10**30,1,1,boundary=bd,bits=64)
        assert z.l2_mean_square.lower==0 and z.l2_mean_square.upper<=F(1,2**58)


def test_boundary_heat_reference():
    import mpmath as mp
    rng=random.Random(92)
    with mp.workdps(75):
        def cv(x):return mp.mpf(x.numerator)/x.denominator
        def contains(v,x):assert cv(v.lower)<=x<=cv(v.upper)
        for bd in ('dirichlet','neumann'):
            for _ in range(16):
                L=F(rng.randrange(1,7),3);t=F(rng.randrange(1,6),20);alpha=F(rng.randrange(1,4),5)
                modes=[(k,F(rng.randrange(-4,5),3)) for k in (1,2,4)]
                A=F(2);B=F(3);mean=F(4);D=bd=='dirichlet';xs=[0,L/3,L/2,L]
                z=solve(modes,xs,t,alpha,L,boundary=bd,mean=0 if D else mean,left=A if D else 0,right=B if D else 0)
                cs=[(k,cv(a)*mp.exp(-mp.pi**2*k*k*cv(alpha*t/L**2))) for k,a in modes]
                def fn(x):return (cv(A)+cv(B-A)*x if D else cv(mean))+sum(c*(mp.sin if D else mp.cos)(mp.pi*k*x) for k,c in cs)
                for x,v in zip(xs,z.values):
                    # Exact endpoint values avoid transcendental diagnostic residuals.
                    exact=fn(cv(F(x)/L)) if not D or x not in (0,L) else cv(A if x==0 else B)
                    contains(v,exact)
                contains(z.mean,mp.quad(fn,[0,1]));contains(z.l2_mean_square,mp.quad(lambda x:fn(x)**2,[0,1]))


def test_boundary_heat_controls():
    for kwargs in ({'boundary':'bad'},{'left':1},{'boundary':'dirichlet','mean':1},{'initial_tail_bound':-1},{'max_work':1}):
        with pytest.raises(ValueError):solve([(1,2)],[0],0,1,1,**kwargs)
    with pytest.raises(MemoryError):solve([(1,2)],[0],0,1,1,max_workspace_bytes=100)
    with pytest.raises(ValueError):solve([(1,2),(1,1)],[0],0,1,1)
    with pytest.raises(ValueError):solve([(1,2)],[2],0,1,1)
