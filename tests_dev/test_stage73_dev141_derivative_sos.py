from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import random
import pytest
from certified_intervals import (certify_derivative_polynomial_box_dev as solve,
    verify_derivative_polynomial_box_dev as verify, verify_polynomial_sos_bound_dev as sos,
    certify_polynomial_box_dev)
from certified_intervals import stage73_derivative_sos_dev as mod


def extrema(a,b,c,l,u):
    xs=[l,u]
    if a and l<=-F(b,2*a)<=u:xs.append(-F(b,2*a))
    vs=[a*x*x+b*x+c for x in xs]
    return min(vs),max(vs)


def test_exact_separable_oracles():
    rng=random.Random(141)
    for _ in range(100):
        a,b,c,d,e=[rng.randint(-5,5) for _ in range(5)]
        box=[(-1,2),(0,1)]
        terms=[((2,0),a),((1,0),b),((0,2),c),((0,1),d),((0,0),e)]
        x=extrema(a,b,0,-1,2);y=extrema(c,d,0,0,1);exact=(x[0]+y[0]+e,x[1]+y[1]+e)
        prev=None
        for k in (1,4,16):
            r=solve(terms,box,max_leaves=k,tolerance=0)
            assert verify(terms,box,r)
            assert r.bounds[0]<=exact[0]<=r.attained[0]<=r.attained[1]<=exact[1]<=r.bounds[1]
            if prev:assert prev.bounds[0]<=r.bounds[0]<=r.bounds[1]<=prev.bounds[1] and r.attained[0]<=prev.attained[0]<=prev.attained[1]<=r.attained[1]
            prev=r


def test_random_tensor_faces_and_containment():
    rng=random.Random(3141)
    for _ in range(60):
        terms=[(e,F(rng.randint(-8,8),rng.randint(1,5))) for e in product(range(3),repeat=2)]
        box=[(F(-1,2),F(3,2)),(F(-2,3),F(1,3))]
        rows,b,deg,shape,_,_=mod._input(terms,box,4,0,100_000_000,mod._CAP)
        controls=mod._controls(rows,b,deg,shape)
        for sense in (0,1):assert mod._face(rows,b,deg,shape,sense,controls)==mod._face(rows,b,deg,shape,sense)
        r=solve(terms,box,max_leaves=8,tolerance=0)
        assert verify(terms,box,r)
        for i,j in product(range(5),repeat=2):
            x=(b[0][0]+(b[0][1]-b[0][0])*F(i,4),b[1][0]+(b[1][1]-b[1][0])*F(j,4))
            assert r.bounds[0]<=mod._eval(rows,x)<=r.bounds[1]


def test_face_pruning_and_checker_independence(monkeypatch):
    terms=[((1,0),1000),((0,2),1),((0,1),-1),((0,0),F(1,4))];box=[(0,1),(0,1)]
    r=solve(terms,box,max_leaves=2,tolerance=0)
    assert r.bounds==(0,F(4001,4)) and r.status=='TOLERANCE'
    assert r.splits==(((0,1),),()) and r.face_reductions[0]>=3
    monkeypatch.setattr(mod,'_split',lambda *a:pytest.fail('search split invoked'))
    monkeypatch.setattr(mod,'_axis',lambda *a:pytest.fail('search axis invoked'))
    monkeypatch.setattr(mod,'certify_derivative_polynomial_box_dev',lambda *a:pytest.fail('search invoked'))
    assert verify(terms,box,r)
    assert not verify(terms,box,replace(r,bounds=(F(1,10),r.bounds[1])))
    assert not verify(terms,box,replace(r,splits=(((0,0),),())))
    assert not verify(terms,box,replace(r,face_reductions=(0,0)))
    assert not verify(terms,box,replace(r,witnesses=((0,0),(1,1))))


ROSEN=[((0,0),1),((1,0),-2),((2,0),1),((0,2),100),((2,1),-200),((4,0),100)]
ROSEN_SOS=(0,((1,(((0,0),1),((1,0),-1)),None),(100,(((0,1),1),((2,0),-1)),None)))


def test_sos_exact_and_constrained():
    assert sos(ROSEN,2,*ROSEN_SOS)
    r=solve(ROSEN,[(-2,2),(-1,3)],lower_sos=ROSEN_SOS,feasible_points=((1,1),),max_leaves=2,tolerance=0)
    assert r.bounds==(0,2509) and r.attained==r.bounds and r.status=='TOLERANCE'
    assert verify(ROSEN,[(-2,2),(-1,3)],r,lower_sos=ROSEN_SOS)
    assert not verify(ROSEN,[(-2,2),(-1,3)],r)
    assert not sos(ROSEN,2,1,ROSEN_SOS[1])
    assert not sos(ROSEN,2,0,((-1,ROSEN_SOS[1][0][1],None),ROSEN_SOS[1][1]))
    g=([((0,0),1),((2,0),-1),((0,2),-1)],)
    # 1-x = ((1-x)^2+y^2+g)/2 on the disk.
    f=[((1,0),1)]
    fs=((F(1,2),(((0,0),1),((1,0),-1)),None),(F(1,2),(((0,1),1),),None),(F(1,2),(((0,0),1),),0))
    assert sos(f,2,1,fs,sense='upper',constraints=g)
    fl=((F(1,2),(((0,0),1),((1,0),1)),None),*fs[1:])
    assert sos(f,2,-1,fl,constraints=g)
    assert not sos(f,2,1,fs,sense='upper')
    # -1 = 2*(x-3/4)+2*(1/4-x), proves infeasible.
    g=([((1,),1),((0,),-F(3,4))],[((1,),-1),((0,),F(1,4))])
    assert sos([((0,),-1)],1,0,((2,(((0,),1),),0),(2,(((0,),1),),1)),constraints=g)


def test_sos_random_weighted_identities():
    rng=random.Random(141141)
    for _ in range(80):
        a,b,c=[F(rng.randint(-5,5),rng.randint(1,5)) for _ in range(3)];w=F(rng.randint(1,5),rng.randint(1,5));v=F(rng.randint(-4,4),3)
        q=(((1,0),a),((0,1),b),((0,0),c))
        p=[((2,0),w*a*a),((0,2),w*b*b),((0,0),w*c*c+v),((1,1),2*w*a*b),((1,0),2*w*a*c),((0,1),2*w*b*c)]
        assert sos(p,2,v,((w,q,None),))
        assert not sos(p,2,v+1,((w,q,None),))


def test_edge_and_limits():
    assert solve([],[(0,1)],tolerance=0).bounds==(0,0)
    r=solve([((2,),1)],[(F(1,3),F(1,3))],tolerance=0)
    assert r.bounds==(F(1,9),F(1,9)) and verify([((2,),1)],[(F(1,3),F(1,3))],r)
    with pytest.raises((ValueError,MemoryError)):solve([((1,),1)],[(0,1)],max_work=10)
    with pytest.raises((ValueError,MemoryError)):solve([((1,),1)],[(0,1)],max_workspace_bytes=10)
    with pytest.raises(ValueError):solve([((1,),1)],[(0,1)],lower_sos=(1,()))
    assert not sos(ROSEN,2,*ROSEN_SOS,max_work=1)
    assert not sos(ROSEN,2,*ROSEN_SOS,max_workspace_bytes=1)
    assert not sos(ROSEN,2,0,((1,(((0,0),1),),True),),constraints=([((0,0),1)],)*2)
