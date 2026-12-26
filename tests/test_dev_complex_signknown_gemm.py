import random
import pytest
from certified_intervals.fast_matrix import (
    complex_interval_matmul_signknown_hull_raw,
    complex_interval_matmul_midrad_raw,
    _interval_product_num_bounds,
)
from certified_intervals import Interval, ComplexBall, Matrix


def scalar_raw(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
    nr=len(arlo); inner=len(brlo); nc=len(brlo[0])
    rlo=[[0]*nc for _ in range(nr)]; rhi=[[0]*nc for _ in range(nr)]
    ilo=[[0]*nc for _ in range(nr)]; ihi=[[0]*nc for _ in range(nr)]
    for i in range(nr):
        for k in range(inner):
            arl,arh,ail,aih=arlo[i][k],arhi[i][k],ailo[i][k],aihi[i][k]
            for j in range(nc):
                brl,brh,bil,bih=brlo[k][j],brhi[k][j],bilo[k][j],bihi[k][j]
                p1l,p1h=_interval_product_num_bounds(arl,arh,brl,brh)
                p2l,p2h=_interval_product_num_bounds(ail,aih,bil,bih)
                p3l,p3h=_interval_product_num_bounds(arl,arh,bil,bih)
                p4l,p4h=_interval_product_num_bounds(ail,aih,brl,brh)
                rlo[i][j]+=p1l-p2h; rhi[i][j]+=p1h-p2l
                ilo[i][j]+=p3l+p4l; ihi[i][j]+=p3h+p4h
    return rlo,rhi,ilo,ihi


def gen(rows,inner,cols,bits,seed,broad=False):
    rng=random.Random(seed); S=1<<bits; out=[]
    for shape in ((rows,inner),(rows,inner),(inner,cols),(inner,cols)):
        lo=[];hi=[]
        for i in range(shape[0]):
            lr=[];hr=[]
            for j in range(shape[1]):
                sg=-1 if rng.getrandbits(1) else 1
                mn=rng.randint(S//64,S//16)
                w=rng.randint(0,mn//2 if broad else 8)
                mx=mn+w
                if sg>0:lr.append(mn);hr.append(mx)
                else:lr.append(-mx);hr.append(-mn)
            lo.append(lr);hi.append(hr)
        out.extend((lo,hi))
    return out


def test_complex_signknown_raw_equals_scalar_hull_after_scale():
    for bits in (64,256,512):
        a=gen(5,7,4,bits,100+bits,broad=True)
        got=complex_interval_matmul_signknown_hull_raw(*a)
        ref=scalar_raw(*a)
        for G,R in zip(got,ref):
            for gr,rr in zip(G,R):
                assert all(x == 4*y for x,y in zip(gr,rr))


def test_complex_signknown_hull_is_inside_midrad():
    a=gen(8,9,7,256,881,broad=True)
    got=complex_interval_matmul_signknown_hull_raw(*a)
    mid=complex_interval_matmul_midrad_raw(*a)
    for gl,gh,ml,mh in ((got[0],got[1],mid[0],mid[1]),(got[2],got[3],mid[2],mid[3])):
        for glr,ghr,mlr,mhr in zip(gl,gh,ml,mh):
            for a1,a2,b1,b2 in zip(glr,ghr,mlr,mhr):
                assert b1 <= a1 <= a2 <= b2


def test_complex_auto_signknown_path_and_crossing_fallback_are_certified():
    bits=512; n=16; S=1<<bits; rng=random.Random(44)
    def z():
        def iv():
            sg=-1 if rng.getrandbits(1) else 1; mn=rng.randint(S//64,S//16); w=rng.randint(0,4)
            return Interval(mn,mn+w,bits) if sg>0 else Interval(-mn-w,-mn,bits)
        return ComplexBall(iv(),iv())
    A=Matrix([[z() for _ in range(n)] for _ in range(n)])
    B=Matrix([[z() for _ in range(n)] for _ in range(n)])
    C=A@B
    E=A.matmul_complex_signknown_hull(B)
    assert all(c.real.lo==e.real.lo and c.real.hi==e.real.hi and c.imag.lo==e.imag.lo and c.imag.hi==e.imag.hi
               for cr,er in zip(C.rows,E.rows) for c,e in zip(cr,er))
    # Explicit crossing component is outside the exact-sign-known contract.
    rows=[list(r) for r in A.rows]
    rows[0][0]=ComplexBall(Interval(-1,1,bits),rows[0][0].imag)
    X=Matrix(rows)
    with pytest.raises(ValueError):
        X.matmul_complex_signknown_hull(B)
    # Automatic multiplication remains available through the existing fallback.
    Y=X@B
    assert Y.nrows==n and Y.ncols==n
