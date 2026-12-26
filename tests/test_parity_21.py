from fractions import Fraction
import random

from certified_intervals import Series
from certified_intervals.fast_convolution import (
    convolution_middle_hqz,
    convolution_window_schoolbook,
    interval_convolution_center_radius_middle,
    interval_convolution_center_radius_range,
)
from certified_intervals.fast_matrix import (
    _interval_product_num_bounds,
    interval_matmul_signknown_hull_raw,
    interval_matmul_block_hull_raw,
    complex_interval_matmul_signknown_hull_raw,
    complex_interval_matmul_midrad_raw,
    complex_signknown_gemm_profitable,
)


def test_hqz_exact_non_power_of_two_large_signed():
    rng=random.Random(2101)
    for n in (17,33,65,129):
        y=[rng.randrange(-(1<<80),1<<80) for _ in range(n)]
        z=[rng.randrange(-(1<<91),1<<91) for _ in range(2*n-1)]
        assert convolution_middle_hqz(y,z)==convolution_window_schoolbook(y,z,n-1,2*n-1)


def test_interval_hqz_matches_established_window_formula():
    rng=random.Random(2102); n=65
    slo=[];shi=[];llo=[];lhi=[]
    for count,lo,hi in ((n,slo,shi),(2*n-1,llo,lhi)):
        for _ in range(count):
            c=rng.randrange(-10000,10001); r=rng.randrange(0,101)
            lo.append(c-r); hi.append(c+r)
    assert interval_convolution_center_radius_middle(slo,shi,llo,lhi)==interval_convolution_center_radius_range(slo,shi,llo,lhi,n-1,2*n-1)


def test_stage2_series_identities_non_power_of_two():
    n=193; bits=112
    f=Series([1]+[Fraction((7*k)%17-8,257) for k in range(1,n)],length=n,bits=bits)
    q=f.inverse(method='newton'); p=f*q
    for k in (0,1,31,95,127,192):
        assert p[k].contains(1 if k==0 else 0)
    sarg=Series([1]+[Fraction((5*k)%13-6,4096) for k in range(1,n)],length=n,bits=bits)
    s=sarg.sqrt(method='newton'); r=sarg.rsqrt(method='newton')
    ss=s*s; rr=(r*r)*sarg
    for k in (0,1,31,95,192):
        assert max(ss[k].lo,sarg[k].lo) <= min(ss[k].hi,sarg[k].hi)
        assert rr[k].contains(1 if k==0 else 0)


def _scalar_real(alo,ahi,blo,bhi):
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    lo=[[0]*nc for _ in range(nr)]; hi=[[0]*nc for _ in range(nr)]
    for i in range(nr):
        for k in range(inner):
            for j in range(nc):
                pl,ph=_interval_product_num_bounds(alo[i][k],ahi[i][k],blo[k][j],bhi[k][j])
                lo[i][j]+=pl; hi[i][j]+=ph
    return lo,hi


def test_real_signknown_exact_hull_and_crossing_fallback():
    alo=[[5,-9,0],[11,-4,8]]; ahi=[[7,-6,3],[12,-1,10]]
    blo=[[-8,2],[5,-11],[-3,7]]; bhi=[[-4,6],[9,-8],[0,12]]
    got=interval_matmul_signknown_hull_raw(alo,ahi,blo,bhi)
    assert got==_scalar_real(alo,ahi,blo,bhi)
    alo[0][0]=-2; ahi[0][0]=3
    block=interval_matmul_block_hull_raw(alo,ahi,blo,bhi,block=2)
    assert block==_scalar_real(alo,ahi,blo,bhi)


def _scalar_complex(a):
    arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi=a
    nr=len(arlo); inner=len(brlo); nc=len(brlo[0])
    rlo=[[0]*nc for _ in range(nr)]; rhi=[[0]*nc for _ in range(nr)]
    ilo=[[0]*nc for _ in range(nr)]; ihi=[[0]*nc for _ in range(nr)]
    for i in range(nr):
        for k in range(inner):
            for j in range(nc):
                p1=_interval_product_num_bounds(arlo[i][k],arhi[i][k],brlo[k][j],brhi[k][j])
                p2=_interval_product_num_bounds(ailo[i][k],aihi[i][k],bilo[k][j],bihi[k][j])
                p3=_interval_product_num_bounds(arlo[i][k],arhi[i][k],bilo[k][j],bihi[k][j])
                p4=_interval_product_num_bounds(ailo[i][k],aihi[i][k],brlo[k][j],brhi[k][j])
                rlo[i][j]+=p1[0]-p2[1]; rhi[i][j]+=p1[1]-p2[0]
                ilo[i][j]+=p3[0]+p4[0]; ihi[i][j]+=p3[1]+p4[1]
    return rlo,rhi,ilo,ihi


def test_complex_signknown_scale_aware_exact_hull_and_containment():
    rng=random.Random(2103); nr,inner,nc=4,5,3
    mats=[]
    for r,c in ((nr,inner),(nr,inner),(inner,nc),(inner,nc)):
        lo=[];hi=[]
        for i in range(r):
            lr=[];hr=[]
            for j in range(c):
                sg=-1 if rng.getrandbits(1) else 1; mn=rng.randrange(50,100); w=rng.randrange(0,15)
                if sg>0: lr.append(mn);hr.append(mn+w)
                else: lr.append(-mn-w);hr.append(-mn)
            lo.append(lr);hi.append(hr)
        mats.extend((lo,hi))
    got=complex_interval_matmul_signknown_hull_raw(*mats)
    ref=_scalar_complex(mats)
    mid=complex_interval_matmul_midrad_raw(*mats)
    for G,R in zip(got,ref):
        assert all(x==4*y for gr,rr in zip(G,R) for x,y in zip(gr,rr))
    for gl,gh,ml,mh in ((got[0],got[1],mid[0],mid[1]),(got[2],got[3],mid[2],mid[3])):
        assert all(c<=a<=b<=d for gr,hr,mr,nr0 in zip(gl,gh,ml,mh) for a,b,c,d in zip(gr,hr,mr,nr0))


def test_complex_dispatch_excludes_measured_1024_32_region():
    n=32; b=1024; x=1<<(b-1)
    def pair():
        lo=[[x]*(n) for _ in range(n)]; hi=[[x+1]*(n) for _ in range(n)]
        return lo,hi
    raw=pair()+pair()+pair()+pair()
    assert complex_signknown_gemm_profitable(*raw) is False
