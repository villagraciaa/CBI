import random

from certified_intervals.fast_convolution import (
    convolution_schoolbook,
    convolution_exact,
    convolution_range_exact,
    convolution_middle_hqz,
    convolution_kronecker,
    interval_convolution_center_radius,
    interval_convolution_center_radius_range,
    interval_convolution_center_radius_middle,
    interval_square_center_radius_range,
    complex_interval_convolution_center_radius,
    complex_interval_convolution_center_radius_range,
)


def _box(n, bits, seed):
    rr=random.Random(seed); lim=1 << (bits-2)
    lo=[]; hi=[]
    for _ in range(n):
        x=rr.randrange(-lim,lim); w=rr.randrange(5)
        lo.append(x); hi.append(x+w)
    return lo,hi


def _unfused_real(alo,ahi,blo,bhi,truncate=None):
    ca=[l+h for l,h in zip(alo,ahi)]; ra=[h-l for l,h in zip(alo,ahi)]
    cb=[l+h for l,h in zip(blo,bhi)]; rb=[h-l for l,h in zip(blo,bhi)]
    conv=lambda x,y: convolution_exact(x,y,truncate=truncate)
    c=conv(ca,cb); r1=conv([abs(x) for x in ca],rb)
    r2=conv(ra,[abs(x) for x in cb]); r3=conv(ra,rb)
    rad=[r1[i]+r2[i]+r3[i] for i in range(len(c))]
    return [c[i]-rad[i] for i in range(len(c))],[c[i]+rad[i] for i in range(len(c))]


def _unfused_range(alo,ahi,blo,bhi,nlo,nhi):
    ca=[l+h for l,h in zip(alo,ahi)]; ra=[h-l for l,h in zip(alo,ahi)]
    cb=[l+h for l,h in zip(blo,bhi)]; rb=[h-l for l,h in zip(blo,bhi)]
    conv=lambda x,y: convolution_range_exact(x,y,nlo,nhi)
    c=conv(ca,cb); r1=conv([abs(x) for x in ca],rb)
    r2=conv(ra,[abs(x) for x in cb]); r3=conv(ra,rb)
    rad=[r1[i]+r2[i]+r3[i] for i in range(len(c))]
    return [c[i]-rad[i] for i in range(len(c))],[c[i]+rad[i] for i in range(len(c))]


def test_streaming_kronecker_low_half_is_exact():
    for n in (3,7,16,31,64,129):
        rr=random.Random(250000+n)
        a=[rr.randrange(-(1<<90),1<<90) for _ in range(n)]
        b=[rr.randrange(-(1<<90),1<<90) for _ in range(n+3)]
        t=min(n,len(a)+len(b)-1)
        assert convolution_kronecker(a,b,truncate=t) == convolution_schoolbook(a,b,truncate=t)


def test_fused_real_full_and_range_equal_unfused_formula():
    for n in (17,64,129):
        a=_box(n,128,250100+n); b=_box(n,128,250200+n)
        assert interval_convolution_center_radius(*a,*b,truncate=n) == _unfused_real(*a,*b,truncate=n)
        assert interval_convolution_center_radius_range(*a,*b,n//3,n) == _unfused_range(*a,*b,n//3,n)


def test_fused_middle_and_square_are_exact_rewrites():
    for n in (16,33,64):
        a=_box(n,128,250300+n); z=_box(2*n-1,128,250400+n)
        got=interval_convolution_center_radius_middle(*a,*z)
        cs=[l+h for l,h in zip(*a)]; rs=[h-l for l,h in zip(*a)]
        cl=[l+h for l,h in zip(*z)]; rl=[h-l for l,h in zip(*z)]
        c=convolution_middle_hqz(cs,cl)
        r1=convolution_middle_hqz([abs(x) for x in cs],rl)
        r2=convolution_middle_hqz(rs,[abs(x) for x in cl])
        r3=convolution_middle_hqz(rs,rl)
        rad=[r1[i]+r2[i]+r3[i] for i in range(n)]
        assert got == ([c[i]-rad[i] for i in range(n)],[c[i]+rad[i] for i in range(n)])
        got_sq=interval_square_center_radius_range(*a,n//2,n)
        c0=[l+h for l,h in zip(*a)]; r0=[h-l for l,h in zip(*a)]
        conv=lambda x,y: convolution_range_exact(x,y,n//2,n)
        cc=conv(c0,c0); cr=conv([abs(x) for x in c0],r0); rr=conv(r0,r0)
        rad0=[2*cr[i]+rr[i] for i in range(len(cc))]
        assert got_sq == ([cc[i]-rad0[i] for i in range(len(cc))],[cc[i]+rad0[i] for i in range(len(cc))])


def _unfused_complex(ar,ai,br,bi,nlo=None,nhi=None):
    arlo,arhi=ar; ailo,aihi=ai; brlo,brhi=br; bilo,bihi=bi
    acr=[l+h for l,h in zip(arlo,arhi)]; arr=[h-l for l,h in zip(arlo,arhi)]
    aci=[l+h for l,h in zip(ailo,aihi)]; air=[h-l for l,h in zip(ailo,aihi)]
    bcr=[l+h for l,h in zip(brlo,brhi)]; brr=[h-l for l,h in zip(brlo,brhi)]
    bci=[l+h for l,h in zip(bilo,bihi)]; bir=[h-l for l,h in zip(bilo,bihi)]
    if nlo is None: conv=lambda x,y: convolution_exact(x,y,truncate=nhi)
    else: conv=lambda x,y: convolution_range_exact(x,y,nlo,nhi)
    p=conv(acr,bcr); q=conv(aci,bci); s=conv([x+y for x,y in zip(acr,aci)],[x+y for x,y in zip(bcr,bci)])
    rc=[p[i]-q[i] for i in range(len(p))]; ic=[s[i]-p[i]-q[i] for i in range(len(p))]
    rrparts=(conv([abs(x) for x in acr],brr),conv(arr,[abs(x) for x in bcr]),conv(arr,brr),
             conv([abs(x) for x in aci],bir),conv(air,[abs(x) for x in bci]),conv(air,bir))
    irparts=(conv([abs(x) for x in acr],bir),conv(arr,[abs(x) for x in bci]),conv(arr,bir),
             conv([abs(x) for x in aci],brr),conv(air,[abs(x) for x in bcr]),conv(air,brr))
    rr=[sum(v[i] for v in rrparts) for i in range(len(p))]; ir=[sum(v[i] for v in irparts) for i in range(len(p))]
    return ([rc[i]-rr[i] for i in range(len(p))],[rc[i]+rr[i] for i in range(len(p))],
            [ic[i]-ir[i] for i in range(len(p))],[ic[i]+ir[i] for i in range(len(p))])


def test_fused_complex_full_and_range_equal_unfused_formula():
    for n in (16,48):
        ar=_box(n,96,250500+n); ai=_box(n,96,250600+n)
        br=_box(n,96,250700+n); bi=_box(n,96,250800+n)
        assert complex_interval_convolution_center_radius(*ar,*ai,*br,*bi,truncate=n) == _unfused_complex(ar,ai,br,bi,None,n)
        assert complex_interval_convolution_center_radius_range(*ar,*ai,*br,*bi,n//2,n) == _unfused_complex(ar,ai,br,bi,n//2,n)
