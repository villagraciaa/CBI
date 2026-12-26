"""Exact finite dyadic Haar analysis and best-k orthogonal truncation, CPU DEV.
Input samples are exact rational numbers; energies use the unweighted discrete
Euclidean norm. No continuous-function or statistical inference is implied.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from itertools import islice
from .combinatorial_dev import _CAP, _nat, _guard

@dataclass(frozen=True, slots=True)
class HaarMultiscaleDEVResult:
    denominator: int
    total: int
    details: tuple[tuple[int, ...], ...]  # finest to coarsest, signed block sums
    retained: tuple[int, ...]  # flattened detail indices, sorted
    scale_energy: tuple[Fraction, ...]
    mean_energy: Fraction
    squared_error: Fraction
    max_error: Fraction
    approximation: tuple[Fraction, ...]


def _prepare(samples, keep, cap, work):
    n = _nat(len(samples), 1, 262144)
    if n & (n-1): raise ValueError('power-of-two sample count required')
    k = _nat(keep, 0, n-1)
    j = n.bit_length()-1
    if 32*n+2*n*j > _nat(work, 1): raise ValueError('Haar work admission exceeded')
    _guard(cap, 65536+3072*n)
    a=[]; den=1
    for x in islice(iter(samples),n+1):
        if isinstance(x,bool) or not isinstance(x,(int,Fraction)): raise TypeError('exact rational samples required')
        x=Fraction(x)
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>256: raise ValueError('sample precision cap')
        den=lcm(den,x.denominator)
        if den.bit_length()>512: raise ValueError('common denominator precision cap')
        a.append(x)
    if len(a)!=n: raise ValueError('sample count changed')
    return tuple(x.numerator*(den//x.denominator) for x in a),den,k


def _select(details,n,k):
    # Integer scores have common denominator n*den**2.
    scores=[]
    for j,row in enumerate(details,1):
        scores.extend(d*d*(n>>j) for d in row)
    # Stable tie-breaking: smallest flattened index first.
    kept=tuple(sorted(sorted(range(n-1),key=scores.__getitem__,reverse=True)[:k])) if 0<k<n-1 else tuple(range(k))
    return kept,scores


def haar_multiscale_dev(samples, keep, *, max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact Haar detail energies and best-k approximation, always retaining DC.
    keep counts detail coefficients, including zero if required. Ties favor
    smaller flattened index (finest level first). Logical budgets, not RSS.
    """
    a,den,k=_prepare(samples,keep,max_workspace_bytes,max_work);n=len(a)
    row=a; details=[]
    while len(row)>1:
        details.append(tuple(row[i]-row[i+1] for i in range(0,len(row),2)))
        row=tuple(row[i]+row[i+1] for i in range(0,len(row),2))
    details=tuple(details);total=row[0];kept,scores=_select(details,n,k)
    chosen=set(kept);scale=den*den*n; energies=[];off=0
    # Difference array: add retained basis amplitudes on their two half-blocks.
    delta=[0]*(n+1);discarded=0
    for j,row in enumerate(details,1):
        width=1<<j;half=width>>1;factor=n>>j
        energies.append(Fraction(sum(scores[off:off+len(row)]),scale))
        for i,d in enumerate(row):
            if off+i in chosen:
                v=d*factor;b=i*width
                delta[b]+=v;delta[b+half]-=2*v;delta[b+width]+=v
            else: discarded+=scores[off+i]
        off+=len(row)
    approx=[];value=total;err=0
    for i,x in enumerate(a):
        value+=delta[i];approx.append(Fraction(value,den*n));err=max(err,abs(x*n-value))
    return HaarMultiscaleDEVResult(den,total,details,kept,tuple(energies),Fraction(total*total,scale),Fraction(discarded,scale),Fraction(err,den*n),tuple(approx))


def verify_haar_multiscale_dev(samples,result,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Independent prefix-sum coefficient replay and inverse Haar reconstruction.
    Check retained optimality by exact score ordering, and actual error energy.
    Invalid certificates return False; resource admission errors propagate.
    """
    if type(result) is not HaarMultiscaleDEVResult:return False
    n = _nat(len(samples),1,262144)
    if n & (n-1):raise ValueError('power-of-two sample count required')
    if type(result.retained) is not tuple or len(result.retained)>=n:return False
    if type(result.details) is not tuple or len(result.details)!=n.bit_length()-1:return False
    if any(type(row) is not tuple or len(row)!=n>>(j+1) for j,row in enumerate(result.details)):return False
    if type(result.approximation) is not tuple or len(result.approximation)!=n:return False
    if type(result.scale_energy) is not tuple or len(result.scale_energy)!=len(result.details):return False
    if any(type(i) is not int for i in result.retained):return False
    if type(result.denominator) is not int or type(result.total) is not int:return False
    if type(result.details) is not tuple or any(type(r) is not tuple or any(type(x) is not int for x in r) for r in result.details):return False
    if any(type(r) is not tuple or any(type(x) is not Fraction for x in r) for r in (result.scale_energy,result.approximation)):return False
    if any(type(x) is not Fraction for x in (result.mean_energy,result.squared_error,result.max_error)):return False
    if len(result.retained)>len(samples)-1:return False
    a,den,k=_prepare(samples,len(result.retained),max_workspace_bytes,max_work);n=len(a)
    if result.denominator!=den or len(result.approximation)!=n:return False
    prefix=[0]
    for x in a:prefix.append(prefix[-1]+x)
    if result.total!=prefix[-1]:return False
    details=[];scores=[];energies=[];offsets=[]
    for j in range(1,n.bit_length()):
        w=1<<j;h=w>>1;offsets.append(len(scores))
        row=tuple(2*prefix[i+h]-prefix[i]-prefix[i+w] for i in range(0,n,w))
        details.append(row);scores.extend(d*d*(n//w) for d in row)
        energies.append(Fraction(sum(d*d for d in row),den*den*w))
    if tuple(details)!=result.details or tuple(energies)!=result.scale_energy:return False
    if result.mean_energy!=Fraction(prefix[-1]**2,den*den*n):return False
    kept=result.retained
    if tuple(sorted(set(kept)))!=kept or any(i<0 or i>=n-1 for i in kept):return False
    chosen=set(kept)
    if 0<k<n-1:
        if min((scores[i],-i) for i in kept)<max((scores[i],-i) for i in range(n-1) if i not in chosen):return False
    # Inverse tree with integer units 1/(den*n), avoiding rational roundoff.
    row=[prefix[-1]]
    for j in range(len(details)-1,-1,-1):
        nxt=[];factor=n>>(j+1);off=offsets[j]
        for i,v in enumerate(row):
            d=details[j][i]*factor if off+i in chosen else 0
            nxt.extend((v+d,v-d))
        row=nxt
    if any(Fraction(v,den*n)!=x for v,x in zip(row,result.approximation)):return False
    errors=[x*n-v for x,v in zip(a,row)]
    e2=Fraction(sum(e*e for e in errors),(den*n)**2)
    return (result.squared_error==e2==Fraction(sum(s for i,s in enumerate(scores) if i not in chosen),den*den*n)
            and result.max_error==Fraction(max(map(abs,errors)),den*n)
            and sum(energies)+result.mean_energy==Fraction(sum(x*x for x in a),den*den))
