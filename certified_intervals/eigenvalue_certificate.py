"""Exact binary64 Hermitian eigenvalue enclosures via rational inertia.
Opt-in reference certificate; cubic rational arithmetic per shift.
"""
from fractions import Fraction as F
import numpy as np

# Complex rational pairs, avoiding conversion back to floating point.
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def neg(a): return (-a[0],-a[1])
def mul(a,b): return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def conj(a): return (a[0],-a[1])
def divreal(a,b): return (a[0]/b,a[1]/b)
def exact_matrix(A):
    a=np.asarray(A)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or a.dtype.kind not in 'biufc' or not np.isfinite(a).all(): raise ValueError('finite square numeric matrix required')
    if not np.array_equal(a,a.conj().T): raise ValueError('exact Hermitian input required')
    return [[(F(float(x.real)),F(float(x.imag))) for x in row] for row in a.astype(np.complex128)]

def inertia(M, shift):
    """Counts negative, zero, positive eigenvalues of M-shift I."""
    B=[row.copy() for row in M]; n=len(B); minus=plus=zero=0
    for i in range(n): B[i][i]=add(B[i][i],(-shift,F(0)))
    while B:
        n=len(B); k=next((i for i in range(n) if B[i][i][0]),None)
        if k is None:
            pair=next(((i,j) for i in range(n) for j in range(i+1,n) if B[i][j]!=(0,0)),None)
            if pair is None: zero+=n; break
            i,j=pair; order=[i,j]+[k for k in range(n) if k not in pair]
            B=[[B[i][j] for j in order] for i in order]; c=B[0][1]; norm=mul(c,conj(c))[0]
            # inverse of [[0,c],[conj(c),0]]
            B=[[add(B[i][j],neg(divreal(add(mul(mul(B[i][0],c),B[1][j]),mul(mul(B[i][1],conj(c)),B[0][j])),norm))) for j in range(2,n)] for i in range(2,n)]
            minus+=1; plus+=1
        else:
            order=[k]+[i for i in range(n) if i!=k]; B=[[B[i][j] for j in order] for i in order]; p=B[0][0][0]
            minus+=p<0; plus+=p>0
            B=[[add(B[i][j],neg(divreal(mul(B[i][0],B[0][j]),p))) for j in range(1,n)] for i in range(1,n)]
    return minus,zero,plus

def eigenvalue_enclosures(A, *, atol=1e-12, max_steps=256, max_dimension=64):
    """Sorted rational closed intervals, including multiplicities; raise on cap.
    Certifies the binary64 conversion of A, not uncertain input intervals.
    """
    M=exact_matrix(A); n=len(M); tol=F(atol)
    if tol<=0 or max_steps<1 or n>max_dimension: raise ValueError('invalid tolerance or resource cap')
    if not n: return []
    R=max(sum(abs(x)+abs(y) for x,y in row) for row in M)+tol
    result=[None]*n; stack=[(-R,R,0,n,0)]
    while stack:
        lo,hi,i,j,depth=stack.pop()
        if hi-lo<=tol:
            result[i:j]=[(lo,hi)]*(j-i); continue
        if depth>=max_steps: raise ArithmeticError('inertia subdivision cap reached')
        mid=(lo+hi)/2; negcount,z,_=inertia(M,mid)
        a=max(i,min(j,negcount)); b=max(a,min(j,negcount+z))
        result[a:b]=[(mid,mid)]*(b-a)
        if i<a: stack.append((lo,mid,i,a,depth+1))
        if b<j: stack.append((mid,hi,b,j,depth+1))
    return result
