"""Exact polynomial jump expansion. Reconstructed DEV87 candidate, not hardware certified."""
from fractions import Fraction as F
from itertools import islice
from math import comb
from .combinatorial_dev import _CAP, _guard, _nat
from .stage71_network_dynamics_dev import _bounded
from .stage71_hybrid_extensions_dev import _rational
from .stage71_time_quantum_dev import _polynomial_lindblad_action


def variable_jump_lindblad_enclosure_dev(density, hamiltonian_controls, jump_controls, time, *, dimension, degree, rate_controls=None, hbar=1, bits=128, tolerance=F(1,10**12), max_jumps=4, max_terms=2048, max_segments=4096, max_rational_bits=16384, max_work=100_000_000, max_workspace_bytes=_CAP):
    """All controls have common Bernstein degree 0..5; jump_controls is jump-major.
    Rate controls, if supplied, are control-major, nonnegative. Without them rates=1.
    Exact polarization expresses D(L(x)) using a finite fixed-jump basis. Signed
    internal coefficients are permitted ONLY for this constructed physical model.
    The result's degree is the expanded generator degree, not the input degree.
    Work and workspace are logical admission bounds, not measured resource usage.
    """
    n=_nat(dimension,1,4);d=_nat(degree,0,5);jcap=_nat(max_jumps,0,4)
    limit=_nat(max_work,1);rb=_nat(max_rational_bits,256,65536)
    # Conservative preprocessing count/size admission; actual solver separately admits its workspace.
    count=jcap*(d+1)*(d+2)//2;D=d*(3 if rate_controls is not None else 2)
    prework=16*(n*n*(D+1)*(d+1)+count*(D+1)*(d+1))
    if prework>=limit:raise ValueError('variable jump preprocessing work admission')
    prebytes=65536+ (count*n*n+(D+1)*(count+n*n)+(jcap+1)*(d+1)*n*n)*1024
    _guard(max_workspace_bytes,prebytes)
    def parse(z):
        return tuple(_rational(x) for x in z) if isinstance(z,tuple) and len(z)==2 else (_rational(z),F(0))
    def mat(a):return tuple(tuple(parse(x) for x in _bounded(row,n)) for row in _bounded(a,n))
    def add(A,B):return tuple(tuple((_rational(x[0]+y[0]),_rational(x[1]+y[1])) for x,y in zip(a,b)) for a,b in zip(A,B))
    H=tuple(mat(a) for a in _bounded(hamiltonian_controls,d+1))
    J=tuple(tuple(mat(a) for a in _bounded(j,d+1)) for j in islice(iter(jump_controls),jcap+1))
    if len(J)>jcap:raise ValueError('jump count cap')
    R=None if rate_controls is None else tuple(tuple(_rational(x) for x in _bounded(row,len(J))) for row in _bounded(rate_controls,d+1))
    if R is not None and any(x<0 for row in R for x in row):raise ValueError('nonnegative Bernstein rate controls required')
    # Degree elevation: b_{d,i} = sum_k choose(d,i) choose(D-d,k-i)/choose(D,k) b_{D,k}.
    elevated=[]
    for k in range(D+1):
        weights=[(i,F(comb(d,i)*comb(D-d,k-i),comb(D,k))) for i in range(max(0,k-(D-d)),min(d,k)+1)]
        elevated.append(tuple(tuple(tuple(_rational(sum(w*H[i][a][b][c] for i,w in weights)) for c in range(2)) for b in range(n)) for a in range(n)))
    fixed=[];cols=[]
    for r,L in enumerate(J):
        base=len(fixed);fixed.extend(L);cols.extend([[F(0)]*(D+1) for _ in L])
        for i in range(d+1):
            for j in range(i,d+1):
                coeff=[F(0)]*(D+1)
                if R is None:
                    coeff[i+j]=F(comb(d,i)*comb(d,j),comb(D,i+j))
                else:
                    for l in range(d+1):coeff[i+j+l]+=F(comb(d,i)*comb(d,j)*comb(d,l),comb(D,i+j+l))*R[l][r]
                if i==j:
                    for k,a in enumerate(coeff):cols[base+i][k]+=a
                else:
                    # D(A+B)-D(A)-D(B) is the Hermitian cross term, including both orientations.
                    fixed.append(add(L[i],L[j]));cols.append(coeff)
                    for k,a in enumerate(coeff):cols[base+i][k]-=a;cols[base+j][k]-=a
    rows=tuple(tuple(_rational(col[k]) for col in cols) for k in range(D+1))
    return _polynomial_lindblad_action(density,elevated,fixed,rows,time,dimension=n,degree=D,hbar=hbar,bits=bits,tolerance=tolerance,max_jumps=len(fixed),max_terms=max_terms,max_segments=max_segments,max_rational_bits=rb,max_work=limit-prework,max_workspace_bytes=max_workspace_bytes-prebytes,_constructed_physical=True)
