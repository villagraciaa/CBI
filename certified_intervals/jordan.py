"""Exact Jordan-structure and Jordan-chain certificates for point matrices.

This module deliberately restricts exact Jordan claims to matrices whose entries
and the requested eigenvalue are exact Gaussian rationals.  Defectiveness is not
stable under arbitrary interval perturbations, so the package does not claim that
an inexact matrix family has a fixed Jordan form.

For N=A-lambda I, the nullities nu_j=dim ker(N^j) determine the Jordan block
sizes exactly.  The number of blocks of size at least j is nu_j-nu_{j-1}; the
number of blocks of size exactly j is the difference of consecutive counts.

A supplied Jordan chain (v0,...,v_{m-1}) is certified by exact Q(i) identities
N v0=0 and N v_j=v_{j-1}.  No floating-point tolerance enters the certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .core import Interval
from .complex import ComplexBall
from .linalg import Matrix
from ._exact_complex import (
    g, gsub, giszero, gmat_rank, gmat_pow, gmat_vec_mul, gmat_nullspace,
)


def _point_entry_g(x):
    if isinstance(x, ComplexBall):
        if x.real.lower != x.real.upper or x.imag.lower != x.imag.upper:
            raise ValueError('exact Jordan certification requires point matrix entries')
        return x.real.lower, x.imag.lower
    if isinstance(x, Interval):
        if x.lower != x.upper:
            raise ValueError('exact Jordan certification requires point matrix entries')
        return x.lower, Fraction(0)
    return g(x)


def _point_matrix_g(A):
    if isinstance(A, Matrix):
        if A.nrows != A.ncols:
            raise ValueError('Jordan certification requires a square matrix')
        return [[_point_entry_g(A[i,j]) for j in range(A.ncols)] for i in range(A.nrows)]
    rows=[list(r) for r in A]
    if not rows or any(len(r)!=len(rows) for r in rows):
        raise ValueError('Jordan certification requires a nonempty square matrix')
    return [[g(x) for x in r] for r in rows]


def _lambda_g(value):
    if isinstance(value, ComplexBall):
        if value.real.lower != value.real.upper or value.imag.lower != value.imag.upper:
            raise ValueError('exact Jordan certification requires a point eigenvalue')
        return value.real.lower, value.imag.lower
    if isinstance(value, Interval):
        if value.lower != value.upper:
            raise ValueError('exact Jordan certification requires a point eigenvalue')
        return value.lower, Fraction(0)
    return g(value)


def _shifted(A, lam):
    n=len(A)
    return [[gsub(A[i][j], lam if i==j else g(0)) for j in range(n)] for i in range(n)]


def _vector_g(v):
    out=[]
    for x in v:
        if isinstance(x, ComplexBall):
            if x.real.lower!=x.real.upper or x.imag.lower!=x.imag.upper:
                raise ValueError('Jordan chain vectors must be exact points')
            out.append((x.real.lower,x.imag.lower))
        elif isinstance(x, Interval):
            if x.lower!=x.upper:
                raise ValueError('Jordan chain vectors must be exact points')
            out.append((x.lower,Fraction(0)))
        else:
            out.append(g(x))
    return out


def _is_zero_vector(v):
    return all(giszero(x) for x in v)


@dataclass(frozen=True, slots=True)
class JordanStructureCertificate:
    eigenvalue: tuple[Fraction,Fraction]
    nullities: tuple[int,...]
    block_sizes: tuple[int,...]
    algebraic_multiplicity: int
    geometric_multiplicity: int
    defective: bool
    exact_point_matrix: bool = True


@dataclass(frozen=True, slots=True)
class JordanChainCertificate:
    eigenvalue: tuple[Fraction,Fraction]
    chain: tuple[tuple[tuple[Fraction,Fraction],...],...]
    length: int
    exact_identities: bool = True


def certify_exact_jordan_structure(A, eigenvalue):
    """Determine exact Jordan block sizes for an exact Gaussian-rational eigenvalue."""
    G=_point_matrix_g(A); n=len(G); lam=_lambda_g(eigenvalue); N=_shifted(G,lam)
    nullities=[0]
    power=None
    for j in range(1,n+1):
        power = N if j==1 else gmat_pow(N,j)
        nullities.append(n-gmat_rank(power))
    alg=nullities[-1]
    if alg==0:
        raise ValueError('requested value is not an eigenvalue of the exact matrix')
    # Stabilization at N^n is guaranteed in finite dimension.
    bge=[0]*(n+2)
    for j in range(1,n+1):
        bge[j]=nullities[j]-nullities[j-1]
    blocks=[]
    for j in range(1,n+1):
        exact=bge[j]-bge[j+1]
        if exact<0:
            raise ArithmeticError('nullity sequence violates Jordan monotonicity')
        blocks.extend([j]*exact)
    blocks=tuple(sorted(blocks,reverse=True))
    if sum(blocks)!=alg or len(blocks)!=nullities[1]:
        raise ArithmeticError('Jordan block accounting failed')
    return JordanStructureCertificate(
        lam,tuple(nullities[1:]),blocks,alg,nullities[1],any(s>1 for s in blocks)
    )


def certify_exact_jordan_chain(A, eigenvalue, chain):
    """Certify a supplied Jordan chain exactly over Q(i)."""
    G=_point_matrix_g(A); n=len(G); lam=_lambda_g(eigenvalue); N=_shifted(G,lam)
    vecs=[_vector_g(v) for v in chain]
    if not vecs or any(len(v)!=n for v in vecs):
        raise ValueError('chain must contain nonempty vectors of matrix dimension')
    if _is_zero_vector(vecs[0]):
        raise ValueError('Jordan eigenvector must be nonzero')
    if not _is_zero_vector(gmat_vec_mul(N,vecs[0])):
        raise ArithmeticError('first vector is not an exact eigenvector')
    for j in range(1,len(vecs)):
        lhs=gmat_vec_mul(N,vecs[j])
        if any(not giszero(gsub(lhs[i],vecs[j-1][i])) for i in range(n)):
            raise ArithmeticError(f'chain identity failed at generalized vector {j}')
    # Exact chain identities imply linear independence, but verify rank as an
    # independent algebraic sanity check.
    cols=[[vecs[j][i] for j in range(len(vecs))] for i in range(n)]
    if gmat_rank(cols)!=len(vecs):
        raise ArithmeticError('certified Jordan chain is unexpectedly dependent')
    return JordanChainCertificate(lam,tuple(tuple(v) for v in vecs),len(vecs),True)


def _chain_from_top(N,top,length):
    # Return v0,...,v_{length-1} from a top generalized vector.
    powers=[]; cur=top
    powers.append(cur)
    for _ in range(1,length):
        cur=gmat_vec_mul(N,cur)
        powers.append(cur)
    # powers = top, N top, ..., reverse to eigenvector-first ordering
    return list(reversed(powers))


def find_exact_jordan_chains(A,eigenvalue):
    """Construct and certify a Jordan basis for small exact point matrices.

    Candidate top vectors are selected from exact nullspace bases.  The routine
    is deterministic and intended as a reference algorithm, not a large-matrix
    production Jordan solver.
    """
    G=_point_matrix_g(A); n=len(G); lam=_lambda_g(eigenvalue); N=_shifted(G,lam)
    structure=certify_exact_jordan_structure(A,eigenvalue)
    selected_vectors=[]
    chains=[]
    for length in sorted(set(structure.block_sizes),reverse=True):
        need=structure.block_sizes.count(length)
        ker=gmat_nullspace(gmat_pow(N,length))
        # Deterministic candidate expansion.  Basis vectors are sufficient in
        # common RREF bases; pair sums make the generator robust to a poor basis.
        candidates=list(ker)
        for i in range(len(ker)):
            for j in range(i):
                candidates.append([tuple(ker[i][q][t]+ker[j][q][t] for t in (0,1)) for q in range(n)])
        got=0
        for top in candidates:
            if got>=need: break
            ch=_chain_from_top(N,top,length)
            if _is_zero_vector(ch[0]):
                continue
            trial=selected_vectors+ch
            mat=[[trial[j][i] for j in range(len(trial))] for i in range(n)]
            if gmat_rank(mat)!=len(trial):
                continue
            try:
                cert=certify_exact_jordan_chain(A,eigenvalue,ch)
            except (ValueError,ArithmeticError):
                continue
            chains.append(cert); selected_vectors.extend(ch); got+=1
        if got!=need:
            raise ArithmeticError('failed to construct a complete exact Jordan basis')
    if len(selected_vectors)!=structure.algebraic_multiplicity:
        raise ArithmeticError('constructed Jordan chains do not span generalized eigenspace')
    return structure,tuple(chains)


__all__=[
    'JordanStructureCertificate','JordanChainCertificate',
    'certify_exact_jordan_structure','certify_exact_jordan_chain','find_exact_jordan_chains',
]
