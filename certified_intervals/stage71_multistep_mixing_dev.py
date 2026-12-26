"""Exact finite homogeneous Markov mixing, not a statistical inference result.
Integer matrix powers and outward dyadic dynamic programming. Logical memory
and arithmetic-operation budgets exclude interpreter/allocator and caller data.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from math import lcm, gcd
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_multiscale_dev import _transition_counts


@dataclass(frozen=True, slots=True)
class MultistepMarkovMixingDEVResult:
    block_lengths: tuple
    contractions: tuple
    steps: int
    bits: int
    tv_bound: F
    unique_stationary: bool
    stationary_candidate_error: F | None


def _square(a, d):
    """Exact nonnegative integer matrix square, reduce common factor."""
    columns = tuple(zip(*a))
    out = tuple(tuple(sum(x*y for x, y in zip(row, col) if x and y)
                      for col in columns) for row in a)
    den = d*d
    g = den
    for row in out:
        for x in row:
            g = gcd(g, x)
            if g == 1:
                return out, den
    return tuple(tuple(x//g for x in row) for row in out), den//g


def _contraction(a, d):
    overlap = d
    for i, row in enumerate(a):
        for other in a[:i]:
            overlap = min(overlap, sum(min(x,y) for x,y in zip(row,other)))
            if overlap == 0:
                return F(1)
    return F(d-overlap,d)


def multistep_markov_mixing_dev(counts, steps, *, max_block=8, bits=128,
                                stationary_counts=None, max_power_bits=65536,
                                max_workspace_bytes=_CAP, max_work=100_000_000):
    """Known exact row-normalized integer transition counts, 1..128 states.
    Check P^(1,2,4,...,max_block), max_block a power of two <=64.
    Bound TV to every stationary law at `steps` (0..4096), and optionally
    candidate error using each contracting block. A strict contraction of
    any power implies uniqueness for P, including reducible chains.
    DP uses ceil at every fixed-point product; never underestimate.
    No claim of exact optimum among arbitrary powers, or empirical confidence.
    """
    t = _nat(steps,0,4096); b = _nat(bits,8,4096)
    k = _nat(max_block,1,64); capbits = _nat(max_power_bits,1,1_048_576)
    if k & (k-1):
        raise ValueError('max_block must be a power of two')
    a, totals = _transition_counts(counts,max_workspace_bytes,max_work)
    n = len(a); levels = k.bit_length(); work = _nat(max_work,1)
    if (2*levels+1)*n**3 + levels*t > work:
        raise ValueError('multistep Markov work admission exceeded')
    d = lcm(*totals)
    base = 65536+2048*n*n+16*(t+1)*(128+(b+7)//8)+levels*4096
    def admit(power_bits):
        if power_bits>capbits:
            raise ValueError('Markov power integer precision cap')
        # Three integer matrices plus transpose references, reduction copies,
        # temporary products and retained rational coefficients/residuals.
        _guard(max_workspace_bytes,base+8*n*n*(256+2*((power_bits+7)//8))+16*levels*(512+2*((power_bits+7)//8)))
    admit(d.bit_length())
    a = tuple(tuple(x*(d//r) for x in row) for row,r in zip(a,totals))
    s = None
    if stationary_counts is not None:
        s = tuple(_nat(x,0,(1<<256)-1) for x in islice(iter(stationary_counts),n+1))
        if len(s)!=n or not sum(s):
            raise ValueError('invalid stationary candidate counts')
    lengths=[]; contractions=[]; error=None
    for j in range(levels):
        length=1<<j
        if j:
            # Conservative bit bound before allocating products; may reject
            # even if common-factor reduction would have made the power small.
            admit(2*d.bit_length())
            a,d=_square(a,d)
        tau=_contraction(a,d)
        lengths.append(length);contractions.append(tau)
        if s is not None and tau<1:
            residual=F(sum(abs(sum(s[i]*a[i][col] for i in range(n))-s[col]*d) for col in range(n)),2*sum(s)*d)
            bound=min(F(1),residual/(1-tau))
            error=bound if error is None else min(error,bound)
    scale=1<<b
    up=tuple((x.numerator*scale+x.denominator-1)//x.denominator for x in contractions)
    dp=[scale]+[0]*t
    for i in range(1,t+1):
        dp[i]=min((dp[i-l]*u+scale-1)//scale for l,u in zip(lengths,up) if l<=i)
    return MultistepMarkovMixingDEVResult(tuple(lengths),tuple(contractions),t,b,F(dp[t],scale),min(contractions)<1,error)


def verify_multistep_markov_mixing_dev(counts, result, *, stationary_counts=None,
                                       max_power_bits=65536, max_workspace_bytes=_CAP,
                                       max_work=100_000_000):
    """Deterministic exact replay, not a separate arithmetic implementation."""
    if type(result) is not MultistepMarkovMixingDEVResult:
        return False
    if (type(result.steps) is not int or type(result.bits) is not int or
        type(result.block_lengths) is not tuple or not result.block_lengths or
        any(type(x) is not int for x in result.block_lengths) or
        type(result.contractions) is not tuple or
        any(type(x) is not F for x in result.contractions) or
        type(result.tv_bound) is not F or type(result.unique_stationary) is not bool or
        (result.stationary_candidate_error is not None and type(result.stationary_candidate_error) is not F)):
        return False
    try:
        return result==multistep_markov_mixing_dev(counts,result.steps,max_block=result.block_lengths[-1],bits=result.bits,stationary_counts=stationary_counts,max_power_bits=max_power_bits,max_workspace_bytes=max_workspace_bytes,max_work=max_work)
    except (TypeError,ValueError,MemoryError,OverflowError):
        return False
