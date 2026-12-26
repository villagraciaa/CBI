"""Optional in-process performance calibration for certified kernels.

Calibration never changes mathematical semantics.  It only selects among exact
integer kernels or among independently certified series algorithms.  The
profile is process-local and is not written to disk automatically, preserving
reproducible default behavior unless the caller explicitly activates tuning.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from time import perf_counter
from fractions import Fraction
import json


def _size_bucket(n: int) -> int:
    n=max(1,int(n)); return 1 << (n.bit_length()-1)


def _bit_bucket(bits: int) -> int:
    b=max(1,int(bits))
    for x in (32,64,128,256,512,1024,2048,4096):
        if b<=x:return x
    return 8192


PROFILE_SCHEMA_VERSION = 1


def _encode_tuple_map(mapping):
    """Canonical JSON-safe representation for tuple-keyed profile maps."""
    rows=[]
    for key,value in mapping.items():
        if not isinstance(key, tuple) or not key or not all(isinstance(x, int) and not isinstance(x, bool) and x>0 for x in key):
            raise TypeError("profile override keys must be positive-integer tuples")
        rows.append({"key": list(key), "value": value})
    rows.sort(key=lambda row: tuple(row["key"]))
    return rows


def _decode_tuple_map(rows, *, name, value_type=None):
    if not isinstance(rows, list):
        raise TypeError(f"{name} must be a list")
    out={}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"key", "value"}:
            raise ValueError(f"invalid {name} entry")
        key=row["key"]; value=row["value"]
        if not isinstance(key, list) or not key or not all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in key):
            raise ValueError(f"invalid {name} key")
        if value_type is not None and not isinstance(value, value_type):
            raise ValueError(f"invalid {name} value")
        out[tuple(key)]=value
    return out


@dataclass
class PerformanceProfile:
    convolution_overrides: dict = field(default_factory=dict)
    matrix_overrides: dict = field(default_factory=dict)
    matrix_shape_overrides: dict = field(default_factory=dict)
    series_thresholds: dict = field(default_factory=dict)
    interval_matrix_midrad_min_dim: int = 12
    interval_matrix_midrad_ratio_den: int = 8
    interval_matrix_whole_signknown_overrides: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def as_dict(self):
        """Historical Python-native representation. Tuple keys are preserved."""
        return asdict(self)

    def to_serializable_dict(self):
        """Return the canonical versioned JSON-safe persistence representation."""
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "convolution_overrides": _encode_tuple_map(self.convolution_overrides),
            "matrix_overrides": _encode_tuple_map(self.matrix_overrides),
            "matrix_shape_overrides": _encode_tuple_map(self.matrix_shape_overrides),
            "series_thresholds": dict(sorted(self.series_thresholds.items())),
            "interval_matrix_midrad_min_dim": int(self.interval_matrix_midrad_min_dim),
            "interval_matrix_midrad_ratio_den": int(self.interval_matrix_midrad_ratio_den),
            "interval_matrix_whole_signknown_overrides": _encode_tuple_map(self.interval_matrix_whole_signknown_overrides),
            "metadata": self.metadata,
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_serializable_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_serializable_dict(cls, data):
        if not isinstance(data, dict):
            raise TypeError("profile data must be a dict")
        if data.get("schema_version") != PROFILE_SCHEMA_VERSION:
            raise ValueError("unsupported PerformanceProfile schema_version")
        expected={
            "schema_version", "convolution_overrides", "matrix_overrides",
            "matrix_shape_overrides", "series_thresholds",
            "interval_matrix_midrad_min_dim", "interval_matrix_midrad_ratio_den",
            "interval_matrix_whole_signknown_overrides", "metadata",
        }
        if set(data) != expected:
            raise ValueError("invalid PerformanceProfile fields")
        thresholds=data["series_thresholds"]
        if not isinstance(thresholds, dict) or not all(isinstance(k,str) and isinstance(v,int) and not isinstance(v,bool) and v>0 for k,v in thresholds.items()):
            raise ValueError("invalid series_thresholds")
        md=data["metadata"]
        if not isinstance(md, dict):
            raise ValueError("metadata must be a dict")
        dim=data["interval_matrix_midrad_min_dim"]; den=data["interval_matrix_midrad_ratio_den"]
        if not isinstance(dim,int) or isinstance(dim,bool) or dim<1:
            raise ValueError("interval_matrix_midrad_min_dim must be positive")
        if not isinstance(den,int) or isinstance(den,bool) or den<1:
            raise ValueError("interval_matrix_midrad_ratio_den must be positive")
        conv=_decode_tuple_map(data["convolution_overrides"], name="convolution_overrides", value_type=str)
        mat=_decode_tuple_map(data["matrix_overrides"], name="matrix_overrides", value_type=str)
        shape=_decode_tuple_map(data["matrix_shape_overrides"], name="matrix_shape_overrides", value_type=str)
        whole=_decode_tuple_map(data["interval_matrix_whole_signknown_overrides"], name="interval_matrix_whole_signknown_overrides", value_type=bool)
        return cls(
            convolution_overrides=conv, matrix_overrides=mat, matrix_shape_overrides=shape,
            series_thresholds=dict(thresholds), interval_matrix_midrad_min_dim=dim,
            interval_matrix_midrad_ratio_den=den,
            interval_matrix_whole_signknown_overrides=whole, metadata=dict(md),
        )

    @classmethod
    def from_json(cls, text):
        if not isinstance(text, str):
            raise TypeError("profile JSON must be text")
        return cls.from_serializable_dict(json.loads(text))


_ACTIVE_PROFILE: PerformanceProfile | None = None


def get_active_profile():
    return _ACTIVE_PROFILE


def set_active_profile(profile: PerformanceProfile | None):
    global _ACTIVE_PROFILE
    if profile is not None and not isinstance(profile,PerformanceProfile):
        raise TypeError('expected PerformanceProfile or None')
    _ACTIVE_PROFILE=profile
    return profile


def clear_active_profile():
    return set_active_profile(None)


def convolution_override(na,nb,bits):
    p=_ACTIVE_PROFILE
    if p is None:return None
    key=(_size_bucket(max(na,nb)),_size_bucket(min(na,nb)),_bit_bucket(bits))
    return p.convolution_overrides.get(key)


def matrix_override(nr,inner,nc,bits):
    p=_ACTIVE_PROFILE
    if p is None:return None
    # New shape-specific overrides avoid transferring a square calibration to
    # a rectangular GEMM that happens to share legacy power-of-two buckets.
    skey=(_whole_signknown_shape_bucket(nr),_whole_signknown_shape_bucket(inner),
          _whole_signknown_shape_bucket(nc),_whole_signknown_bit_bucket(bits))
    if p.matrix_shape_overrides:
        # Profiles produced by 0.24+ are shape-specific.  Do not fall through
        # to legacy power-of-two buckets because 64 and 96, for example, would
        # otherwise alias despite having different integer-GEMM crossovers.
        return p.matrix_shape_overrides.get(skey)
    # Legacy/manual profiles remain supported.  Historical calibration only
    # measured square matrices, so legacy overrides are square-only.
    if nr!=inner or inner!=nc:return None
    key=(_size_bucket(nr),_size_bucket(inner),_size_bucket(nc),_bit_bucket(bits))
    return p.matrix_overrides.get(key)


def series_threshold(name,default):
    p=_ACTIVE_PROFILE
    if p is None:return int(default)
    return int(p.series_thresholds.get(name,default))


def _whole_signknown_shape_bucket(n: int) -> int:
    n=max(1,int(n))
    return 16*((n+15)//16)


def _whole_signknown_bit_bucket(bits: int) -> int:
    b=max(1,int(bits))
    return 32*((b+31)//32)


def whole_signknown_override(nr,inner,nc,bits):
    p=_ACTIVE_PROFILE
    if p is None:return None
    key=(_whole_signknown_shape_bucket(nr),_whole_signknown_shape_bucket(inner),
         _whole_signknown_shape_bucket(nc),_whole_signknown_bit_bucket(bits))
    v=p.interval_matrix_whole_signknown_overrides.get(key)
    return None if v is None else bool(v)


def interval_midrad_policy(default_dim=12, default_den=8):
    p=_ACTIVE_PROFILE
    if p is None:return int(default_dim),int(default_den)
    return int(p.interval_matrix_midrad_min_dim),int(p.interval_matrix_midrad_ratio_den)


def _median_time(fn,repeats):
    vals=[]
    for _ in range(max(1,repeats)):
        t=perf_counter(); fn(); vals.append(perf_counter()-t)
    vals.sort(); return vals[len(vals)//2]


def _paired_median_times(fn_a,fn_b,repeats):
    """Median timings with alternating call order to suppress host drift."""
    fn_a(); fn_b()
    aa=[]; bb=[]
    for i in range(max(1,repeats)):
        if i & 1:
            t=perf_counter(); fn_b(); bb.append(perf_counter()-t)
            t=perf_counter(); fn_a(); aa.append(perf_counter()-t)
        else:
            t=perf_counter(); fn_a(); aa.append(perf_counter()-t)
            t=perf_counter(); fn_b(); bb.append(perf_counter()-t)
    aa.sort(); bb.sort()
    return aa[len(aa)//2],bb[len(bb)//2]


def calibrate_performance(*, quick=True, repeats=1, activate=True):
    """Benchmark representative workloads and return a verified profile.

    Candidate methods are accepted into the profile only after exact equality
    with the corresponding classical/reference result.  Series thresholds are
    chosen only after both methods complete successfully on the same input.
    The routine intentionally performs no persistent file I/O.
    """
    from .fast_convolution import (
        convolution_schoolbook, convolution_karatsuba, convolution_toom3,
        convolution_kronecker, convolution_ntt,
    )
    from .fast_matrix import (
        matmul_classical_int, matmul_waksman_int, matmul_strassen_int,
        interval_matmul_block_hull_raw, interval_matmul_signknown_hull_raw,
        _matrix_max_bits,
    )
    from .series import Series

    prof=PerformanceProfile()
    conv_sizes=(64,256,1024) if quick else (48,64,96,128,256,512,1024,4096,16384)
    bit_sizes=(32,128,512) if quick else (32,64,128,256,512,1024)
    for n in conv_sizes:
        for bits in bit_sizes:
            mask=(1<<bits)-1
            a=[(((i*6364136223846793005+17)&mask) - (mask>>1)) for i in range(n)]
            b=[(((i*1442695040888963407+29)&mask) - (mask>>1)) for i in range(n)]
            # Classical reference is intentionally skipped at very large n.
            ref=convolution_schoolbook(a,b) if n<=256 else convolution_karatsuba(a,b)
            candidates=[]
            methods=(('karatsuba',lambda:convolution_karatsuba(a,b)),
                     ('toom3',lambda:convolution_toom3(a,b)),
                     ('kronecker',lambda:convolution_kronecker(a,b)))
            if n>=8192 and bits<=64:
                methods += (('ntt',lambda:convolution_ntt(a,b)),)
            for name,fn in methods:
                try:
                    out=fn()
                    if out!=ref: continue
                    candidates.append((_median_time(fn,repeats),name))
                except (ArithmeticError,OverflowError,ValueError):
                    pass
            if candidates:
                best=min(candidates)[1]
                prof.convolution_overrides[(_size_bucket(n),_size_bucket(n),_bit_bucket(bits))]=best

    matrix_cases=((16,1024),(32,512),(64,256)) if quick else ((12,1024),(16,1024),(24,1024),(32,512),(64,256),(128,128),(128,512))
    for n,bits in matrix_cases:
        mask=(1<<bits)-1
        A=[[(((i*31+j*17+3)*6364136223846793005)&mask)-(mask>>1) for j in range(n)] for i in range(n)]
        B=[[(((i*13+j*29+7)*1442695040888963407)&mask)-(mask>>1) for j in range(n)] for i in range(n)]
        ref=matmul_classical_int(A,B)
        candidates=[(_median_time(lambda:matmul_classical_int(A,B),repeats),'classical')]
        if n<=24:
            w=matmul_waksman_int(A,B)
            if w==ref:candidates.append((_median_time(lambda:matmul_waksman_int(A,B),repeats),'waksman'))
        if n&(n-1)==0 and n>=32:
            st=matmul_strassen_int(A,B,threshold=max(16,n//2))
            if st==ref:candidates.append((_median_time(lambda:matmul_strassen_int(A,B,threshold=max(16,n//2)),repeats),'strassen'))
        best=min(candidates)[1]
        prof.matrix_overrides[(_size_bucket(n),_size_bucket(n),_size_bucket(n),_bit_bucket(bits))]=best
        prof.matrix_shape_overrides[(_whole_signknown_shape_bucket(n),_whole_signknown_shape_bucket(n),
                                     _whole_signknown_shape_bucket(n),_whole_signknown_bit_bucket(bits))]=best

    # Per-host whole-matrix sign-known interval GEMM crossovers.  The
    # profile can both broaden and narrow the frozen deterministic gate, but a
    # decision is recorded only after the whole-matrix result is exactly equal
    # to an explicit tiled reference.  A 10% timing margin avoids noisy flips.
    whole_verified=0; whole_recorded=0
    interval_cases = (
        ((32,32,32),320), ((64,64,64),320)
    ) if quick else (
        ((32,32,32),256), ((64,64,64),256), ((96,96,96),256),
        ((32,32,32),320), ((64,64,64),320), ((96,96,96),320),
        ((64,64,64),384), ((96,96,96),384), ((128,128,128),384),
        ((64,64,64),512), ((96,96,96),512),
    )
    previous_profile=get_active_profile()
    set_active_profile(prof)
    try:
        for shape,bits in interval_cases:
            nr,inner,nc=shape
            base=1 << max(2,bits-1)
            def signed_box(r,c,salt):
                lo=[]; hi=[]
                for i in range(r):
                    lr=[]; hr=[]
                    for j in range(c):
                        q=(i*1315423911 + j*2654435761 + salt*97531) & ((1<<20)-1)
                        mag=base + q
                        width=(i+3*j+salt) & 3
                        if ((i*17+j*29+salt)&1): l,h=mag,mag+width
                        else: l,h=-(mag+width),-mag
                        lr.append(l); hr.append(h)
                    lo.append(lr); hi.append(hr)
                return lo,hi
            trials=[]; exact_ok=True; mb=None
            local_repeats=max(5,int(repeats))
            for sa,sb in ((11,23),(37,53)):
                alo,ahi=signed_box(nr,inner,sa)
                blo,bhi=signed_box(inner,nc,sb)
                whole=lambda: interval_matmul_signknown_hull_raw(alo,ahi,blo,bhi)
                tiled=lambda: interval_matmul_block_hull_raw(alo,ahi,blo,bhi,_allow_whole=False)
                try:
                    ref=tiled(); cand=whole()
                    if cand!=ref:
                        exact_ok=False; break
                    tw,tt=_paired_median_times(whole,tiled,local_repeats)
                    trials.append((tw,tt))
                    mb=_matrix_max_bits(alo+ahi,blo+bhi)
                except (ArithmeticError,OverflowError,ValueError):
                    exact_ok=False; break
            if not exact_ok or len(trials)!=2:
                continue
            whole_verified += 1
            key=(_whole_signknown_shape_bucket(nr),_whole_signknown_shape_bucket(inner),
                 _whole_signknown_shape_bucket(nc),_whole_signknown_bit_bucket(mb))
            if all(tw < 0.90*tt for tw,tt in trials):
                prof.interval_matrix_whole_signknown_overrides[key]=True; whole_recorded += 1
            elif all(tt < 0.90*tw for tw,tt in trials):
                prof.interval_matrix_whole_signknown_overrides[key]=False; whole_recorded += 1

    finally:
        set_active_profile(previous_profile)

    # Per-host Newton/recurrence crossovers. Use small rational coefficients so
    # both methods certify the same formal function without pathological width.
    ops=('inverse','exp','sqrt','rsqrt')
    sizes=(16,24,32,48,64,96,128,192) if quick else (8,12,16,24,32,48,64,96,128,192,256,384)
    for op in ops:
        chosen=None
        for n in sizes:
            if op=='exp': vals=[Fraction(0)]+[Fraction((3*k)%11-5,211) for k in range(1,n)]
            else: vals=[Fraction(1)]+[Fraction((3*k)%11-5,1000) for k in range(1,n)]
            f=Series(vals,length=n,bits=96)
            recur=lambda:getattr(f,op)(method='recurrence')
            newt=lambda:getattr(f,op)(method='newton')
            try:
                tr=_median_time(recur,repeats); tn=_median_time(newt,repeats)
                # Require a margin to avoid unstable choices at a noisy crossover.
                if tn < 0.90*tr:
                    chosen=max(1,n-1); break
            except (ArithmeticError,ValueError,ZeroDivisionError):
                continue
        if chosen is not None: prof.series_thresholds[op]=chosen

    prof.metadata={'quick':bool(quick),'repeats':int(repeats),'verified_exact_dispatch':True,
                   'whole_signknown_verified_cases':whole_verified,
                   'whole_signknown_recorded_cases':whole_recorded}
    if activate:set_active_profile(prof)
    return prof


__all__=['PROFILE_SCHEMA_VERSION','PerformanceProfile','get_active_profile','set_active_profile','clear_active_profile',
         'calibrate_performance','convolution_override','matrix_override','series_threshold',
         'interval_midrad_policy','whole_signknown_override']
