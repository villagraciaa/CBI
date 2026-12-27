"""Exact lexicographic ordering of bounded signed/unsigned integer graph keys."""
def integer_lexsort(xp, keys):
    # All graph callers admit vertex IDs <= 2**53, signed weights with
    # magnitude < 2**62, and frontier distances < 2**62. Never stack mixed
    # signed/unsigned keys without a dtype: that may promote to float64.
    if not keys or any(k.ndim != 1 or k.size != keys[0].size for k in keys):
        raise ValueError('inconsistent lexsort keys')
    if any(k.dtype.kind not in 'iu' for k in keys):
        raise TypeError('integer lexsort keys required')
    if not keys[0].size:
        return xp.empty(0, dtype=xp.int64)
    if xp.__name__ == 'numpy':
        return xp.lexsort(keys)
    # Validate unsigned inputs before exact signed conversion. No host array copy.
    for k in keys:
        if k.dtype.kind == 'u' and bool(xp.any(k > xp.uint64(2**63-1)).item()):
            raise OverflowError('integer lexsort key exceeds signed int64')
    packed = xp.empty((len(keys), keys[0].size), dtype=xp.int64)
    for i, k in enumerate(keys):
        packed[i] = k
    return xp.lexsort(packed)
