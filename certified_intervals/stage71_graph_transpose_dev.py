"""Exact bounded bit-tile transpose for validated disk-v1 adjacency rows."""
_TILE = 32
_RESERVE = 16384  # logical temporary reserve, not process RSS
# Row-major bit position (r,c) -> 32*r+c. Swap the five pairs of
# row/column coordinate bits, moving only positions with r_bit=0,c_bit=1.
_SWAPS = tuple((31*d, sum(1 << (32*r+c) for r in range(32)
                          for c in range(32) if not r&d and c&d))
               for d in (1,2,4,8,16))


def _transpose32(x):
    for shift, mask in _SWAPS:
        t = (x ^ (x >> shift)) & mask
        x ^= t ^ (t << shift)
    return x


def _tile(data, width, row, rows, column, columns):
    """Pack an arbitrary-offset rectangular slice, zero-pad to 32 square."""
    byte, shift = divmod(column, 8)
    length = (shift + columns + 7)//8
    mask = (1 << columns)-1
    buf = bytearray(128)
    for r in range(rows):
        offset = (row+r)*width+byte
        value = (int.from_bytes(data[offset:offset+length], 'little') >> shift)&mask
        buf[4*r:4*r+4] = value.to_bytes(4,'little')
    return int.from_bytes(buf,'little')


def _symmetric_pair(a, b, width, start_a, start_b):
    """Exact equality of A[I,J] and transpose(A[J,I]); no hash shortcut.

    Inputs are already length/checksum/range/self-loop validated model blocks.
    Same-block diagonal tiles include diagonal bits; the separate loop check
    remains mandatory. At most two original blocks and fixed tile scratch.
    """
    na, nb = len(a)//width, len(b)//width
    # Avoid fixed tile overhead when there are very few pair comparisons.
    if min(na,nb)<8 or na*nb<256:
        for u in range(na):
            ub,us=divmod(start_a+u,8)
            for v in range(u+1 if start_a==start_b else 0,nb):
                vb,vs=divmod(start_b+v,8)
                if ((a[u*width+vb]>>vs)&1)!=((b[v*width+ub]>>us)&1):
                    return False
        return True
    for u in range(0,na,_TILE):
        nu = min(_TILE,na-u)
        for v in range(u if start_a==start_b else 0,nb,_TILE):
            nv = min(_TILE,nb-v)
            x = _tile(a,width,u,nu,start_b+v,nv)
            y = _tile(b,width,v,nv,start_a+u,nu)
            if _transpose32(x) != y:
                return False
    return True
