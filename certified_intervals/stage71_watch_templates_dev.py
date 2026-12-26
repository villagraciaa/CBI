"""Exact immutable initial-watch templates for paged CDCL reconstruction.
Only watch initialization consumes projected rows; search and proof replay
always access the full original clause database. Private, invocation-scoped.
"""
from struct import pack_into,iter_unpack

_TAUTO=65535
_EMPTY=65534


def _encode_watch_block(data,w):
    out=bytearray(4*(len(data)//(2*w)))
    for i,j in enumerate(range(0,len(data),2*w)):
        p=int.from_bytes(data[j:j+w],'little');q=int.from_bytes(data[j+w:j+2*w],'little')
        z=p|q
        if p&q:a=b=_TAUTO
        elif not z:a=b=_EMPTY
        else:
            bit=z&-z; a=2*(bit.bit_length()-1)+int(not p&bit);z^=bit
            if z:
                bit=z&-z;b=2*(bit.bit_length()-1)+int(not p&bit)
            else:b=a
        pack_into('<HH',out,4*i,a,b)
    return bytes(out)


def _watch_seed_rows(db,t=None,f=None):
    """Yield watch-equivalent rows, not a formula-equivalent CNF.
    For root initialization first two literals suffice; for a propagated trail
    use them only if both are nonfalse, otherwise read the full immutable row.
    Empty, tautological and unit rows are represented exactly for watch setup.
    Original row indices, order and logical tick counts are preserved.
    """
    frontier=getattr(db,'frontier',None)
    templates=getattr(frontier,'watch_templates',None)
    if templates is None:
        yield from db;return
    base=db.base;model=base.model
    if frontier.model is not model or model._closed:raise ValueError('invalid watch template lifetime')
    if len(templates)!=len(model.hashes):raise ValueError('invalid watch template partition')
    w=model.width;rp=model.rows_per_block
    for i,block in enumerate(templates):
        if len(block)!=4*min(rp,model.count-i*rp):raise ValueError('invalid watch template size')
        data=None
        for j,(a,b) in enumerate(iter_unpack('<HH',block)):
            if a==_TAUTO:yield 1,1;continue
            if a==_EMPTY:yield 0,0;continue
            if not (0<=a<=b<2*model.n):raise ValueError('invalid watch template literal')
            x=1<<(a//2);y=1<<(b//2)
            if t is not None and a!=b and ((t if a&1 else f)&x or (t if b&1 else f)&y):
                # Fetch at most once per affected block, even with tiny cache.
                if data is None:data=model._block(i)
                off=j*2*w
                yield int.from_bytes(data[off:off+w],'little'),int.from_bytes(data[off+w:off+2*w],'little')
            else:
                yield (0 if a&1 else x)|(0 if b&1 else y),(x if a&1 else 0)|(y if b&1 else 0)
    for j in range(base.depth):yield base._unit(j)
    yield from db.suffix
