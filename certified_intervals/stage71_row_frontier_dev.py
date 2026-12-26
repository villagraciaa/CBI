"""Owner-built per-block literal posting masks; sequential exact RUP.
Only immutable original clause metadata is replicated. Independent replay does
not use this index. Healthy ranks, validated immutable rows and monotone RUP
assignments are required. Logical reservation is not an RSS guarantee.
"""
from itertools import repeat


def _row_index(data,w):
    positive={};negative={};small=0
    for row,j in enumerate(range(0,len(data),2*w)):
        p=int.from_bytes(data[j:j+w],'little');q=int.from_bytes(data[j+w:j+2*w],'little')
        if p&q:continue
        b=1<<row
        if (p|q).bit_count()<=1:small|=b
        for mask,posts in ((p,positive),(q,negative)):
            while mask:
                x=mask&-mask;mask^=x;k=x.bit_length()-1
                posts[k]=posts.get(k,0)|b
    return positive,negative,small


def _row_reserve(model):
    # Conservative logical accounting for postings, owner construction,
    # serialization and gathered temporary copies. No density assumption.
    total=0
    for i in range(len(model.hashes)):
        rows=min(model.rows_per_block,model.count-i*model.rows_per_block)
        total+=(2*model.n+1)*(512+16*((rows+7)//8))+1024
    return total


def _active_rows(posts,t,f):
    pos,neg,active=posts
    for mask,table in ((f,pos),(t,neg)):
        # Prefer traversing sparse postings for large assignment sets.
        if mask.bit_count()>len(table):
            for k,rows in table.items():
                if mask>>k&1:active|=rows
        else:
            while mask:
                x=mask&-mask;mask^=x;active|=table.get(x.bit_length()-1,0)
    return active


def _indexed_block_rows(model,i,posts,state):
    w=model.width;n=min(model.rows_per_block,model.count-i*model.rows_per_block)
    j=0;data=None;previous=None;active=0
    while j<n:
        current=state()
        if current!=previous:
            active=_active_rows(posts,*current);previous=current
        remaining=active>>j
        if not remaining:
            yield from repeat(None,n-j);return
        gap=(remaining&-remaining).bit_length()-1
        if gap:
            yield from repeat(None,gap);j+=gap
        if data is None:data=model._block(i)
        k=2*w*j
        yield int.from_bytes(data[k:k+w],'little'),int.from_bytes(data[k+w:k+2*w],'little')
        j+=1
