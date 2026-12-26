"""DEV113 rank-local immutable model startup, retaining disk-v1 proof identity.

Every rank reads its own blocks only. A complete logical SHA-256 is streamed
from the RMA window on rank zero; graph symmetry work is partitioned by block
owner. No GPU or rank-failure certification is implied.
"""
from hashlib import sha256
from .advanced_quantum_dev import _collective
from .disk_sharded_model_dev import _header
from .paged_search_dev import RankOwnedModelDEV
from .stage71_graph_transpose_dev import _symmetric_pair, _RESERVE


class RankLocalModelDEV(RankOwnedModelDEV):
    """Open a local manifest and only cyclically owned block files per rank.

    All manifests must describe the same immutable disk-v1 model. Local paths
    may differ, and the model need not reside on a shared filesystem. The
    existing proof store still requires shared durable storage. Healthy MPI
    ranks, a collective constructor/close, and passive RMA progress are required.
    """
    __slots__=()

    def _validate_contents(self):
        # RankOwnedModelDEV verifies owned file hashes before creating the window.
        # The complete semantic check below runs before the constructor returns.
        if hasattr(self, '_win'):
            raise RuntimeError('use collective validation during construction')

    def __init__(self, directory, *, comm, **kwargs):
        super().__init__(directory, comm=comm, **kwargs)
        try:
            _collective(comm, self._validate_owned_semantics)
            _collective(comm, self._validate_global_digest)
            if self.kind == 'clique':
                _collective(comm, self._validate_owned_symmetry)
        except Exception:
            self.close()
            raise
        self._cache.clear()
        object.__setattr__(self, '_used', 0)

    def _validate_owned_semantics(self):
        mask=(1<<self.n)-1
        rp,w,rb=self.rows_per_block,self.width,self.rowbytes
        for i in range(self._rank,len(self.hashes),self._ranks):
            data=self._block(i)
            for j in range(0,len(data),rb):
                for k in range(j,j+rb,w):
                    if int.from_bytes(data[k:k+w],'little') & ~mask:
                        raise ValueError('model bits out of range')
                if self.kind=='clique' and int.from_bytes(data[j:j+w],'little') & (1<<(i*rp+j//rb)):
                    raise ValueError('graph self loop')

    def _validate_global_digest(self):
        if self._rank != 0:
            return
        h=sha256(_header(self.kind,self.n,self.count))
        for i in range(len(self.hashes)):
            h.update(self._block(i))
        if h.hexdigest()!=self.digest:
            raise ValueError('model digest mismatch')

    def _validate_owned_symmetry(self):
        # Preserve the existing workspace contract for constrained callers.
        if self.logical_bytes + _RESERVE > self.max_workspace_bytes:
            return self._validate_owned_symmetry_scalar()
        rp,w=self.rows_per_block,self.width
        for i in range(self._rank,len(self.hashes),self._ranks):
            a=self._block(i)
            for j in range(i,len(self.hashes)):
                b=a if j==i else self._block(j)
                if not _symmetric_pair(a,b,w,i*rp,j*rp):
                    raise ValueError('asymmetric graph')

    def _validate_owned_symmetry_scalar(self):
        rp,w=self.rows_per_block,self.width
        # Each unordered row pair is checked exactly once across the ranks.
        for i in range(self._rank,len(self.hashes),self._ranks):
            a=self._block(i);na=len(a)//w
            for j in range(i,len(self.hashes)):
                b=a if j==i else self._block(j);nb=len(b)//w
                for u in range(na):
                    ub,us=divmod(i*rp+u,8)
                    for v in range(u+1 if i==j else 0,nb):
                        vb,vs=divmod(j*rp+v,8)
                        if ((a[u*w+vb]>>vs)&1)!=((b[v*w+ub]>>us)&1):
                            raise ValueError('asymmetric graph')
