"""Opt-in dyadic ReLU envelope proofs. Exact weights and objectives unchanged.
Use the same grid_bits on generation and independent verification. This mode
rounds hidden endpoints outward and replaces unstable upper secants with
valid dyadic-slope lines; it does not round dual coefficient identities.
"""
from .combinatorial_dev import _CAP, _nat
from .stage72_relu_dev import _prepare
from .stage72_affine_proof_dev import _Budget, _run, _ERRORS, ReLUAffineProofDEVResult
from .stage72_gnn_proof_dev import _model, _leaf, GNNAffineProofDEVResult


def _grid(budget,bits):
    budget.dyadic_bits=_nat(bits,1,128)
    return budget


def certify_relu_dyadic_proof_dev(layers,box,objectives=None,*,grid_bits=24,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Generate exact dual witnesses using outward dyadic hidden ranges."""
    l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
    return _run(l,b,o,_grid(_Budget(max_workspace_bytes,max_work,max_proof_terms),grid_bits))


def verify_relu_dyadic_proof_dev(layers,box,result,objectives=None,*,grid_bits=24,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    if type(result) is not ReLUAffineProofDEVResult:return False
    try:
        l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
        _run(l,b,o,_grid(_Budget(max_workspace_bytes,max_work,max_proof_terms),grid_bits),result)
        return True
    except _ERRORS:return False


def certify_gnn_dyadic_proof_dev(node_count,edges,layers,box,objectives,*,grid_bits=24,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Sparse graph analogue; no dense graph expansion."""
    e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
    return _leaf(e,b,o,_grid(budget,grid_bits))


def verify_gnn_dyadic_proof_dev(node_count,edges,layers,box,objectives,result,*,grid_bits=24,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    if type(result) is not GNNAffineProofDEVResult:return False
    try:
        e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
        _leaf(e,b,o,_grid(budget,grid_bits),result)
        return True
    except _ERRORS:return False
