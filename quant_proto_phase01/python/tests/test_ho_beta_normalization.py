"""Higher-order beta normalization: applying a closed function value IS
substitution, exactly.

RED witnesses for the general higher-order application defect: before the
call-by-value linear beta rule, `Op.apply (Op.id (Q⊸Q)) (Op.value Op.h)`
compiled to 0 gates on the identity permutation — the deferred H was
silently dropped (operator equality false, not a refusal) — and the
abstract curried QSwitch specialized through Source `app` failed with
`route par^-: wire 0 is placed twice` (the case-argument Pair recorded
factor placements in mixed coordinate frames once closed values sat
beside bound variables).

Every comparison here is FULL-OPERATOR equality (pending permutation
applied) in both materialization modes: the single-ingress-column of a
value artifact cannot see diagonal gates (S) and is not used as an
equality oracle.
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "ocaml"))
from bridge import parse_term  # noqa: E402

from pytket import Circuit

from lang.terms import Apply, H, Id, Lam, LetPair, Pair, Seq, TenTerm, Var
from lang.types import Q, Unit, Ten, Plus
from compile.to_pytket import compile

from test_lam_direct_boundary import _full_operator, _fixture

MODES = (False, True)
ATOL = 1e-9


def _op_equal(ra, rb):
    Wa, Wb = _full_operator(ra), _full_operator(rb)
    return Wa.shape == Wb.shape and np.allclose(Wa, Wb, atol=ATOL)


# ===========================================================================
# 1. Identity at Q⊸Q applied to closed values equals the values
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("applied, direct", [
    ("ho_id_on_h", "ho_direct_h"),
    ("ho_id_on_s", "ho_direct_s"),          # diagonal: catches weak oracles
    ("ho_id_on_hs", "ho_direct_hs"),        # nontrivial composed operation
])
def test_identity_application_is_exact(applied, direct, materialize):
    """(identity at Q⊸Q) applied to a closed op value must be circuit-
    and semantics-equal to the value itself: same register, identical
    full operator."""
    ra = compile(_fixture(applied), materialize=materialize)
    rb = compile(_fixture(direct), materialize=materialize)
    assert ra.circuit.n_qubits == rb.circuit.n_qubits == 2
    assert _op_equal(ra, rb), (
        f"{applied} operator differs from {direct}")


# ===========================================================================
# 2. Abstract QSwitch specialized by closed values equals the direct switch
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("specialized, hom", [
    ("qswitch_hs_specialized", "qswitch_hs_hom"),
    ("qswitch_xz_specialized", "qswitch_xz_hom"),
])
def test_qswitch_specialization_is_exact(specialized, hom, materialize):
    """The abstract curried QSwitch applied through Source `app` to two
    closed op values is a VALUE of (Bool⊗Q)⊸(Bool⊗Q): exactly 4 qubits
    (its carrier), operator-equal to the value-wrap of the OCaml-emitted
    direct first-order switch hom — which the independent handwritten
    oracle pins to blockdiag(F·G, G·F)
    (test_lam_direct_boundary.test_qswitch_instantiated_spec_oracle)."""
    bq = Ten(Plus(Unit(), Unit()), Q())
    r_spec = compile(_fixture(specialized), materialize=materialize)
    assert r_spec.circuit.n_qubits == 4
    wrap = Lam("z", bq, bq, Seq(Var("z", bq), _fixture(hom)))
    r_wrap = compile(wrap, materialize=materialize)
    assert r_wrap.circuit.n_qubits == 4
    assert _op_equal(r_spec, r_wrap), (
        f"{specialized} operator differs from value-wrapped {hom}")


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("rewrite", [False, True])
def test_bystander_gate_after_specialized_qswitch(materialize, rewrite):
    """Compose a gate after Op.tensor (Op.id q) sw, using the sealed X/Z switch.

    The tensor splice returns the bystander and the switch result jointly.
    Its two factors have operand/residual roles, as in a neutral AppCut,
    but the residual alone would discard the bystander at the next Seq.
    """
    q = Q()
    switch_ty = Ten(Plus(Unit(), Unit()), q)
    carrier = Ten(q, switch_ty)
    inp = Var("input", carrier)
    bystander = Var("bystander", q)
    switch_arg = Var("switch_arg", switch_ty)
    switch = Apply(_fixture("qswitch_xz_specialized"), switch_arg)
    beside = LetPair(
        bystander.name, switch_arg.name, q, switch_ty,
        inp, Pair(Seq(bystander, Id(q)), switch),
    )
    term = Lam(inp.name, carrier, carrier,
               Seq(beside, TenTerm(H(0, q), Id(switch_ty))))

    result = compile(term, materialize=materialize, rewrite=rewrite)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    zeros = np.zeros((2, 2))
    switched_xz = np.block([[x @ z, zeros], [zeros, z @ x]])
    # A closed lambda finishes with the two three-wire halves exchanged.
    route = Circuit(6).SWAP(0, 3).SWAP(1, 4).SWAP(2, 5).get_unitary()
    expected = route @ np.kron(np.kron(h, switched_xz), np.eye(8))
    np.testing.assert_allclose(_full_operator(result), expected, atol=ATOL, rtol=0)


# ===========================================================================
# 3. The abstract value itself is untouched
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_abstract_qswitch_remains_on_its_carrier(materialize):
    r = compile(_fixture("qswitch_abstract_sealed"), materialize=materialize)
    assert r.circuit.n_qubits == 8
