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

from lang.terms import Lam, Seq, Var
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


# ===========================================================================
# 3. The abstract value itself is untouched
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_abstract_qswitch_remains_on_its_carrier(materialize):
    r = compile(_fixture("qswitch_abstract_sealed"), materialize=materialize)
    assert r.circuit.n_qubits == 8
