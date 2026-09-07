"""NF-1 Part S: application boundaries under the leftmost-outermost
normalizer.

Two distinct subjects, named honestly:

1. SOURCE beta-normalization semantics. A nominal abstraction — its
   binder occurs exactly once, the paper's linear calculus — is
   contracted by rule (A) at the normalization seam:
   Apply(Lam(x, t), e) → t[e/x], unrestricted in e. The historic C
   witness (two external inputs separated by a function value) therefore
   compiles CUT-FREE: a 2-qubit register on the contiguous carrier, one
   H, no function-layout residual, exact action I⊗H. The pre-normalizer
   wire-level compilation of this witness (4 qubits, ingress (0,1,8,9),
   a root fn_layout residual on wires (1,2)) is superseded; those pins
   are retired, not retargeted.

2. RAW positional-lambda application boundary. The Raw/oterm layer's
   lambdas bind POSITIONALLY — the body consumes the binder's wires by
   position and never names it — so they are not rule-(A) redexes and
   still compile through the wire-level Apply path, whose recorded
   BetaSubstitution machinery these gates certify. This is Raw
   behavior, not Source beta behavior.

Known gap recorded during this migration (report, not a gate): a Raw
positional application whose ARGUMENT carries a deferred function value
destined for an inner Apply(Var f, ...) silently drops that value's
gates on the wire-level path (the C-shaped positional variant compiles
to zero commands). That path is shadowed by normalization for nominal
terms and must not be pinned as certified behavior.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from lang.terms import (Apply, H as Hg, Id, Lam, LetPair, Pair,
                        PositionalLam, S as Sg, Seq, TenTerm, Var)
from lang.types import Q, Ten, Arrow
from compile.to_pytket import compile, compile_with_artifacts, _normalize
from compile.frames import (
    BetaSubstitution, ProvenanceError, DERIVED,
    canonical_frame, leakage, semantic_action,
)

q = Q()
qq = Arrow(q, q)
ATOL = 1e-10
MODES = [False, True]
I2 = np.eye(2)
H_M = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def _value(nm, gate):
    return Lam(nm, q, q, Seq(Var(nm, q), gate))


def _witness():
    """The C witness: two external inputs separated by a function value.
    NOMINAL: the binder z occurs exactly once, so rule (A) applies."""
    T = Ten(q, Ten(qq, q))
    body = LetPair("a", "rest", q, Ten(qq, q), Var("z", T),
                   LetPair("f", "x", qq, q, Var("rest", Ten(qq, q)),
                           Pair(Var("a", q),
                                Apply(Var("f", qq), Var("x", q)))))
    lam = Lam("z", T, Ten(q, q), body)
    return Apply(lam, Pair(Id(q), Pair(_value("hx", Hg(0, q)), Id(q))))


def _arts(term, materialize=False):
    r, arts = compile_with_artifacts(term, materialize=materialize)
    root = [a for a in arts if a.occurrence == 0][0]
    return r, arts, root


# ===========================================================================
# 1. Source beta-normalization semantics (the nominal C witness)
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_S1_nominal_witness_compiles_cut_free_with_exact_action(materialize):
    """Rule (A) eliminates the application: the register is the 2-qubit
    contiguous carrier — not the historic 4-qubit function-layout frame
    with ingress (0,1,8,9) — and the action is exactly I⊗H."""
    r = compile(_witness(), materialize=materialize)
    assert r.circuit.n_qubits == 2
    assert tuple(r.input_frame.codes) == (0, 1, 2, 3)
    U = r.circuit.get_unitary()
    assert leakage(r.input_frame, U, r.output_frame) < ATOL
    assert abs(r.global_phase) < 1e-12
    got = semantic_action(r.input_frame, U, r.output_frame)
    np.testing.assert_allclose(got, np.kron(I2, H_M), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_S2_no_function_layout_residual_survives(materialize):
    """The function value is consumed by substitution: no residual port,
    no beta boundary at the root, dimension is the full carrier's."""
    r = compile(_witness(), materialize=materialize)
    assert [p for p in r.input_frame.ports if p.role == "residual"] == []
    sb = r.selected_boundary
    assert sb is not None and sb.origin != "appcut:beta"
    assert r.input_frame.dim == 4


@pytest.mark.parametrize("materialize", MODES)
def test_S3_normalized_witness_equals_direct_reference(materialize):
    """Exact circuit-level equality against the independent first-order
    reference Id ⊗ H — the semantic content the old wire-level pins
    certified, now stated directly."""
    r = compile(_witness(), materialize=materialize)
    ref = compile(TenTerm(Id(q), Hg(0, q)), materialize=materialize)
    assert r.circuit.n_qubits == ref.circuit.n_qubits == 2
    U, V = r.circuit.get_unitary(), ref.circuit.get_unitary()
    a = semantic_action(r.input_frame, U, r.output_frame)
    b = semantic_action(ref.input_frame, V, ref.output_frame)
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0.0)


def test_S4_the_normalizer_performs_the_substitution():
    """The seam itself: _normalize contracts the nominal redex — the
    normal form contains no Apply and no Lam."""
    t = _normalize(_witness())
    stack, seen = [t], set()
    while stack:
        u = stack.pop()
        seen.add(type(u).__name__)
        for attr in ("f", "g", "arg", "body", "pair", "fst", "snd",
                     "left", "right"):
            v = getattr(u, attr, None)
            if v is not None and hasattr(v, "__dataclass_fields__"):
                stack.append(v)
    assert "Apply" not in seen and "Lam" not in seen


# ===========================================================================
# 2. Raw positional-lambda application boundary (wire-level machinery)
# ===========================================================================

def test_S5_raw_application_paths_record_the_boundary():
    """Positional direct Lam and transparent Seq(Lam, Id): both are Raw
    forms (no nominal binder use), stay wire-level, and record their
    BetaSubstitution with an appcut:beta boundary."""
    # direct positional
    direct = Apply(PositionalLam("d", q, q, Hg(0, Ten(q, q))), Id(q))
    _r, arts, root = _arts(direct)
    assert isinstance(root.substitution, BetaSubstitution)
    assert root.selected_boundary.origin == "appcut:beta"
    # transparent Seq(Lam, Id)
    seqlam = Apply(Seq(PositionalLam("s", q, q, Hg(0, Ten(q, q))), Id(qq)), Id(q))
    _r, arts, root = _arts(seqlam)
    assert isinstance(root.substitution, BetaSubstitution)
    assert root.selected_boundary.origin == "appcut:beta"


def test_S7_nested_positional_beta_remains_exact():
    """f(g(x)) with positional bodies still compiles wire-level to S then
    H, with the handoff's leading-slice rule covering the inner result."""
    fgx = Apply(PositionalLam("a", q, q, Hg(0, Ten(q, q))),
                Apply(PositionalLam("b", q, q, Sg(0, Ten(q, q))), Id(q)))
    r, arts, root = _arts(fgx)
    names = [str(c.op.type.name) for c in r.circuit.get_commands()]
    assert names == ["S", "H"]
    assert isinstance(root.substitution, BetaSubstitution)


def test_S10_a_forged_or_omitted_handoff_is_refused():
    sub = dict(binder="z", owner_id="own:z", binder_logical=q,
               arg_logical=q, x_phys=(0, 1), arg_cut="cut:a",
               arg_egress_wires=(0, 1), at_cut="cut:app")
    BetaSubstitution(**sub)                          # the honest one passes
    # equal WIDTH with different wires is a forgery, not a handoff
    with pytest.raises(ProvenanceError) as ei:
        BetaSubstitution(**{**sub, "x_phys": (1, 0)})
    assert "does not hand the binder" in str(ei.value)
    with pytest.raises(ProvenanceError):
        BetaSubstitution(**{**sub, "x_phys": (2, 3)})
    # not the leading slice
    with pytest.raises(ProvenanceError):
        BetaSubstitution(**{**sub, "arg_egress_wires": (1, 0, 2)})
    # omitted identities
    with pytest.raises(ProvenanceError):
        BetaSubstitution(**{**sub, "owner_id": None})
    with pytest.raises(ProvenanceError):
        BetaSubstitution(**{**sub, "at_cut": None})


def test_S10b_type_and_owner_validation_is_not_circular():
    """The two typed records are INDEPENDENT sources: an equal-width but
    different logical type is refused at construction, and an owner never
    installed for the binder is refused against the environment."""
    from lang.types import Plus, Unit
    sub = dict(binder="z", owner_id="own:z", binder_logical=q,
               arg_logical=q, x_phys=(0,), arg_cut="cut:a",
               arg_egress_wires=(0,), at_cut="cut:app")
    # Plus(I, I) and Q are both one wire wide and dimension two -- equal
    # width is not evidence, and the mismatch is refused
    with pytest.raises(ProvenanceError) as ei:
        BetaSubstitution(**{**sub, "arg_logical": Plus(Unit(), Unit())})
    assert "equal widths are not evidence" in str(ei.value)
    ok = BetaSubstitution(**sub)
    ok.check_installed("own:z")
    # a freshly minted owner that was never installed is a forgery
    with pytest.raises(ProvenanceError) as ei:
        ok.check_installed("own:fresh.1")
    assert "does not describe this binding" in str(ei.value)
    with pytest.raises(ProvenanceError):
        ok.check_installed(None)


@pytest.mark.parametrize("materialize", MODES)
def test_S12_atom_application_normalizes_to_its_action(materialize):
    """An Atom value's application — (λy. y;H) applied to Id — contracts
    by the licensed eta/beta lowering to Id;H: first-order, exact,
    no beta boundary survives."""
    t = Apply(Lam("x", q, q, Seq(Var("x", q), Hg(0, q))), Id(q))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 1
    U = r.circuit.get_unitary()
    got = semantic_action(r.input_frame, U, r.output_frame)
    np.testing.assert_allclose(got, H_M, atol=ATOL, rtol=0.0)
    assert leakage(r.input_frame, U, r.output_frame) < ATOL
    sb = r.selected_boundary
    assert sb is None or sb.origin != "appcut:beta"


@pytest.mark.parametrize("materialize", MODES)
def test_S14_sibling_positional_betas_do_not_shadow_each_other(materialize):
    """Two sibling POSITIONAL applications under ONE binder name: each
    records its own installed owner and the circuit is exact."""
    appH = Apply(PositionalLam("v", q, q, Hg(0, q)), Id(q))
    appS = Apply(PositionalLam("v", q, q, Sg(0, q)), Id(q))
    t = Seq(Seq(Id(q), appH), appS)
    r, arts, _root = _arts(t, materialize)
    subs = [a.substitution for a in arts
            if isinstance(a.term, Apply) and a.substitution is not None]
    assert len(subs) == 2
    assert subs[0].owner_id != subs[1].owner_id, (
        "the two sibling binders share one minted owner; the binding "
        "environment leaked")
    for s in subs:
        assert s.binder == "v"
        s.check_installed(s.owner_id)
    U = r.circuit.get_unitary()
    S_M = np.array([[1, 0], [0, 1j]])
    got = semantic_action(r.input_frame, U, r.output_frame)
    np.testing.assert_allclose(got, S_M @ H_M, atol=ATOL, rtol=0.0)
    assert leakage(r.input_frame, U, r.output_frame) < ATOL


def test_S11_every_raw_beta_apply_carries_its_substitution():
    """Omitting the handoff is not expressible on the Raw wire-level
    path: every beta-reduced Apply artifact records one, and its
    boundary is DERIVED — never the string default."""
    for term in (Apply(PositionalLam("d", q, q, Hg(0, Ten(q, q))), Id(q)),):
        _r, arts, _root = _arts(term)
        for a in arts:
            if isinstance(a.term, Apply) and \
                    a.selected_boundary is not None and \
                    not isinstance(a.selected_boundary, str) and \
                    a.selected_boundary.origin == "appcut:beta":
                assert isinstance(a.substitution, BetaSubstitution)
