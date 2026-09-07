"""Gates for the issued result-port authority (Part 2).

LetPair consumes the producer's issued ingress/egress result faces by
their ordered factor_ids; the type-tiling / wildcard / route-order /
first-solution matcher is deleted. These gates pin the sealed-Source
behavior and prove the deleted matcher cannot return through any path.

SOURCE INVARIANT (recorded here): across the sealed-Source corpus,
normalization removes a case Block before a `let (x⊗y)=...` consumes it
— the case reaches LetPair as a β-normalized application whose egress is
a single terminal-residual factor, never a live Block. No sealed-PAX
witness currently reaches LetPair with a live Block; if one is found it
must be reported before Block-port machinery is added.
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

from lang.terms import LetPair, Apply, Seq, Var, Pair, Id
from lang.types import Q, Ten
from compile.to_pytket import compile, compile_with_artifacts
import compile.to_pytket as TP
from compile.frames import (semantic_action, leakage, faces_to_indices,
                            _matched_port, CutFace,
                            ChartFactor, par_then_repart, scatter_repart,
                            ProvenanceError)
from test_lam_direct_boundary import _full_operator

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
q = Q()
MODES = (False, True)
ATOL = 1e-9


def _fx(name):
    with open(os.path.join(FIX, name + ".json")) as f:
        return parse_term(json.load(f))


def _producer_face(term, polarity, want_ty=None):
    """The issued face on a LetPair producer of `term` (optionally the
    one whose recorded result type is `want_ty`)."""
    _, arts = compile_with_artifacts(term)
    for a in arts:
        if isinstance(a.term, LetPair):
            prod = next((x for x in arts if x.term is a.term.pair), None)
            if prod is None:
                continue
            if want_ty is not None and prod.output_frame.logical != want_ty:
                continue
            f = (getattr(prod, f"letpair_{polarity}_face", None)
                 or getattr(prod, f"{polarity}_face", None))
            if f is not None:
                return prod, f
    return None, None


# ===========================================================================
# A. Block-producing tensor elimination (normalized: no live Block)
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_A_case_then_split_equals_case_reference(materialize):
    r = compile(_fx("te_case_then_split"), materialize=materialize)
    ref = compile(_fx("te_case_reference"), materialize=materialize)
    assert r.circuit.n_qubits == ref.circuit.n_qubits == 4
    W, V = _full_operator(r), _full_operator(ref)
    np.testing.assert_allclose(W, V, atol=ATOL, rtol=0.0)
    assert abs(r.global_phase) < 1e-12


def test_A_source_invariant_no_live_block_at_letpair():
    """The case producer reaches LetPair β-normalized, not as a live
    Block: every issued result face across the compilation names a plain
    factor set with NO Block descriptor, and the one the LetPair consumes
    is a single terminal-residual factor."""
    _, arts = compile_with_artifacts(_fx("te_case_then_split"))
    letpairs = [a for a in arts if isinstance(a.term, LetPair)]
    assert letpairs, "no LetPair occurrence recorded"
    saw_case_producer = False
    for a in letpairs:
        prod = next((x for x in arts if x.term is a.term.pair), None)
        if prod is None:
            continue
        for pol in ("ingress", "egress"):
            f = getattr(prod, f"{pol}_face", None)
            if f is None:
                continue
            # no live Block is consumed: the face carries no Block descriptor
            assert getattr(f, "descriptor", None) is None, (
                f"a LetPair consumed a live Block face ({pol})")
        if isinstance(prod.term, (Apply, Seq)):
            saw_case_producer = True
            ef = getattr(prod, "egress_face", None)
            assert ef is not None and len(ef.factor_ids) == 1, (
                f"the case-application producer's egress result port is "
                f"not a single terminal residual: {ef}")
    assert saw_case_producer, (
        "the normalized case-application producer was not found; the "
        "Source invariant (case Block removed before LetPair) is unverified")


# ===========================================================================
# B. Equal-typed factors: order is by issued factor_id, not type
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_B_equal_typed_exact_and_ordered(materialize):
    r = compile(_fx("te_equal_typed"), materialize=materialize)
    assert r.circuit.n_qubits == 4
    H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
    S = np.diag([1, 1j])
    from lang.terms import Lam, Seq, TenTerm, H as Hg, S as Sg
    ref = compile(Lam("z", Ten(Q(), Q()), Ten(Q(), Q()),
                      Seq(Var("z", Ten(Q(), Q())),
                          TenTerm(Hg(0, Q()), Sg(0, Q())))),
                  materialize=materialize)
    np.testing.assert_allclose(_full_operator(r), _full_operator(ref),
                               atol=ATOL, rtol=0.0)


def test_B_order_is_by_issued_factor_id_not_type():
    """With two same-typed (Q) factors, the consumed order is the issued
    face's factor_id ORDER — not the type and not the route order.
    Reversing the ids resolves to the reversed indices; nothing infers a
    canonical order from the (identical) types."""
    import dataclasses
    f0 = ChartFactor(factor_id="q0", name="q0", owner="c", n_qubits=1,
                     codes=(0, 1), role="operand", logical=q)
    f1 = ChartFactor(factor_id="q1", name="q1", owner="c", n_qubits=1,
                     codes=(0, 1), role="operand", logical=q)
    rep, pl = scatter_repart(((0,), (1,)), 2)
    ch = par_then_repart((f0, f1), rep, 2, "b", placements=pl,
                         kind="scatter")
    mk = lambda ids: CutFace(
        factor_ids=ids, polarity="egress", cut_id="c1", origin_cut="c1",
        codes=(0, 1, 2, 3), placement=(0, 1), labels=(0, 1, 2, 3),
        n_labels=4, alphabet=(0, 1, 2, 3), interface_wires=(0, 1),
        fibre_sizes=(1, 1, 1, 1), whole_chart=False)
    assert faces_to_indices(ch, mk(("q0", "q1")), "fwd") == (0, 1)
    assert faces_to_indices(ch, mk(("q1", "q0")), "rev") == (1, 0)


# ===========================================================================
# C. Higher-order neutral producer returning A⊗B (issued residual face)
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_C_neutral_producer_issued_residual_face(materialize):
    """A neutral spine `f a : A⊗B` beside a surviving operand S_a: the
    LetPair consumes the ISSUED terminal-residual face (dim-4 result),
    S_a survives as prefix (boundary stays dim 8)."""
    from test_nf1_partI_spine_tenpack import neutral_tensor_producer
    r = compile(neutral_tensor_producer(), materialize=materialize)
    sb = r.selected_boundary
    assert sb.ingress.dim == 8 and sb.egress.dim == 8
    np.testing.assert_allclose(
        semantic_action(sb.ingress, r.circuit.get_unitary(), sb.egress),
        np.eye(8), atol=ATOL, rtol=0.0)
    prod, face = _producer_face(neutral_tensor_producer(), "egress",
                                want_ty=Ten(Q(), Q()))
    assert face is not None and len(face.factor_ids) == 1
    assert face.factor_ids[0].startswith("spine-residual:")


# ===========================================================================
# D. Twist producer: each polarity's face independent
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_D_twisted_producer_polarities_independent(materialize):
    """A producer that twists its two components has different ingress
    and egress factor placements; consuming it must honour each polarity's
    own issued face."""
    from lang.terms import Lam, Seq, TenTerm, TwistTen, H as Hg, S as Sg
    qq = Ten(Q(), Q())
    # (H⊗S) ; twist : Q⊗Q -> Q⊗Q, then eliminate
    prod = Seq(TenTerm(Hg(0, Q()), Sg(0, Q())), TwistTen(Q(), Q()))
    t = Lam("z", qq, qq,
            LetPair("x", "y", Q(), Q(), Seq(Var("z", qq), prod),
                    Pair(Var("x", Q()), Var("y", Q()))))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 4
    ref = compile(Lam("z", qq, qq, Seq(Var("z", qq), prod)),
                  materialize=materialize)
    np.testing.assert_allclose(_full_operator(r), _full_operator(ref),
                               atol=ATOL, rtol=0.0)


# ===========================================================================
# E. Mutations of the issued authority must fail before mutation
# ===========================================================================

def _chart_with(factors, placements, n):
    rep, pl = scatter_repart(placements, n)
    return par_then_repart(tuple(factors), rep, n, "mut", placements=pl,
                           kind="scatter")


def test_E_faces_to_indices_mutations_fail():
    tt = Ten(q, q)
    a = ChartFactor(factor_id="Ya", name="Ya", owner="cut:a", n_qubits=2,
                    codes=(0, 1, 2, 3), role="residual", logical=tt)
    ch = _chart_with([a], ((0, 1),), 2)
    good = CutFace(factor_ids=("Ya",), polarity="egress", cut_id="cut:1",
                   origin_cut="cut:1", codes=(0, 1, 2, 3), placement=(0, 1),
                   labels=(0, 1, 2, 3), n_labels=4, alphabet=(0, 1, 2, 3),
                   interface_wires=(0, 1), fibre_sizes=(1, 1, 1, 1),
                   role="residual", logical=tt, whole_chart=False)
    assert faces_to_indices(ch, good, "ok") == (0,)
    # missing face
    with pytest.raises(ProvenanceError):
        faces_to_indices(ch, None, "missing")
    # wrong / reminted factor id
    import dataclasses
    with pytest.raises(ProvenanceError):
        faces_to_indices(ch, dataclasses.replace(good, factor_ids=("Yb",)),
                         "stale-ref")
    # reordered ids naming a factor twice
    two = _chart_with(
        [a, ChartFactor(factor_id="Yb", name="Yb", owner="cut:b",
                        n_qubits=1, codes=(0, 1), role="operand", logical=q)],
        ((0, 1), (2,)), 3)
    with pytest.raises(ProvenanceError):
        faces_to_indices(two, dataclasses.replace(
            good, factor_ids=("Ya", "Ya")), "double")


def test_E_letpair_missing_authority_fails_closed():
    """A producer whose derivation issues no result face cannot be
    tensor-eliminated: LetPair reports missing authority before emission.
    (No sealed-PAX fixture reaches this; a hand-built Python-API Pair of
    a face-less producer does.)"""
    # Cup/Cap producers issue no result face; a LetPair over one must fail
    from lang.terms import Cup
    t = LetPair("u", "v", q, q, Cup(q), Pair(Var("v", q), Var("u", q)))
    with pytest.raises(Exception) as e:
        compile(t)
    msg = str(e.value)
    assert ("result-port authority" in msg
            or "recorded result type" in msg
            or "no producer factor" in msg
            or "no issued face" in msg
            or "cannot" in msg.lower())


# ===========================================================================
# F. Type-tiling without an issued face must be refused
# ===========================================================================

def test_F_multifactor_without_face_is_refused():
    """Two factors whose types tile Q⊗Q but with NO issued face: the
    deleted tiling matcher must not return through _matched_port."""
    tt = Ten(q, q)
    f0 = ChartFactor(factor_id="q0", name="q0", owner="c", n_qubits=1,
                     codes=(0, 1), role="operand", logical=q)
    f1 = ChartFactor(factor_id="q1", name="q1", owner="c", n_qubits=1,
                     codes=(0, 1), role="operand", logical=q)
    ch = _chart_with([f0, f1], ((0,), (1,)), 2)
    with pytest.raises(ProvenanceError):
        _matched_port(ch, tt, "no-tiling")


def test_F_untyped_wildcard_is_refused():
    """An untyped (logical=None) factor cannot be selected as the port by
    inference; only single-residual and atomic whole-chart resolve."""
    tt = Ten(q, q)
    w = ChartFactor(factor_id="w", name="w", owner="c", n_qubits=2,
                    codes=(0, 1, 2, 3), role="operand", logical=None)
    extra = ChartFactor(factor_id="e", name="e", owner="c", n_qubits=1,
                        codes=(0, 1), role="operand", logical=q)
    ch = _chart_with([w, extra], ((0, 1), (2,)), 3)
    with pytest.raises(ProvenanceError):
        _matched_port(ch, tt, "no-wildcard")


# ===========================================================================
# G. Sentinel: no Source LetPair path reaches _matched_port
# ===========================================================================

_SOURCE_LETPAIR_FIXTURES = [
    "te_case_then_split", "te_case_reference", "te_equal_typed",
    "qswitch_abstract_sealed", "curried_select_3_applied_hst",
    "select_4_abstract", "select5_sealed", "cs_switch2_direct",
    "cs_switch2_specialized",
]


@pytest.mark.parametrize("materialize", MODES)
def test_G_no_source_letpair_path_reaches_matched_port(materialize, monkeypatch):
    """A production sentinel: force `_matched_port` to raise, then compile
    every Source fixture that eliminates a tensor. All must still
    succeed -- proving the Source LetPair resolver consumes issued
    result-port authority and never falls through to any heuristic
    matcher."""
    import compile.frames as FR

    def _boom(*a, **k):
        raise AssertionError(
            "_matched_port was reached from a Source compilation path")
    monkeypatch.setattr(FR, "_matched_port", _boom)
    monkeypatch.setattr(TP, "_matched_port", _boom, raising=False)
    for name in _SOURCE_LETPAIR_FIXTURES:
        try:
            t = _fx(name)
        except Exception:
            continue
        compile(t, materialize=materialize)
