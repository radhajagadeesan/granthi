"""Tests for NPlusMap with open branches (free variables).

Verifies the Python compiler extension allowing n-ary PlusMap branches to
reference outer-bound variables.
"""

import os
import sys

import numpy as np
import pytest
from pytket import Circuit

sys.path.insert(0, os.path.dirname(__file__))

from lang.terms import (
    Apply, H, Id, Lam, LetPair, NPlusMap, Pair, S, Seq, T, Var, X,
)
from lang.types import Arrow, Plus, Q, Ten, Unit, build_plus_tree
from compile.to_pytket import compile
import compile.to_pytket as TP
from compile.frames import leakage, scatter_code, semantic_action

ATOL = 1e-10
MODES = [False, True]


def _qq_ty():
    return Arrow(Q(), Q())


def _h_value():
    return Lam("hx", Q(), Q(), Seq(Var("hx", Q()), H(0, Q())))


def _s_value():
    return Lam("sy", Q(), Q(), Seq(Var("sy", Q()), S(0, Q())))


def _t_value():
    return Lam("tz", Q(), Q(), Seq(Var("tz", Q()), T(0, Q())))


def _apply_f_branch(f_name):
    """Branch term destructuring (i, a) from I⊗Q via Id and applying Var(f_name) to a."""
    ia_ty = Ten(Unit(), Q())
    return LetPair(
        "i", "a", Unit(), Q(),
        Id(ia_ty),
        Pair(Var("i", Unit()), Apply(Var(f_name, _qq_ty()), Var("a", Q()))),
    )


def test_nplusmap_closed_branches_baseline():
    """Closed-branch NPlusMap still works (regression check)."""
    ia_ty = Ten(Unit(), Q())
    branches = (Id(ia_ty), Id(ia_ty), Id(ia_ty))
    summand_types = (ia_ty, ia_ty, ia_ty)
    pm = NPlusMap(summand_types, branches)
    result = compile(pm)
    assert result.circuit.n_qubits >= 2


def _three_branch_open_pm():
    """The open occurrence itself: three branches, each USING its own f."""
    ia_ty = Ten(Unit(), Q())
    return NPlusMap((ia_ty, ia_ty, ia_ty),
                    (_apply_f_branch("f0"), _apply_f_branch("f1"),
                     _apply_f_branch("f2")))


def _abstract_three_branch():
    """λinput:((Q⊸Q)⊗((Q⊸Q)⊗((Q⊸Q)⊗sum))). let f0,f1,f2,s = input in s; pm"""
    qq = _qq_ty()
    ia_ty = Ten(Unit(), Q())
    sum_ty = build_plus_tree([ia_ty, ia_ty, ia_ty])
    input_ty = Ten(qq, Ten(qq, Ten(qq, sum_ty)))
    body = LetPair(
        "f0", "rest1", qq, Ten(qq, Ten(qq, sum_ty)), Var("input", input_ty),
        LetPair(
            "f1", "rest2", qq, Ten(qq, sum_ty),
            Var("rest1", Ten(qq, Ten(qq, sum_ty))),
            LetPair(
                "f2", "s", qq, sum_ty, Var("rest2", Ten(qq, sum_ty)),
                Seq(Var("s", sum_ty), _three_branch_open_pm()),
            ),
        ),
    )
    return Lam("input", input_ty, sum_ty, body)


def _applied_three_branch():
    """The same abstraction, applied to concrete H, S and T function values."""
    ia_ty = Ten(Unit(), Q())
    sum_ty = build_plus_tree([ia_ty, ia_ty, ia_ty])
    arg = Pair(_h_value(), Pair(_s_value(), Pair(_t_value(), Id(sum_ty))))
    return Apply(_abstract_three_branch(), arg)


def _closed_reference():
    """The INDEPENDENT reference: an NPlusMap whose branches apply H, S and T
    directly as morphisms. Nothing about it comes from the open path."""
    ia_ty = Ten(Unit(), Q())

    def closed_branch(gate_term):
        return LetPair(
            "i", "a", Unit(), Q(),
            Id(ia_ty),
            Pair(Var("i", Unit()), Seq(Var("a", Q()), gate_term)),
        )

    return NPlusMap(
        (ia_ty, ia_ty, ia_ty),
        (closed_branch(H(0, Q())), closed_branch(S(0, Q())),
         closed_branch(T(0, Q()))))


def _reference_action():
    """The closed reference's own exact framed action -- and it is checked to
    BE exact, so the oracle is not merely "some matrix"."""
    r = compile(_closed_reference(), materialize=True)
    sb = r.selected_boundary
    U = r.circuit.get_unitary()
    assert leakage(sb.ingress, U, sb.egress) < ATOL, (
        "the closed reference itself leaks, so it cannot serve as an oracle")
    assert abs(float(r.circuit.phase)) < ATOL
    A = semantic_action(sb.ingress, U, sb.egress)
    assert A.shape == (6, 6)
    assert np.allclose(A.conj().T @ A, np.eye(6), atol=ATOL, rtol=0.0)
    return A


def _live_plan(term, materialize):
    TP._USE_BLOCK_OBSERVED.clear()
    res = compile(term, materialize=materialize)
    assert TP._USE_BLOCK_OBSERVED, "the open occurrence reached no Block plan"
    return res, TP._USE_BLOCK_OBSERVED[-1]


def test_nplusmap_open_branches_via_apply():
    """The ABSTRACT occurrence keeps its open Block: each branch USES its
    own function resource and is completed against the two it does not, a
    direct sum of three equal blocks 64 + 64 + 64 = 192 — pinned rather
    than left to "a circuit came out".

    The APPLIED term is a nominal rule-(A) redex: the leftmost-outermost
    normalizer substitutes the concrete function values before
    allocation, so no open Block exists for it — the occurrence closes
    and the artifact sits on the bare 3-qubit Z3⊗Q carrier. Its
    semantics are gated exactly against the independent closed reference
    in test_nplusmap_open_branches_semantic."""
    result, pl = _live_plan(_abstract_three_branch(), materialize=False)
    assert result.circuit is not None
    assert {b.index: b.dim for b in pl.branches} == {0: 64, 1: 64, 2: 64}
    assert pl.ingress.dim == 192 and pl.egress.dim == 192
    assert sum(b.dim for b in pl.branches) == pl.ingress.dim, (
        "the parent is the DIRECT SUM of its blocks")
    assert pl.validate()
    # every alternative uses exactly one resource and carries the other two
    for b in pl.branches:
        assert len(b.uses) == 1 and len(b.inactive) == 2
        assert {x.owner_id for x in b.used_bindings} == set(b.uses)

    # applied: normalized closed, no open plan, bare carrier
    TP._USE_BLOCK_OBSERVED.clear()
    r = compile(_applied_three_branch(), materialize=False)
    assert not TP._USE_BLOCK_OBSERVED, (
        "the applied selector still built an open Block; the normalizer "
        "did not substitute the concrete function values")
    assert r.circuit.n_qubits == 3


@pytest.mark.parametrize("materialize", MODES)
def test_nplusmap_applied_normalizes_to_the_closed_reference(materialize):
    """EXACT comparison against the independently compiled closed
    reference. The applied selector is a nominal rule-(A) redex, so the
    normalizer substitutes the concrete function values and the whole
    program compiles first-order on the Z3⊗Q carrier — its framed action
    must equal the reference's, exactly, in both modes."""
    A_ref = _reference_action()
    r = compile(_applied_three_branch(), materialize=materialize)
    sb = r.selected_boundary
    U = r.circuit.get_unitary()
    assert leakage(sb.ingress, U, sb.egress) < ATOL
    assert abs(float(r.circuit.phase)) < ATOL
    A = semantic_action(sb.ingress, U, sb.egress)
    assert A.shape == (6, 6)
    np.testing.assert_allclose(A, A_ref, atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_nplusmap_abstract_block_sector_equations(materialize):
    """The ABSTRACT occurrence's open Block still satisfies the sector
    equations W J_i^- = J_i^+ Vhat_i on the live plan (the applied
    program no longer builds a Block; the abstract one is the wire-level
    subject)."""
    _res, pl = _live_plan(_abstract_three_branch(), materialize)

    scratch = Circuit(pl.ambient_width)
    TP._emit_open_use_block(scratch, pl)
    assert abs(float(scratch.phase)) < ATOL, "the Block carries a global phase"

    # The 12-qubit ambient exceeds pytket's dense-simulation ceiling, so
    # W is probed column by column with the numpy statevector applier.
    from test_lam_direct_boundary import _run

    def W_columns(cols):
        out = np.zeros((1 << pl.ambient_width, len(cols)), dtype=complex)
        for j, c in enumerate(cols):
            out[:, j] = _run(scratch, c)
        return out

    # Each sector equation, W J_i^- = J_i^+ Vhat_i, on the live plan.
    # (The 6x6 "visible action restricted to main" comparison belonged to
    # the APPLIED block, whose owned resources were concrete gates; the
    # abstract block's action legitimately spans its owned fibres, so its
    # claims are the tagged-sector equations below.)
    for b in pl.branches:
        Jm = pl.inclusion(b.index, "ingress")
        Jp = pl.inclusion(b.index, "egress")
        assert len(Jm) == len(Jp) == b.dim
        in_codes = list(pl.tagged_codes(b.index, "ingress"))
        Wc = W_columns(in_codes)                      # = W @ J_i^-
        u_out = np.zeros((1 << pl.ambient_width, b.dim), dtype=complex)
        for j, c in enumerate(pl.tagged_codes(b.index, "egress")):
            u_out[c, j] = 1.0
        Vhat = u_out.conj().T @ Wc
        assert np.allclose(Wc, u_out @ Vhat, atol=ATOL, rtol=0.0), (
            f"block {b.index} does not satisfy W J^- = J^+ Vhat: it leaks "
            f"out of its own sector")
        assert np.allclose(Vhat.conj().T @ Vhat, np.eye(b.dim), atol=ATOL,
                           rtol=0.0)
