"""End-to-end checks of closed scope recovery and tag transport."""

from dataclasses import replace

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm
from compile.clean_workspace import cheaper_executable
from compile.specialization import specialize_program
from compile.to_pytket import Compiled, compile, compile_with_artifacts
from core.perm import WirePerm
from lang.terms import (
    Apply, DatatypeControl, ExpInvolution, GlobalPhase, Id, Inverse, Lam,
    LetPair, Pair, RepresentationScope, Seq, TagPerm, TenTerm, TwistTen, Var, X, Z,
)
from lang.types import Arrow, Q, Ten, Unit, build_plus_tree

from .test_routed_scope_rewrite import _selector


def _physical(result):
    c = result.circuit.copy()
    apply_swaps(c, swaps_for_perm(result.physical_perm))
    return c


def _cx(result):
    c = _physical(result)
    DecomposeBoxes().apply(c)
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(c)
    return c.n_gates_of_type(OpType.CX)


def _view(wrong=False):
    q = Q()
    row = Ten(q, Ten(q, Ten(q, q)))
    route = _selector(4, row, (0, 1, 2, 3))
    tag = route.dt_rep
    state, rep = Ten(tag, row), Ten(row, tag)
    back = Arrow(row, state)

    def expose(name):
        return Lam(name, state, rep, Seq(Var(name, state), route, TwistTen(tag, row)))

    # Different binder spellings and a deliberate shadow of the provider's
    # data variable. A restore with a matching type alone is insufficient.
    v = Apply(expose("inverse"), Id(state))
    if wrong:
        v = TwistTen(tag, row)
    put = Lam("x", row, state, Seq(Pair(Var("x", row), Var("a", tag)), Inverse(v)))
    view = Lam("s", state, Ten(row, back), LetPair(
        "x", "a", row, tag, Apply(expose("forward"), Var("s", state)),
        Pair(Var("x", row), put)))
    term = LetPair("a", "k", row, back, Apply(view, Id(state)),
                   Apply(Var("k", back), Seq(Var("a", row), X(0, row))))
    return term, v, row, tag


@pytest.mark.parametrize("materialize", [False, True])
def test_specialize_linear_restore_and_publish_its_own_evidence(materialize):
    term, _, _, _ = _view()
    assert isinstance(specialize_program(term), RepresentationScope)
    result, cuts = compile_with_artifacts(term, rewrite=True, materialize=materialize,
                                          clean_workspace=0, explain=True)
    assert cuts and cuts[0].input_frame == result.input_frame
    assert any("Selected closed specialization" in line for line in result.log)
    assert _cx(result) == 24
    # Column (label, row) has exactly the bit indexed by label toggled.
    expected = np.eye(64)[:, [x ^ (8 >> (x >> 4)) for x in range(64)]]
    np.testing.assert_allclose(_physical(result).get_unitary(), expected, atol=1e-11, rtol=0)


def test_written_split_and_inverse_have_the_same_scope():
    _, view, row, tag = _view()
    split = LetPair("x", "y", row, tag, view,
                    Pair(Seq(Var("x", row), X(0, row)), Var("y", tag)))
    recovered = specialize_program(Seq(split, Inverse(view)))
    assert recovered == RepresentationScope(view, TenTerm(X(0, row), Id(tag)))


def test_wrong_restore_and_crossed_lanes_do_not_certify_a_view():
    wrong, _, _, _ = _view(wrong=True)
    assert specialize_program(wrong) is wrong
    q = Q()
    pair = Ten(q, q)
    forward = TwistTen(q, q)
    split = LetPair("x", "y", q, q, Seq(Id(pair), forward),
                    Pair(Var("y", q), Var("x", q)))
    crossed = Seq(split, Inverse(forward))
    assert specialize_program(crossed) is crossed


def _matrix(perm):
    return np.eye(4)[:, [*perm, *range(len(perm), 4)]]


def _rotation(perm, angle):
    return np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * _matrix(perm)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("budget", [None, 0, 3])
def test_three_cycle_conjugates_a_rotation_with_phase_on_the_idle_word(materialize, budget):
    d = build_plus_tree([Unit()] * 3)
    p, q = (2, 0, 1), (0, 2, 1)
    t = RepresentationScope(TagPerm(p, d), Seq(GlobalPhase(0.13, d),
                                               ExpInvolution(-0.33, TagPerm(q, d))))
    expected = np.exp(0.13j) * _matrix(p).T @ _rotation(q, -0.33) @ _matrix(p)
    result = compile(t, rewrite=True, materialize=materialize, clean_workspace=budget)
    assert _cx(result) == 2
    np.testing.assert_allclose(_physical(result).get_unitary(), expected, atol=1e-11, rtol=0)


def test_unknown_gate_flushes_the_permutation_and_the_phase_is_relative():
    d = build_plus_tree([Unit()] * 3)
    p = (2, 0, 1)
    q = (1, 0)  # Fix both the third label and the physical padding.
    phase = GlobalPhase(0.27, d)
    t = Seq(TagPerm(p, d), ExpInvolution(0.47, TagPerm(q, d)), Z(0, d), phase)
    tag = build_plus_tree([Unit()] * 2)
    selector = DatatypeControl("test", 2, tag, d, (Id(d), t))
    moved = specialize_program(selector)
    assert moved is not selector
    expected = np.eye(8, dtype=complex)
    expected[4:, 4:] = (np.exp(0.27j) * np.diag([1, 1, -1, -1])
                        @ _rotation(q, 0.47) @ _matrix(p))
    np.testing.assert_allclose(_physical(compile(moved)).get_unitary(), expected,
                               atol=1e-11, rtol=0)


def test_a_costlier_valid_transport_keeps_the_previous_winner():
    d = build_plus_tree([Unit()] * 3)
    p, q = TagPerm((0, 2, 1), d), TagPerm((1, 0, 2), d)
    t = Seq(p, Z(0, d), Inverse(p), p, GlobalPhase(0.13, d),
            ExpInvolution(0.27, q), Inverse(p), q)
    trial = specialize_program(t)
    assert trial is not t
    selected, records = compile_with_artifacts(t, rewrite=True, clean_workspace=0, explain=True)
    assert _cx(selected) == 9 < _cx(compile(trial, rewrite=True, clean_workspace=0))
    assert records and not any("Selected closed specialization" in line for line in selected.log)
    np.testing.assert_allclose(_physical(selected).get_unitary(),
                               _physical(compile(t)).get_unitary(), atol=1e-11, rtol=0)


def test_cost_charges_only_physical_swaps_and_breaks_ties_by_work():
    pending = Compiled(Circuit(2), WirePerm([1, 0]))
    done = Compiled(Circuit(2).CX(0, 1), WirePerm([0, 1]))
    assert cheaper_executable(pending, done)
    assert not cheaper_executable(done, pending)
    fixed = replace(pending, fixed_outputs=True)
    assert cheaper_executable(replace(done, fixed_outputs=True), fixed)
    work = replace(done, circuit=Circuit(3).CX(0, 1), work_qubits=(2,))
    assert cheaper_executable(done, work)
    assert not cheaper_executable(work, done)


def test_two_specialized_uses_keep_the_original_input_and_fuse():
    first, _, _, _ = _view()
    assert isinstance(first.pair, Apply)
    second = replace(first, pair=Apply(first.pair.f, first))
    recovered = specialize_program(second)
    assert isinstance(recovered, Id)
    result = compile(second, rewrite=True)
    assert _cx(result) == 0
    np.testing.assert_allclose(_physical(result).get_unitary(), np.eye(64),
                               atol=1e-11, rtol=0)


def test_equal_actions_with_a_scalar_phase_are_not_an_inverse_pair():
    first, _, row, _ = _view()
    effect = Seq(Var("a", row), GlobalPhase(np.pi / 2, row))
    first = replace(first, body=Apply(first.body.f, effect))
    second = replace(first, pair=Apply(first.pair.f, first))
    assert not isinstance(specialize_program(second), Id)
    result = compile(second, rewrite=True)
    np.testing.assert_allclose(_physical(result).get_unitary(), -np.eye(64),
                               atol=1e-11, rtol=0)


def test_a_transport_must_stay_in_its_own_typed_factor():
    d = build_plus_tree([Unit()] * 3)
    p = TagPerm((2, 0, 1), d)
    q = TagPerm((0, 2, 1), d)
    action = RepresentationScope(p, ExpInvolution(0.36, q))
    spectator = Z(0, Q())
    both = TenTerm(action, spectator)
    result = specialize_program(both)
    assert result.f == specialize_program(action) and result.g is spectator
    assert isinstance(result.f, ExpInvolution)
    for unsafe in (RepresentationScope(p, ExpInvolution(0.36, p)),
                   Seq(TagPerm((0, 2, 3, 1), d), ExpInvolution(0.36, q)),
                   Seq(TagPerm((1, 0), Q()), TagPerm((1, 0), Q()))):
        assert specialize_program(unsafe) is unsafe
