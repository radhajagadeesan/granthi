"""A sealed adjoint carries the inverse of an issued wire route."""

import numpy as np
import pytest
from pytket.circuit import OpType

from backends.materialize import apply_swaps, swaps_for_perm
from compile.frames import assert_framed_semantics
from compile.to_pytket import compile
from lang.terms import (
    Apply, Capture, GlobalPhase, H, Id, Inverse, Lam, LetPair, Pair,
    RepresentationScope, Seq, TenTerm, TwistTen, Var, Z,
)
from lang.types import Arrow, Plus, Q, Ten, Unit


def routed_unitary(compiled):
    circuit = compiled.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(compiled.perm))
    return circuit.get_unitary()


def exchange_after_h(other, *, first_output=False):
    q = Q()
    source, target = Ten(q, other), Ten(other, q)
    a, b = Var("a", q), Var("b", other)
    action = Seq(H(0, q), GlobalPhase(0.31, q))
    body = Pair(Seq(b, action), a) if first_output else Pair(b, Seq(a, action))
    return Apply(
        Lam("input", source, target, LetPair(
            "a", "b", q, other, Var("input", source), body,
        )),
        Id(source),
    )


@pytest.mark.parametrize("materialize", [False, True])
def test_adjoint_draws_its_gate_before_the_pending_exchange(materialize):
    forward = exchange_after_h(Q(), first_output=True)
    inverse = compile(Inverse(forward), materialize=materialize)
    commands = inverse.circuit.get_commands()
    assert commands[0].op.type == OpType.H
    assert [q.index[0] for q in commands[0].qubits] == [0]
    assert [cmd.op.type for cmd in commands[1:]] == ([OpType.SWAP] if materialize else [])
    assert inverse.perm.new_to_old == ([0, 1] if materialize else [1, 0])
    np.testing.assert_allclose(
        routed_unitary(inverse), routed_unitary(compile(forward)).conj().T,
        atol=1e-12, rtol=0,
    )


@pytest.mark.parametrize("materialize", [False, True])
def test_scope_cancels_exchange_wiring_without_swap_gates(materialize):
    q = Q()
    forward = exchange_after_h(q, first_output=True)
    scope = compile(
        RepresentationScope(forward, TenTerm(Z(0, q), Id(q))),
        materialize=materialize,
    )
    commands = scope.circuit.get_commands()
    assert [cmd.op.type for cmd in commands] == [OpType.H, OpType.Z, OpType.H]
    assert [cmd.qubits[0].index[0] for cmd in commands] == [1, 1, 1]
    matrix = routed_unitary(compile(forward))
    middle = compile(TenTerm(Z(0, q), Id(q))).circuit.get_unitary()
    np.testing.assert_allclose(routed_unitary(scope), matrix.conj().T @ middle @ matrix,
                               atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_adjoint_transports_padded_frame_through_nonsymmetric_route(materialize):
    tag = Plus(Plus(Unit(), Unit()), Unit())
    forward = exchange_after_h(tag)
    before = compile(forward, materialize=True)
    assert compile(forward).perm.new_to_old == [1, 2, 0]
    adjoint = compile(Inverse(forward), materialize=materialize)
    expected = before.circuit.get_unitary().conj().T
    np.testing.assert_allclose(routed_unitary(adjoint), expected, atol=1e-12, rtol=0)
    assert_framed_semantics(
        adjoint.input_frame, adjoint.circuit.get_unitary(), adjoint.output_frame,
        expected[np.ix_(list(before.input_frame.codes), list(before.output_frame.codes))],
    )

    beside = compile(TenTerm(Id(Q()), Inverse(forward)), materialize=materialize)
    commands = beside.circuit.get_commands()
    (local_h,) = [command for command in commands if command.op.type == OpType.H]
    assert local_h.qubits[0].index[0] == 3
    assert beside.perm.new_to_old == ([0, 1, 2, 3] if materialize else [0, 3, 1, 2])
    np.testing.assert_allclose(
        routed_unitary(beside), np.kron(np.eye(2), expected), atol=1e-12, rtol=0,
    )


@pytest.mark.parametrize("materialize", [False, True])
def test_graph_selected_scope_exports_its_route_without_internal_swaps(materialize):
    q = Q()
    pair, arrow = Ten(q, q), Arrow(q, q)
    client = Lam("h", arrow, q, Apply(Var("h", arrow), Var("x", q)))
    captured = LetPair(
        "p", "k", q, arrow, Capture(q, q, q, client),
        Pair(Var("y", q), Apply(Var("k", arrow), Seq(Var("p", q), H(0, q)))),
    )
    forward = Apply(
        Lam("xy", pair, pair, LetPair("x", "y", q, q, Var("xy", pair), captured)),
        Id(pair),
    )
    exchange = TwistTen(q, q)
    reference = routed_unitary(compile(forward))
    swap = routed_unitary(compile(exchange))
    scope = compile(RepresentationScope(forward, exchange), materialize=materialize)
    np.testing.assert_allclose(routed_unitary(scope), reference.conj().T @ swap @ reference,
                               atol=1e-12, rtol=0)
    assert scope.perm.new_to_old == ([0, 1] if materialize else [1, 0])
    assert [cmd.op.type for cmd in scope.circuit.get_commands()] == (
        [OpType.H, OpType.H, OpType.SWAP] if materialize else [OpType.H, OpType.H]
    )
