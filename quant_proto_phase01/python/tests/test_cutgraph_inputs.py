"""Each operand owns its typed input, including when it runs later."""
from itertools import product

import numpy as np
import pytest

from backends.materialize import apply_swaps, swaps_for_perm
from compile.to_pytket import compile_with_artifacts
from lang.terms import (Apply, Capture, CasePar, DistR, H, HandleFamily, Id,
                        Lam, LetPair, Pair, PlusMap, Seq, TenTerm, UndistL, Var, X)
from lang.types import Arrow, Plus, Q, Ten, Unit
from typing_.check import type_of

I, Q1 = Unit(), Q()
F = Arrow(Q1, Q1)
BANK, STATE = Ten(F, F), Ten(Q1, Q1)
XH = np.kron([[0, 1], [1, 0]], np.array([[1, 1], [1, -1]]) / np.sqrt(2))
pytestmark = pytest.mark.parametrize("rewrite,materialize", list(product((False, True), repeat=2)))


def _check(term, expected, rewrite, materialize):
    run, artifacts = compile_with_artifacts(term, rewrite=rewrite, materialize=materialize)
    assert len(artifacts) > 1
    assert not run.work_qubits
    circuit = run.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(run.physical_perm))
    np.testing.assert_allclose(circuit.get_unitary(), expected, rtol=0, atol=1e-12)


def _resume(v):
    # An identity through a real continuation cut.
    hole = Lam("k", F, Q1, Apply(Var("k", F), v))
    return LetPair("z", "r", Q1, F, Capture(Q1, Q1, Q1, hole),
                   Apply(Var("r", F), Var("z", Q1)))


def test_supplied_bank_needs_no_extra_state_lambda(rewrite, materialize):
    actions = Pair(Lam("l", Q1, Q1, Seq(Var("l", Q1), X(0, Q1))),
                   Lam("h", Q1, Q1, Seq(Var("h", Q1), H(0, Q1))))
    calls = Pair(Apply(Var("a", F), Var("u", Q1)),
                 Apply(Var("b", F), _resume(Var("v", Q1))))
    body = LetPair("a", "b", F, F, Var("bank", BANK),
                   LetPair("u", "v", Q1, Q1, Var("s", STATE), calls))
    program = Lam("bank", BANK, Arrow(STATE, STATE), Lam("s", STATE, STATE, body))
    head = Apply(program, actions)
    direct = Apply(head, Id(STATE))
    wrapped = Apply(Lam("w", STATE, STATE, Apply(head, Var("w", STATE))), Id(STATE))
    # Pair retains the empty contexts of both functions. Only the state
    # belongs to Id, even though both presentations have two physical wires.
    assert type_of(direct)[0] == Ten(Ten(I, I), STATE)
    assert type_of(wrapped)[0] == STATE
    unpacked = LetPair("x", "y", Q1, Q1, Id(STATE),
                       Apply(head, Pair(Var("x", Q1), Var("y", Q1))))
    for term in (direct, wrapped, unpacked):
        _check(term, XH, rewrite, materialize)


@pytest.mark.parametrize("make_pair", [Pair, TenTerm])
def test_two_independent_live_inputs(make_pair, rewrite, materialize):
    left = Apply(Lam("a", Q1, Q1, _resume(Var("a", Q1))), X(0, Q1))
    _check(make_pair(left, H(0, Q1)), XH, rewrite, materialize)


def test_application_head_and_argument_both_take_input(rewrite, materialize):
    # In the opposite direction the head captures a live input. The
    # argument must still have its own wire when the closure runs.
    body = Lam("y", Q1, STATE, Pair(_resume(Var("y", Q1)), Var("x", Q1)))
    head = LetPair("x", "u", Q1, I, Pair(X(0, Q1), Id(I)), body)
    _check(Apply(head, H(0, Q1)), XH[[0, 2, 1, 3]], rewrite, materialize)


def test_delayed_case_owns_its_selector_before_sink_arrives(rewrite, materialize):
    bit, arm_ty = Plus(I, I), Ten(Q1, I)

    def arm(gate):
        return LetPair("a", "u", Q1, I, Id(arm_ty),
                       Pair(Var("u", I), Seq(Var("a", Q1), gate)))

    arms = PlusMap(arm_ty, arm_ty, arm(Id(Q1)), arm(X(0, Q1)))
    case = Seq(Id(Ten(Q1, bit)), Seq(DistR(Q1, I, I), Seq(arms, UndistL(I, I, Q1))))
    term = Pair(CasePar(bit, Q1, case), H(0, Q1))
    # (x, b, z) goes to (b, x XOR b, H z). The case is forced at export.
    flip = np.eye(4)[[0, 2, 3, 1]]
    _check(term, np.kron(flip, np.array([[1, 1], [1, -1]]) / np.sqrt(2)), rewrite, materialize)


def test_family_providers_and_client_have_separate_inputs(rewrite, materialize):
    def provider(i, gate):
        body = Lam("a", Q1, STATE, Pair(Var("a", Q1), Var(f"x{i}", Q1)))
        return LetPair(f"x{i}", "u", Q1, I, Pair(gate, Id(I)), body)

    calls = Pair(Apply(Var("a", F), Var("v", Q1)), Apply(Var("b", F), Var("u", Q1)))
    body = LetPair("a", "b", F, F, Var("fs", BANK), calls)
    client = LetPair("u", "v", Q1, Q1, Id(STATE), Lam("fs", BANK, STATE, body))
    providers = (provider(0, X(0, Q1)), provider(1, H(0, Q1)))
    term = HandleFamily((Q1, Q1), (Q1, Q1), (Q1, Q1), STATE, providers, client)
    # Client outputs (v, u), then the two providers' extras (X x0, H x1).
    expected = np.kron(XH, np.eye(4)).reshape(2, 2, 2, 2, 16)
    _check(term, expected.transpose(3, 2, 0, 1, 4).reshape(16, 16), rewrite, materialize)


def test_let_body_can_use_both_named_functions_and_implicit_input(rewrite, materialize):
    actions = Pair(Lam("l", Q1, Q1, Seq(Var("l", Q1), X(0, Q1))),
                   Lam("h", Q1, Q1, Seq(Var("h", Q1), H(0, Q1))))
    passed = Apply(Lam("x", Q1, Q1, _resume(Var("x", Q1))), Id(Q1))
    call = Apply(Var("a", F), Apply(Var("b", F), passed))
    term = LetPair("a", "b", F, F, actions, call)
    _check(term, np.array([[1, -1], [1, 1]]) / np.sqrt(2), rewrite, materialize)
