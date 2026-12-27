"""Automatic fusion before ordinary and continuation lowering."""
from dataclasses import replace

import numpy as np
import pytest
from pytket import OpType

from compile.frames import frames_agree
from compile.specialization import fuse_open_cuts
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import Apply, Capture, GlobalPhase, H, Id, Inverse, Lam, LetPair, Pair, S, Seq, Var
from .test_open_composition import CELL, FN, origins, visits
from typing_.check import type_of


def captured():
    """Pass the client to a wrapper that supplies two captured actions."""
    client = visits(CELL, 2)
    client_ty = type_of(client)[1]
    state = client.body.body.dom

    def via(f):
        handler = Lam("k", FN, CELL, Apply(Var(f, FN), Apply(Var("k", FN), Var("x", CELL))))
        return Lam("x", CELL, CELL, LetPair(
            "p", "r", CELL, FN, Capture(CELL, CELL, CELL, handler),
            Apply(Var("r", FN), Var("p", CELL))))

    body = Apply(Apply(Apply(Var("client", client_ty), via("f")), via("g")), Var("x", state))
    lam = Lam("f", FN, client_ty.cod,
              Lam("g", FN, client_ty.cod.cod, Lam("x", state, state, body)))
    return Apply(Lam("client", client_ty, client_ty, lam), client)


def exchange_count(result):
    circuit = result.circuit
    return sum(circuit.n_gates_of_type(gate) for gate in (OpType.CSWAP, OpType.CCX))


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_open_round_trips_preserve_the_entire_operator(materialize, n):
    term = visits(CELL, n)
    before = compile(term, materialize=materialize)
    after, artifacts = compile_with_artifacts(term, materialize=materialize, rewrite=True)
    assert artifacts
    # Even without Source fusion, adjacent block permutations cancel.
    assert fuse_open_cuts(term) != term
    assert (exchange_count(before), exchange_count(after)) == (2, 2)
    for bit in (0, 1):
        assert origins(before, bit, 2 * n) == origins(after, bit, 2 * n)


@pytest.mark.parametrize("materialize", [False, True])
def test_capture_keeps_the_public_calling_convention(materialize):
    term = captured()
    before = compile(term, materialize=materialize)
    after, artifacts = compile_with_artifacts(term, materialize=materialize, rewrite=True)
    assert artifacts
    # The cut graph now retains the same native exchanges as ordinary
    # visits, so the middle pair can already cancel without Source fusion.
    assert (exchange_count(before), exchange_count(after)) == (2, 2)
    assert frames_agree(before.input_frame, after.input_frame)
    assert frames_agree(before.output_frame, after.output_frame)
    for bit in (0, 1):
        # CX, CCX and CSWAP are classical permutations. Carry every
        # wire's truth table at once, including the open function ports.
        expected = [0, 1, 2, 8, 9, 5 + bit, 10, 11, 4, 3, 6, 7]
        if bit:
            expected[9:11] = [5, 3]
        for result in (before, after):
            assert float(result.circuit.phase) % 2 == 0
            rows = np.arange(1 << 12)
            rows = rows[((rows >> 4) & 1) == bit]
            wires = (rows >> np.arange(12)[:, None]) & 1
            entry = wires.copy()
            for gate in result.circuit.get_commands():
                *ctrl, x, y = [q.index[0] for q in gate.qubits]
                if gate.op.type in (OpType.SWAP, OpType.CSWAP):
                    toggle = (wires[x] ^ wires[y]) & (wires[ctrl[0]] if ctrl else 1)
                    wires[x] ^= toggle
                    wires[y] ^= toggle
                else:
                    assert gate.op.type in (OpType.CX, OpType.CCX)
                    wires[y] ^= wires[x] & (wires[ctrl[0]] if ctrl else 1)
            np.testing.assert_array_equal(wires[result.physical_perm.new_to_old], entry[expected])


def test_known_actions_have_the_right_relative_phase_and_order():
    client = visits(CELL, 2)
    state = client.body.body.dom
    term = Apply(Apply(Apply(client, Lam("x", CELL, CELL, Seq(Var("x", CELL), H(0, CELL)))),
                       Lam("y", CELL, CELL, Seq(Var("y", CELL), S(0, CELL)))), Id(state))
    before = compile(term, materialize=True)
    after = compile(term, materialize=True, rewrite=True)
    assert (exchange_count(before), exchange_count(after)) == (2, 2)
    op = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    expected = np.kron(np.diag([1, 0]), np.kron(op, np.eye(4)))
    expected += np.kron(np.diag([0, 1]), np.kron(np.eye(2), np.kron(op, np.eye(2))))
    for result in (before, after):
        np.testing.assert_allclose(result.circuit.get_unitary(), expected, atol=1e-12)


def test_equal_type_with_an_extra_phase_is_not_an_inverse():
    term = visits(CELL, 2)
    f, g, state = term, term.body, term.body.body
    second = state.body
    first = second.pair.arg
    op = first.body.g.body
    phase = GlobalPhase(0.25, type_of(op)[1])
    bad = replace(first, body=Seq(first.body.f, Inverse(Seq(op, phase))))
    both = replace(second, pair=Apply(second.pair.f, bad))
    changed = replace(f, body=replace(g, body=replace(state, body=both)))
    assert fuse_open_cuts(changed) is changed
    result = compile(changed, rewrite=True)
    # Routing can still cancel, but the scalar must remain.
    assert exchange_count(result) == 2
    assert np.isclose(np.exp(1j * np.pi * result.circuit.phase), np.exp(-0.25j))


@pytest.mark.parametrize("rewrite", [False, True])
def test_tensor_beta_substitutes_the_two_actions_simultaneously(rewrite):
    client = visits(CELL, 2)
    ty = type_of(client)[1]
    # The two local names deliberately shadow the outer names in reverse.
    pair = Pair(Var("f", FN), Var("g", FN))
    body = LetPair("g", "f", FN, FN, pair,
                   Apply(Apply(client, Var("g", FN)), Var("f", FN)))
    renamed = Lam("f", FN, ty.cod, Lam("g", FN, ty.cod.cod, body))
    actual = compile(renamed, rewrite=rewrite)
    expected = compile(client, rewrite=rewrite)
    assert exchange_count(actual) == 2
    for bit in (0, 1):
        assert origins(actual, bit, 4) == origins(expected, bit, 4)
