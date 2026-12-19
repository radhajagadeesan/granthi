"""The CX/TK1 comparison applies to both local alternatives and the root."""
import numpy as np
import pytest
from pytket.circuit import Circuit

from backends.materialize import apply_swaps, swaps_for_perm
from compile.rewrite_cost import CircuitCost
from compile.to_pytket import _emit_nway_controlled, compile, compile_with_artifacts
from lang.terms import CX, DatatypeControl, Id, S, Seq
from lang.types import Q, Ten, Unit, build_plus_tree


def _matrix(result):
    circuit = result.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(result.perm))
    return circuit.get_unitary()


@pytest.mark.parametrize("materialize", [False, True])
def test_more_commands_can_be_a_strict_native_saving(materialize):
    # The negative guard needs separate X pairs on the two S operations
    # after synthesis. Both CCX gates have become unguarded CX gates.
    p = Ten(Q(), Q())
    arm = Seq(CX(0, 1, p), S(0, p), S(1, p), CX(0, 1, p))
    tag = build_plus_tree([Unit(), Unit()])
    term = DatatypeControl("tag", 2, tag, p, (arm, Id(p)))
    original = compile(term, materialize=materialize)
    chosen, records = compile_with_artifacts(term, materialize=materialize, rewrite=True)
    cost = CircuitCost()
    old_commands, old_gates = cost.score(original)
    new_commands, new_gates = cost.score(chosen)
    assert new_commands > old_commands and new_gates < old_gates
    assert records
    assert cost.score(compile(term, materialize=materialize, rewrite=True)) == cost.score(chosen)
    expected = np.diag([1, 1j, -1, 1j, 1, 1, 1, 1])
    for circuit in (original, chosen):
        np.testing.assert_allclose(_matrix(circuit), expected, atol=1e-12, rtol=0)


def test_a_costly_local_synthesis_keeps_the_guarded_implementation():
    # Here separate X pairs on many signed controls exceed the CCX savings.
    body = Circuit(2).CX(0, 1)
    for i in range(18):
        body.S(i % 2)
    commands = body.CX(0, 1).get_commands()
    plain, chosen = Circuit(4), Circuit(4)
    for circ, enabled in ((plain, False), (chosen, True)):
        _emit_nway_controlled(circ, [2], 0, commands, (3, 0).__getitem__,
                              guarded_basis=True, guarded_phase=enabled)
    assert chosen == plain


def test_selection_is_stable_and_an_unscorable_candidate_is_local(monkeypatch):
    cost = CircuitCost()
    values = {"original": (6, 42), "intermediate": (5, 25),
              "winner": (8, 16), "tie": (8, 16), "more_commands": (10, 16)}

    def score(name):
        if name not in values:
            raise RuntimeError("unsupported")
        return values[name]

    monkeypatch.setattr(cost, "score", score)
    assert cost.choose("original", "intermediate", "unsupported", "winner", "tie") == "winner"
    assert cost.choose("original", "winner", "intermediate", "more_commands") == "winner"
    assert cost.choose("unsupported", "winner") == "unsupported"
