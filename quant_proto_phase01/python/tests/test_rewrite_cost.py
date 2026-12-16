"""Check the additive scorer against the original whole-circuit count."""

from types import SimpleNamespace

import pytest
from pytket.circuit import CircBox, Circuit, Op, OpType, QControlBox
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm
from compile import rewrite_cost
from core.perm import WirePerm


@pytest.mark.parametrize("materialize", [False, True])
def test_nested_boxes_angles_and_output_routing_match_whole_rebase(materialize):
    inner = Circuit(2).TK2(0, 0, 0, 0, 1).TK2(0.25, 0, 0, 1, 0)
    inner.add_phase(0.125).SWAP(0, 1)
    inner.replace_SWAPs()
    negative_control = QControlBox(Op.create(OpType.Rz, [0.25]), 1, [False])
    box = QControlBox(negative_control, 1)
    circuit = Circuit(4).add_circbox(CircBox(inner), [1, 0])
    circuit.add_qcontrolbox(box, [2, 1, 3])
    circuit.add_qcontrolbox(box, [0, 3, 2])
    perm = WirePerm((2, 0, 3, 1))
    if materialize:
        apply_swaps(circuit, swaps_for_perm(perm))
        perm = WirePerm(range(4))
    compiled = SimpleNamespace(circuit=circuit, perm=perm)
    snapshot = circuit.to_dict()

    reference = circuit.copy()
    apply_swaps(reference, swaps_for_perm(perm))
    DecomposeBoxes().apply(reference)
    decomposed = reference.n_gates
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(reference)

    assert rewrite_cost.circuit_cost(compiled) == (decomposed, reference.n_gates)
    assert circuit.to_dict() == snapshot


def test_comparison_rebases_only_distinct_local_gates(monkeypatch):
    seen = []

    class RecordingRebase:
        def __init__(self, *args, **kwargs):
            self.real = AutoRebase(*args, **kwargs)

        def apply(self, circuit):
            commands = circuit.get_commands()
            assert len(commands) == 1
            seen.append(tuple(commands[0].op.params))
            return self.real.apply(circuit)

    monkeypatch.setattr(rewrite_cost, "AutoRebase", RecordingRebase)
    circuit = Circuit(20)
    for _ in range(20):
        circuit.TK2(0, 0, 0, 0, 19).TK2(0.25, 0, 0, 19, 0)
    scorer = rewrite_cost.CircuitCost()
    compiled = SimpleNamespace(circuit=circuit, perm=WirePerm(range(20)))

    assert scorer.score(compiled) == (40, 140)
    assert scorer.score(compiled) == (40, 140)
    assert seen == [(0, 0, 0), (0.25, 0, 0)]


def test_control_cache_distinguishes_wide_control_words():
    base = Op.create(OpType.X)
    all_zero = QControlBox(base, 65, [False] * 65)
    high_bit = QControlBox(base, 65, [True] + [False] * 64)

    assert rewrite_cost._operation_key(all_zero, 66) != rewrite_cost._operation_key(high_bit, 66)
