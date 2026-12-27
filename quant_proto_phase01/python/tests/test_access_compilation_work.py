"""Check work, not elapsed time, on the access and continuation paths."""
from types import SimpleNamespace

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType

from compile.clean_workspace import cheaper_executable
from compile.code_layout import (OrderedCodes, concat_codes, place_codes,
                                 product_codes, wire_codes)
from compile.cutgraph import Command, Lowering
from compile.exchange_blocks import PlacedExchanges, factor_binary
from compile.rewrite_cost import NativeCost
from compile.to_pytket import _whole_premise_face, compile
from lang.analysis import analysis_scope
from .test_open_fusion import captured


def test_record_payload_boundaries_through_append_and_adjoint(monkeypatch):
    inner = PlacedExchanges(Circuit(4))
    inner.emit(inner.circuit, 0, 1, 2)
    inner.native(inner.circuit, OpType.Rz, (1,), .17)
    inner.native(inner.circuit, OpType.CX, (2, 3))
    inner.emit(inner.circuit, 0, 1, 2)
    outer = PlacedExchanges(Circuit(4))
    c = outer.circuit
    outer.append(c, inner)
    wires = [3, 1, 0, 2]
    c.add_circuit(inner.circuit.dagger(), wires)
    outer.attach(c, inner, wires, True)
    assert outer.complete(c)
    expected = c.get_unitary()
    with monkeypatch.context() as m:
        def fail(_):
            raise AssertionError("reread the mixed routing network")
        m.setattr(Circuit, "get_commands", fail)
        rebuilt = Circuit(4)
        for cmd in outer.commands(c):
            rebuilt.add_gate(cmd.op, cmd.qubits)
        out = factor_binary(c, fixed=False, placed=outer)
    np.testing.assert_allclose(rebuilt.get_unitary(), expected, atol=1e-12)
    np.testing.assert_allclose(out.get_unitary(), expected, atol=1e-12)
    # Untracked instructions require the actual circuit.
    c.X(1)
    assert not outer.complete(c)
    assert len(outer.commands(c)) == c.n_gates


def test_counts_before_order_but_depth_still_breaks_ties(monkeypatch):
    def program(c):
        return SimpleNamespace(circuit=c, work_qubits=(), fixed_outputs=False)
    a = program(Circuit(4).CX(0, 1).CX(2, 3))
    b = program(Circuit(4).CX(0, 1).CX(1, 2))
    c = program(Circuit(4).CX(2, 3))
    with monkeypatch.context() as m:
        def fail(*args):
            raise AssertionError("ordered the circuit for an additive decision")
        m.setattr(NativeCost, 'rank', fail)
        assert cheaper_executable(c, b)
        assert not cheaper_executable(b, c)
    assert cheaper_executable(a, b)
    assert not cheaper_executable(b, a)
    assert not cheaper_executable(a, a)
    assert NativeCost().additive(Circuit(1).Rz(.5, 0)) is None


@analysis_scope
def test_binary_certificates_are_shared_without_forgetting_order_or_constants():
    order = tuple(range(16))
    row = wire_codes(order)
    half = wire_codes(order[:8])
    assert concat_codes([(half, 8), (half, 8)]) is row
    assert place_codes(row, order, 16) is row
    assert place_codes(row, order[::-1], 16) != row
    a = product_codes([(row, order), ((1,), (16,))], 17)
    assert a == place_codes(row, order, 17, fixed=1)
    assert a != place_codes(row, order, 17)
    assert a[0] == 1 and a[-1] == 2**17-1
    with pytest.raises(ValueError):
        product_codes([(row, order), ((0,), (15,))], 17)
    with pytest.raises(ValueError):
        product_codes([(row, order), ((True,), (16,))], 17)


def test_projected_capacity_uses_visible_bits_before_reading_rows(monkeypatch):
    dim = 1 << 16
    part = SimpleNamespace(dim=dim, codes=wire_codes(tuple(range(16))))
    route = SimpleNamespace(reconstructible=True, parts=(part,),
                            placements=(tuple(range(16)),))
    chart = SimpleNamespace(route=route, n_qubits=17)
    face = SimpleNamespace(ordered_wires=tuple(range(1, 17)), local_codes=part.codes)
    def fail(*args):
        raise AssertionError("enumerated a provably non-surjective projection")
    monkeypatch.setattr(OrderedCodes, "_code", fail)
    assert _whole_premise_face(chart, face, None, None) is None


def test_unconditional_chain_is_linear_and_still_detects_cycles():
    from compile.cutgraph import CutGraphRefusal
    low = Lowering()
    x = low.fresh()
    low.commands = [Command(("gate", OpType.X, ()), [x], [], i) for i in range(1000)]
    x.timeline.extend(low.commands)
    edges = low._command_dependencies([x])
    assert sum(map(len, edges.values())) == len(low.commands)-1
    assert low._sort_commands(edges) == list(range(len(low.commands)))
    x.timeline.append(low.commands[0])
    with pytest.raises(CutGraphRefusal, match="cyclic dependency"):
        low._sort_commands(low._command_dependencies([x]))


def test_captured_wiring_keeps_the_native_schedule(monkeypatch):
    from lang.terms import DatatypeControl
    old = Lowering.leaf_block
    def leaf(self, term, *args, **kwargs):
        assert not isinstance(term, DatatypeControl)
        return old(self, term, *args, **kwargs)
    monkeypatch.setattr(Lowering, "leaf_block", leaf)
    result = compile(captured(), rewrite=True)
    assert result.circuit.n_gates_of_type(OpType.CSWAP) == 2
