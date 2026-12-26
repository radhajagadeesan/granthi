"""Full-operator checks for relative permutations on a Boolean selector."""
from random import Random

import numpy as np
import pytest
from pytket.circuit import Circuit, Op, OpType, QControlBox, Qubit
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm
from backends.wiring import finish_wiring
from compile.exchange_blocks import factor_binary
from compile.to_pytket import compile
from core.perm import WirePerm, identity
from .test_lam_direct_boundary import _fixture


def exchange(circuit, tag, a, b, sense=True):
    box = QControlBox(Op.create(OpType.SWAP), 1, [sense])
    return circuit.add_qcontrolbox(box, [tag, a, b])


def cost(circuit):
    body = circuit.copy()
    DecomposeBoxes().apply(body)
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(body)
    return body.n_gates_of_type(OpType.CX), body.n_gates_of_type(OpType.TK1)


def physical(circuit, perm):
    copy = circuit.copy()
    apply_swaps(copy, swaps_for_perm(perm))
    return copy.get_unitary()


@pytest.mark.parametrize("fixed", [False, True])
def test_cycles_toggles_and_noncommuting_neighbours(fixed):
    rng = Random(9721)
    for n in range(3, 7):
        for _ in range(10):
            tag, *others = rng.sample(range(n), n)
            c = Circuit(n).add_phase(0.37).H(tag)
            for _ in range(10):
                a, b = rng.sample(others, 2)
                if rng.randrange(3) == 0:
                    c.X(tag)
                if rng.randrange(2):
                    exchange(c, tag, a, b, bool(rng.randrange(2)))
                else:
                    c.CSWAP(tag, a, b)
            # Change both the selector basis and a target between runs.
            c.H(tag).Rz(0.31, a).CX(b, tag)
            exchange(c, a, tag, b, False).X(a)
            exchange(c, a, b, tag).H(b)
            p = WirePerm(rng.sample(range(n), n))
            expected = physical(c, p)
            before, _, _ = finish_wiring(c.copy(), p, fixed=fixed)
            out, perm, _ = finish_wiring(factor_binary(c, fixed=fixed), p, fixed=fixed)
            assert cost(out) <= cost(before)
            assert not fixed or perm == identity(n)
            assert fixed or not out.n_gates_of_type(OpType.SWAP)
            np.testing.assert_allclose(physical(out, perm), expected, rtol=0, atol=1e-12)


def test_complementary_routes_share_the_whole_permutation():
    c = Circuit(4)
    for sense in (True, False):
        exchange(c, 0, 1, 2, sense)
        exchange(c, 0, 2, 3, sense)
    body, perm, _ = finish_wiring(factor_binary(c, fixed=False), identity(4), fixed=False)
    assert body.n_gates == 0
    assert perm.new_to_old == [0, 2, 3, 1]
    np.testing.assert_allclose(physical(body, perm), c.get_unitary(), atol=1e-12)


def test_fixed_pins_do_not_trade_two_x_gates_for_a_physical_swap():
    c = Circuit(3).X(0).CSWAP(0, 1, 2).X(0)
    assert factor_binary(c, fixed=True) is c
    out = factor_binary(c, fixed=False)
    assert [g.op.type for g in out] == [OpType.CSWAP, OpType.SWAP]
    np.testing.assert_allclose(out.get_unitary(), c.get_unitary(), atol=1e-12)


def test_nested_control_is_a_boundary_and_qubit_names_survive():
    c = Circuit(4)
    exchange(c, 0, 2, 3, False)
    c.add_qcontrolbox(QControlBox(Op.create(OpType.SWAP), 2, [False, True]), [1, 2, 0, 3])
    exchange(c, 0, 3, 2)
    c.rename_units({q: Qubit("data", 2 * i) for i, q in enumerate(c.qubits)})
    out = factor_binary(c, fixed=False)
    assert out.qubits == c.qubits
    assert out.n_gates_of_type(OpType.QControlBox) == 1
    np.testing.assert_allclose(out.get_unitary(), c.get_unitary(), atol=1e-12)
    c.SWAP(c.qubits[2], c.qubits[0])
    c.replace_SWAPs()
    assert factor_binary(c, fixed=False) is c


@pytest.mark.parametrize("name,count", [
    ("qswitch_abstract_sealed", 2),
    ("qswitch_eta_endoQ", 4),
    ("qswitch_eta_sealed", 4),
])
def test_source_and_raw_switches_need_only_relative_exchanges(name, count):
    result = compile(_fixture(name), materialize=False)
    c = result.circuit
    assert not result.work_qubits
    assert c.n_gates == c.n_gates_of_type(OpType.CSWAP) == count
    assert cost(c)[0] == 8 * count


def test_complete_route_does_not_read_back_the_circuit(monkeypatch):
    from compile.exchange_blocks import PlacedExchanges
    from .test_open_composition import CELL, visits

    original = PlacedExchanges.commands
    seen = []

    def verify(self, circuit):
        if self.complete(circuit) and circuit.n_gates:
            seen.append(circuit.n_gates)
            with monkeypatch.context() as m:
                def fail(_):
                    raise AssertionError("reread a complete routing network")
                m.setattr(Circuit, "get_commands", fail)
                return original(self, circuit)
        return original(self, circuit)

    monkeypatch.setattr(PlacedExchanges, "commands", verify)
    result = compile(visits(CELL, 3))
    assert 6 in seen
    assert result.circuit.n_gates_of_type(OpType.CSWAP) == 2


def test_staged_child_and_mixed_circuit_preserve_order():
    from compile.exchange_blocks import PlacedExchanges

    c = Circuit(4)
    trace = PlacedExchanges(c)
    child = PlacedExchanges(Circuit(4))
    child.emit(child.circuit, 2, 0, 3)
    child.emit(child.circuit, 2, 1, 3)
    trace.append(c, child)
    assert trace.complete(c)
    c.H(0)
    trace.emit(c, 2, 1, 3)
    assert not trace.complete(c)
    actual = factor_binary(c, fixed=False, placed=trace)
    np.testing.assert_allclose(actual.get_unitary(), c.get_unitary(), atol=1e-12)
