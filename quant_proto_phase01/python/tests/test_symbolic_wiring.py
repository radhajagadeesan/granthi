"""Test outputs in logical coordinates and separately count physical routing."""
from dataclasses import replace
from random import Random

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType

from backends.materialize import apply_swaps, swaps_for_perm
from backends.optimize import compile_optimized, full_cx_config, optimize_compiled
from backends.wiring import finish_wiring, logical_matrix
from compile.frames import apply_wire_perm
from compile.to_pytket import Compiled, compile
from core.perm import WirePerm, identity
from lang.terms import Id, NPlusMap, PlusMap, Seq, TwistTen, GlobalPhase
from lang.types import Q, Ten


def physical(c, p):
    copy = c.copy()
    apply_swaps(copy, swaps_for_perm(p))
    return copy.get_unitary()


def test_implicit_and_explicit_routes_compose_in_execution_order():
    rng = Random(2919)
    for n in range(2, 7):
        for _ in range(10):
            c = Circuit(n)
            c.add_phase(0.375)
            for j in range(12):
                a, b = rng.sample(range(n), 2)
                c.SWAP(a, b).H(b).CX(b, a)
                if j == 6:
                    c.replace_SWAPs()
            p = WirePerm(rng.sample(range(n), n))
            expected = physical(c, p)
            for fixed in (False, True):
                body, perm, motion = finish_wiring(c.copy(), p, fixed=fixed)
                assert fixed or body.n_gates_of_type(OpType.SWAP) == 0
                assert not fixed or perm == identity(n)
                np.testing.assert_allclose(body.get_unitary(), physical(c, motion), atol=1e-12)
                np.testing.assert_allclose(physical(body, perm), expected, atol=1e-12)
                np.testing.assert_allclose(logical_matrix(body, perm), expected, atol=1e-12)


@pytest.mark.parametrize("arity", [2, 3, 4])
def test_coherent_common_three_cycle_is_symbolic_with_inverse_on_padding(arity):
    q = Q()
    t = Ten(q, Ten(q, q))
    turn = TwistTen(q, Ten(q, q))
    choice = (PlusMap(t, t, turn, turn) if arity == 2
              else NPlusMap((t,) * arity, (turn,) * arity))
    m = (arity-1).bit_length()
    reference = np.eye(1 << (3 + m), dtype=complex)
    block = physical(Circuit(3), WirePerm([1, 2, 0]))
    for a in range(arity):
        reference[8*a:8*a+8, 8*a:8*a+8] = block
    for fixed in (False, True):
        c = compile(choice, materialize=fixed)
        np.testing.assert_allclose(physical(c.circuit, c.perm), reference, atol=1e-12)
        assert c.circuit.n_gates_of_type(OpType.SWAP) == 2 * int(fixed)
        if arity != 3:
            assert c.circuit.n_gates == 2 * int(fixed)


def test_only_the_difference_is_controlled_including_relative_phase():
    q = Q()
    t = Ten(q, q)
    turn = TwistTen(q, q)
    phase = 0.37
    arms = (turn, Seq(turn, GlobalPhase(phase, t)), turn, Id(t))
    body = compile(NPlusMap((t,) * 4, arms))
    assert body.perm.new_to_old == [0, 1, 3, 2]
    u = body.logical_unitary()
    expected = np.eye(16, dtype=complex)
    for i in range(3):
        expected[[4*i+1, 4*i+2]] = expected[[4*i+2, 4*i+1]]
    expected[4:8] *= np.exp(1j * phase)
    np.testing.assert_allclose(u, expected, atol=1e-12)
    assert body.circuit.n_gates_of_type(OpType.SWAP) == 0


def test_compose_and_optimize_do_not_reintroduce_swaps():
    q = Q()
    f = TwistTen(q, Ten(q, q))
    plain = compile(f)
    assert plain.circuit.n_gates == 0
    out = compile_optimized(f)
    assert out.target_satisfied and out.circuit.n_gates == 0
    assert out.perm == plain.perm
    fixed = compile_optimized(f, materialize=True)
    assert fixed.perm == identity(3)
    np.testing.assert_allclose(fixed.circuit.get_unitary(), physical(out.circuit, out.perm),
                               atol=1e-10)
    assert compile(Seq(f, TwistTen(Ten(q, q), q))).circuit.n_gates == 0


def test_optimizer_can_change_the_assignment_with_original_evidence_intact():
    q = Q()
    source = compile(TwistTen(q, Ten(q, q)))
    # Additional three-CX exchange is introduced *inside* the optimizer.
    c = Circuit(3).CX(0, 1).CX(1, 0).CX(0, 1)
    source = replace(source, circuit=c)
    original = source.perm.new_to_old[:]
    out = optimize_compiled(source, config=full_cx_config())
    assert out.target_satisfied and out.circuit.n_gates == 0
    assert original == source.perm.new_to_old != out.perm.new_to_old
    np.testing.assert_allclose(physical(out.circuit, out.perm),
                               physical(source.circuit, source.perm), atol=1e-10)
    restored = apply_wire_perm(out.output_frame, out.perm.new_to_old)
    assert tuple(restored.codes) == tuple(source.logical_output_frame().codes)
    assert out.output_ports == out.output_frame.ports
    assert out.selected_boundary.egress.codes == out.output_frame.codes


def test_oracle_budget_fallback_keeps_layout_and_clean_suffix():
    c = Compiled(Circuit(12), WirePerm([1, 2, 0, *range(3, 11)]), work_qubits=(11,))
    o = optimize_compiled(c, config=full_cx_config())
    assert o.circuit is c.circuit and not o.target_satisfied
    assert o.physical_perm == c.physical_perm


def test_synthesis_discovers_a_constant_exchange_and_carries_it_through_a_gate():
    from compile.clean_workspace import synthesize
    from pytket.circuit import Op, QControlBox
    c = Circuit(4)
    for word in range(4):
        c.add_qcontrolbox(QControlBox(Op.create(OpType.SWAP), 2, word), [0, 1, 2, 3])
    c.H(2).add_phase(0.25)
    for fixed in (False, True):
        source = Compiled(c, identity(4), fixed_outputs=fixed)
        result = synthesize(source, 0)
        assert result.circuit.n_gates_of_type(OpType.SWAP) == int(fixed)
        assert result.circuit.n_gates == 1 + int(fixed)
        np.testing.assert_allclose(physical(result.circuit, result.physical_perm),
                                   c.get_unitary(), atol=1e-11)
