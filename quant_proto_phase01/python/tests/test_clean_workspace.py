"""Clean suffix synthesis must commute with composition and extraction."""

import math
from dataclasses import replace

import numpy as np
import pytest
from pytket.circuit import Circuit, Op, OpType, QControlBox
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm
from compile.clean_workspace import synthesize
from compile.to_pytket import Compiled, compile, compile_with_artifacts
from compile.uniform_scope import uniform_scopes
from core.perm import WirePerm
from lang.terms import (Apply, Capture, DatatypeControl, ExpInvolution, GlobalPhase,
                        H, Id, Inverse, Lam, LetPair, RepresentationScope, S, Seq, TagPerm,
                        TwistTen, Var, X)
from lang.types import Arrow, Q, Ten, Unit, build_plus_tree


def clean_columns(result):
    n = result.perm.n
    c = result.circuit.copy()
    assert result.work_qubits == tuple(range(n, c.n_qubits))
    assert result.physical_perm.new_to_old == [*result.perm.new_to_old, *result.work_qubits]
    apply_swaps(c, swaps_for_perm(result.physical_perm))
    # Apply each gate to only the zero-initialized columns. Include the
    # full coherent phase and verify every output scratch amplitude.
    a = np.zeros((1 << c.n_qubits, 1 << n), complex)
    stride = 1 << len(result.work_qubits)
    a[::stride] = np.eye(1 << n)
    for command in c:
        wires = [q.index[0] for q in command.qubits]
        view = np.moveaxis(a.reshape((2,) * c.n_qubits + (1 << n,)),
                           wires, range(len(wires)))
        mat = command.op.get_unitary()
        view[...] = (mat @ view.reshape(len(mat), -1)).reshape(view.shape)
    a *= np.exp(1j * np.pi * c.phase)
    matrix = a[::stride].copy()
    a[::stride] = 0
    assert np.max(np.abs(a)) < 1e-10
    return matrix


def same_execution(term, budget, **kwargs):
    ref = compile(term, **kwargs)
    actual, cuts = compile_with_artifacts(term, clean_workspace=budget, **kwargs)
    assert actual.perm.new_to_old == ref.perm.new_to_old
    assert actual.input_frame.codes == ref.input_frame.codes
    assert actual.output_frame.codes == ref.output_frame.codes
    assert actual.input_frame.n_qubits == ref.input_frame.n_qubits
    assert actual.output_frame.n_qubits == ref.output_frame.n_qubits
    assert not ref.work_qubits and len(actual.work_qubits) <= budget
    assert cuts
    np.testing.assert_allclose(clean_columns(actual), clean_columns(ref), rtol=0, atol=1e-10)
    return actual


def tags(n):
    return build_plus_tree([Unit()] * n)


def select(n=8):
    return DatatypeControl("labels", n, tags(n), Q(),
                           tuple(X(0, Q()) if i % 3 != 0 else Id(Q()) for i in range(n)))


@pytest.mark.parametrize("budget", [0, 1, 2, 100000])
@pytest.mark.parametrize("materialize", [False, True])
def test_clean_suffix_on_padded_selector_and_deferred_permutation(budget, materialize):
    term = Seq(select(7), TwistTen(tags(7), Q()))
    result = same_execution(term, budget, materialize=materialize)
    if budget:
        assert result.work_qubits
    assert result.perm.n == 4
    assert bool(result.perm.new_to_old == list(range(4))) == materialize


def test_scratch_reused_in_a_scope_and_after_it():
    ty = Ten(tags(8), Q())
    term = Seq(RepresentationScope(select(), H(3, ty)), S(3, ty), Inverse(select()))
    result = same_execution(term, 6)
    assert result.perm.n == 4
    assert 0 < len(result.work_qubits) <= 2


def test_nested_selection_with_branch_phase_and_idle_word():
    p = Ten(tags(4), Q())
    inner = select(4)
    outer = DatatypeControl("outer", 3, tags(3), p, (
        inner, Seq(GlobalPhase(0.73, p), inner), Seq(inner, H(2, p))))
    result = same_execution(outer, 3)
    assert result.work_qubits


def test_exported_function_is_not_work_and_uses_the_same_carrier_when_applied():
    data = Ten(tags(8), Q())
    f = Lam("x", data, data, Seq(Var("x", data), select()))
    plain = compile(f)
    lowered = compile(f, clean_workspace=7)
    assert lowered.perm.n == plain.perm.n == 8
    assert lowered.work_qubits and min(lowered.work_qubits) == 8
    assert lowered.output_frame.n_qubits == 8
    # This lambda's argument lives on the carrier. Exercise every public
    # input, including arbitrary states on its second half.
    np.testing.assert_allclose(clean_columns(lowered), clean_columns(plain), atol=1e-10)
    assert same_execution(Apply(f, Id(data)), 3).work_qubits


def reflection(n):
    ty = tags(n)
    return Seq(GlobalPhase(-(n - 1) * math.pi / n, ty), *(
        ExpInvolution(math.pi / n, TagPerm(tuple(i ^ m for i in range(n)), ty))
        for m in range(1, n)))


@pytest.mark.parametrize("rewrite", [False, True])
def test_uniform_scope_with_phase_under_control(rewrite):
    ty = tags(8)
    term = DatatypeControl("outer", 2, tags(2), ty, (Id(ty), reflection(8)))
    expected = np.eye(16)
    expected[8:, 8:] = np.ones((8, 8)) / 4 - np.eye(8)
    result = compile(term, clean_workspace=3, rewrite=rewrite)
    np.testing.assert_allclose(clean_columns(result), expected, atol=1e-10, rtol=0)


def test_no_reflection_from_a_partial_table_or_a_nearby_angle():
    term = reflection(8)
    assert uniform_scopes(term) is not term
    assert uniform_scopes(term.g) is term.g
    near = Seq(replace(term.f, theta=term.f.theta + 1e-11), term.g)
    assert uniform_scopes(near) is near
    bad = Seq(term.f, term.g.f, term.g.f, term.g.g.g)
    assert uniform_scopes(bad) is bad


@pytest.mark.parametrize("value", [-1, 2.5, True, "3"])
def test_invalid_budget_is_rejected(value):
    with pytest.raises(ValueError, match="nonnegative"):
        compile(Id(Q()), clean_workspace=value)


def test_written_selector_foreign_gate_and_spectator():
    c = Circuit(6).add_phase(0.13)
    for _ in range(2):
        for i in (0, 1, 3, 5, 6):
            c.add_qcontrolbox(QControlBox(Op.create(OpType.X), 3, i), [2, 0, 1, 3])
        c.CX(3, 2)
        c.H(2).S(5)
    source = Compiled(c, WirePerm(range(6)), global_phase=c.phase)
    out = synthesize(source, 4)
    assert out.work_qubits
    np.testing.assert_allclose(clean_columns(out), clean_columns(source), rtol=0, atol=1e-10)


@pytest.mark.parametrize("materialize", [False, True])
def test_work_is_never_a_continuation_port(materialize):
    data = Ten(tags(8), Q())
    phi = Arrow(data, data)
    # The continuation applies the selector to a later-supplied answer.
    provider = Lam("h", phi, data, Seq(Apply(Var("h", phi), Var("x", data)), select()))
    consume = Apply(Var("k", phi), Seq(Var("p", data), H(3, data)))
    capture = Capture(data, data, data, provider)
    f = Lam("x", data, data, LetPair("p", "k", data, phi, capture, consume))
    term = Apply(f, Id(data))
    result, receipts = compile_with_artifacts(term, clean_workspace=2, materialize=materialize)
    assert result.work_qubits and result.perm.n == 4
    assert len(receipts) > 1
    for cut in receipts:
        assert cut.input_frame.n_qubits <= 4 and cut.output_frame.n_qubits <= 4
    direct = compile(Seq(H(3, data), select()), materialize=materialize)
    np.testing.assert_allclose(clean_columns(result), clean_columns(direct), atol=1e-10)


def test_different_branches_share_only_the_clean_suffix():
    # Control bits are also targets in adjacent regions. Exercise signed
    # controls, mixed local phases and the relative phase of a superposition.
    rng = np.random.default_rng(11)
    for n in (4, 5, 6):
        raw = Circuit(n)
        for _ in range(3):
            bits = list(map(int, rng.permutation(n)))
            for _ in range(8):
                tag = int(rng.integers(8))
                targets = list(map(int, rng.permutation(bits[3:])))
                raw.add_qcontrolbox(QControlBox(Op.create(OpType.X), 3, tag), bits[:3] + targets[:1])
            raw.H(bits[0]).S(bits[-1])
        base = Compiled(raw, WirePerm(range(n)))
        for budget in (0, 1, 2):
            actual = synthesize(base, budget)
            assert len(actual.work_qubits) <= budget
            np.testing.assert_allclose(clean_columns(actual), clean_columns(base), atol=1e-10)


def test_unrelated_swap_table_narrows_and_shares_prefixes():
    # Three address bits choose one of three transpositions on data.
    # Spell out the controlled XORs to exercise the physical recognizer.
    raw = Circuit(6)
    for word in range(8):
        x, y = 3 + word % 3, 3 + (word + 1) % 3
        for a, b in ((x, y), (y, x), (x, y)):
            op = QControlBox(Op.create(OpType.X), 4, 2 * word + 1)
            raw.add_qcontrolbox(op, [0, 1, 2, a, b])
    source = Compiled(raw, WirePerm(range(6)))
    expected = clean_columns(source)
    for budget, ceiling in ((0, 304), (1, 144), (2, 112)):
        out = synthesize(source, budget)
        assert len(out.work_qubits) <= budget
        np.testing.assert_allclose(clean_columns(out), expected, atol=1e-10, rtol=0)
        # Measure the emitted circuit independently of local cost selection.
        native = out.circuit.copy()
        DecomposeBoxes().apply(native)
        AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(native)
        assert native.n_gates_of_type(OpType.CX) <= ceiling


@pytest.mark.parametrize("budget", [0, 1])
def test_full_suffix_route_and_partial_prefix_restore_every_column(budget):
    # One prefix exposes a choice of two nonadjacent lines. An unrelated
    # swap moves the controls mid-region. All unused words must act as before.
    raw = Circuit(7)
    swap = Op.create(OpType.SWAP)
    raw.add_qcontrolbox(QControlBox(swap, 3, 0), [2, 1, 0, 3, 4])
    raw.SWAP(0, 6)
    raw.add_qcontrolbox(QControlBox(swap, 3, 1), [2, 1, 6, 5, 3])
    raw.X(2)
    raw.add_qcontrolbox(QControlBox(swap, 3, 2), [2, 1, 6, 3, 4])
    raw.X(2)
    raw.add_phase(.25)
    base = Compiled(raw, WirePerm(range(7)))
    out = synthesize(base, budget)
    assert out is not base
    assert len(out.work_qubits) <= budget
    np.testing.assert_allclose(clean_columns(out), clean_columns(base), atol=1e-10)
    rebased = out.circuit.copy()
    DecomposeBoxes().apply(rebased)
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(rebased)
    # A pair of suffix swaps, one two-control and one three-control
    # central swap, and the original wire exchange.
    assert rebased.n_gates_of_type(OpType.CX) <= (73 if budget == 0 else 55)


def test_exchange_costing_preserves_mutating_controls_and_foreign_gates():
    rng = np.random.default_rng(1093)
    swap = Op.create(OpType.SWAP)
    for _ in range(15):
        c = Circuit(6)
        for j in range(8):
            a, b, x, y, z, _ = map(int, rng.permutation(6))
            c.add_qcontrolbox(QControlBox(swap, 2, int(rng.integers(4))), [a, b, x, y])
            if j == 3:
                c.H(x).S(y)
            elif j % 2:
                c.X(z)
            else:
                c.SWAP(a, x)
        ref = Compiled(c, WirePerm(range(6)))
        trial = synthesize(ref, 1)
        np.testing.assert_allclose(clean_columns(trial), clean_columns(ref), atol=1e-10)


def test_repeated_addresses_and_sparse_fallback():
    from compile.exchange_blocks import alternatives

    # One destination appears under different words. They cannot be
    # treated as distinct leaves of a suffix tree.
    swap = Op.create(OpType.SWAP)
    raw = Circuit(5)
    for word, target in enumerate((3, 4, 4, 3)):
        raw.add_qcontrolbox(QControlBox(swap, 2, word), [0, 1, 2, target])
    base = Compiled(raw, WirePerm(range(5)))
    for budget in (0, 1):
        lowered = synthesize(base, budget)
        np.testing.assert_allclose(clean_columns(lowered), clean_columns(base), atol=1e-10)

    # One exact control word of high arity must not allocate its truth table.
    sparse = [(tuple((q, True) for q in range(60)), (60, 61))]
    assert list(alternatives(sparse)) == [sparse]
