"""Ordering and selector lifetime on both faces of a captured function."""
import itertools

import numpy as np
import pytest

from backends.materialize import apply_swaps, swaps_for_perm
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import Apply, Capture, DistR, H, Id, Lam, LetPair, Pair, PlusMap, Seq, S, UndistL, Var, X, Z
from lang.types import Arrow, Plus, Q, Ten, Unit
from typing_.check import type_of

I, Q1 = Unit(), Q()
B = Plus(I, I)
F = Arrow(Q1, Q1)
PAIR = Ten(F, F)
USE = Arrow(PAIR, F)
K = Arrow(B, USE)
RET = Ten(B, Q1)
RESUME = Arrow(USE, RET)
STATE = Ten(B, RET)


def _case(selector, arg, ty, ret, branches):
    arm = Ten(ty, I)
    def branch(body):
        return LetPair("arg", "tag", ty, I, Id(arm), Pair(Var("tag", I), body))
    pipe = Seq(DistR(ty, I, I),
               Seq(PlusMap(arm, arm, *(branch(b) for b in branches)), UndistL(I, I, ret)))
    ty_in = Ten(ty, B)
    return Apply(Lam("v", ty_in, Ten(B, ret), Seq(Var("v", ty_in), pipe)), Pair(arg, selector))


def _gate(g):
    return Lam("w", Q1, Q1, Seq(Var("w", Q1), g(0, Q1)))


def _order(reverse):
    f, g = Var("f", F), Var("g", F)
    if reverse:
        f, g = g, f
    action = Apply(g, Apply(f, Var("x", Q1)))
    return Lam("fs", PAIR, F, Lam("x", Q1, Q1, LetPair("f", "g", F, F, Var("fs", PAIR), action)))


def _program(change, eta=False):
    # The first decision supplies the operations. Only the caller
    # knows in which order they run. A later H changes the first tag.
    ctx = Ten(K, RET)
    def gate(g):
        if not eta:
            return _gate(g)
        # An equivalent spelling, closed only after looking through the
        # runtime environment of the inner lambda.
        use = Lam("t", Q1, Q1, Apply(Var("op", F), Var("t", Q1)))
        return Apply(Lam("op", F, F, use), _gate(g))

    def give(f, g):
        send = Apply(Var("callback", K), Var("p", B))
        pair = Pair(gate(f), gate(g))
        result = Apply(Apply(send, pair), Var("y", Q1))
        return LetPair("callback", "py", K, RET, Var("arg", ctx),
                       LetPair("p", "y", B, Q1, Var("py", RET), result))
    supply = _case(Var("b", B), Pair(Var("k", K), Pair(Var("a", B), Var("x", Q1))),
                   ctx, Q1, [give(X, Z), give(H, S)])
    if change:
        supply = Seq(supply, H(0, RET))
    cut = Capture(B, USE, RET, Lam("k", K, RET, supply))
    finish = _case(Var("row", B), Var("h", RESUME), RESUME, RET,
                   [Apply(Var("arg", RESUME), _order(i)) for i in (False, True)])
    return LetPair("a", "bx", B, RET, Id(STATE),
                   LetPair("b", "x", B, Q1, Var("bx", RET),
                           LetPair("row", "h", B, RESUME, cut, finish)))


@pytest.mark.parametrize("rewrite,materialize,change,eta", itertools.product((False, True), repeat=4))
def test_caller_decides_order_and_supplier_decides_values(rewrite, materialize, change, eta):
    term = _program(change, eta)
    assert type_of(term) == (STATE, STATE)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    gates = [(np.eye(2)[::-1], np.diag([1, -1])), (h, np.diag([1, 1j]))]
    expected = np.zeros((8, 8), complex)
    for i, (f, g) in enumerate(gates * 2):
        expected[2*i:2*i+2, 2*i:2*i+2] = g @ f if i < 2 else f @ g
    if change:
        expected = np.kron(np.eye(2), np.kron(h, np.eye(2))) @ expected
    opts = dict(materialize=materialize, rewrite=rewrite)
    plain = compile(term, **opts)
    recorded, _ = compile_with_artifacts(term, **opts)
    for result in (plain, recorded):
        assert not result.work_qubits
        circuit = result.circuit.copy()
        apply_swaps(circuit, swaps_for_perm(result.physical_perm))
        np.testing.assert_allclose(circuit.get_unitary(), expected, rtol=0, atol=1e-12)


def _three_calls(orders):
    """The caller may use three supplied operations in any two orders."""
    bank = Ten(PAIR, F)
    use = Arrow(bank, F)
    k = Arrow(B, use)
    resume = Arrow(use, RET)
    ctx = Ten(k, RET)

    def give(ops):
        first, second, third = map(_gate, ops)
        call = Apply(Var("callback", k), Var("p", B))
        actions = Pair(Pair(first, second), third)
        body = Apply(Apply(call, actions), Var("y", Q1))
        return LetPair("callback", "py", k, RET, Var("arg", ctx),
                       LetPair("p", "y", B, Q1, Var("py", RET), body))

    def consume(order):
        value = Var("t", Q1)
        for i in order:
            value = Apply(Var(f"f{i}", F), value)
        run = LetPair("fg", "f2", PAIR, F, Var("ops", bank),
                      LetPair("f0", "f1", F, F, Var("fg", PAIR), value))
        return Apply(Var("arg", resume), Lam("ops", bank, F, Lam("t", Q1, Q1, run)))

    source = _case(Var("b", B), Pair(Var("k", k), Pair(Var("a", B), Var("x", Q1))),
                   ctx, Q1, [give([H, S, X]), give([Z, H, S])])
    cap = Capture(B, use, RET, Lam("k", k, RET, Seq(source, H(0, RET))))
    finish = _case(Var("row", B), Var("h", resume), resume, RET, list(map(consume, orders)))
    return LetPair("a", "bx", B, RET, Id(STATE),
                   LetPair("b", "x", B, Q1, Var("bx", RET),
                           LetPair("row", "h", B, resume, cap, finish)))


def test_every_pair_of_three_call_orders():
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    phase = np.diag([1, 1j])
    choices = ((h, phase, np.eye(2)[::-1]), (np.diag([1, -1]), h, phase))
    for orders in itertools.product(itertools.permutations(range(3)), repeat=2):
        expected = np.zeros((8, 8), complex)
        for i, (order, ops) in enumerate(itertools.product(orders, choices)):
            a, b, c = order
            expected[2*i:2*i+2, 2*i:2*i+2] = ops[c] @ ops[b] @ ops[a]
        expected = np.kron(np.eye(2), np.kron(h, np.eye(2))) @ expected
        result = compile(_three_calls(orders), materialize=True, rewrite=True)
        np.testing.assert_allclose(result.circuit.get_unitary(), expected, rtol=0, atol=1e-12,
                                   err_msg=str(orders))


def _positive_program(change, gate_sets, orders=((0, 1, 2), (1, 0, 2))):
    """The body asks first for a pair. The same two operations arrive
    later as the argument of a continuation, possibly under another case."""
    bank = Ten(PAIR, F) if len(gate_sets[0]) == 3 else PAIR
    hole = Arrow(B, bank)
    resume = Arrow(bank, RET)
    ctx = Ten(hole, RET)
    def use(reverse):
        fs = Apply(Var("request", hole), Var("sel", B))
        if bank == PAIR:
            body = Apply(Apply(_order(reverse), fs), Var("target", Q1))
        else:
            run = Var("target", Q1)
            for i in orders[int(reverse)]:
                run = Apply(Var(f"f{i}", F), run)
            body = LetPair("pair", "f2", PAIR, F, fs,
                           LetPair("f0", "f1", F, F, Var("pair", PAIR), run))
        return LetPair("request", "rest", hole, RET, Var("arg", ctx),
                       LetPair("sel", "target", B, Q1, Var("rest", RET), body))
    def supply(ops):
        values = Pair(_gate(ops[0]), _gate(ops[1]))
        if bank != PAIR:
            values = Pair(values, _gate(ops[2]))
        return Apply(Var("arg", resume), values)

    client = _case(Var("a", B), Pair(Var("k", hole), Var("bx", RET)),
                   ctx, Q1, [use(False), use(True)])
    cap = Capture(B, bank, RET, Lam("k", hole, RET, client))
    result = _case(Var("b", B), Var("h", resume), resume, RET, list(map(supply, gate_sets)))
    if change:
        result = Seq(result, H(0, STATE))
    return LetPair("a", "bx", B, RET, Id(STATE),
                   LetPair("b", "h", B, resume, cap, result))


@pytest.mark.parametrize("rewrite,materialize,change,triple", itertools.product((False, True), repeat=4))
def test_supply_after_call_respects_both_decisions(rewrite, materialize, change, triple):
    gates = ((X, Z, S), (H, S, X)) if triple else ((X, Z), (H, S))
    term = _positive_program(change, gates)
    assert type_of(term) == (STATE, STATE)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    mats = {X: np.eye(2)[::-1], Z: np.diag([1, -1]), H: h, S: np.diag([1, 1j])}
    expected = np.zeros((8, 8), complex)
    for i, (order, choice) in enumerate(itertools.product((0, 1), repeat=2)):
        f, g, *rest = map(mats.get, gates[choice])
        u = f @ g if order else g @ f
        # The supplier returns its selector first.
        j = 2*choice + order
        expected[2*j:2*j+2, 2*i:2*i+2] = rest[0] @ u if rest else u
    if change:
        expected = np.kron(h, np.eye(4)) @ expected
    opts = dict(materialize=materialize, rewrite=rewrite)
    plain = compile(term, **opts)
    recorded, _ = compile_with_artifacts(term, **opts)
    for result in (plain, recorded):
        assert not result.work_qubits
        circuit = result.circuit.copy()
        apply_swaps(circuit, swaps_for_perm(result.physical_perm))
        np.testing.assert_allclose(circuit.get_unitary(), expected, rtol=0, atol=1e-12)


def test_supply_after_call_all_three_slot_permutations():
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    phase = np.diag([1, 1j])
    gates = ((X, Z, S), (H, S, X))
    choices = ((np.eye(2)[::-1], np.diag([1, -1]), phase), (h, phase, np.eye(2)[::-1]))
    for orders in itertools.product(itertools.permutations(range(3)), repeat=2):
        expected = np.zeros((8, 8), complex)
        for i, (order, choice) in enumerate(itertools.product(orders, range(2))):
            a, b, c = order
            j = 2*choice + i//2
            ops = choices[choice]
            expected[2*j:2*j+2, 2*i:2*i+2] = ops[c] @ ops[b] @ ops[a]
        expected = np.kron(h, np.eye(4)) @ expected
        result = compile(_positive_program(True, gates, orders), materialize=True, rewrite=True)
        np.testing.assert_allclose(result.circuit.get_unitary(), expected, rtol=0, atol=1e-12,
                                   err_msg=str(orders))


def test_late_supplies_never_capture_live_wires_or_original_decisions():
    from compile.cutgraph import Data, Fun, Lowering, PairV
    low = Lowering()
    gate = Fun(closure=(_gate(H), {}), ty=F)
    live = Data([low.fresh()])
    selected = Fun(choice=[(((low.fresh(), 0, 1),), gate)], ty=F)
    assert low._closed_code(gate) is not None
    assert low._closed_code(PairV(gate, live)) is None
    assert low._closed_code(selected, local=True) is not None
    assert low._closed_code(selected) is None
    lam = Lam("x", Q1, RET, Pair(Var("sel", B), Var("x", Q1)))
    assert low._closed_code(Fun(closure=(lam, {"sel": live}))) is None
    assert low._closed_code(Fun(closure=(_gate(H), {}), captured_input=live)) is None
