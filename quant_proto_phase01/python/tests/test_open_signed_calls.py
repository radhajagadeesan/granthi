"""Open application must connect questions at the declared ports.

The oracle is the data flow of the source term. No compiler port tables,
frames, previously compiled circuits or optimiser decisions determine it.
"""
from itertools import permutations, product

import numpy as np
import pytest
from pytket.circuit import OpType

from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import (Apply, AssocTenR, H, Lam, LetPair,
                        Pair, S, Seq, TwistTen, Var, X, Z)
from lang.types import Q, Arrow, Ten, width


Q1 = Q()
L = Arrow(Q1, Q1)
K = Arrow(L, L)
MODES = tuple(product((False, True), repeat=2))


def triple(order, body, result=Q1, left=False):
    a, b, c = order
    x, y, z = a.ty, b.ty, c.ty
    if left:
        dom = Ten(Ten(x, y), z)
        expr = LetPair("p", c.name, dom.left, z, Var("w", dom),
                       LetPair(a.name, b.name, x, y, Var("p", dom.left), body))
    else:
        dom = Ten(x, Ten(y, z))
        expr = LetPair(a.name, "p", x, dom.right, Var("w", dom),
                       LetPair(b.name, c.name, y, z, Var("p", dom.right), body))
    return Lam("w", dom, result, expr)


def wiring(c):
    """Read every output origin, including physical swaps at fixed pins."""
    lines = list(range(c.circuit.n_qubits))
    assert not c.work_qubits and float(c.circuit.phase) % 2 == 0
    for cmd in c.circuit:
        assert cmd.op.type == OpType.SWAP
        a, b = (q.index[0] for q in cmd.qubits)
        lines[a], lines[b] = lines[b], lines[a]
    return [lines[i] for i in c.physical_perm.new_to_old]


def block(c, inputs, outputs):
    """Test every live column with neutral slots initialized and returned to zero."""
    n = c.circuit.n_qubits
    def words(indices):
        return [sum(v << (n-1-j) for j, v in zip(indices, bits))
                for bits in product((0, 1), repeat=len(indices))]
    u = c.logical_unitary()[:, words(inputs)]
    rows = words(outputs)
    np.testing.assert_allclose(np.delete(u, rows, axis=0), 0, atol=1e-12)
    return u[rows]


@pytest.mark.parametrize("rewrite,fixed", MODES)
def test_composition_in_every_bank_order(rewrite, fixed):
    x, f, g = Var("x", Q1), Var("f", L), Var("g", L)
    for order in permutations((x, f, g)):
        pos, at = {}, 0
        for v in order:
            pos[v.name] = at
            at += width(v.ty)
        for left in (False, True):
            t = triple(order, Apply(g, Apply(f, x)), left=left)
            kw = dict(rewrite=rewrite, materialize=fixed)
            r = compile(t, **kw)
            recorded, arts = compile_with_artifacts(t, **kw)
            assert len(arts) >= 3
            # x -> f?, f! -> g?, g! -> result. Every connected input
            # also receives the idle line displaced by its destination.
            expected = list(range(6))
            for a, b in ((pos["x"], pos["f"]), (pos["f"]+1, pos["g"]),
                         (pos["g"]+1, 5)):
                expected[a], expected[b] = b, a
            assert wiring(r) == wiring(recorded) == expected


@pytest.mark.parametrize("rewrite,fixed", MODES)
def test_open_circuit_plugs_like_direct_application(rewrite, fixed):
    # Interleave H and S with the calls to test order, phase and placement.
    x, f, g = Var("x", Q1), Var("f", L), Var("g", L)
    body = Apply(g, Seq(Apply(f, Seq(x, H(0, Q1))), S(0, Q1)))
    t = triple((x, f, g), body)
    kw = dict(rewrite=rewrite, materialize=fixed)
    open_op = block(compile(t, **kw), [0, 2, 4], [1, 3, 5])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    s = np.diag([1, 1j])
    np.testing.assert_allclose(open_op, np.kron(np.kron(h, s), np.eye(2)), atol=1e-12)
    def gate(op):
        return Lam("z", Q1, Q1, Seq(Var("z", Q1), op(0, Q1)))
    supplied = Lam("x", Q1, Q1, Apply(t, Pair(x, Pair(gate(X), gate(Z)))))
    xx, zz = np.eye(2)[::-1], np.diag([1, -1])
    contracted = np.einsum("ijkabc,bi,cj->ka", open_op.reshape((2,)*6), xx, zz)
    expected = zz @ s @ xx @ h
    np.testing.assert_allclose(contracted, expected, atol=1e-12)
    np.testing.assert_allclose(block(compile(supplied, **kw), [0], [1]), expected, atol=1e-12)


@pytest.mark.parametrize("rewrite,fixed", MODES)
def test_higher_order_head_and_result_questions(rewrite, fixed):
    x, f, k = Var("x", Q1), Var("f", L), Var("k", K)
    # [x, f?, f!, k asks f, k takes f!, k takes x, k returns, result].
    t = triple((x, f, k), Apply(Apply(k, f), x))
    r = compile(t, rewrite=rewrite, materialize=fixed)
    assert wiring(r) == [5, 3, 4, 1, 2, 0, 7, 6]


@pytest.mark.parametrize("rewrite,fixed", MODES)
@pytest.mark.parametrize("cell,signs", [(L, "-+"), (K, "+--+"), (Ten(Q1, L), "+-+")])
def test_reordered_function_results_route_questions_backwards(cell, signs, rewrite, fixed):
    # A 3-cycle distinguishes a movement from its inverse. The negative
    # positions of the returned bank are inputs supplied by its consumer.
    a, b, c = (Var(name, cell) for name in "abc")
    dom = Ten(cell, Ten(cell, cell))
    term = triple((a, b, c), Pair(c, Pair(a, b)), dom)
    structural = Lam("w", dom, dom, Seq(Var("w", dom),
        Seq(AssocTenR(cell, cell, cell), TwistTen(Ten(cell, cell), cell))))
    for t in (term, structural):
        lines = wiring(compile(t, rewrite=rewrite, materialize=fixed))
        w = len(signs)
        for j, src in enumerate((2, 0, 1)):
            for bit, sign in enumerate(signs):
                arg, res = w*src + bit, w*(3+j) + bit
                if sign == "-":
                    arg, res = res, arg
                assert lines[res] == arg



@pytest.mark.parametrize("rewrite,fixed", MODES)
def test_open_switch_matches_both_supplied_orders(rewrite, fixed):
    from .test_lam_direct_boundary import _fixture
    from .test_open_composition import origins

    # lambda f g (b, x). case b of 0 -> f (g x) | 1 -> g (f x)
    # [f?, f!, g?, g!, b, x, b', y]. Pin the entire carrier, including
    # the displaced idle slots, and separately test just the live ports.
    t = _fixture("qswitch_abstract_sealed")
    kw = dict(rewrite=rewrite, materialize=fixed)
    r = compile(t, **kw)
    assert origins(r, 0, 4) == [3, 6, 5, 0, 7, 2, 4, 1]
    assert origins(r, 1, 4) == [5, 6, 1, 0, 7, 2, 4, 3]
    op = block(r, [1, 3, 4, 5], [0, 2, 6, 7])
    explicit = compile(t, env={}, **kw)
    np.testing.assert_allclose(explicit.logical_unitary(), r.logical_unitary(), atol=1e-12)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    s = np.diag([1, 1j])
    x, z = np.eye(2)[::-1], np.diag([1, -1])
    for name, f, g in (("xz", x, z), ("hs", h, s)):
        expected = np.zeros((4, 4), complex)
        expected[:2, :2], expected[2:, 2:] = f @ g, g @ f
        plugged = np.einsum("ijpqabcd,ai,bj->pqcd",
                            op.reshape((2,)*8), f, g).reshape(4, 4)
        direct = compile(_fixture(f"qswitch_{name}_hom"), **kw)
        np.testing.assert_allclose(plugged, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(plugged, direct.logical_unitary(), atol=1e-12, rtol=0)


@pytest.mark.parametrize("rewrite,fixed", MODES)
@pytest.mark.parametrize("name,ctrl,start", [("qswitch_eta_sealed", 10, 0),
                                            ("qswitch_eta_endoQ", 0, 1)])
def test_switch_between_transformers(name, ctrl, start, rewrite, fixed):
    from .test_lam_direct_boundary import _fixture
    from .test_open_composition import origins

    # f, g : (Q -> Q) -> (Q -> Q). Feed k to the first transformer,
    # its result to the second, and x to the resulting function.
    # An L port has one question travelling back and one forward answer.
    r = compile(_fixture(name), rewrite=rewrite, materialize=fixed)
    assert r.circuit.n_qubits == 14 and not r.work_qubits
    f, g, k = start, start + 4, start + 8
    for bit, (first, second) in enumerate(((f, g), (g, f))):
        wires = origins(r, bit, ctrl)
        for source, sink in ((k, first), (first + 2, second)):
            assert wires[source] == sink
            assert wires[sink + 1] == source + 1
        assert wires[second + 2] == 11
        assert wires[12:14] == [ctrl, second + 3]


@pytest.mark.parametrize("calls", (2, 3, 4))
def test_curried_composition(calls):
    # compose_n from nested_apply_e2e. Applied inside-out.
    value = Var("x", Q1)
    for i in reversed(range(calls)):
        value = Apply(Var(f"f{i}", L), value)
    t = Lam("x", Q1, Q1, value)
    for i in reversed(range(calls)):
        t = Lam(f"f{i}", L, Arrow(t.dom, t.cod), t)
    expected = list(range(2 * calls + 2))
    expected[1], expected[-1] = expected[-1], 1
    for i in range(calls):
        question = 2 * i
        operand = question + 3 if i + 1 < calls else 2 * calls
        expected[question], expected[operand] = operand, question
    assert wiring(compile(t)) == expected


@pytest.mark.parametrize("rewrite,fixed", MODES)
def test_returned_closure_reads_its_own_question(rewrite, fixed):
    # No function input. The consumer supplies the question in the
    # returned pair; it cannot be taken from the spare beside x.
    x, t = Var("x", Q1), Var("t", Q1)
    phase = Lam("t", Q1, Q1, Seq(t, S(0, Q1)))
    pair = Lam("x", Q1, Ten(Q1, L), Pair(x, phase))
    result = compile(pair, rewrite=rewrite, materialize=fixed)
    assert result.circuit.n_qubits == 4
    np.testing.assert_allclose(block(result, [0, 2], [1, 3]),
                               np.diag([1, 1j, 1, 1j]), atol=1e-12, rtol=0)
