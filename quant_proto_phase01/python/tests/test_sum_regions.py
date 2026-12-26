"""A first-order sum may be transformed while sibling functions stay live."""
import itertools
import numpy as np
import pytest
from scipy.linalg import block_diag

from compile.to_pytket import compile as lower
from lang.terms import (Apply, AssocPlusL, ExpInvolution, GlobalPhase, H, Id,
                        Lam, LetPair, Pair, PhasedPlusMap, PlusMap, Seq,
                        TwistPlus, Var, X, Z)
from lang.types import Arrow, Plus, Q, Ten
from typing_.check import type_of

q = Q()
qq = Plus(q, q)
op = Arrow(q, q)
cell = Ten(op, q)
x = np.eye(2)[::-1]
z = np.diag([1, -1])
h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def arm(name, dom, cod, body):
    return Apply(Lam(name, dom, cod, body), Id(dom))


def hold(gate):
    f = Lam("u", q, q, Seq(Var("u", q), gate(0, q)))
    return arm("x", q, cell, Pair(f, Var("x", q)))


def run():
    return arm("p", cell, q, LetPair("f", "x", op, q, Var("p", cell),
                                    Apply(Var("f", op), Var("x", q))))


def rotation(theta):
    return np.cos(theta) * np.eye(2) + 1j * np.sin(theta) * x


@pytest.fixture(params=list(itertools.product([False, True], repeat=2)))
def compile_sealed(request):
    rewrite, materialize = request.param
    def build(term):
        dom, cod = type_of(term)
        closed = Lam("arg", dom, cod, Seq(Var("arg", dom), term))
        return lower(closed, rewrite=rewrite, materialize=materialize).logical_unitary()
    return build


def check_closed(mat, expected):
    # Three carrier bits in and three out. Check idle wires and phase too.
    cols = mat[:, np.arange(len(expected)) * 8]
    np.testing.assert_allclose(cols[:len(expected)], expected, atol=1e-10)
    np.testing.assert_allclose(cols[len(expected):], 0., atol=1e-10)


def test_overlapping_ground_sums_with_live_function_siblings(compile_sealed):
    # Reuse the very same action at {0,1} then {1,2}. Each has a dormant
    # sibling holding a different closure. The second action must see the
    # first one's outputs, not the incoming label.
    mix = ExpInvolution(.37, TwistPlus(q, q), qq)
    term = Seq(PlusMap(qq, q, Id(qq), hold(H)),
               PlusMap(qq, cell, mix, Id(cell)),
               PlusMap(qq, cell, Id(qq), run()),
               AssocPlusL(q, q, q),
               PlusMap(q, qq, hold(X), Id(qq)),
               PlusMap(cell, qq, Id(cell), mix),
               PlusMap(cell, qq, run(), Id(qq)))
    m = np.kron(rotation(.37), np.eye(2))
    check_closed(compile_sealed(term), block_diag(x, m) @ block_diag(m, h))


def test_compound_action_and_relative_scalar(compile_sealed):
    # A phase on the whole local ground block is relative to its sibling.
    local = Seq(GlobalPhase(.27, qq), PhasedPlusMap(.41, q, q, X(0, q), Z(0, q)),
                ExpInvolution(-.19, TwistPlus(q, q), qq))
    term = Seq(PlusMap(q, qq, hold(H), Id(qq)),
               PlusMap(cell, qq, Id(cell), local),
               PlusMap(cell, qq, run(), Id(qq)))
    m = np.kron(rotation(-.19), np.eye(2))
    m = np.exp(.27j) * m @ block_diag(np.exp(.41j) * x, z)
    check_closed(compile_sealed(term), block_diag(h, m))


def test_non_power_of_two_local_sum_leaves_live_fourth_code(compile_sealed):
    three = Plus(qq, q)
    flip = PlusMap(qq, q, TwistPlus(q, q), Id(q))
    term = Seq(PlusMap(three, q, Id(three), hold(Z)),
               PlusMap(three, cell, ExpInvolution(.31, flip, three), Id(cell)),
               PlusMap(three, cell, Id(three), run()))
    check_closed(compile_sealed(term), block_diag(
        np.kron(rotation(.31), np.eye(2)), np.exp(.31j) * np.eye(2), z))


def test_align_open_questions_before_interference(compile_sealed):
    pair = Ten(op, op)
    dom = Ten(q, pair)
    def call(f, g):
        return arm("p", dom, q, LetPair("x", "fs", q, pair, Var("p", dom),
                   LetPair("f", "g", op, op, Var("fs", pair),
                           Apply(Var(g, op), Apply(Var(f, op), Var("x", q))))))
    term = Seq(PlusMap(dom, dom, call("f", "g"), call("g", "f")),
               ExpInvolution(.22, TwistPlus(q, q), qq),
               PlusMap(q, q, X(0, q), Z(0, q)))
    mat = compile_sealed(term)
    # [tag, x, f?, f!, g?, g!, tag', y]. Full question/answer contract.
    cols = np.array([128*a + 64*b + 16*c + 4*d
                     for a,b,c,d in itertools.product([0,1], repeat=4)])
    expected = np.zeros((256, 16), complex)
    for i, (a, t, f, g) in enumerate(itertools.product([0,1], repeat=4)):
        y, u, v = (g, t, f) if a == 0 else (f, g, t)
        expected[32*u + 8*v + (1-y), i] = rotation(.22)[0, a]
        expected[32*u + 8*v + 2 + y, i] = (-1)**y * rotation(.22)[1, a]
    np.testing.assert_allclose(mat[:, cols], expected, atol=1e-10)


def test_no_higher_order_rotation():
    with pytest.raises(ValueError, match="first-order"):
        ExpInvolution(.3, TwistPlus(op, op), Plus(op, op))


def test_shared_action_at_two_distinct_addresses(compile_sealed):
    # The same mixer object occurs in both halves and twice in sequence.
    mix = ExpInvolution(.11, TwistPlus(q, q), qq)
    term = Seq(PlusMap(qq, qq, Id(qq), PlusMap(q, q, hold(H), hold(X))),
               PlusMap(qq, Plus(cell, cell), Id(qq), PlusMap(cell, cell, run(), run())),
               PlusMap(qq, qq, mix, mix), PlusMap(qq, qq, mix, Id(qq)))
    check_closed(compile_sealed(term),
                 block_diag(np.kron(rotation(.22), np.eye(2)),
                            np.kron(rotation(.11), np.eye(2)) @ block_diag(h, x)))


def test_qbool_has_no_payload(compile_sealed):
    from lang.types import Unit
    u = Unit()
    bit = Plus(u, u)
    mix = ExpInvolution(.23, TwistPlus(u, u), bit)
    term = Seq(PlusMap(bit, q, Id(bit), hold(H)),
               PlusMap(bit, cell, mix, Id(cell)), PlusMap(bit, cell, Id(bit), run()))
    codes = [0, 2, 4, 5]
    cols = compile_sealed(term)[:, np.array(codes) * 8]
    expected = np.zeros_like(cols)
    expected[codes, :] = block_diag(rotation(.23), h)
    np.testing.assert_allclose(cols, expected, atol=1e-10)


def test_no_inverse_of_a_higher_order_distributor():
    from lang.terms import Inverse, DistL
    from typing_.check import TypeCheckError
    with pytest.raises(TypeCheckError, match="first-order"):
        lower(Inverse(DistL(q, q, op)))


@pytest.mark.parametrize("rw,materialize", itertools.product([False, True], repeat=2))
def test_in_place_relabelling_is_independent_of_seq_association(rw, materialize):
    a = PlusMap(q, q, hold(H), hold(X))
    b = PlusMap(cell, cell, run(), run())
    mix = ExpInvolution(.35, TwistPlus(q, q), qq)
    twist = TwistPlus(q, q)
    expected = np.kron(x @ rotation(.35), np.eye(2)) @ block_diag(h, x)
    for t in (Seq(a, b, mix, twist), Seq(Seq(a, b, mix), twist)):
        c = lower(t, rewrite=rw, materialize=materialize)
        np.testing.assert_allclose(c.logical_unitary(), expected, atol=1e-10)


def test_independent_words_can_share_a_subterm():
    from lang.terms import TenTerm
    shared = Seq(PlusMap(q, q, hold(H), hold(X)), PlusMap(cell, cell, run(), run()),
                 ExpInvolution(.35, TwistPlus(q, q), qq))
    flipped = Seq(shared, TwistPlus(q, q))
    plain = np.kron(rotation(.35), np.eye(2)) @ block_diag(h, x)
    changed = np.kron(x, np.eye(2)) @ plain
    for left, right, expected in ((shared, flipped, np.kron(plain, changed)),
                                  (flipped, shared, np.kron(changed, plain)),
                                  (flipped, flipped, np.kron(changed, changed))):
        c = lower(TenTerm(left, right), rewrite=True, materialize=False)
        np.testing.assert_allclose(c.logical_unitary(), expected, atol=1e-10)


def test_public_sum_of_a_ground_pair_and_an_open_function(compile_sealed):
    # No supplied gates. The third label exposes both directions of a
    # function, alongside the two labels which can interfere.
    t = Apply(Var("f", op), Seq(Var("x", q), H(0, q)))
    transform = arm("f", op, op, Lam("x", q, q, Seq(t, Z(0, q))))
    mix = ExpInvolution(.461, TwistPlus(q, q), qq)
    mat = compile_sealed(PlusMap(qq, op, mix, transform))
    # [tag:2, payload:2 | tag':2, payload':2]. For label 2 the question
    # enters on the right and leaves on the left.
    bits = list(itertools.product([0, 1], repeat=2))
    inputs = [0, 32, 64, 96] + [128 + 2*i + 16*j for i, j in bits]
    outputs = [0, 2, 4, 6] + [8 + 32*i + j for i, j in bits]
    expected = np.zeros((256, 8), complex)
    expected[outputs, :] = block_diag(np.kron(rotation(.461), np.eye(2)), np.kron(h, z))
    np.testing.assert_allclose(mat[:, inputs], expected, atol=1e-10)
