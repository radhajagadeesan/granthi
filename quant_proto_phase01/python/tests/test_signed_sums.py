"""Backend sum maps. Check port directions as well as closed applications."""
import itertools

import numpy as np
import pytest
from scipy.linalg import block_diag

from compile.to_pytket import compile as lower
from lang.terms import (
    Apply, AssocTenL, DistL, DistR, H, Id, Lam, LetPair, NPlusMap,
    Pair, PlusMap, S, Seq, TenTerm, TwistTen, Var, X, Z,
)
from lang.types import Arrow, Plus, Q, Ten
from typing_.check import TypeCheckError, type_of

q = Q()
op = Arrow(q, q)
cell = Ten(op, q)
h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
s = np.diag([1, 1j])
z = np.diag([1, -1])
x = np.eye(2)[::-1]


@pytest.fixture(params=list(itertools.product((False, True), repeat=2)))
def compile_ir(request):
    rw, mat = request.param
    return lambda t: lower(t, rewrite=rw, materialize=mat)


def seal(m):
    a, b = type_of(m)
    return Lam("state", a, b, Seq(Var("state", a), m))


def arm(name, dom, cod, body):
    return Apply(Lam(name, dom, cod, body), Id(dom))


def transform(before, after):
    arg = Seq(Var("x", q), before(0, q))
    body = Seq(Apply(Var("f", op), arg), after(0, q))
    return arm("f", op, op, Lam("x", q, q, body))


def supply(gate):
    f = Lam("u", q, q, Seq(Var("u", q), gate(0, q)))
    return arm("x", q, cell, Pair(f, Var("x", q)))


def evaluate():
    return arm("pair", cell, q, LetPair(
        "f", "x", op, q, Var("pair", cell), Apply(Var("f", op), Var("x", q))))


def active(c, inputs, outputs):
    """Restrict only initialized spares and check the absence of leakage."""
    n = c.circuit.n_qubits

    def words(lines):
        return [sum(bit << (n - i - 1) for bit, i in zip(bits, lines))
                for bits in itertools.product((0, 1), repeat=len(lines))]

    mat = c.logical_unitary()[:, words(inputs)]
    out = mat[words(outputs), :]
    np.testing.assert_allclose(out.conj().T @ out, np.eye(len(out)), atol=1e-10)
    return out


def test_question_and_answer_compose_in_opposite_orders(compile_ir):
    a = PlusMap(op, op, transform(H, Z), transform(Z, H))
    b = PlusMap(op, op, transform(S, H), transform(X, S))
    for term, expected in (
        (a, block_diag(np.kron(h, z), np.kron(z, h))),
        (Seq(a, b), block_diag(np.kron(h @ s, h @ z), np.kron(z @ x, s @ h))),
    ):
        # [tag, source question, source answer | tag, target question, target answer]
        m = active(compile_ir(seal(term)), [0, 4, 2], [3, 1, 5])
        np.testing.assert_allclose(m, expected, atol=1e-10)


def test_separate_supplier_map_client_and_composite(compile_ir):
    p = PlusMap(q, q, supply(S), supply(X))
    m = PlusMap(cell, cell, TenTerm(transform(H, Z), Id(q)),
                TenTerm(transform(Z, H), Id(q)))
    k = PlusMap(cell, cell, evaluate(), evaluate())
    # Contract the three independently compiled operators. Questions run
    # from the consumer to the supplier, opposite to the answers.
    a = active(compile_ir(seal(p)), [0, 1, 3], [2, 4, 5]).reshape((2,) * 6)
    b = active(compile_ir(seal(m)), [0, 2, 3, 5], [4, 6, 7, 1]).reshape((2,) * 8)
    c = active(compile_ir(seal(k)), [0, 2, 3], [1, 4, 5]).reshape((2,) * 6)
    separate = np.einsum('iaxtuq,jbyqiaxr,rsvjby->svtu', a, b, c).reshape(4, 4)
    expected = block_diag(z @ s @ h, h @ x @ z)
    np.testing.assert_allclose(separate, expected, atol=1e-10)
    for term in (Seq(p, m, k), Seq(Seq(p, m), k)):
        result = active(compile_ir(seal(term)), [0, 1], [2, 3])
        np.testing.assert_allclose(result, expected, atol=1e-10)
        np.testing.assert_allclose(compile_ir(term).logical_unitary(), expected, atol=1e-10)


def apply_permutation(c, bits):
    """All columns without a 2^14 by 2^14 dense unitary."""
    for cmd in c.circuit.get_commands():
        lines = [q.index[0] for q in cmd.qubits]
        k = sum(bits[i] << j for j, i in enumerate(reversed(lines)))
        col = cmd.op.get_unitary()[:, k]
        out = np.argmax(abs(col))
        assert col[out] == pytest.approx(1)
        for j, i in enumerate(reversed(lines)):
            bits[i] = (out >> j) & 1
    return [bits[i] for i in c.physical_perm.new_to_old]


@pytest.mark.parametrize("structural", [False, True])
def test_three_cycle_of_linear_functions(compile_ir, structural):
    pair = Ten(op, op)
    bank = Ten(op, pair)
    if structural:
        cycle = Seq(TwistTen(op, pair), AssocTenL(op, op, op))  # ((b,c),a) -> (b,(c,a))
    else:
        body = Pair(Var("b", op), Pair(Var("c", op), Var("a", op)))
        cycle = arm("p", bank, bank, LetPair(
            "a", "bc", op, pair, Var("p", bank), LetPair(
                "b", "c", op, op, Var("bc", pair), body)))
    compiled = compile_ir(seal(PlusMap(bank, bank, Id(bank), cycle)))
    assert compiled.circuit.n_qubits == 14
    for tag, a, b, c, u, v, w in itertools.product((0, 1), repeat=7):
        got = apply_permutation(compiled, [tag, 0, a, 0, b, 0, c, 0, u, 0, v, 0, w, 0])
        if tag:
            a, b, c, u, v, w = b, c, a, w, u, v
        assert got == [0, u, 0, v, 0, w, 0, tag, 0, a, 0, b, 0, c]


@pytest.mark.parametrize("ty", [op, Arrow(op, op)])
def test_distribution_inside_either_summand(compile_ir, ty):
    dom = Ten(Plus(q, q), ty)
    d = DistL(q, q, ty)
    for m in (PlusMap(dom, ty, d, Id(ty)), PlusMap(ty, dom, Id(ty), d)):
        c = compile_ir(m)
        expected = np.eye(1 << c.circuit.n_qubits)[:, list(c.logical_output_frame().codes)]
        np.testing.assert_allclose(c.logical_unitary()[:, list(c.input_frame.codes)],
                                   expected, atol=1e-10)


def test_signed_domain_is_not_just_a_width():
    with pytest.raises(TypeCheckError):
        lower(PlusMap(op, op, Id(Ten(q, q)), Id(op)))


@pytest.mark.parametrize("on_right", [True, False])
def test_public_distribution_keeps_negative_ports(compile_ir, on_right):
    term = DistR(op, q, q) if on_right else DistL(q, q, op)
    result = compile_ir(seal(term))
    for tag, arg, answer, question in itertools.product((0, 1), repeat=4):
        if on_right:
            before = [0, answer, tag, arg, 0, question, 0, 0]
            after = [question, 0, 0, 0, tag, 0, answer, arg]
        else:
            before = [tag, arg, 0, answer, 0, 0, question, 0]
            after = [0, 0, question, 0, tag, arg, 0, answer]
        assert apply_permutation(result, before) == after


def test_ragged_tags_recode_signed_ports(compile_ir):
    # L + ((Q + Q) * L) -> L + ((Q * L) + (Q * L)).
    # Paths 0, 10, 11 acquire the flat tags 00, 01, 10.
    term = PlusMap(op, Ten(Plus(q, q), op), Id(op), DistL(q, q, op))
    result = compile_ir(seal(term))
    for answer, question in itertools.product((0, 1), repeat=2):
        before = [0, 0, answer, 0, 0, 0, 0, question, 0, 0]
        after = [0, question, 0, 0, 0, 0, 0, 0, answer, 0]
        assert apply_permutation(result, before) == after
        for tag, val in itertools.product((0, 1), repeat=2):
            before = [1, tag, val, 0, answer, 0, 0, 0, question, 0]
            after = [0, 0, 0, question, 0, tag, 1-tag, val, 0, answer]
            assert apply_permutation(result, before) == after


def test_nary_map_and_nested_map(compile_ir):
    from lang.terms import GlobalPhase
    a, b = transform(H, Z), transform(Z, H)
    c = Seq(transform(S, H), GlobalPhase(np.pi / 2, op))
    nested = PlusMap(Plus(op, op), op, PlusMap(op, op, a, b), c)
    for term in (NPlusMap((op,) * 3, (a, b, c)), nested):
        m = active(compile_ir(seal(term)), [0, 1, 6, 3], [4, 5, 2, 7])
        expected = block_diag(np.kron(h, z), np.kron(z, h), 1j * np.kron(s, h))
        np.testing.assert_allclose(m[:, :12], np.vstack((expected, np.zeros((4, 12)))),
                                   atol=1e-10)


def test_map_into_functions_of_functions(compile_ir):
    # Apply the selected transformer to an open operation. Its question
    # has negative polarity twice, and therefore goes forwards.
    higher = Arrow(op, op)
    arg = Ten(higher, op)
    call = arm("p", arg, op, LetPair(
        "k", "f", higher, op, Var("p", arg), Apply(Var("k", higher), Var("f", op))))
    t = PlusMap(arg, arg, call, call)
    c = compile_ir(seal(t))
    for tag, x0, x1, x2, x3 in itertools.product((0, 1), repeat=5):
        before = [tag, x0, 0, 0, x1, 0, x2, 0, x3, 0]
        after = [0, 0, x2, x3, 0, x0, 0, tag, 0, x1]
        assert apply_permutation(c, before) == after


def test_cannot_launder_a_function_through_equal_width_data():
    plain = Id(Ten(q, q))
    with pytest.raises(TypeCheckError, match="exact domain"):
        lower(PlusMap(op, op, plain, plain))


def test_common_action_does_not_need_tag_controls():
    from compile.to_pytket import compile_with_artifacts
    f = transform(H, Z)
    term = seal(PlusMap(op, op, f, f))
    c, evidence = compile_with_artifacts(term)
    assert len(evidence) == 1
    assert c.circuit.n_gates == 2
    assert all(len(cmd.qubits) == 1 for cmd in c.circuit)
    np.testing.assert_allclose(c.logical_unitary(), lower(term).logical_unitary(), atol=1e-10)


def test_tag_swap_is_applied_after_signed_map(compile_ir):
    from lang.terms import TwistPlus
    f = PlusMap(op, op, transform(H, Z), transform(Z, H))
    m = active(compile_ir(seal(Seq(f, TwistPlus(op, op)))), [0, 4, 2], [3, 1, 5])
    expected = np.kron(x, np.eye(4)) @ block_diag(np.kron(h, z), np.kron(z, h))
    np.testing.assert_allclose(m, expected, atol=1e-10)


def test_sum_argument_to_an_unknown_function(compile_ir):
    ty = Plus(op, op)
    k = Arrow(ty, ty)
    mapped = Seq(Var("s", ty), PlusMap(op, op, Id(op), transform(X, X)))
    term = Lam("k", k, k, Lam("s", ty, ty, Apply(Var("k", k), mapped)))
    result = compile_ir(term)
    # k can return a different label. It must not control the operation
    # on k's argument. All non-routing gates depend on the argument only.
    for cmd in result.circuit:
        if cmd.op.get_name() != "SWAP":
            assert 3 not in [i.index[0] for i in cmd.qubits]
    for i, j, u, v, a, b in itertools.product((0, 1), repeat=6):
        before = [0, u, 0, j, 0, b, i, 0, a, 0, v, 0]
        after = [i, 0, a ^ i, 0, v, 0, 0, u ^ i, 0, j, 0, b]
        assert apply_permutation(result, before) == after


def test_ground_sum_to_an_unknown_function(compile_ir):
    ty, dom = Plus(q, q), Plus(cell, cell)
    k = Arrow(ty, ty)
    mapped = Seq(Var("s", dom), PlusMap(cell, cell, evaluate(), evaluate()))
    term = Lam("k", k, Arrow(dom, ty), Lam("s", dom, ty, Apply(Var("k", k), mapped)))
    result = compile_ir(term)
    for tag, arg, answer, i, j in itertools.product((0, 1), repeat=5):
        before = [0, 0, i, j, tag, 0, answer, arg, 0, 0]
        after = [tag, answer, 0, 0, 0, arg, 0, 0, i, j]
        assert apply_permutation(result, before) == after


def test_equal_width_does_not_authorize_a_change_of_signed_interface():
    plain = Ten(q, q)
    f = PlusMap(op, op, transform(H, Z), transform(Z, H))
    with pytest.raises(TypeCheckError, match="matching interfaces"):
        lower(seal(Seq(Id(Plus(plain, plain)), f)))
