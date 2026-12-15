import pytest

from compile.code_layout import OrderedCodes, TaggedCodes, code_count
from compile.align import make_cut_transport
from compile.frames import apply_wire_perm, canonical_frame, tensor_frame
from compile.to_pytket import compile_with_artifacts
from lang.terms import H, Lam, LetPair, Pair, Seq, Var
from lang.types import Plus, Q, Ten, Unit


def qubit_word(n):
    ty = Q()
    for _ in range(n - 1):
        ty = Ten(Q(), ty)
    return ty


def forbid_expanding_large_layouts(monkeypatch):
    def checked_iter(cls):
        ordinary_iter = cls.__iter__

        def guarded(layout):
            assert code_count(layout) <= 256, "the compiler expanded a structural code layout"
            return ordinary_iter(layout)

        monkeypatch.setattr(cls, "__iter__", guarded)

    for cls in (OrderedCodes, TaggedCodes):
        checked_iter(cls)


def swap_first(n):
    q = Q()
    word, tail, rest = (qubit_word(k) for k in (n, n - 1, n - 2))
    answer = Pair(Var("b", q), Pair(Var("a", q), Var("rest", rest)))
    split_tail = LetPair("b", "rest", q, rest, Var("tail", tail), answer)
    return Lam("s", word, word, LetPair("a", "tail", q, tail, Var("s", word), split_tail))


@pytest.mark.parametrize("n", [12, 16, 20, 32])
@pytest.mark.parametrize("materialize", [False, True])
def test_large_closing_carrier_uses_its_ordered_layout(monkeypatch, n, materialize):
    forbid_expanding_large_layouts(monkeypatch)
    compiled, artifacts = compile_with_artifacts(swap_first(n), materialize=materialize)
    raw_order = list(range(n, 2 * n)) + [1, 0] + list(range(2, n))

    assert compiled.circuit.n_qubits == 2 * n
    if materialize:
        assert list(compiled.perm.new_to_old) == list(range(2 * n))
        assert len(compiled.circuit.get_commands()) == n + 1
        order = list(range(2 * n))
    else:
        assert list(compiled.perm.new_to_old) == raw_order
        assert compiled.circuit.n_gates == 0
        order = raw_order

    frame = compiled.output_frame
    assert frame.dim == 1 << (2 * n)
    assert compiled.selected_boundary.egress.codes == frame.codes
    for label in (0, 1, (1 << (n - 1)) | 2, (1 << (2 * n)) - 1):
        expected = sum(((label >> (2 * n - 1 - dst)) & 1) << (2 * n - 1 - src)
                       for dst, src in enumerate(order))
        assert frame.encode(label) == expected
        assert frame.decode(expected) == label
    root_face = next(artifact.egress_face for artifact in artifacts if artifact.occurrence == 0)
    assert root_face is not None
    assert root_face.n_labels == frame.dim


def test_compact_padded_sum_keeps_tag_and_payload_order(monkeypatch):
    forbid_expanding_large_layouts(monkeypatch)
    word = qubit_word(16)
    # The Unit arm holds its entire payload slot at zero. The larger arm
    # occupies the same slot after the tag, with every payload word legal.
    union = canonical_frame(Plus(Unit(), word))
    assert union.validate_expr()
    assert union.dim == 1 + (1 << 16)
    assert union.encode(0) == 0
    assert union.encode(1) == 1 << 16
    assert union.decode((1 << 16) | 7) == 8
    assert union.decode(7) is None

    labels = canonical_frame(Plus(Plus(Unit(), Unit()), Unit()))
    product = tensor_frame(labels, union)
    assert product.dim == 3 * union.dim
    label = 2 * union.dim + 8
    assert product.encode(label) == (2 << 17) | (1 << 16) | 7
    assert product.decode(product.encode(label)) == label


def test_wide_sequence_has_exact_gate_and_uses_identity_transport(monkeypatch):
    forbid_expanding_large_layouts(monkeypatch)
    word = qubit_word(32)
    program = Lam("x", word, word, Seq(Var("x", word), Seq(H(0, word), H(31, word))))
    compiled, _ = compile_with_artifacts(program)
    assert compiled.circuit.n_qubits == 64
    assert [cmd.qubits[0].index[0] for cmd in compiled.circuit.get_commands()] == [0, 31]


def test_ordered_cut_transport_uses_wire_permutation_on_full_layouts(monkeypatch):
    forbid_expanding_large_layouts(monkeypatch)
    frame = canonical_frame(qubit_word(32))
    rotate = (1, 2, 0, *range(3, 32))
    moved = apply_wire_perm(frame, rotate)
    cut = make_cut_transport(frame, moved, tuple(range(32)), 32)
    assert cut.wire_permutation == rotate
    assert cut.forward[1 << 31] == 1 << 29
    assert cut.apply(1 << 31) == 1 << 29
    assert cut.inverse[1 << 29] == 1 << 31
