"""Sparse products at an unchanged tensor cut, with and without spectators."""
from dataclasses import replace

from pytket.circuit import OpType
import pytest

from compile.code_layout import OrderedCodes, code_count
from compile.frames import (
    ChartFactor, ProvenanceError, _par_of, tensor_splice,
)
from compile.to_pytket import compile_with_artifacts
from lang.terms import Apply, H, Id, LetPair, Pair, PositionalLam, Seq, TenTerm, Var
from lang.types import Plus, Q, Ten, Unit


def forbid_expanding_products(monkeypatch):
    original = OrderedCodes.__iter__

    def limited(layout):
        assert code_count(layout) <= 256, "expanded a wide product"
        return original(layout)

    monkeypatch.setattr(OrderedCodes, "__iter__", limited)


@pytest.mark.parametrize("materialize", [True, False])
@pytest.mark.parametrize("beta", [True, False])
def test_sparse_tensor_cut_stays_structural(materialize, beta, monkeypatch):
    forbid_expanding_products(monkeypatch)
    tag, q = Plus(Unit(), Plus(Unit(), Unit())), Q()
    rest = q
    for _ in range(16):
        rest = Ten(q, rest)
    cells = Ten(q, rest)
    word = Ten(tag, cells)
    split = LetPair("a", "b", tag, cells, Id(word), Pair(Var("a", tag), Var("b", cells)))
    if beta:
        term = Apply(PositionalLam("x", word, word, Id(word)), split)
    else:
        term = Seq(Seq(split, TenTerm(Id(tag), TenTerm(H(0, q), Id(rest)))), split)
    result, receipts = compile_with_artifacts(term, materialize=materialize)
    assert receipts and result.circuit.n_qubits == 20
    assert list(result.perm.new_to_old) == list(range(20))
    for frame in (result.input_frame, result.output_frame):
        assert code_count(frame.codes) == 3 << 18
        assert frame.codes[-1] == (3 << 18) - 1
        assert (3 << 18) not in frame.codes
    if beta:
        assert result.circuit.n_gates == 0
    else:
        cmd, = result.circuit.get_commands()
        assert cmd.op.type == OpType.H and cmd.qubits[0].index[0] == 2


def placed(tag_codes, n, spectators):
    tag = ChartFactor("tag", 1, 2, tag_codes, factor_id="a")
    parts, wires = (tag,), ((n - 1, 0),)
    if spectators:
        data = ChartFactor("data", 2, 1, (0, 1), factor_id="x")
        parts += tuple(replace(data, factor_id=str(j)) for j in range(1, n - 1))
        wires += tuple((j,) for j in range(1, n - 1))
    return _par_of(parts, wires, n, "issued", None)


def test_noncontiguous_sparse_port_keeps_all_spectators(monkeypatch):
    forbid_expanding_products(monkeypatch)
    producer = placed((0, 3, 2), 20, False)
    body = placed((0, 3, 2), 20, True)
    i, o = tensor_splice(producer, producer, body, body, Ten(Q(), Q()),
                         ms=(0,), ms_in=(0,))
    for face in (i, o):
        assert face.codes == body.codes
        assert face.route.parts == body.route.parts
        assert face.route.placements == body.route.placements


def test_equal_cardinality_does_not_prove_coverage():
    producer = placed((0, 3, 2), 11, False)
    body = placed((0, 1, 2), 11, True)
    with pytest.raises(ProvenanceError, match="cannot supply"):
        tensor_splice(producer, producer, body, body, Ten(Q(), Q()), ms=(0,), ms_in=(0,))


def test_changed_correspondence_is_still_pulled_back():
    ingress = placed((3, 0, 2), 11, False)
    producer = placed((0, 3, 2), 11, False)
    body = placed((0, 3, 2), 11, True)
    i, o = tensor_splice(ingress, producer, body, body, Ten(Q(), Q()), ms=(0,), ms_in=(0,))
    assert i.codes[0] == 1025
    assert i.codes[1 << 9] == 0
    assert o.codes == body.codes
