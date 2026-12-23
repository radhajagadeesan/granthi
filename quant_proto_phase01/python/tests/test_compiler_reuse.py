"""Growth and lifetime contracts for immutable analysis and physical layout."""
from itertools import permutations

import pytest
from pytket.circuit import Circuit, OpType
from pytket.passes import AutoRebase

from compile import caseplan, frames
from compile.code_layout import OrderedCodes, wire_codes
from compile.coordinates import locate, remaining
from compile.cutgraph import Data, Lowering, PairV, Projection
from compile.frames import Frame, canonical_frame, semantic_dim
from compile.rewrite_cost import CircuitCost, _fixed_counts
from compile.to_pytket import _internal_width, _normalize
from lang.analysis import analysis_scope, facts, fold_nodes
from lang.terms import Apply, Id, Seq, Var
from lang.types import Arrow, Plus, Q, Ten, Unit, has_arrow, tag_count, type_key, width
from typing_.check import type_of


def test_analysis_computes_per_node_but_counts_every_edge():
    calls = []

    def count(node, parts):
        calls.append(node)
        return sum(parts) if parts else 1

    a = Q()
    for _ in range(40):
        a = Ten(a, a)

    @analysis_scope
    def query(fail=False):
        assert fold_nodes(a, children, count) == 2**40
        assert width(a) == 2**40
        assert not has_arrow(a)
        if fail:
            raise ValueError("abort")

    def children(t):
        return (t.left, t.right) if isinstance(t, Ten) else ()

    @analysis_scope
    def pair():
        query()
        query()

    pair()
    assert len(calls) == 41
    with pytest.raises(ValueError, match="abort"):
        query(True)
    assert facts(count) is None
    assert len(calls) == 82


@analysis_scope
def test_exact_keys_without_recursive_hashing(monkeypatch):
    def forbidden(*args):
        raise AssertionError("structural hash walked the term")

    monkeypatch.setattr(Ten, "__hash__", forbidden)
    left, right = Q(), Q()
    for _ in range(40):
        left, right = Ten(left, left), Ten(right, right)
    assert type_key(left) == type_key(right)
    assert len(facts(type_key)) == 41
    assert type_key(Ten(Q(), Unit())) != type_key(Ten(Unit(), Q()))
    assert type_key(Ten(Q(), Q())) != type_key(Arrow(Q(), Q()))


@analysis_scope
def test_retained_head_is_part_of_width_context():
    f = Var("f", Arrow(Q(), Q()))
    term = Apply(f, Var("x", Q()))
    assert _internal_width(term) == 2
    assert _internal_width(term, frozenset({"f"})) == 1
    assert _internal_width(term, frozenset({"g"})) == 2
    assert _internal_width(term) == 2


@analysis_scope
def test_long_compositions_and_bounded_case_inspection(monkeypatch):
    term = Seq(*[Id(Q())] * 3000)
    assert type_of(term) == (Q(), Q())
    assert _normalize(term) is term
    left = Id(Q())
    for _ in range(3000):
        left = Seq(left, Id(Q()))
    assert type_of(left) == (Q(), Q())
    calls = []
    original = caseplan.certify_case

    def spy(t):
        calls.append(t)
        return original(t)

    monkeypatch.setattr(caseplan, "certify_case", spy)
    for t in (left, term):
        assert caseplan._case_chain(t, 4) == []
        assert caseplan.plan_of(t) is None and caseplan.plan_of(t) is None
    assert len(calls) == 2
    owner = Seq(Id(Q()), Id(Q()))
    caseplan.register(owner)
    assert caseplan.plan_of(owner) is None and len(calls) == 3


@analysis_scope
def test_wide_layout_no_products_of_prefixes_or_word_iteration(monkeypatch):
    def forbidden(*args):
        raise AssertionError("expanded an independent bit layout")

    monkeypatch.setattr(OrderedCodes, "__iter__", forbidden)
    monkeypatch.setattr(frames, "tensor_codes", forbidden)
    left = Q()
    for _ in range(1200):
        left = Ten(left, Q())
    ty = Ten(left, Q())
    fr = canonical_frame(ty, label="chain")
    assert semantic_dim(ty) == 1 << 1202
    assert fr.is_identity_embedding()
    lf, lp, rf, rp = Lowering.split_frame(fr, left, Q())
    assert lp == list(range(1201)) and rp == [1201]
    assert lf.is_identity_embedding() and rf.is_identity_embedding()


def test_flat_sum_summary_keeps_max_payload_and_rounds_once():
    t = Unit()
    for _ in range(2999):
        t = Plus(t, Unit())
    assert width(t) == tag_count(t) == 12
    assert semantic_dim(t) == 3000


def test_split_by_positions_agrees_with_independent_explicit_table():
    two = Ten(Q(), Q())
    for order in permutations(range(4)):
        codes = wire_codes(order)
        a = Frame(Ten(two, two), 4, codes)
        b = Frame(Ten(two, two), 4, tuple(codes))
        lf, lp, rf, rp = Lowering.split_frame(a, two, two)
        l, p, r, q = Lowering.split_frame(b, two, two)
        assert (lp, rp, tuple(lf.codes), tuple(rf.codes)) == (p, q, l.codes, r.codes)


def test_projection_query_tracks_live_faces_without_constructing_products(monkeypatch):
    low = Lowering()
    f = canonical_frame(Ten(Q(), Q()))
    outer = Projection(f, (1, 0))
    pair = PairV(Data([], Projection(outer, [0])), Data([], Projection(outer, [1])))
    assert low._projection(pair) is low.joint_frame(pair, None) is outer
    pair.snd.frame = canonical_frame(Q())
    assert low._projection(pair) is None
    pair.fst.frame = canonical_frame(Q())

    def forbidden(*args):
        raise AssertionError("constructed a chart for a projection question")

    monkeypatch.setattr(frames, "tensor_frame", forbidden)
    assert low._projection(pair) is None


def test_coordinate_queries_make_one_pass_and_preserve_order():
    def wires():
        yield from [2, 4, 2, 3]

    assert locate(wires(), (4, 2, 2)) == (1, 0, 0)
    assert remaining(wires(), [4], [3]) == (2, 2)
    with pytest.raises(ValueError):
        locate(wires(), [9])


def test_whole_histogram_or_fallback():
    circuit = Circuit(6)
    for i in range(8):
        circuit.CSWAP(0, 1, 2).CX(2, 3).SWAP(3, 4).H(5).CCX(0, 3, 4)
    assert _fixed_counts(circuit) is not None
    for angle in (None, 0.375):
        if angle is not None:
            circuit.Rz(angle, 3)
            assert _fixed_counts(circuit) is None
        rebased = circuit.copy()
        AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(rebased)
        assert CircuitCost().score_circuit(circuit) == (circuit.n_gates, rebased.n_gates)
