from dataclasses import replace
from types import SimpleNamespace

import pytest

from compile.code_layout import OrderedCodes, TaggedCodes, UnitFibres, code_count, wire_codes
from compile.align import make_cut_transport
from compile.frames import (
    DERIVED, ChartFactor, ChartRoute, CutFace, CutTransport, JoinRoute,
    ProvenanceError, SelectedBoundary, apply_wire_perm, canonical_frame,
    par_then_repart, scatter_repart, seq_cut, tensor_frame,
)
from compile.to_pytket import _whole_premise_face, compile_with_artifacts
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

    from compile.frames import _BinaryPairs, _BinaryRows
    for cls in (OrderedCodes, TaggedCodes, _BinaryRows, _BinaryPairs):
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
    assert (1 << 16) | 7 in union.codes
    assert 7 not in union.codes
    assert 1 << 17 not in union.codes

    labels = canonical_frame(Plus(Plus(Unit(), Unit()), Unit()))
    product = tensor_frame(labels, union)
    assert product.dim == 3 * union.dim
    label = 2 * union.dim + 8
    assert product.encode(label) == (2 << 17) | (1 << 16) | 7
    assert product.decode(product.encode(label)) == label
    assert product.encode(label) in product.codes
    assert (3 << 17) | (1 << 16) | 7 not in product.codes


@pytest.mark.parametrize("layout", [
    OrderedCodes(3, (((0, 1), (1,)),), fixed=4),
    TaggedCodes(2, 2, (((0,), 0), ((0, 1), 1))),
    TaggedCodes(1, 1, ()),
    UnitFibres(2),
    UnitFibres(0),
])
def test_compact_code_membership_has_sequence_equality(layout):
    class IndexOnly:
        def __index__(self):
            return 4

    class EqualToSix(int):
        def __eq__(self, other):
            return other == 6

    expanded = tuple(layout)
    for value in (-1, 0, 1, 2, 4, 5, 6, 7, 8, 1 << 70, False, True, 4.0, 6 + 0j,
                  float("nan"), "4", [4], IndexOnly(), EqualToSix(5)):
        assert (value in layout) == (value in expanded)


def test_join_route_validates_12_qubit_rows_without_scanning_the_factor(monkeypatch):
    width = 12
    ty = qubit_word(width)
    codes = canonical_frame(ty).codes
    assert isinstance(codes, OrderedCodes)
    forbid_expanding_large_layouts(monkeypatch)
    words = tuple(range(1 << width))
    wires = tuple(range(width))
    factor = ChartFactor("factor", None, width, codes, logical=ty, factor_id="factor")
    route = JoinRoute("12-qubit membership", (factor,), (wires,),
                      tuple((code,) for code in words), tuple((code, 0) for code in words),
                      words, wires, width)
    assert route.decode(words[-1]) == ((words[-1],), (words[-1], 0))
    with pytest.raises(ProvenanceError, match="row coordinate .* is not a state of factor"):
        replace(route, rows=(*route.rows[:-1], (1 << width,)))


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


@pytest.mark.parametrize("width", [4, 32])
def test_whole_product_seq_cut_does_not_expand_or_discard_the_outer_charts(
        monkeypatch, width):
    support = tuple(range(width))
    words = wire_codes(support)
    identity = CutTransport(support, width, words, words, words, words, "identity")

    def premise(label, polarity, factors, placement):
        repart, places = scatter_repart(placement, width)
        chart = par_then_repart(factors, repart, width, label,
                                placements=places, kind="scatter")
        face = CutFace(
            factor_ids=tuple(f.factor_id for f in factors),
            polarity=polarity,
            cut_id=label,
            origin_cut=label,
            codes=words,
            placement=tuple(wire for wires in places for wire in wires),
            labels=range(1 << width),
            n_labels=1 << width,
            interface_wires=support,
            alphabet=words,
            fibre_sizes=UnitFibres(1 << width),
        )
        return chart, face

    first = ChartFactor("top", None, width // 2, wire_codes(support[:width // 2]),
                        factor_id="top")
    second = ChartFactor("tail", None, width // 2, wire_codes(support[:width // 2]),
                         factor_id="tail")
    result = ChartFactor("result", None, width, words, factor_id="result")
    prefix, suffix = support[:width // 2], support[width // 2:]
    p_in, p_in_face = premise("p-", "ingress", (first, second), (suffix, prefix))
    p_out, p_out_face = premise("p+", "egress", (first, second), (prefix, suffix))
    c_in, c_in_face = premise("c-", "ingress", (result,), (support,))
    c_out, c_out_face = premise("c+", "egress", (result,), (support[::-1],))
    if width == 4:
        # The producer's outer projection does not participate in matching.
        p_in_face = replace(p_in_face, labels=tuple(reversed(p_in_face.labels)))
    producer = SelectedBoundary(p_in, p_out, "p", DERIVED)
    consumer = SelectedBoundary(c_in, c_out, "c", DERIVED)

    forbid_expanding_large_layouts(monkeypatch)
    if width == 32:
        interface = SimpleNamespace(ordered_wires=support, local_codes=words)
        p_in_face = _whole_premise_face(p_in, interface, "p-", "ingress")
        p_out_face = _whole_premise_face(p_out, interface, "p+", "egress")
        assert p_in_face.labels == p_in.codes
        assert p_out_face.labels == range(1 << width)
    for _ in range(2):
        composed, ingress, egress = seq_cut(
            producer, consumer, identity,
            producer_support=(support, support),
            consumer_support=(support, support),
            producer_face=p_out_face, consumer_face=c_in_face,
            producer_ingress_face=p_in_face, consumer_egress_face=c_out_face,
        )
        assert isinstance(composed.ingress.route, ChartRoute)
        assert isinstance(composed.egress.route, ChartRoute)
        assert composed.ingress.codes == p_in.codes
        assert composed.egress.codes == c_out.codes
        assert composed.ingress.route.parts == p_in.route.parts
        assert composed.egress.route.parts == c_out.route.parts
        assert ingress.factor_ids == p_in_face.factor_ids
        assert egress.factor_ids == c_out_face.factor_ids
        assert ingress.labels == p_in_face.labels
        assert egress.labels == c_out_face.labels
        assert composed.ingress.codes[1] == 1 << (width // 2)
        assert composed.egress.codes[1] == 1 << (width - 1)


@pytest.mark.parametrize("width", [4, 32])
@pytest.mark.parametrize("embedded", [False, True])
def test_reordered_binary_cut_preserves_exact_rows_and_sources(monkeypatch, width, embedded):
    from compile.frames import gather_code, localize_scatter, split_at_face

    # An ordered, noncontiguous cut omitting wires 0, 2 and width+2.
    wires = tuple(range(width))
    support = (width + 1, 1, *range(3, width + 1)) if embedded else wires
    ambient = width + 3 if embedded else width
    words = wire_codes(wires)
    transport = CutTransport(support, ambient, words, words, words, words, "identity")
    rotation = (1, 2, 0, *range(3, width))
    reflection = wires[::-1]
    producer_labels = range(1 << width) if embedded else wire_codes(rotation)
    consumer_labels = wire_codes(reflection)
    forbid_expanding_large_layouts(monkeypatch)

    def premise(name, polarity, order, labels):
        part = ChartFactor(name, None, width, words, factor_id=name)
        order = tuple(support[w] for w in order)
        repart, places = scatter_repart((order,), ambient)
        chart = par_then_repart((part,), repart, ambient, name,
                                placements=places, kind="scatter")
        face = CutFace(factor_ids=(name,), polarity=polarity, cut_id=name,
                       origin_cut=name, codes=words, placement=order, labels=labels,
                       n_labels=1 << width, interface_wires=support, alphabet=words,
                       fibre_sizes=UnitFibres(1 << width))
        return chart, face

    pi, fi = premise("pi", "ingress", reflection, words)
    po, fp = premise("po", "egress", wires, producer_labels)
    ci, fc = premise("ci", "ingress", wires, consumer_labels)
    co, fo = premise("co", "egress", rotation, producer_labels)
    p = SelectedBoundary(pi, po, "p", DERIVED)
    c = SelectedBoundary(ci, co, "c", DERIVED)
    args = dict(producer_support=(support, support), consumer_support=(support, support),
                producer_face=fp, consumer_face=fc, producer_ingress_face=fi,
                consumer_egress_face=fo)
    boundary, _, face = seq_cut(p, c, transport, **args)
    out = boundary.egress
    assert isinstance(out.route, JoinRoute)
    out.validate_joint()
    moved = out.transport(tuple(reversed(range(ambient))))
    moved.validate_joint()
    split = split_at_face(out, face, ambient)
    # Recover a presentation even on the 32-wire lazy binary relation.
    interface = SimpleNamespace(ordered_wires=support, local_codes=words)
    recovered = _whole_premise_face(out, interface, "next", "egress")
    assert recovered.placement == fo.placement
    projected = split_at_face(out, recovered, ambient)
    span, local, placement = localize_scatter(out)
    assert span == width and placement == fo.placement
    # Only the support is supplied to moved, including when the carrier shrinks.
    packed = out.route.moved(dict(zip(placement, wires)), width)
    assert packed.codes == local
    lifted = packed.moved(dict(enumerate(placement)), ambient)
    assert lifted.codes == out.codes
    assert lifted.sources is out.route.sources
    wider = out.route.moved(dict(zip(support, range(1, width + 1))), width + 1)
    assert wider.support == tuple(range(1, width + 1))
    assert isinstance(wider.codes, OrderedCodes)
    assert wider.codes.restrict(wider.support) == out.codes.restrict(support)
    with pytest.raises(ProvenanceError):
        out.route.moved(dict.fromkeys(placement, 0), width)
    if embedded:
        with pytest.raises(ProvenanceError, match="partition"):
            replace(out.route, support=(*support[:-1], 0))
    for i in (0, 1, 5, 1 << (width - 1), (1 << width) - 1):
        j = consumer_labels.index(producer_labels[i])
        assert out.codes[i] == co.codes[j]
        assert local[i] == j
        assert lifted.decode(out.codes[i]) == ((j,), (i, j))
        assert wider.decode(wider.codes[i]) == ((j,), (i, j))
        assert out.route.decode(out.codes[i]) == ((j,), (i, j))
        assert moved.route.decode(moved.codes[i]) == ((j,), (i, j))
        assert split.row_labels[i] == fo.labels[j]
        assert projected.row_labels[i] == gather_code(out.codes[i], support, ambient)
    if width == 4:
        assert tuple(wider.rows) == tuple(out.route.rows)
        baseline, _, _ = seq_cut(p, c, transport, preserve_relation=True, **args)
        for attr in ("codes", "sources", "rows"):
            assert tuple(getattr(out.route, attr)) == tuple(getattr(baseline.egress.route, attr))


def test_identity_range_uses_the_ordered_bits(monkeypatch):
    forbid_expanding_large_layouts(monkeypatch)
    wires = tuple(range(40))
    ordinal = range(1 << len(wires))
    assert wire_codes(wires) == ordinal
    assert ordinal != wire_codes(wires[::-1])
    assert wire_codes((0, 1)) == range(4)
    assert wire_codes((1, 0)) != range(4)
    assert wire_codes((0, 1)) != range(3, -1, -1)


@pytest.mark.parametrize("polarity", ["ingress", "egress"])
def test_reordered_join_issues_its_own_face_without_reordering_rows(polarity):
    """A relation can cover a product without being in scatter order."""
    from compile.frames import BoundaryChart, split_at_face
    parts = (ChartFactor("x", None, 1, (0, 1), factor_id="x"),
             ChartFactor("y", None, 1, (0, 1), factor_id="y"))
    # The y coordinate lies first physically. Row order is independent
    # of both the physical order and the x,y presenter order.
    codes = (3, 0, 1, 2)
    rows = tuple((v & 1, v >> 1) for v in codes)
    route = JoinRoute("splice", parts, ((1,), (0,)), rows,
                      tuple((v, j) for j, v in enumerate(codes)), codes, (0, 1), 2)
    ch = BoundaryChart(2, codes, route=route, space="ambient", support_wires=(0, 1))
    assert route.as_chart_route() is None
    interface = SimpleNamespace(ordered_wires=(0, 1), local_codes=(0, 1, 2, 3))
    face = _whole_premise_face(ch, interface, "cut", polarity)
    assert face.polarity == polarity and face.placement == (1, 0)
    assert tuple(face.labels) == (0, 2, 1, 3)
    assert tuple(split_at_face(ch, face, 2).row_labels) == codes
    assert ch.route is route and route.rows is rows
    with pytest.raises(ProvenanceError, match="placement"):
        replace(face, placement=(0, 1)).check_against(ch, "cut")


def test_correlation_requires_actual_joint_coverage():
    from compile.frames import BoundaryChart, split_at_face
    from compile.to_pytket import _face_over_factor_ids

    # x=y. Even with four source rows, the x,y product does not exist.
    # The projections x,z and x alone are complete.
    parts = tuple(ChartFactor(i, None, 1, (0, 1), factor_id=i) for i in "xyz")
    rows = ((0, 0, 0), (1, 1, 1), (0, 0, 1), (1, 1, 0))
    codes = (0, 7, 1, 6)
    route = JoinRoute("correlated", parts, ((0,), (1,), (2,)), rows,
                      tuple(enumerate(codes)), codes, (0, 1, 2), 3)
    ch = BoundaryChart(3, codes, route=route, space="ambient", support_wires=route.support)

    def project(ids, wires):
        result = _face_over_factor_ids(ch, tuple(ids), "result", "egress")
        rec = SimpleNamespace(ordered_wires=wires, local_codes=tuple(range(1 << len(wires))))
        return _whole_premise_face(ch, rec, "next", "egress", result_face=result)

    assert project("xy", (0, 1)) is None
    assert project("xyz", (0, 1, 2)) is None
    xz = project("zx", (0, 2))
    assert xz.placement == (2, 0) and xz.origin_cut == "result"
    assert tuple(split_at_face(ch, xz, 3).row_labels) == (0, 3, 1, 2)
    assert tuple(split_at_face(ch, project("x", (0,)), 3).row_labels) == (0, 1, 0, 1)
