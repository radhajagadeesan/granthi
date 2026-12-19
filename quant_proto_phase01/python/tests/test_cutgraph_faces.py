"""The chart laws of the typed-cut lowering's faces (ARCHITECTURAL_CORRECTION,
ARCHITECTURE_AUDIT, 2026-12-09): a joint chart is split at a tensor only
when its ORDERED rows are reproduced by the components placed on the
producer's actual wire selection; otherwise the components are projections
of the joint chart, which no fixed consumer takes componentwise."""
import pytest

from compile.cutgraph import Lowering, Projection
from compile.frames import Frame, canonical_frame
from lang.types import Q, Unit, Ten, Plus


def _split(frame, lt, rt):
    return Lowering().split_frame(frame, lt, rt)


def test_unordered_support_does_not_certify_a_product():
    """Q (x) Q with rows (0, 1, 3, 2): the supports are products but the
    rows are not the ordered tensor product (the last two logical rows are
    exchanged), so the chart does not factor."""
    fr = Frame(logical=Ten(Q(), Q()), n_qubits=2, codes=(0, 1, 3, 2), label="swapped")
    lf, lpos, rf, rpos = _split(fr, Q(), Q())
    assert isinstance(lf, Projection) and isinstance(rf, Projection)


def test_canonical_product_factors_in_place():
    fr = canonical_frame(Ten(Q(), Q()))
    lf, lpos, rf, rpos = _split(fr, Q(), Q())
    assert isinstance(lf, Frame) and isinstance(rf, Frame)
    assert (lpos, rpos) == ([0], [1])
    assert lf.codes == (0, 1) and rf.codes == (0, 1)


def test_projection_follows_the_producers_wire_selection():
    """The ground-sum inverse undist_right at Q, One, Q + One issues
    [tag, x, payload0, payload1] with ordered rows (0, 8, 9, 10, 4, 12, 13,
    14) for Q (x) (One + (Q + One)): the qubit sits on wire 1 (not the first
    wire the canonical layout would give it) and the sibling on wires
    0, 2, 3 with its issued chart (0, 4, 5, 6)."""
    one = Unit()
    sib = Plus(one, Plus(Q(), one))
    fr = Frame(logical=Ten(Q(), sib), n_qubits=4, codes=(0, 8, 9, 10, 4, 12, 13, 14), label="undist_right")
    lf, lpos, rf, rpos = _split(fr, Q(), sib)
    assert isinstance(lf, Frame) and isinstance(rf, Frame)
    assert lpos == [1] and rpos == [0, 2, 3]
    assert lf.codes == (0, 1)
    assert rf.codes == (0, 4, 5, 6)


def test_reordered_wires_factor_by_the_producers_selection():
    """D3 (x) D3 canonical with wires reordered (0, 2, 1, 3): the nine joint
    words factor once the components are read on THEIR wires (0, 2 and
    1, 3) -- three words each, nine in the product -- where the first-two /
    last-two slicing would see four-word marginals and a sixteen-word
    Cartesian product that admits rows the parent excludes."""
    from compile.frames import apply_wire_perm
    d3 = Plus(Plus(Unit(), Unit()), Unit())
    fr = apply_wire_perm(canonical_frame(Ten(d3, d3)), [0, 2, 1, 3])
    assert len(fr.codes) == 9
    lf, lpos, rf, rpos = _split(fr, d3, d3)
    assert isinstance(lf, Frame) and isinstance(rf, Frame)
    assert (lpos, rpos) == ([0, 2], [1, 3])
    assert lf.codes == (0, 1, 2) and rf.codes == (0, 1, 2)


def test_correlated_rows_stay_a_projection_with_their_rows():
    """Q (x) Q on three wires with rows (000, 011, 101, 110): the third wire
    is the parity of the two labels, a function of neither alone, so the
    chart does not factor; each projection keeps the parent's rows."""
    fr = Frame(logical=Ten(Q(), Q()), n_qubits=3, codes=(0, 3, 5, 6), label="parity")
    lf, lpos, rf, rpos = _split(fr, Q(), Q())
    assert isinstance(lf, Projection) and isinstance(rf, Projection)
    assert lf.parent is fr and rf.parent is fr and len(lf.parent.codes) == 4


def test_a_fixed_consumer_refuses_a_projection_by_name():
    from compile.cutgraph import CutGraphRefusal, Data, PortLeaf, Cell, Sector
    low = Lowering()
    fr = Frame(logical=Ten(Q(), Q()), n_qubits=2, codes=(0, 1, 3, 2), label="swapped")
    lines = [low.fresh("a"), low.fresh("b")]
    lf, lpos, rf, rpos = low.split_frame(fr, Q(), Q())
    leaf = PortLeaf([Cell(low.fresh("port"))], ty=Q(), fixed=True)
    with pytest.raises(CutGraphRefusal, match="correlated joint chart"):
        low.match_face(Data([lines[lpos[0]]], lf), leaf, Sector())

@pytest.mark.parametrize("relay", [False, True], ids=["direct", "open-forwarding"])
def test_projected_demands_bind_their_own_rows_on_supply(relay):
    from compile.cutgraph import Data, Sector

    lowering = Lowering()
    sector = Sector()
    qubit = Q()
    product = Ten(qubit, qubit)
    pending = [lowering.placeholder(name) for name in ("left", "right")]
    for part in lowering.split(Data(pending), qubit, qubit, sector):
        lowering.fix_open_components(part, qubit, sector)

    destination = pending
    if relay:
        destination = [lowering.placeholder(name) for name in ("next left", "next right")]
        lowering.bind_open_face(pending, destination, None, sector, "forward product", product)

    supply = [lowering.fresh(name) for name in ("supplied left", "supplied right")]
    lowering.bind_open_face(destination, supply, canonical_frame(product), sector, "product supply", product)
    assert [lowering.resolve(line) for line in pending] == supply
    assert not lowering.commands



@pytest.mark.parametrize("ordered", [(0, 1, 2, 3), (0, 1, 3, 2)])
def test_typed_factors_keep_the_reassembled_joint_chart(ordered):
    from compile.cutgraph import Sector

    lowering = Lowering()
    ty = Ten(Q(), Q())
    lines = [lowering.fresh("left"), lowering.fresh("right")]
    chart = Frame(logical=ty, n_qubits=2, codes=ordered, label="issued tensor")
    value = lowering.value_from_lines(ty, lines, chart)
    factors = lowering.typed_factors(value, ty, Sector())
    if ordered == (0, 1, 3, 2):
        assert factors == [(ty, lines, chart)]
    else:
        assert [(t, ls, f.codes) for t, ls, f in factors] == [
            (Q(), [line], (0, 1)) for line in lines
        ]


def test_tensor_transports_a_correlated_input_before_lowering_its_lanes():
    from pytket.circuit import OpType

    from compile.cutgraph import Sector
    from lang.terms import H, Id, TenTerm

    low = Lowering()
    sector = Sector()
    q = Q()
    ty = Ten(q, q)
    lines = [low.fresh("left"), low.fresh("right")]
    frame = Frame(logical=ty, n_qubits=2, codes=(0, 1, 3, 2), label="issued joint chart")
    operand = low.value_from_lines(ty, lines, frame)
    assert low.joint_frame(operand, sector) is frame

    result = low.lower_on_input(TenTerm(H(0, q), Id(q)), operand, {}, sector)

    assert tuple(low.joint_frame(result, sector).codes) == tuple(canonical_frame(ty).codes)
    transport, gate = low.commands
    assert transport.phys == lines
    assert gate.op[:2] == ("gate", OpType.H)
    assert gate.phys == lines[:1]
