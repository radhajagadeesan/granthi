"""Open connections transport requirements, not copies of the paths to them."""
import pytest

from compile.cutgraph import CutGraphRefusal, FaceDemand, Lowering, Sector
from compile.frames import Frame, canonical_frame
from lang.types import Q, Ten


def test_repeated_demand_is_once_per_ordered_group_owner_and_chart():
    graph = Lowering()
    ty = Ten(Q(), Q())
    a, b = graph.placeholder(), graph.placeholder()
    owner, other = object(), object()
    first = canonical_frame(ty)
    second = Frame(logical=ty, n_qubits=2, codes=(0, 2, 1, 3))
    demands = [(first, (a, b), owner), (first, (b, a), owner),
               (first, (a, b), other), (second, (a, b), owner),
               (canonical_frame(ty.left), (a,), owner)]
    for _ in range(3):
        for args in demands:
            graph.remember_demand(FaceDemand(*args))
    pending = list(graph.pending_demands([a, b]))
    assert [(d.frame, d.lines, d.owner) for d in pending] == demands
    assert list(graph.pending_demands([b])) == pending[:4]
    with pytest.raises(CutGraphRefusal, match="conflicting charts"):
        graph.bind_open_face([a, b], [graph.fresh(), graph.fresh()],
                             first, Sector(), "two charts", ty)


def test_converging_requirements_do_not_multiply_down_a_chain():
    graph = Lowering()
    sector, ty = Sector(), Q()
    port = graph.placeholder()
    for _ in range(32):
        # One inherited requirement meets a new fixed consumer.
        frame = graph.demand_face(ty, [port])
        nxt = graph.placeholder()
        graph.bind_open_face([port], [nxt], None, sector, "forward", ty)
        assert len(graph.pending_demands([nxt])) == 1
        port = nxt
    assert sum(map(len, graph.open_requirements.values())) == 33
    src = graph.fresh()
    graph.bind_open_face([port], [src], frame, sector, "settle", ty)
    assert graph.resolve(port) is src
