"""Cost and complexity checks without a machine-dependent stopwatch."""
from itertools import permutations
import pytest
from pytket.circuit import Circuit, OpType, ToffoliBox

from compile.code_layout import OrderedCodes
from compile.frames import EMPTY_SELECTION, ProvenanceError
from compile.rewrite_cost import CircuitCost
from compile.to_pytket import (
    _free_names, compile, compile_with_artifacts, select_frames,
)
from lang.analysis import analysis_scope, facts
from lang.terms import Apply, H, Id, Lam, LetPair, Pair, PositionalLam, Seq, TenTerm, Var
from lang.types import Q, Ten
from typing_.check import type_of


def program(width, beta=False):
    q = tail = Q()
    for _ in range(width - 2):
        tail = Ten(q, tail)
    word = Ten(q, tail)
    split = LetPair("a", "b", q, tail, Id(word),
                    Pair(Var("a", q), Var("b", tail)))
    if beta:
        return Apply(PositionalLam("x", word, word, Id(word)), split)
    return Seq(Seq(split, TenTerm(H(0, q), Id(tail))), split)


@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("materialize", [False, True])
def test_product_layout_stays_structural(monkeypatch, beta, materialize):
    each = OrderedCodes.__iter__

    def bounded(layout):
        assert len(layout) <= 256, "expanded a wide ordered product"
        return each(layout)

    monkeypatch.setattr(OrderedCodes, "__iter__", bounded)
    res, records = compile_with_artifacts(program(20, beta), materialize=materialize)
    assert records
    assert res.circuit.n_qubits == 20
    assert list(res.perm.new_to_old) == list(range(20))
    assert [cmd.op.type for cmd in res.circuit.get_commands()] == ([] if beta else [OpType.H])


def test_scoped_analysis_checks_open_uses_and_releases_on_failure():
    x = Var("x", Q())

    @analysis_scope
    def check():
        # The same node can occur under different binders.
        assert _free_names(x) == {"x"}
        assert _free_names(x, frozenset(("x",))) == set()
        assert _free_names(Lam("x", Q(), Q(), x)) == set()
        _free_names(x).clear()
        assert _free_names(x) == {"x"}
        a = select_frames(x)
        assert select_frames(x)[0] is a[0]
        # The cached layout must not bypass the closure obligation.
        select_frames(x, ctx=EMPTY_SELECTION)

    with pytest.raises(ProvenanceError, match="OPEN"):
        check()
    assert facts(type_of) is None
    compile(Id(Q()))
    assert facts(type_of) is None


@analysis_scope
def test_long_analysis_chain():
    t = Id(Q())
    for _ in range(800):
        t = Seq(Id(Q()), t)
    assert type_of(t) == (Q(), Q())
    assert _free_names(t) == set()


def transposition():
    box = ToffoliBox({(False, False): (True, True), (True, True): (False, False)})
    return Circuit(2).add_toffolibox(box, [0, 1])


def test_native_lower_bound_dominates_even_before_synthesis(monkeypatch):
    cost = CircuitCost()
    first = transposition().CX(0, 1).CX(1, 0)
    cheaper = Circuit(2).CX(0, 1)
    exact = cost._op_cost

    def checked(op, arity):
        assert op.type != OpType.ToffoliBox, "synthesized a dominated alternative"
        return exact(op, arity)

    monkeypatch.setattr(cost, "_op_cost", checked)
    assert cost.choose(first, cheaper, placed=True) is cheaper
    assert cost.choose(cheaper, first, placed=True) is cheaper


def test_cost_order_matches_exhaustive_scoring_including_ties():
    circuits = [transposition(), Circuit(2).CX(1, 0), transposition(),
                transposition().X(0), Circuit(2).CX(0, 1)]
    scorer = CircuitCost()
    for items in permutations(circuits, 3):
        expected = min(items, key=lambda c: scorer.score_circuit(c)[::-1])
        assert scorer.choose(*items, placed=True) is expected


def test_incumbent_entry_excludes_specialization_but_shares_scoped_analysis(monkeypatch):
    """Traversal comparisons use compile.__wrapped__ as their incumbent."""
    from compile import specialization
    from compile import to_pytket as emit

    trials = []
    scopes = []
    original = emit.assert_well_typed

    def observed(term, *args, **kwargs):
        scopes.append(facts(type_of))
        return original(term, *args, **kwargs)

    def spy(term):
        trials.append(facts(type_of))
        return term

    monkeypatch.setattr(emit, "assert_well_typed", observed)
    monkeypatch.setattr(specialization, "specialize_program", spy)
    compile.__wrapped__(Id(Q()), rewrite=True)
    assert not trials and scopes and scopes[0] is not None
    assert facts(type_of) is None
    incumbent = scopes[0]
    scopes.clear()
    compile(Id(Q()), rewrite=True)
    assert len(trials) == 1 and scopes and trials[0] is scopes[0]
    assert scopes[0] is not None and scopes[0] is not incumbent
    assert facts(type_of) is None
