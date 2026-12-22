"""Compose decisions on disjoint selectors, with open higher-order cells."""
from itertools import product
import pytest
from .test_casepar_signed import _tree, _routed, BIT, SINK, F
from compile.to_pytket import compile
from lang.terms import Apply, Lam, LetPair, Var, Pair
from lang.types import Ten, Q, Arrow
from typing_.check import assert_well_typed


def chain(cell, choices):
    bank = Ten(cell, Ten(cell, cell))
    inputs = output = bank
    for _ in choices:
        inputs = Ten(BIT, inputs)
        output = Arrow(SINK, output)
    root = Var("input", inputs)
    selectors = [Var("ctrl%d" % i, BIT) for i in range(len(choices))]
    sinks = [Var("sink%d" % i, SINK) for i in range(len(choices))]
    cuts = []
    base = root
    for i, s in enumerate(selectors):
        rest = Var("payload%d" % i, base.ty.right)
        cuts.append((s, rest, base))
        base = rest
    value = base
    for c, sink, selector in zip(choices, sinks, selectors):
        value = Apply(Apply(_tree(cell, c), Pair(selector, value)), sink)
    ty = bank
    for sink in reversed(sinks):
        value = Lam(sink.name, SINK, ty, value)
        ty = Arrow(SINK, ty)
    for s, t, x in reversed(cuts):
        value = LetPair(s.name, t.name, s.ty, t.ty, x, value)
    term = Lam(root.name, inputs, output, value)
    assert_well_typed(term)
    return term


def orders(choices):
    rows = []
    for picks in product(*choices):
        row = tuple(range(3))
        for p in picks:
            row = tuple(row[i] for i in p)
        rows.append(row)
    return rows


def check_chain(c, signs, choices):
    # Earlier sinks supplied explicitly occupy their input slots. The
    # final sink is exported. Check that full convention, spares included.
    d = len(choices)
    w = len(signs)
    m = d + 3*w
    table = orders(choices)
    p0 = table[0]
    for bits, p in zip(product((0,1), repeat=d), table):
        refs = [p0[p.index(i)] for i in p0]
        wires = list(range(m,2*m)) + list(range(d))
        for i in range(d-1):
            wires[i], wires[m+i] = wires[m+i], wires[i]
        for i in range(3):
            for j, sign in enumerate(signs):
                wires.append(d + w*(p[i] if sign=='+' else refs[i]) + j)
        assert _routed(c,bits) == wires, (bits, signs, choices)


I, X, Y, R, B = [tuple(map(int, s)) for s in ('012','102','021','120','201')]


@pytest.mark.parametrize("cell,signs", [
    (F,"-+"), (Arrow(F,Q()),"+-+"), (Arrow(F,F),"+--+")
])
@pytest.mark.parametrize("choices", [
    ((I,X), (I,Y)), ((R,B), (X,Y)), ((I,X), (R,I), (Y,B))
])
@pytest.mark.parametrize("materialize,rewrite", product((False,True), repeat=2))
def test_compose(cell, signs, choices, materialize, rewrite):
    c = compile(chain(cell, choices), materialize=materialize, rewrite=rewrite)
    check_chain(c, signs, choices)
