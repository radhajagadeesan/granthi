"""A curried result takes its incoming question at the public result slot.

Route distinct symbols through both orders. A port supplied by an implicit
argument must receive the same input as with an explicit last binder.
"""
from itertools import product

import pytest

from .test_casepar_signed import BIT, I, SINK, _routed
from compile.to_pytket import compile
from lang.terms import (Apply, CasePar, DistR, Id, Lam, LetPair, Pair,
                        PlusMap, Seq, UndistL, Var)
from lang.types import Arrow, Q, Ten
from typing_.check import assert_well_typed


def _ordered(domain, explicit):
    """Given two maps on X and an X, return g(f(x)) or f(g(x))."""
    x = Arrow(domain, Q())
    cell = Arrow(x, x)
    bank = Var("bank", Ten(cell, cell))
    state = Var("state", Ten(BIT, x))
    sink = Var("sink", SINK)
    bit, arg = Var("bit", BIT), Var("arg", x)
    ctx = Ten(x, bank.ty)
    inp = Ten(ctx, I)

    def arm(i):
        def var(name, ty):
            return Var(f"{name}{i}", ty)
        c, u = var("ctx", ctx), var("unit", I)
        a, b = var("a", x), var("b", bank.ty)
        f, g = var("f", cell), var("g", cell)
        value = Apply(f, Apply(g, a)) if i else Apply(g, Apply(f, a))
        calls = LetPair(f.name, g.name, cell, cell, b, value)
        unpack = LetPair(a.name, b.name, x, bank.ty, c, calls)
        return LetPair(c.name, u.name, ctx, I, Id(inp), Pair(u, unpack))

    arms = PlusMap(inp, inp, arm(0), arm(1))
    case = Seq(Pair(Pair(arg, bank), bit),
               Seq(DistR(ctx, I, I), Seq(arms, UndistL(I, I, x))))
    body = LetPair(bit.name, arg.name, BIT, x, state,
                   Apply(CasePar(BIT, x, case), sink))
    if explicit:
        last = Var("last", domain)
        body = Lam(last.name, domain, Q(), Apply(body, last))
    result = Arrow(SINK, x)
    term = Lam(bank.name, bank.ty, Arrow(state.ty, result),
               Lam(state.name, state.ty, result, Lam(sink.name, SINK, x, body)))
    assert_well_typed(term)
    return term


@pytest.mark.parametrize("domain,signs", [
    (Q(), "-+"),
    (Ten(Q(), Q()), "--+"),
    (Arrow(Q(), Q()), "+-+"),
    (Ten(Arrow(Q(), Q()), Q()), "+--+"),
])
@pytest.mark.parametrize("materialize,rewrite", product((False, True), repeat=2))
def test_implicit_argument_supplies_the_public_question(domain, signs, materialize, rewrite):
    # Independently specify the two directions on X, including polarity
    # reversal in a function-valued domain. A cell takes two X blocks.
    w = len(signs)
    bit = 4*w
    start = bit + 1
    sink = start + w
    end = sink + 1
    for explicit in (False, True):
        run = compile(_ordered(domain, explicit), materialize=materialize, rewrite=rewrite)
        assert run.circuit.n_qubits == end + w and not run.work_qubits
        for choice in (0, 1):
            inputs = [0] * (end + w)
            inputs[bit] = choice
            wires = _routed(run, tuple(inputs))
            first, last = (2*w, 0) if choice else (0, 2*w)
            assert wires[sink] == bit
            for j, sign in enumerate(signs):
                for src, dst in ((start, first), (first + w, last), (last + w, end)):
                    if sign == "-":
                        src, dst = dst, src
                    assert wires[dst + j] == src + j
