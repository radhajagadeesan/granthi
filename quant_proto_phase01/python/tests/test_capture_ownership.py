"""A capture in one arm cannot acquire a port in its sibling."""
from itertools import product

import numpy as np
import pytest

from backends.materialize import apply_swaps, swaps_for_perm
from compile.to_pytket import compile
from lang.terms import Apply, Capture, DistR, Id, Lam, LetPair, Pair, PlusMap, Seq, UndistL, Var
from lang.types import Arrow, Plus, Q, Ten, Unit
from typing_.check import type_of


I, A = Unit(), Q()
B = Plus(I, I)
F = Arrow(A, A)
S = Ten(A, A)


def local(data):
    # k(x) : A -> A. It is applied to y, then its private port is
    # closed by the identity. The overall action is (x,y) -> (x,y).
    hole = Arrow(A, F)
    k = Lam("k", hole, A, Apply(Apply(Var("k", hole), Var("x", A)), Var("y", A)))
    return LetPair("x", "y", A, A, data,
        LetPair("z", "resume", A, Arrow(F, A), Capture(A, F, A, k),
            Pair(Var("z", A), Apply(Var("resume", Arrow(F, A)), Lam("v", A, A, Var("v", A))))))


def decision(body, private_first):
    domain = Ten(S, I)

    def arm(private):
        data = Var("data", S)
        return LetPair("data", "payload", S, I, Id(domain),
                       Pair(Var("payload", I), body(data) if private else data))

    branches = PlusMap(domain, domain, arm(private_first), arm(not private_first))
    return Seq(Id(Ten(S, B)), Seq(DistR(S, I, I), Seq(branches, UndistL(I, I, S))))


@pytest.mark.parametrize("rewrite,materialize,first", product((False, True), repeat=3))
def test_function_answer_local_to_one_arm(rewrite, materialize, first):
    term = decision(local, first)
    assert type_of(term) == (Ten(S, B), Ten(B, S))
    run = compile(term, rewrite=rewrite, materialize=materialize)
    c = run.circuit.copy()
    apply_swaps(c, swaps_for_perm(run.physical_perm))
    expected = np.eye(8).reshape(4, 2, 8).transpose(1, 0, 2).reshape(8, 8)
    np.testing.assert_allclose(c.get_unitary(), expected, atol=1e-12, rtol=0)


def test_private_ports_still_join_inside_their_owner():
    from compile.cutgraph import CaseExit, Lowering, Sector

    low = Lowering()
    root = Sector()
    branch, inner = low.fresh(), low.fresh()
    owner = Sector([(branch, 0, 1)], root)
    other = Sector([(branch, 1, 1)], root)
    children = [Sector(owner.guard + ((inner, b, 2),), owner) for b in (0, 1)]
    answer = low.value_from_lines(F, [low.placeholder(), low.placeholder()], local_to=owner)
    port, = answer.dom_port.cells
    left, right = low.fresh(), low.fresh()
    for sector, line in zip(children, (left, right)):
        low.deliver(line, port, sector)
    low.reconcile_cells(CaseExit(children), owner)
    assert low.cell_line(port, owner) is left
    assert len(low.commands) == 1
    assert low.commands[0].phys == [right, left]
    low.reconcile_cells(CaseExit([owner, other]), root)
    assert low.cell_line(port, root) is port.neutral
    assert len(low.commands) == 1
