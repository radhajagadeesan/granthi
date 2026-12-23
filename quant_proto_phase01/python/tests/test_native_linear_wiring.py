"""Certificates from ordinary Source wiring, including the fallback boundary."""
from types import SimpleNamespace

import pytest

from compile.cutgraph import Fun, Lowering
from compile.linear_wiring import _SwapRun, permutation, schedule_wiring, steps_for
from lang.terms import (Apply, DatatypeControl, GlobalPhase, Id, Lam, LetPair,
                        Pair, Seq, TwistTen, Var)
from lang.types import Arrow, Plus, Q, Ten, Unit
from typing_.check import TypeCheckError, assert_well_typed


def _perm(cell):
    ty = Ten(cell, cell)
    return Lam("p", ty, ty,
               LetPair("x", "y", cell, cell, Var("p", ty),
                       Pair(Var("y", cell), Var("x", cell))))


def _select(b, zero=None):
    t = b.dom
    control = Plus(Unit(), Unit())
    dt = DatatypeControl("D", 2, control, t, (
        Id(t) if zero is None else zero, Apply(b, Id(t))))
    a = Ten(control, t)
    return Lam("bank", a, a, Seq(Var("bank", a), dt))


def test_selector_is_compiled_from_original_terms():
    f = _select(_perm(Q()))
    assert_well_typed(f)
    reduced = schedule_wiring(f)
    assert reduced.body.g == _SwapRun(f.dom, ((0, 1, 2),))
    assert_well_typed(reduced)


def test_overlapping_swaps_have_an_order():
    q = Q()
    t = Ten(q, Ten(q, q))
    rot = Lam("c", t, t, LetPair("a","bc",q,Ten(q,q),Var("c",t),
              LetPair("b","d",q,q,Var("bc",Ten(q,q)),
              Pair(Var("b",q),Pair(Var("d",q),Var("a",q))))))
    steps = steps_for(_select(rot))
    reg = list(range(4))
    for c, i, j in steps:
        assert c == 0
        reg[i], reg[j] = reg[j], reg[i]
    assert reg == [0, 2, 3, 1] and len(steps) == 2


def test_scalar_and_nonidentity_default_do_not_disappear():
    swap = _perm(Q())
    assert steps_for(_select(swap, GlobalPhase(0.4, swap.dom))) is None
    assert steps_for(_select(swap, TwistTen(Q(), Q()))) is None
    phased = Lam("p", swap.dom, swap.cod, Seq(swap.body, GlobalPhase(0.3, swap.dom)))
    assert permutation(phased) is None
    assert steps_for(_select(phased)) is None


@pytest.mark.parametrize("cell", [Q(), Arrow(Q(), Q()), Arrow(Arrow(Q(), Q()), Q())])
def test_linear_leaves_are_opaque(cell):
    swap = _perm(cell)
    assert permutation(swap) == (1, 0)
    dup = Lam("p", swap.dom, swap.cod,
              LetPair("x", "y", cell, cell, Var("p", swap.dom),
                      Pair(Var("x", cell), Var("x", cell))))
    assert permutation(dup) is None
    assert permutation(Lam("p", swap.dom, swap.cod, Var("other", swap.dom))) is None


def test_unknown_future_operand_stays_at_completed_arm_join():
    client = Fun(closure=(_perm(Q()), {}))
    plan = SimpleNamespace(sum_on_right=True, res_sum_left=True, arms=(None, None),
                           c_ty=Arrow(Q(), Q()))
    assert Lowering.factor_consumer(None, plan, client, None, None) is None


@pytest.mark.parametrize("step", [(0, 0, 1), (1, -1, 0), (0, 1, 3)])
def test_internal_steps_cannot_alias_or_escape(step):
    with pytest.raises(TypeCheckError):
        assert_well_typed(_SwapRun(Ten(Q(), Ten(Q(), Q())), (step,)))
