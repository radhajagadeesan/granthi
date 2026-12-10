"""The certified Source case plan matches each sealed encoder by its EXACT
shape (`ocaml/lib/source.ml`); the scrutinee's path is the encoder's, never
inferred from the types. Review of e0d2b16 (architect, 2026-12-10): a
one-label `D1 ⊗ Q` reads both ways by type, and an arm's result that is
itself a sum is not the scrutinee-through."""
import pytest

from compile.caseplan import certify_case
from lang.terms import (Id, Seq, Pair, LetPair, Var, PlusMap, NPlusMap, DistR, UndistL,
                        WireIdentity, H)
from lang.types import Unit, Q, Ten, Plus

I = Unit()
q = Q()
QQ = Plus(q, q)
BOOL = Plus(I, I)


def _case_arm(ctx_ty, pay_ty, body_on_ctx):
    """Source.make_branch: let (ctx, payload) = Id in (payload, body ctx)."""
    return LetPair("ctx", "pay", ctx_ty, pay_ty, Id(Ten(ctx_ty, pay_ty)),
                   Pair(Var("pay", pay_ty), body_on_ctx))


def _cases_arm(ctx_ty, body_on_ctx):
    """Datatype.cases: let (arm, ctx) = Id in (arm, body ctx)."""
    return LetPair("arm", "ctx", I, ctx_ty, Id(Ten(I, ctx_ty)),
                   Pair(Var("arm", I), body_on_ctx))


def test_source_case_scrutinee_right_in_left_out():
    head = Var("v", Ten(q, BOOL))
    t = Seq(head, Seq(DistR(q, I, I),
                      Seq(PlusMap(Ten(q, I), Ten(q, I),
                                  _case_arm(q, I, Seq(Var("ctx", q), H())),
                                  _case_arm(q, I, Var("ctx", q))),
                          UndistL(I, I, q))))
    plan = certify_case(t)
    assert plan is not None
    assert plan.sum_on_right is True and plan.ctx_ty == q and plan.sum_ty == BOOL
    assert plan.res_sum_left is True and plan.sum_out_ty == BOOL and plan.c_ty == q
    assert [a.forwards_payload for a in plan.arms] == [True, True]


def test_datatype_cases_scrutinee_left_even_when_one_label_reads_both_ways():
    """D1 ⊗ Q: by type, either component could be the scrutinee; the
    WireIdentity encoder is Datatype.cases, whose scrutinee is on the left."""
    head = Var("v", Ten(I, q))
    t = Seq(head, Seq(WireIdentity(Ten(I, q), Ten(I, q)),
                      Seq(NPlusMap((Ten(I, q),), (_cases_arm(q, Var("ctx", q)),)),
                          WireIdentity(Ten(I, q), Ten(I, q)))))
    plan = certify_case(t)
    assert plan is not None
    assert plan.sum_on_right is False and plan.sum_ty == I and plan.ctx_ty == q
    assert plan.arms[0].forwards_payload is True


def test_arm_result_that_is_a_sum_is_not_the_scrutinee_through():
    """D1.cases whose arm returns a Q ⊕ Q: the output is (D1, Q ⊕ Q) with the
    width-zero D1 as the through face."""
    head = Var("v", Ten(I, QQ))
    t = Seq(head, Seq(WireIdentity(Ten(I, QQ), Ten(I, QQ)),
                      Seq(NPlusMap((Ten(I, QQ),), (_cases_arm(QQ, Var("ctx", QQ)),)),
                          WireIdentity(Ten(I, QQ), Ten(I, QQ)))))
    plan = certify_case(t)
    assert plan is not None
    assert plan.sum_ty == I and plan.sum_out_ty == I and plan.c_ty == QQ
    assert plan.arms[0].forwards_payload is True


def test_three_label_cases_left_associated_sums():
    D3 = Plus(Plus(I, I), I)
    head = Var("v", Ten(D3, q))
    leaf_in, leaf_out = Ten(I, q), Ten(I, q)
    t = Seq(head, Seq(WireIdentity(Ten(D3, q), Plus(Plus(leaf_in, leaf_in), leaf_in)),
                      Seq(NPlusMap((leaf_in,) * 3, tuple(_cases_arm(q, Var("ctx", q)) for _ in range(3))),
                          WireIdentity(Plus(Plus(leaf_out, leaf_out), leaf_out), Ten(D3, q)))))
    plan = certify_case(t)
    assert plan is not None and plan.sum_on_right is False and plan.sum_ty == D3
    assert [(a.offset, a.count) for a in plan.arms] == [(0, 1), (1, 1), (2, 1)]


def test_context_free_encoders_take_the_whole_operand():
    t0 = Seq(Var("v", BOOL), Seq(PlusMap(I, I, Pair(Id(I), Var("k", q)), Pair(Id(I), Var("k", q))),
                                 UndistL(I, I, q)))
    plan = certify_case(t0)
    assert plan is not None and plan.ctx_ty is None and plan.sum_on_right is None
    assert plan.sum_ty == BOOL and plan.c_ty == q
    # a body with a free name is not the sealed closed branch
    assert [a.forwards_payload for a in plan.arms] == [False, False]
    t1 = Seq(Var("v", BOOL), Seq(NPlusMap((I, I), (Pair(Id(I), Var("k", q)),) * 2),
                                 WireIdentity(Plus(Ten(I, q), Ten(I, q)), Ten(BOOL, q))))
    plan = certify_case(t1)
    assert plan is not None and plan.ctx_ty is None and plan.sum_ty == BOOL


@pytest.mark.parametrize("t", [
    # a WireIdentity encoder whose middle stage is not the left-associated sum of (I ⊗ Γ)
    Seq(Var("v", Ten(BOOL, q)), Seq(WireIdentity(Ten(BOOL, q), Plus(Ten(I, q), Ten(q, I))),
                                     Seq(NPlusMap((Ten(I, q), Ten(q, I)), (Id(Ten(I, q)), Id(Ten(q, I)))),
                                         WireIdentity(Plus(Ten(I, q), Ten(q, I)), Ten(BOOL, q))))),
    # a DistR encoder whose output pair does not lead with the scrutinee
    Seq(Var("v", Ten(q, BOOL)), Seq(DistR(q, I, I),
                                     Seq(PlusMap(Ten(q, I), Ten(q, I), Id(Ten(q, I)), Id(Ten(q, I))),
                                         WireIdentity(Plus(Ten(q, I), Ten(q, I)), Ten(q, BOOL))))),
    # not a case at all
    Seq(H(), H()),
])
def test_lookalikes_are_not_certified(t):
    assert certify_case(t) is None
