"""The certified Source case plan, issued at the bridge boundary.

A sealed Source `case` (and `case_bool`, `case0`, `Datatype.cases`) arrives
over the bridge as its normalized expansion: `head; (DistR | WireIdentity);
(PlusMap | NPlusMap); (UndistL | WireIdentity)`. The plan is issued from
that expansion once, when the bridge builds the term, and carries what the
typing derivation knows and the lowering must not infer: the scrutinee's
side of the distributor's domain, the shared context type, the arm
ownership of the summand tree (an arm standing where the map tree stops
owns every leaf of the summand it faces), the common result type, and --
per arm -- the proof that the selected payload is returned untouched (the
`Source.make_branch` encoding: `let (ctx, payload) = Id in UNPACK in
(payload, body)`, UNPACK a chain of tensor eliminations of the shared
context). The lowering consumes only this plan (`compile.cutgraph`
`lower_case`); a term built in Python without the bridge is certified by
the same function when it is lowered.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lang.types import Unit, Ten, Plus, flatten_plus, build_plus_tree
from lang.terms import (Id, Seq, Pair, LetPair, Var, FunVar, PlusMap, NPlusMap,
                        DistR, UndistL, WireIdentity)
from typing_.check import type_of


@dataclass
class ArmPlan:
    term: object            # the arm's expansion
    sub_ty: object          # the summand it owns
    offset: int             # first flat leaf index
    count: int              # number of flat leaves
    forwards_payload: bool  # certified: payload returned untouched, body on the context


@dataclass
class CasePlan:
    term: object            # the Seq expansion
    head: object            # the scrutinee-with-context term
    sum_on_right: bool      # the sum sits right of the context in the head's pair
    ctx_ty: object
    sum_ty: object
    res_sum_left: bool      # the result pair puts the scrutinee-through first
    c_ty: object
    sum_out_ty: object
    arms: List[ArmPlan] = field(default_factory=list)


def _chain(t):
    if isinstance(t, Seq):
        return _chain(t.f) + _chain(t.g)
    return [t]


def _leaves(ty):
    return flatten_plus(ty) if isinstance(ty, Plus) else [ty]


def _forwards_payload(arm, sum_on_right: bool, res_sum_left: bool) -> bool:
    """The certified Source alternative encoding: `let (ctx, payload) = Id in
    UNPACK in (payload, body)` (or `(body, payload)`), where UNPACK is a chain
    of tensor eliminations of the shared context (and of what they bind) and
    the payload binder is returned untouched and named nowhere else."""
    from compile.to_pytket import _free_names
    if not (isinstance(arm, LetPair) and isinstance(arm.pair, Id)):
        return False
    pay_name = arm.y if sum_on_right else arm.x
    ctx_names = {arm.x if sum_on_right else arm.y}
    body = arm.body
    while isinstance(body, LetPair):
        if not (isinstance(body.pair, (Var, FunVar)) and body.pair.name in ctx_names):
            return False
        ctx_names.discard(body.pair.name)
        ctx_names.update((body.x, body.y))
        body = body.body
    if not isinstance(body, Pair):
        return False
    slot, rest = (body.fst, body.snd) if res_sum_left else (body.snd, body.fst)
    if not (isinstance(slot, (Var, FunVar)) and slot.name == pay_name):
        return False
    return pay_name not in _free_names(rest)


def _arm_groups(s2, sum_ty):
    leaves = _leaves(sum_ty)
    if isinstance(s2, NPlusMap):
        return [(b, leaves[i], i, 1) for i, b in enumerate(s2.branches)]

    def go(pm, ty, off):
        if isinstance(pm, PlusMap) and isinstance(ty, Plus):
            return go(pm.left, ty.left, off) + go(pm.right, ty.right, off + len(_leaves(ty.left)))
        return [(pm, ty, off, len(_leaves(ty)))]
    return go(s2, sum_ty, 0)


def certify_case(t) -> Optional[CasePlan]:
    """The plan of a Source case expansion, or None when `t` is not one."""
    if not isinstance(t, Seq):
        return None
    chain = _chain(t)
    if len(chain) != 4:
        return None
    head, s1, s2, s3 = chain
    if not (isinstance(s1, (DistR, WireIdentity)) and isinstance(s2, (PlusMap, NPlusMap))
            and isinstance(s3, (UndistL, WireIdentity))):
        return None
    try:
        dom1, _cod1 = type_of(s1)
        cod3 = type_of(s3)[1]
    except Exception:  # noqa: BLE001 -- an ill-typed expansion is not a case
        return None
    if not isinstance(dom1, Ten) or not isinstance(cod3, Ten):
        return None
    # the scrutinee's side: a DistR always puts the sum on the right; a
    # wire-identity presentation is read off the map's summand types, each
    # (leaf, ctx) or (ctx, leaf)
    if isinstance(s1, DistR):
        sum_on_right = True
    else:
        summands = (list(s2.summand_types) if isinstance(s2, NPlusMap)
                    else _leaves(type_of(s2)[0]))
        right_ok = all(isinstance(sm, Ten) and sm.left == dom1.left for sm in summands) \
            and [sm.right for sm in summands] == _leaves(dom1.right)
        left_ok = all(isinstance(sm, Ten) and sm.right == dom1.right for sm in summands) \
            and [sm.left for sm in summands] == _leaves(dom1.left)
        if right_ok and not left_ok:
            sum_on_right = True
        elif left_ok and not right_ok:
            sum_on_right = False
        elif right_ok and left_ok:
            sum_on_right = isinstance(dom1.right, Plus) or not isinstance(dom1.left, Plus)
        else:
            return None
    ctx_ty, sum_ty = (dom1.left, dom1.right) if sum_on_right else (dom1.right, dom1.left)
    res_sum_left = isinstance(cod3.left, Plus) or (
        not isinstance(cod3.right, Plus) and _leaves(cod3.left) and
        len(_leaves(cod3.left)) == len(_leaves(sum_ty)) and not isinstance(cod3.right, Plus)
        and cod3.left == sum_ty)
    sum_out_ty, c_ty = (cod3.left, cod3.right) if res_sum_left else (cod3.right, cod3.left)
    groups = _arm_groups(s2, sum_ty)
    if sum(k for _a, _t, _o, k in groups) != len(_leaves(sum_ty)):
        return None
    arms = [ArmPlan(term=a, sub_ty=sub, offset=off, count=k,
                    forwards_payload=_forwards_payload(a, sum_on_right, res_sum_left))
            for a, sub, off, k in groups]
    return CasePlan(term=t, head=head, sum_on_right=sum_on_right, ctx_ty=ctx_ty,
                    sum_ty=sum_ty, res_sum_left=res_sum_left, c_ty=c_ty,
                    sum_out_ty=sum_out_ty, arms=arms)


# the plans issued at the bridge boundary, by the term object they describe
_PLANS: Dict[int, Tuple[object, CasePlan]] = {}


def register(t) -> None:
    """Issue the plan of a Seq the bridge has just built, if it is a case."""
    plan = certify_case(t)
    if plan is not None:
        _PLANS[id(t)] = (t, plan)


def plan_of(t) -> Optional[CasePlan]:
    """The issued plan of a term (the bridge's), else the plan certified now
    (a term built without the bridge)."""
    ent = _PLANS.get(id(t))
    if ent is not None and ent[0] is t:
        return ent[1]
    return certify_case(t)
