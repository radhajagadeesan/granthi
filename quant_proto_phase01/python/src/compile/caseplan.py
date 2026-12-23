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
from typing import List, Optional, Tuple

from lang.analysis import node_fact

from lang.types import Unit, Ten, Plus, flatten_plus, build_plus_tree
from lang.terms import (Id, Seq, Pair, LetPair, Var, FunVar, PlusMap, NPlusMap,
                        DistR, UndistL, WireIdentity)
from typing_.check import TypeCheckError, _has_arrow, type_of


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
    sum_on_right: object    # the sum sits right of the context in the head's pair; None: no context
    ctx_ty: object          # None for the context-free encoders (case0, cases0)
    sum_ty: object
    res_sum_left: bool      # the result pair puts the scrutinee-through first
    c_ty: object
    sum_out_ty: object
    arms: List[ArmPlan] = field(default_factory=list)


def _case_chain(t, limit):
    """A sealed encoder has at most four legs, including its operand."""
    pending, legs = [t], []
    while pending:
        # Each pending subtree contributes at least one leg. This also
        # bounds the descent of a long left-associated sequence.
        if len(pending) + len(legs) > limit:
            return []
        node = pending.pop()
        if isinstance(node, Seq):
            pending.extend((node.g, node.f))
        else:
            legs.append(node)
    return legs


def _leaves(ty):
    return flatten_plus(ty) if isinstance(ty, Plus) else [ty]


def _forwards_payload(arm, sum_on_right: bool, res_sum_left: bool) -> bool:
    """The certified Source alternative encoding: `let (ctx, payload) = Id in
    UNPACK in (payload, body)` (or `(body, payload)`), where UNPACK is a chain
    of tensor eliminations of the shared context (and of what they bind) and
    the payload binder is returned untouched and named nowhere else."""
    from compile.to_pytket import _free_names
    if sum_on_right is None:
        # the context-free encoders: `(Id, body)`, the payload the identity
        return (isinstance(arm, Pair) and isinstance(arm.fst, Id) and not _free_names(arm.snd))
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


def _left_assoc_sum(leaf, arity):
    t = leaf
    for _ in range(arity - 1):
        t = Plus(t, leaf)
    return t


def certify_case(t, *, preserve_head=False) -> Optional[CasePlan]:
    """The plan of a Source case expansion, or None when `t` is not one.

    Each sealed encoder is matched by its EXACT shape (`ocaml/lib/source.ml`);
    the scrutinee's input path is the encoder's, never read off the types
    (a one-label `D1 ⊗ Q` reads both ways), and every encoder returns
    `(scrutinee, result)`:

      Source.case / case_bool    head; DistR(Γ,a,b); PlusMap; UndistL(a,b,c)
                                 (Γ, a ⊕ b) -> (a ⊕ b, c)   scrutinee right
      Datatype.cases             head; WireIdentity(t ⊗ Γ, ⊕ᵢ(I ⊗ Γ));
                                 NPlusMap[(I ⊗ Γ)ᵢ]; WireIdentity(⊕ᵢ(I ⊗ c), t ⊗ c)
                                 (t, Γ) -> (t, c)           scrutinee left
      case0 / case_bool0         head; PlusMap(a,b); UndistL(a,b,c)
                                 a ⊕ b -> (a ⊕ b, c)        the whole operand
      Datatype.cases0            head; NPlusMap[Iᵢ]; WireIdentity(⊕ᵢ(I ⊗ c), t ⊗ c)
                                 t -> (t, c)                the whole operand
    """
    if not isinstance(t, Seq):
        return None
    chain = [t.f, *_case_chain(t.g, 3)] if preserve_head else _case_chain(t, 4)
    if len(chain) not in (3, 4):
        return None
    head, pipe = chain[0], chain[1:]
    try:
        cod3 = type_of(pipe[-1])[1]
        dom1 = type_of(pipe[0])[0]
    except Exception:  # noqa: BLE001 -- an ill-typed expansion is not a case
        return None
    if not isinstance(cod3, Ten):
        return None
    if len(pipe) == 3:
        s1, s2, s3 = pipe
        if isinstance(s1, DistR) and isinstance(s2, PlusMap) and isinstance(s3, UndistL):
            ctx_ty, sum_ty = s1.a, Plus(s1.b, s1.c)
            sum_on_right = True
            if not (s2.ty_left == Ten(ctx_ty, s1.b) and s2.ty_right == Ten(ctx_ty, s1.c)
                    and (s3.a, s3.b) == (s1.b, s1.c) and cod3 == Ten(sum_ty, s3.c)):
                return None
        elif (isinstance(s1, WireIdentity) and isinstance(s2, NPlusMap)
              and isinstance(s3, WireIdentity)):
            if not isinstance(dom1, Ten):
                return None
            sum_ty, ctx_ty = dom1.left, dom1.right
            sum_on_right = False
            arity = len(_leaves(sum_ty))
            if not (all(l == Unit() for l in _leaves(sum_ty))
                    and s1.cod == _left_assoc_sum(Ten(Unit(), ctx_ty), arity)
                    and len(s2.summand_types) == arity
                    and all(st == Ten(Unit(), ctx_ty) for st in s2.summand_types)
                    and s3.dom == _left_assoc_sum(Ten(Unit(), cod3.right), arity)
                    and cod3 == Ten(sum_ty, cod3.right)):
                return None
        else:
            return None
    else:
        s2, s3 = pipe
        ctx_ty, sum_on_right = None, None
        if isinstance(s2, PlusMap) and isinstance(s3, UndistL):
            sum_ty = Plus(s3.a, s3.b)
            if not ((s2.ty_left, s2.ty_right) == (s3.a, s3.b) and cod3 == Ten(sum_ty, s3.c)):
                return None
        elif isinstance(s2, NPlusMap) and isinstance(s3, WireIdentity):
            sum_ty = dom1
            arity = len(_leaves(sum_ty))
            if not (all(l == Unit() for l in _leaves(sum_ty))
                    and len(s2.summand_types) == arity
                    and all(st == Unit() for st in s2.summand_types)
                    and s3.dom == _left_assoc_sum(Ten(Unit(), cod3.right), arity)
                    and cod3 == Ten(sum_ty, cod3.right)):
                return None
        else:
            return None
    res_sum_left = True
    sum_out_ty, c_ty = cod3.left, cod3.right
    groups = _arm_groups(s2, sum_ty)
    if sum(k for _a, _t, _o, k in groups) != len(_leaves(sum_ty)):
        return None
    arms = [ArmPlan(term=a, sub_ty=sub, offset=off, count=k,
                    forwards_payload=_forwards_payload(a, sum_on_right, res_sum_left))
            for a, sub, off, k in groups]
    return CasePlan(term=t, head=head, sum_on_right=sum_on_right, ctx_ty=ctx_ty,
                    sum_ty=sum_ty, res_sum_left=res_sum_left, c_ty=c_ty,
                    sum_out_ty=sum_out_ty, arms=arms)


def certify_casepar(t) -> CasePlan:
    """Require the sealed binary Source encoder and its through face."""
    from compile.to_pytket import _plus_with_lolli_anywhere

    b, a = t.scrutinee_ty, t.result_ty
    if not isinstance(b, Plus) or _has_arrow(b):
        raise TypeCheckError("CasePar: the scrutinee must be a first-order sum")
    if _plus_with_lolli_anywhere(a):
        raise TypeCheckError("CasePar: the result's sum payloads must be first-order")
    # Keep the head as one operand when the scrutinee is itself a sequence.
    plan = certify_case(t.case, preserve_head=True)
    if (plan is None or not isinstance(_case_chain(t.case.g, 3)[-1], UndistL)
            or (plan.sum_ty, plan.sum_out_ty, plan.c_ty) != (b, b, a)
            or not all(arm.forwards_payload for arm in plan.arms)):
        raise TypeCheckError("CasePar: expected a certified forwarding Source case")
    head_ty = b if plan.ctx_ty is None else Ten(plan.ctx_ty, b)
    if type_of(plan.head)[1] != head_ty:
        raise TypeCheckError("CasePar: the scrutinee operand has the wrong type")
    for arm in plan.arms:
        dom, cod = type_of(arm.term)
        # In a closed arm (Id, body), the raw pair also has the closed
        # body's unit input. The payload component has its exact type.
        expected_dom = (Ten(arm.sub_ty, Unit()) if plan.ctx_ty is None
                        else Ten(plan.ctx_ty, arm.sub_ty))
        if dom != expected_dom or cod != Ten(arm.sub_ty, a):
            raise TypeCheckError("CasePar: the branch has the wrong type")
    return plan


def register(t) -> None:
    """Attach bridge evidence to its immutable owner, never to a global root."""
    if isinstance(t, Seq):
        object.__setattr__(t, "_case_plan", certify_case(t))


@node_fact
def plan_of(t) -> Optional[CasePlan]:
    """Preserve the bridge decision, including a certified miss."""
    if hasattr(t, "_case_plan"):
        return t._case_plan
    return certify_case(t)
