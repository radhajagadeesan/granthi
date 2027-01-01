"""Deterministic rewrites on typed islands of closed first-order operations."""

from dataclasses import replace
from itertools import chain

from compile.frames import ProvenanceError, UnsupportedFrame, frames_agree
from compile.operation_rewrites import (
    can_cancel_inverse, certified_inverse_pair, operations_equal, rewrite_operation,
    tensor_lane_spines,
)
from compile.pauli_scopes import rewrite_pauli_scopes
from compile.selector_rewrites import rewrite_selectors
from compile.linear_wiring import _SwapRun
from lang.terms import balanced_seq as _chain
from lang.terms import (
    Apply, AssocPlusL, AssocPlusR, AssocTenL, AssocTenR, CCX, CH, CRz, CS, CSdg, CasePar, Ctrl,
    CSWAP, CX, CZ, DatatypeControl, ExpInvolution, ExpSwap, GlobalPhase, H,
    Id, Inverse, Lam, LetPair, Pair, Phase, PhasedControl, PositionalLam, RepresentationScope,
    Rx, Ry, Rz,
    S, Sdg, Seq, T, TagPerm, Tdg, TenTerm, TwistPlus, TwistTen, WireIdentity,
    ValidTagControl, Var, X, Y, Z,
)
from lang.types import Plus, Ten, Unit
from typing_.check import TypeCheckError, _has_arrow, type_of


# Case encoders and open derivations have their own recorded cut rules.
# Leave them intact and work within their closed operation children.
_ACTIONS = (
    _SwapRun,
    AssocPlusL, AssocPlusR, AssocTenL, AssocTenR, CCX, CH, CRz, CS, CSdg, CasePar, Ctrl,
    CSWAP, CX, CZ, ExpInvolution, ExpSwap, GlobalPhase, H, Id, Phase,
    PhasedControl, Rx, Ry, Rz, S, Sdg, T, TagPerm, Tdg, TwistPlus, TwistTen,
    ValidTagControl, WireIdentity, X, Y, Z, Apply, LetPair, Pair,
)

# A pure wire view is already routed without gates. Its appearance on both
# sides of a cut does not justify opening a sealed product.
_COMMAND_ACTIONS = (
    _SwapRun,
    CCX, CH, CRz, CS, CSdg, CSWAP, CX, CZ, ExpInvolution, ExpSwap,
    H, Phase, Rx, Ry, Rz, S, Sdg, T, Tdg, X, Y, Z,
)


def _legs(term):
    pending, legs = [term], []
    while pending:
        current = pending.pop()
        if isinstance(current, Seq):
            pending.extend((current.g, current.f))
        else:
            legs.append(current)
    return legs


def _cancel_round_trips(legs):
    """Match a certified inverse against a whole adjacent operation spine."""
    at = 0
    while at < len(legs):
        leg = legs[at]
        if not isinstance(leg, Inverse) or not can_cancel_inverse(leg.body):
            at += 1
            continue
        forward = _legs(leg.body)
        size = len(forward)
        if at + size < len(legs) and all(
            operations_equal(a, b) for a, b in zip(legs[at + 1:at + 1 + size], forward)
        ):
            legs[at:at + 1 + size] = [Id(type_of(leg)[0])]
            at = max(0, at - 1)
        elif at >= size and all(
            operations_equal(a, b) for a, b in zip(legs[at - size:at], forward)
        ):
            legs[at - size:at + 1] = [Id(type_of(leg.body)[0])]
            at = max(0, at - size - 1)
        else:
            at += 1
    return legs


def _exact_spine(legs):
    # Raw Seq also admits equal-width cuts whose nominal types differ.
    try:
        faces = [type_of(leg) for leg in legs]
    except TypeCheckError:
        return False
    return all(cod == dom for (_, cod), (dom, _) in zip(faces, faces[1:]))


def _reduce_scope_seams(scope):
    """Expose the cuts at both ends of a scope, including a scoped forward.

    Open one adjacent scope on each path. The visitor has already examined
    children in their own right, and we retain the compact scope if opening
    it exposes no certified round trip.
    """
    pending = [(scope.forward, True, True), (scope.body, False, True),
               (scope.forward, False, True)]
    legs = []
    while pending:
        operation, adjoint, open_scope = pending.pop()
        if isinstance(operation, Inverse):
            pending.append((operation.body, not adjoint, open_scope))
        elif isinstance(operation, Seq):
            first, second = (operation.g, operation.f) if adjoint else (operation.f, operation.g)
            pending.extend(((second, adjoint, open_scope), (first, adjoint, open_scope)))
        elif open_scope and isinstance(operation, RepresentationScope):
            pending.extend(((operation.forward, True, False), (operation.body, adjoint, False),
                            (operation.forward, False, False)))
        else:
            legs.append(Inverse(operation) if adjoint else operation)

    if not _exact_spine(legs):
        return scope
    reduced = _cancel_round_trips(legs.copy())
    return rewrite_operation(_chain(reduced)) if reduced != legs else scope


def _scope_edge_views(operation, *, tail):
    """Expose only the head or tail path, retaining the untouched siblings."""
    remainder = ()
    while True:
        adjoint = False
        while isinstance(operation, Inverse):
            operation = operation.body
            adjoint = not adjoint
        yield (Inverse(operation) if adjoint else operation), remainder
        if isinstance(operation, RepresentationScope):
            action = Inverse(operation.body) if adjoint else operation.body
            parts = (operation.forward, action, Inverse(operation.forward))
        elif isinstance(operation, Seq):
            parts = ((Inverse(operation.g), Inverse(operation.f)) if adjoint
                     else (operation.f, operation.g))
        else:
            return
        if tail:
            operation = parts[-1]
            remainder = remainder + parts[:-1]
        else:
            operation = parts[0]
            remainder = parts[1:] + remainder


def _cancel_scope_boundary(left, right):
    """Open an adjacent scope edge only when it removes a certified inverse."""
    normalized = {}

    def normal_form(term):
        key = id(term)
        if key not in normalized:
            normalized[key] = (term, rewrite_operation(term))
        return normalized[key][1]

    def inverse_pair(end, start):
        if certified_inverse_pair(end, start):
            return True
        inverse, forward = (end, start) if isinstance(end, Inverse) else (start, end)
        if not isinstance(inverse, Inverse):
            return False
        # An enclosing inverse can retain a source spine while its adjacent
        # forward leg has already been normalized by tensor interchange.
        body = inverse.body
        if not any(isinstance(op, (Seq, TenTerm)) for op in (body, forward)):
            return False
        return (operations_equal(normal_form(body), normal_form(forward))
                and can_cancel_inverse(body) and can_cancel_inverse(forward))

    heads = tuple(_scope_edge_views(right, tail=False))
    for end, prefix in _scope_edge_views(left, tail=True):
        for start, suffix in heads:
            if inverse_pair(end, start) and _exact_spine((*prefix, end, start, *suffix)):
                return (*prefix, *suffix) or (Id(type_of(end)[0]),)
    return None


def rewrite_program(term):
    """Apply the ordered protocol and retain the selected boundary of each island.

    First normalize local arithmetic and inverse scopes. Next fuse stable
    decisions and reindex them, then factor their bodies. Finally consume
    newly adjacent inverse/phase pairs. Each decision is factored once.
    """
    from compile.to_pytket import (
        _free_names, _is_term_node, _rebuild, _subterms, _term_fields, select_frames,
    )
    from compile.routed_scopes import _has_read, rewrite_routed_scope

    checked = {}
    scope_checks = {}
    spine_views = {}
    visited = {}

    def closed_action(node):
        # Reject syntax that can never be a closed action before inferring
        # open lambda contexts repeatedly along a higher-order spine.
        if not isinstance(node, (*_ACTIONS, Seq, TenTerm, DatatypeControl,
                                 Inverse, RepresentationScope)) or _free_names(node):
            return False
        key = id(node)
        if key not in checked:
            try:
                d, c = type_of(node)
                valid = not (_has_arrow(d) or _has_arrow(c))
                if isinstance(node, (Seq, TenTerm)):
                    valid = valid and closed_action(node.f) and closed_action(node.g)
                    if valid and isinstance(node, Seq):
                        valid = type_of(node.f)[1] == type_of(node.g)[0]
                elif isinstance(node, DatatypeControl):
                    valid = valid and all(type_of(b) == (node.a_ty, node.a_ty)
                                          for b in node.branches)
                else:
                    valid = valid and isinstance(node, (*_ACTIONS, Inverse, RepresentationScope))
            except (TypeCheckError, ValueError):
                valid = False
            checked[key] = (node, valid)
        return checked[key][1]

    def same_boundary(before, after):
        if before == after:
            return before
        try:
            if type_of(before) == type_of(after) and all(
                frames_agree(a, b) for a, b in zip(select_frames(before), select_frames(after))
            ):
                return after
        except (TypeCheckError, ProvenanceError, UnsupportedFrame, ValueError):
            pass
        return before

    def expose_applications(node):
        """View a nominal application as a cut against its closed operation."""
        pending, result = [node], []
        while pending:
            current = pending.pop()
            if isinstance(current, Seq):
                pending.extend((current.g, current.f))
                continue
            if (isinstance(current, Apply) and _free_names(current.arg)
                    and not _free_names(current.f) and _has_read(current.f)):
                # The data may be bound outside this spine. Certify the
                # closed operator first, then reconnect the same operand.
                argument = type_of(current.arg)[1]
                closed = Apply(current.f, Id(argument))
                routed = same_boundary(closed, rewrite_routed_scope(closed))
                if routed is not closed:
                    pending.extend((routed, current.arg))
                    continue
            if isinstance(current, Apply) and isinstance(current.f, Lam):
                function = current.f
                action = Apply(function, Id(function.dom))
                if (not isinstance(function, PositionalLam) and not isinstance(current.arg, Id)
                        and function.name in _free_names(function.body)
                        and closed_action(action) and type_of(current.arg)[1] == function.dom):
                    pending.extend((action, current.arg))
                else:
                    result.append(current)
            else:
                result.append(current)
        return result

    def rewrite_spine(node):
        original = expose_applications(node)
        legs = [visit(leg, factor=False) if leg is not node else leg for leg in original]
        result, run = [], []
        for leg in legs:
            if closed_action(leg) and (not run or type_of(run[-1])[1] == type_of(leg)[0]):
                run.append(leg)
                continue
            if run:
                result.append(normalize_run(run))
                run = []
            if closed_action(leg):
                run.append(leg)
            else:
                result.append(leg)
        if run:
            result.append(normalize_run(run))
        # Dropping literal identities alone cannot save an emitted command.
        # Retain the original term unless it exposed an actual rewrite.
        before = [leg for leg in original if not isinstance(leg, Id)]
        after = [leg for piece in result for leg in _legs(piece) if not isinstance(leg, Id)]
        if after == before:
            return node
        return same_boundary(node, _chain(result))

    def paid_scope(node):
        if not isinstance(node, RepresentationScope):
            return False
        pending = [node.forward]
        while pending:
            step = pending.pop()
            if isinstance(step, _COMMAND_ACTIONS):
                return True
            pending.extend(_subterms(step))
        return False

    def paid_scope_count(node):
        key = id(node)
        if key not in scope_checks:
            count = int(paid_scope(node))
            for child in _subterms(node):
                count = min(2, count + paid_scope_count(child))
                if count == 2:
                    break
            scope_checks[key] = (node, count)
        return scope_checks[key][1]

    def expose_tensor_seams(legs):
        """Open sealed products only to fuse a scope across their factor cuts."""
        sealed = [isinstance(leg, (Apply, LetPair)) for leg in legs]
        if not any(sealed) or sum(paid_scope_count(leg) for leg in legs) < 2:
            return legs

        views = {}
        expose = set()
        previous = [None, None]
        for index, leg in enumerate(legs):
            key = id(leg)
            if key not in spine_views:
                spine_views[key] = (leg, tensor_lane_spines(leg, *type_of(leg)))
            lanes = spine_views[key][1]
            if lanes is None:
                previous = [None, None]
                continue
            if sealed[index]:
                views[index] = lanes
            for side, lane in enumerate(lanes):
                for action in chain.from_iterable(map(_legs, lane)):
                    if isinstance(action, Id):
                        continue
                    last = previous[side]
                    if last is not None:
                        start, left = last
                        if (paid_scope(left) and isinstance(action, RepresentationScope)
                                and type_of(left)[1] == type_of(action)[0]
                                and operations_equal(left.forward, action.forward)):
                            expose.update(range(start, index + 1))
                    previous[side] = index, action

        return [TenTerm(*map(_chain, views[i])) if i in expose and i in views else leg
                for i, leg in enumerate(legs)]

    def normalize_run(legs):
        original = _chain(legs)
        reduced = _cancel_round_trips(list(legs))
        exposed = []
        for leg in reduced:
            if isinstance(leg, Inverse):
                # Adjacent cuts can use the original certificate first.
                # Then optimize the operand before pushing the adjoint in.
                body = visit(leg.body)
                exposed.append(leg if body is leg.body else Inverse(body))
            else:
                exposed.append(leg)
        local = rewrite_operation(_chain(expose_tensor_seams(exposed)))
        selected = rewrite_selectors(local, normalize_arm=visit)
        # Interchange can expose new compositions on the two smaller lanes.
        # Visit those lanes separately, then finish local cancellations.
        product_legs = [
            TenTerm(visit(f.f), visit(f.g)) if isinstance(f, TenTerm) else f
            for f in _legs(selected)
        ]
        local = rewrite_operation(_chain(product_legs))
        seams = [
            _reduce_scope_seams(leg) if isinstance(leg, RepresentationScope) else leg
            for leg in _legs(local)
        ]
        joined = []
        for leg in seams:
            if joined and (paid_scope(joined[-1]) or paid_scope(leg)):
                reduced = _cancel_scope_boundary(joined[-1], leg)
                if reduced is not None:
                    joined[-1:] = reduced
                    continue
            joined.append(leg)

        # Spend a scope's certificate on its surrounding seams first. The
        # remaining scope still uses one forward for both legs, so any lawful
        # rewrite of that forward also applies to its derived inverse.
        def route_scope(leg):
            if not isinstance(leg, RepresentationScope):
                return leg
            routed = rewrite_selectors(leg, normalize_arm=visit)
            if routed is not leg:
                return routed
            forward, body = visit(leg.forward), visit(leg.body)
            return leg if (forward, body) == (leg.forward, leg.body) else RepresentationScope(
                forward, body,
            )

        local = same_boundary(original, rewrite_operation(_chain(list(map(route_scope, joined)))))
        # Keep the adjoint certificate through fusion and routing. Only now
        # spend it on joint synthesis, under the ordinary frame and cost checks.
        if any(isinstance(leg, (Inverse, RepresentationScope)) for leg in joined):
            candidate = rewrite_pauli_scopes(_legs(local))
            if candidate is not None:
                return same_boundary(local, candidate)
        return local

    def visit(node, factor=True):
        key = (id(node), factor)
        if key in visited:
            return visited[key][1]
        result = visit_node(node, factor)
        visited[key] = (node, result)
        return result

    def rewrite_closed_case(node):
        from compile.caseplan import certify_case
        from compile.routed_scopes import structural_case_route

        plan = certify_case(node, preserve_head=True)
        if (plan is None or plan.ctx_ty is None or _has_arrow(plan.ctx_ty)
                or _has_arrow(plan.c_ty) or plan.sum_ty != plan.sum_out_ty
                or not all(arm.sub_ty == Unit() and arm.forwards_payload for arm in plan.arms)):
            return node
        operand = plan.head
        if plan.sum_on_right:
            operand = Seq(operand, TwistTen(plan.ctx_ty, plan.sum_ty))

        structural = structural_case_route(plan)
        if structural is not None:
            selector, align = structural
            selected = visit(selector)
            if not isinstance(align, Id):
                selected = Seq(selected, TenTerm(Id(plan.sum_ty), align))
            return same_boundary(node, Seq(operand, selected))

        if plan.ctx_ty != plan.c_ty:
            return node
        actions = []
        for arm in plan.arms:
            pattern = arm.term
            if not (isinstance(pattern, LetPair) and isinstance(pattern.body, Pair)):
                return node
            binder = pattern.x if plan.sum_on_right else pattern.y
            legs = _legs(pattern.body.snd)
            if legs[0] != Var(binder, plan.ctx_ty):
                return node
            action = _chain(legs[1:]) if len(legs) > 1 else Id(plan.ctx_ty)
            if not closed_action(action) or type_of(action) != (plan.ctx_ty, plan.ctx_ty):
                return node
            actions.append(action)
        selector = DatatypeControl("case", len(actions), plan.sum_ty, plan.ctx_ty, tuple(actions))
        selected = visit(selector)
        if selected == selector:
            return node
        return same_boundary(node, Seq(operand, selected))

    def forward_split(node):
        tensor_ty = Ten(node.ty_x, node.ty_y)
        if node.x == node.y or _has_arrow(tensor_ty):
            return node

        body = node.body
        inner = body if isinstance(body, LetPair) else None
        legs = _legs(inner.pair if inner is not None else body)
        rejoin = Pair(Var(node.x, node.ty_x), Var(node.y, node.ty_y))
        if legs[0] != rejoin or type_of(node.pair)[1] != tensor_ty:
            return node
        if inner is not None and {node.x, node.y} & _free_names(
            inner.body, frozenset((inner.x, inner.y))
        ):
            return node

        producer = node.pair
        if len(legs) > 1:
            consumer = _chain(legs[1:])
            if not closed_action(consumer) or type_of(consumer)[0] != tensor_ty:
                return node
            producer = Seq(producer, consumer)
        # The ordered pair of bound variables forwards both selected ports
        # unchanged. It can be the final result or the next cut's operand.
        forwarded = replace(inner, pair=producer) if inner is not None else producer
        return same_boundary(node, forwarded)

    def visit_node(node, factor):
        if isinstance(node, CasePar):
            # The sealed case plan is certified against its complete shape.
            return node
        if isinstance(node, Ctrl) and isinstance(node.body, RepresentationScope):
            d, _ = type_of(node.body)
            selector = DatatypeControl("control", 2, Plus(Unit(), Unit()),
                                       d, (Id(d), node.body))
            return same_boundary(node, visit(selector))
        if isinstance(node, LetPair):
            forwarded = forward_split(node)
            if forwarded is not node:
                return visit(forwarded, factor=factor)
        if isinstance(node, (Seq, Apply)):
            if isinstance(node, Seq):
                selected_case = rewrite_closed_case(node)
                if selected_case is not node:
                    return selected_case
            candidate = rewrite_spine(node)
            if candidate is not node or isinstance(node, Seq):
                return candidate

        if isinstance(node, DatatypeControl):
            branches = tuple(visit(b) for b in node.branches)
            rebuilt = node if branches == node.branches else replace(node, branches=branches)
            return normalize_run([rebuilt]) if factor and closed_action(rebuilt) else rebuilt

        if isinstance(node, Inverse):
            # A spine first compares the original inverse certificate with
            # adjoining cuts. At a standalone inverse the body can simplify
            # before taking its adjoint.
            if not factor or not closed_action(node):
                return node
            return normalize_run([node])

        changes = {}
        for field, child in _term_fields(node):
            if _is_term_node(child):
                updated = visit(child, factor=factor)
                if updated is not child:
                    changes[field] = updated
            elif isinstance(child, tuple):
                updated = tuple(visit(item) if _is_term_node(item) else item for item in child)
                if any(a is not b for a, b in zip(child, updated)):
                    changes[field] = updated
        rebuilt = _rebuild(node, changes) if changes else node
        if isinstance(rebuilt, (TenTerm, RepresentationScope)) and factor and closed_action(rebuilt):
            return normalize_run([rebuilt])
        return rebuilt

    return visit(term)
