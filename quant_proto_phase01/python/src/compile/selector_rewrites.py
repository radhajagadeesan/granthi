"""Typed rewrites for stable coherent datatype selectors.

A selector leaves its tag untouched and is the identity on unused tag
words. The rules below preserve both facts, branch order, and scalar phase.
They never infer a selector from the width or from the emitted gates.
"""

from dataclasses import replace
from math import fsum, isfinite, pi, ulp

from compile.operation_rewrites import certified_inverse_pair, operations_equal, tensor_lanes
from lang.terms import (
    CCX, CH, CRz, CS, CSdg, CSWAP, CX, CZ, H, S, Sdg, T, Tdg, X, Y, Z,
    DatatypeControl, GlobalPhase, Id, Phase, RepresentationScope, Rx, Ry, Rz,
    Seq, TagPerm, TenTerm, TwistTen, ValidTagControl, WireIdentity,
)
from lang.types import Plus, Ten, Unit, flatten_plus, tag_width
from typing_.check import TypeCheckError, _has_arrow, type_of


def _parts(term):
    """The chronological legs of a composition, without reassociating it."""
    pending = [term]
    result = []
    while pending:
        leg = pending.pop()
        if isinstance(leg, Seq):
            pending.extend((leg.g, leg.f))
        else:
            result.append(leg)
    return result


def _sequence(legs):
    result = legs[-1]
    for leg in reversed(legs[:-1]):
        result = Seq(leg, result)
    return result


def _action(legs, ty):
    legs = [leg for leg in legs if not isinstance(leg, Id)]
    return _sequence(legs) if legs else Id(ty)


def _closed_endo(term, ty):
    # Import at use, because the normalizer imports this module for rewrites.
    from compile.to_pytket import _free_names

    try:
        if _free_names(term):
            return False
        current = ty
        for leg in _parts(term):
            ingress, egress = type_of(leg)
            if ingress != current:
                return False
            current = egress
        return current == ty
    except (TypeError, ValueError, TypeCheckError):
        return False


def _selector(term):
    if not isinstance(term, DatatypeControl):
        return False
    rep = term.dt_rep
    leaves = flatten_plus(rep) if isinstance(rep, Plus) else [rep]
    return (
        term.arity == len(term.branches) == len(leaves)
        and not _has_arrow(term.a_ty)
        and all(isinstance(leaf, Unit) for leaf in leaves)
        and all(_closed_endo(branch, term.a_ty) for branch in term.branches)
    )


def _signature(selector):
    return selector.arity, selector.dt_rep, selector.a_ty


def _full(selector):
    return selector.arity == 1 << tag_width(selector.dt_rep)


def _tag_perm(term):
    if isinstance(term, TenTerm) and isinstance(term.f, TagPerm) and isinstance(term.g, Id):
        p = tuple(term.f.perm)
        if sorted(p) == list(range(len(p))):
            return term.f.ty, term.g.ty, p
    return None


def _permutation_at(perm, i):
    return perm[i] if i < len(perm) else i


def _reindex_selector(selector, permutation):
    if permutation is None or permutation[:2] != (selector.dt_rep, selector.a_ty):
        return None
    order = tuple(_permutation_at(permutation[2], i) for i in range(selector.arity))
    if set(order) != set(range(selector.arity)):
        return None
    return replace(selector, branches=tuple(selector.branches[i] for i in order))


def _fuse(first, second, normalize_arm):
    branches = tuple(
        _action((left, right), first.a_ty)
        for left, right in zip(first.branches, second.branches)
    )
    if normalize_arm is not None:
        branches = tuple(normalize_arm(branch) for branch in branches)
    return replace(first, branches=branches)


def _adjacent(legs, normalize_arm):
    """Fuse adjacent selector reads, moving certified tag relabelings right."""
    stack = []

    def push(leg):
        if not stack:
            stack.append(leg)
            return
        last = stack[-1]
        left_perm, right_perm = _tag_perm(last), _tag_perm(leg)
        if left_perm is not None and right_perm is not None and left_perm[:2] == right_perm[:2]:
            dt, payload, left = left_perm
            right = right_perm[2]
            span = max(len(left), len(right))
            combined = tuple(_permutation_at(right, _permutation_at(left, i)) for i in range(span))
            stack.pop()
            if combined != tuple(range(span)):
                push(TenTerm(TagPerm(combined, dt), Id(payload)))
            return
        if _selector(leg):
            reindexed = _reindex_selector(leg, left_perm)
            if reindexed is not None:
                stack.pop()
                push(reindexed)
                push(last)
                return
            if _selector(last) and _signature(last) == _signature(leg):
                stack[-1] = _fuse(last, leg, normalize_arm)
                return
            # An intervening action has its own control scope, even when
            # it leaves this tag alone. Copying it into both arms would
            # introduce new controls on operations that did not have them.
        stack.append(leg)

    for leg in legs:
        push(leg)
    return stack


def _same_actions(left, right):
    return len(left) == len(right) and all(
        operations_equal(a, b) for a, b in zip(left, right)
    )


def _common_length(branches):
    count = 0
    for column in zip(*branches):
        if any(not operations_equal(column[0], step) for step in column[1:]):
            break
        count += 1
    return count


def _is_inverse(left, right):
    if certified_inverse_pair(left, right):
        return True
    if isinstance(left, TagPerm) and isinstance(right, TagPerm) and left.ty == right.ty:
        length = max(len(left.perm), len(right.perm))
        return all(
            _permutation_at(right.perm, _permutation_at(left.perm, i)) == i
            for i in range(length)
        )
    return False


def _inverse_scope_length(branches, payload):
    limit = min(_common_length(branches), *(len(steps) // 2 for steps in branches))
    for length in range(limit, 0, -1):
        prefix, suffix = branches[0][:length], branches[0][-length:]
        if (
            all(_same_actions(steps[-length:], suffix) for steps in branches)
            and _closed_endo(_action(prefix, payload), payload)
            and _closed_endo(_action(suffix, payload), payload)
            and all(_is_inverse(a, b) for a, b in zip(prefix, reversed(suffix)))
        ):
            return length
    return 0


_SINGLE_COMMAND = (H, S, Sdg, T, Tdg, X, Y, Z, CX, CZ, CH, CS, CSdg,
                   CCX, CSWAP, Rx, Ry, Rz, Phase, CRz)


def _command_profile(steps):
    """Count only transparent actions whose emitted shape is known here."""
    pending = list(steps)
    commands, phases = 0, []
    while pending:
        step = pending.pop()
        if isinstance(step, (Seq, TenTerm)):
            pending.extend((step.f, step.g))
        elif isinstance(step, _SINGLE_COMMAND):
            commands += 1
        elif isinstance(step, GlobalPhase):
            phases.append(step.theta / pi)
        elif not isinstance(step, Id):
            return None
    if not any(phases):
        return commands, False
    if not all(isfinite(theta) for theta in phases):
        return None
    try:
        phase = fsum(phases) % 2
        uncertainty = len(phases) * ulp(fsum(abs(theta) for theta in phases))
    except OverflowError:
        return None
    if min(phase, 2 - phase) <= 1e-9 + uncertainty:
        # A phase near the emission threshold depends on scalar accumulation
        # and canonicalization. Leave that cost to the ordinary emitter.
        return None
    return commands, True


def _guard_cost(profile, width, word):
    commands, phase = profile
    setup = 2 * (width - word.bit_count())
    return commands + (setup if commands else 0) + (1 + setup if phase else 0)


def _profitable_padded_cuts(selector, branches, prefix_len, suffix_len):
    if not (prefix_len or suffix_len):
        return 0, 0
    bits = tag_width(selector.dt_rep)
    exact_words = tuple((bits, word) for word in range(selector.arity))
    prefix_words = []
    start = 0
    while start < selector.arity:
        suffix = (selector.arity - start).bit_length() - 1
        prefix_words.append((bits - suffix, start >> suffix))
        start += 1 << suffix

    def cost(before, after):
        parts = [
            (steps[before:len(steps) - after], (word,))
            for steps, word in zip(branches, exact_words)
        ]
        if before:
            parts.append((branches[0][:before], prefix_words))
        if after:
            parts.append((branches[0][-after:], prefix_words))
        total = 0
        for steps, guards in parts:
            profile = _command_profile(steps)
            if profile is None:
                return None
            total += sum(_guard_cost(profile, *guard) for guard in guards)
        return total

    best = (0, 0)
    best_cost = cost(*best)
    if best_cost is None:
        return best
    for cuts in ((prefix_len, suffix_len), (prefix_len, 0), (0, suffix_len)):
        estimate = cost(*cuts)
        if estimate is not None and estimate < best_cost:
            best, best_cost = cuts, estimate
    return best


def _factor_shared(selector):
    factored = _factor_branch_sequence(selector, selector.branches)
    if factored != [selector]:
        return factored

    # The ordinary normalizer leaves selector bodies for their own
    # compilation. Look through a sealed nominal application here only to
    # discover common actions, without adopting a new arm by itself.
    from compile.to_pytket import _normalize

    normalized = tuple(_normalize(branch) for branch in selector.branches)
    if normalized != selector.branches and all(
        _closed_endo(branch, selector.a_ty) for branch in normalized
    ):
        return _factor_branch_sequence(selector, normalized)
    return factored


def _shared_endo_cuts(branches, payload):
    # A representation-changing fragment by itself cannot pass through a
    # selector's guard. The entire shared prefix or suffix must be an endomorphism.
    prefix = max(
        (n for n in range(1, _common_length(branches) + 1)
         if type_of(branches[0][n - 1])[1] == payload),
        default=0,
    )
    reversed_tails = [list(reversed(steps[prefix:])) for steps in branches]
    suffix = max(
        (n for n in range(1, _common_length(reversed_tails) + 1)
         if type_of(branches[0][-n])[0] == payload),
        default=0,
    )
    return prefix, suffix


def _factor_branch_sequence(selector, actions):
    payload = selector.a_ty
    branches = [
        [step for step in _parts(branch) if not isinstance(step, Id)]
        for branch in actions
    ]
    padded = not _full(selector)

    def shared_action(steps):
        body = _action(steps, payload)
        if padded:
            return ValidTagControl(selector.arity, selector.dt_rep, payload, body)
        return TenTerm(Id(selector.dt_rep), body)

    if all(_same_actions(steps, branches[0]) for steps in branches[1:]):
        if not branches[0]:
            return [Id(Ten(selector.dt_rep, payload))]
        return [shared_action(branches[0])]

    # An inverse round trip is safe on unused words even when the selector
    # between its two legs does nothing there. Other shared actions need
    # the same valid-tag guard as the original branches.
    outside, leave_scope = [], []
    scope_len = _inverse_scope_length(branches, payload) if padded else 0
    if scope_len:
        outside.append(TenTerm(Id(selector.dt_rep), _action(branches[0][:scope_len], payload)))
        leave_scope.append(TenTerm(Id(selector.dt_rep), _action(branches[0][-scope_len:], payload)))
        branches = [steps[scope_len:-scope_len] for steps in branches]

    prefix_len, suffix_len = _shared_endo_cuts(branches, payload)
    if padded:
        prefix_len, suffix_len = _profitable_padded_cuts(
            selector, branches, prefix_len, suffix_len
        )
    prefix = branches[0][:prefix_len]
    suffix = branches[0][-suffix_len:] if suffix_len else []
    if (
        (prefix and not _closed_endo(_action(prefix, payload), payload))
        or (suffix and not _closed_endo(_action(suffix, payload), payload))
    ):
        return [selector]
    rest = tuple(
        _action(steps[prefix_len:len(steps) - suffix_len], payload)
        for steps in branches
    )
    if not all(_closed_endo(branch, payload) for branch in rest):
        return [selector]
    if prefix:
        outside.append(shared_action(prefix))
    if not all(isinstance(branch, Id) for branch in rest):
        core = replace(selector, branches=rest)
        factored = _factor_grid(_factor_representation_scope(core))
        if factored is core:
            tensor = _factor_tensor_arms(core)
            if tensor is not None:
                outside.extend(tensor)
            elif not (prefix or suffix or scope_len):
                return [selector]
            else:
                outside.append(core)
        else:
            outside.append(factored)
    if suffix:
        outside.append(shared_action(suffix))
    outside.extend(leave_scope)
    return outside or [Id(Ten(selector.dt_rep, payload))]


def _tensor_action(left, right):
    if isinstance(left, Id) and isinstance(right, Id):
        return Id(Ten(left.ty, right.ty))
    return TenTerm(left, right)


def _tensor_lane_cuts(actions, ty):
    branches = [[leg for leg in _parts(action) if not isinstance(leg, Id)] for action in actions]
    first, last = _shared_endo_cuts(branches, ty)
    if first or last:
        before = _action(branches[0][:first], ty)
        after = _action(branches[0][-last:] if last else (), ty)
        middle = tuple(_action(steps[first:len(steps) - last], ty) for steps in branches)
        return before, middle, after

    if isinstance(ty, Ten):
        lanes = [tensor_lanes(action, ty, ty) for action in actions]
        if all(lane is not None for lane in lanes):
            before_l, middle_l, after_l = _tensor_lane_cuts(tuple(lane[0] for lane in lanes), ty.left)
            before_r, middle_r, after_r = _tensor_lane_cuts(tuple(lane[1] for lane in lanes), ty.right)
            before = _tensor_action(before_l, before_r)
            after = _tensor_action(after_l, after_r)
            middle = tuple(_tensor_action(l, r) for l, r in zip(middle_l, middle_r))
            return before, middle, after
    return Id(ty), actions, Id(ty)


def _factor_tensor_arms(selector):
    """Move a common tensor cut past the tag, leaving its independent lane in place."""
    if not isinstance(selector.a_ty, Ten):
        return None
    payload = selector.a_ty
    before, branches, after = _tensor_lane_cuts(selector.branches, payload)
    if isinstance(before, Id) and isinstance(after, Id):
        return None

    def guarded(action):
        if _full(selector):
            return TenTerm(Id(selector.dt_rep), action)
        return ValidTagControl(selector.arity, selector.dt_rep, payload, action)

    result = [guarded(before)] if not isinstance(before, Id) else []
    if not all(isinstance(branch, Id) for branch in branches):
        result.append(replace(selector, branches=branches))
    if not isinstance(after, Id):
        result.append(guarded(after))
    return result


def _unit_sum(arity):
    ty = Unit()
    for _ in range(1, arity):
        ty = Plus(ty, Unit())
    return ty


def _factor_representation_scope(selector):
    active = [branch for branch in selector.branches if branch != Id(selector.a_ty)]
    if not active or not all(isinstance(branch, RepresentationScope) for branch in active):
        return selector
    forward = active[0].forward
    if any(not operations_equal(branch.forward, forward) for branch in active[1:]):
        return selector
    dom, cod = type_of(forward)
    if dom != selector.a_ty or any(type_of(branch.body) != (cod, cod) for branch in active):
        return selector
    inner = replace(
        selector,
        a_ty=cod,
        branches=tuple(
            Id(cod) if branch == Id(dom) else branch.body for branch in selector.branches
        ),
    )
    # The inverse in the scope also restores every unused tag word, where
    # the inner selector performs identity.
    return RepresentationScope(TenTerm(Id(selector.dt_rep), forward), inner)


def _factor_grid(selector):
    """Turn a complete rectangular branch grid into two independent reads."""
    if not isinstance(selector, DatatypeControl):
        return selector
    payload = selector.a_ty
    bits = tag_width(selector.dt_rep)
    if not (_full(selector) and isinstance(payload, Ten) and bits >= 2):
        return selector
    x, y = payload.left, payload.right
    grid = []
    for branch in selector.branches:
        if branch == Id(payload):
            branch = TenTerm(Id(x), Id(y))
        if not isinstance(branch, TenTerm):
            return selector
        if not (_closed_endo(branch.f, x) and _closed_endo(branch.g, y)):
            return selector
        grid.append(branch)
    for high in sorted(range(1, bits), key=lambda w: abs(2 * w - bits)):
        rows, cols = 1 << high, 1 << (bits - high)
        left = tuple(grid[i * cols].f for i in range(rows))
        right = tuple(grid[j].g for j in range(cols))
        if all(grid[i * cols + j] == TenTerm(f, g)
               for i, f in enumerate(left) for j, g in enumerate(right)):
            break
    else:
        return selector

    a, b = _unit_sum(rows), _unit_sum(cols)
    # Both high/low tags cover every physical word, so their word order is
    # the flat tag's ordinary digit order. Rebracket [a,b,x,y] to expose
    # the middle swap, then use the independent [a,x] and [b,y] selectors.
    flat = Ten(selector.dt_rep, payload)
    abxy = Ten(a, Ten(Ten(b, x), y))
    axby = Ten(a, Ten(Ten(x, b), y))
    product = Ten(Ten(a, x), Ten(b, y))
    return Seq(
        WireIdentity(flat, abxy),
        TenTerm(Id(a), TenTerm(TwistTen(b, x), Id(y))),
        WireIdentity(axby, product),
        TenTerm(
            DatatypeControl(selector.name + "/high", rows, a, x, left),
            DatatypeControl(selector.name + "/low", cols, b, y, right),
        ),
        WireIdentity(product, axby),
        TenTerm(Id(a), TenTerm(TwistTen(x, b), Id(y))),
        WireIdentity(abxy, flat),
    )


def _independent_product(first, second, normalize_arm):
    if not (isinstance(first, TenTerm) and isinstance(second, TenTerm)):
        return None
    lanes = []
    for a, b in ((first.f, second.f), (first.g, second.g)):
        if _selector(a) and _selector(b) and _signature(a) == _signature(b):
            lanes.append(_sequence(_factor_shared(_fuse(a, b, normalize_arm))))
        elif isinstance(a, Id) and (_selector(b) or isinstance(b, Id)) and type_of(b) == (a.ty, a.ty):
            lanes.append(b)
        elif isinstance(b, Id) and _selector(a) and type_of(a) == (b.ty, b.ty):
            lanes.append(a)
        else:
            return None
    if not any(_selector(leg) for leg in (first.f, first.g, second.f, second.g)):
        return None
    return TenTerm(*lanes)


def _factor_product(legs, normalize_arm):
    result = []
    for leg in legs:
        product = _independent_product(result[-1], leg, normalize_arm) if result else None
        if product is None:
            result.append(leg)
        else:
            result[-1] = product
    return result


def rewrite_selectors(term, *, normalize_arm=None):
    """Rewrite one normalized occurrence; preserve untouched syntax.

    The optional arm normalizer runs after joining actions inside one tag
    sector and before looking for common actions across sectors.
    """
    from compile.routed_scopes import rewrite_routed_scope

    routed = rewrite_routed_scope(term)
    if routed is not term:
        rewritten = routed
    elif _selector(term):
        rewritten = _sequence(_factor_shared(term))
    elif isinstance(term, RepresentationScope) and _selector(term.body):
        reindexed = _reindex_selector(term.body, _tag_perm(term.forward))
        if reindexed is None:
            return term
        rewritten = _sequence(_factor_shared(reindexed))
    elif isinstance(term, Seq):
        legs = _parts(term)
        # An unrelated sequence may be an encoder certified by its shape.
        # Leave its association as issued unless a selector rule applies.
        if not any(isinstance(f, DatatypeControl)
                   or (isinstance(f, TenTerm)
                       and isinstance(f.f, DatatypeControl | Id)
                       and isinstance(f.g, DatatypeControl | Id))
                   for f in legs):
            return term
        fused = _factor_product(_adjacent(legs, normalize_arm), normalize_arm)
        factored = []
        for leg in fused:
            factored.extend(_factor_shared(leg) if _selector(leg) else [leg])
        if factored == legs:
            return term
        rewritten = _sequence(factored) if factored else Id(type_of(term)[0])
    else:
        return term
    # This rewrite API may also be called on raw Python terms. No rewrite
    # licenses a change of judgment or repairs an ill-typed constructor.
    try:
        if type_of(rewritten) == type_of(term):
            return term if rewritten == term else rewritten
    except (TypeError, ValueError, TypeCheckError):
        pass
    return term
