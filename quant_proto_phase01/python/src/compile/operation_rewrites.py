"""Algebraic rewrites on sealed, closed operation trees.

These rules use exact typed cuts. The caller chooses the operation island
and is responsible for matching its issued faces when attaching it to an
enclosing derivation.
"""

from dataclasses import replace
from math import fsum, isfinite, pi, tau, ulp

from compile.linear_wiring import _SwapRun
from lang.terms import (
    balanced_seq,
    AssocPlusL, AssocPlusR, AssocTenL, AssocTenR, CCX, CH, CRz, CS, CSdg,
    CSWAP, CX, CZ, Ctrl, DatatypeControl, DistL, DistR, ExpInvolution, ExpSwap,
    Apply, GlobalPhase, H, Id, Inverse, Lam, LetPair, Pair, Phase, PhasedControl,
    PlusMap, RepresentationScope,
    Rx, Ry, Rz, S, Sdg, Seq, Sum, T, TagPerm, Tdg, TenTerm, TwistPlus, TwistTen,
    UndistL, UndistR, ValidTagControl, Var, FunVar, WireIdentity, X, Y, Z,
)
from lang.types import Arrow, Plus, Q, Ten, Unit, flatten_plus, width
from typing_.check import TypeCheckError, type_of


_STRUCTURAL_ADJOINTS = {
    AssocPlusL: AssocPlusR, AssocPlusR: AssocPlusL,
    AssocTenL: AssocTenR, AssocTenR: AssocTenL,
    DistL: UndistL, UndistL: DistL, DistR: UndistR, UndistR: DistR,
}
_FIXED_GATE_ADJOINTS = {S: Sdg, Sdg: S, T: Tdg, Tdg: T, CS: CSdg, CSdg: CS}
_FIXED_INVOLUTIONS = (CCX, CH, CSWAP, CX, CZ, H, Id, X, Y, Z)
_ANGLES = {
    CRz: "theta", ExpInvolution: "theta", ExpSwap: "theta",
    GlobalPhase: "theta", Phase: "phi", Rx: "theta", Ry: "theta", Rz: "theta",
}


def _ground_representation(ty):
    if isinstance(ty, (Q, Unit)):
        return True
    if isinstance(ty, Ten):
        return _ground_representation(ty.left) and _ground_representation(ty.right)
    # qbool and declared tag types erase to sums of units. An arbitrary
    # sum of ground data is allowed at a distributor port, not in a tensor
    # that is itself claimed to be ground.
    return isinstance(ty, Plus) and all(isinstance(leaf, Unit) for leaf in flatten_plus(ty))


def requires_unsupported_undistribution(term):
    """Whether inverting this body would reverse a non-ground distributor."""
    from compile.to_pytket import _subterms

    pending = [(term, True)]
    while pending:
        node, reversed_here = pending.pop()
        if isinstance(node, (DistL, DistR)):
            if reversed_here and any(
                not all(_ground_representation(leaf) for leaf in flatten_plus(ty))
                for ty in (node.a, node.b, node.c)
            ):
                return True
        elif isinstance(node, Inverse):
            pending.append((node.body, not reversed_here))
        elif isinstance(node, RepresentationScope):
            # Its forward/inverse pair is unchanged by conjugation's
            # adjoint and is checked where the scope is introduced.
            pending.append((node.body, reversed_here))
        elif isinstance(node, ExpInvolution):
            # The adjoint negates the angle without inverting the generator.
            continue
        elif isinstance(node, Sum):
            pending.extend(((node.left, reversed_here), (node.right, reversed_here)))
        else:
            pending.extend((child, reversed_here) for child in _subterms(node))
    return False


def _structural_adjoint(term):
    conjugate = _STRUCTURAL_ADJOINTS.get(type(term))
    if conjugate is not None:
        return conjugate(term.a, term.b, term.c)
    if isinstance(term, (TwistTen, TwistPlus)):
        return type(term)(term.b, term.a)
    if isinstance(term, WireIdentity):
        return WireIdentity(term.cod, term.dom)
    return None


def operations_equal(left, right):
    """Compare typed syntax up to the spelling of nominal binders."""
    if type(left) is not type(right):
        return False
    if left is right or left == right:
        return True

    from compile.to_pytket import _BINDER_SPEC, _is_term_node, _term_fields

    def shape(node, scope):
        if type(node) in (Var, FunVar):
            ty = node.ty if isinstance(node, Var) else Arrow(node.dom, node.cod)
            if node.name in scope:
                return type(node), ty, ("bound", scope.index(node.name))
            return type(node), ty, ("free", node.name)
        if isinstance(node, tuple):
            return tuple(shape(item, scope) for item in node)
        if not _is_term_node(node):
            return node

        scopes = _BINDER_SPEC.get(type(node).__name__, {})
        binder_fields = {field for names in scopes.values() for field in names}
        return type(node), tuple(
            (field, shape(value, tuple(getattr(node, name) for name in scopes.get(field, ())) + scope))
            for field, value in _term_fields(node) if field not in binder_fields
        )

    return shape(left, ()) == shape(right, ())


def _split_tensor_lanes(split, argument, domain):
    """Read the two independent branches of a nominal tensor split."""
    if not (isinstance(split, LetPair) and split.pair == argument and isinstance(split.body, Pair)
            and (split.ty_x, split.ty_y) == (domain.left, domain.right) and split.x != split.y):
        return None

    from compile.to_pytket import _free_names, _substitute

    if (_free_names(split.body.fst), _free_names(split.body.snd)) != ({split.x}, {split.y}):
        return None
    return (_substitute(split.body.fst, split.x, Id(domain.left)),
            _substitute(split.body.snd, split.y, Id(domain.right)))


def tensor_lanes(term, domain, codomain):
    """Recover the independent factor cuts of an explicitly tensor-valued operation."""
    if not isinstance(domain, Ten) or not isinstance(codomain, Ten):
        return None
    domains = domain.left, domain.right
    codomains = codomain.left, codomain.right
    if term == Id(domain):
        lanes = Id(domain.left), Id(domain.right)
    elif isinstance(term, TenTerm):
        lanes = term.f, term.g
    else:
        # A sealed Op.tensor whose operands are function values is encoded
        # as one nominal split followed by a pair of independent lanes.
        argument = Id(domain)
        split = term
        if (isinstance(term, Apply) and type(term.f) is Lam and term.arg == argument
                and (term.f.dom, term.f.cod) == (domain, codomain)):
            split = term.f.body
            argument = Var(term.f.name, domain)
        lanes = _split_tensor_lanes(split, argument, domain)
        if lanes is None:
            return None

    return lanes if all(
        type_of(lane) == (dom, cod) for lane, dom, cod in zip(lanes, domains, codomains)
    ) else None


def tensor_lane_spines(term, domain, codomain):
    """Read independent lanes through exact sequential and nominal cuts.

    A nominal abstraction's formal may feed the next application, head a
    sequence, or be split into independent lanes. Traverse that input path
    without substituting into the abstraction or typing each enclosing
    prefix again. The returned lanes remain analysis until a seam opens them.
    """
    if not isinstance(domain, Ten) or not isinstance(codomain, Ten):
        return None

    from compile.to_pytket import _free_names

    current = domain
    left, right = [], []
    pending = [(term, None)]
    while pending:
        node, formal = pending.pop()
        if isinstance(node, Ten):
            # The nominal application has declared the type on this cut.
            if current != node:
                return None
            continue
        if isinstance(node, Seq):
            pending.extend(((node.g, None), (node.f, formal)))
            continue
        if isinstance(node, Apply) and type(node.f) is Lam:
            fn = node.f
            if not isinstance(fn.dom, Ten) or not isinstance(fn.cod, Ten):
                return None
            pending.extend(((fn.cod, None), (fn.body, fn.name),
                            (fn.dom, None), (node.arg, formal)))
            continue

        inlet = Id(current) if formal is None else Var(formal, current)
        if node == inlet:
            continue
        if isinstance(node, TenTerm) and formal is None:
            lanes = (node.f, node.g)
            if _free_names(node.f) or _free_names(node.g):
                return None
        else:
            lanes = _split_tensor_lanes(node, inlet, current)
            if lanes is None:
                return None

        (ld, lc), (rd, rc) = map(type_of, lanes)
        if (ld, rd) != (current.left, current.right):
            return None
        if not isinstance(lanes[0], Id):
            left.append(lanes[0])
        if not isinstance(lanes[1], Id):
            right.append(lanes[1])
        current = Ten(lc, rc)

    if current != codomain:
        return None
    return tuple(left or (Id(domain.left),)), tuple(right or (Id(domain.right),))


def certified_inverse_pair(left, right):
    """Recognize an explicit inverse pair or a structural isomorphism law."""
    if isinstance(left, Inverse) and operations_equal(left.body, right):
        return can_cancel_inverse(right)
    if isinstance(right, Inverse) and operations_equal(right.body, left):
        return can_cancel_inverse(left)
    return _structural_adjoint(left) == right


def _statically_involutive(term):
    if isinstance(term, _FIXED_INVOLUTIONS):
        return True
    if isinstance(term, (TwistPlus, TwistTen)):
        return term.a == term.b
    if isinstance(term, TagPerm):
        return all(term.perm[j] == i for i, j in enumerate(term.perm))
    if isinstance(term, TenTerm):
        return _statically_involutive(term.f) and _statically_involutive(term.g)
    if isinstance(term, Ctrl):
        return _statically_involutive(term.body)
    if isinstance(term, PlusMap):
        return all(type_of(branch) == (ty, ty) and _statically_involutive(branch)
                   for branch, ty in ((term.left, term.ty_left), (term.right, term.ty_right)))
    if isinstance(term, DatatypeControl):
        tags = flatten_plus(term.dt_rep)
        return (len(tags) == term.arity == len(term.branches)
                and all(isinstance(tag, Unit) for tag in tags)
                and all(type_of(branch) == (term.a_ty, term.a_ty) and _statically_involutive(branch)
                        for branch in term.branches))
    return False


def _erasable_exponential(term):
    dom, cod = type_of(term.body)
    # A raw generator has to pass the compiler's involution check. The
    # static proof can discharge it on the supported dense carrier widths.
    return (dom == cod and width(dom) <= 3 and isfinite(term.theta)
            and _statically_involutive(term.body))


def can_cancel_inverse(term):
    """Whether inverse cancellation preserves raw exponential validation."""
    from compile.to_pytket import _subterms

    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, ExpInvolution) and not _erasable_exponential(node):
            return False
        if isinstance(node, Sum):
            pending.extend((node.left, node.right))
        else:
            pending.extend(_subterms(node))
    return True


def _sum_angles(left, right, *, convert_half_turns=False):
    total = left + right
    if not isfinite(total):
        return None
    try:
        # Use the scale of a full turn instead of the magnitudes of the
        # operands. In particular, a large angle must not swallow a small
        # rotation when both numbers are finite.
        if abs(fsum((left, right, -total))) > ulp(tau):
            return None
        if convert_half_turns and abs(fsum((left / pi, right / pi, -total / pi))) > ulp(2.0):
            return None
    except OverflowError:
        return None
    return total


def fuse_adjacent(left, right, *, are_inverse=None):
    """Rewrite one chronological composition, or return None.

    ``are_inverse``, when given, supplies an additional inverse certificate
    on this pair. It is consulted only on a correctly typed round trip.
    A fixed gate's being its own adjoint is never a cancellation rule here.
    """
    dom, mid = type_of(left)
    next_mid, cod = type_of(right)
    if mid != next_mid:
        return None
    if isinstance(left, Id):
        return right
    if isinstance(right, Id):
        return left
    if dom == cod and (certified_inverse_pair(left, right)
                       or (are_inverse is not None and are_inverse(left, right)
                           and can_cancel_inverse(left) and can_cancel_inverse(right))):
        return Id(dom)

    if (isinstance(left, RepresentationScope) and isinstance(right, RepresentationScope)
            and operations_equal(left.forward, right.forward)):
        # The same typed representation is entered and left at each scope.
        # Compose the two body endomorphisms at its shared incidence.
        return replace(left, body=Seq(left.body, right.body))

    if isinstance(left, TagPerm) and isinstance(right, TagPerm):
        # Forward convention: first left's destination, then right's.
        # Each permutation fixes indices beyond its own legal prefix.
        length = max(len(left.perm), len(right.perm))
        lperm = (*left.perm, *range(len(left.perm), length))
        rperm = (*right.perm, *range(len(right.perm), length))
        composed = tuple(rperm[i] for i in lperm)
        return Id(dom) if composed == tuple(range(length)) else TagPerm(composed, dom)

    if (isinstance(left, PhasedControl) and isinstance(right, PhasedControl)
            and left.arity == right.arity == len(left.phases) == len(right.phases)
            and (left.dt_rep, left.a_ty) == (right.dt_rep, right.a_ty)):
        phases = [_sum_angles(a, b, convert_half_turns=True) for a, b in zip(left.phases, right.phases)]
        if all(angle is not None for angle in phases):
            return replace(left, phases=phases) if any(phases) else Id(dom)

    angle = _ANGLES.get(type(left))
    if angle is not None and type(left) is type(right):
        right_angle = getattr(right, angle)
        if replace(left, **{angle: right_angle}) == right and dom == cod:
            combined = _sum_angles(getattr(left, angle), right_angle,
                                   convert_half_turns=isinstance(left, (GlobalPhase, ExpSwap)))
            if combined is not None:
                if combined == 0 and (not isinstance(left, ExpInvolution)
                                      or _erasable_exponential(left)):
                    return Id(dom)
                # Keep zero-angle nodes without a static involution proof so
                # the ordinary emitter still validates the raw generator.
                return replace(left, **{angle: combined})

    if isinstance(left, TenTerm) and isinstance(right, TenTerm):
        # Equality of the intermediate tensor type checks both factor cuts.
        # Its two independent legs retain their original chronological order.
        return TenTerm(Seq(left.f, right.f), Seq(left.g, right.g))
    return None


def _diagonal_action(term):
    if isinstance(term, (Id, Z, S, Sdg, T, Tdg, CZ, CRz, Rz, Phase, GlobalPhase)):
        return True
    if isinstance(term, TenTerm):
        return _diagonal_action(term.f) and _diagonal_action(term.g)
    if isinstance(term, ExpInvolution) and _erasable_exponential(term):
        pending = [term.body]
        while pending:
            generator = pending.pop()
            if isinstance(generator, TenTerm):
                pending.extend((generator.f, generator.g))
            elif not isinstance(generator, (Id, Z)):
                return False
        return True
    return False


def _merge_diagonal_runs(legs):
    """Accumulate repeated phases only within a fixed, computational-basis run."""
    result, positions, current_type = [], {}, None
    for op in legs:
        if not _diagonal_action(op):
            result.append(op)
            positions.clear()
            current_type = None
            continue
        dom, cod = type_of(op)
        if dom != current_type or dom != cod:
            positions.clear()
            current_type = dom if dom == cod else None
        angle = _ANGLES.get(type(op))
        if angle is not None and current_type is not None:
            key = replace(op, **{angle: 0.0})
            i = positions.get(key)
            if i is not None:
                merged = fuse_adjacent(result[i], op)
                if merged is not None:
                    result[i] = merged
                    if isinstance(merged, Id):
                        del positions[key]
                    continue
            positions[key] = len(result)
        result.append(op)
    return result


def _same_involution(left, right):
    """An inverse witness for the full action, including its scalar phase."""
    return _statically_involutive(left) and operations_equal(left, right)


def rewrite_operation(term, *, are_inverse=None):
    """Normalize adjacent operations without traversing unrelated term syntax.

    Preserve the original association when no rewrite fires. When a sequence
    changes, rebuild it as a balanced tree. Interchange descends only into the
    two smaller tensor legs, and each fusion removes a top-level seam.
    """
    if isinstance(term, TenTerm):
        left = rewrite_operation(term.f, are_inverse=are_inverse)
        right = rewrite_operation(term.g, are_inverse=are_inverse)
        return term if left is term.f and right is term.g else TenTerm(left, right)
    if isinstance(term, Inverse):
        body = term.body
        if isinstance(body, Inverse):
            return rewrite_operation(body.body, are_inverse=are_inverse)
        if isinstance(body, ExpInvolution) and _erasable_exponential(body):
            return lower_inverse(term)
        if isinstance(body, RepresentationScope):
            return rewrite_operation(
                RepresentationScope(body.forward, Inverse(body.body)), are_inverse=are_inverse
            )
        if isinstance(body, TenTerm):
            left, right = Inverse(body.f), Inverse(body.g)
            try:
                type_of(left)
                type_of(right)
            except TypeCheckError:
                return term
            return TenTerm(
                rewrite_operation(left, are_inverse=are_inverse),
                rewrite_operation(right, are_inverse=are_inverse),
            )
        if isinstance(body, DatatypeControl) and len(body.branches) == body.arity:
            payload = (body.a_ty, body.a_ty)
            if all(type_of(branch) == payload for branch in body.branches):
                return replace(body, branches=tuple(Inverse(branch) for branch in body.branches))
        return term
    if isinstance(term, RepresentationScope):
        body = rewrite_operation(term.body, are_inverse=are_inverse)
        if isinstance(term.forward, Id):
            return body
        if isinstance(body, Id) and can_cancel_inverse(term.forward):
            return Id(type_of(term.forward)[0])
        return term if body is term.body else replace(term, body=body)
    if not isinstance(term, Seq):
        return term

    pending, spine = [term], []
    changed = False
    while pending:
        node = pending.pop()
        if isinstance(node, Seq):
            pending.extend((node.g, node.f))
            continue
        op = rewrite_operation(node, are_inverse=are_inverse)
        changed |= op is not node
        while spine:
            merged = fuse_adjacent(spine[-1], op, are_inverse=are_inverse)
            if merged is None:
                break
            previous = spine.pop()
            proof = are_inverse
            if (proof is None and isinstance(previous, RepresentationScope)
                    and isinstance(op, RepresentationScope)
                    and isinstance(merged, RepresentationScope)):
                # Fusion brought two actions into the same representation.
                # Carry the proof down to each tensor factor independently.
                proof = _same_involution
            op = rewrite_operation(merged, are_inverse=proof)
            changed = True
        spine.append(op)

    diagonal = _merge_diagonal_runs(spine)
    if not changed and diagonal == spine:
        return term
    return balanced_seq(diagonal)


def lower_inverse(term: Inverse):
    """Lower an explicit inverse after cancellation has read its certificate.

    Return ``term`` itself when emission must invert the original circuit
    and its issued frames. The body must be a checked closed operation.
    """
    body = term.body
    if isinstance(body, Inverse):
        return body.body
    if isinstance(body, Seq) and type_of(body.f)[1] == type_of(body.g)[0]:
        return Seq(lower_inverse(Inverse(body.g)), lower_inverse(Inverse(body.f)))
    if isinstance(body, TenTerm):
        return TenTerm(lower_inverse(Inverse(body.f)), lower_inverse(Inverse(body.g)))
    if isinstance(body, RepresentationScope):
        _, represented = type_of(body.forward)
        if type_of(body.body) == (represented, represented):
            return replace(body, body=lower_inverse(Inverse(body.body)))
        return term

    if isinstance(body, _SwapRun):
        return _SwapRun(body.ty, body.steps[::-1])
    structural = _structural_adjoint(body)
    if structural is not None:
        return structural
    if isinstance(body, _FIXED_INVOLUTIONS):
        return body

    gate = _FIXED_GATE_ADJOINTS.get(type(body))
    if gate is not None:
        if isinstance(body, (CS, CSdg)):
            return gate(body.i, body.j, body.ty_total)
        return gate(body.i, body.ty_total)

    angle = _ANGLES.get(type(body))
    if angle is not None and type_of(body)[0] == type_of(body)[1]:
        return replace(body, **{angle: -getattr(body, angle)})
    if isinstance(body, TagPerm):
        inverse = [0] * len(body.perm)
        for origin, destination in enumerate(body.perm):
            inverse[destination] = origin
        return replace(body, perm=tuple(inverse))

    if isinstance(body, ValidTagControl):
        return replace(body, body=lower_inverse(Inverse(body.body)))
    if isinstance(body, PhasedControl):
        return replace(body, phases=[-theta for theta in body.phases])
    if isinstance(body, DatatypeControl):
        payload = (body.a_ty, body.a_ty)
        if len(body.branches) == body.arity and all(type_of(b) == payload for b in body.branches):
            # Keep the exact words and padding of this control, including
            # identity on every word outside the declared branches.
            return replace(body, branches=tuple(lower_inverse(Inverse(b)) for b in body.branches))
    return term
